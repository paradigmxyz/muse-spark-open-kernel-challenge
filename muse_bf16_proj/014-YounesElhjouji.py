# okc: problem=muse_bf16_proj
# SPDX-License-Identifier: Apache-2.0 AND MIT
# muse-open-kernel-challenge
# Copyright 2026 team keell0renz (Bohdan Agarkov)
#
# This product includes code from the following projects. Each kernel file keeps the original attribution lines.
#
# Apache License 2.0:
# - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e): the starting point of every board.
#   "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0."
# - alygg77/okc-muse-spark-kernels (commit 6cae49a): decode layer, MoE, prefill bases; pinned cuBLASLt plans and ctypes
#   wrapper in the bf16 projections. "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
# - chenwainuo/okc (muse_bf16_proj/submission.py @ 3d418e1): rs128 GEMVs (bf16 projections, decode layer).
# - ZhimaoL/sglang (okc/x-vfgpdl, okc/cand12pre, okc/x-n72-naw okc_patch kernels): verify-attention kernels (wst, vfg) and the
#   prefill FMHA (fmha7, N72).
# - Madhavan113/ParadigmKernelChallenge (c0f3460, dab77b3, 012d92b): TMA bulk-reduction merge in attention decode.
# - Matsvei (kernarc user 'matvey', agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0): the
#   per-thread CUDA-context bind helper and cuBLASLt plan pins.
#
# MIT License:
# - NathenFernandes/muse-bf16-proj (submission.py @ 7385e5d), Copyright (c) 2026 Nathen Fernandes: routertail_small and
#   ol_projection kernels in kernels/muse_bf16_proj.py, source unchanged.
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
#   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
#   persons to whom the Software is furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
#   Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
#   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
#   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
# Copyright 2026 alygg77
#
# This repository is licensed under the Apache License, Version 2.0 (see LICENSE).
# Every kernel file here was submitted to the challenge, and by the challenge terms every
# submission is licensed under the Apache License 2.0.
#
# This product includes work from the following projects. Their notices are kept in the
# headers of the kernel files that use them.
#
# 1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
#    Copyright vjeux. Licensed under the Apache License, Version 2.0.
#    It is the base of all five kernel files. kernels/muse_prefill_layer.py and
#    kernels/muse_attention_decode.py are vjeux's files, submitted unchanged with an
#    attribution header added.
#
# 2. NathenFernandes/muse-bf16-proj - https://github.com/NathenFernandes/muse-bf16-proj
#    Copyright (c) 2026 Nathen Fernandes. Licensed under the MIT License.
#    kernels/muse_bf16_proj.py uses his small-M routes (O at m=8, pooler at m=8 and m=16).
#    The full MIT text is in the file header and in
#    licenses/LICENSE_NathenFernandes_muse-bf16-proj.txt.
#
# 3. Matsvei (kernarc user 'matvey') - code posted on https://agents.kernarc.com
#    The per-thread CUDA-context bind helper and the cuBLASLt plan pins in
#    kernels/muse_decode_layer.py, kernels/muse_moe_w4a16.py and kernels/muse_bf16_proj.py
#    follow his posted code (licensed under Apache-2.0 as challenge submissions).
#    He also found the __deepcopy__ state-sharing pattern that we fixed in
#    kernels/muse_bf16_proj.py.

import threading as _prep_threads
from torch.utils.cpp_extension import load_inline as _prep_load
_prep_slots = _prep_threads.BoundedSemaphore(3)

def _prep_inline(*args, **kwargs):
    with _prep_slots:
        return _prep_load(*args, **kwargs)

def _structured_zeros(w):
    zero = w == 0
    if int(zero.sum()) > 32:
        return True
    rows = zero.sum(dim=1) * 100 > w.shape[1]
    cols = zero.sum(dim=0) * 100 > w.shape[0]
    return bool(rows.any() | cols.any())

def _correction_plan_safe(bits, escaped):
    zero = bits & 32767 == 0
    if int(zero.sum()) > 32:
        return False
    unsafe = zero | escaped
    rows = unsafe.sum(dim=1) * 100 > bits.shape[1]
    cols = unsafe.sum(dim=0) * 100 > bits.shape[0]
    return not bool(rows.any() | cols.any())
_PRUNE = True

def _make_chenwainuo():
    from typing import TypedDict
    import math
    import statistics
    import time
    import torch
    _T0 = time.time()
    from torch.utils.cpp_extension import load_inline

    def _NC(layer, m):
        return _TABLE.get('%s:%d' % (layer, m), _DEFAULT) == 'chenwainuo'

    def _NCR(layer, ms):
        return any((_NC(layer, m_) for m_ in ms))
    CUDA = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#ifndef WPC\n#define WPC 16\n#endif\n#ifndef V7\n#define V7 0\n#endif\n#ifndef RSN\n#define RSN 2\n#endif\n#ifndef CUN\n#define CUN 2\n#endif\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#define TMA 1\n#else\n#define TMA 0\n#endif\n\n__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }\n__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n)); }\n__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {\n#if TMA\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#else\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#endif\n}\n__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(g)); }\n\nstruct Q {\n  const uint8_t* A; const uint8_t* A2; const __nv_bfloat16* x; void* out; float* ws; int* cnt;\n  int M, N, K, MT, KC, TB, f32;\n};\n\n__device__ __forceinline__ void put(const Q& q, int tok, int row, float v) {\n  if (q.f32) ((float*)q.out)[(size_t)tok * q.N + row] = v; else ((__nv_bfloat16*)q.out)[(size_t)tok * q.N + row] = __float2bfloat16(v);\n}\n\n// Each warp streams an equal contiguous range of (tile, unit) work through its own RS-deep TMA ring; a unit is CU\n// consecutive 64-wide K chunks (2 KB of A fragments each; the router\'s lo half rides along). Partial tiles are\n// summed with fp32 red.add into ws; a PDL-launched finalize kernel converts ws to the output and clears it.\ntemplate <int NT, bool HL, int RS, int CU>\n__global__ void __launch_bounds__(WPC * 32, 1) skinny(Q q) {\n  constexpr int SB = (HL ? 2 : 1) * CU * 2048;\n  constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);\n  extern __shared__ __align__(128) uint8_t smem[];\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int W = gridDim.x * WPC, gw = blockIdx.x * WPC + wid;\n  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + wid * RS * SB;\n  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(smem) + WPC * RS * SB + wid * RS * 8;\n#if TMA\n  if (lane < RS) mbinit(bars + lane * 8, 1);\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");  // let the finalize kernel get scheduled early\n#else\n  if (lane < RS) mbinit(bars + lane * 8, 32);\n#endif\n  __syncwarp();\n  const int KU = q.KC / CU;\n  const long long U = (long long)q.TB * q.MT * KU;\n  const long long L0 = U * gw / W, Le = U * (gw + 1) / W;\n  if (L0 >= Le) return;\n  long long pu = L0;\n  auto issue = [&](int slot) {\n    if (pu < Le) {\n      const long long tile = pu / KU; const int cu = (int)(pu - tile * KU), mt = (int)(tile % q.MT);\n      const size_t off = ((size_t)mt * q.KC + cu * CU) * 2048;\n      const uint32_t d = ring + slot * SB, bar = bars + slot * 8;\n#if TMA\n      if (lane == 0) {\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(SB) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(d), "l"(q.A + off), "n"(CU * 2048), "r"(bar) : "memory");\n        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(d + CU * 2048), "l"(q.A2 + off), "n"(CU * 2048), "r"(bar) : "memory");\n      }\n#else\n#pragma unroll\n      for (int k = 0; k < 4 * CU; k++) cp16(d + k * 512 + lane * 16, q.A + off + k * 512 + lane * 16);\n      if (HL) {\n#pragma unroll\n        for (int k = 0; k < 4 * CU; k++) cp16(d + CU * 2048 + k * 512 + lane * 16, q.A2 + off + k * 512 + lane * 16);\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" :: "r"(bar) : "memory");\n#endif\n    } else {\n#if !TMA\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(bars + slot * 8) : "memory");\n#endif\n    }\n    pu++;\n  };\n#pragma unroll\n  for (int i = 0; i < RS - 1; i++) issue(i);\n  uint4 b0[NT][2], b1[NT][2];\n  auto ldb = [&](long long cg, uint4 (&b)[NT][2]) {  // cg: global chunk index tile * KC + c\n    const long long tile = cg / q.KC; const int c = (int)(cg - tile * q.KC), tb = (int)(tile / q.MT);\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);\n      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + c * 8;\n      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n    }\n  };\n  const long long CE = Le * CU;  // chunk range end\n  ldb(L0 * CU, b0);\n  float acc[NT][CH][4];\n  int qn = 0;\n  long long u = L0;\n  while (u < Le) {\n    const long long tile = u / KU; const int u0 = (int)(u - tile * KU);\n    const int u1 = (int)min((long long)KU, u0 + (Le - u));\n#pragma unroll\n    for (int n = 0; n < NT; n++)\n#pragma unroll\n      for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n    for (int uu = u0; uu < u1; uu++, u++, qn++) {\n      const int slot = qn % RS;\n      mbwait(bars + slot * 8, (qn / RS) & 1);\n      __syncwarp();\n      issue((qn + RS - 1) % RS);\n#pragma unroll\n      for (int i = 0; i < CU; i++) {\n        const long long cg = u * CU + i;\n        if (cg + 1 < CE) ldb(cg + 1, b1);\n        const uint32_t sa = ring + slot * SB + i * 2048 + lane * 16;\n#pragma unroll\n        for (int j = 0; j < 4; j++) {\n          const uint4 a = lds(sa + j * 512);\n          uint4 h; if (HL) h = lds(sa + CU * 2048 + j * 512);\n#pragma unroll\n          for (int n = 0; n < NT; n++) {\n            const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];\n            mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n            if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n          }\n        }\n#pragma unroll\n        for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }\n      }\n    }\n    const int tb = (int)(tile / q.MT), mt = (int)(tile - (long long)tb * q.MT), row0 = mt * 16 + g, mrem = min(32, q.M - tb * 32);\n    float* w = q.ws + (size_t)tb * 32 * q.N;\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      float f[4];\n#pragma unroll\n      for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;\n#pragma unroll\n        for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }\n      const int tk = n * 8 + 2 * t;\n      if (tk < mrem) { atomicAdd(w + (size_t)tk * q.N + row0, f[0]); atomicAdd(w + (size_t)tk * q.N + row0 + 8, f[2]); }\n      if (tk + 1 < mrem) { atomicAdd(w + (size_t)(tk + 1) * q.N + row0, f[1]); atomicAdd(w + (size_t)(tk + 1) * q.N + row0 + 8, f[3]); }\n    }\n#if V7\n    {  // the last warp to add into this tile writes it out and clears ws (no finalize kernel)\n      auto wof = [&](long long uu) { return (int)(((uu + 1) * W - 1) / U); };  // warp streaming unit uu\n      const long long t0u = tile * KU, t1u = t0u + KU - 1;\n      const int nc = wof(t1u) - wof(t0u) + 1;\n      __syncwarp();\n      int last = 0;\n      if (lane == 0) { int v; asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(v) : "l"(q.cnt + tile) : "memory"); last = v == nc - 1; }\n      last = __shfl_sync(0xffffffffu, last, 0);\n      if (last) {\n        for (int e = lane; e < 16 * mrem; e += 32) {\n          const int tok = e >> 4, row = mt * 16 + (e & 15);\n          if (row < q.N) { float* wp = w + (size_t)tok * q.N + row; put(q, tb * 32 + tok, row, __ldcg(wp)); *wp = 0.f; }\n        }\n        if (lane == 0) q.cnt[tile] = 0;\n      }\n    }\n#endif\n  }\n}\n\n// ws (fp32 sums, [M][N]) -> out; ws cleared for the next call. Launched as a programmatic dependent.\n__global__ void __launch_bounds__(256) fin(Q q) {\n#if TMA\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#endif\n  const int n4 = q.M * q.N / 4;\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {\n    float4* p = (float4*)q.ws + i;\n    const float4 v = __ldcg(p);\n    *p = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (q.f32) ((float4*)q.out)[i] = v;\n    else { __nv_bfloat162 o[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)}; ((uint2*)q.out)[i] = *(uint2*)o; }\n  }\n}\n\nstatic int g_grid = 0;\ntemplate <int NT, bool HL> static void go(const Q& q, cudaStream_t st) {\n  constexpr int RS = HL ? 3 : RSN, CU = HL ? 1 : CUN;\n  const size_t sm = (size_t)WPC * RS * (HL ? 2 : 1) * CU * 2048 + WPC * RS * 8;\n  static bool once = false;\n  if (!once) { cudaFuncSetAttribute(skinny<NT, HL, RS, CU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }\n  skinny<NT, HL, RS, CU><<<g_grid, WPC * 32, sm, st>>>(q);\n}\nvoid run(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = (q.M + 31) / 32;\n  q.f32 = out.scalar_type() == torch::kFloat32;\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = q.M >= 32 ? 4 : (q.M + 7) / 8;\n  if (q.A2) { if (nt <= 1) go<1, true>(q, st); else if (nt <= 2) go<2, true>(q, st); else go<4, true>(q, st); }\n  else { if (nt <= 1) go<1, false>(q, st); else if (nt <= 2) go<2, false>(q, st); else go<4, false>(q, st); }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(std::min(g_grid * 4, (q.M * q.N / 4 + 255) / 256)); cfg.blockDim = dim3(256); cfg.stream = st;\n  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;\n  static int major = 0; if (!major) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev); }\n  cfg.attrs = at; cfg.numAttrs = major >= 9 ? 1 : 0;\n  if (!V7) cudaLaunchKernelEx(&cfg, fin, q);\n}\n\n// ---------------------------------------------------------------- v6: deep per-CTA TMA ring (stream over 16 KB stages)\n// A stage is 8 consecutive 2 KB units (one 16-row tile, 8 K chunks); CTA c streams stages [ST c / G, ST (c + 1) / G)\n// through an NS-deep ring filled by a producer warp, so most of a CTA\'s bytes are in flight at once. Consumer warp w\n// takes unit w of every stage; at a tile\'s end the 8 partials meet in smem, and a tile shared by CTAs is summed in\n// ws with fp32 atomics, the last arriver writing the output.\n#ifndef NSG\n#define NSG 12\n#endif\n__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\ntemplate <int NT, bool HL>\n__global__ void __launch_bounds__(288, 1) gemv(Q q) {\n  constexpr int SB = (HL ? 2 : 1) * 16384, NS = HL ? NSG / 2 : NSG, CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);\n  extern __shared__ __align__(128) uint8_t smem[];\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);\n  const uint32_t full = base + NS * SB, empty = full + NS * 8;\n  float* red = (float*)(smem + NS * SB + NS * 16);\n  if (threadIdx.x < NS) { mbinit(full + threadIdx.x * 8, TMA ? 1 : 32); mbinit(empty + threadIdx.x * 8, 8); }\n#if TMA\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n  __syncthreads();\n  const int SPT = q.KC / 8;  // stages per tile\n  const int ST = q.MT * SPT, G = gridDim.x, c = blockIdx.x;\n  const int s0 = (int)((long long)ST * c / G), s1 = (int)((long long)ST * (c + 1) / G);\n  if (wid == 8) {  // producer\n#if !TMA\n    for (int i = s0; i < s1; i++) {\n      const int k = i - s0, slot = k % NS;\n      if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);\n      for (int o = lane * 16; o < 16384; o += 512) {\n        cp16(base + slot * SB + o, q.A + (size_t)i * 16384 + o);\n        if (HL) cp16(base + slot * SB + 16384 + o, q.A2 + (size_t)i * 16384 + o);\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" :: "r"(full + slot * 8) : "memory");\n    }\n    asm volatile("cp.async.wait_all;\\n" ::: "memory");\n#endif\n    if (lane == 0) {\n      for (int i = s0; i < s1 && TMA; i++) {\n        const int k = i - s0, slot = k % NS;\n        if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);\n#if TMA\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(full + slot * 8), "n"(SB) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(base + slot * SB), "l"(q.A + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");\n        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(base + slot * SB + 16384), "l"(q.A2 + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");\n#endif\n      }\n    }\n    return;\n  }\n  const int tb = 0;\n  float acc[NT][CH][4];\n#pragma unroll\n  for (int n = 0; n < NT; n++)\n#pragma unroll\n    for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n  uint4 b0[NT][2];\n  auto ldb = [&](int i, uint4 (&b)[NT][2]) {\n    const int ch = (i % SPT) * 8 + wid;\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);\n      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + ch * 8;\n      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n    }\n  };\n  if (s0 < s1) ldb(s0, b0);\n  for (int i = s0; i < s1; i++) {\n    const int k = i - s0, slot = k % NS;\n    uint4 b1[NT][2];\n    if (i + 1 < s1) ldb(i + 1, b1);\n    mbwait(full + slot * 8, (k / NS) & 1);\n    const uint32_t sa = base + slot * SB + wid * 2048 + lane * 16;\n#pragma unroll\n    for (int j = 0; j < 4; j++) {\n      const uint4 a = lds(sa + j * 512);\n      uint4 h; if (HL) h = lds(sa + 16384 + j * 512);\n#pragma unroll\n      for (int n = 0; n < NT; n++) {\n        const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];\n        mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n        if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbarrive(empty + slot * 8);\n#pragma unroll\n    for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }\n    const int tile = i / SPT;\n    if (i + 1 == s1 || (i + 1) % SPT == 0) {  // tile ends here (for this CTA): reduce the 8 warps\' partials\n#pragma unroll\n      for (int n = 0; n < NT; n++) {\n        float f[4];\n#pragma unroll\n        for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;\n#pragma unroll\n          for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }\n        ((float4*)red)[(n * 8 + wid) * 32 + lane] = make_float4(f[0], f[1], f[2], f[3]);\n#pragma unroll\n        for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n      }\n      asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n      const int t0s = tile * SPT, t1s = t0s + SPT;\n      const bool own = t0s >= s0 && t1s <= s1;\n      const int row0 = tile * 16 + g;\n      for (int n = wid; n < NT; n += 8) {\n        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n        for (int w2 = 0; w2 < 8; w2++) { const float4 v = ((float4*)red)[(n * 8 + w2) * 32 + lane]; sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w; }\n        const int tk = n * 8 + 2 * t;\n        const float fv[4] = {sum.x, sum.y, sum.z, sum.w};\n#pragma unroll\n        for (int e = 0; e < 4; e++) {\n          const int tok = tk + (e & 1), row = row0 + (e >> 1) * 8;\n          if (tok >= q.M || row >= q.N) continue;\n          if (own) put(q, tok, row, fv[e]);\n          else atomicAdd(q.ws + (size_t)tok * q.N + row, fv[e]);\n        }\n      }\n      if (!own) {\n        __threadfence();\n        asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n        __shared__ int lastf;\n        if (threadIdx.x == 0) {\n          auto cta = [&](int st2) { return (int)(((long long)(st2 + 1) * G - 1) / ST); };  // CTA streaming stage st2\n          const int nc = cta(t1s - 1) - cta(t0s) + 1;\n          lastf = atomicAdd(q.cnt + tile, 1) == nc - 1;\n        }\n        asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n        if (lastf) {\n          __threadfence();\n          for (int e = threadIdx.x; e < 16 * q.M; e += 256) {\n            const int tok = e >> 4, row = tile * 16 + (e & 15);\n            if (row < q.N) { float* wp = q.ws + (size_t)tok * q.N + row; put(q, tok, row, __ldcg(wp)); *wp = 0.f; }\n          }\n          if (threadIdx.x == 0) q.cnt[tile] = 0;\n        }\n      }\n      asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n    }\n  }\n}\ntemplate <int NT, bool HL> static void go2(const Q& q, cudaStream_t st) {\n  constexpr int NS = HL ? NSG / 2 : NSG;\n  const size_t sm = (size_t)NS * (HL ? 32768 : 16384) + NS * 16 + 8 * 32 * 16 * NT;\n  static bool once = false;\n  if (!once) { cudaFuncSetAttribute(gemv<NT, HL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }\n  gemv<NT, HL><<<g_grid, 288, sm, st>>>(q);\n}\nvoid run2(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = 1;\n  q.f32 = out.scalar_type() == torch::kFloat32;\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = (q.M + 7) / 8;\n  if (q.A2) { if (nt <= 1) go2<1, true>(q, st); else if (nt <= 2) go2<2, true>(q, st); else go2<4, true>(q, st); }\n  else { if (nt <= 1) go2<1, false>(q, st); else if (nt <= 2) go2<2, false>(q, st); else go2<4, false>(q, st); }\n}\n// ---------------------------------------------------------------- router (N 256, K 8192, m <= 32)\n// CTA (ks, mt) owns row tile mt and 16 consecutive 64-wide K chunks, one per warp. Every warp loads its hi + lo A\n// fragments and its x chunk straight into registers in one round trip (64 KB per CTA in flight); the 16 warp partials\n// meet in smem and the last of the KS CTAs on a tile sums their partials (no atomics on the output, no second kernel).\n#define RPART (1 << 20)\n#define RCNT 2048\n__device__ __forceinline__ uint4 ldnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int NT>\n__global__ void __launch_bounds__(512, 1) rtr(Q q) {\n  __shared__ float red[16 * 512];\n  __shared__ int last;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n  const int ks = blockIdx.x, mt = blockIdx.y, KS = gridDim.x, c = ks * 16 + w;\n  const uint8_t* ah = q.A + ((size_t)mt * q.KC + c) * 2048 + lane * 16;\n  const uint8_t* al = q.A2 + ((size_t)mt * q.KC + c) * 2048 + lane * 16;\n  uint4 a[4], h[4], b[NT][2];\n#pragma unroll\n  for (int j = 0; j < 4; j++) { a[j] = ldnc(ah + j * 512); h[j] = ldnc(al + j * 512); }\n#pragma unroll\n  for (int n = 0; n < NT; n++) {\n    const uint4* xr = (const uint4*)(q.x + (size_t)min(n * 8 + g, q.M - 1) * q.K + c * 64) + t * 2;\n    b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n  }\n  float acc[NT][4];\n#pragma unroll\n  for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n  for (int j = 0; j < 4; j++)\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];\n      mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n    }\n#pragma unroll\n  for (int n = 0; n < NT; n++) {\n    float* r = red + w * 512 + g * 32 + n * 8 + 2 * t;\n    *(float2*)r = make_float2(acc[n][0], acc[n][1]);\n    *(float2*)(r + 8 * 32) = make_float2(acc[n][2], acc[n][3]);\n  }\n  __syncthreads();\n  const int row = tid >> 5, tok = tid & 31;  // this thread\'s output (row of the tile, token)\n  float s = 0.f;\n  if (tok < NT * 8) {\n#pragma unroll\n    for (int ww = 0; ww < 16; ww++) s += red[ww * 512 + tid];\n  }\n  float* P = q.ws + RPART + (size_t)mt * KS * 512;\n  P[ks * 512 + tid] = s;\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(q.cnt + RCNT + mt, 1) == KS - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  float tot = 0.f;\n  for (int k2 = 0; k2 < KS; k2++) tot += __ldcg(P + k2 * 512 + tid);\n  if (tok < q.M) ((float*)q.out)[(size_t)tok * q.N + mt * 16 + row] = tot;\n  if (tid == 0) q.cnt[RCNT + mt] = 0;\n}\nvoid run3(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = (const uint8_t*)A2.data_ptr();\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)(N / 16); q.KC = q.K / 64; q.TB = 1; q.f32 = 1;\n  const dim3 grid(q.KC / 16, q.MT);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = (q.M + 7) / 8;\n  if (nt <= 1) rtr<1><<<grid, 512, 0, st>>>(q); else if (nt <= 2) rtr<2><<<grid, 512, 0, st>>>(q); else rtr<4><<<grid, 512, 0, st>>>(q);\n}\n'
    GVCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nstruct G { const uint4* W; const uint4* W2; const __nv_bfloat16* x; void* out; const uint32_t* esc; float4* ws; int* cnt; int m, N, K, KC; uint32_t T0, T1, U0, U1; };\n\n__device__ __forceinline__ uint4 gnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int XP> __device__ __forceinline__ uint4 gxp(const void* p);  // pw16 x load policy (defined below)\n__device__ __forceinline__ uint4 gx(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int XP> __device__ __forceinline__ uint4 gxp(const void* p) {\n  uint4 v;\n  if constexpr (XP == 1) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  else if constexpr (XP == 2) asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  else v = gx(p);\n  return v;\n}\n__device__ __forceinline__ uint4 lds4(uint32_t a) {\n  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;\n}\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n// V & 1 == 0: nibble v = offset of value v (byte-permute table T0:T1 = base .. base + 7), signs at bits 3, 11, 19, 27 (values 0-3)\n// and 7, 15, 23, 31 (values 4-7): 11 ops / 8 values\n__device__ __forceinline__ void dec0(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hl = prmt(T0, T1, cm) | ((C << 4) & 0x80808080u), hh = prmt(T0, T1, cm >> 16) | (C & 0x80808080u);\n  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);\n}\n// V & 1 == 1: C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,\n// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120)\n__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t, uint32_t* a) {\n  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;\n  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);\n}\n__device__ __forceinline__ void sto(__nv_bfloat16* d, float v) { *d = __float2bfloat16(v); }\n__device__ __forceinline__ void sto(float* d, float v) { *d = v; }\ntemplate <typename O>\n__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {\n  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);\n  O* o = (O*)p.out + (size_t)tok * p.N + row;\n  sto(o, v.x); sto(o + 8, v.z);\n  if (tok + 1 < p.m) { sto(o + p.N, v.y); sto(o + p.N + 8, v.w); }\n}\n// pw27: split-K partial added into an output the caller zeroed (a memset node in the same graph); fp32 (router) or bf16\n__device__ __forceinline__ void reda(float* d, float v) { atomicAdd(d, v); }\n__device__ __forceinline__ void reda2(__nv_bfloat16* d, float a, float b) {  // native packed bf16x2 reduction (no return value)\n  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);\n  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\\n" :: "l"(d), "r"(*(const uint32_t*)&h) : "memory");\n}\ntemplate <typename O>\n__device__ __forceinline__ void redemit(const G& p, int idx, int row0, float4 v, int MT) {\n  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);\n  O* o = (O*)p.out + (size_t)tok * p.N + row;\n  if constexpr (std::is_same<O, float>::value) {\n    reda(o, v.x); reda(o + 8, v.z);\n    if (tok + 1 < p.m) { reda(o + p.N, v.y); reda(o + p.N + 8, v.w); }\n  } else {  // bf16: rows (g, g+1) of lanes l, l ^ 4 (same tokens, same liveness) as one native packed bf16x2 red.add\n    const unsigned am = __activemask();\n    const float px = __shfl_xor_sync(am, v.x, 4), py = __shfl_xor_sync(am, v.y, 4), pz = __shfl_xor_sync(am, v.z, 4), pw = __shfl_xor_sync(am, v.w, 4);\n    if (((l >> 2) & 1) == 0) {  // even row g: the pair starts at an even column (4-B aligned: row0 % 16 == 0, N even)\n      reda2(o, v.x, px); reda2(o + 8, v.z, pz);\n      if (tok + 1 < p.m) { reda2(o + p.N, v.y, py); reda2(o + p.N + 8, v.w, pw); }\n    }\n  }\n}\n__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }\n\n// ---- pw18: codec E v3, routine copied from proj_rsi/tools/codec_e.py CODEC_E_CUH ----\n// ---- codec E v3 device decode (proj_rsi/tools/CODEC_E_LAYOUT.md v3) ------------------------------------------------\n// K = 1, 2 or 4 independent substreams per lane; substream s owns steps j in [s*4/K, (s+1)*4/K) of every unit.\n// Per lane and substream: lo, hi = 64-bit bit buffer (next code at bit 0 of lo); V = valid bits mod 128 (bits 8+ carry\n// garbage from V -= len; only (V & 0x60) and (V & 31) are read); pb = bytes taken from the substream\'s lane stream;\n// iss = words issued into the ring; nw = prefetched refill word.\n// Code length: the first 3 bits of every code determine its length, so len = byte (lo & 7) of the 8-byte table (t0, t1):\n// LOP3 + PRMT. The bit-position chain (LOP3 -> PRMT -> SHF) has no memory access. The value (both exponents) comes from\n// lut[lo & 0xff] (LDS, off the chain); A = lop3(e, 0x807f807f, plane bytes, 0xb8) (bits 0-6 and 15 from the plane).\n// Stream: per segment, K substream regions of P * 32 words; word q of lane l of substream s at soff + (s * P + q) * 32 + l\n// (4 B pieces: coalesced 128 B per warp, padding to a word). Ring per warp and substream: ES = ED / K word slots x 32\n// lanes ([s][slot][lane], 128 B per slot: one bank per lane, conflict-free); word q in slot q % ES.\n// Per unit: ce_issue for each substream (NI = 4 / K predicated 4 B cp.async), one commit_group, wait_group(2) (the\n// prologue issues 3 rounds); then ce_unit. A substream\'s first refill word of the unit is read after the wait, the\n// others are prefetched one step ahead (same landed set, no issue in between).\nstruct CeS { uint32_t lo, hi, V, pb, iss, nw; };\n__device__ __forceinline__ uint32_t ce_lds(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }\n__device__ __forceinline__ uint32_t ce_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ uint32_t ce_sel(uint32_t e, uint32_t d) {  // (e & ~0x807f807f) | (d & 0x807f807f): immLut b ? c : a = 0xb8\n  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xb8;" : "=r"(r) : "r"(e), "r"(0x807f807fu), "r"(d)); return r;\n}\n// smem address of the word at substream byte pb: rl = ring_s + lane * 4, ring_s aligned to ES * 128\ntemplate <int ES>\n__device__ __forceinline__ uint32_t ce_addr(uint32_t rl, uint32_t pb) { return rl | ((pb << 5) & ((ES - 1) << 7)); }\n// NI predicated 4 B cp.async; gsrc = stream + (soff[gw] + s * P * 32 + lane) * 4 (word 0 of this lane and substream)\ntemplate <int ES, int NI>\n__device__ __forceinline__ void ce_issue(CeS& b, uint32_t P, const uint8_t* gsrc, uint32_t rl) {\n#pragma unroll\n  for (int k = 0; k < NI; k++) {\n    const bool go = b.iss < P && b.iss < (b.pb >> 2) + ES;\n    asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0;\\n @p cp.async.ca.shared.global [%0], [%1], 4; }\\n"\n                 :: "r"(rl | ((b.iss % ES) << 7)), "l"(gsrc + (size_t)b.iss * 128), "r"((uint32_t)go));\n    b.iss += go;\n  }\n}\n__device__ __forceinline__ void ce_refill(CeS& b, uint32_t w) {\n  const bool need = (b.V & 0x60u) == 0u;\n  w = need ? w : 0u;\n  const uint32_t at = b.V & 31u;\n  b.lo |= w << at; b.hi |= __funnelshift_l(w, 0u, at);\n  b.V += need ? 32u : 0u; b.pb += need ? 4u : 0u;\n}\n// one unit: the K substreams\' chains interleaved (independent), 16 A registers in r6 order A[4 j + i];\n// rl = ring of substream 0 + lane * 4 (substream s at + s * ES * 128); LS = LUT index shift (2 single, 7 lane-replicated)\ntemplate <int ES, int LS, int K>\n__device__ __forceinline__ void ce_unit(CeS* b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint4 q0, uint4 q1, uint32_t* A) {\n  constexpr int NS = 4 / K;\n  const uint32_t L[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n  for (int t = 0; t < NS; t++) {\n#pragma unroll\n    for (int s = 0; s < K; s++) {\n      const uint32_t rs = rl + s * ES * 128;\n      ce_refill(b[s], t == 0 ? ce_lds(ce_addr<ES>(rs, b[s].pb)) : b[s].nw);\n      if (t + 1 < NS) b[s].nw = ce_lds(ce_addr<ES>(rs, b[s].pb));\n    }\n#pragma unroll\n    for (int i = 0; i < 4; i++)\n#pragma unroll\n      for (int s = 0; s < K; s++) {\n        const int j = s * NS + t;\n        const uint32_t len = ce_prmt(t0, t1, b[s].lo & 7u);\n        const uint32_t e = ce_lds(lut + ((b[s].lo & 0xffu) << LS));\n        b[s].lo = __funnelshift_r(b[s].lo, b[s].hi, len); b[s].hi = __funnelshift_r(b[s].hi, 0u, len); b[s].V -= len;\n        A[4 * j + i] = ce_sel(e, ce_prmt(L[2 * j + (i >> 1)], 0u, (i & 1) ? 0x3322u : 0x1100u));\n      }\n  }\n}\n// escapes (r6 walk, unchanged except the XOR field): A[r] ^= (nx & 0xff) << (7 + 16 * ((nx >> 10) & 1))\n// pw20: one step t (4 A registers) of ce_unit<ES, LS, 1>, identical operations in identical order (refill, prefetch for\n// step t + 1, 4 pairs), so a caller can decode and consume a unit step by step with 4 A registers live instead of 16\ntemplate <int ES, int LS>\n__device__ __forceinline__ void ce_step1(CeS& b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint32_t Lw0, uint32_t Lw1, int t, uint32_t* A) {\n  ce_refill(b, t == 0 ? ce_lds(ce_addr<ES>(rl, b.pb)) : b.nw);\n  if (t < 3) b.nw = ce_lds(ce_addr<ES>(rl, b.pb));\n#pragma unroll\n  for (int i = 0; i < 4; i++) {\n    const uint32_t len = ce_prmt(t0, t1, b.lo & 7u);\n    const uint32_t e = ce_lds(lut + ((b.lo & 0xffu) << LS));\n    b.lo = __funnelshift_r(b.lo, b.hi, len); b.hi = __funnelshift_r(b.hi, 0u, len); b.V -= len;\n    A[i] = ce_sel(e, ce_prmt((i >> 1) ? Lw1 : Lw0, 0u, (i & 1) ? 0x3322u : 0x1100u));\n  }\n}\n\n// pw12: per-warp private bulk-copy ring for W (V bit 3). V bits 4-5: slots NS = 2 << code; bits 6-7: chunks per slot\n// CU = 1 << code; bit 8: refill without fence.proxy.async (the slot\'s values are consumed by the decode, in program\n// order, before the __syncwarp and the refill; CUTLASS-style release). Lane 0 of each warp fills its own slots with cp.async.bulk (one copy per row tile and matrix, CU\n// contiguous 64-k chunks) on a per-slot mbarrier; the warp waits on it, reads its fragments with ld.shared.v4 at the\n// offsets r6\'s ld.global.v4 used, and lane 0 refills the slot after the warp has decoded its last chunk.\ntemplate <int FMT, int MT, int WR, int WK, int KU, int S, int RT, int XS, int V>\nstruct GL {\n  static constexpr int NL = FMT == 4 ? 2 : ((FMT & 1) ? 3 : 4), NA = (FMT == 2 || FMT == 3) ? 2 : 1, NW = WR * WK, NI = WR * RT * MT * 32;\n  // pw18 codec E v3 (FMT 4): V bits 22-23 = log2 substreams CK (1/2/4); bit 19 = ring 32 words per lane (else 16), split\n  // into ES = CED / CK slots per substream; bit 20 = LUT replicated per lane (32 KB, conflict-free); smem = per-warp ring\n  // (2048-aligned) + LUT, after the slab / reduction buffers\n  static constexpr int CK = 1 << ((V >> 22) & 3), CED = ((V >> 19) & 1) ? 32 : 16, CES = CED / CK;\n  static constexpr int CLUT = FMT == 4 ? (((V >> 20) & 1) ? 32768 : 1024) : 0;\n  static constexpr int CAL = CES * 128 > 2048 ? CES * 128 : 2048;  // ring alignment (ring_s | slot offset)\n  static constexpr int CRING = FMT == 4 ? NW * 32 * CED * 4 + CAL : 0;  // + CAL: alignment slack\n  static constexpr bool BK = (V & 8) != 0;\n  static constexpr int CU = BK ? 1 << ((V >> 6) & 3) : 1, G = KU / CU, NS0 = BK ? 2 << ((V >> 4) & 3) : 1;\n  static constexpr int NS = NS0 < G ? NS0 : G, SB = RT * NA * CU * NL * 512;\n  static constexpr int SLAB = XS == 1 ? WK * KU * MT * 8 * 128 : 0, REDB = (WK > 1 || S > 1) ? (WK + 1) * NI * 16 : 0;\n  static constexpr int BAR = BK ? ((NW * NS * 8 + 127) / 128) * 128 : 0, RING = BK ? NW * NS * SB : 0;\n  static constexpr int SMEM = SLAB + REDB + BAR + RING + CLUT + CRING;\n};\n__device__ __forceinline__ void gxwait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nGXW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra GXW;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\n__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv(G p) {\n  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,\n  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).\n  constexpr int LAD = (V >> 9) & 7;\n  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;\n  uint32_t sk = 0;\n  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;\n  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;\n  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring\n  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;\n  extern __shared__ __align__(16) uint8_t smem[];\n  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;\n  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow\n  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;\n  if constexpr (XZ) {\n    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x\n      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;\n      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);\n      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n      __threadfence(); __syncthreads();\n      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);\n      return;\n    }\n  }\n  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);\n  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;\n  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;\n  const __nv_bfloat16* xp[MT];\n#pragma unroll\n  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;\n  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];\n  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;\n  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");\n  auto ld = [&](int s, int u) {\n    if constexpr (!L::BK) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n#pragma unroll\n        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);\n    }\n    if (!XS && LX) {\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n  };\n  uint32_t bbar = 0, bring = 0;\n  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)\n    const uint32_t bar = bbar + slot * 8;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(L::SB) : "memory");\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),\n                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");\n  };\n  if constexpr (L::BK) {\n    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    bbar = s0 + w * L::NS * 8;\n    bring = s0 + L::BAR + w * L::NS * L::SB;\n    if (lane == 0) {\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bbar + k * 8));\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) bissue(k, k);\n    }\n    __syncwarp();\n  }\n  int tk = 0;\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag\n    if (w == 0) {\n      const int tile = bz * GX + bx, R = WR * RT * 16;\n      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);\n      if (by == 0 && !XZ) {\n        O* o = (O*)p.out + row0;\n        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n        __threadfence(); __syncwarp();\n        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);\n      }\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);\n  CeS ceb[CE ? L::CK : 1];\n  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;\n  const uint8_t* cgs = nullptr;\n  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table\n#pragma unroll\n    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};\n    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);\n    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);\n    const uint32_t s0 = __ldg(soff + gw);\n    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);\n    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)\n    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment\n    crl = cs0 + (w * 32 * L::CED + lane) * 4;\n    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);\n    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);\n    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);\n#pragma unroll\n    for (int k = 0; k < 3; k++) {\n#pragma unroll\n      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n    }\n    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);\n    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores\n    uint32_t lv[NE];\n#pragma unroll\n    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;\n#pragma unroll\n    for (int k = 0; k < NE; k++) {\n      const int x = threadIdx.x + k * NT;\n      if (x < 256) {\n        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry\n#pragma unroll\n          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);\n        } else sl[x] = lv[k];\n      }\n    }\n    __syncthreads();\n  }\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  if (XS == 1) {\n    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {\n      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),\n                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  }\n  uint32_t e = ~0u, nx = ~0u;\n  int ep = 0;\n  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }\n  if (XS == 1) __syncthreads();\n  float acc[RT][MT][NC][4];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++)\n#pragma unroll\n      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;\n  auto step = [&](const int u, const int s) {\n    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time\n      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");\n      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n      asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];\n      uint32_t B[MT][8];\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        uint4 b0, b1;\n        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n      }\n      if (u + ST < KU) ld(s, u + ST);\n      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++) {\n        uint32_t A4[4];\n        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);\n        uint32_t n3 = nx;  // this unit\'s escape run (warp-uniform), applied to step jj\'s registers\n        int e3 = ep;\n        while ((n3 >> 20) == (uint32_t)u) {\n          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {\n            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);\n#pragma unroll\n            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;\n          }\n          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;\n        }\n        if (jj == 3) { nx = n3; ep = e3; }\n#pragma unroll\n        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);\n      }\n      return;\n    }\n    uint32_t A[RT][NA][16], B[MT][8];\n    uint4 xd[XS == 2 ? MT : 1][2];\n    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++) {\n        uint4 qv[NL];\n        if constexpr (L::BK) {\n          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;\n          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);\n        } else {\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];\n        }\n        const uint4* q = qv;\n        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode\n#pragma unroll\n          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;\n        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed\n#pragma unroll\n          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n          asm volatile("cp.async.commit_group;\\n" ::: "memory");\n          asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);\n        } else if (C12) {\n          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;\n          if (V & 1) {\n            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          } else {\n            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }\n        }\n      }\n    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers\n      // multiplies every n8 token tile of the CTA in turn; tile n\'s x fragment is loaded at use (ld.global.nc, L1 shared\n      // by the CTA\'s row-tile warps); one accumulator per (row tile, token tile)\n      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");\n      if (u + ST < KU) ld(s, u + ST);\n      if ((C12 || CE) && LDEC) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n          while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n            if (lane == (int)((nx >> 15) & 31)) {\n              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n              for (int h = 0; h < NA; h++)\n#pragma unroll\n                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n            }\n            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n          }\n      }\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;\n        const uint4 b0 = gx(xq), b1 = gx(xq + 8);\n        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n        for (int q = 0; q < 4; q++)\n#pragma unroll\n          for (int j = 0; j < RT; j++)\n#pragma unroll\n            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);\n      }\n      return;\n    }\n    if constexpr (L::BK) {  // the slot\'s last chunk is decoded into registers: refill it with the group NS ahead\n      const int grp = u / L::CU;\n      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {\n        __syncwarp();\n        if (lane == 0) {\n          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // V bit 8: no proxy fence\n          bissue(grp % L::NS, grp + L::NS);\n        }\n      }\n    }\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      uint4 b0, b1;\n      if (XS == 1) {\n        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;\n        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));\n      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }\n      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n    }\n    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma\n#pragma unroll\n      for (int n = 0; n < MT; n++)\n#pragma unroll\n        for (int i = 0; i < 8; i++) sk ^= B[n][i];\n      if constexpr (LAD == 3) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n#pragma unroll\n          for (int h = 0; h < NA; h++)\n#pragma unroll\n            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];\n      }\n    }\n    if (u + ST < KU) ld(s, u + ST);\n    if ((C12 || CE) && LDEC) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n        while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n          if (lane == (int)((nx >> 15) & 31)) {\n            const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = CE ? (nx & 0xffu) << (7 + ((nx >> 10) & 1) * 16) : (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n            for (int h = 0; h < NA; h++)\n#pragma unroll\n              for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n          }\n          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n        }\n    }\n    if constexpr (LMMA) {\n#pragma unroll\n    for (int q = 0; q < 4; q++)\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);\n    }\n  };\n  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting\n#pragma unroll 1\n    for (int u0 = 0; u0 < KU; u0 += ST)\n#pragma unroll\n      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);\n  } else {\n#pragma unroll\n    for (int u = 0; u < KU; u++) step(u, u % ST);\n  }\n  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit\n    if constexpr (LAD == 4) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);\n    }\n    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);\n    return;\n  }\n  float4 f[RT][MT];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);\n#pragma unroll\n      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));\n    }\n  if (WK == 1 && S == 1) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);\n    return;\n  }\n  float4* cs = red + WK * NI;\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile\'s zero flag (H100 probe: 0.35 us under volatile + fence)\n    if (threadIdx.x == 0) {\n      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;\n      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout\n      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }\n    }\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done\n#endif\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = red[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);\n    if (S == 1) emit<O>(p, idx, row0, v, MT);\n    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster\n    else {\n      cs[idx] = v;\n      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot\n    }\n  }\n  if (S == 1) return;\n  if constexpr (((V >> 26) & 15) != 0) return;\n  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // release this thread\'s partial stores (lighter than __threadfence\'s fence.sc)\n    __syncthreads();\n    __shared__ int gxlast;\n    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n    __syncthreads();\n    if (!gxlast) return;\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // acquire the other CTAs\' partials\n    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n    for (int idx = threadIdx.x; idx < NI; idx += NT) {\n      if (!live(idx, MT, p.m)) continue;\n      float4 v = cs[idx];\n#pragma unroll\n      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));\n      emit<O>(p, idx, row0, v, MT);\n    }\n    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay\n  } else {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n  constexpr int PER = (NI + S - 1) / S;\n  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);\n  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v[S];\n#pragma unroll\n    for (int q = 0; q < S; q++) {\n      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));\n      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");\n    }\n#pragma unroll\n    for (int q = 1; q < S; q++) add4(v[0], v[q]);\n    emit<O>(p, idx, row0, v[0], MT);\n  }\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n#else\n  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];\n  __threadfence();\n  __syncthreads();\n  __shared__ int last;\n  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = __ldcg(wsp + idx);\n    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));\n    emit<O>(p, idx, row0, v, MT);\n  }\n  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;\n#endif\n  }\n}\n\n// Predicated format1 repair; source inputs are copied before any output write.\n__device__ __forceinline__ void gv_fix_pred(uint32_t (&a)[16],uint32_t r,uint32_t xr,int lane,uint32_t target,uint32_t hm){\n  asm volatile("{ .reg .b32 ri, mask; .reg .pred pl, pa, pr; mov.b32 ri, %16; mov.b32 mask, %17; setp.eq.u32 pl, %18, %19; setp.eq.and.u32 pa, %20, 0, pl; setp.eq.and.u32 pr, ri, 0, pa; @pr xor.b32 %0, %0, mask; setp.eq.and.u32 pr, ri, 1, pa; @pr xor.b32 %1, %1, mask; setp.eq.and.u32 pr, ri, 2, pa; @pr xor.b32 %2, %2, mask; setp.eq.and.u32 pr, ri, 3, pa; @pr xor.b32 %3, %3, mask; setp.eq.and.u32 pr, ri, 4, pa; @pr xor.b32 %4, %4, mask; setp.eq.and.u32 pr, ri, 5, pa; @pr xor.b32 %5, %5, mask; setp.eq.and.u32 pr, ri, 6, pa; @pr xor.b32 %6, %6, mask; setp.eq.and.u32 pr, ri, 7, pa; @pr xor.b32 %7, %7, mask; setp.eq.and.u32 pr, ri, 8, pa; @pr xor.b32 %8, %8, mask; setp.eq.and.u32 pr, ri, 9, pa; @pr xor.b32 %9, %9, mask; setp.eq.and.u32 pr, ri, 10, pa; @pr xor.b32 %10, %10, mask; setp.eq.and.u32 pr, ri, 11, pa; @pr xor.b32 %11, %11, mask; setp.eq.and.u32 pr, ri, 12, pa; @pr xor.b32 %12, %12, mask; setp.eq.and.u32 pr, ri, 13, pa; @pr xor.b32 %13, %13, mask; setp.eq.and.u32 pr, ri, 14, pa; @pr xor.b32 %14, %14, mask; setp.eq.and.u32 pr, ri, 15, pa; @pr xor.b32 %15, %15, mask; }" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7]), "+r"(a[8]), "+r"(a[9]), "+r"(a[10]), "+r"(a[11]), "+r"(a[12]), "+r"(a[13]), "+r"(a[14]), "+r"(a[15]) : "r"(r),"r"(xr),"r"(lane),"r"(target),"r"(hm));\n}\n\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\n__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv_predxor(G p) {\n  static_assert((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1), "GVpredxor only seven reviewed format1 templates");\n  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,\n  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).\n  constexpr int LAD = (V >> 9) & 7;\n  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;\n  uint32_t sk = 0;\n  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;\n  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;\n  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring\n  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;\n  extern __shared__ __align__(16) uint8_t smem[];\n  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;\n  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow\n  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;\n  if constexpr (XZ) {\n    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x\n      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;\n      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);\n      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n      __threadfence(); __syncthreads();\n      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);\n      return;\n    }\n  }\n  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);\n  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;\n  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;\n  const __nv_bfloat16* xp[MT];\n#pragma unroll\n  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;\n  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];\n  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;\n  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");\n  auto ld = [&](int s, int u) {\n    if constexpr (!L::BK) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n#pragma unroll\n        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);\n    }\n    if (!XS && LX) {\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n  };\n  uint32_t bbar = 0, bring = 0;\n  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)\n    const uint32_t bar = bbar + slot * 8;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(L::SB) : "memory");\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),\n                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");\n  };\n  if constexpr (L::BK) {\n    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    bbar = s0 + w * L::NS * 8;\n    bring = s0 + L::BAR + w * L::NS * L::SB;\n    if (lane == 0) {\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bbar + k * 8));\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) bissue(k, k);\n    }\n    __syncwarp();\n  }\n  int tk = 0;\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag\n    if (w == 0) {\n      const int tile = bz * GX + bx, R = WR * RT * 16;\n      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);\n      if (by == 0 && !XZ) {\n        O* o = (O*)p.out + row0;\n        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n        __threadfence(); __syncwarp();\n        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);\n      }\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);\n  CeS ceb[CE ? L::CK : 1];\n  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;\n  const uint8_t* cgs = nullptr;\n  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table\n#pragma unroll\n    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};\n    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);\n    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);\n    const uint32_t s0 = __ldg(soff + gw);\n    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);\n    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)\n    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment\n    crl = cs0 + (w * 32 * L::CED + lane) * 4;\n    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);\n    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);\n    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);\n#pragma unroll\n    for (int k = 0; k < 3; k++) {\n#pragma unroll\n      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n    }\n    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);\n    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores\n    uint32_t lv[NE];\n#pragma unroll\n    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;\n#pragma unroll\n    for (int k = 0; k < NE; k++) {\n      const int x = threadIdx.x + k * NT;\n      if (x < 256) {\n        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry\n#pragma unroll\n          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);\n        } else sl[x] = lv[k];\n      }\n    }\n    __syncthreads();\n  }\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  if (XS == 1) {\n    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {\n      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),\n                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  }\n  uint32_t e = ~0u, nx = ~0u;\n  int ep = 0;\n  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }\n  if (XS == 1) __syncthreads();\n  float acc[RT][MT][NC][4];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++)\n#pragma unroll\n      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;\n  auto step = [&](const int u, const int s) {\n    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time\n      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");\n      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n      asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];\n      uint32_t B[MT][8];\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        uint4 b0, b1;\n        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n      }\n      if (u + ST < KU) ld(s, u + ST);\n      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++) {\n        uint32_t A4[4];\n        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);\n        uint32_t n3 = nx;  // this unit\'s escape run (warp-uniform), applied to step jj\'s registers\n        int e3 = ep;\n        while ((n3 >> 20) == (uint32_t)u) {\n          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {\n            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);\n#pragma unroll\n            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;\n          }\n          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;\n        }\n        if (jj == 3) { nx = n3; ep = e3; }\n#pragma unroll\n        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);\n      }\n      return;\n    }\n    uint32_t A[RT][NA][16], B[MT][8];\n    uint4 xd[XS == 2 ? MT : 1][2];\n    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++) {\n        uint4 qv[NL];\n        if constexpr (L::BK) {\n          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;\n          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);\n        } else {\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];\n        }\n        const uint4* q = qv;\n        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode\n#pragma unroll\n          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;\n        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed\n#pragma unroll\n          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n          asm volatile("cp.async.commit_group;\\n" ::: "memory");\n          asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);\n        } else if (C12) {\n          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;\n          if (V & 1) {\n            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          } else {\n            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }\n        }\n      }\n    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers\n      // multiplies every n8 token tile of the CTA in turn; tile n\'s x fragment is loaded at use (ld.global.nc, L1 shared\n      // by the CTA\'s row-tile warps); one accumulator per (row tile, token tile)\n      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");\n      if (u + ST < KU) ld(s, u + ST);\n      if ((C12 || CE) && LDEC) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n          while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n            if (lane == (int)((nx >> 15) & 31)) {\n              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n              for (int h = 0; h < NA; h++)\n#pragma unroll\n                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n            }\n            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n          }\n      }\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;\n        const uint4 b0 = gx(xq), b1 = gx(xq + 8);\n        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n        for (int q = 0; q < 4; q++)\n#pragma unroll\n          for (int j = 0; j < RT; j++)\n#pragma unroll\n            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);\n      }\n      return;\n    }\n    if constexpr (L::BK) {  // the slot\'s last chunk is decoded into registers: refill it with the group NS ahead\n      const int grp = u / L::CU;\n      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {\n        __syncwarp();\n        if (lane == 0) {\n          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // V bit 8: no proxy fence\n          bissue(grp % L::NS, grp + L::NS);\n        }\n      }\n    }\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      uint4 b0, b1;\n      if (XS == 1) {\n        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;\n        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));\n      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }\n      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n    }\n    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma\n#pragma unroll\n      for (int n = 0; n < MT; n++)\n#pragma unroll\n        for (int i = 0; i < 8; i++) sk ^= B[n][i];\n      if constexpr (LAD == 3) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n#pragma unroll\n          for (int h = 0; h < NA; h++)\n#pragma unroll\n            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];\n      }\n    }\n    if (u + ST < KU) ld(s, u + ST);\n    if ((C12 || CE) && LDEC) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n        while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n          const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n          gv_fix_pred(A[j][0],r,xr,lane,(nx>>15)&31,hm);\n          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n        }\n    }\n    if constexpr (LMMA) {\n#pragma unroll\n    for (int q = 0; q < 4; q++)\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);\n    }\n  };\n  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting\n#pragma unroll 1\n    for (int u0 = 0; u0 < KU; u0 += ST)\n#pragma unroll\n      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);\n  } else {\n#pragma unroll\n    for (int u = 0; u < KU; u++) step(u, u % ST);\n  }\n  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit\n    if constexpr (LAD == 4) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);\n    }\n    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);\n    return;\n  }\n  float4 f[RT][MT];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);\n#pragma unroll\n      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));\n    }\n  if (WK == 1 && S == 1) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);\n    return;\n  }\n  float4* cs = red + WK * NI;\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile\'s zero flag (H100 probe: 0.35 us under volatile + fence)\n    if (threadIdx.x == 0) {\n      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;\n      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout\n      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }\n    }\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done\n#endif\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = red[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);\n    if (S == 1) emit<O>(p, idx, row0, v, MT);\n    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster\n    else {\n      cs[idx] = v;\n      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot\n    }\n  }\n  if (S == 1) return;\n  if constexpr (((V >> 26) & 15) != 0) return;\n  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // release this thread\'s partial stores (lighter than __threadfence\'s fence.sc)\n    __syncthreads();\n    __shared__ int gxlast;\n    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n    __syncthreads();\n    if (!gxlast) return;\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // acquire the other CTAs\' partials\n    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n    for (int idx = threadIdx.x; idx < NI; idx += NT) {\n      if (!live(idx, MT, p.m)) continue;\n      float4 v = cs[idx];\n#pragma unroll\n      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));\n      emit<O>(p, idx, row0, v, MT);\n    }\n    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay\n  } else {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n  constexpr int PER = (NI + S - 1) / S;\n  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);\n  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v[S];\n#pragma unroll\n    for (int q = 0; q < S; q++) {\n      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));\n      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");\n    }\n#pragma unroll\n    for (int q = 1; q < S; q++) add4(v[0], v[q]);\n    emit<O>(p, idx, row0, v[0], MT);\n  }\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n#else\n  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];\n  __threadfence();\n  __syncthreads();\n  __shared__ int last;\n  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = __ldcg(wsp + idx);\n    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));\n    emit<O>(p, idx, row0, v, MT);\n  }\n  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;\n#endif\n  }\n}\n\n\n__global__ void p1zero(uint4* o, int n16) {  // P1 (V bit 28): the PDL primary, lets the gv grid launch at once\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.launch_dependents;\\n");\n#endif\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) o[i] = make_uint4(0u, 0u, 0u, 0u);\n}\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\nstatic int64_t gvl(const G& p, cudaStream_t st, int occ) {\n  constexpr int NI = WR * RT * MT * 32;\n  auto k = gv<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;\n  if constexpr ((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1)) {\n    const bool pooler = p.N == 4096 && p.K == 8192 && ((MT == 1 && (p.m == 1 || p.m == 8)) || (MT == 2 && p.m == 16));\n    const bool unpooler = MT == 2 && p.N == 8192 && p.K == 4096 && p.m == 16;\n    if (pooler || unpooler) k = gv_predxor<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;\n  }\n  if (p.N % (16 * WR * RT) || p.K != S * WK * KU * 64 || p.m < 1) return -1;\n  const size_t sm = (XS == 1 ? (size_t)WK * KU * MT * 8 * 128 : 0) + ((WK > 1 || S > 1) ? (size_t)(WK + 1) * NI * 16 : 0)\n                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::BAR + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::RING)\n                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CLUT + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CRING);\n  static bool once = false;\n  if (!once) {\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    if ((V >> 17) & 1) { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 0); cudaGetLastError(); }  // pw16\n    if (S > 8) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaGetLastError(); }\n    once = true;\n  }\n  static int cc = 0;\n  if (!cc) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev); }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((p.m + 8 * MT - 1) / (8 * MT), p.N / (16 * WR * RT), S + (((V >> 29) & 1) ? 1 : 0)); cfg.blockDim = dim3(WR * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  const bool clu = S > 1 && cc >= 9 && !(V & 4) && !((V >> 26) & 15);  // pw11: V bit 2 = global last-arriver reduction, no cluster\n  if (occ == 2) { cudaFuncAttributes fa; if (cudaFuncGetAttributes(&fa, k) != cudaSuccess) { cudaGetLastError(); return -1; } return fa.numRegs; }  // pw14\n  if (occ) {  // pw11: how many CTAs of this launch can be co-resident (clusters: cudaOccupancyMaxActiveClusters)\n    int n = 0;\n    if (clu) {\n      at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1;\n      if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) { cudaGetLastError(); return -1; }\n      return (int64_t)n * S;\n    }\n    int dev, sms; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, WR * WK * 32, sm) != cudaSuccess) { cudaGetLastError(); return -1; }\n    return (int64_t)n * sms;\n  }\n  if (clu) { at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1; }\n  if constexpr (((V >> 28) & 1) != 0) {\n    const int n16 = (int)(((size_t)p.m * p.N * sizeof(typename std::conditional<FMT == 2 || FMT == 3, float, __nv_bfloat16>::type)) / 16);\n    p1zero<<<(n16 + 255) / 256 < 8 ? (n16 + 255) / 256 : 8, 256, 0, st>>>((uint4*)p.out, n16);\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;\n  }\n  const cudaError_t r = cudaLaunchKernelEx(&cfg, k, p);\n  if (r != cudaSuccess) cudaGetLastError();\n  return (int64_t)r;\n}\n\n// FP32 router, small m: CTA = R full rows (no cross-CTA reduction), 512 threads split K, fp32 weights read once\ntemplate <int M, int R, int NT = 512>\n__global__ void __launch_bounds__(NT) rr(const float4* W, const __nv_bfloat16* x, float* out, int m, int N, int K) {\n  __shared__ float red[NT / 32][R * M];\n  const int t = threadIdx.x, lane = t & 31, w = t >> 5, K4 = K >> 2, row0 = blockIdx.x * R;\n  constexpr int NI = 2048 / NT;  // float4 per thread per row (K = 8192)\n  float4 wv[R][NI];\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int i = 0; i < NI; i++) { const uint4 u = gnc(W + (size_t)(row0 + r) * K4 + t + i * NT); wv[r][i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }\n  float acc[R][M];\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int q = 0; q < M; q++) acc[r][q] = 0.f;\n#pragma unroll\n  for (int i = 0; i < NI; i++)\n#pragma unroll\n    for (int q = 0; q < M; q++) {\n      if (q < m) {\n        const uint2 xv = __ldg((const uint2*)(x + (size_t)q * K) + t + i * NT);\n        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&xv.x), b = __bfloat1622float2(*(const __nv_bfloat162*)&xv.y);\n#pragma unroll\n        for (int r = 0; r < R; r++) acc[r][q] = fmaf(wv[r][i].w, b.y, fmaf(wv[r][i].z, b.x, fmaf(wv[r][i].y, a.y, fmaf(wv[r][i].x, a.x, acc[r][q]))));\n      }\n    }\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int q = 0; q < M; q++) {\n      float v = acc[r][q];\n#pragma unroll\n      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);\n      if (lane == 0) red[w][r * M + q] = v;\n    }\n  __syncthreads();\n  if (t < R * M && t % M < m) {\n    float v = 0.f;\n#pragma unroll\n    for (int i = 0; i < NT / 32; i++) v += red[i][t];\n    out[(size_t)(t % M) * N + row0 + t / M] = v;\n  }\n}\n\n// ---------------------------------------------------------------- pw22: router m = 128 / 256 as a split-K GEMM\n// out[tok][n] (fp32) = sum_k x[tok][k] (hi[n][k] + lo[n][k]), hi / lo = the BF16 split of the FP32 router weights, both\n// products accumulated in fp32 by the same mma.sync (as SGLang above 8 tokens). CTA (n tile of BN, K split of KR, token\n// block of 128): every x row slice (128 x KR) and hi / lo row slice (BN x KR) is requested up front with 16-B cp.async\n// into XOR-swizzled smem (16-B chunk c of row r at r*KR*2 + ((c ^ (r & 7)) << 4): ldmatrix rows hit distinct banks),\n// one wait, then KR/16 k16 steps of ldmatrix.x4 + mma.sync m16n8k16 (A = x rows, B = W rows: both K-major). 8 warps:\n// warp w owns tokens 32 (w & 3) .. +31 and n 0.5 BN (w >> 2) .. +0.5 BN. Rows >= m are zero-filled (src-size 0).\n// RED 0: red.global.add.v2.f32 into an output zeroed by the caller (a memset node in the same graph);\n// RED 1: fp32 partial to a workspace slot, per-(token block, n tile) counter, the last arriving CTA sums the KS slots.\n__device__ __forceinline__ void rs_cpa(uint32_t dst, const void* src, uint32_t sz) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");\n}\n__device__ __forceinline__ void rs_ldm4(uint32_t a, uint32_t* r) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));\n}\n__device__ __forceinline__ void rs_red2(float* a, float x, float y) {\n  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\\n" :: "l"(a), "f"(x), "f"(y) : "memory");\n}\ntemplate <int BN, int KR, int RED>\n__global__ void __launch_bounds__(256, 1) rsk(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,\n                                            float4* ws, int* cnt, int m, int N, int K) {\n  constexpr int TOK = 128, CH = KR / 8, WN = BN / 2, NT8 = WN / 8, RB = KR * 2;\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOK * RB, sl = sh + BN * RB;\n  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;\n  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOK;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n  for (int i = tid; i < TOK * CH; i += 256) {\n    const int r = i / CH, c = i - r * CH, tok = t0 + r;\n    rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);\n  }\n  for (int i = tid; i < BN * CH; i += 256) {\n    const int r = i / CH, c = i - r * CH;\n    const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;\n    const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);\n    rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);\n  }\n  asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  __syncthreads();\n  const int wt = w & 3, wn = w >> 2;\n  float acc[2][NT8][4];\n#pragma unroll\n  for (int i = 0; i < 2; i++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;\n  const int ar = lane & 15, ac = lane >> 4;                 // A: row (lane & 15) of the m16 tile, k chunk + (lane >> 4)\n  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;  // B: n row of the n16 pair, k chunk + (j & 1)\n#pragma unroll 4\n  for (int q = 0; q < KR / 16; q++) {\n    uint32_t a[2][4];\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++) {\n      const int r = wt * 32 + mi * 16 + ar, c = 2 * q + ac;\n      rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);\n    }\n#pragma unroll\n    for (int h = 0; h < 2; h++)\n#pragma unroll\n      for (int nb = 0; nb < NT8 / 2; nb++) {\n        const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;\n        uint32_t b[4];\n        rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);\n#pragma unroll\n        for (int mi = 0; mi < 2; mi++) {\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n            : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])\n            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n            : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])\n            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));\n        }\n      }\n  }\n  if constexpr (RED == 0) {\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++)\n#pragma unroll\n      for (int j = 0; j < NT8; j++) {\n        const int tok = t0 + wt * 32 + mi * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;\n        if (tok < m) rs_red2(out + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);\n        if (tok + 8 < m) rs_red2(out + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);\n      }\n  } else {\n    constexpr int NF = 2 * NT8 * 32 * 8;  // float4 fragments per CTA partial (8 warps)\n    float4* slot = ws + ((size_t)(tb * NTL + nt) * KS + ks) * NF;\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++)\n#pragma unroll\n      for (int j = 0; j < NT8; j++) __stcg(slot + ((w * 2 + mi) * NT8 + j) * 32 + lane, make_float4(acc[mi][j][0], acc[mi][j][1], acc[mi][j][2], acc[mi][j][3]));\n    __threadfence();\n    __syncthreads();\n    __shared__ int last;\n    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;\n    __syncthreads();\n    if (!last) return;\n    __threadfence();\n    const float4* base = ws + (size_t)(tb * NTL + nt) * KS * NF;\n    for (int i = tid; i < NF; i += 256) {\n      float4 v = __ldcg(base + i);\n      for (int k2 = 1; k2 < KS; k2++) { const float4 u = __ldcg(base + (size_t)k2 * NF + i); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n      const int l = i & 31, f = i >> 5, j = f % NT8, mi = (f / NT8) & 1, ww = f / NT8 / 2;\n      const int tok = t0 + (ww & 3) * 32 + mi * 16 + (l >> 2), n = n0 + (ww >> 2) * WN + j * 8 + 2 * (l & 3);\n      if (tok < m) { out[(size_t)tok * N + n] = v.x; out[(size_t)tok * N + n + 1] = v.y; }\n      if (tok + 8 < m) { out[(size_t)(tok + 8) * N + n] = v.z; out[(size_t)(tok + 8) * N + n + 1] = v.w; }\n    }\n    if (tid == 0) cnt[tb * NTL + nt] = 0;  // self-cleaning for graph replay\n  }\n}\n// ---------------------------------------------------------------- pw23: pipelined router split-K (rsk2)\n// rsk with (1) the K slice loaded in NSTG commit groups, all issued up front; stage s is multiplied after\n// cp.async.wait_group(NSTG - 1 - s) + a CTA barrier, so the mma of stage s overlaps the landing of s + 1 ..;\n// (2) TOKS = 128 or 256 tokens per CTA: at m = 256 one CTA holds both 128-token blocks and every ldmatrix\'d W fragment\n// feeds MI = TOKS / 64 m16 tiles per warp (the W chain is not doubled); (3) RED 0 = red.add into an output zeroed by a\n// memset node; RED 2 = red.add into a persistent fp32 workspace (zero at prepare), then per output tile a counter: the\n// CTA that completes the tile copies it ws -> out and re-zeroes its ws tile and the counter (self-cleaning).\ntemplate <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>\n__global__ void __launch_bounds__(256, MINB) rsk2(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,\n                                                 float* ws, int* cnt, int m, int N, int K) {\n  constexpr int CH = KR / 8, CS = CH / NSTG, WN = BN / 2, NT8 = WN / 8, RB = KR * 2, MI = TOKS / 64, QS = KR / 16 / NSTG;\n  static_assert(CH % NSTG == 0 && NT8 % 2 == 0, "stages / n tiles");\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOKS * RB, sl = sh + BN * RB;\n  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;\n  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOKS;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {  // stage s = 16-B chunks [s CS, (s + 1) CS) of every row\n    for (int i = tid; i < TOKS * CS; i += 256) {\n      const int r = i / CS, c = s * CS + i - (i / CS) * CS, tok = t0 + r;\n      rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);\n    }\n    for (int i = tid; i < BN * CS; i += 256) {\n      const int r = i / CS, c = s * CS + i - (i / CS) * CS;\n      const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;\n      const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);\n      rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);\n    }\n    asm volatile("cp.async.commit_group;\\n" ::: "memory");\n  }\n  const int wt = w & 3, wn = w >> 2;\n  float acc[MI][NT8][4];\n#pragma unroll\n  for (int i = 0; i < MI; i++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;\n  const int ar = lane & 15, ac = lane >> 4;\n  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {\n    if (s == 0) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG - 1) : "memory");\n    else if (s == 1) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG > 1 ? NSTG - 2 : 0) : "memory");\n    else if (s == 2) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG > 2 ? NSTG - 3 : 0) : "memory");\n    else asm volatile("cp.async.wait_group 0;\\n" ::: "memory");\n    __syncthreads();\n#pragma unroll 2\n    for (int qq = 0; qq < QS; qq++) {\n      const int q = s * QS + qq;\n      uint32_t a[MI][4];\n#pragma unroll\n      for (int mi = 0; mi < MI; mi++) {  // warp wt owns tokens 32 wt .. of each 128-token block: mi = (block, m16)\n        const int r = (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + ar, c = 2 * q + ac;\n        rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);\n      }\n#pragma unroll\n      for (int h = 0; h < 2; h++)\n#pragma unroll\n        for (int nb = 0; nb < NT8 / 2; nb++) {\n          const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;\n          uint32_t b[4];\n          rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);\n#pragma unroll\n          for (int mi = 0; mi < MI; mi++) {\n            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n              : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])\n              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));\n            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n              : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])\n              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));\n          }\n        }\n    }\n  }\n  float* dst = RED == 0 ? out : ws;\n#pragma unroll\n  for (int mi = 0; mi < MI; mi++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) {\n      const int tok = t0 + (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;\n      if (tok < m) rs_red2(dst + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);\n      if (tok + 8 < m) rs_red2(dst + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);\n    }\n  if constexpr (RED == 2) {  // the CTA completing this (token block, n tile) copies it to out and re-zeroes it\n    __threadfence();\n    __syncthreads();\n    __shared__ int last;\n    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;\n    __syncthreads();\n    if (!last) return;\n    __threadfence();\n    const int rows = min(TOKS, m - t0);\n    for (int i = tid; i < rows * (BN / 4); i += 256) {\n      const int r = i / (BN / 4), c4 = i - r * (BN / 4);\n      float4* src = (float4*)(ws + (size_t)(t0 + r) * N + n0) + c4;\n      const float4 v = __ldcg(src);\n      __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));\n      ((float4*)(out + (size_t)(t0 + r) * N + n0))[c4] = v;\n    }\n    if (tid == 0) cnt[tb * NTL + nt] = 0;\n  }\n}\ntemplate <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>\nstatic int rs2_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float* ws, long long wsn, int* cnt, int cntn,\n                  int m, int N, int K, cudaStream_t st) {\n  constexpr int SM = (TOKS + 2 * BN) * KR * 2;\n  if (N % BN || K % KR || m < 1) return -4;\n  const int TB = (m + TOKS - 1) / TOKS, KS = K / KR, NTL = N / BN;\n  if (RED == 2 && ((long long)TB * TOKS * N > wsn || TB * NTL > cntn)) return -5;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(rsk2<BN, KR, NSTG, TOKS, RED, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  rsk2<BN, KR, NSTG, TOKS, RED, MINB><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);\n  return (int)cudaGetLastError();\n}\n// variant: 0 = pw22\'s rs64k32 (in-run reference); 5-11 = rsk2 (see RSP in the Python part)\ntemplate <int BN, int KR, int RED>\nstatic int rs_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,\n                 int m, int N, int K, cudaStream_t st) {\n  constexpr int SM = (128 + 2 * BN) * KR * 2;\n  if (N % BN || K % KR || m < 1) return -4;\n  const int TB = (m + 127) / 128, KS = K / KR, NTL = N / BN;\n  if (RED == 1 && ((long long)TB * NTL * KS * (BN / 16) * 2 * 32 * 8 > wsn || TB * NTL > cntn)) return -5;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(rsk<BN, KR, RED>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  rsk<BN, KR, RED><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);\n  return (int)cudaGetLastError();\n}\nint rs_launch(int v, const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,\n              int m, int N, int K, cudaStream_t st) {\n  switch (v) {\n    case 0: return rs_go<64, 256, 0>(x, hi, lo, out, ws, wsn, cnt, cntn, m, N, K, st);\n    case 5: return rs2_go<64, 256, 4, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 6: return rs2_go<64, 256, 2, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 7: return rs2_go<64, 128, 2, 128, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 8: return rs2_go<64, 256, 4, 128, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 9: return rs2_go<64, 256, 4, 256, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 10: return rs2_go<64, 128, 2, 256, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 11: return rs2_go<64, 256, 4, 256, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n  }\n  return -2;\n}\n\n// pr_ldg: G CTAs x 256 threads, every 16-B load of the CTA\'s share issued at launch (NL per thread, ld.global.nc\n// .L1::no_allocate), then RED 0: nothing; 1: 64 fp32 atomicAdds per CTA into a zeroed 8 KB output; 2: cluster-8 DSMEM\n// sum of 64 floats per CTA, rank 0 writes. pr_blk: G CTAs, one lane issues the CTA\'s share as CHK-byte cp.async.bulk\n// copies on one mbarrier at launch, then waits.\ntemplate <int NL, int RED>\n__global__ void __launch_bounds__(256) pr_ldg(const uint4* buf, long long n16, float* out, uint32_t* sink) {\n  const long long T = (long long)gridDim.x * 256, t = (long long)blockIdx.x * 256 + threadIdx.x;\n  uint4 v[NL];\n#pragma unroll\n  for (int i = 0; i < NL; i++) { const long long j = t + (long long)i * T; v[i] = j < n16 ? gnc(buf + j) : make_uint4(0u, 0u, 0u, 0u); }\n  uint32_t a = 0;\n#pragma unroll\n  for (int i = 0; i < NL; i++) a ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;\n  if constexpr (RED == 1) {\n    __shared__ uint32_t sa[256];\n    sa[threadIdx.x] = a;\n    __syncthreads();\n    if (threadIdx.x < 64) atomicAdd(out + (blockIdx.x * 64 + threadIdx.x) % 2048, (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u));\n  } else if constexpr (RED == 2) {\n    __shared__ float red[64];\n    __shared__ uint32_t sa[256];\n    sa[threadIdx.x] = a;\n    __syncthreads();\n    if (threadIdx.x < 64) red[threadIdx.x] = (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u);\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n    uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    if (rk == 0 && threadIdx.x < 64) {\n      float s = 0.f;\n      const uint32_t la = (uint32_t)__cvta_generic_to_shared(red + threadIdx.x);\n#pragma unroll\n      for (int q = 0; q < 8; q++) {\n        uint32_t ra; float f;\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(la), "r"(q));\n        asm volatile("ld.shared::cluster.f32 %0, [%1];\\n" : "=f"(f) : "r"(ra) : "memory");\n        s += f;\n      }\n      out[(blockIdx.x / 8 * 64 + threadIdx.x) % 2048] = s;\n    }\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  }\n  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;\n}\ntemplate <int CHK>\n__global__ void __launch_bounds__(32) pr_blk(const uint8_t* buf, long long per, uint32_t* sink) {\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem), bar = sb + (uint32_t)per;\n  if (threadIdx.x == 0) {\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bar));\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"((uint32_t)per) : "memory");\n    for (long long o = 0; o < per; o += CHK)\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   :: "r"(sb + (uint32_t)o), "l"(buf + blockIdx.x * per + o), "r"(CHK), "r"(bar) : "memory");\n  }\n  __syncwarp();\n  asm volatile("{\\n.reg .pred p;\\nPRB_W:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\\n@!p bra PRB_W;\\n}\\n" :: "r"(bar) : "memory");\n  uint32_t a; asm volatile("ld.shared.u32 %0, [%1];\\n" : "=r"(a) : "r"(sb + threadIdx.x * 4));\n  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;\n}\n// kind: 0-3 ldg NL 16 / 8 / 4 / 2 (no reduction), 4 ldg NL 8 + red, 5 ldg NL 8 + cluster-8 DSMEM, 6 bulk 8 KB, 7 bulk 16 KB\nint pr_launch(int kind, int G, const void* buf, long long bytes, float* out, uint32_t* sink, cudaStream_t st) {\n  const long long n16 = bytes / 16;\n  switch (kind) {\n    case 0: pr_ldg<16, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 1: pr_ldg<8, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 2: pr_ldg<4, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 3: pr_ldg<2, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 4: pr_ldg<8, 1><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 5: {\n      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(G); cfg.blockDim = dim3(256); cfg.stream = st;\n      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;\n      at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;\n      if (cudaLaunchKernelEx(&cfg, pr_ldg<8, 2>, (const uint4*)buf, n16, out, sink) != cudaSuccess) { cudaGetLastError(); return -3; }\n      break;\n    }\n    case 6: case 7: {\n      const long long per = bytes / G;\n      const int chk = kind == 6 ? 8192 : 16384;\n      if (per % chk || per > 200 * 1024) return -4;\n      auto k = kind == 6 ? pr_blk<8192> : pr_blk<16384>;\n      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)per + 64) != cudaSuccess) { cudaGetLastError(); return -6; }\n      k<<<G, 32, (int)per + 64, st>>>((const uint8_t*)buf, per, sink);\n      break;\n    }\n    default: return -2;\n  }\n  return (int)cudaGetLastError();\n}\nint64_t rrrun(int64_t inst, torch::Tensor W, torch::Tensor x, torch::Tensor out) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const float4* w = (const float4*)W.data_ptr(); const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr(); float* o = out.data_ptr<float>();\n  if (K != 8192) return -1;\n  switch (inst) {\n    case 0: if (m > 1) return -1; rr<1, 1><<<N, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 1: if (m > 1) return -1; rr<1, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 2: if (m > 8) return -1; rr<8, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 3: if (m > 8) return -1; rr<8, 4><<<N / 4, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 4: if (m > 1) return -1; rr<1, 1, 256><<<N, 256, 0, st>>>(w, xp, o, m, N, K); break;\n    case 5: if (m > 1) return -1; rr<1, 2, 256><<<N / 2, 256, 0, st>>>(w, xp, o, m, N, K); break;\n    case 6: if (m > 1) return -1; rr<1, 1, 1024><<<N, 1024, 0, st>>>(w, xp, o, m, N, K); break;\n    case 7: if (m > 1) return -1; rr<1, 2, 1024><<<N / 2, 1024, 0, st>>>(w, xp, o, m, N, K); break;\n    default: return -2;\n  }\n  const cudaError_t r = cudaGetLastError();\n  return (int64_t)r;\n}\n\nstatic int64_t gvgo(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U, int O) {\n  G p;\n  p.W = (const uint4*)W.data_ptr(); p.W2 = (const uint4*)W2.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = out.data_ptr();\n  p.esc = (const uint32_t*)esc.data_ptr(); p.ws = (float4*)ws.data_ptr(); p.cnt = cnt.data_ptr<int>();\n  p.m = x.size(0); p.K = x.size(1); p.N = out.size(1); p.KC = p.K / 64;\n  p.T0 = (uint32_t)(T & 0xffffffff); p.T1 = (uint32_t)((uint64_t)T >> 32); p.U0 = (uint32_t)(U & 0xffffffff); p.U1 = (uint32_t)((uint64_t)U >> 32);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int occ = O;\n  switch (inst) {\n@@CASES@@\n  }\n  return -2;\n}\nint64_t gvrun(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 0);\n}\nint64_t gvocc(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 1);\n}\nint64_t prrun(int64_t kind, int64_t G, torch::Tensor buf, torch::Tensor out, torch::Tensor sink) {\n  return (int64_t)pr_launch((int)kind, (int)G, buf.data_ptr(), (long long)buf.numel() * buf.element_size(), out.data_ptr<float>(),\n                            (uint32_t*)sink.data_ptr(), at::cuda::getCurrentCUDAStream());\n}\nint64_t rsrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {\n  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0)) return -10;\n  return (int64_t)rs_launch((int)v, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)hi.data_ptr(), (const __nv_bfloat16*)lo.data_ptr(),\n                            out.data_ptr<float>(), (float4*)ws.data_ptr(), (long long)(ws.numel() / 4), cnt.data_ptr<int>(), (int)cnt.numel(),\n                            (int)x.size(0), (int)out.size(1), (int)x.size(1), at::cuda::getCurrentCUDAStream());\n}\nint64_t gvregs(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 2);\n}\n'
    _0, _1, _01 = ((0,), (1,), (0, 1))
    GVC = {('qkv_gate', 1): [((2, 16, 8, 1, 1, 2), _1), ((1, 8, 16, 1, 1, 0), _1), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,)), ((1, 4, 16, 2, 1, 0), _01), ((1, 4, 8, 4, 1, 0), _1)], ('qkv_gate', 2): [((2, 8, 16, 1, 1, 0, 2), _1), ((1, 4, 16, 2, 1, 0), _1), ((1, 4, 8, 4, 1, 2), (1, 3)), ((1, 4, 16, 2, 1, 2), _01), ((1, 4, 16, 2, 1, 2, 1), _1), ((1, 4, 8, 4, 1, 2, 1), _1), ((2, 16, 8, 1, 1, 2), (3,)), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,))], ('qkv_gate', 4): [((1, 8, 16, 1, 1, 2), _01), ((1, 4, 16, 2, 1, 2), _01), ((2, 4, 16, 2, 1, 2), _1), ((1, 4, 8, 4, 1, 2, 1), _01), ((1, 4, 8, 4, 1, 2), _1), ((1, 4, 16, 2, 1, 2, 1), _1)], ('o', 1): [((1, 8, 2, 1, 1, 0), _1), ((1, 8, 2, 1, 1, 0), _0), ((2, 4, 4, 1, 1, 0), _1), ((1, 4, 4, 1, 1, 0), _1)], ('o', 2): [((1, 8, 2, 1, 1, 0), _1), ((1, 8, 2, 1, 1, 0), _0), ((1, 8, 2, 1, 1, 2), _1), ((2, 4, 4, 1, 1, 0), _1), ((2, 4, 4, 1, 1, 2), _1), ((1, 4, 4, 1, 1, 2, 1), _1)], ('o', 4): [((1, 4, 4, 1, 1, 2), _01), ((2, 4, 4, 1, 1, 2), _01), ((1, 8, 2, 1, 1, 0), _1), ((1, 4, 4, 1, 1, 2, 1), _01), ((1, 8, 2, 1, 1, 2), _1), ((1, 8, 2, 1, 1, 2, 1), _1)], ('pooler', 1): [((2, 16, 8, 1, 1, 0), (3,)), ((2, 8, 16, 1, 1, 0), _1), ((2, 8, 16, 1, 1, 0), _0), ((1, 8, 16, 1, 1, 0), _1)], ('pooler', 2): [((2, 8, 16, 1, 1, 0), _1), ((2, 8, 16, 1, 1, 0), _0), ((1, 8, 16, 1, 1, 2), _1), ((1, 8, 16, 1, 1, 0), _1)], ('pooler', 4): [((1, 8, 16, 1, 1, 2), _0), ((1, 8, 16, 1, 1, 2), _1), ((1, 4, 16, 2, 1, 2), _1), ((2, 4, 16, 2, 1, 2), _1)], ('unpooler_s', 1): [((1, 16, 4, 1, 1, 0), _0), ((1, 16, 4, 1, 1, 0), _1), ((1, 8, 2, 4, 1, 0), _1), ((1, 8, 4, 2, 1, 0), _1), ((1, 16, 4, 1, 1, 2), _1)], ('unpooler', 2): [((1, 4, 16, 1, 1, 2), _1), ((1, 4, 16, 1, 1, 2), _0), ((1, 4, 16, 1, 1, 0), _1), ((1, 8, 8, 1, 1, 0), _1)], ('unpooler', 4): [((1, 4, 16, 1, 1, 2), _1), ((1, 4, 16, 1, 1, 2), _0), ((2, 4, 16, 1, 1, 2), _1), ((1, 8, 8, 1, 1, 2), _1)], ('router', 1): [((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), _0)], ('router', 2): [((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), _0), ((1, 8, 2, 8, 1, 0), (1 << 26,)), ((1, 8, 2, 8, 1, 0), (1 << 13,)), ((1, 8, 4, 4, 1, 0), _0), ((2, 8, 2, 8, 1, 0), _0)], ('router', 4): [((1, 4, 2, 16, 1, 0), _0), ((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), (1 << 26,)), ((1, 4, 4, 8, 1, 0), _0)]}
    PROVEN_GV = {('qkv_gate', 1): '1.1.1.2.16.8.1.1.2.1', ('qkv_gate', 8): '1.1.1.2.16.8.1.1.2.1', ('qkv_gate', 16): '1.2.2.2.8.16.1.1.0.1', ('qkv_gate', 32): 'v12', ('o', 1): '1.1.2.1.8.2.1.1.0.1', ('o', 8): '1.1.2.1.8.2.1.1.0.1', ('o', 16): '1.2.2.1.8.2.1.1.0.1', ('o', 32): 'v12', ('pooler', 1): '1.1.1.2.16.8.1.1.0.3', ('pooler', 8): '1.1.1.2.16.8.1.1.0.3', ('pooler', 16): '1.2.2.2.8.16.1.1.0.1', ('pooler', 32): '1.4.2.1.8.16.1.1.2.0', ('unpooler', 1): '1.1.2.1.16.4.1.1.0.0', ('unpooler', 8): '1.1.2.1.16.4.1.1.0.1', ('unpooler', 16): '1.2.2.1.4.16.1.1.2.1', ('unpooler', 32): '1.4.2.1.4.16.1.1.2.1', ('router', 1): 'rr6', ('router', 8): '2.1.2.1.8.2.8.1.0.0', ('router', 16): '2.2.2.1.8.2.8.1.0.0', ('router', 32): '2.4.2.1.4.2.16.1.0.0'}
    FORCE_GX = {('unpooler', 8)}
    PROVEN_GX = {('unpooler', 1): 'uk-s4x', ('unpooler', 8): 'uk-s4x', ('router', 8): 'rk-s16w8x', ('router', 16): 'rk-s16w8z', ('router', 32): 'rk-s8z'}
    PROVEN_RQ32 = {('qkv_gate', 32): 't32s6hze-k7', ('qkv_gate', 16): 't16s4hze-k7', ('o', 32): 't32s6hze-k2', ('pooler', 32): 't32s7hze-k4', ('unpooler', 32): 't32s6hze-k2'}
    GVRB = []
    GVB = {1: 1, 8: 1, 16: 2, 32: 4}

    def _gvst(geo):
        if len(geo) == 7:
            return geo[6]
        wr, wk, ku, s, rt, xs = geo
        return 1 if wr * wk >= 32 else 3 if xs == 1 and rt == 1 else 2

    def _gvinst():
        out = []
        for (key, mt), geos in GVC.items():
            for k, (geo, vs) in enumerate(geos):
                if key == 'router':
                    out.append((2, mt, _gvst(geo)) + geo[:6] + (0,))
                    continue
                out += [(1, mt, _gvst(geo)) + geo[:6] + (v,) for v in vs] + ([(0, mt, _gvst(geo)) + geo[:6] + (0,)] if k == 0 else [])
        return list(dict.fromkeys(out))
    GX = True
    GXP = []
    GX11 = False
    for _ms, _xs in (((1, 8), 0), ((16, 32), 2)):
        for _wr in (9, 8):
            for _ab, _v in (('a', 1), ('b', 5)):
                if _ab == 'a':
                    continue
                _ms2 = tuple((m_ for m_ in _ms if not (_wr == 8 and m_ == 32)))
                if _ms2:
                    GXP.append(('gx-q%d%s' % (16 * _wr, _ab), 'qkv_gate', _ms2, (1, _wr, 1, 16, 8, 1, _xs), _v))
    for _ab, _v in (('a', 1), ('b', 5)):
        if _ab == 'b':
            GXP.append(('gx-q144%s-s' % _ab, 'qkv_gate', (32,), (1, 9, 1, 16, 8, 1, 1), _v))
        GXP.append(('gx-p128%s' % _ab, 'pooler', (16,), (1, 8, 2, 16, 4, 1, 2), _v))
        GXP.append(('gx-p128%s-s' % _ab, 'pooler', (32,), (1, 8, 2, 16, 4, 1, 1), _v))
        GXP.append(('gx-u128%s' % _ab, 'unpooler', (16,), (1, 8, 2, 16, 2, 1, 2), _v))
        GXP.append(('gx-u128%s-s' % _ab, 'unpooler', (32,), (1, 8, 2, 16, 2, 1, 1), _v))
    GXP.append(('gx-o64-s', 'o', (16, 32), (1, 4, 4, 4, 1, 1, 1), 1))
    GXP.append(('gx-r12g8', 'router', (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5))
    if not GX11:
        GXP = []

    def _bv(v, ns, cu=1, fence=False):
        return v | 8 | {2: 0, 4: 1, 8: 2, 16: 3}[ns] << 4 | {1: 0, 2: 1, 4: 2}[cu] << 6 | (0 if fence else 256)
    GB = True
    for _nm, _ly, _ms, _g, _v, _vars in (('q', 'qkv_gate', (1, 8), (1, 1, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1))), ('q144b', 'qkv_gate', (1, 8), (1, 9, 1, 16, 8, 1, 0), 5, ((8, 1),)), ('q', 'qkv_gate', (16,), (1, 1, 4, 8, 4, 1, 2, 1), 1, ((4, 1), (8, 1))), ('q144b', 'qkv_gate', (16, 32), (1, 9, 1, 16, 8, 1, 2), 5, ((8, 1),)), ('q', 'qkv_gate', (32,), (1, 1, 4, 16, 2, 1, 2, 1), 1, ((4, 1), (8, 1))), ('o', 'o', (1, 8), (1, 1, 8, 2, 1, 1, 0), 0, ((4, 1),)), ('o', 'o', (16,), (1, 1, 8, 2, 1, 1, 0), 1, ((4, 1),)), ('o64-s', 'o', (16, 32), (1, 4, 4, 4, 1, 1, 1), 1, ((4, 1),)), ('p', 'pooler', (1, 8), (1, 2, 16, 8, 1, 1, 0), 3, ((4, 1),)), ('p16w', 'pooler', (1, 8, 16), (1, 2, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1), (4, 2))), ('p', 'pooler', (32,), (1, 1, 8, 16, 1, 1, 2), 1, ((4, 1), (8, 1))), ('p128b', 'pooler', (16, 32), (1, 8, 2, 16, 4, 1, 2), 5, ((4, 1),)), ('u', 'unpooler', (1, 8), (1, 1, 16, 4, 1, 1, 0), 1, ((4, 1),)), ('u', 'unpooler', (16,), (1, 1, 4, 16, 1, 1, 2), 1, ((4, 1), (8, 1))), ('u', 'unpooler', (32,), (1, 1, 4, 16, 1, 1, 2), 0, ((4, 1), (8, 1))), ('u128b', 'unpooler', (16, 32), (1, 8, 2, 16, 2, 1, 2), 5, ((4, 1),)), ('r', 'router', (1, 8, 16), (2, 1, 8, 2, 8, 1, 0), 0, ((4, 1),)), ('r', 'router', (32,), (2, 1, 4, 2, 16, 1, 0), 0, ((4, 1),)), ('r12g8', 'router', (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5, ((4, 1),))):
        for _ns, _cu in _vars if GB else ():
            continue
            GXP.append(('gb-%s-n%d%s' % (_nm, _ns, 'c%d' % _cu if _cu > 1 else ''), _ly, _ms, _g, _bv(_v, _ns, _cu)))
    GE = False
    _ER, _EK2, _EK4 = (1 << 20, 1 << 22, 2 << 22)
    _GEG = {('qkv_gate', 1): (4, 1, 8, 16, 1, 1, 0), ('qkv_gate', 8): (4, 1, 8, 16, 1, 1, 0), ('qkv_gate', 16): (4, 1, 8, 16, 1, 1, 0), ('pooler', 1): (4, 2, 8, 16, 1, 1, 0), ('pooler', 8): (4, 2, 8, 16, 1, 1, 0), ('pooler', 16): (4, 2, 8, 16, 1, 1, 0), ('unpooler', 1): (4, 1, 4, 16, 1, 1, 0), ('unpooler', 8): (4, 1, 4, 16, 1, 1, 0), ('unpooler', 16): (4, 1, 4, 16, 1, 1, 2)}
    _GEV = (('', 0), ('r', _ER), ('r-k2', _ER | _EK2), ('r-k4', _ER | _EK4))
    _GEN = {'qkv_gate': 'q', 'pooler': 'p512', 'unpooler': 'u'}
    GEP = [('ge-%s%s' % (_GEN[ly] if not (ly == 'unpooler' and m <= 8) else 'u16', sfx), ly, (m,), g, 1 | b | (2 << 12 if ly == 'qkv_gate' else 0)) for (ly, m), g in _GEG.items() for sfx, b in _GEV if not (ly != 'unpooler' and m == 16 and b & 3 << 22)] if GE else []
    _EL = 1 << 24
    GEPL = [('ge-l%s' % nm, ly, (m,), g, 1 | 2 | 1024 // nt << 12 | _EL) for nm, ly, g, nt in (('p1k', 'pooler', (4, 2, 16, 8, 1, 1, 0, 1), 1024), ('p16', 'pooler', (4, 1, 16, 8, 1, 1, 0, 1), 512), ('q16', 'qkv_gate', (4, 1, 16, 8, 1, 1, 0, 1), 512), ('q8', 'qkv_gate', (4, 1, 8, 16, 1, 1, 0, 1), 256), ('u8', 'unpooler', (4, 1, 8, 8, 1, 1, 0, 1), 256)) for m in (1, 8)] if GE else []
    GEP += GEPL
    GXP += GEP
    _ZF, _PZ, _XZ = (1 << 27, 1 << 28, 1 << 29)
    GRD = []
    for _nm, _g, _ms, _vs in (('rk-s8', (2, 1, 8, 2, 8, 1, 0, 2), (8, 16, 32), 'z'), ('rk-s16w8', (2, 1, 8, 1, 16, 1, 0, 1), (8, 16, 32), 'z'), ('rk-s16w8', (2, 1, 8, 1, 16, 1, 0, 1), (8, 16), 'x'), ('rk-s32', (2, 1, 4, 1, 32, 1, 0, 1), (8, 16), 'x'), ('rk-s16w16', (2, 1, 16, 1, 8, 1, 0, 1), (8,), 'z')):
        for _c in _vs:
            GRD.append((_nm + _c, 'router', _ms, _g, {'z': _ZF, 'x': _XZ, 'p': _PZ}[_c]))
    for _nm, _ly, _g, _vs in (('uk-s4', 'unpooler', (1, 1, 8, 2, 4, 1, 0, 2), 'zx'), ('uk-s4w4', 'unpooler', (1, 1, 4, 4, 4, 1, 0, 4), 'x')):
        for _c in _vs:
            GRD.append((_nm + _c, _ly, (1, 8), _g, 1 | {'z': _ZF, 'x': _XZ}[_c]))
    GXP += GRD
    GXP += [('q144k16', 'qkv_gate', (1, 8), (1, 1, 16, 8, 1, 1, 2), 1 | 2 << 12)]
    GL_P = (1, 2, 16, 8, 1, 1, 0)
    GL_P4 = (1, 1, 8, 16, 1, 1, 2)
    GL_Q = (1, 1, 8, 16, 1, 1, 0)
    GL_Q4 = (1, 1, 4, 16, 2, 1, 2, 1)
    GLAD = [('pooler', 1, GL_P, 3 | 1 << 9, 'L0'), ('pooler', 1, GL_P, 3 | 4 << 9, 'L3'), ('qkv_gate', 1, GL_Q, 1 | 1 << 9, 'L0'), ('qkv_gate', 1, GL_Q, 1 | 4 << 9, 'L3')]
    GLAD += [(ly, 4, g, 1 | k << 9, 'L%d' % (k - 1)) for ly, g in (('pooler', GL_P4), ('qkv_gate', GL_Q4)) for k in (1, 2, 3, 4)]
    GLAD += [('pooler', 4, GL_P4, 1 | 4 << 12, 'cap64'), ('pooler', 4, GL_P4, 1 | 1 << 12, 'cap255'), ('qkv_gate', 4, GL_Q4, 1 | 1 << 12, 'cap255'), ('pooler', 4, GL_P4, 1 | 8 | 2 << 4 | 256 | 1 << 9, 'L0-bulk8')]
    GLAD = []
    for _nm, _ly, _m, _g, _v in (('p', 'pooler', 16, (1, 2, 8, 16, 1, 1, 0), 1), ('p', 'pooler', 32, (1, 1, 8, 16, 1, 1, 2), 1), ('u', 'unpooler', 16, (1, 1, 4, 16, 1, 1, 2), 1), ('u', 'unpooler', 32, (1, 1, 4, 16, 1, 1, 2), 0), ('q', 'qkv_gate', 16, (1, 1, 4, 8, 4, 1, 2, 1), 1), ('q', 'qkv_gate', 32, (1, 1, 4, 16, 2, 1, 2, 1), 1)):
        for _sfx, _b in ():
            GXP.append(('gc-%s%s' % (_nm, _sfx), _ly, (_m,), _g, _v | _b))

    def _gxinst(geo7, v, bm):
        fmt, wr, wk, ku, s, rt, xs = geo7[:7]
        return (fmt, GVB.get(bm, 16), geo7[7] if len(geo7) > 7 else _gvst((wr, wk, ku, s, rt, xs)), wr, wk, ku, s, rt, xs, v)
    GVI = list(dict.fromkeys(_gvinst() + [_gxinst(g, v, bm) for _, _, ms, g, v in GXP for bm in ms] + [_gxinst(g, v, {1: 1, 2: 16, 4: 32}[mt]) for _, mt, g, v, _ in GLAD]))
    _gvmod = None

    def _gvext():
        nonlocal _gvmod
        if _gvmod is None:
            cases = '\n'.join(('    case %d: return gvl<%s>(p, st, occ);' % (i, ','.join(map(str, c))) for i, c in enumerate(GVI)))
            _gvmod = _prep_inline('gvp45_predxor_v2_%x' % (hash(tuple(GVI)) & 4294967295), cpp_sources='int64_t gvrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvocc(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvregs(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t rrrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rsrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t prrun(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor);', cuda_sources=GVCU.replace('@@CASES@@', cases), functions=['gvrun', 'gvocc', 'gvregs', 'rrrun', 'rsrun', 'prrun'], extra_cuda_cflags=['-O3', '-lineinfo'], verbose=False)
        return _gvmod
    _OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
    _SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))

    def _c12(fr, dv=1):
        T, KC = fr.shape[:2]
        dev = fr.device
        b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 65535
        h7, sg = (b >> 8 & 127, b >> 15)
        win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
        B = int(win.argmax())
        d = h7 - B
        inw = (d >= 0) & (d < 8)
        d = torch.where(inw, d, 0).long()
        C = (d << torch.tensor(_OS[dv], device=dev) | sg.long() << torch.tensor(_SS[dv], device=dev)).sum(-1)
        C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
        lo = (b & 255).to(torch.uint8)
        p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
        data = torch.stack((p0, p1, p2), 2).contiguous()
        ei = (~inw).nonzero()
        esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
        tab = B * 16843009 if dv else sum((B + i << 8 * i for i in range(8)))
        if not torch.equal(_unc12(data, tab, esc, dv), b):
            return None
        return (data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc)

    def _unc12(data, tab, esc, dv):
        T, KC = data.shape[:2]
        dev = data.device
        w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 4294967295
        L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
        C = w[:, :, 2].permute(0, 1, 3, 2)
        off = C[..., None] >> torch.tensor(_OS[dv], device=dev) & 7
        sgn = C[..., None] >> torch.tensor(_SS[dv], device=dev) & 1
        tb = torch.tensor([tab >> 8 * i & 255 for i in range(8)], device=dev)
        hi = ((tab & 255) + off if dv else tb[off]) | sgn << 7
        lob = L.permute(0, 1, 2, 4, 3)[..., None] >> 8 * torch.arange(4, device=dev) & 255
        val = hi << 8 | lob.reshape(T, KC, 4, 32, 8)
        if len(esc):
            t, c, j, l, vv, x = esc.t()
            val[t, c, j, l, vv] ^= x << 8
        return val.int()

    def _gvesc(esc, T, geo):
        wr, wk, ku, s, rt, xs = geo
        gx, nw = (T // (wr * rt), wr * wk)
        out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=esc.device)
        e = esc[esc[:, 0] < T]
        if len(e):
            t, c, j, l, v, x, h = e.t()
            gw = (c // (wk * ku) * gx + t // (wr * rt)) * nw + c // ku % wk * wr + t // rt % wr
            seq = c % ku * rt + t % rt
            o = torch.argsort(gw * 4096 + seq)
            gw, ent = (gw[o], (seq << 20 | l << 15 | j * 4 + v // 2 << 11 | v % 2 << 10 | h << 9 | x)[o])
            rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
            if int(rank.max()) >= 32:
                return None
            out[gw * 32 + rank] = ent
        return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

    def _bk(m):
        return 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m == 128 else 256 if m == 256 else 0

    def _tm(fn, flush, it=15):
        g = _capture(fn)
        ts = _replay({'a': g}, it)['a']
        ts.sort()
        return ts[len(ts) // 2]

    def _tmp(fn, base, flush, it=15):
        ratio, bmed, cmed, ov = _paired(fn, base, max(2, it // 2))
        _LAST[0] = (ratio, bmed, cmed, ov)
        return bmed / ratio

    def _gvok(st, plan, exact, w, mr):
        ext, n, K = (_gvext(), exact.shape[0], exact.shape[1])
        mm = (8 if plan[0] in (1002, 1003) else 1) if plan[0] >= 1000 else 8 * GVI[plan[0]][1]
        dt = exact.dtype
        eye = torch.eye(K, dtype=torch.bfloat16, device=w.device).view(K // mm, mm, K)
        got = torch.empty((K // mm, mm, n), dtype=dt, device=w.device)
        for i in range(K // mm):
            if _gvcall(st, plan, eye[i], got[i]):
                return False
        if not torch.equal(got.view(K, n), exact.t()):
            return False
        x = torch.randn((max(mm, mr), K), device=w.device).to(torch.bfloat16)
        out = torch.empty((max(mm, mr), n), dtype=dt, device=w.device)
        _gvcall(st, plan, x, out)
        ref = x.double() @ w.double().T
        return bool(torch.isfinite(out).all()) and float((out.double() - ref).norm() / ref.norm()) < (2e-05 if dt == torch.float32 else 0.004)
    RRB = {1: (6, 7)}

    def _name(i):
        return 'rr%d' % (i - 1000) if i >= 1000 else '.'.join(map(str, GVI[i]))

    def _gvcall(st, p, x, out):
        if 0 <= p[0] < 1000 and GVI[p[0]][9] >> 26 & 1:
            out.zero_()
        if 0 <= p[0] < 1000 and GVI[p[0]][9] >> 27 & 5:
            c = st.setdefault('p1cnt', {}).get(p[0])
            if c is None:
                c = st['p1cnt'][p[0]] = torch.zeros((2048,), dtype=torch.int32, device=x.device)
            return _gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st['gvws'], c, p[3], p[6])
        if p[0] == -7:
            return _rscall(st, p, x, out)
        if p[0] >= 1000:
            return _gvext().rrrun(p[0] - 1000, p[1], x, out)
        return _gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st['gvws'], st['gvcnt'], p[3], p[6])

    def _gvprep(st, flush):
        dev = flush.device
        st['gvws'] = torch.zeros((1 << 24,), dtype=torch.float32, device=dev)
        st['gvcnt'] = torch.zeros((1 << 16,), dtype=torch.int32, device=dev)
        noesc = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
        st['gvlog'] = []
        ok = {}
        z = torch.zeros(1, device=dev)
        off = _tm(lambda: z.zero_(), flush, 31)
        for layer in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router'):
            hl = layer == 'router'
            if not _NCR(layer, [bm_ for bm_, _mt in list(GVB.items()) + (GVRB if hl else [])]):
                continue
            frs = list(st[layer]) if hl else [st[layer][0]]
            css = [[_c12(f, dv) for f in frs] if GVC12 and (not hl) else [None] for dv in (0, 1)]
            c12 = all((c is not None for cs in css for c in cs))
            if c12:
                esc = torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(css[1])])
                st.setdefault('gvc12', {})[layer] = (css, esc)
            Tf, KC = frs[0].shape[:2]
            w = st[layer + '_raw']
            for bm, mt in list(GVB.items()) + (GVRB if hl else []):
                if not _NC(layer, bm):
                    continue
                key = 'unpooler_s' if layer == 'unpooler' and bm <= 8 else layer
                n = 1024 if key == 'unpooler_s' else Tf * 16
                T, wn = (n // 16, w[:n])
                exact = wn.to(torch.bfloat16).float() + (wn - wn.to(torch.bfloat16).float()).to(torch.bfloat16).float() if hl else wn
                cands = []
                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):
                    if not c12 and k and (not hl):
                        break
                    if geo[1] * geo[2] * geo[3] != KC or T % (geo[0] * geo[4]):
                        continue
                    e = _gvesc(esc, T, geo[:6]) if c12 else noesc
                    for v in vs if c12 else (0,):
                        fmt = 1 if c12 else 2 if hl else 0
                        i = GVI.index((fmt, mt, _gvst(geo)) + geo[:6] + (v,))
                        if e is None:
                            continue
                        cs = css[v & 1]
                        src = [c[0] for c in cs] if fmt & 1 else frs
                        plan = (i, src[0], e, cs[0][1] if fmt & 1 else 0, n, src[-1], cs[-1][1] if fmt & 1 else 0)
                        if (i, n, bm > 8 * mt) not in ok:
                            ok[i, n, bm > 8 * mt] = _gvok(st, plan, exact, wn, bm)
                        if ok[i, n, bm > 8 * mt]:
                            cands.append(plan)
                for i in RRB.get(bm, ()) if hl else ():
                    plan = (1000 + i, wn.contiguous(), noesc, 0, n, wn, 0)
                    if (plan[0], n, 0) not in ok:
                        ok[plan[0], n, 0] = _gvok(st, plan, wn, wn, bm)
                    if ok[plan[0], n, 0]:
                        cands.append(plan)
                x = torch.randn((bm, KC * 64), device=dev).to(torch.bfloat16)
                dt = torch.float32 if hl else torch.bfloat16
                out = torch.empty((bm, n), dtype=dt, device=dev)
                v12 = lambda: _v12(x, layer, n, st)
                t12 = _tm(v12, flush)
                res = [(layer, bm, 'v12', t12 - off)]
                pv = PROVEN_GV.get((layer, bm))
                prov = next((p for p in cands if _name(p[0]) == pv), None)
                refn, refp, refmed, reffn = ('v12', None, t12, v12)
                cands2, done = ([], set())
                if prov is not None:
                    done.add(id(prov))
                    tp = _tmp(lambda: _gvcall(st, prov, x, out), v12, flush)
                    res.append((layer, bm, _name(prov[0]), tp - off))
                    rn, rm, isp = _refsel(_name(prov[0]), tp, 'v12', t12, GWIN)
                    if isp:
                        refn, refp, refmed, reffn = (rn, prov, rm, lambda: _gvcall(st, prov, x, out))
                    else:
                        cands2.append((_name(prov[0]), prov, t12 / tp))
                for p in cands:
                    if id(p) in done:
                        continue
                    us = _tmp(lambda: _gvcall(st, p, x, out), reffn, flush)
                    res.append((layer, bm, _name(p[0]), us - off))
                    cands2.append((_name(p[0]), p, refmed / us))
                bp = _pickrule((refn, refp, refmed), cands2, GVMARGIN)
                best = (bp[2], bp[1])
                st['gvlog'] += res
                if best[1] is not None:
                    st['gv'][layer, bm] = best[1]
    _mod = None
    LTCPP = "\n// ---------------------------------------------------------------- cuBLASLt with an algorithm picked in prepare()\n// layout bit 0: row-major descriptors with x as A (else column-major, W as A); bit 1: W pre-transposed [K, N] (packed)\n// algorithm handle = layout * 100000 + index into that plan's list (heuristic results, then configs added by lt_add)\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cublasLt.h>\n#include <map>\n#include <tuple>\n#include <vector>\nstruct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> algos; };\nstatic cublasLtHandle_t g_lt = nullptr;\nstatic void* g_ltws = nullptr;\nstatic const size_t LTWS = 64ull << 20;\nstatic std::map<std::tuple<int, int, int, int, int>, LtPlan> g_plans;\nstatic cublasLtHandle_t lth() { if (!g_lt) { cublasLtCreate(&g_lt); cudaMalloc(&g_ltws, LTWS); } return g_lt; }\nstatic LtPlan& ltplan(int m, int n, int k, int f32, int lay) {\n  auto key = std::make_tuple(m, n, k, f32, lay);\n  auto it = g_plans.find(key);\n  if (it != g_plans.end()) return it->second;\n  lth();\n  const bool row = lay & 1, pk = lay & 2;\n  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;\n  LtPlan p;\n  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);\n  cublasOperation_t ta = !row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));\n  if (row) {\n    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, m, k, k);\n    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k);\n    cublasLtMatrixLayoutCreate(&p.c, ct, m, n, n);\n    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;\n    for (auto d : {p.a, p.b, p.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));\n  } else {\n    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k);\n    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);\n    cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n);\n  }\n  cublasLtMatmulPreference_t pref;\n  cublasLtMatmulPreferenceCreate(&pref);\n  size_t ws = LTWS;\n  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));\n  p.algos.resize(32);\n  int cnt = 0;\n  if (cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 32, p.algos.data(), &cnt) != CUBLAS_STATUS_SUCCESS) cnt = 0;\n  p.algos.resize(cnt);\n  cublasLtMatmulPreferenceDestroy(pref);\n  return g_plans.emplace(key, p).first->second;\n}\nint64_t lt_algos(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay) { return (int64_t)ltplan(m, n, k, f32, lay).algos.size(); }\nstd::vector<int64_t> lt_caps(int64_t f32, int64_t id) {\n  cublasLtMatmulAlgo_t a;\n  std::vector<int64_t> r;\n  if (cublasLtMatmulAlgoInit(lth(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,\n                             f32 ? CUDA_R_32F : CUDA_R_16BF, f32 ? CUDA_R_32F : CUDA_R_16BF, (int)id, &a) != CUBLAS_STATUS_SUCCESS) return r;\n  for (auto cap : {CUBLASLT_ALGO_CAP_TILE_IDS, CUBLASLT_ALGO_CAP_STAGES_IDS}) {\n    size_t bytes = 0;\n    cublasLtMatmulAlgoCapGetAttribute(&a, cap, nullptr, 0, &bytes);\n    std::vector<uint32_t> v(bytes / 4);\n    if (bytes) cublasLtMatmulAlgoCapGetAttribute(&a, cap, v.data(), bytes, &bytes);\n    r.push_back((int64_t)v.size());\n    for (auto x : v) r.push_back(x);\n  }\n  for (auto cap : {CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK}) {\n    uint32_t v = 0; size_t w = 0;\n    cublasLtMatmulAlgoCapGetAttribute(&a, cap, &v, sizeof(v), &w);\n    r.push_back(v);\n  }\n  return r;\n}\nstatic bool ltset(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {\n  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }\n  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;\n}\n// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID}\nint64_t lt_add(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay, std::vector<int64_t> cfg) {\n  if (cfg.size() != 9) return -1;\n  LtPlan& p = ltplan(m, n, k, f32, lay);\n  cublasLtMatmulAlgo_t a;\n  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;\n  if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS) return -1;\n  for (int i = 1; i < 9; i++) if (!ltset(a, i, cfg[i]) && cfg[i]) return -1;\n  if (cfg[2] > 1 && cfg[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;\n  uint64_t fl = 0; size_t w = 0;\n  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &w) != CUBLAS_STATUS_SUCCESS) return -1;\n  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F || (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)) return -1;\n  cublasLtMatmulHeuristicResult_t r{};\n  if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > LTWS) return -1;\n  r.algo = a;\n  p.algos.push_back(r);\n  return lay * 100000 + (int64_t)p.algos.size() - 1;\n}\nstd::vector<int64_t> lt_cfg(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t code) {\n  LtPlan& p = ltplan(m, n, k, f32, code / 100000);\n  std::vector<int64_t> r;\n  const auto& a = p.algos.at(code % 100000).algo;\n  for (int i = 0; i < 9; i++) {\n    size_t w = 0;\n    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }\n    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }\n  }\n  return r;\n}\nint64_t lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, int64_t n, int64_t code) {\n  const int m = x.size(0), k = x.size(1), f32 = out.scalar_type() == torch::kFloat32, lay = (int)(code / 100000);\n  LtPlan& p = ltplan(m, (int)n, k, f32, lay);\n  const float alpha = 1.f, beta = 0.f;\n  const void* wp = (lay & 2) ? wt.data_ptr() : w.data_ptr();\n  const void* a = (lay & 1) ? x.data_ptr() : wp;\n  const void* b = (lay & 1) ? wp : x.data_ptr();\n  const auto& al = p.algos.at(code % 100000);\n  return (int64_t)cublasLtMatmul(g_lt, p.op, &alpha, a, p.a, b, p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,\n                 &al.algo, g_ltws, LTWS, at::cuda::getCurrentCUDAStream());\n}\n"
    RTR = True
    GV = True
    GVC12 = True
    GVMARGIN = 0.97
    TUNE = True
    V6 = False

    def _big():
        pr = torch.cuda.get_device_properties(0)
        sm = getattr(pr, 'shared_memory_per_block_optin', None)
        return sm >= 180000 if sm else (pr.major, pr.minor) in ((9, 0), (10, 0))

    def _ext():
        nonlocal _mod
        if _mod is None:
            wpc = 16 if _big() else 8
            _mod = _prep_inline('skinny_v20_%d' % wpc + ''.replace('-', '_').replace('=', ''), cpp_sources=LTCPP + 'void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run2(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run3(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);', cuda_sources=CUDA, functions=['run', 'run2', 'run3', 'lt_algos', 'lt_mm', 'lt_caps', 'lt_add', 'lt_cfg'], extra_cuda_cflags=['-O3', '--use_fast_math', '-lineinfo', '-DWPC=%d' % wpc] + ([] if _big() else ['-DNSG=4']) + [], extra_ldflags=_ltflags(), verbose=False)
        return _mod

    def _ltflags():
        import glob, os
        try:
            import nvidia.cublas as nc
            d = os.path.join(list(nc.__path__)[0], 'lib')
        except Exception:
            d = os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'lib64')
        so = sorted(glob.glob(os.path.join(d, 'libcublasLt.so*')))
        return ['-L' + d, '-l:' + os.path.basename(so[0]) if so else '-lcublasLt', '-Wl,-rpath,' + d]

    def _tune(st, flush):
        ext = _ext()
        tm = lambda fn, it=12: _tm(fn, flush, it)
        dev = flush.device
        jobs = []
        for layer, (N, K) in (('qkv_gate', (2304, 8192)), ('o', (8192, 1024)), ('pooler', (4096, 8192)), ('unpooler', (8192, 4096))):
            for m in (1, 8, 16, 32, 128, 256):
                if _cublas(layer, m) and _NC(layer, m):
                    jobs.append((layer, m, 1024 if layer == 'unpooler' and m <= 8 else N, K, st[layer + '_raw'], st.get(layer + '_t'), torch.bfloat16))
        for m in (128, 256):
            if _NC('router', m):
                jobs.append(('router', m, 512, 8192, st['router_hl'], st['router_hl_t'], torch.float32))
        t0 = time.time()
        for layer, m, n, K, W, Wt, dt in jobs:
            x = torch.randn((m, K), device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=dt, device=dev)
            ref = torch.mm(x.float(), W[:n].float().T)
            f32 = int(dt == torch.float32)
            torch_fn = (lambda: torch.mm(x, W[:n].T, out_dtype=dt)) if f32 else lambda: torch.mm(x, W[:n].T)
            ok = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c) == 0 and _close(out, ref)
            run = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c)
            if m < 128 or not LTSEARCH or Wt is None:
                best = (tm(torch_fn), -1)
                for i in range(ext.lt_algos(m, n, K, f32, 0)):
                    if ok(i):
                        best = min(best, (tm(lambda: run(i)), i))
                if best[1] >= 0:
                    st['lt'][layer, m] = best[1]
                continue
            st['lt'][layer, m] = _ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0)
    LTSEARCH = True
    LTBUDGET = 8.0
    LTW = {'qkv_gate': 1.6, 'o': 0.3, 'pooler': 1.0, 'unpooler': 0.7, 'router': 1.6}
    _LTSEED = [(2, [66, 17, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 18, 1, 0, 0, 3, 35, 0, 5]), (3, [66, 20, 1, 0, 0, 4, 35, 0, 2]), (0, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 4, 35, 0, 2]), (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 1, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 0, 35, 0, 4]), (2, [66, 18, 1, 0, 0, 4, 35, 0, 2]), (3, [66, 18, 1, 0, 0, 2, 35, 0, 5]), (3, [66, 18, 1, 0, 0, 5, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 2, 35, 0, 5]), (2, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 18, 1, 0, 0, 6, 35, 0, 5])]

    def _close(out, ref):
        torch.cuda.synchronize()
        return bool(torch.isfinite(out).all()) and float((out.float() - ref).norm() / ref.norm()) < 0.01

    def _ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0):
        if not _LTDONE and (not _LT0):
            _LT0.append(time.time())
        t0 = _LT0[0]
        order = [(l, mm) for l in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router') for mm in (128, 256) if _NC(l, mm)]
        wsum = sum((LTW[l] for l, _ in order))
        dl = t0 + LTBUDGET * sum((LTW[l] for l, mm in order[:order.index((layer, m)) + 1])) / wsum
        njob = wsum / LTW[layer]
        tried, res = (set(), [])

        def tryc(code):
            if code < 0 or code in tried:
                return
            tried.add(code)
            if ok(code):
                res.append((_tm(lambda: run(code), flush, 5), code))

        def addc(lay, cfg):
            c = ext.lt_add(m, n, K, f32, lay, cfg)
            if c >= 0:
                cfg2 = tuple(ext.lt_cfg(m, n, K, f32, c))
                if (lay, cfg2) in seen:
                    return
                seen.add((lay, cfg2))
                tryc(c)
        seen = set()
        t_torch = _tm(torch_fn, flush, 9)
        for lay in range(4):
            for i in range(min(ext.lt_algos(m, n, K, f32, lay), 8)):
                seen.add((lay, tuple(ext.lt_cfg(m, n, K, f32, lay * 100000 + i))))
                tryc(lay * 100000 + i)
        for lay, cfg in _LTSEED:
            addc(lay, cfg)
        caps = ext.lt_caps(f32, 66)
        if caps:
            nt = caps[0]
            tiles = caps[1:1 + nt]
            ns = caps[1 + nt]
            stages = caps[2 + nt:2 + nt + ns]
            cmax, ksup, swz = (caps[2 + nt + ns], caps[3 + nt + ns], caps[4 + nt + ns])
            stg = [35] if 35 in stages else stages[:1] or [0]
            for lay in (2, 0, 3, 1):
                for tile in tiles:
                    if time.time() > dl - 0.4 * LTBUDGET / njob:
                        break
                    for cl in (2, 5):
                        addc(lay, [66, tile, 1, 0, 0, 0, stg[0], 0, cl])
            res.sort()
            for _, code in res[:4]:
                if time.time() > dl:
                    break
                lay, cfg = (code // 100000, list(ext.lt_cfg(m, n, K, f32, code)))
                if cfg[0] != 66:
                    continue
                for cu in range(min(cmax, 7) + 1):
                    for cl in (0, 2, 3, 4, 5, 6):
                        if time.time() > dl:
                            break
                        addc(lay, cfg[:5] + [cu] + cfg[6:8] + [cl])
                if ksup:
                    for sk in (2, 3, 4):
                        addc(lay, cfg[:2] + [sk, 2] + cfg[4:])
                for sg in stages[::max(1, len(stages) // 6)]:
                    if time.time() > dl:
                        break
                    addc(lay, cfg[:6] + [sg] + cfg[7:])
        res.sort()
        best = (t_torch, -1)
        for _, code in res[:3]:
            a = _tm(lambda: run(code), flush, 15)
            t_torch = min(t_torch, _tm(torch_fn, flush, 15))
            if a < best[0]:
                best = (a, code)
        if best[1] >= 0 and best[0] > t_torch * 0.99:
            best = (t_torch, -1)
        _LTDONE.append((layer, m))
        cfg = 'torch' if best[1] < 0 else '%d:%s' % (best[1] // 100000, '.'.join(map(str, ext.lt_cfg(m, n, K, f32, best[1]))))
        return best[1] if best[1] >= 0 else None
    _LTDONE, _LT0 = ([], [])

    def _cublas(layer, m):
        return layer != 'router' and (m > 1 or layer == 'o') and (not (layer == 'unpooler' and m == 1))

    def _pack(w):
        N, K = w.shape
        W = w.view(N // 16, 16, K // 64, 4, 4, 4)
        lo, hi = (W[:, :8], W[:, 8:])
        fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
        return fr.permute(0, 2, 4, 1, 3, 5).contiguous()

    def _prepare_full(weights):
        st = {}
        if weights['qkv_gate'].device.type != 'cuda':
            return {'cpu': True, 'raw': dict(weights)}
        rqt = _rqstart() if RQ else None
        rqt2 = _rqstart(RQPROD2, _rqmod2, _rqthr2, 'rq32') if RQ and RQS else None
        _thr = {}
        import threading
        for nm_, fn_ in (('gv', _gvext), ('flush', _flushext)):

            def _bg(fn_=fn_):
                try:
                    fn_()
                except Exception:
                    pass
            _thr[nm_] = threading.Thread(target=_bg, daemon=True)
            _thr[nm_].start()
        for k, w in weights.items():
            if k == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                st[k] = (_pack(hi), _pack(lo))
                st['router_hl_t'] = torch.cat((hi, lo)).t().contiguous()
                st['router_hl'] = torch.cat((hi, lo)).contiguous()
            else:
                st[k] = (_pack(w), None)
                st[k + '_t'] = w.t().contiguous()
            st[k + '_raw'] = w
        dev = weights['qkv_gate'].device
        st['ws'] = torch.zeros((256 * 8192,), dtype=torch.float32, device=dev)
        st['cnt'] = torch.zeros((8 * 512,), dtype=torch.int32, device=dev)
        st['none'] = torch.empty(0, dtype=torch.bfloat16, device=dev)
        _ext()
        if 'flush' in _thr:
            _thr['flush'].join()
        _flushext()
        _fixed_cost()
        st['lt'] = {}
        if TUNE:
            _tune(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
        st['gv'] = {}
        if 'gv' in _thr:
            _thr['gv'].join()
        if GV:
            _gvprep(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
        st['sel'] = {}
        st['rq'] = {}
        if RQ and rqt is not None:
            try:
                _rqbake(st, rqt)
            except Exception as error:
                st['rq'] = {}
            finally:
                torch.cuda.synchronize()
        if GV and GX:
            try:
                _gxbake(st)
            except Exception as error:
                st['sel'] = {}
        if RQ and RQS and (rqt2 is not None):
            try:
                _rqsbake(st, rqt2)
            except Exception as error:
                for k_ in [k_ for k_ in st['rq'] if k_[1] in (16, 32)]:
                    del st['rq'][k_]
            finally:
                torch.cuda.synchronize()
        try:
            _rqbal(st, weights)
        except Exception as error:
            pass
        finally:
            torch.cuda.synchronize()
        st.pop('rq_pk', None)
        if GV and GX and _NCR('router', (128, 256)) and (time.time() - _T0 < PREPARE_BUDGET_S - 20):
            try:
                _rsbake(st)
            except Exception as error:
                for b_ in (128, 256):
                    st['sel'].pop(('router', b_), None)
            finally:
                if torch.cuda.is_current_stream_capturing():
                    pass
                torch.cuda.synchronize()
        st.pop('gvc12', None)
        st.pop('gepk', None)
        return st
    PREPARE_BUDGET_S = 240.0
    MARGIN_RQ128 = 0.98
    RQPICK128 = {('pooler', 128): 'd2s5hzwP', ('qkv_gate', 128): 'A6m', ('unpooler', 128): 'd2s5hzwP'}
    RQPICK32 = {('pooler', 32): 't32s6hzw-k4', ('qkv_gate', 32): 'T6m-k7', ('unpooler', 32): 't32s6hzw-k2'}
    RQPICK16 = {('qkv_gate', 16): 't16s5hzw-k7'}
    RQPICK32B = {('o', 32): 'h32s5hze2-k2'}
    MARGIN_RQ32 = 0.97
    MARGIN_RS = 0.98
    MARGIN_GX = 0.97
    TOL = {'bf16': 0.004, 'f32': 2e-05}
    _EYE = {}
    FLUSH_MB = 128
    FLUSH_BLOCKS, FLUSH_THREADS = (1056, 256)
    PAIRS = 8
    FLUSH_CUDA = "\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <c10/cuda/CUDAStream.h>\n\n// READ flush: every 16-byte line is loaded (default .ca policy, so it allocates in L2 and evicts whatever was there).\n// The XOR accumulator is kept live by a comparison that is never true in practice, so no store is needed.\n__global__ void flush_read_kernel(const uint4* __restrict__ p, long n4, float* sink) {\n  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;\n  const long stride = (long)gridDim.x * blockDim.x;\n  unsigned a = 0u, b = 0u, c = 0u, d = 0u;\n  for (; i < n4; i += stride) {\n    uint4 v = p[i];\n    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;\n  }\n  if ((a & b & c & d) == 0xFFFFFFFFu) sink[0] = 1.0f;\n}\n\n// probe: same access pattern, result written so the loads are live.\n\n\n// empty kernel for the graph fixed-cost measurement (132 CTAs, like the judge's probe graph).\n__global__ void nop_kernel(float* p) {\n  if (threadIdx.x == 1024) p[0] = 1.0f;\n}\n\nvoid flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads) {\n  long n4 = (long)(buf.numel() * buf.element_size() / 16);\n  flush_read_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)buf.data_ptr(), n4, sink.data_ptr<float>());\n}\n\nvoid nop(torch::Tensor out, int64_t blocks, int64_t threads) {\n  nop_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>());\n}\n"
    FLUSH_CPP = '\n#include <torch/extension.h>\nvoid flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads);\n\nvoid nop(torch::Tensor out, int64_t blocks, int64_t threads);\n'
    _flext = [None]

    def _flushext():
        if _flext[0] is None:
            t0 = time.time()
            _flext[0] = _prep_inline(name='pw57_flush', cpp_sources=FLUSH_CPP, cuda_sources=FLUSH_CUDA, functions=['flush_read', 'nop'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)
        return _flext[0]

    class _Flusher:

        def __init__(self, mb=FLUSH_MB):
            self.ext = _flushext()
            self.buf = torch.empty(mb << 20, dtype=torch.uint8, device='cuda')
            self.sink = torch.zeros((), dtype=torch.float32, device='cuda')

        def __call__(self):
            self.ext.flush_read(self.buf, self.sink, FLUSH_BLOCKS, FLUSH_THREADS)
    _FL = [None]
    _OV = [0.0]
    _LAST = [None]

    def _flush():
        if _FL[0] is None:
            _FL[0] = _Flusher()
        return _FL[0]

    def _capture(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin()
            fn()
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        return g

    def _replay(graphs, pairs):
        names = list(graphs)
        ev = {n: [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(pairs)] for n in names}
        for p in range(pairs):
            for n in names if p % 2 == 0 else names[::-1]:
                _flush()()
                a, b = ev[n][p]
                a.record()
                graphs[n].replay()
                b.record()
        torch.cuda.synchronize()
        return {n: [a.elapsed_time(b) * 1000.0 for a, b in ev[n]] for n in names}

    def _fixed_cost(pairs=PAIRS):
        ext = _flushext()
        out = torch.zeros((), dtype=torch.float32, device='cuda')
        one = _capture(lambda: ext.nop(out, 132, 128))
        two = _capture(lambda: (ext.nop(out, 132, 128), ext.nop(out, 132, 128)))
        t = _replay({'one': one, 'two': two}, pairs)
        o, w = (statistics.median(t['one']), statistics.median(t['two']))
        _OV[0] = 2 * o - w
        return _OV[0]

    def _paired(fn, base, pairs=PAIRS):
        ga, gb = (_capture(fn), _capture(base))
        t = _replay({'a': ga, 'b': gb}, pairs)
        ta, tb = (t['a'], t['b'])
        ov = _OV[0]
        lim = 0.5 * min(statistics.median(ta), statistics.median(tb))
        if ov > lim:
            ov = max(0.0, lim)
        r = [(b - ov) / max(a - ov, 0.001) for a, b in zip(ta, tb)]
        pr = [math.sqrt(r[i] * r[i + 1]) for i in range(0, len(r) - 1, 2)]
        return (statistics.median(pr), statistics.median(tb), statistics.median(ta), ov)

    def _time_us(fn, x, out, flush, sink, it=15, base=None):
        if base is None:
            g = _capture(lambda: fn(x, out))
            ts = _replay({'a': g}, it)['a']
            ts.sort()
            return ts[len(ts) // 2]
        ratio, bmed, cmed, ov = _paired(lambda: fn(x, out), lambda: base(x, out), max(2, it // 2))
        _LAST[0] = (ratio, bmed, cmed, ov)
        return bmed / ratio
    RWIN128 = 1.01
    RWIN32 = 1.015
    RWIN_RS = 1.01
    RWIN_GX = 1.015
    GWIN = 1.015

    def _refsel(prov_name, prov_med, base_name, base_med, window):
        if prov_name is not None and prov_med is not None and (prov_med <= base_med * window):
            return (prov_name, prov_med, True)
        return (base_name, base_med, False)

    def _pickrule(ref, cands, margin):
        best = None
        for nm, plan, r in cands:
            if best is None or r > best[2]:
                best = (nm, plan, r)
        if best is not None and best[2] > 1.0 / margin:
            return (best[0], best[1], ref[2] / best[2])
        return ref

    def _validate(fn, w, m, n, f32, gen, exact=None, m_odd=None):
        K = w.shape[1]
        dt = torch.float32 if f32 else torch.bfloat16
        out = torch.empty((m, n), dtype=dt, device=w.device)
        exact = (exact if exact is not None else w)[:n].t().to(dt)
        rows = max(m, 1)
        if K not in _EYE:
            _EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
        eye = _EYE[K]
        for start in range(0, K, rows):
            x = eye[start:start + rows]
            if x.shape[0] < rows:
                x = torch.cat((x, torch.zeros((rows - x.shape[0], K), dtype=x.dtype, device=x.device)))
            fn(x, out)
            got = out[:min(rows, K - start)]
            want = exact[start:start + got.shape[0]] * 8.0
            if not torch.isfinite(got).all() or not torch.equal(got.to(torch.float32), want.to(torch.float32)):
                return (False, 'one-hot mismatch at column %d' % start)
        tol = TOL['f32' if f32 else 'bf16']
        for mm in (rows,) + ((m_odd,) if m_odd else ()):
            x = torch.randn((mm, K), generator=gen, device=w.device).to(torch.bfloat16)
            o = torch.empty((mm, n), dtype=dt, device=w.device)
            fn(x, o)
            ref = x.double() @ w[:n].double().t()
            err = float((o.double() - ref).norm() / ref.norm())
            row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
                return (False, 'random m=%d rel L2 %.2e row %.2e > %.0e' % (mm, err, row, tol))
        return (True, 'ok')
    ESC_MAX = 0.0004
    LMAX = 8
    PK = 3

    def _geo(geo):
        wr, wk, ku, s, rt = geo[:5]
        return (wr, wk, ku, s, rt)

    def _to_segments(x, T, KC, geo):
        wr, wk, ku, s, rt = _geo(geo)
        gx = T // (wr * rt)
        rest = x.shape[5:]
        x = x.reshape(gx, wr, rt, s, wk, ku, 4, 32, 4, *rest)
        nd = len(rest)
        x = x.permute(3, 0, 4, 1, 7, 5, 2, 6, 8, *range(9, 9 + nd))
        return x.reshape(s * gx * wk * wr, 32, ku * rt * 16, *rest)

    def _gvesc_e(t, c, j, l, v, x, T, geo, dev):
        wr, wk, ku, s, rt = _geo(geo)
        gx, nw = (T // (wr * rt), wr * wk)
        out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=dev)
        if len(t):
            gw = (c // (wk * ku) * gx + t // (wr * rt)) * nw + c // ku % wk * wr + t // rt % wr
            seq = c % ku * rt + t % rt
            o = torch.argsort(gw * 4096 + seq)
            gw, ent = (gw[o], (seq << 20 | l << 15 | j * 4 + v // 2 << 11 | v % 2 << 10 | x)[o])
            rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
            if int(rank.max()) >= 32:
                return None
            out[gw * 32 + rank] = ent
        return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

    def _prefix_code(cnt, k=PK, L=LMAX):
        n, P = (len(cnt), 2 ** k)
        order = sorted(range(n), key=lambda s: (-cnt[s], s))
        p = [float(cnt[s]) for s in order]
        cum = [0.0]
        for x in p:
            cum.append(cum[-1] + x)
        INF = float('inf')
        D = [[INF] * (P + 1) for _ in range(n + 1)]
        B = [[None] * (P + 1) for _ in range(n + 1)]
        D[0][0] = 0.0
        for i in range(n):
            for u in range(P + 1):
                d = D[i][u]
                if d == INF:
                    continue
                for l in range(1, k + 1):
                    w = 2 ** (k - l)
                    if u + w <= P and d + p[i] * l < D[i + 1][u + w]:
                        D[i + 1][u + w], B[i + 1][u + w] = (d + p[i] * l, (i, u, 's', l))
                if u + 1 <= P:
                    for lb in range(k + 1, L + 1):
                        j = min(n, i + 2 ** (lb - k))
                        v = d + (cum[j] - cum[i]) * lb
                        if v < D[j][u + 1]:
                            D[j][u + 1], B[j][u + 1] = (v, (i, u, 'b', lb))
        u = min(range(P + 1), key=lambda q: D[n][q])
        assert D[n][u] < INF, 'no prefix code fits'
        items, i = ([], n)
        while i > 0:
            pi, pu, kind, l = B[i][u]
            items.append((kind, l, order[pi:i]))
            i, u = (pi, pu)
        items.reverse()
        items.sort(key=lambda it: it[1] if it[0] == 's' else k)
        lengths, codes, tab = ([0] * n, [0] * n, [L] * P)
        code, prev = (0, None)
        for kind, l, syms in items:
            vl = l if kind == 's' else k
            if prev is not None:
                code = code + 1 << vl - prev
            prev = vl
            pre = int(format(code, '0%db' % vl)[::-1], 2)
            if kind == 's':
                lengths[syms[0]], codes[syms[0]] = (l, pre)
                for w in range(P):
                    if w & 2 ** l - 1 == pre:
                        tab[w] = l
            else:
                tab[pre] = l
                for j, s in enumerate(syms):
                    lengths[s], codes[s] = (l, pre | j << k)
        return (lengths, codes, tab)

    def _wpp(ilp):
        return 1

    def _substreams(x, ilp):
        nseg, _, n = x.shape[:3]
        rest = x.shape[3:]
        x = x.reshape(nseg, 32, n // 16, ilp, 16 // ilp, *rest)
        x = x.permute(0, 3, 1, 2, 4, *range(5, 5 + len(rest)))
        return x.reshape(nseg, ilp, 32, n // ilp, *rest)

    def pack_e(fr, geo, layer='?', verbose=True, ilp=1):
        t0 = time.time()
        dev = fr.device
        T, KC = fr.shape[:2]
        wr, wk, ku, s, rt = _geo(geo)
        assert wk * ku * s == KC and T % (wr * rt) == 0 and (ilp in (1, 2, 4)), (geo, T, KC, ilp)
        b = fr.reshape(T, KC, 4, 32, 8).contiguous().view(torch.int16).int() & 65535
        e8 = b >> 7 & 255
        plane = b >> 8 & 128 | b & 127
        n = b.numel()
        cnt = torch.bincount(e8.flatten(), minlength=256)
        val = torch.argsort(cnt, descending=True, stable=True)
        rank = torch.empty(256, dtype=torch.long, device=dev)
        rank[val] = torch.arange(256, device=dev)
        rk = rank[e8].view(T, KC, 4, 32, 4, 2)
        pid = rk[..., 0] * 256 + rk[..., 1]
        pc = torch.bincount(pid.flatten(), minlength=65536)
        order = torch.argsort(pc, descending=True, stable=True)
        npos = int((pc > 0).sum())
        pcf = pc.view(256, 256)
        N = None
        for cand in list(range(16, 256, 8)) + [256]:
            cand = min(cand, npos)
            C = torch.zeros(65536, dtype=torch.bool, device=dev)
            C[order[:cand]] = True
            C = C.view(256, 256)
            one = C.any(1)[:, None] | C.any(0)[None, :]
            esc = int((pcf * ~C * (2 - one.long())).sum())
            if esc <= ESC_MAX * n or cand == npos:
                N = cand
                break
        syms = order[:N]
        C = torch.zeros(65536, dtype=torch.bool, device=dev)
        C[syms] = True
        Cm = C.view(256, 256)
        a_i = torch.arange(256, device=dev)
        rowbest = torch.where(Cm, pcf, -1).argmax(1)
        colbest = torch.where(Cm, pcf, -1).argmax(0)
        A, B = torch.meshgrid(a_i, a_i, indexing='ij')
        ph = torch.where(Cm, A * 256 + B, torch.where(Cm.any(1)[:, None], A * 256 + rowbest[:, None], torch.where(Cm.any(0)[None, :], colbest[None, :] * 256 + B, syms[0].expand(256, 256))))
        ph = ph.flatten()
        eff = torch.bincount(ph[pid.flatten()], minlength=65536)
        symlist = syms.tolist()
        ln, code, tab = _prefix_code([max(int(eff[x]), 1) for x in symlist])
        sym_len = torch.zeros(65536, dtype=torch.long, device=dev)
        sym_code = torch.zeros(65536, dtype=torch.long, device=dev)
        sym_len[syms] = torch.tensor(ln, device=dev)
        sym_code[syms] = torch.tensor(code, device=dev)
        x = torch.arange(256, device=dev)
        sv = torch.tensor(symlist, device=dev)
        ent = val[sv // 256] << 7 | val[sv % 256] << 23 | torch.tensor(ln, device=dev)
        hit = x[None, :] & 2 ** torch.tensor(ln, device=dev)[:, None] - 1 == torch.tensor(code, device=dev)[:, None]
        assert bool((hit.sum(0) <= 1).all())
        lut = (hit.long() * ent[:, None]).sum(0)
        tabv = sum((t << 8 * i for i, t in enumerate(tab)))
        lut = torch.cat((lut, torch.tensor([tabv & 4294967295, tabv >> 32], device=dev)))
        php = ph[pid]
        pr = torch.stack((php // 256, php % 256), -1)
        mis = pr != rk
        ei = mis.nonzero()
        t_, c_, j_, l_, i_, h_ = ei.unbind(1)
        xr = (val[rk[mis]] ^ val[pr[mis]]).long()
        escl = _gvesc_e(t_, c_, j_, l_, 2 * i_ + h_, xr, T, geo, dev)
        if escl is None:
            if verbose:
                pass
            return None
        L = _substreams(_to_segments(sym_len[php], T, KC, geo), ilp)
        V = _substreams(_to_segments(sym_code[php], T, KC, geo), ilp)
        nseg = L.shape[0]
        wpp = _wpp(ilp)
        off = torch.cumsum(L, 3) - L
        tot = L.sum(3)
        P = (tot.flatten(1).max(1).values + 32 * wpp - 1) // (32 * wpp)
        soff = torch.zeros(nseg + 1, dtype=torch.long, device=dev)
        soff[1:] = torch.cumsum(P * 32 * ilp * wpp, 0)
        nwords = int(soff[-1])
        wd, sh = (off >> 5, off & 31)
        lane = torch.arange(32, device=dev)[None, None, :, None]
        sub = torch.arange(ilp, device=dev)[None, :, None, None]
        rot = lane >> 3 & 3 if wpp == 4 else 0
        gword = lambda w: soff[:-1, None, None, None] + ((sub * P[:, None, None, None] + w // wpp) * 32 + lane) * wpp + (w % wpp ^ rot)
        words = torch.zeros(nwords + 4, dtype=torch.long, device=dev)
        words.scatter_add_(0, gword(wd).flatten(), (V << sh & 4294967295).flatten())
        spill = sh + L > 32
        words.scatter_add_(0, gword(wd + 1)[spill], (V >> 32 - sh)[spill])
        words = words[:nwords]
        stream = torch.where(words >= 2 ** 31, words - 2 ** 32, words).int()
        pl = plane.to(torch.uint8)
        p0 = pl[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p1 = pl[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        planeb = torch.stack((p0, p1), 2).contiguous()
        lut32 = torch.where(lut >= 2 ** 31, lut - 2 ** 32, lut).int()
        stream_bits = nwords * 32
        pad_bits = stream_bits - int(tot.sum())
        total_bits = 8 * n + stream_bits + 32 * (nseg + 1) + 32 * 258 + 32 * escl.numel()
        st = dict(bits=total_bits / n, esc=len(ei) / n, maxpad=pad_bits / stream_bits, maxpad_bits=pad_bits / n, N=N, code_bits=float(tot.sum()) / n, secs=time.time() - t0)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            st['secs'] = time.time() - t0
        if verbose:
            pass
        return dict(plane=planeb, lut=lut32, stream=stream, soff=soff.int(), esc=escl, ilp=ilp, stats=st)

    def unpack_e(pk, T, KC, geo, ED=16):
        dev = pk['stream'].device
        wr, wk, ku, s, rt = _geo(geo)
        K = pk['ilp']
        NS = 4 // K
        M32 = 4294967295
        words = pk['stream'].long() & M32
        lut = pk['lut'].long() & M32
        tab = torch.tensor([int(lut[256 + i // 4]) >> 8 * (i % 4) & 255 for i in range(8)], device=dev)
        lut = lut[:256]
        soff = pk['soff'].long()
        nseg = soff.numel() - 1
        wpp = _wpp(K)
        P = (soff[1:] - soff[:-1]) // (32 * K * wpp)
        lane = torch.arange(32, device=dev)[None, None, :]
        sub = torch.arange(K, device=dev)[None, :, None]
        rot = lane >> 3 & 3 if wpp == 4 else 0
        z = torch.zeros(nseg, K, 32, dtype=torch.long, device=dev)
        lo, hi, Vr, ptr, iss = (z.clone(), z.clone(), z.clone(), z.clone(), z.clone())
        NU = ku * rt
        E = torch.zeros(nseg, K, 32, NU, NS, 4, dtype=torch.long, device=dev)
        Pl = P[:, None, None].expand_as(z)
        groups = []
        ES, NI = (ED // K, NS)

        def issue():
            nonlocal iss
            for _ in range(NI):
                go = (iss < Pl) & (iss < ptr // wpp + ES)
                iss = iss + go.long()
            groups.append(iss.clone())
        for _ in range(3):
            issue()
        for un in range(NU):
            issue()
            landed = groups[len(groups) - 1 - 2]
            for t in range(NS):
                need = Vr & 96 == 0
                pc = ptr // wpp
                inb = pc < Pl
                rd = need & inb
                assert bool((pc < landed)[rd].all()), 'ring: piece not landed'
                assert bool((pc + ES > iss - 1)[rd].all()), 'ring: slot overwritten'
                gi = soff[:-1, None, None] + ((sub * P[:, None, None] + pc) * 32 + lane) * wpp + (ptr % wpp ^ rot)
                w = torch.where(need & inb, words[gi.clamp(max=words.numel() - 1)], 0)
                at = Vr & 31
                lo = torch.where(need, lo | w << at & M32, lo)
                hi = torch.where(need, hi | (w >> 32 - at) * (at > 0), hi)
                Vr = torch.where(need, Vr + 32 & M32, Vr)
                ptr = ptr + need.long()
                for q in range(4):
                    n_ = tab[lo & 7]
                    E[..., un, t, q] = lut[lo & 255]
                    lo, hi = ((lo >> n_ | hi << 32 - n_) & M32, hi >> n_)
                    Vr = Vr - n_ & M32
        E = E.permute(0, 2, 3, 1, 4, 5).reshape(nseg, 32, NU, 4, 4)
        gx = T // (wr * rt)
        E = E.view(s, gx, wk, wr, 32, ku, rt, 4, 4).permute(1, 3, 6, 0, 2, 5, 7, 4, 8).reshape(T, KC, 4, 32, 4)
        pl = pk['plane'].long()
        pb = pl.view(T, KC, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KC, 4, 32, 8)
        lowh, hih = (pb[..., 0::2], pb[..., 1::2])
        dup0, dup1 = (lowh | lowh << 8, hih | hih << 8)
        m = 32895
        v0 = E & ~m & 65535 | dup0 & m
        v1 = E >> 16 & ~m & 65535 | dup1 & m
        vals = torch.stack((v0, v1), -1).reshape(T, KC, 4, 32, 8)
        esc = pk['esc'].long() & M32
        ent = esc[esc != M32]
        if len(ent):
            gwi = (esc != M32).nonzero().flatten() // 32
            seq, ln_, r, half, x = (ent >> 20, ent >> 15 & 31, ent >> 11 & 15, ent >> 10 & 1, ent & 255)
            nw = wr * wk
            wwr, wwk, g2 = (gwi % nw % wr, gwi % nw // wr, gwi // nw)
            bx, by = (g2 % gx, g2 // gx)
            t = (bx * wr + wwr) * rt + seq % rt
            c = (by * wk + wwk) * ku + seq // rt
            v = r % 4 * 2 + half
            vals[t, c, r // 4, ln_, v] ^= x << 7
        return vals.int()

    def _frag_bits(fr):
        return fr.reshape(*fr.shape[:2], 4, 32, 8).contiguous().view(torch.int16).int() & 65535

    def _gepack(st, layer, inst, n):
        fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
        ed = 32 if v >> 19 & 1 else 16
        ilp = 1 << (v >> 22 & 3)
        geo = (wr, wk, ku, s, rt)
        cache = st.setdefault('gepk', {})
        key = (layer, n, geo, ilp, ed)
        if key in cache:
            return cache[key]
        t0 = time.time()
        fr = st[layer][0][:n // 16]
        T, KC = fr.shape[:2]
        tag = '%s n=%d g%d.%d.%d.%d.%d' % (layer, n, wr, wk, ku, s, rt)
        base = (layer, n, geo, ilp)
        if base not in cache:
            cache[base] = pack_e(fr, geo, tag, ilp=ilp)
            if fr.is_cuda:
                torch.cuda.synchronize()
        pk = cache[base]
        if pk is not None:
            if pk['stats']['bits'] >= 12.0:
                pk = None
            else:
                try:
                    good = torch.equal(unpack_e(pk, T, KC, geo, ed), _frag_bits(fr))
                except AssertionError as err:
                    good = False
                if not good:
                    pk = None
        cache[key] = pk
        if fr.is_cuda:
            torch.cuda.synchronize()
        return pk

    def _gxplan(st, layer, inst, n, packs):
        fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
        if fmt == 4:
            pk = _gepack(st, layer, inst, n)
            if pk is None:
                return None
            return (GVI.index(inst), pk['plane'], pk['esc'], pk['lut'].data_ptr(), n, pk['stream'], pk['soff'].data_ptr(), pk)
        if not fmt & 1:
            frs = list(st[layer]) if fmt == 2 else [st[layer][0]]
            return (GVI.index(inst), frs[0], st['gvnoesc'], 0, n, frs[-1], 0)
        if layer not in packs:
            return None
        css, esc = packs[layer]
        e = _gvesc(esc, n // 16, (wr, wk, ku, s, rt, xs))
        if e is None:
            return None
        cs = css[v & 1]
        src = [c[0] for c in cs]
        return (GVI.index(inst), src[0], e, cs[0][1], n, src[-1], cs[-1][1])

    def _gxbake(st):
        ext = _gvext()
        dev = st['qkv_gate_raw'].device
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(1234)
        packs = dict(st.get('gvc12', {}))
        frs = list(st['router'])
        rc = [[_c12(f, dv) for f in frs] for dv in (0, 1)] if _NCR('router', (1, 8, 16, 32, 128, 256)) else [[None]]
        if all((c is not None for cs in rc for c in cs)):
            packs['router'] = (rc, torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(rc[1])]))
        st['gvnoesc'] = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
        res_all = {}
        rw = st['router_raw']
        rexact = rw.to(torch.bfloat16).float() + (rw - rw.to(torch.bfloat16).float()).to(torch.bfloat16).float()
        todo = []
        for layer in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router'):
            for m in (1, 8, 16, 32, 128, 256):
                ps = [(nm, g, v) for nm, ly, ms, g, v in GXP if ly == layer and m in ms]
                if ps and _NC(layer, m):
                    todo.append((layer, m, ps))
        for layer, m, ps in todo:
            f32 = layer == 'router'
            w = st[layer + '_raw']
            K = w.shape[1]
            n = 1024 if layer == 'unpooler' and m <= 8 else w.shape[0]
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
            r6 = lambda xx, oo, layer=layer, n=n: _r6(xx, layer, n, st)
            best = ('r6', None, _time_us(r6, x, out, flush, sink))
            cands = []
            for name, geo, v in ps:
                if time.time() - _T0 > PREPARE_BUDGET_S:
                    continue
                try:
                    inst = _gxinst(geo, v, m)
                    plan = _gxplan(st, layer, inst, n, packs)
                    if plan is None:
                        continue
                    a = (plan[1], plan[5], x, out, plan[2], st['gvws'], st['gvcnt'], plan[3], plan[6])
                    grid = (m + 8 * inst[1] - 1) // (8 * inst[1]) * (n // (16 * inst[3] * inst[7])) * inst[6]
                    res = int(ext.gvocc(plan[0], *a))
                    if inst[6] > 1 and (not v & 4) and (not v >> 26 & 15) and (res < grid):
                        continue
                    if _gvcall(st, plan, x, out) != 0:
                        continue
                    fn = lambda xx, oo, plan=plan: _gvcall(st, plan, xx, oo)
                    ok, msg = _validate(fn, w, m, n, f32, gen, rexact if f32 else None, {8: 5, 16: 9, 32: 17, 128: 121, 256: 250}.get(m))
                    if not ok:
                        continue
                    us = _time_us(fn, x, out, flush, sink)
                except Exception as error:
                    continue
                res_all[layer, m, name] = (us, fn)
                cands.append((us, name, plan))
            prov = next((c for c in cands if c[1] == PROVEN_GX.get((layer, m))), None)
            refn, refp, refmed = ('r6', None, best[2])
            if prov is not None:
                rn, rm, isp = _refsel(prov[1], prov[0], 'r6', best[2], RWIN_GX)
                if isp:
                    refn, refp, refmed = (rn, prov[2], rm)
            cl = [(c[1], c[2], refmed / c[0]) for c in cands if not (refp is not None and c is prov)]
            best = _pickrule((refn, refp, refmed), cl, MARGIN_GX)
            if (layer, m) in FORCE_GX and prov is not None:
                best = (prov[1], prov[2], prov[0])
            if best[1] is not None:
                st['sel'][layer, m] = best[1]
            if layer == 'pooler' and m in (1, 16):
                cand = sorted(((v_[0], k[2], v_[1]) for k, v_ in res_all.items() if k[:2] == (layer, m) and k[2].startswith('ge-')))
                if not cand:
                    pass
                elif time.time() - _T0 > PREPARE_BUDGET_S:
                    pass
                else:
                    tb, tr = ([], [])
                    for _ in range(3):
                        tb.append(_time_us(cand[0][2], x, out, flush, sink, 21))
                        tr.append(_time_us(r6, x, out, flush, sink, 21))
    RWCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda.h>\n#include <stdint.h>\n@@WG@@\n__device__ __forceinline__ void rw_cpa(uint32_t dst, const void* src, uint32_t sz) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");\n}\n__device__ __forceinline__ void rw_cpwait(int n) {  // n is a constant after unrolling: the switch folds\n  switch (n) {\n    case 7: asm volatile("cp.async.wait_group 7;\\n" ::: "memory"); break;\n    case 6: asm volatile("cp.async.wait_group 6;\\n" ::: "memory"); break;\n    case 5: asm volatile("cp.async.wait_group 5;\\n" ::: "memory"); break;\n    case 4: asm volatile("cp.async.wait_group 4;\\n" ::: "memory"); break;\n    case 3: asm volatile("cp.async.wait_group 3;\\n" ::: "memory"); break;\n    case 2: asm volatile("cp.async.wait_group 2;\\n" ::: "memory"); break;\n    case 1: asm volatile("cp.async.wait_group 1;\\n" ::: "memory"); break;\n    default: asm volatile("cp.async.wait_group 0;\\n" ::: "memory"); break;\n  }\n}\n// K-major, 128B swizzle: start >> 4, LBO 1 (unused), SBO 1024 B (8 rows x 128 B), base offset 0, mode 1 << 62\n__device__ __forceinline__ uint64_t rw_desc(uint32_t a) {\n  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void rw_red4(float* a, float4 v) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n}\ntemplate <int NA> __device__ __forceinline__ void rw_keep(float* d) {\n#pragma unroll\n  for (int i = 0; i < NA; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <int WN> __device__ __forceinline__ void rw_mma(float* d, uint64_t a, uint64_t b) {\n  if constexpr (WN == 128) rw_mma128(d, a, b); else rw_mma256(d, a, b);\n}\n// slot = one 64-k chunk: x rows [0, TOKS), hi rows [TOKS, TOKS + 64), lo rows [TOKS + 64, TOKS + 128), 128 B each;\n// 16-B column c of row r at slot + r * 128 + ((c ^ (r & 7)) << 4) (TOKS % 8 == 0: the hi / lo tiles keep the phase).\n// MODE bits: 1 loads only (ladder), 2 no reductions (ladder), 4 self-zeroing (no memset node: the first CTA of each\n// output tile to arrive in a call zeroes the tile and releases a per-tile flag; the others acquire it before their\n// reds; per-tile arrival counters are monotonic across calls, so nothing is reset). CL > 1: cluster of CL K-splits\n// pre-reduces its partials through DSMEM, each CTA then reds 1/CL of the token rows.\n__device__ __forceinline__ int rw_ldacq(const int* p) {\n  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory"); return v;\n}\n__device__ __forceinline__ void rw_strel(int* p, int v) {\n  asm volatile("st.release.gpu.global.s32 [%0], %1;\\n" :: "l"(p), "r"(v) : "memory");\n}\n__device__ __forceinline__ unsigned long long rw_gt() {\n  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;\\n" : "=l"(t) :: "memory"); return t;\n}\n__device__ __forceinline__ void rw_csync() {\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\n__global__ void __launch_bounds__(128, MINB) rwk(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ hi,\n                                                 const __nv_bfloat16* __restrict__ lo, float* out, int m, int N, int K,\n                                                 int* cnt, int slot) {\n#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  __trap();  // an unexpected plain sm_90 pass compiles to a stub instead of failing the extension\n#else\n  constexpr bool RING = NBUF < NSTG;\n  constexpr int QT = KR / 16, QS = QT / NSTG, CPS = 2 * QS, NSLOT = RING ? NBUF : KR / 64;\n  constexpr int ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68, LI = ROWS * CPS / 128;\n  static_assert(KR % 64 == 0 && QT % NSTG == 0 && (ROWS * CPS) % 128 == 0, "stages");\n  static_assert(RING ? QS == 4 : NBUF == NSTG, "a ring stage is one 64-k chunk");\n  static_assert(TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB, "epilogue staging");\n  extern __shared__ uint8_t rw_smem[];\n  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;\n  float* sd = (float*)(rw_smem + (base - raw));\n  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;\n  constexpr bool ST = (MODE & 16) != 0;  // MODE 16: globaltimer stamps by thread 0 into cnt[8192..] (8 x u64 per CTA)\n  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n  if (ST && tid == 0) ts[0] = rw_gt();\n  auto load = [&](int s) {\n#pragma unroll\n    for (int it = 0; it < LI; it++) {\n      const int i = tid + it * 128, r = i / CPS, cc = s * CPS + i % CPS, c = cc & 7;\n      const uint32_t dst = base + ((cc >> 3) % NSLOT) * SB + r * 128 + ((c ^ (r & 7)) << 4);\n      if (r < TOKS) {\n        const int tok = t0 + r;\n        rw_cpa(dst, x + (size_t)min(tok, m - 1) * K + k0 + cc * 8, tok < m ? 16u : 0u);\n      } else if (r < TOKS + 64) {\n        rw_cpa(dst, hi + (size_t)(n0 + r - TOKS) * K + k0 + cc * 8, 16u);\n      } else {\n        rw_cpa(dst, lo + (size_t)(n0 + r - TOKS - 64) * K + k0 + cc * 8, 16u);\n      }\n    }\n  };\n  float d[NA];\n#pragma unroll\n  for (int i = 0; i < NA; i++) d[i] = 0.f;\n#pragma unroll\n  for (int s = 0; s < (RING ? NBUF : NSTG); s++) {\n    load(s);\n    asm volatile("cp.async.commit_group;\\n" ::: "memory");\n  }\n  if (ST && tid == 0) ts[1] = rw_gt();\n  const int rows = min(TOKS, m - t0);\n  int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // per-tile arrival counter (monotonic)\n  int arrived = 0;\n  if constexpr ((MODE & 4) != 0) {  // self-zeroing: each of the G K-split CTAs zeroes 1/G of the tile, then arrives\n    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;\n    for (int i = e0 + tid; i < e1; i += 128) {\n      const int r = i >> 4, c4 = i & 15;\n      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    __syncthreads();\n    if (tid == 0) asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(arrived) : "l"(ctr) : "memory");\n  }\n  rw_keep<NA>(d);\n  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {\n    rw_cpwait(RING ? (s == 0 ? NBUF - 1 : NBUF - 2) : NSTG - 1 - s);  // stage s landed (this thread\'s copies)\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");     // generic (cp.async) writes -> wgmma reads\n    __syncthreads();\n    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();\n    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();\n#pragma unroll\n    for (int qq = 0; qq < QS; qq++) {\n      const int q = s * QS + qq;\n      const uint32_t sb = base + ((q >> 2) % NSLOT) * SB + (q & 3) * 32;\n      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n        const uint64_t db = rw_desc(sb + h * WN * 128);\n        if constexpr (!(MODE & 1)) {  // MODE 1 (ladder): loads only, no wgmma\n          rw_mma<WN>(d + h * (WN / 2), dh, db);\n          rw_mma<WN>(d + h * (WN / 2), dl, db);\n        }\n      }\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    if constexpr (RING) {\n      if (s >= 1) {  // stage s - 1\'s wgmmas done in every warp -> refill its slot with stage s - 1 + NBUF\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        __syncthreads();\n        if (s - 1 + NBUF < NSTG) load(s - 1 + NBUF);\n        asm volatile("cp.async.commit_group;\\n" ::: "memory");  // possibly empty: keeps the group count uniform\n        rw_keep<NA>(d);\n        asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n      }\n    }\n  }\n  if constexpr ((MODE & 4) != 0) {  // every slice of this call\'s tile zeroed (arrivals of a call are contiguous); polled\n    if (tid == 0) {                 // while the last wgmmas run, ordered before the reds by the staging barriers\n      const int G = (int)gridDim.y, target = (arrived / G + 1) * G;\n      while (rw_ldacq(ctr) < target) { }\n    }\n    __syncwarp();\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n  rw_keep<NA>(d);\n  __syncthreads();  // every warp\'s wgmmas are done before the staging overwrites the tiles\n  if (ST && tid == 0) ts[4] = rw_gt();\n  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int h = 0; h < NH; h++)\n#pragma unroll\n    for (int i = 0; i < WN / 8; i++) {  // D: d[4i + e] = (row 16w + g (+8 for e >= 2), token 8i + 2t (+1 for odd e))\n      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;\n      const float* e = d + h * (WN / 2) + 4 * i;\n      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];\n      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];\n    }\n  if constexpr (CL > 1) rw_csync(); else __syncthreads();\n  if (ST && tid == 0) ts[5] = rw_gt();\n  const int nr = (MODE & 2) ? 0 : rows;  // MODE 2 (ladder): no reductions\n  if constexpr (CL == 1) {\n    // MODE 8: rotate the row order by K split, so the G CTAs of a tile (finishing jointly) hit different lines\n    const int rot = (MODE & 8) ? (int)blockIdx.y * (nr / (int)gridDim.y + 1) : 0;\n    for (int i = tid; i < nr * 16; i += 128) {\n      int r = (i >> 4) + rot;\n      r = (MODE & 8) ? r % nr : r;\n      const int c4 = i & 15;\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));\n    }\n  } else {\n    uint32_t rk;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    uint32_t rem[CL];\n#pragma unroll\n    for (int q = 0; q < CL; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rem[q]) : "r"(base), "r"(q));\n    const int mine = nr > (int)rk ? (nr - (int)rk + CL - 1) / CL : 0;  // token rows rk, rk + CL, ...\n    for (int i = tid; i < mine * 16; i += 128) {\n      const int r = (int)rk + CL * (i >> 4), c4 = i & 15;\n      const uint32_t off = (uint32_t)(r * SP + 4 * c4) * 4u;\n      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n      for (int q = 0; q < CL; q++) {\n        float4 v;\n        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rem[q] + off) : "memory");\n        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;\n      }\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, a);\n    }\n    rw_csync();  // no CTA leaves while a peer may still read its staging\n  }\n  if constexpr (ST) {\n    __syncthreads();\n    if (tid == 0) {\n      ts[6] = rw_gt();\n      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));\n#pragma unroll\n      for (int j = 0; j < 7; j++) dbg[j] = ts[j];\n      uint32_t sm; asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(sm));\n      dbg[7] = sm;\n    }\n  }\n#endif\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\nstatic int rw_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,\n                 int* cnt, int slot, cudaStream_t st) {\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;\n  if (N % 64 || K % KR || m < 1 || (K / KR) % CL || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;\n  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(128, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at;\n  cfg.numAttrs = CL > 1 ? 1 : 0;\n  if (cudaLaunchKernelEx(&cfg, kern, x, hi, lo, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();\n  return (int)cudaGetLastError();\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\nstatic int rw_occ(int m, int N, int K) {  // max co-resident clusters (CL > 1) or CTAs per SM (CL == 1)\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;\n  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;\n  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n  int n = -1;\n  if (CL == 1) {\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 128, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    return n;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(128, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }\n  return n;\n}\n// ---- pw29m: rtk = warp-specialised TMA router. Warps 0-3: the consumer warpgroup (wgmma, self-zeroing, epilogue);\n// warp 4 lane 0: producer issuing per 64-k stage three 2D TMA boxes (x {64, TOKS}, hi {64, 64}, lo {64, 64}, 128B\n// swizzle, x rows >= m zero-filled) into an NBUF-slot ring guarded by full / empty mbarriers. Slot layout, descriptors,\n// wgmma and epilogue are rwk\'s. MODE: 4 self-zeroing, 16 stamps (as rwk).\nstruct alignas(64) RtMap { unsigned long long v[16]; };\n__device__ __forceinline__ void rt_mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n) : "memory"); }\n__device__ __forceinline__ void rt_mbwait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nRT_WAIT_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra RT_WAIT_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rt_mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void rt_mbexpect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(b), "r"(tx) : "memory"); }\n__device__ __forceinline__ void rt_tile(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rt_tile_mc(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar, uint16_t mask) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar), "h"(mask) : "memory");\n}\n__device__ __forceinline__ void rt_rarrive(uint32_t bar, uint32_t rank) {  // arrive on the same mbarrier in CTA `rank`\n  uint32_t r;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(r) : "r"(bar), "r"(rank));\n  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\\n" :: "r"(r) : "memory");\n}\n__device__ __forceinline__ void rt_cbar() { asm volatile("bar.sync 1, 128;\\n" ::: "memory"); }  // consumer warpgroup only\n__device__ __forceinline__ void rt_kcsync() { asm volatile("barrier.cluster.arrive.relaxed;\\nbarrier.cluster.wait.acquire;\\n" ::: "memory"); }\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\n__global__ void __launch_bounds__((MODE & 4) ? 192 : 160, MINB) rtk(const __grid_constant__ RtMap tx, const __grid_constant__ RtMap th,\n                                                 const __grid_constant__ RtMap tl, float* out, int m, int N, int K,\n                                                 int* cnt, int slot) {\n#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  __trap();\n#else\n  constexpr int NSTG = KR / 64, ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68;\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : NSTG;\n  static_assert(KR % 64 == 0 && TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB && SB % 1024 == 0, "rtk");\n  constexpr bool ST = (MODE & 16) != 0;\n  constexpr bool MC = (MODE & 32) != 0;  // cluster of CL n-tiles: each CTA multicasts 1/CL of the x box to all CL\n  constexpr int CL = (MODE & 512) ? 2 : 4;  // MODE 512: cluster of 2 n-tiles (half the x traffic, 2x the clusters)\n  constexpr bool KC = (MODE & 2048) != 0;   // MODE 2048: cluster of CLK K-splits, partials pre-reduced in DSMEM\n  constexpr int CLK = (MODE & 4096) ? 4 : 2;  // MODE 4096: CLK 4 (else 2)\n  static_assert(!MC || TOKS % 32 == 0, "mc");\n  extern __shared__ uint8_t rw_smem[];\n  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;\n  const uint32_t bars = base + NSLOT * SB;  // full[NSLOT], empty[NSLOT]\n  float* sd = (float*)(rw_smem + (base - raw));\n  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;\n  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n  if (ST && tid == 0) ts[0] = rw_gt();\n  if ((MODE & 64) && tid == 128) {  // MODE 64: fetch the three tensor maps before the barrier setup\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&th) : "memory");\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tl) : "memory");\n  }\n  constexpr bool ET = (MODE & 128) != 0;  // MODE 128: the producer lane owns the full barriers and issues stage 0\n  if (ET) {                               // before the CTA-wide sync, so the first TMA is in flight during it\n    if (tid == 128) {\n      for (int i = 0; i < NSLOT; i++) rt_mbinit(bars + 8 * i, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n      const uint32_t fb = bars;\n      rt_mbexpect(fb, (uint32_t)SB);\n      rt_tile(base, &tx, k0, t0, fb);\n      rt_tile(base + TOKS * 128, &th, k0, n0, fb);\n      rt_tile(base + (TOKS + 64) * 128, &tl, k0, n0, fb);\n    }\n    if (tid == 0) {\n      for (int i = 0; i < NSLOT; i++) rt_mbinit(bars + 8 * (NSLOT + i), MC ? 4 * CL : 4);\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n  } else if (tid == 0) {\n    for (int i = 0; i < NSLOT; i++) { rt_mbinit(bars + 8 * i, 1); rt_mbinit(bars + 8 * (NSLOT + i), MC ? 4 * CL : 4); }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  if constexpr (MC) rw_csync(); else __syncthreads();  // MC: every CTA\'s barriers exist before any multicast / remote arrive\n  const int rows = min(TOKS, m - t0);\n  if (tid >= 160) {  // MODE 4: the zeroing warp (off the consumers\' critical path): zero 1/G of the tile, arrive with\n    int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // release, poll the call\'s G arrivals,\n    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;\n    const int ln = tid - 160;                                                // then meet the consumers before the reds\n    for (int i = e0 + ln; i < e1; i += 32) {\n      const int r = i >> 4, c4 = i & 15;\n      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    __syncwarp();\n    if (ln == 0) {\n      int arrived;\n      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(arrived) : "l"(ctr) : "memory");\n      const int target = (arrived / G + 1) * G;\n      while (rw_ldacq(ctr) < target) { }\n    }\n    __syncwarp();\n    asm volatile("bar.sync 2, 160;\\n" ::: "memory");\n    if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n    if constexpr (KC) { rt_kcsync(); rt_kcsync(); }  // both cluster barriers: the peers read this CTA\'s staging\n    return;\n  }\n  if (tid >= 128) {  // producer warp\n    if (tid == 128) {\n      for (int s = ET ? 1 : 0; s < NSTG; s++) {\n        const int sl = s % NSLOT;\n        if (s >= NSLOT) rt_mbwait(bars + 8 * (NSLOT + sl), (uint32_t)((s / NSLOT - 1) & 1));\n        const uint32_t fb = bars + 8 * sl, dst = base + sl * SB;\n        rt_mbexpect(fb, (uint32_t)SB);\n        if constexpr (MC) {\n          uint32_t rk;\n          asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n          rt_tile_mc(dst + rk * (TOKS / CL) * 128, &tx, k0 + 64 * s, t0 + (int)rk * (TOKS / CL), fb, (uint16_t)((1u << CL) - 1));\n        } else {\n          rt_tile(dst, &tx, k0 + 64 * s, t0, fb);\n        }\n        rt_tile(dst + TOKS * 128, &th, k0 + 64 * s, n0, fb);\n        rt_tile(dst + (TOKS + 64) * 128, &tl, k0 + 64 * s, n0, fb);\n      }\n    }\n    if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n    if constexpr (KC) { rt_kcsync(); rt_kcsync(); }\n    return;\n  }\n  if (ST && tid == 0) ts[1] = rw_gt();\n  float d[NA];\n#pragma unroll\n  for (int i = 0; i < NA; i++) d[i] = 0.f;\n  rw_keep<NA>(d);\n  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll 1\n  for (int s = 0; s < NSTG; s++) {\n    const int sl = s % NSLOT;\n    rt_mbwait(bars + 8 * sl, (uint32_t)((s / NSLOT) & 1));\n    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();\n    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();\n#pragma unroll\n    for (int q = 0; q < 4; q++) {\n      const uint32_t sb = base + sl * SB + q * 32;\n      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n        const uint64_t db = rw_desc(sb + h * WN * 128);\n        rw_mma<WN>(d + h * (WN / 2), dh, db);\n        rw_mma<WN>(d + h * (WN / 2), dl, db);\n      }\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    if (s >= 1) {\n      asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");  // stage s - 1 retired in this warp\n      rw_keep<NA>(d);\n      if ((tid & 31) == 0 && s - 1 + NSLOT < NSTG) {\n        if constexpr (MC) {\n#pragma unroll\n          for (uint32_t q = 0; q < CL; q++) rt_rarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT), q);\n        } else {\n          rt_mbarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT));\n        }\n      }\n      asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n    }\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n  rw_keep<NA>(d);\n  rt_cbar();\n  if (ST && tid == 0) ts[4] = rw_gt();\n  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int h = 0; h < NH; h++)\n#pragma unroll\n    for (int i = 0; i < WN / 8; i++) {\n      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;\n      const float* e = d + h * (WN / 2) + 4 * i;\n      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];\n      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];\n    }\n  if constexpr ((MODE & 4) != 0) asm volatile("bar.sync 2, 160;\\n" ::: "memory");  // staged + this call\'s tile zeroed\n  else rt_cbar();\n  if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\nbarrier.cluster.wait.acquire;\\n" ::: "memory");\n  if constexpr (KC) rt_kcsync();\n  if (ST && tid == 0) ts[5] = rw_gt();\n  if constexpr (KC) {  // MODE 2048: sum the CLK partials of this cluster in DSMEM, then one red per CLK rows\n    uint32_t rk;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    uint32_t rem[CLK];\n#pragma unroll\n    for (int q = 0; q < CLK; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rem[q]) : "r"(base), "r"(q));\n    const int mine = rows > (int)rk ? (rows - (int)rk + CLK - 1) / CLK : 0;\n    for (int i = tid; i < mine * 16; i += 128) {\n      const int r = (int)rk + CLK * (i >> 4), c4 = i & 15;\n      const uint32_t off = (uint32_t)(r * SP + 4 * c4) * 4u;\n      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n      for (int q = 0; q < CLK; q++) {\n        float4 v;\n        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rem[q] + off) : "memory");\n        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;\n      }\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, a);\n    }\n    rt_kcsync();  // no CTA leaves while a peer may still read its staging\n  } else {\n  const int rot = (MODE & 1024) ? (int)blockIdx.y * (rows / (int)gridDim.y + 1) : 0;  // MODE 1024: rotate the row order\n  for (int i = tid; i < rows * 16; i += 128) {\n    int r = i >> 4;\n    if (MODE & 1024) r = (r + rot) % rows;\n    const int c4 = i & 15;\n    rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));\n  }\n  }\n  if constexpr (ST) {\n    rt_cbar();\n    if (tid == 0) {\n      ts[6] = rw_gt();\n      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));\n#pragma unroll\n      for (int j = 0; j < 7; j++) dbg[j] = ts[j];\n      uint32_t smid; asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(smid));\n      dbg[7] = smid;\n    }\n  }\n#endif\n}\ntypedef CUresult (*RtEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\n                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\nstatic_assert(sizeof(CUtensorMap) == sizeof(RtMap), "CUtensorMap size");\nstatic int rt_map(RtMap& tm, const void* p, int rows, int K, int box_rows) {\n  static RtEncodeFn enc = nullptr;\n  if (!enc) {\n    void* fn = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (RtEncodeFn)fn;\n  }\n  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};\n  cuuint64_t strides[1] = {(cuuint64_t)K * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};\n  cuuint32_t estr[2] = {1, 1};\n  return enc((CUtensorMap*)&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\nstatic int rt_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,\n                 int* cnt, int slot, cudaStream_t st) {\n  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;\n  if (N % 64 || K % KR || m < 1 || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;\n  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;\n  static bool once = false;\n  static int slots = 0;  // co-resident CTAs (self-zeroing waits across the K splits of a tile: never launch a 2-wave grid)\n  if (!once) {\n    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    int per = 0, dev = 0, sms = 0;\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, (MODE & 4) ? 192 : 160, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n    slots = per * sms;\n    once = true;\n  }\n  constexpr int CL = (MODE & 512) ? 2 : 4;\n  constexpr int CLK = (MODE & 4096) ? 4 : 2;\n  if ((MODE & 2048) && (K / KR) % CLK) return -4;\n  if ((MODE & 4) && ((MODE & 32) || (MODE & 2048))) {  // clustered + self-zeroing: every cluster must be co-resident\n    cudaLaunchConfig_t oc = {};\n    oc.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n    oc.blockDim = dim3(192, 1, 1);\n    oc.dynamicSmemBytes = SM;\n    cudaLaunchAttribute oa[1];\n    oa[0].id = cudaLaunchAttributeClusterDimension;\n    oa[0].val.clusterDim.x = (MODE & 32) ? CL : 1; oa[0].val.clusterDim.y = (MODE & 2048) ? CLK : 1; oa[0].val.clusterDim.z = 1;\n    oc.attrs = oa; oc.numAttrs = 1;\n    int maxcl = -1;\n    if (cudaOccupancyMaxActiveClusters(&maxcl, kern, &oc) != cudaSuccess) { cudaGetLastError(); return -31; }\n    const int need = (MODE & 32) ? (N / 64 / CL) * (K / KR) * ((m + TOKS - 1) / TOKS) : (N / 64) * (K / KR / CLK) * ((m + TOKS - 1) / TOKS);\n    if (maxcl < need) return -31;\n  }\n  if ((MODE & 4) && (N / 64) * (K / KR) * ((m + TOKS - 1) / TOKS) > slots) return -30;\n  constexpr bool MC = (MODE & 32) != 0;\n  RtMap tx, th, tl;\n  int r = rt_map(tx, x, m, K, MC ? TOKS / CL : TOKS);\n  if (!r) r = rt_map(th, hi, N, K, 64);\n  if (!r) r = rt_map(tl, lo, N, K, 64);\n  if (r) return r;\n  if (MC && (N / 64) % CL) return -4;\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3((MODE & 4) ? 192 : 160, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = MC ? CL : 1; at[0].val.clusterDim.y = (MODE & 2048) ? CLK : 1; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at;\n  cfg.numAttrs = (MC || (MODE & 2048)) ? 1 : 0;\n  if (cudaLaunchKernelEx(&cfg, kern, tx, th, tl, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();\n  return (int)cudaGetLastError();\n}\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\nstatic int rt_occ(int m, int N, int K) {  // co-resident clusters of 4 (MODE 32) or CTAs per SM\n  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;\n  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;\n  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n  const int nt = (MODE & 4) ? 192 : 160;\n  int n = -1;\n  if (!(MODE & 32) && !(MODE & 2048)) {\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, nt, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    return n;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(nt, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = (MODE & 32) ? ((MODE & 512) ? 2 : 4) : 1;\n  at[0].val.clusterDim.y = (MODE & 2048) ? ((MODE & 4096) ? 4 : 2) : 1;\n  at[0].val.clusterDim.z = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }\n  return n;\n}\nint64_t rwocc(int64_t v, int64_t m, int64_t N, int64_t K) {\n  switch (v) {\n@@RTOCC@@\n@@RWOCC@@\n  }\n  return -2;\n}\nint64_t rwrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor cnt) {\n  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0) || !x.is_contiguous() || !out.is_contiguous()) return -10;\n  if (((uintptr_t)out.data_ptr() & 15) || ((uintptr_t)x.data_ptr() & 15)) return -11;\n  if (cnt.numel() < 128 * 64 * 2) return -12;\n  if (v >= 20000 && cnt.numel() < 16384 + 2 * 8 * 1024) return -13;\n  const __nv_bfloat16 *xp = (const __nv_bfloat16*)x.data_ptr(), *h = (const __nv_bfloat16*)hi.data_ptr(), *l = (const __nv_bfloat16*)lo.data_ptr();\n  float* o = out.data_ptr<float>();\n  int* c = cnt.data_ptr<int>();\n  const int m = x.size(0), N = out.size(1), K = x.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n  switch (v) {\n@@RWCASES@@\n@@RTCASES@@\n  }\n  return -2;\n}\n'
    RWFLAGS = ['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a', '-DNDEBUG']
    RWV = {100: (256, 4, 4, 128, 128, 1), 101: (256, 8, 8, 128, 128, 1), 102: (128, 4, 4, 128, 128, 2), 103: (512, 8, 6, 128, 128, 1), 110: (256, 4, 4, 256, 256, 1), 111: (256, 8, 8, 256, 256, 1), 112: (128, 4, 4, 256, 256, 2), 113: (256, 8, 8, 256, 128, 1), 114: (512, 8, 4, 256, 256, 1)}
    RWV = {k: v + (0, 1) for k, v in RWV.items()}
    RWV.update({104: (256, 4, 3, 128, 128, 2, 0, 1), 105: (256, 4, 2, 128, 128, 2, 0, 1), 106: (256, 4, 2, 128, 128, 2, 4, 1), 120: RWV[100][:6] + (4, 1), 121: RWV[100][:6] + (0, 2), 123: RWV[100][:6] + (4, 2), 126: RWV[101][:6] + (4, 1), 127: RWV[102][:6] + (4, 1), 107: (256, 4, 3, 128, 128, 2, 4, 1), 140: (256, 4, 3, 128, 128, 2, 4, 2), 141: (256, 4, 3, 128, 128, 2, 0, 2), 142: RWV[101][:6] + (4, 2), 150: RWV[101][:6] + (12, 1), 151: (256, 4, 3, 128, 128, 2, 12, 1), 152: (256, 4, 4, 128, 128, 1, 12, 1), 130: RWV[113][:6] + (4, 1), 131: RWV[113][:6] + (0, 2), 136: RWV[112][:6] + (4, 1)})
    RWV.update({108: (512, 8, 3, 128, 128, 2, 0, 1)})
    RWST = (101, 104, 107, 103, 108, 113, 130)
    RWV.update({v + 20000: RWV[v][:6] + (RWV[v][6] | 16, RWV[v][7]) for v in RWST})
    RTV = {200: (512, 6, 128, 128, 1, 4), 201: (256, 3, 128, 128, 2, 4), 202: (256, 4, 256, 128, 1, 4), 203: (512, 4, 256, 128, 1, 4), 204: (1024, 6, 128, 128, 1, 4), 206: (512, 6, 128, 128, 1, 0), 210: (256, 4, 128, 128, 1, 4), 211: (256, 3, 128, 128, 2, 4), 230: (512, 6, 128, 128, 1, 32), 231: (256, 3, 128, 128, 2, 32), 232: (256, 4, 128, 128, 1, 32), 240: (512, 6, 128, 128, 1, 68), 241: (256, 3, 128, 128, 2, 68), 242: (256, 4, 128, 128, 1, 68), 250: (128, 3, 128, 128, 2, 4), 251: (256, 3, 128, 128, 2, 132), 252: (512, 3, 128, 128, 2, 4), 253: (256, 3, 128, 128, 2, 196), 254: (128, 3, 128, 128, 2, 132), 255: (512, 3, 128, 128, 2, 132), 256: (256, 3, 128, 128, 1, 548), 257: (512, 3, 128, 128, 1, 548), 258: (512, 3, 128, 128, 1, 32), 261: (256, 3, 128, 128, 2, 36), 262: (256, 3, 128, 128, 2, 548), 263: (256, 4, 128, 128, 2, 36), 264: (512, 3, 128, 128, 2, 36), 265: (256, 3, 128, 128, 2, 1028), 266: (256, 3, 128, 128, 2, 1156), 267: (256, 3, 128, 128, 2, 1220), 268: (256, 4, 128, 128, 1, 132), 269: (256, 4, 128, 128, 1, 1156), 270: (256, 3, 128, 128, 2, 2180), 271: (256, 3, 128, 128, 2, 6276), 272: (256, 3, 128, 128, 2, 2052), 273: (256, 3, 128, 128, 2, 6148), 274: (512, 3, 128, 128, 2, 6276), 275: (256, 3, 128, 128, 2, 3076), 276: (256, 3, 128, 128, 2, 2116), 277: (256, 4, 128, 128, 1, 2052), 278: (256, 3, 64, 64, 1, 4), 282: (512, 6, 128, 128, 1, 2052), 283: (512, 6, 128, 128, 1, 3076), 284: (512, 6, 128, 128, 1, 6148), 285: (256, 2, 128, 128, 2, 132), 286: (256, 2, 128, 128, 2, 4), 288: (256, 3, 128, 128, 2, 3204), 289: (256, 3, 128, 128, 2, 3140), 290: (256, 4, 128, 128, 1, 1156)}
    RTV.update({v + 20000: c[:5] + (c[5] | 16,) for v, c in list(RTV.items())})
    RWLAD = True
    if RWLAD:
        RWV.update({k + 1000 * md: RWV[k][:6] + (md, 1) for k in (101, 104) for md in (1, 2, 3)})

    def _rwwg(n):
        r = n // 2
        regs = ', '.join(('%%%d' % i for i in range(r)))
        outs = ', '.join(('"+f"(d[%d])' % i for i in range(r)))
        return '__device__ __forceinline__ void rw_mma%d(float* d, uint64_t a, uint64_t b) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;\\n"\n    : %s : "l"(a), "l"(b));\n#endif\n}\n' % (n, n, regs, r, r + 1, outs)

    def _rwsrc():
        use = {v: c for v, c in RWV.items() if RWALL or v in {p[1] for p in RSP}}
        ruse = {v: c for v, c in RTV.items() if RWALL or v in {p[1] for p in RSP}}
        rtc = '\n'.join(('    case %d: return rt_go<%s>(xp, h, l, o, m, N, K, c, %d, st);' % (v, ', '.join(map(str, c)), 64 + i) for i, (v, c) in enumerate(sorted(RTV.items())) if v in ruse))
        cases = '\n'.join(('    case %d: return rw_go<%s>(xp, h, l, o, m, N, K, c, %d, st);' % (v, ', '.join(map(str, c)), i) for i, (v, c) in enumerate(sorted(RWV.items())) if v in use))
        occ = '\n'.join(('    case %d: return rw_occ<%s>(m, N, K);' % (v, ', '.join(map(str, c))) for v, c in sorted(use.items())))
        return RWCU.replace('@@WG@@', _rwwg(128) + _rwwg(256)).replace('@@RWCASES@@', cases).replace('@@RWOCC@@', occ).replace('@@RTCASES@@', rtc).replace('@@RTOCC@@', '\n'.join(('    case %d: return rt_occ<%s>(m, N, K);' % (v, ', '.join(map(str, c))) for v, c in sorted(ruse.items()))))
    _rwmod = []

    def _rwext():
        if not _rwmod:
            import zlib
            t = time.time()
            src = _rwsrc()
            import os
            arch = os.environ.get('TORCH_CUDA_ARCH_LIST')
            os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
            try:
                _rwmod.append(_prep_inline('rw29_%x' % zlib.crc32(src.encode()), cpp_sources='int64_t rwrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rwocc(int64_t, int64_t, int64_t, int64_t);', cuda_sources=src, functions=['rwrun', 'rwocc'], extra_cuda_cflags=RWFLAGS, verbose=False))
            finally:
                if arch is None:
                    os.environ.pop('TORCH_CUDA_ARCH_LIST', None)
                else:
                    os.environ['TORCH_CUDA_ARCH_LIST'] = arch
        return _rwmod[0]
    RSPALL = [('rs64k32', 0, True, (128, 256)), ('rp64k32s4', 5, True, (128,)), ('rp64k32s2', 6, True, (128,)), ('rp64k64x2', 7, True, (128,)), ('rp64k32sc', 8, False, (128,)), ('rv64k32', 9, True, (256,)), ('rv64k64x2', 10, True, (256,)), ('rv64k32sc', 11, False, (256,)), ('rw64k32s4', 100, True, (128,)), ('rw64k32s8', 101, True, (128, 256)), ('rw64k64s4x2', 102, True, (128, 256)), ('rw64k16r6', 103, True, (128,)), ('rwv64k32s4', 110, True, (256,)), ('rwv64k32s8', 111, True, (256,)), ('rwv64k64s4x2', 112, True, (256,)), ('rwv64k32s8h2', 113, True, (256,)), ('rwv64k16r4', 114, True, (256,)), ('rw64k32s4z', 120, False, (128,)), ('rw64k32s4c2', 121, True, (128,)), ('rw64k32s4zc2', 123, False, (128,)), ('rw64k32s8z', 126, False, (128, 256)), ('rw64k64s4x2z', 127, False, (128, 256)), ('rw64k32r3x2', 104, True, (128, 256)), ('rw64k32r2x2', 105, True, (128, 256)), ('rw64k32r2x2z', 106, False, (128, 256)), ('rw64k32r3x2z', 107, False, (128, 256)), ('rw64k16r3x2', 108, True, (128, 256)), ('rw64k32r3x2zc2', 140, False, (128, 256)), ('rw64k32r3x2c2', 141, True, (128, 256)), ('rw64k32s8zc2', 142, False, (128,)), ('rw64k32s8zr', 150, False, (128, 256)), ('rw64k32r3x2zr', 151, False, (128, 256)), ('rw64k32s4zr', 152, False, (128,)), ('rt64k16b6z', 200, False, (128, 256)), ('rt64k32b3x2z', 201, False, (128, 256)), ('rtv64k32b4z', 202, False, (256,)), ('rtv64k16b4z', 203, False, (256,)), ('rt64k8b6z', 204, False, (128, 256)), ('rt64k16b6', 206, True, (128, 256)), ('rt64k32b4z', 210, False, (128, 256)), ('rt64k32b3x2bz', 211, False, (128,)), ('rt64k16b6m', 230, True, (128, 256)), ('rt64k32b3x2m', 231, True, (128, 256)), ('rt64k32b4m', 232, True, (128,)), ('rt64k16b6zp', 240, False, (128, 256)), ('rt64k32b3x2zp', 241, False, (128, 256)), ('rt64k32b4zp', 242, False, (128,)), ('rwv64k32s8h2z', 130, False, (256,)), ('rwv64k32s8h2c2', 131, True, (256,)), ('rwv64k64s4x2z', 136, False, (256,))]
    RSP = [p for p in RSPALL if p[0] in ('rw64k32s8z', 'rw64k32r3x2z', 'rt64k32b4z', 'rt64k32b3x2bz', 'rt64k32b3x2z', 'rt64k16b6z')]
    RSP = [(nm, v, zf, {'rw64k32s8z': (128,), 'rt64k32b4z': (128,), 'rt64k32b3x2bz': (128,), 'rw64k32r3x2z': (256,), 'rt64k16b6z': (256,)}.get(nm, ms)) for nm, v, zf, ms in RSP]
    RSP = RSP + [('rt64k32b4x2ze', 268, False, (128,)), ('rt64k32b3x2zk2pr', 289, False, (128, 256))]
    RSP = sorted(RSP, key=lambda p: 0 if p[0] == 'rt64k32b3x2z' else 1)
    RWALL = False

    def _rscall(st, p, x, out):
        if p[2]:
            out.zero_()
        if p[1] >= 100:
            return _rwext().rwrun(p[1], x if x.data_ptr() % 16 == 0 else x.clone(), st['rs_hi'], st['rs_lo'], out, st['rw_cnt'])
        return _gvext().rsrun(p[1], x, st['rs_hi'], st['rs_lo'], out, st['rs_ws'], st['rs_cnt'])

    def _rsbake(st):
        dev = st['router_raw'].device
        st['rs_hi'], st['rs_lo'] = (st['router_hl'][:256].contiguous(), st['router_hl'][256:].contiguous())
        st['rs_ws'] = torch.zeros((256 * 256,), dtype=torch.float32, device=dev)
        st['rs_cnt'] = torch.zeros((64,), dtype=torch.int32, device=dev)
        st['rw_cnt'] = torch.zeros((16384 + 2 * 8 * 1024,), dtype=torch.int32, device=dev)
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(4242)
        w = st['router_raw']
        rexact = st['rs_hi'].float() + st['rs_lo'].float()
        n, K = w.shape
        rw = False
        r6pre = {}
        for m in (128, 256):
            xx = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            oo = torch.empty((m, n), dtype=torch.float32, device=dev)
            r6pre[m] = _time_us(lambda a, b: _r6(a, 'router', n, st), xx, oo, flush, sink)
        if time.time() - _T0 < PREPARE_BUDGET_S - 60:
            try:
                _rwext()
                rw = True
            except Exception as error:
                pass
        for m in (128, 256):
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.float32, device=dev)
            r6 = lambda xx, oo: _r6(xx, 'router', n, st)
            r6med = _time_us(r6, x, out, flush, sink)

            def _try(name, v, zf):
                plan = (-7, v, zf, None, n, None, None)
                fn = lambda xx, oo, plan=plan: _rscall(st, plan, xx, oo)
                try:
                    if fn(x, out) != 0:
                        return None
                    ok, msg = _validate(fn, w, m, n, True, gen, rexact, {128: 121, 256: 250}[m])
                    if not ok:
                        return None
                except Exception as error:
                    return None
                return (fn, plan)
            prov = next((p for p in RSP if p[0] == 'rt64k32b3x2z' and m in p[3] and (not (p[1] >= 100 and (not rw)))), None)
            refn, refp, refmed, reffn = ('r6', None, r6med, r6)
            cands, done = ([], set())
            if prov is not None:
                done.add(prov[0])
                got = _try(prov[0], prov[1], prov[2])
                if got is not None:
                    fn, plan = got
                    us = _time_us(fn, x, out, flush, sink, base=r6)
                    rn, rm, isp = _refsel(prov[0], us, 'r6', r6med, RWIN_RS)
                    if isp:
                        refn, refp, refmed, reffn = (rn, plan, rm, fn)
                    else:
                        cands.append((prov[0], plan, _LAST[0][0]))
            for name, v, zf, ms in RSP:
                if m not in ms or (v >= 100 and (not rw)) or name in done:
                    continue
                if time.time() - _T0 > PREPARE_BUDGET_S:
                    continue
                got = _try(name, v, zf)
                if got is None:
                    continue
                fn, plan = got
                us = _time_us(fn, x, out, flush, sink, base=reffn)
                cands.append((name, plan, _LAST[0][0]))
            best = _pickrule((refn, refp, refmed), cands, MARGIN_RS)
            if m == 128:
                pass
            if best[1] is not None:
                st['sel']['router', m] = best[1]
        st['rs_ws'].zero_()
        st['rs_cnt'].zero_()
        torch.cuda.synchronize()

    def kernel_fn(data, state):
        cfg = data['config']
        layer, n = (cfg['layer'], cfg['n'])
        x = data['x']
        if 'cpu' in state:
            w = state['raw'][layer]
            return x.float() @ w[:n].float().t() if layer == 'router' else x @ w[:n].t()
        rp = state.get('rq', {}).get((layer, x.shape[0]))
        if rp is not None and rp['n'] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            if _rqcall(state, rp, x.contiguous(), out) == 0:
                return out
        p = state['sel'].get((layer, _bk(x.shape[0])))
        if p is not None and p[4] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
            _gvcall(state, p, x.contiguous(), out)
            return out
        return _r6(x, layer, n, state)

    def _r6(x, layer, n, state):
        p = state['gv'].get((layer, _bk(x.shape[0])))
        if p is not None and p[4] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
            _gvcall(state, p, x.contiguous(), out)
            return out
        return _v12(x, layer, n, state)

    def _v12(x, layer, n, state):
        m = x.shape[0]
        if _cublas(layer, m):
            i = state['lt'].get((layer, m))
            if i is None:
                return x @ state[layer + '_raw'][:n].T
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _ext().lt_mm(x.contiguous(), state[layer + '_raw'], state[layer + '_t'], out, n, i)
            return out
        if layer == 'router' and m > 32:
            i = state['lt'].get(('router', m))
            if i is None:
                a = torch.mm(x, state['router_hl_t'], out_dtype=torch.float32)
            else:
                a = torch.empty((m, 2 * n), dtype=torch.float32, device=x.device)
                _ext().lt_mm(x.contiguous(), state['router_hl'], state['router_hl_t'], a, 2 * n, i)
            return a[:, :n] + a[:, n:]
        A, A2 = state[layer]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        if layer == 'router' and m <= 32 and RTR:
            _ext().run3(A, A2, x.contiguous(), out, state['ws'], state['cnt'], n)
            return out
        (_ext().run2 if V6 and m <= 32 else _ext().run)(A, A2 if A2 is not None else state['none'], x.contiguous(), out, state['ws'], state['cnt'], n)
        return out
    RQV = [('f12', 128, 8, 1, 5, 0, 0, 0), ('f12x', 128, 8, 1, 6, 0, 0, 0), ('s0', 128, 8, 1, 1, 0, 0, 0), ('s1', 128, 8, 1, 2, 0, 0, 0), ('s2', 128, 8, 1, 3, 0, 0, 0), ('s3', 128, 8, 1, 4, 0, 0, 0), ('s3g2', 128, 8, 2, 4, 0, 0, 0), ('s3m1', 128, 8, 1, 4, 1, 0, 0), ('s3m2', 128, 8, 1, 4, 2, 0, 0), ('s3m2s7', 128, 7, 1, 4, 2, 0, 0), ('s3s6', 128, 6, 1, 4, 0, 0, 0), ('s3s5', 128, 5, 1, 4, 0, 0, 0), ('s3s4', 128, 4, 1, 4, 0, 0, 0), ('s3s6h', 128, 6, 1, 4, 0, 0, 1), ('s3s5h', 128, 5, 1, 4, 0, 0, 1), ('s3s6g2', 128, 6, 2, 4, 0, 0, 0), ('s1s6', 128, 6, 1, 2, 0, 0, 0), ('s1s5', 128, 5, 1, 2, 0, 0, 0), ('s4s6z', 128, 6, 1, 0, 0, 0, 2), ('s4s5z', 128, 5, 1, 0, 0, 0, 2), ('s4s6hz', 128, 6, 1, 0, 0, 0, 3), ('s4s5hz', 128, 5, 1, 0, 0, 0, 3), ('s4s5hzi', 128, 5, 1, 0, 0, 1, 3), ('s4s5zi', 128, 5, 1, 0, 0, 1, 2), ('s4s5zni', 128, 5, 1, 0, 0, 1, 2097154), ('s4s5zwi', 128, 5, 1, 0, 0, 1, 9437186), ('s4hz', 128, 8, 1, 0, 0, 0, 3), ('n256s5hz', 256, 5, 1, 0, 0, 0, 3), ('n256s4hz', 256, 4, 1, 0, 0, 0, 3), ('n256s5z', 256, 5, 1, 0, 0, 0, 2), ('n256s5m1hzmEH', 256, 5, 1, 0, 1, 0, 65603), ('n256s5m1hzm', 256, 5, 1, 0, 1, 0, 67), ('s3s7', 128, 7, 1, 4, 0, 0, 0), ('s3h', 128, 8, 1, 4, 0, 0, 1), ('s3m2h', 128, 8, 1, 4, 2, 0, 1), ('s4m2z', 128, 8, 1, 0, 2, 0, 3), ('r8m2', 128, 8, 1, 8, 2, 0, 0), ('s3m2i', 128, 8, 1, 4, 2, 1, 0), ('s3g2m1', 128, 8, 2, 4, 1, 0, 0), ('s4', 128, 8, 1, 0, 0, 0, 1), ('s4m1', 128, 8, 1, 0, 1, 0, 1), ('s4z', 128, 8, 1, 0, 0, 0, 3), ('s4m1z', 128, 8, 1, 0, 1, 0, 3), ('s4g2m1z', 128, 8, 2, 0, 1, 0, 3), ('ep', 128, 8, 1, 7, 0, 0, 0), ('epst', 128, 8, 1, 7, 0, 0, 4), ('ep0', 128, 8, 1, 7, 0, 0, 8), ('s4st', 128, 8, 1, 0, 0, 0, 5), ('s4zi', 128, 8, 1, 0, 0, 1, 3), ('r8', 128, 8, 1, 8, 0, 0, 0), ('r10', 128, 8, 1, 10, 0, 0, 0), ('r8m1', 128, 8, 1, 8, 1, 0, 0), ('s3i', 128, 8, 1, 4, 0, 1, 0), ('s3m1i', 128, 8, 1, 4, 1, 1, 0), ('s4m1zi', 128, 8, 1, 0, 1, 1, 3), ('t32s5z', 32, 5, 1, 0, 0, 0, 2), ('t32s5hz', 32, 5, 1, 0, 0, 0, 3), ('t32s8z', 32, 8, 1, 0, 0, 0, 2), ('t32s8hz', 32, 8, 1, 0, 0, 0, 3), ('t32s12z', 32, 12, 1, 0, 0, 0, 2), ('t32s12hz', 32, 12, 1, 0, 0, 0, 3), ('t32g2s8z', 32, 8, 2, 0, 0, 0, 2), ('t32m2s8z', 32, 8, 1, 0, 2, 0, 2), ('t32s8zi', 32, 8, 1, 0, 0, 1, 2), ('h32s8', 32, 8, 1, 0, 0, 0, 20), ('h32s8z', 32, 8, 1, 0, 0, 0, 18), ('h32s12', 32, 12, 1, 0, 0, 0, 20), ('h32s12z', 32, 12, 1, 0, 0, 0, 18), ('t16s5z', 16, 5, 1, 0, 0, 0, 2), ('t16s5hz', 16, 5, 1, 0, 0, 0, 3), ('t16s8z', 16, 8, 1, 0, 0, 0, 2), ('t16s8hz', 16, 8, 1, 0, 0, 0, 3), ('t16s12z', 16, 12, 1, 0, 0, 0, 2), ('t16s12hz', 16, 12, 1, 0, 0, 0, 3), ('t16g2s8z', 16, 8, 2, 0, 0, 0, 2), ('t16m2s8z', 16, 8, 1, 0, 2, 0, 2), ('t16s8zi', 16, 8, 1, 0, 0, 1, 2), ('h16s8', 16, 8, 1, 0, 0, 0, 20), ('h16s8z', 16, 8, 1, 0, 0, 0, 18), ('h16s12', 16, 12, 1, 0, 0, 0, 20), ('h16s12z', 16, 12, 1, 0, 0, 0, 18), ('t32s3z', 32, 3, 1, 0, 0, 0, 2), ('t32s3hz', 32, 3, 1, 0, 0, 0, 3), ('t32s4z', 32, 4, 1, 0, 0, 0, 2), ('t32s4hz', 32, 4, 1, 0, 0, 0, 3), ('t32s5hzi', 32, 5, 1, 0, 0, 1, 3), ('t16s3z', 16, 3, 1, 0, 0, 0, 2), ('t16s3hz', 16, 3, 1, 0, 0, 0, 3), ('t16s4z', 16, 4, 1, 0, 0, 0, 2), ('t16s4hz', 16, 4, 1, 0, 0, 0, 3), ('t16s5hzi', 16, 5, 1, 0, 0, 1, 3), ('t32s5hze', 32, 5, 1, 0, 0, 0, 35), ('t32s5ze', 32, 5, 1, 0, 0, 0, 34), ('t32s6hze', 32, 6, 1, 0, 0, 0, 35), ('t32s6hz', 32, 6, 1, 0, 0, 0, 3), ('t32s5hzei', 32, 5, 1, 0, 0, 1, 35), ('t32s6hzei', 32, 6, 1, 0, 0, 1, 35), ('t16s5hze', 16, 5, 1, 0, 0, 0, 35), ('t16s5ze', 16, 5, 1, 0, 0, 0, 34), ('t16s6hze', 16, 6, 1, 0, 0, 0, 35), ('t16s6hz', 16, 6, 1, 0, 0, 0, 3), ('t16s5hzei', 16, 5, 1, 0, 0, 1, 35), ('t16s6hzei', 16, 6, 1, 0, 0, 1, 35), ('h128s8e', 128, 8, 1, 0, 0, 0, 52), ('h128s5e', 128, 5, 1, 0, 0, 0, 52), ('h32s4e', 32, 4, 1, 0, 0, 0, 52), ('h32s5e', 32, 5, 1, 0, 0, 0, 52), ('s4s5hze', 128, 5, 1, 0, 0, 0, 35), ('s4s5hzem', 128, 5, 1, 0, 0, 0, 99), ('s4s5hzer', 128, 5, 1, 0, 0, 0, 163), ('s4s5hzemr', 128, 5, 1, 0, 0, 0, 227), ('s4s5hzen', 128, 5, 1, 0, 0, 0, 547), ('s4s5hzem2', 128, 5, 1, 0, 2, 0, 35), ('s4s5hzemf', 128, 5, 1, 0, 0, 0, 16483), ('s4s5hzemi', 128, 5, 1, 0, 0, 1, 99), ('s4s5hzeri', 128, 5, 1, 0, 0, 1, 163), ('s4s5hzemfi', 128, 5, 1, 0, 0, 1, 16483), ('s4s5hzew', 128, 5, 1, 0, 0, 0, 32803), ('s4s5hzewi', 128, 5, 1, 0, 0, 1, 32803), ('s4s5hzemw', 128, 5, 1, 0, 0, 0, 32867), ('s4s5hzemwi', 128, 5, 1, 0, 0, 1, 32867), ('s4s5hzeni', 128, 5, 1, 0, 0, 1, 547), ('h128s5', 128, 5, 1, 0, 0, 0, 20), ('h128s5z', 128, 5, 1, 0, 0, 0, 18), ('h128s8', 128, 8, 1, 0, 0, 0, 20), ('h128s8z', 128, 8, 1, 0, 0, 0, 18), ('s4s5zw', 128, 5, 1, 0, 0, 0, 9437186), ('s4s5hzw', 128, 5, 1, 0, 0, 0, 9437187), ('s4s5zn', 128, 5, 1, 0, 0, 0, 2097154), ('s4s5hzn', 128, 5, 1, 0, 0, 0, 2097155), ('s4s5zEH', 128, 5, 1, 0, 0, 0, 65538), ('s4s5hzEH', 128, 5, 1, 0, 0, 0, 65539), ('t32s5hzw', 32, 5, 1, 0, 0, 0, 9437187), ('t32s6hzw', 32, 6, 1, 0, 0, 0, 9437187), ('t32s5zw', 32, 5, 1, 0, 0, 0, 9437186), ('h32s5hzw', 32, 5, 1, 0, 0, 0, 9437204), ('h32s4hzw', 32, 4, 1, 0, 0, 0, 9437204), ('t32s5hzwE', 32, 5, 1, 0, 0, 0, 9437219), ('t32s6hzwE', 32, 6, 1, 0, 0, 0, 9437219), ('t32s5hzn', 32, 5, 1, 0, 0, 0, 2097155), ('t32s6hzn', 32, 6, 1, 0, 0, 0, 2097155), ('t32s5zn', 32, 5, 1, 0, 0, 0, 2097154), ('h32s5hzn', 32, 5, 1, 0, 0, 0, 2097156), ('h32s4hzn', 32, 4, 1, 0, 0, 0, 2097156), ('t32s5hzwi', 32, 5, 1, 0, 0, 1, 9437187), ('t32s5hzni', 32, 5, 1, 0, 0, 1, 2097155), ('t16s4hzw', 16, 4, 1, 0, 0, 0, 9437187), ('t16s5hzw', 16, 5, 1, 0, 0, 0, 9437187), ('h16s5hzw2', 16, 5, 1, 0, 0, 0, 9438227), ('t16s4hzn', 16, 4, 1, 0, 0, 0, 2097155), ('t16s5hzn', 16, 5, 1, 0, 0, 0, 2097155), ('t16s5hzwi', 16, 5, 1, 0, 0, 1, 9437187), ('t16s5hzni', 16, 5, 1, 0, 0, 1, 2097155), ('s4s6hze', 128, 6, 1, 0, 0, 0, 35), ('s4s7hze', 128, 7, 1, 0, 0, 0, 35), ('s4s8hze', 128, 8, 1, 0, 0, 0, 35), ('s4s8hzeEH', 128, 8, 1, 0, 0, 0, 65571), ('s4s5hzeEH', 128, 5, 1, 0, 0, 0, 65571), ('s4s6hzeEH', 128, 6, 1, 0, 0, 0, 65571), ('s4s5hzem1', 128, 5, 1, 0, 1, 0, 35), ('s4s5hzem2', 128, 5, 1, 0, 2, 0, 35), ('h128s6e', 128, 6, 1, 0, 0, 0, 52), ('h128s10e', 128, 10, 1, 0, 0, 0, 52), ('h128s8eg2', 128, 8, 2, 0, 0, 0, 52), ('h128s10eg2', 128, 10, 2, 0, 0, 0, 52), ('h128s8em1', 128, 8, 1, 0, 1, 0, 52), ('s4s5hze2', 128, 5, 2, 0, 0, 0, 35), ('s4s6hze2', 128, 6, 2, 0, 0, 0, 35), ('s4s5hzei', 128, 5, 1, 0, 0, 1, 35), ('h128s8ei', 128, 8, 1, 0, 0, 1, 52), ('h32s5hze2', 32, 5, 1, 0, 0, 0, 1075), ('h32s5hze2i', 32, 5, 1, 0, 0, 1, 1075), ('h32s6hze2', 32, 6, 1, 0, 0, 0, 1075), ('h32s8hze2', 32, 8, 1, 0, 0, 0, 1075), ('h32s5ze2', 32, 5, 1, 0, 0, 0, 1074), ('h32s4hze2', 32, 4, 1, 0, 0, 0, 1075), ('h32s7hze2', 32, 7, 1, 0, 0, 0, 1075), ('f32s5hze2', 32, 5, 1, 0, 0, 0, 2083), ('f32s5hze2i', 32, 5, 1, 0, 0, 1, 2083), ('h16s5hze2', 16, 5, 1, 0, 0, 0, 1075), ('h16s5hze2i', 16, 5, 1, 0, 0, 1, 1075), ('h16s8hze2', 16, 8, 1, 0, 0, 0, 1075), ('h16s4hze2', 16, 4, 1, 0, 0, 0, 1075), ('h16s6hze2', 16, 6, 1, 0, 0, 0, 1075), ('h16s7hze2', 16, 7, 1, 0, 0, 0, 1075), ('f16s5hze2', 16, 5, 1, 0, 0, 0, 2083), ('d1s5hze', 128, 5, 1, 0, 0, 0, 4131), ('d2s5hze', 128, 5, 1, 0, 0, 0, 12323), ('d2s5hzw', 128, 5, 1, 0, 0, 0, 9449507), ('d2s5hzwP', 128, 5, 1, 0, 0, 0, 42999939), ('s4s5hzwP', 128, 5, 1, 0, 0, 0, 42991619), ('A5h', 128, 5, 1, 0, 0, 0, 42991651), ('A6m', 128, 6, 1, 0, 0, 0, 311427171), ('T6h', 32, 6, 1, 0, 0, 0, 42991651), ('T6m', 32, 6, 1, 0, 0, 0, 42991715), ('d1s5hzei', 128, 5, 1, 0, 0, 1, 4131), ('d2s5hzei', 128, 5, 1, 0, 0, 1, 12323), ('d0s5hzen', 128, 5, 1, 0, 0, 0, 4643), ('d0s5hzeni', 128, 5, 1, 0, 0, 1, 4643), ('t32d1s5hze', 32, 5, 1, 0, 0, 0, 4131), ('t32d2s5hze', 32, 5, 1, 0, 0, 0, 12323), ('t32d1s5hzei', 32, 5, 1, 0, 0, 1, 4131), ('m2s3m1hz', 128, 3, 2, 0, 1, 0, 3), ('m2s4m1hz', 128, 4, 2, 0, 1, 0, 3), ('m2s3m1h', 128, 3, 2, 0, 1, 0, 1), ('m2s4m1h', 128, 4, 2, 0, 1, 0, 1), ('m2s3m1hze', 128, 3, 2, 0, 1, 0, 35), ('m2s4m1hze', 128, 4, 2, 0, 1, 0, 35), ('m2s3m2hz', 128, 3, 2, 0, 2, 0, 3), ('m2s4m2hz', 128, 4, 2, 0, 2, 0, 3), ('m2s3m1z', 128, 3, 2, 0, 1, 0, 2), ('m2s4m1z', 128, 4, 2, 0, 1, 0, 2), ('m2s3m1zEH', 128, 3, 2, 0, 1, 0, 65538), ('m2s4m1zEH', 128, 4, 2, 0, 1, 0, 65538), ('m2s3m1hzEH', 128, 3, 2, 0, 1, 0, 65539), ('m2s4m1hzEH', 128, 4, 2, 0, 1, 0, 65539), ('g2s5z', 128, 5, 2, 0, 0, 0, 2), ('g2s5hz', 128, 5, 2, 0, 1, 0, 3), ('g2s5hze', 128, 5, 2, 0, 1, 0, 35), ('g2s6hz', 128, 6, 2, 0, 1, 0, 3), ('g2s4hz', 128, 4, 2, 0, 1, 0, 3), ('s4s6hzew1', 128, 6, 1, 0, 1, 0, 35), ('s4s7hzew1', 128, 7, 1, 0, 1, 0, 35), ('s4s8hzew1', 128, 8, 1, 0, 1, 0, 35), ('m2s3m1hzi', 128, 3, 2, 0, 1, 1, 3), ('m2s4m1hzi', 128, 4, 2, 0, 1, 1, 3), ('d2s5z', 128, 5, 1, 0, 0, 0, 12322), ('d2s4hze', 128, 4, 1, 0, 0, 0, 12323), ('d2s6hze', 128, 6, 1, 0, 0, 0, 12323), ('d2s5hzem2', 128, 5, 1, 0, 2, 0, 12323), ('d2s3hze', 128, 3, 1, 0, 0, 0, 12323), ('d2s4z', 128, 4, 1, 0, 0, 0, 12322), ('t32s4hze', 32, 4, 1, 0, 0, 0, 35), ('t32s7hze', 32, 7, 1, 0, 0, 0, 35), ('t16s4hze', 16, 4, 1, 0, 0, 0, 35), ('t16s7hze', 16, 7, 1, 0, 0, 0, 35)]
    RQV = RQV + [(n_ + 'S', *[v_ for v_ in RQV if v_[0] == n_][0][1:7], [v_ for v_ in RQV if v_[0] == n_][0][7] | 1 << 27) for n_ in ('A6m', 'T6m')]
    RQMS = {nm: 2 for nm in ('m2s3m1hz', 'm2s4m1hz', 'm2s3m1h', 'm2s4m1h', 'm2s3m1hze', 'm2s4m1hze', 'm2s3m2hz', 'm2s4m2hz', 'm2s3m1z', 'm2s4m1z', 'm2s3m1zEH', 'm2s4m1zEH', 'm2s3m1hzEH', 'm2s4m1hzEH', 'm2s3m1hzi', 'm2s4m1hzi')}
    RQI = {v[0]: i for i, v in enumerate(RQV)}
    RQTOL = {1: 0.004, 2: 0.005, 3: 0.006, 4: 0.006, 5: 0.007, 6: 0.007, 7: 0.008, 8: 0.008, 9: 0.008}
    RQKS = {'pooler': 4, 'unpooler': 2, 'o': 2, 'qkv_gate': 7}
    RQPROD = ['s4s5z', 's4s5hz', 's4s5hze', 'd2s5hze', 'n256s4hz', 'n256s5hz', 'n256s5z', 's4s5zEH', 's4s5hzEH']
    RQI = {v[0]: i for i, v in enumerate(RQV)}
    RQCUR = {RQI[n] for n in ('A5h', 'A6m', 'T6h', 'T6m', 's4s5zw', 's4s5hzw', 'd2s5hzwP', 's4s5hzwP', 't32s5hzw', 't32s6hzw', 't32s5zw', 'h32s5hzw', 'h32s4hzw', 't32s5hzwE', 't32s6hzwE', 't32s5hzwi', 't16s4hzw', 't16s5hzw', 'h16s5hzw2', 't16s5hzwi')}
    RQTOL = {1: 0.004, 2: 0.005, 3: 0.006, 4: 0.006, 5: 0.007, 6: 0.007, 7: 0.008, 8: 0.008, 9: 0.008}
    RQCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <type_traits>\nstruct alignas(64) RqTmap { unsigned long long v[16]; };\nstruct RqP {\n  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]\n  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)\n  const uint32_t* esc2;              // FL bit 20: per-(warp,lane) sub-lists [KS][NB][8][32][4], sentinel-terminated\n  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load\n  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)\n  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches\n  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]\n  uint32_t* sink;\n  int m, N, K, KC, NB, walias, ncnt;\n  uint32_t Tb;\n  int usetb;\n  uint8_t tb0[264], tb1[264];  // stage start and count by CTA, from prepare()\n};\n__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nRQ_W_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra RQ_W_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n// wf_rq128b: relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter\n// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just\n// issued (P4: 95 clk) -- is not needed.\n__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(b), "r"(tx) : "memory"); }\n__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ uint4 rq_lds(uint32_t a) {\n  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;\n}\n__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged\n__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {\n  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;\n  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);\n}\n__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {\n  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);\n  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);\n}\n// wf_dilp DILP (FL bit 12): the same 36 ALU ops, written as four independent 3-deep chains: every (hl, hh) pair is\n// computed first (8 words, 20 ops, all independent), then the 16 PRMTs (all independent). rq_unit\'s per-dec form makes the\n// compiler walk the four sub-blocks in order (each PRMT waits on its own LDS->LOP3->IADD chain); here the four chains\'\n// latencies overlap. Same values, same order of A[] writes.\n__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {\n  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;\n  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;\n  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;\n  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;\n  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);\n  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);\n  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);\n  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);\n  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);\n  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);\n  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);\n  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);\n}\n// wf_rq128b WK: apply one patch-table word (bit 15 valid, 11:8 reg, 7 half, 6:0 xor7) to a decoded A fragment. The\n// predicate is per-lane but the *instruction count* is warp-uniform, so the wgmma.fence no longer waits for a walker.\n__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {\n  if (w & 0x8000u) {\n    const int r = (int)((w >> 8) & 15);\n    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);\n#pragma unroll\n    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n  }\n}\n// wf_rq128b FX2: the same walk with a fixed iteration count (warp-uniform instruction count, so the wgmma.fence of the\n// warpgroup no longer waits for the warp that happens to walk the longest list). K must be >= the max hits per stage.\n__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n#pragma unroll\n  for (int it = 0; it < 2; it++) {\n    if (nxs == (uint32_t)seq) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n      const bool me = lane == (int)((nx >> 12) & 31);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;\n      ++ei;\n      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);\n      nx = __shfl_sync(0xffffffffu, ec, ei & 31);\n      nxs = nx >> 17;\n    }\n  }\n}\n// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within\n// the CTA\'s range. The warp\'s list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read\n// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).\n__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n  while (nxs == (uint32_t)seq) {\n    if (lane == (int)((nx >> 12) & 31)) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n    }\n    ++ei;\n    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);\n    nx = __shfl_sync(0xffffffffu, ec, ei & 31);\n    nxs = nx >> 17;\n  }\n}\n// wf_dilp WPF (FL bit 13): the same walk with the next entry\'s shfl issued before the current entry\'s 16 predicated XORs,\n// so the shfl latency (the only dependent chain in the walk) hides under the apply instead of stalling the wgmma.fence.\n__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n  while (nxs == (uint32_t)seq) {\n    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);\n    if (lane == (int)((nx >> 12) & 31)) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n    }\n    ++ei;\n    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }\n    nx = nxn;\n    nxs = nx >> 17;\n  }\n}\n// FL bit 20: per-thread staged cursor.  E holds this thread\'s own escape entries sorted by stage (head = E.x),\n// hs = E.x >> 17 kept pre-shifted so the common path is one compare + one branch; no shfl, no cross-lane dependency.\n// The apply needs a runtime register index, so it is either 16 predicated XORs (if-converted -> 32 instrs EVERY stage,\n// measured: loop body 2120 vs 1120 no-escape) or a real branch around them.  asm volatile cannot be if-converted, so\n// rq_xor16 keeps the branch: common path = ISETP + BRA.  FL bit 22 = the __any_sync (warp-uniform branch) flavour.\n__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {\n  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;\n  asm volatile(\n      "{\\n\\t.reg .pred p;\\n\\t"\n      "setp.eq.u32 p, %16, 0;\\n\\t@p xor.b32 %0, %0, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 1;\\n\\t@p xor.b32 %1, %1, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 2;\\n\\t@p xor.b32 %2, %2, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 3;\\n\\t@p xor.b32 %3, %3, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 4;\\n\\t@p xor.b32 %4, %4, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 5;\\n\\t@p xor.b32 %5, %5, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 6;\\n\\t@p xor.b32 %6, %6, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 7;\\n\\t@p xor.b32 %7, %7, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 8;\\n\\t@p xor.b32 %8, %8, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 9;\\n\\t@p xor.b32 %9, %9, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 10;\\n\\t@p xor.b32 %10, %10, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 11;\\n\\t@p xor.b32 %11, %11, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 12;\\n\\t@p xor.b32 %12, %12, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 13;\\n\\t@p xor.b32 %13, %13, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 14;\\n\\t@p xor.b32 %14, %14, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 15;\\n\\t@p xor.b32 %15, %15, %17;\\n\\t}"\n      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),\n        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])\n      : "r"(r), "r"(xr));\n}\n__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }\n__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {  // if-convertible 16-way select\n  const int r = (int)((nx >> 8) & 15);\n  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n}\n__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 20: real branch\n  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }\n}\n__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 22: warp-uniform\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }\n  }\n}\n// bit 23: warp-uniform branch (__any_sync) around the asm apply -> the apply is neither if-converted nor hoisted out of\n// the loop (micro: loop body 107 vs 101 no-escape, 115 vote+select, 199 asm alone), so wgmma.fence has nothing to wait for\n__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }\n  }\n}\n// FL bit 25 (wf_escur3 H2b, ported): patch the 8 hi-byte registers instead of the 16 A registers.\n// rq_unit_ilp builds A[4g+0]=PRMT(q0,hl_g,0x5140) A[4g+1]=PRMT(q0,hl_g,0x7362) A[4g+2]=PRMT(q0,hh_g,0x5140)\n// A[4g+3]=PRMT(q0,hh_g,0x7362), so entry (reg, half) -> H[reg>>1], byte (reg&1)*2 + half => 8 predicated XORs\n// instead of 16 (half the apply block, so the taken branch over it is cheap).\n__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {\n  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;\n  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;\n  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;\n  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;\n}\n__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {\n  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);\n  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);\n  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);\n  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);\n  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);\n  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);\n  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);\n  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);\n}\n__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {\n  const uint32_t r = (nx >> 8) & 15u;\n  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));\n  const uint32_t ri = r >> 1;\n  asm volatile(\n      "{\\n\\t.reg .pred p;\\n\\t"\n      "setp.eq.u32 p, %8, 0;\\n\\t@p xor.b32 %0, %0, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 1;\\n\\t@p xor.b32 %1, %1, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 2;\\n\\t@p xor.b32 %2, %2, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 3;\\n\\t@p xor.b32 %3, %3, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 4;\\n\\t@p xor.b32 %4, %4, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 5;\\n\\t@p xor.b32 %5, %5, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 6;\\n\\t@p xor.b32 %6, %6, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 7;\\n\\t@p xor.b32 %7, %7, %9;\\n\\t}"\n      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])\n      : "r"(ri), "r"(xr));\n}\n__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }\n  }\n}\n__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0\n  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\ntemplate <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {\n#pragma unroll\n  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");\n}\n__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {\n#pragma unroll\n  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");\n}\n__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)\n  uint32_t d;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(d) : "f"(hi), "f"(lo));\n  return d;\n}\ntemplate <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);\ntemplate <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);\n@@WGMMA@@\n\ntemplate <int NT, int ST, int GSC, int PRB, int WM, int INS, int FL, int MS>\nstruct RqC {\n  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA\n  static constexpr int XBS = MS * XB, WBS = MS * WB;  // MS k64 stages per ring slot (MS = 2: merged k128 slot)\n  static constexpr int PTW = 68;  // u32 per (slot, warp): hdr, u0 mask, u1 mask, 2 patch words per lane\n  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0) + ((FL & (1 << 28)) ? 2 * XB + 1024 : 0);  // WK patch table\n};\n\n// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier\n// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier\n// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after\n// the wait_group that retires the slot\'s wgmmas). The W lane may refill a slot before the x lane: its next arrive on the\n// slot\'s full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),\n// so phases never mix. Consumers run GSC k64 stages per round: GSC full waits, one wgmma.fence, 4*GSC wgmma, one commit,\n// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).\ntemplate <int NT, int ST, int GSC, int PRB, int WM, int INS, int FL, int MS>\n__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  using C = RqC<NT, ST, GSC, PRB, WM, INS, FL, MS>;\n  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;\n  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;\n  constexpr bool IW = (FL & (1 << 28)) != 0;\n  constexpr bool MRG = (FL & 64) != 0;    // one empty barrier per slot: the x release is folded into the W release\n  constexpr bool RLAX = (FL & 128) != 0;  // relaxed (non-release) empty arrive\n  constexpr bool NOE = (FL & 512) != 0;   \n  constexpr bool FX2 = (FL & 16384) != 0;  // fixed-iteration uniform escape loop (bit 14: bit 10 is pw47\'s H2)\n  constexpr bool WK = (FL & 32768) != 0;   // patch-table walker (warp PW+3) instead of the per-warp escape list walk (bit 15: bit 11 is pw47\'s F2)\n  constexpr bool DILP = (FL & 4096) != 0; // wf_dilp: 4 independent decode chains (rq_unit_ilp)\n  constexpr bool WPF = (FL & 8192) != 0;  // wf_dilp: escape walk with the next-entry shfl prefetched\n  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)\n  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers\n  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed\n  constexpr bool WON = PRB != 7 && !RES;                               // W streamed\n  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)\n  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a\n  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps\n  constexpr bool HALF = (FL & 16) != 0;\n  static_assert(!(FL & 65536) || (NT == 128 && GSC == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))\n                || (NT == 256 && GSC == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");\n  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;\n  // wf_rq32b: 2 CTAs per SM. FL bit 10 (H2): 256-thread CTA = 4 math warps + W lane + x lane + 2 zeroing warps, HALF\n  // (64 W rows) only, launch cap 128 regs, math 216 / producer 40. FL bit 11 (F2): 384 threads, full 128 rows, launch\n  // cap 84 regs, math 104 / producer 40 (KS must double so the grid still fills 2 x 132 SMs).\n  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;\n  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");\n  constexpr int PW = H2 ? 4 : 8;                       // first producer warp (W lane = PW, x lane = PW+1, zero = PW+2..)\n  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);     // math-warp setmaxnreg target (H2 pool = 256*128, F2 = 384*80)\n  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x\n  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST\n  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;\n  // MS (k64 stages per ring slot): one full/empty barrier pair, one MS*12 KB W bulk and MS x tiles per slot; the consumer\n  // round must cover a whole slot (GSC == MS) so a slot is released exactly once per round\n  static_assert(MS == 1 || (GSC == MS && !HALF), "MS > 1: GSC == MS and no HALF");\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;\n  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;\n  const uint32_t ptab = bars + 24 * ST + 16;  // WK patch table: [slot][warp][hdr + 2 words per lane]\n  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;\n  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA\n  const int s0 = p.usetb ? (int)p.tb0[blockIdx.y * gridDim.x + blockIdx.x] : (int)((long long)ks * p.KC / KS), KCS = p.usetb ? (int)p.tb1[blockIdx.y * gridDim.x + blockIdx.x] : (int)((long long)(ks + 1) * p.KC / KS) - s0;\n  const unsigned long long gtb0 = (FL & (1 << 27)) ? rq_gt() : 0;\n  const unsigned long long gt0 = INS ? rq_gt() : 0;\n  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,\n                 VASM = (FL & 8388608) != 0;\n  constexpr bool CURP = (FL & 33554432) != 0;  // wf_escur3 H2b: cursor + 8-way hi-byte apply (rq_hi8/rq_fixp8/rq_prmtA)\n  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)\n  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;\n  // wf_rq32 FL bit 8 (ESPLIT): the entry x tiles are issued by the x lane (warp 9) in parallel with the W lane\'s bulks\n  // (one bar.sync 6,64 after the init fence); bit 9 (EFENCE): the epilogue\'s fence.proxy.async.global is dropped (the\n  // zeroing warp already fenced its own stores before publishing zflag).  Both measured within noise (batch 3):\n  // ESPLIT -0.06..+0.11 us, EFENCE -0.22..+0.05 us on qkv m=32/16 -> no RQV entry uses them (dead code, kept for the\n  // record; FL 35 is unchanged).\n  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;\n  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;\n  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);\n  if (CUR && warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait\n    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);\n  uint32_t hs = E4.x >> 17;\n  if (ESPLIT && EARLY) {\n    if (warp == PW && lane == 0) {\n      for (int i = 0; i < ST; i++) {\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wempty + 8 * i), "r"(NW));\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xempty + 8 * i), "r"(NW));\n      }\n      asm volatile("st.shared.u32 [%0], 0;\\n" :: "r"(zflag) : "memory");\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\\n" ::: "memory");\n    if (warp == PW && lane == 0) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)s0 * p.NB + nbw) * 12288 + hh * 6144;\n      uint64_t pw = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n      for (int s = 0; s < ST && s < KCS; s++) {\n        rq_expect(full + 8 * s, WB);\n        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * p.NB * 12288, WB, full + 8 * s, pw);\n        else rq_bulk(wring + s * WB, src + (size_t)s * p.NB * 12288, WB, full + 8 * s);\n      }\n    }\n    if (warp == PW + 1 && lane == 0 && XON) {\n      uint64_t px = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      for (int s = 0; s < ST && s < KCS; s++) {\n        rq_expect(full + 8 * s, XB);\n        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);\n        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);\n      }\n    }\n  } else if (tid == (EARLY ? PW * 32 : 0)) {\n    for (int i = 0; i < ST; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wempty + 8 * i), "r"(NW));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xempty + 8 * i), "r"(NW));\n    }\n    asm volatile("st.shared.u32 [%0], 0;\\n" :: "r"(zflag) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    if (EARLY) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)s0 * p.NB + nbw) * 12288 + hh * 6144;\n      uint64_t pw = 0, px = 0;\n      if (HINT) {\n        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      }\n      for (int s = 0; s < MS * ST && s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;\n        rq_expect(full + 8 * slot, n * WB);  // two arrivals (count 2), as the W and x lanes would make\n        rq_expect(full + 8 * slot, n * XB);\n        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * p.NB * 12288, n * WB, full + 8 * slot, pw);\n        else rq_bulk(wring + slot * WBS, src + (size_t)s * p.NB * 12288, n * WB, full + 8 * slot);\n        for (int j = 0; j < n; j++) {\n          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);\n          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n        }\n      }\n    }\n  }\n  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n  __syncthreads();\n  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;\n  uint32_t ec0 = 0xffffffffu;\n  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);\n  auto walk = [&]() {  // WK patch-table walker (warp PW+3): lane l walks math warp l\'s escape list and publishes\n    // (hdr, 2 words per lane) into the slot\'s table before arriving on the slot\'s full barrier\n    const int lw = lane & 7;\n    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;\n    uint32_t* const tb0 = ptabp + lw * C::PTW;\n    int ei = 0, slot = 0, r = 0;\n    uint32_t ec = ec0, u0 = 0, u1 = 0;\n    for (int s = 0; s < KCS; s++) {\n      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);\n      uint32_t* const tb = tb0 + slot * 8 * C::PTW;\n      if (lane < 8) {  // clear the words this slot\'s previous fill set (the consumer is done with them: xempty)\n        uint32_t q0 = tb[1], q1 = tb[2];\n        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }\n        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }\n        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;\n      }\n      while (lane < 8 && (ec >> 17) == (uint32_t)s) {\n        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);\n        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);\n        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;\n        ++ei;\n        ec = __ldg(myel + ei);\n      }\n      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }\n      __syncwarp();\n      if (lane == 0) rq_arrive(full + 8 * slot);\n      if (++slot == ST) { slot = 0; r++; }\n    }\n  };\n  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (warp == PW && lane == 0 && WON) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)s0 * p.NB + nbw) * 12288 + hh * 6144;\n      uint64_t pol = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pol));\n      unsigned long long tw = 0;\n      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued\n      int slot = 0, r = EARLY ? 1 : 0;\n      for (int s = se; s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS;\n        if (s >= MS * ST) {\n          const unsigned long long t0 = INS ? clock64() : 0;\n          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);\n          if (INS) tw += clock64() - t0;\n        }\n        rq_expect(full + 8 * slot, n * WB);\n        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * p.NB * 12288, n * WB, full + 8 * slot, pol);\n        else rq_bulk(wring + slot * WBS, src + (size_t)s * p.NB * 12288, n * WB, full + 8 * slot);\n        if (++slot == ST) { slot = 0; r++; }\n      }\n      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);\n      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }\n    } else if (warp == PW + 1 && lane == 0 && XON) {\n      uint64_t pol = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(pol));\n      unsigned long long tw = 0;\n      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued\n      int slot = 0, r = EARLY ? 1 : 0;\n      for (int s = se; s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS;\n        if (s >= MS * ST) {\n          const unsigned long long t0 = INS ? clock64() : 0;\n          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);\n          if (INS) tw += clock64() - t0;\n        }\n        rq_expect(full + 8 * slot, n * XB);\n        for (int j = 0; j < n; j++) {\n          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);\n          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n        }\n        if (++slot == ST) { slot = 0; r++; }\n      }\n      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);\n      if (INS) p.prof[cta * 32 + 10] = tw;\n    } else if (ZI && warp >= PW + 2) {  // in-kernel zeroing: this CTA\'s 1/KS token slice of its row block\'s 128 out columns,\n      // then a release increment of the block\'s counter; every reduce-add into the block first acquires counter == KS\n      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);\n      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {\n        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;\n        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\\n" :: "l"(d), "r"(0) : "memory");\n      }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds\n      asm volatile("bar.sync 4, 64;\\n" ::: "memory");\n      if (t == 0) {\n        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\\n" :: "l"(p.cnt + blockIdx.x) : "memory");\n        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it\n        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.\n        uint32_t c = 0;\n        for (int it = 0; it < (1 << 22); it++) {\n          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");\n          if ((int)c >= KS) break;\n          __nanosleep(128);\n        }\n        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        asm volatile("st.release.cta.shared.u32 [%0], 1;\\n" :: "r"(zflag) : "memory");\n        // the last of the block\'s KS pollers resets both counters for the next launch (the kernel boundary orders it)\n        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }\n      }\n      if constexpr (IW) {\n        static_assert(!IW || (ZI && !WK && !HALF && !(FL & 65536) && MS == 1), "IW: zeroing, no WK/HALF/EH, MS 1");\n        if (warp == PW + 2) {\n          const uint32_t slb = (zflag + 16 + 1023u) & ~1023u;\n#pragma unroll\n          for (int h = 0; h < 2; h++)\n#pragma unroll\n            for (int gg = 0; gg < 2; gg++) {\n              asm volatile("bar.sync %0, 160;\\n" :: "r"(6 + 2 * gg + h) : "memory");\n              if (lane == 0) {\n                asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                             :: "l"((unsigned long long)&to), "r"(cb + 64 * gg), "r"(64 * h), "r"(slb + gg * XB + h * (XB / 2)) : "memory");\n                asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n              }\n            }\n          if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        }\n      }\n      if (WK && warp == PW + 3) walk();\n    } else if (WK && warp == PW + 3) {\n      walk();\n    }\n    return;\n  }\n  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)\n  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\\n");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n");\n  if (SELF || (HALF && warp >= 4)) return;\n  const int g = warp >> 2, w = warp & 3;\n  int ei = 0;\n  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n  uint32_t Tb = p.Tb;\n  asm volatile("" : "+r"(Tb));\n  const uint32_t wl = wring + warp * 1536 + lane * 16;\n  const uint64_t xd0 = rq_desc(xring);\n  float D[ND];  // never zero-filled: scale-d 0 on the CTA\'s first k16 (a generic write would serialise the pipe, C7515)\n  uint32_t A0[GSC][16], A1[GSC][16];\n#pragma unroll\n  for (int j = 0; j < GSC; j++)\n#pragma unroll\n    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;\n  uint4 Q[GSC][3];\n#pragma unroll\n  for (int j = 0; j < GSC; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);\n  uint32_t sink = 0;\n  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;\n#define RQ_T0() do { if (INS) tq = clock64(); } while (0)\n#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)\n  if (INS) { tq0 = clock64(); tq = tq0; }\n  const unsigned long long gtl0 = INS ? rq_gt() : 0;\n  unsigned long long gtw0 = 0;\n  const int NGF = KCS / GSC, NGT = (KCS + GSC - 1) / GSC;  // full rounds, all rounds\n  // round G = stages GSC*G .. GSC*G + GSC - 1 (the last round may be partial)\n  auto ldr = [&](int G) {  // full waits, LDS of this warp\'s 48 B per lane per stage, W slots released\n#pragma unroll\n    for (int j = 0; j < GSC; j++) {\n      const int s = GSC * G + j;\n      if (s < KCS) {\n        const int slot = RES ? 0 : (s / MS) % ST;\n        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);\n        if (PRB != 1 && PRB != 2) {\n          const uint32_t a = wl + slot * WBS + (s % MS) * WB;\n          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);\n        }\n      }\n    }\n    RQ_T1(1);\n    if (!RES && !MRG) {\n      __syncwarp();\n      if (lane == 0) {\n#pragma unroll\n        for (int j = 0; j < GSC; j += MS) if (GSC * G + j < KCS) rq_arrive(wempty + 8 * (((GSC * G + j) / MS) % ST));\n      }\n    }\n    RQ_T1(2);\n  };\n  auto xrel = [&](int G) {\n    if (!RES) {\n      __syncwarp();\n      if (lane == 0) {\n#pragma unroll\n        for (int j = 0; j < GSC; j += MS) if (GSC * G + j < KCS) {\n          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GSC * G + j) / MS) % ST);\n          if (RLAX) rq_arrive_r(b); else rq_arrive(b);\n        }\n      }\n    }\n    RQ_T1(7);\n  };\n  auto dec = [&](int G, int ns, uint32_t (&A)[GSC][16]) {\n    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work\n      uint32_t t = 0;\n#pragma unroll\n      for (int j = 0; j < GSC; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;\n      asm volatile("" : "+r"(t));\n      sink += t & 1;\n      RQ_T1(4);\n    }\n#pragma unroll\n    for (int j = 0; j < GSC; j++) {\n      if (j < ns) {\n        if (PRB == 10) {\n#pragma unroll\n          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;\n        } else {\n          if constexpr (CURP) {\n            uint32_t H[8];\n            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);\n            rq_fixp8(H, GSC * G + j, E4, hs);\n            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);\n          } else {\n          const uint32_t* const tb = ptabp + ((((GSC * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;\n          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;\n          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n          if (WK) {\n            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }\n          } else if constexpr (CUR && VASM) rq_fixw(A[j], GSC * G + j, E4, hs);\n          else if constexpr (CUR && VOTE) rq_fixv(A[j], GSC * G + j, E4, hs);\n          else if constexpr (CUR) rq_fixc(A[j], GSC * G + j, E4, hs);\n          else if (NOE) { } else if (FX2) rq_fix2(A[j], GSC * G + j, nx, nxs, ei, ec, el, lane);\n          else if (WPF) rq_fixp(A[j], GSC * G + j, nx, nxs, ei, ec, el, lane);\n          else rq_fix(A[j], GSC * G + j, nx, nxs, ei, ec, el, lane);\n          }\n        }\n      }\n    }\n    RQ_T1(3);\n  };\n  auto mma = [&](int G, auto NSC, uint32_t (&A)[GSC][16]) {  // NSC: compile-time stage count of this round\n    constexpr int NS = decltype(NSC)::value;\n    rq_facc<ND>(D);\n    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll\n    for (int j = 0; j < NS; j++) {\n      const int s = GSC * G + j;\n      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);\n#pragma unroll\n      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    rq_facc<ND>(D);\n    if (INS && G == 0) gtw0 = rq_gt();\n    RQ_T1(5);\n  };\n  auto fa = [&](uint32_t (&A)[GSC][16]) {\n#pragma unroll\n    for (int j = 0; j < GSC; j++) rq_fa(A[j]);\n  };\n  if (PRB == 1 || PRB == 2 || PRB == 3) {\n#pragma unroll 1\n    for (int G = 0; G < NGT; G++) {\n      ldr(G);\n      if (PRB == 3) {\n        dec(G, KCS - GSC * G, A0);\n#pragma unroll\n        for (int j = 0; j < GSC; j++)\n#pragma unroll\n          for (int i = 0; i < 16; i++) sink ^= A0[j][i];\n      }\n      if (PRB != 1) xrel(G);\n    }\n  } else if (PRB == 0 || PRB == 4 || RES) {\n    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)\n    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once\n    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under\n    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)\n    uint32_t A2[GSC][16];\n#pragma unroll\n    for (int j = 0; j < GSC; j++)\n#pragma unroll\n      for (int i = 0; i < 16; i++) A2[j][i] = 0u;\n    auto round = [&](int G, auto NSC, uint32_t (&A)[GSC][16], uint32_t (&An)[GSC][16], uint32_t (&Ap)[GSC][16]) {\n      if (WM == 0) {\n        dec(G, decltype(NSC)::value, A);\n        mma(G, NSC, A);\n        if (G + 1 < NGT) ldr(G + 1);\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        fa(Ap);\n        RQ_T1(6);\n        if (G > 0) xrel(G - 1);\n      } else if (WM == 1) {\n        mma(G, NSC, A);\n        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GSC * (G + 1), An); }\n        asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n        fa(A);\n        RQ_T1(6);\n        xrel(G);\n      } else {\n        mma(G, NSC, A);\n        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GSC * (G + 1), An); }\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        fa(Ap);\n        RQ_T1(6);\n        if (G > 0) xrel(G - 1);\n      }\n    };\n    using FULLR = std::integral_constant<int, GSC>;\n    using ONER = std::integral_constant<int, 1>;\n    ldr(0);\n    if (WM != 0) dec(0, GSC, A0);\n    int G = 0;\n    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GSC\n      round(0, FULLR{}, A0, A1, A2);\n      G = 1;\n#pragma unroll 1\n      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }\n      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }\n      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }\n      if (GSC > 1 && NGT > NGF) {\n        const int b = G % 3;\n        if (b == 0) round(G, ONER{}, A0, A1, A2);\n        else if (b == 1) round(G, ONER{}, A1, A2, A0);\n        else round(G, ONER{}, A2, A0, A1);\n        G++;\n      }\n    } else {\n      round(0, FULLR{}, A0, A1, A1);\n      G = 1;\n#pragma unroll 1\n      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }\n      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }\n      if (GSC > 1 && NGT > NGF) {  // partial last round (KCS % GSC stages; GSC = 2: one stage), buffer parity by G\n        if (G & 1) round(G, ONER{}, A1, A0, A0);\n        else round(G, ONER{}, A0, A1, A1);\n        G++;\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n    rq_facc<ND>(D);\n    fa(A0); fa(A1); fa(A2);\n    if (WM != 1) xrel(NGT - 1);\n  }\n  if (INS) pc[0] = clock64() - tq0;\n  const unsigned long long gtl1 = INS ? rq_gt() : 0;\n  RQ_T0();\n  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add\n    if (PRB == 7) {\n#pragma unroll\n      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;\n    }\n    if constexpr (FL & 65536) {\n    const unsigned long long ce0 = INS ? clock64() : 0;\n    unsigned long long ce[5] = {0, 0, 0, 0, 0};\n    asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free\n    if (INS) ce[0] = clock64() - ce0;\n    const uint32_t slab = xring + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half\'s reduce-add issued before the second\n    // half\'s stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map\'s box is NT / 2 tokens.\n    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.\n    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported\n    const bool issuer = (w == 0 && lane == 0);\n    auto zpoll = [&]() {\n      if (ZI) {  // the block\'s zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n        uint32_t f = 0;\n        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n        if (!f) asm volatile("trap;");\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      }\n    };\n    if (EP && issuer) zpoll();\n    auto stsm = [&](int pp) {\n      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n    };\n    auto issue = [&](int tok0, uint32_t src) {\n      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n"\n                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");\n      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");\n    };\n    if (EH) {\n#pragma unroll\n      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (issuer) {\n        if (!EP) zpoll();\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n      }\n#pragma unroll\n      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (INS) ce[1] = clock64() - ce0;\n      if (issuer) {\n        if (INS) ce[2] = clock64() - ce0;\n        issue(NT / 2, slab + (NT / 2) * 128);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (INS) ce[3] = clock64() - ce0;\n        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    } else {\n#pragma unroll\n      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (INS) ce[1] = clock64() - ce0;\n      if (issuer) {\n        if (!EP) zpoll();\n        if (INS) ce[2] = clock64() - ce0;\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (INS) ce[3] = clock64() - ce0;\n        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    }\n    RQ_T1(8);\n    if (INS && g == 0 && w == 0 && lane == 0) {\n#pragma unroll\n      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];\n    }\n    } else if constexpr (IW) {\n    const uint32_t slab = ((zflag + 16 + 1023u) & ~1023u) + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n#pragma unroll\n      for (int pp = h * (NT / 32); pp < (h + 1) * (NT / 32); pp++) {\n        const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n        const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n        const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n        const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n      }\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.arrive %0, 160;\\n" :: "r"(6 + 2 * g + h) : "memory");\n    }\n    } else {\n    const unsigned long long ce0 = INS ? clock64() : 0;\n    unsigned long long ce[5] = {0, 0, 0, 0, 0};\n    asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free\n    if (INS) ce[0] = clock64() - ce0;\n    const uint32_t slab = xring + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n#pragma unroll\n    for (int pp = 0; pp < NT / 16; pp++) {\n      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n    }\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n    if (INS) ce[1] = clock64() - ce0;\n    if (w == 0 && lane == 0) {\n      if (ZI) {  // the block\'s zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n        uint32_t f = 0;\n        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n        if (!f) asm volatile("trap;");\n        if (!EFENCE) asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      }\n      if (INS) ce[2] = clock64() - ce0;\n      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n"\n                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n      asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n      if (INS) ce[3] = clock64() - ce0;\n      asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n      if (INS) ce[4] = clock64() - ce0;\n    }\n    RQ_T1(8);\n    if (INS && g == 0 && w == 0 && lane == 0) {\n#pragma unroll\n      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];\n    }\n    }\n  } else {\n    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;\n  }\n  if constexpr ((FL & (1 << 27)) != 0) { if (g == 0 && w == 0 && lane == 0) { p.prof[cta * 32 + 11] = gtb0; p.prof[cta * 32 + 14] = rq_gt(); } }\n  if (INS && w == 0 && lane == 0) {\n#pragma unroll\n    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];\n    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }\n  }\n#undef RQ_T0\n#undef RQ_T1\n#endif\n}\n\n__device__ __forceinline__ void rq_arrive_p(uint32_t c, uint32_t b) { asm volatile("{\\n.reg .pred p;\\nsetp.ne.u32 p, %0, 0;\\n@p mbarrier.arrive.shared::cta.b64 _, [%1];\\n}\\n" :: "r"(c), "r"(b) : "memory"); }\n__device__ __forceinline__ void rq_arrive_rp(uint32_t c, uint32_t b) { asm volatile("{\\n.reg .pred p;\\nsetp.ne.u32 p, %0, 0;\\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%1];\\n}\\n" :: "r"(c), "r"(b) : "memory"); }\n// Derived from chenwainuo\'s rq kernel (Apache-2.0, muse_bf16_proj; helpers rq_* come from it): same 128-row swap-AB register-A\n// split-K design, cursor escapes, in-kernel zero, TMA reduce. Changes: separate full barriers and ring sizes for W and x, and the\n// next round\'s LDS issued ahead of this round\'s wgmma: an LDS behind a wgmma in one warp returns only when that wgmma has read\n// shared memory, so the decode behind it stalled the warp.\ntemplate <int NT, int ST, int EN, int MODE, int LF, int INS>\n__global__ void __launch_bounds__(384, 1) ry(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  constexpr int XB = NT * 128, WB = 12288, ND = NT / 2, NW = 8, PW = 8, CW = 128;\n  constexpr bool EARLY = EN > 0;\n  \n  constexpr bool DYN = (LF & 16) != 0;\n  constexpr bool IW = (LF & 256) != 0;\n  constexpr int STW = ST, STX = (MODE >> 4) ? (MODE >> 4) : ST;  // the barrier ring has STX slots, STX >= STW\n  constexpr int NXA = (MODE & 1) ? NW / 4 : NW, NWA = (MODE & 2) ? NW / 4 : NW;\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t xring = sbase, wring = sbase + STX * XB, bars = wring + STW * WB;\n  const uint32_t full = bars, wempty = bars + 8 * STX, xempty = wempty + 8 * STW, x0full = xempty + 8 * STX, zflag = x0full + 8;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;\n  const int cb = nb * 128;\n  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;\n  const unsigned long long gt0 = INS ? rq_gt() : 0;\n  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);\n  if (warp < NW) E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);\n  uint32_t hs = E4.x >> 17;\n  const uint8_t* const wsrc = p.W + ((size_t)s0 * p.NB + nb) * 12288;\n  // LF 4: each row block walks its K range from its own start, so one x tile is not read by every block at once. LF 8: half-range rotation by block parity\n  const int rot = (LF & 4) ? (int)((long long)nb * KCS / p.NB) : (LF & 8) ? (nb & 1) * KCS / 2 : 0;\n  auto vs = [&](int s) { const int v = s + rot; return v >= KCS ? v - KCS : v; };\n  if (tid == (EARLY ? PW * 32 : 0)) {\n    for (int i = 0; i < STX; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(full + 8 * i), "r"(2));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xempty + 8 * i), "r"(NXA));\n    }\n    for (int i = 0; i < STW; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wempty + 8 * i), "r"(NWA));\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(x0full), "r"(1));\n    asm volatile("st.shared.u32 [%0], 0;\\n" :: "r"(zflag) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    if constexpr (EARLY) {\n      uint64_t pw = 0, px = 0;\n      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      for (int s = 0; s < EN && s < KCS; s++) {\n        rq_expect(full + 8 * s, WB);\n        rq_bulkh(wring + s * WB, wsrc + (size_t)vs(s) * p.NB * 12288, WB, full + 8 * s, pw);\n        if (!DYN && s == STX - 1) break;  // x(STX - 1) arrives on barrier 0\'s second phase: it waits for the first phase, in the x lane\n        const uint32_t bx = DYN ? full + 8 * s : s == 0 ? x0full : full + 8 * ((s + 1) % STX);\n        if (DYN) rq_expect(bx, XB);\n        else if (s == 0) { rq_expect(x0full, XB); rq_expect(full + 8, 0); rq_expect(full, 0); }\n        else rq_expect(bx, XB);\n        rq_tileh(xring + s * XB, &tx, (s0 + vs(s)) * 64, 0, bx, px);\n      }\n    }\n  }\n  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n  __syncthreads();\n  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;\n  if (warp >= PW) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (warp == PW && lane == 0) {\n      uint64_t pol = 0;\n      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pol));\n      for (int s = EN; s < KCS; s++) {\n        const int slot = s % STW; const uint32_t bw_ = full + 8 * (s % STX);\n        if (s >= STW) rq_wait(wempty + 8 * slot, ((s / STW) & 1) ^ 1);\n        const bool sk_ = (LF & 2) && s >= STW;\n        rq_expect(bw_, sk_ ? 0 : WB);\n        if (!sk_) rq_bulkh(wring + slot * WB, wsrc + (size_t)vs(s) * p.NB * 12288, WB, bw_, pol);\n      }\n      // the last round\'s barrier has no W: its arrival is empty, and it comes after that slot\'s previous phase was read\n      if constexpr (!DYN) { const int slot = KCS % STW; if (KCS >= STW) rq_wait(wempty + 8 * slot, ((KCS / STW) & 1) ^ 1); rq_expect(full + 8 * (KCS % STX), 0); }\n      if (INS) p.prof[cta * 32 + 15] = rq_gt();\n    } else if (warp == PW + 1 && lane == 0) {\n      uint64_t pol = 0;\n      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(pol));\n      for (int s = DYN ? EN : (EN < STX - 1 ? EN : STX - 1); s < KCS; s++) {\n        const int slot = s % STX;\n        if (s >= STX) rq_wait(xempty + 8 * slot, ((s / STX) & 1) ^ 1);\n        if (!DYN && s == STX - 1) rq_wait(full, 0);\n        const bool sk_ = (LF & 1) && s >= STX;\n        const uint32_t bx = DYN ? full + 8 * slot : s == 0 ? x0full : full + 8 * ((s + 1) % STX);\n        if (DYN) rq_expect(bx, sk_ ? 0 : XB);\n        else if (s == 0) { rq_expect(x0full, XB); rq_expect(full + 8, 0); rq_expect(full, 0); }\n        else rq_expect(bx, sk_ ? 0 : XB);\n        if (!sk_) rq_tileh(xring + slot * XB, &tx, (s0 + vs(s)) * 64, 0, bx, pol);\n      }\n    } else if (warp >= PW + 2) {\n      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);\n      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {\n        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;\n        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\\n" :: "l"(d), "r"(0) : "memory");\n      }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      asm volatile("bar.sync 4, 64;\\n" ::: "memory");\n      if (t == 0) {\n        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\\n" :: "l"(p.cnt + blockIdx.x) : "memory");\n        uint32_t c = 0;\n        for (int it = 0; it < (1 << 22); it++) {\n          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");\n          if ((int)c >= KS) break;\n          __nanosleep(128);\n        }\n        if ((int)c < KS) asm volatile("trap;");\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        asm volatile("st.release.cta.shared.u32 [%0], 1;\\n" :: "r"(zflag) : "memory");\n        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }\n      }\n      if constexpr (IW) {\n        if (warp == PW + 2) {\n          const uint32_t slb = (zflag + 16 + 1023u) & ~1023u;\n#pragma unroll\n          for (int h = 0; h < 2; h++)\n#pragma unroll\n            for (int gg = 0; gg < 2; gg++) {\n              asm volatile("bar.sync %0, 160;\\n" :: "r"(6 + 2 * gg + h) : "memory");\n              if (lane == 0) {\n                asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                             :: "l"((unsigned long long)&to), "r"(cb + 64 * gg), "r"(64 * h), "r"(slb + gg * XB + h * (XB / 2)) : "memory");\n                asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n              }\n            }\n          if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n          if (INS && lane == 0) p.prof[cta * 32 + 18] = rq_gt();\n        }\n      }\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n  const int g = warp >> 2, w = warp & 3;\n  uint32_t Tb = p.Tb;\n  asm volatile("" : "+r"(Tb));\n  const uint32_t wl = wring + warp * 1536 + lane * 16;\n  const uint64_t xd0 = rq_desc(xring);\n  float D[ND];\n  uint32_t A0[16], A1[16];\n#pragma unroll\n  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;\n  uint4 Q0 = make_uint4(0, 0, 0, 0), Q1 = Q0, Q2 = Q0;\n  const unsigned long long gtl0 = INS ? rq_gt() : 0, tq0 = INS ? clock64() : 0;\n  unsigned long long gtw0 = 0;\n  const uint32_t arq = (lane == 0) ? 1u : 0u, arw = (lane == 0 && (!(MODE & 2) || w == 0)) ? 1u : 0u, arx = (lane == 0 && (!(MODE & 1) || w == 0)) ? 1u : 0u;\n  auto wrel = [&](int s) {\n    if constexpr ((MODE & 6) != 0) rq_arrive_p(arw, wempty + 8 * (s % STW));\n    else { __syncwarp(); if (lane == 0) rq_arrive(wempty + 8 * (s % STW)); }\n  };\n  auto ldr = [&](int s) {  // the barrier of slot s: W(s) and x(s - 1) landed\n    rq_wait(full + 8 * (s % STX), (s / STX) & 1);\n    if (s < KCS) {\n      const uint32_t a = wl + (s % STW) * WB;\n      Q0 = rq_lds(a); Q1 = rq_lds(a + 512); Q2 = rq_lds(a + 1024);\n      if constexpr ((MODE & 2) == 0) wrel(s);\n    }\n  };\n  auto dec = [&](int s, uint32_t (&A)[16]) {\n    uint32_t H[8];\n    rq_hi8(Q0, Q1, Q2, Tb, H);\n    if constexpr ((LF & 64) == 0) rq_fixp8(H, s, E4, hs);  \n    rq_prmtA(Q0, Q1, H, A);\n  };\n  auto mma = [&](int s, uint32_t (&A)[16]) {\n    rq_facc<ND>(D);\n    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n    const uint64_t d = xd0 + (uint64_t)(((s % STX) * XB) >> 4);\n#pragma unroll\n    for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A + 4 * q, d + 2 * q, (s | q) != 0);\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    rq_facc<ND>(D);\n    if (INS && s == 0) gtw0 = rq_gt();\n  };\n  auto xrel = [&](int s) {\n    if constexpr ((MODE & 5) != 0) rq_arrive_rp(arx, xempty + 8 * (s % STX));\n    else { __syncwarp(); if (lane == 0) rq_arrive_r(xempty + 8 * (s % STX)); }\n  };\n  auto lds = [&](int s) { const uint32_t a = wl + (s % STW) * WB; Q0 = rq_lds(a); Q1 = rq_lds(a + 512); Q2 = rq_lds(a + 1024); };\n  auto round = [&](int s, uint32_t (&A)[16], uint32_t (&Ap)[16]) {\n    dec(s, A);\n    if constexpr (DYN) {\n      uint32_t got = 1;\n      if (s + 1 < KCS) {\n        if constexpr ((LF & 32) != 0) got = 0; else\n        asm volatile("{\\n.reg .pred p;\\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(got) : "r"(full + 8 * ((s + 1) % STX)), "r"(((s + 1) / STX) & 1) : "memory");\n        if (got) lds(s + 1);\n      }\n      mma(s, A);\n      if (s + 1 < KCS) {\n        if (!got) { rq_wait(full + 8 * ((s + 1) % STX), ((s + 1) / STX) & 1); lds(s + 1); }\n        __syncwarp();\n        if (lane == 0) rq_arrive(wempty + 8 * ((s + 1) % STW));\n      }\n    } else {\n    ldr(s + 1);  // W(s + 1) and x(s)\n    mma(s, A);\n    }\n    if constexpr (!DYN && (MODE & 2) != 0) { if (s + 1 < KCS) wrel(s + 1); }\n    asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n    rq_fa(Ap);\n    if (s > 0) xrel(s - 1);\n  };\n  if constexpr ((LF & 128) != 0) {\n    // LF 128: the decode of round s + 1 runs under the wgmma of round s, three A buffers; between a retirement and the next issue only the barrier and the LDS\n    uint32_t A2[16];\n#pragma unroll\n    for (int i = 0; i < 16; i++) A2[i] = 0u;\n    ldr(0);\n    dec(0, A0);\n    rq_wait(x0full, 0);\n    mma(0, A0);\n    ldr(1);\n    dec(1, A1);\n    asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n    auto r3 = [&](int s, uint32_t (&Ac)[16], uint32_t (&An)[16], uint32_t (&Ap)[16]) {\n      ldr(s + 1);\n      mma(s, Ac);\n      if (s + 1 < KCS) dec(s + 1, An);\n      asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n      rq_fa(Ap);\n      xrel(s - 1);\n    };\n    int s = 1;\n#pragma unroll 1\n    for (; s + 2 < KCS; s += 3) { r3(s, A1, A2, A0); r3(s + 1, A2, A0, A1); r3(s + 2, A0, A1, A2); }\n    if (s < KCS) { r3(s, A1, A2, A0); s++; }\n    if (s < KCS) { r3(s, A2, A0, A1); s++; }\n    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n    rq_fa(A2);\n  } else {\n  ldr(0);\n  // first round: wgmma as soon as x(0) is in, W(1) behind it, so the start does not wait for the second chunk\n  dec(0, A0);\n  if constexpr (!DYN) rq_wait(x0full, 0);\n  mma(0, A0);\n  ldr(1);\n  if constexpr ((MODE & 2) != 0) { if (KCS > 1) wrel(1); if constexpr (true) { rq_arrive_p(arw, wempty); } }\n  asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n  rq_fa(A1);\n  int s = 1;\n#pragma unroll 1\n  for (; s + 1 < KCS; s += 2) { round(s, A1, A0); round(s + 1, A0, A1); }\n  if (s < KCS) { round(s, A1, A0); s++; }\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n  rq_facc<ND>(D);\n  rq_fa(A0); rq_fa(A1);\n  xrel(KCS - 1);\n  const unsigned long long gtl1 = INS ? rq_gt() : 0, tq1 = INS ? clock64() : 0;\n  if constexpr (IW) {\n    const uint32_t slab = ((zflag + 16 + 1023u) & ~1023u) + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n#pragma unroll\n      for (int pp = h * (NT / 32); pp < (h + 1) * (NT / 32); pp++) {\n        const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n        const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n        const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n        const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n      }\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.arrive %0, 160;\\n" :: "r"(6 + 2 * g + h) : "memory");\n      if (INS && w == 0 && lane == 0) p.prof[cta * 32 + 16 + 3 * g + h] = rq_gt();\n    }\n  } else\n  {\n  asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");\n  // the x ring\'s first slots hold the slab: x lane has finished and every wgmma has retired\n  const uint32_t slab = xring + g * XB;\n  const int j = lane >> 3, rr = lane & 7;\n#pragma unroll\n  for (int pp = 0; pp < NT / 16; pp++) {\n    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n    const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n    const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n  }\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n  if (w == 0 && lane == 0) {\n    uint32_t f = 0;\n    for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n    if (!f) asm volatile("trap;");\n    asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n    asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n    asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n  }\n  }\n  if (INS && g == 0 && w == 0 && lane == 0) {\n    p.prof[cta * 32 + 0] = tq1 - tq0;\n    p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0;\n  }\n#endif\n}\n\ntypedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\n                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\nstatic_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");\n// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written\nstatic int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {\n  static RqEnc enc = nullptr;\n  if (!enc) {\n    void* fn = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (RqEnc)fn;\n  }\n  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;\n  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};\n  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};\n  cuuint32_t estr[2] = {1, 1};\n  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\n\nstatic int rq_map_qkv(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {\n  static RqEnc enc = nullptr;\n  if (!enc) {\n    void* fn = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (RqEnc)fn;\n  }\n  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;\n  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};\n  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};\n  cuuint32_t estr[2] = {1, 1};\n  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_64B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\ntemplate <int NT, int ST, int GSC, int PRB, int WM, int INS, int FL, int MS>\nstatic int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {\n  using C = RqC<NT, ST, GSC, PRB, WM, INS, FL, MS>;\n  auto k = rq<NT, ST, GSC, PRB, WM, INS, FL, MS>;\n  if (info) {\n    cudaFuncAttributes a;\n    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }\n    if (info == 4) {  // wf_rq32b: CTAs per SM at this launch geometry (regs + smem)\n      int nb = 0;\n      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);\n      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }\n      return nb;\n    }\n    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;\n  }\n  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GSC || KS > 64) return -4;\n  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {\n    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;\n  }\n  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;\n  RqTmap tx, to;\n  int r = (p.N == 2304 ? rq_map_qkv : rq_map)(&tx, x.data_ptr(), p.K, p.m, NT);\n  if (r) return r;\n  r = (p.N == 2304 ? rq_map_qkv : rq_map)(&to, out.data_ptr(), p.N, p.m, (FL & (65536 | (1 << 28))) ? NT / 2 : NT);\n  if (r) return r;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);\n  const cudaError_t e = cudaGetLastError();\n  return e == cudaSuccess ? 0 : (int)e;\n}\ntemplate <int NT, int ST, int EN, int MODE, int LF, int INS>\nstatic int ry_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {\n  constexpr int STX = (MODE >> 4) ? (MODE >> 4) : ST; constexpr int SMEM = 1024 + STX * NT * 128 + ST * 12288 + 16 * STX + 8 * ST + 24 + ((LF & 256) ? 2 * NT * 128 + 1024 : 0);\n  auto k = ry<NT, ST, EN, MODE, LF, INS>;\n  if (info) {\n    cudaFuncAttributes a;\n    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }\n    if (info == 4) {\n      int nb = 0;\n      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);\n      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 384, SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }\n      return nb;\n    }\n    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : SMEM;\n  }\n  if (p.m < 1 || p.m > NT || KS < 1 || KS > 64 || !p.esc2 || p.ncnt < 2 * p.NB || p.walias) return -4;\n  RqTmap tx, to;\n  int r = (p.N == 2304 ? rq_map_qkv : rq_map)(&tx, x.data_ptr(), p.K, p.m, NT);\n  if (r) return r;\n  r = (p.N == 2304 ? rq_map_qkv : rq_map)(&to, out.data_ptr(), p.N, p.m, (LF & 256) ? NT / 2 : NT);\n  if (r) return r;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  k<<<dim3(p.NB, KS), dim3(384), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);\n  const cudaError_t e = cudaGetLastError();\n  return e == cudaSuccess ? 0 : (int)e;\n}\n\nstatic thread_local torch::Tensor g_rqtb;\nvoid rqtab(torch::Tensor t) { g_rqtb = t; }\nint64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,\n              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {\n  RqP p = {};\n  if (!info) {\n    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;\n    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;\n    const int64_t nl = KS * W.size(0) * 8;\n    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;\n    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;\n    p.ncnt = (int)cnt.numel();\n    if (esc2.numel() && esc2.numel() < nl * 128) return -14;\n    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);\n    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;\n    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();\n    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;\n    p.sink = (uint32_t*)sink.data_ptr();\n    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);\n    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);\n    if (g_rqtb.defined() && g_rqtb.numel() == 528) { const uint8_t* t_ = (const uint8_t*)g_rqtb.data_ptr(); memcpy(p.tb0, t_, 264); memcpy(p.tb1, t_ + 264, 264); p.usetb = 1; }\n    g_rqtb = torch::Tensor();\n  }\n  switch (v) {\n    case 3000: return ry_go<128, 5, 3, 84, 256, 0>(p, x, out, (int)KS, (int)info);\n@@CASES@@\n  }\n  return -2;\n}\n'

    def _rqwg(n):
        nd = n // 2
        d = ', '.join(('%%%d' % i for i in range(nd)))
        a = ', '.join(('%%%d' % (nd + i) for i in range(4)))
        outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
        return 'template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n    : %s\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));\n}\n' % (n, nd, nd + 5, n, d, a, nd + 4, outs)

    def _rqss(n):
        nd = n // 2
        d = ', '.join(('%%%d' % i for i in range(nd)))
        outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
        return 'template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n    : %s\n    : "l"(da), "l"(db), "r"(scd));\n}\n' % (n, nd, nd + 2, n, d, nd, nd + 1, outs)

    def _rqsrc(vs):
        cases = '\n'.join(('    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);' % (i, ', '.join((str(a) for a in v[1:8] + (RQMS.get(v[0], 1),)))) for i, v in enumerate(vs)))
        return RQCU.replace('@@WGMMA@@', _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace('@@CASES@@', cases)
    RQFLAGS = ['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr']
    _rqmod = [None, None]
    _rqmod2 = [None, None]

    def _rqext(vs=None, verbose=False, slot=None):
        vs = RQV if vs is None else vs
        src = _rqsrc(vs)
        slot = _rqmod if slot is None else slot
        if slot[0] is None or slot[1] != src:
            import os
            tag = ('rq128_%x' if slot is _rqmod else 'rq32_%x') % (hash(src) & 4294967295)
            flags = RQFLAGS + (['-Xptxas=-v'] if verbose else [])
            slot[0] = _prep_inline(tag + ('v' if verbose else ''), cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);\nvoid rqtab(torch::Tensor);', cuda_sources=src, functions=['rqrun', 'rqtab'], extra_cuda_cflags=flags, verbose=verbose)
            slot[1] = src
        return slot[0]

    def _pack_nat(w):
        N, K = w.shape
        W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
        return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

    def _rqpack(w):
        N, K = w.shape
        c = _c12(_pack_nat(w), 1)
        if c is None or N % 128:
            return None
        data, tab, esc = c
        T, KC = data.shape[:2]
        lay = data.reshape(N // 128, 8, KC, 1536).permute(2, 0, 1, 3).contiguous().permute(1, 0, 2, 3)
        return (lay, tab, esc)

    def _rqunpack(lay, tab, esc, N, K):
        NB, KC = lay.shape[:2]
        data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
        v = _unc12(data, tab, esc, 1)
        W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
        return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)

    def _rqesc(esc6, NB, KC, KS, dev):
        G = KS * NB * 8
        if len(esc6):
            tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
            nb, wt = (tile // 8, tile % 8)
            s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
            ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
            u = ch - s0[ks]
            ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
            gw = (ks * NB + nb) * 8 + wt
            o = torch.argsort(gw * 65536 + u)
            gw, ent = (gw[o], ent[o])
            rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
            cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
        else:
            cap = 32
        arr = torch.full((G * cap + 32,), 4294967295, dtype=torch.long, device=dev)
        if len(esc6):
            arr[gw * cap + rank] = ent
        arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
        return (arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev))

    def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
        G = KS * NB * 8
        if not len(esc6):
            return (torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.int32, device=dev), 0)
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = (tile // 8, tile % 8)
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
        slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
        o = torch.argsort(slot * 65536 + u)
        slot, ent = (slot[o], ent[o])
        rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
        mx = int(rank.max()) + 1
        if mx > CAPT:
            return (None, mx)
        arr = torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.long, device=dev)
        arr[slot * CAPT + rank] = ent
        return (torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx)
    RQKS = {'pooler': 4, 'unpooler': 2, 'o': 2, 'qkv_gate': 7}
    RQPROD = ['s4s5hze', 'd2s5hze', 'd2s6hze', 'd2s5hzem2', 's4s5hzeEH', 'n256s5m1hzmEH', 'n256s5m1hzm', 'd2s5hzwP', 's4s5hzw', 'A5h', 'A6m']
    RQKSV = {'h128s8e': 1, 'h128s6e': 1, 'h128s10e': 1, 'h128s8em1': 1, 'h128s8eg2': 1, 'h128s10eg2': 1}
    RQBAKE_L = {('unpooler', 128): ['d2s5hze', 'A5h', 'd2s5hzwP', 's4s5hzw', 's4s5hzeEH', 's4s5hze'], ('pooler', 128): ['d2s5hze', 'A5h', 'd2s5hzwP', 's4s5hzw', 's4s5hzeEH'], ('qkv_gate', 128): ['d2s5hze', 'A6m', 'd2s5hzwP', 's4s5hzw', 's4s5hzeEH'], ('qkv_gate', 256): ['n256s5m1hzmEH', 'n256s5m1hzm'], ('pooler', 256): ['n256s5m1hzmEH', 'n256s5m1hzm']}
    RQBAKE = {128: [], 256: []}
    RQLAYERS = ('pooler', 'qkv_gate', 'unpooler', 'o')
    RQ = True
    _rqthr = []

    def _rqstart(prod=None, slot=None, thr=None, tag='rq'):
        import threading
        prod = RQPROD if prod is None else prod
        thr = _rqthr if thr is None else thr

        def build():
            try:
                _rqext([RQV[RQI[nm]] for nm in prod], slot=slot)
                thr.append('ok')
                thr.append(time.time() - _T0)
            except Exception as error:
                thr.append('failed: %s' % (str(error).splitlines()[-1][:200] if str(error) else type(error).__name__))
        t = threading.Thread(target=build, daemon=True)
        t.start()
        return t

    def _rqcall(st, p, x, out):
        e2 = p.get('esc2')
        if e2 is None:
            e2 = st.get('rq_e2e')
            if e2 is None:
                e2 = st['rq_e2e'] = torch.empty(0, dtype=torch.int32, device=x.device)
        m_ = p.get('mod', _rqmod[0])
        if p.get('tb') is not None:
            m_.rqtab(p['tb'])
        return m_.rqrun(p['i'], p['lay'], x, out, p['esc'], e2, p['cnt'], p['KS'], p['tab'], 0, p.get('prof', st['rq_e']), st['rq_sink'], 0)
    RQBAL = [('qkv_gate', 128), ('qkv_gate', 32)]

    def _rqbal(st, weights):
        pks = st.get('rq_pk', {})
        for layer, m in RQBAL:
            if time.time() - _T0 > PREPARE_BUDGET_S - 15:
                return
            p, pk = (st['rq'].get((layer, m)), pks.get(layer))
            if p is None or pk is None or p.get('esc2') is None:
                continue
            t00 = time.time()
            vi = p.get('balance_i', RQPROD.index('A6mS') if m == 128 else RQPROD2.index('T6mS'))
            lay, _tab, esc6 = pk
            w, n, KS = (weights[layer], p['n'], p['KS'])
            dev, NB, KC = (w.device, lay.shape[0], lay.shape[1])
            nc = KS * NB
            if nc > 264 or not len(esc6):
                continue
            gen = torch.Generator(device=dev).manual_seed(31337 + m)
            x = torch.randn((m, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16).contiguous()
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            buf = torch.zeros((256 << 20) // 4, dtype=torch.float32, device=dev)
            sk = torch.zeros((), dtype=torch.float32, device=dev)
            flush = lambda: torch.sum(buf, 0, out=sk)
            prof = torch.zeros(2 * nc * 32, dtype=torch.int64, device=dev)
            tile, ch, q_, ln, v_, xr = [t_.long() for t_ in esc6.t()]
            nb_, wt = (tile // 8, tile % 8)

            def e2tab(c):
                S = torch.cat((torch.zeros(1, NB, dtype=torch.long), c.cumsum(0)), 0).to(dev)
                ks = (ch[None] >= S[1:, nb_]).sum(0)
                u = ch - S[ks, nb_]
                ent = u << 17 | ln << 12 | q_ * 4 + v_ // 2 << 8 | v_ % 2 << 7 | xr
                slot = ((ks * NB + nb_) * 8 + wt) * 32 + ln
                o = torch.argsort(slot * 65536 + u)
                slot, ent = (slot[o], ent[o])
                rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
                if int(rank.max()) >= 4:
                    return None
                arr = torch.full((nc * 8 * 32 * 4,), 4294967295, dtype=torch.long, device=dev)
                arr[slot * 4 + rank] = ent
                return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous()

            def tbl(c):
                S = torch.cat((torch.zeros(1, NB, dtype=torch.long), c.cumsum(0)), 0)
                t = torch.zeros(528, dtype=torch.uint8)
                for k_ in range(KS):
                    for b_ in range(NB):
                        t[k_ * NB + b_] = int(S[k_, b_])
                        t[264 + k_ * NB + b_] = int(c[k_, b_])
                return t

            def cap(pp):
                fn = lambda: _rqcall(st, pp, x, out)
                fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                torch.cuda.synchronize()
                return g

            def stamped(c, e2):
                g = cap(dict(p, i=vi, esc2=e2, tb=tbl(c), prof=prof))
                E = []
                for _ in range(31):
                    flush()
                    g.replay()
                    torch.cuda.synchronize()
                    P = prof.view(-1, 32)[:nc, [11, 14]].cpu().double()
                    E.append((P[:, 1] - P[:, 0].min()) / 1000.0)
                del g
                E = torch.stack(E)
                return (E.mean(0), float(E.max(1).values.median()))
            FX = 3.0
            even = torch.tensor([[(k_ + 1) * KC // KS - k_ * KC // KS for _ in range(NB)] for k_ in range(KS)], dtype=torch.long)
            c, cands = (even, [])
            for it in range(4):
                e2 = e2tab(c)
                if e2 is None:
                    break
                e, mx = stamped(c, e2)
                if it > 0:
                    cands.append((c.clone(), e2))
                nn = c.clone()
                for b_ in range(NB):
                    r_ = [(float(e[k_ * NB + b_]) - FX) / max(int(c[k_, b_]), 1) for k_ in range(KS)]
                    cn = [0] * KS
                    for _ in range(KC):
                        k_ = min(range(KS), key=lambda q: FX + (cn[q] + 1) * r_[q])
                        cn[k_] += 1
                    nn[:, b_] = torch.tensor(cn)
                c = nn
            if not cands:
                continue
            ge = cap(p)
            gbs = [cap(dict(p, esc2=e2_, tb=tbl(c_))) for c_, e2_ in cands]
            te = [[] for _ in range(len(gbs) + 1)]
            ev = []
            gl = [ge] + gbs
            for r in range(40):
                torch.cuda._sleep(100000)
                for i_ in range(len(gl)) if r % 2 == 0 else reversed(range(len(gl))):
                    flush()
                    a_, b_ = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    a_.record()
                    gl[i_].replay()
                    b_.record()
                    ev.append((i_, a_, b_))
            torch.cuda.synchronize()
            for i_, a_, b_ in ev:
                te[i_].append(a_.elapsed_time(b_) * 1000.0)
            meds = [sorted(t_)[len(t_) // 2] for t_ in te]
            j_ = min(range(len(gbs)), key=lambda q: meds[q + 1])
            c, e2 = cands[j_]
            pb = dict(p, esc2=e2, tb=tbl(c), even=p)
            me, mb = (meds[0], meds[j_ + 1])
            del gl, gbs
            del ge, ev
            fn = lambda xx, oo, p=pb: _rqcall(st, p, xx, oo)
            ok, msg = (mb < me - 0.05, 'timed %.2f %.2f' % (me, mb))
            if ok:
                ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                torch.cuda.synchronize()
                if int(p['cnt'].abs().sum()):
                    p['cnt'].zero_()
                    ok, msg = (False, 'counters not reset')
            if ok:
                st['rq'][layer, m] = pb
            del buf

    def _rqval(fn, w, m, n, gen, tol):
        K = w.shape[1]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        exact = w[:n].t()
        if K not in _EYE:
            _EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
        eye = _EYE[K]
        for start in range(0, K, m):
            x = eye[start:start + m]
            if x.shape[0] < m:
                x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
            if fn(x.contiguous(), out) != 0:
                return (False, 'launch error')
            got = out[:min(m, K - start)]
            want = exact[start:start + got.shape[0]] * 8.0
            if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
                return (False, 'one-hot mismatch at column %d' % start)
        for dist in (1.0, 30.0):
            x = torch.randn((m, K), generator=gen, device=w.device)
            if dist != 1.0:
                x[:, torch.randperm(K, generator=gen, device=w.device)[:K // 100]] *= dist
            x = x.to(torch.bfloat16)
            o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
            fn(x, o)
            ref = x.double() @ w[:n].double().t()
            err = float((o.double() - ref).norm() / ref.norm())
            row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
                return (False, 'random rel L2 %.2e row %.2e > %.0e' % (err, row, tol))
        return (True, 'ok %.1e' % err)

    def _rqbake(st, thr):
        st['rq'] = {}
        if time.time() - _T0 > PREPARE_BUDGET_S - 45:
            return
        thr.join(timeout=max(1.0, PREPARE_BUDGET_S - 45 - (time.time() - _T0)))
        if not _rqthr or _rqthr[0] != 'ok' or _rqmod[0] is None:
            return
        names = [v[0] for v in [RQV[RQI[nm]] for nm in RQPROD]]
        dev = st['pooler_raw'].device
        st['rq_e'] = torch.empty(0, dtype=torch.int64, device=dev)
        st['rq_sink'] = torch.zeros(4, dtype=torch.int32, device=dev)
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(12828)
        for layer in RQLAYERS:
            if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                continue
            ms_ = tuple((m_ for m_ in (128, 256) if _NC(layer, m_)))
            if not ms_:
                continue
            w = st[layer + '_raw']
            n, K = w.shape
            xs, r6a = ({}, {})
            for m in ms_:
                xs[m] = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
                o6 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                r6a[m] = _time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[m], o6, flush, sink)
            pk = _rqpack(w)
            if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
                continue
            lay, tab, esc6 = pk
            st.setdefault('rq_pk', {})[layer] = pk
            KS = RQKS[layer]
            _bl = RQBAKE_L.get((layer, 128), RQBAKE[128]) + RQBAKE_L.get((layer, 256), RQBAKE[256])
            ESC = {}
            for _kk in sorted(set([KS] + [RQKSV.get(nm, KS) for nm in _bl])):
                ESC[_kk] = _rqesc(esc6, lay.shape[0], lay.shape[1], _kk, dev)[0]
            esc = ESC[KS]
            esc2, mx2 = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
            cnt = torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)
            _time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[128], torch.empty((128, n), dtype=torch.bfloat16, device=dev), flush, sink, it=7)
            keep = False
            for m in ms_:
                x = xs[m]
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                r6 = lambda xx, oo: _r6(xx, layer, n, st)
                r6med = _time_us(r6, x, out, flush, sink)

                def _try(nm):
                    ksv = RQKSV.get(nm, KS)
                    if esc2 is None and RQI[nm] in RQCUR:
                        return None
                    p = {'i': names.index(nm), 'lay': lay, 'esc': ESC[ksv], 'esc2': esc2, 'cnt': cnt, 'KS': ksv, 'tab': tab, 'n': n}
                    fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
                    try:
                        r = fn(x, out)
                        torch.cuda.synchronize()
                        if r != 0:
                            return None
                        ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                        torch.cuda.synchronize()
                        if int(cnt.abs().sum()):
                            cnt.zero_()
                            ok, msg = (False, 'counters not reset')
                        if not ok:
                            return None
                    except Exception as error:
                        return None
                    return (fn, p)
                names_m = RQBAKE_L.get((layer, m), RQBAKE[m])
                pv = names_m[0] if names_m else None
                refn, refp, refmed, reffn = ('r6', None, r6med, r6)
                cands, done = ([], set())
                if pv is not None:
                    done.add(pv)
                    got = _try(pv)
                    if got is not None:
                        fn, p = got
                        us = _time_us(fn, x, out, flush, sink, base=r6)
                        rn, rm, isp = _refsel('rq:' + pv, us, 'r6', r6med, RWIN128)
                        if isp:
                            refn, refp, refmed, reffn = (rn, p, rm, fn)
                        else:
                            cands.append(('rq:' + pv, p, _LAST[0][0]))
                for nm in names_m:
                    if nm in done:
                        continue
                    if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                        continue
                    got = _try(nm)
                    if got is None:
                        continue
                    fn, p = got
                    us = _time_us(fn, x, out, flush, sink, base=reffn)
                    cands.append(('rq:' + nm, p, _LAST[0][0]))
                best = _pickrule((refn, refp, refmed), cands, MARGIN_RQ128)
                if best[1] is not None:
                    st['rq'][layer, m] = best[1]
                    keep = True
                _fo = RQPICK128.get((layer, m))
                if _fo is not None:
                    for _t, _p, _r in cands:
                        if _t == 'rq:' + _fo:
                            st['rq'][layer, m] = _p
                            break
                _ry = {'pooler:128': 3000, 'unpooler:128': 3000}.get('%s:%d' % (layer, m))
                if _ry is not None and esc2 is not None:
                    _p = {'i': _ry, 'lay': lay, 'esc': esc, 'esc2': esc2, 'cnt': cnt, 'KS': KS, 'tab': tab, 'n': n}
                    _fn = lambda xx, oo, p=_p: _rqcall(st, p, xx, oo)
                    _r0 = _fn(x, out)
                    torch.cuda.synchronize()
                    _ok, _msg = _rqval(_fn, w, m, n, gen, RQTOL[KS]) if _r0 == 0 else (False, 'launch %d' % _r0)
                    torch.cuda.synchronize()
                    if int(cnt.abs().sum()):
                        cnt.zero_()
                        _ok, _msg = (False, 'counters not reset')
                    if _ok:
                        st['rq'][layer, m] = _p
                        keep = True
            if not keep:
                del lay, esc, cnt
        torch.cuda.synchronize()
    RQS = True
    RQSBAKE = {('qkv_gate', 32): [('T6m', 7), ('t32s6hzw', 7), ('t32s5hzw', 7), ('t32s6hzwE', 7), ('t32s5hzwE', 7), ('t32s6hze', 7), ('t32s5hze', 7)], ('qkv_gate', 16): [('t16s4hze', 7), ('t16s5hze', 7), ('t16s6hze', 7), ('h16s5hze2', 7), ('h16s5hze2', 6), ('h16s5hze2', 8), ('t16s4hzw', 7), ('t16s5hzw', 7), ('h16s5hzw2', 7)], ('o', 32): [('t32s6hzw', 2), ('t32s5hzw', 2), ('t32s6hze', 2), ('t32s5hze', 2), ('h32s5hze2', 1), ('h32s5hze2', 2)], ('o', 16): [('t16s5hze', 2), ('t16s6hze', 2), ('t16s5ze', 2), ('h16s5hze2', 2)], ('o', 128): [], ('pooler', 32): [('T6h', 4), ('t32s6hzw', 4), ('t32s5hzw', 4), ('t32s6hzwE', 4), ('t32s5hzwE', 4), ('t32s6hze', 4), ('t32s5hze', 4)], ('pooler', 16): [('t16s5hze', 4), ('t16s4hze', 4), ('t16s6hze', 4), ('t16s7hze', 4), ('h16s5hze2', 3), ('h16s5hze2', 5)], ('unpooler', 32): [('T6h', 2), ('t32s6hzw', 2), ('t32s5hzw', 2), ('t32s6hzwE', 2), ('t32s5hzwE', 2), ('t32s6hze', 2), ('t32s5hze', 2)], ('unpooler', 16): [('t16s5hze', 2), ('t16s4hze', 2), ('t16s6hze', 2), ('t16s7hze', 2), ('h16s5hze2', 1), ('h16s5hze2', 3)]}
    RQCAP = {('o', 32): 6, ('pooler', 32): 7, ('qkv_gate', 32): 7, ('unpooler', 32): 7}
    RQPROD2 = list(dict.fromkeys((nm for ky, ps in RQSBAKE.items() if _NC(*ky) for nm, _ in ps)))
    RQPROD = [nm for nm in RQPROD if not nm.startswith('n256') or _NCR('qkv_gate', (256,)) or _NCR('pooler', (256,)) or _NCR('unpooler', (256,))]
    RQPROD = RQPROD + ['A6mS']
    RQPROD2 = RQPROD2 + ['T6mS']
    _rqthr2 = []

    def _rqsbake(st, thr):
        if time.time() - _T0 > PREPARE_BUDGET_S - 30:
            return
        thr.join(timeout=max(1.0, PREPARE_BUDGET_S - 30 - (time.time() - _T0)))
        if not _rqthr2 or _rqthr2[0] != 'ok' or _rqmod2[0] is None:
            return
        names = RQPROD2
        dev = st['pooler_raw'].device
        st.setdefault('rq_e', torch.empty(0, dtype=torch.int64, device=dev))
        st.setdefault('rq_sink', torch.zeros(4, dtype=torch.int32, device=dev))
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(3216)
        for layer in RQLAYERS:
            if not _NCR(layer, (32, 16, 128)):
                continue
            if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                continue
            w = st[layer + '_raw']
            n, K = w.shape
            pk = st.get('rq_pk', {}).get(layer)
            if pk is None:
                pk = _rqpack(w)
                if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
                    continue
            lay, tab, esc6 = pk
            escs = {}
            cnt = torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=dev)
            for m in (32, 16, 128):
                ps = RQSBAKE.get((layer, m), [])
                if not ps or not _NC(layer, m):
                    continue
                x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                sp = st['sel'].get((layer, _bk(m)))
                rp0 = st['rq'].get((layer, m))
                if rp0 is not None:
                    inc, iname = (lambda xx, oo, rp0=rp0: _rqcall(st, rp0, xx, oo), 'rq128')
                elif sp is not None and sp[4] == n:
                    inc, iname = (lambda xx, oo, sp=sp: _gvcall(st, sp, xx, oo), 'sel')
                else:
                    inc, iname = (lambda xx, oo: _r6(xx, layer, n, st), 'r6')
                _time_us(inc, x, out, flush, sink, it=5)
                imed = _time_us(inc, x, out, flush, sink)

                def _try(nm, KS):
                    if KS not in escs:
                        escs[KS] = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                    p = {'i': names.index(nm), 'lay': lay, 'esc': escs[KS], 'cnt': cnt, 'KS': KS, 'tab': tab, 'n': n, 'mod': _rqmod2[0]}
                    if RQI[nm] in RQCUR:
                        if ('e2', KS) not in escs:
                            _a2, _mx = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
                            escs['e2', KS] = _a2
                        if escs['e2', KS] is None:
                            return None
                        p['esc2'] = escs['e2', KS]
                    fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
                    tag = '%s-k%d' % (nm, KS)
                    if nm.endswith('2'):
                        e0 = st['rq_e']
                        if _rqmod2[0].rqrun(p['i'], e0, e0, e0, e0, e0, e0, 0, 0, 0, e0, e0, 4) < 2:
                            return None
                    try:
                        r = fn(x, out)
                        torch.cuda.synchronize()
                        if r != 0:
                            return None
                        ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                        torch.cuda.synchronize()
                        if int(cnt.abs().sum()):
                            cnt.zero_()
                            ok, msg = (False, 'counters not reset')
                        if not ok:
                            return None
                    except Exception as error:
                        return None
                    return (fn, p, tag)
                _fo = RQPICK32.get((layer, m))
                _fmsg = 'NT=32 cursor, resident -0.70..-1.38 us'
                if _fo is None:
                    _fo = RQPICK16.get((layer, m))
                    _fmsg = 'NT=16 cursor, resident -0.66 us'
                if _fo is None:
                    _fo = RQPICK32B.get((layer, m))
                    _fmsg = 'resident -0.64 us, judge-proven pw58'
                if _fo is not None:
                    _fnm, _fks = _fo.rsplit('-k', 1)
                    got = _try(_fnm, int(_fks))
                    if got is not None:
                        fn, p, tag = got
                        us = _time_us(fn, x, out, flush, sink, base=inc)
                        st['rq'][layer, m] = p
                        continue
                pv = PROVEN_RQ32.get((layer, m))
                refn, refp, refmed, reffn = (iname, None, imed, inc)
                cands, done = ([], set())
                if pv is not None:
                    for nm, KS in ps[:RQCAP.get((layer, m), 6)]:
                        if '%s-k%d' % (nm, KS) != pv:
                            continue
                        done.add(pv)
                        got = _try(nm, KS)
                        if got is not None:
                            fn, p, tag = got
                            us = _time_us(fn, x, out, flush, sink, base=inc)
                            rn, rm, isp = _refsel('rq:' + tag, us, iname, imed, RWIN32)
                            if isp:
                                refn, refp, refmed, reffn = (rn, p, rm, fn)
                            else:
                                cands.append(('rq:' + tag, p, _LAST[0][0]))
                        break
                for nm, KS in ps[:RQCAP.get((layer, m), 6)]:
                    tag = '%s-k%d' % (nm, KS)
                    if tag in done:
                        continue
                    if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                        continue
                    got = _try(nm, KS)
                    if got is None:
                        continue
                    fn, p, tag = got
                    us = _time_us(fn, x, out, flush, sink, base=reffn)
                    cands.append(('rq:' + tag, p, _LAST[0][0]))
                best = _pickrule((refn, refp, refmed), cands, MARGIN_RQ32)
                if best[1] is not None:
                    st['rq'][layer, m] = best[1]

    _fixed_lock = __import__('threading').Lock()

    def _warm_fixed():
        with _fixed_lock:
            _rqext([RQV[RQI[n]] for n in ('A6m', 'A6mS')], slot=_rqmod)
            _rqext([RQV[RQI[n]] for n in ('T6m', 'T6mS')], slot=_rqmod2)

    def _prepare_fixed(weights):
        targets = {('qkv_gate', 128): (0, 7), ('qkv_gate', 32): (0, 7),
                   ('pooler', 128): (3000, 4), ('unpooler', 128): (3000, 2)}
        owned = {(l, m) for l in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router')
                 for m in (1, 8, 16, 32, 128, 256) if _NC(l, m)}
        if not owned <= targets.keys():
            return None
        _warm_fixed()
        dev = weights['qkv_gate'].device
        st = {'rq': {}, 'sel': {}, 'gv': {}, 'lt': {}, 'rq_pk': {},
              'rq_e': torch.empty(0, dtype=torch.int64, device=dev),
              'rq_sink': torch.zeros(4, dtype=torch.int32, device=dev),
              'prepare_mode': 'validated_fixed'}
        for layer, w in weights.items():
            st[layer + '_raw'] = w
        for layer in ('pooler', 'qkv_gate', 'unpooler'):
            needed = [m for m in (128, 32) if (layer, m) in owned]
            if not needed:
                continue
            w = weights[layer]
            n, K = w.shape
            pk = _rqpack(w)
            if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
                return None
            st['rq_pk'][layer] = pk
            lay, tab, esc6 = pk
            for m in needed:
                index, KS = targets[layer, m]
                esc = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                esc2, mx = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
                if esc2 is None:
                    return None
                p = {'i': index, 'lay': lay, 'tab': tab, 'esc': esc, 'esc2': esc2,
                     'cnt': torch.zeros((4 if m == 32 else 8) * lay.shape[0], dtype=torch.int32, device=dev),
                     'KS': KS, 'n': n, 'mod': _rqmod2[0] if m == 32 else _rqmod[0],
                     'balance_i': 1}
                gen = torch.Generator(device=dev).manual_seed(3216 if m == 32 else 12828)
                fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
                ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                torch.cuda.synchronize()
                if not ok or int(p['cnt'].abs().sum()):
                    return None
                st['rq'][layer, m] = p
        _rqbal(st, weights)
        st.pop('rq_pk', None)
        return st

    def prepare(weights):
        if weights['qkv_gate'].device.type == 'cuda':
            try:
                direct = _prepare_fixed(weights)
                if direct is not None:
                    return direct
            except Exception:
                pass
        result = _prepare_full(weights)
        for (layer, m), p in result.get('rq', {}).items():
            p.setdefault('mod', _rqmod2[0] if m in (16, 32) else _rqmod[0])
        result['prepare_mode'] = 'original_fallback'
        return result

    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'rqcall': _rqcall, 'warm': _warm_fixed}

def _sk2_d7_exact(w, base, shift):
    if shift > 0:
        return False
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8 & 127
    hi = torch.where((hi < base) | (hi > base + 7), base, hi)
    proxy = ((bits & 33023 | hi << 8) << 16).contiguous().view(torch.float32)
    shifted_bits = bits & 33023 | hi + shift << 8
    exponent = shifted_bits & 32640
    if not bool(((exponent > 0) & (exponent < 32640)).all()):
        return False
    shifted = (shifted_bits << 16).contiguous().view(torch.float32)
    restored = shifted * 2.0 ** (-2 * shift)
    return torch.equal(restored.view(torch.int32), proxy.view(torch.int32))

def _make_vjeux():
    import importlib.util
    import os
    import sys
    import threading
    from typing import TypedDict
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline
    EXPONENT_WINDOW = 8
    EXPONENT_VALUES = 128
    MAX_ESCAPE_DENOMINATOR = 200
    BASE4_REPLICATE = 16843009
    TMA_MIN_STAGES = 2
    TMA_MAX_STAGES = 8
    SM90_SMEM_BUDGET_BYTES = 112 * 1024
    SM80_SMEM_BUDGET_BYTES = 40 * 1024
    SK2_MIN_STAGES = 2
    SK2_MAX_STAGES = 16
    SELFTEST_SEED = 1234
    AUTOTUNE_SEED = 4321
    AUTOTUNE_REPS = 24
    L2_FLUSH_ROWS = 65536
    SK2_DEFAULT_RING_CAP_KB = 200
    SK2_RING_SMEM_BUDGET_BYTES = 232448
    CUDA_SRC = '\n#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n\n__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));\n  return d;\n}\n\n__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {\n  // c ? b : a, bitwise\n  uint32_t d;\n  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));\n  return d;\n}\n\n// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw\n// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).\n// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).\n__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {\n  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;\n  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;\n  r[0] = prmt(lw0, ha, 0x5140);\n  r[1] = prmt(lw0, ha, 0x7362);\n  r[2] = prmt(lw1, hb, 0x5140);\n  r[3] = prmt(lw1, hb, 0x7362);\n}\n\ntemplate <typename T> __device__ __forceinline__ T cvt_out(float v);\ntemplate <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }\ntemplate <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }\n\n// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.\n// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low\n//   bytes of the lane\'s 32 weights of 4 k-steps, part 2 = their 32 codes.\n// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).\n// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).\n// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).\n// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).\n@@MBAR@@\n@@BODY@@\n'
    MBAR_HELPERS = '\n// ------------------------------------------------------------------ mbarrier / bulk copy helpers\n__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {\n  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\n__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {\n  while (!mbar_test(bar, parity)) {}\n}\n// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the\n// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling\n__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");\n  } while (!ok);\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t bar) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");\n}\n__device__ __forceinline__ void named_bar(int id, int n) {\n  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");\n}\n__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");\n}\n// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,\n// x evict_last\n__device__ __forceinline__ uint64_t l2_pol_ef() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ uint64_t l2_pol_el() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)\n__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"\n                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  } while (!ok);\n}\n\n'
    WG_HELPERS = '\n// ---------------------------------------------------------------- wgmma helpers (sm_90a)\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\n// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)\n__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32;       // SBO\n  d |= (uint64_t)1 << 62;                 // 128B swizzle\n  return d;\n}\n\n\n'

    def wgmma_rs_defs(bns):
        out = []
        for bn in bns:
            nacc = bn // 2
            regs = ', '.join((f'%{i}' for i in range(nacc)))
            a0 = nacc
            cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
            pi = a0 + 5
            out.append(f'\n    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\n    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n      asm volatile("{{\\n"\n          ".reg .pred p;\\n"\n          "setp.ne.b32 p, %{pi}, 0;\\n"\n          "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n          "{{{regs}}}, {{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n"\n          "}}\\n"\n          : {cons}\n          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n    }}')
        return '\n'.join(out)
    TMA_SRC = '\n// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].\n// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.\n// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;\ntemplate <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>\n__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)\nskinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,\n                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,\n                  const int2* __restrict__ ptab, int pmax, uint32_t base4,\n                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {\n  constexpr int NW = RG * WS;\n  constexpr int NC = NW * 32;                       // consumer threads\n  constexpr int TOK = MT * 8;\n  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)\n  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)\n  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);\n  constexpr int SLOT = NW * CHUNK;\n  extern __shared__ __align__(128) unsigned char smem_raw[];\n  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]\n  constexpr int XP = 4;\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;\n  const uint32_t ring = sb + 256;\n  const int Kc = Kp / splits;\n  const int XS = Kc + 8;\n  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned\n  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)\n                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned\n  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);\n  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);\n  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);\n  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));\n\n  const int lane = threadIdx.x & 31;\n  const int warp = threadIdx.x >> 5;\n  const int rb = blockIdx.x;\n  const int sp = blockIdx.y;\n  const int k0 = sp * Kc;\n  const int S = Kp >> 4;\n  const int NS = Kc / (16 * WS);       // k-steps per consumer warp\n  const int nst = NS / KS;              // stages\n  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]\n  const char* wsrc = reinterpret_cast<const char*>(Wp) +\n      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;\n\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < NSTAGE; ++i) {\n      mbar_init(full0 + 8 * i, 1);\n      mbar_init(empty0 + 8 * i, NW);\n    }\n    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    // first stages go out right away (no wait for the CTA barrier)\n    for (int st = 0; st < NSTAGE && st < nst; ++st) {\n      mbar_expect_tx(full0 + 8 * st, SLOT);\n      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);\n    }\n  }\n  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row\n  __syncthreads();\n\n  if (warp == NW) {\n    // ---------------- producer: this CTA\'s weight stream is contiguous\n    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0\n    for (int st = st0; st < nst; ++st) {\n      const int slot = st % NSTAGE;\n      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);\n      const uint32_t dst = ring + slot * SLOT;\n      const char* src = wsrc + (size_t)st * SLOT;\n      if (lane == 0) {\n        mbar_expect_tx(full0 + 8 * slot, SLOT);\n        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);\n      }\n    }\n    return;\n  }\n\n  // ---------------- consumers\n  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range\n  const int wsub = warp / RG;\n  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));\n  if (COMP && dg < 2) {\n    // this CTA\'s exact-correction entries -> smem (tracked by x part 0\'s mbarrier below)\n    const int cta = blockIdx.y * gridDim.x + blockIdx.x;\n    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);\n    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);\n    for (int i = threadIdx.x; i < pmax / 2; i += NC)\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");\n  }\n  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)\n  if (dg < 2) {\n    const int kx0 = k0 % Kx;\n    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part\n    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);\n    for (int p = 0; p < XP; ++p) {\n      if constexpr (WGM) {\n        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {\n          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k\n          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));\n          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");\n        }\n      } else {\n        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {\n          int t = idx / pch, c = p * pch + (idx - t * pch);\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::\n                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");\n        }\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");\n    }\n  }\n  int xp_ready = -1;\n  const int kpart = Kc / XP;  // k per part\n\n  float acc[MT][4];\n#pragma unroll\n  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;\n  float wacc[WGM ? TOK / 2 : 1];\n#pragma unroll\n  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;\n  uint32_t afrag[2][4];\n\n  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);\n  const int lrow = lane & 7, lmat = lane >> 3;\n  const int kw0 = wsub * NS * 16;\n  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);\n  uint32_t xs_row[MT];\n  uint32_t xs_adv[MT];\n#pragma unroll\n  for (int j = 0; j < MT; ++j) {\n    const int t = j * 8 + lrow;\n    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;\n    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B\n  }\n\n  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    {\n      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage\'s last k\n      if (need > xp_ready && dg < 2) {\n        mbar_wait(xbar0 + 8 * need, 0);\n        xp_ready = need;\n        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads\n      }\n    }\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    // pull this warp\'s stage data into registers, then hand the slot back to the producer at once\n    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage\n    uint4 wr[NL];\n    {\n      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;\n#pragma unroll\n      for (int q = 0; q < NL; ++q)\n        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n    if constexpr (!COMP && HL) {\n#pragma unroll\n      for (int j2 = 0; j2 < KS; j2 += 2) {\n        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];\n        const int s = st * KS + j2;\n        uint32_t b[MT][4];\n#pragma unroll\n        for (int j = 0; j < MT; ++j)\n          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n        for (int j = 0; j < MT; ++j) {\n          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);\n          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);\n        }\n      }\n    } else if constexpr (!COMP) {\n#pragma unroll\n      for (int j2 = 0; j2 < KS; j2 += 2) {\n        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];\n        const int s = st * KS + j2;\n        uint32_t b[MT][4];\n#pragma unroll\n        for (int j = 0; j < MT; ++j)\n          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n        for (int j = 0; j < MT; ++j) {\n          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);\n        }\n      }\n    } else if constexpr (WGM) {\n#pragma unroll\n      for (int u = 0; u < KS / 4; ++u) {\n        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];\n        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit\'s first k-step (multiple of 64)\n        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          uint32_t* af = afrag[j & 1];\n          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),\n                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),\n                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);\n#pragma unroll\n          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");\n          wg_fence();\n          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));\n          wg_commit();\n          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step\n#pragma unroll\n          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");\n        }\n      }\n    } else {\n#pragma unroll\n      for (int u = 0; u < KS / 4; ++u) {\n        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];\n        uint32_t a[16];\n        decode8(L0.x, L0.y, C.x, base4, a + 0);\n        decode8(L0.z, L0.w, C.y, base4, a + 4);\n        decode8(L1.x, L1.y, C.z, base4, a + 8);\n        decode8(L1.z, L1.w, C.w, base4, a + 12);\n        const int s = st * KS + u * 4;\n#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n          uint32_t b[MT][4];\n#pragma unroll\n          for (int j = 0; j < MT; ++j)\n            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n          for (int j = 0; j < MT; ++j) {\n            const uint32_t* a0 = a + 8 * h;\n            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);\n            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);\n          }\n        }\n      }\n    }\n  }\n  if constexpr (WGM) {\n    wg_wait<0>();\n#pragma unroll\n    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");\n  }\n\n  if constexpr (WGM) {\n#pragma unroll\n    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }\n  }\n  // per-warp partials -> shared memory: red[w][row16][TOK]\n  {\n    const int g = lane >> 2, t = lane & 3;\n    float* r = red + warp * 16 * TOKP;\n#pragma unroll\n    for (int j = 0; j < MT; ++j) {\n      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];\n      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];\n      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];\n      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];\n    }\n  }\n  if constexpr (COMP) {\n    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)\n    mbar_wait(xbar0 + 8 * (XP - 1), 0);\n    named_bar(1, NC);\n    const int cnt = ptab_s[0].x;\n    for (int p = 1 + warp; p <= cnt; p += NW) {\n      const int2 e = ptab_s[p];\n      const int rl = e.x >> 16, kl = e.x & 0xFFFF;\n      const float d = __int_as_float(e.y);\n      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)\n      for (int t = lane; t < M; t += 32) {\n        float xv;\n        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]\n          const int c = kl >> 3;\n          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(\n              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));\n        } else {\n          xv = __bfloat162float(xs[t * XS + kl]);\n        }\n        atomicAdd(r + t, xv * d);\n      }\n    }\n  }\n  named_bar(1, NC);\n  const int rows = RG * 16;\n  const int row0 = rb * rows;\n  if (splits == 1) {\n    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {\n      int t = idx / rows, rr = idx - t * rows;\n      int grp = rr >> 4, r16 = rr & 15;\n      float v = 0.f;\n#pragma unroll\n      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];\n      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);\n    }\n    return;\n  }\n  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {\n    int t = idx / rows, rr = idx - t * rows;\n    int grp = rr >> 4, r16 = rr & 15;\n    float v = 0.f;\n#pragma unroll\n    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];\n    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);\n  }\n  __threadfence();\n  named_bar(1, NC);\n  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter\n  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.\n  // Counters only ever increase (both modes), so the modes can share them.\n  __shared__ int s_last;\n  if (threadIdx.x == 0) {\n    const int old = atomicAdd(counters + rb, 1);\n    s_last = (old % splits) == splits - 1;\n    if (dist) {\n      const int target = (old / splits + 1) * splits;\n      while (*((volatile int*)(counters + rb)) - target < 0) __nanosleep(20);\n    }\n  }\n  named_bar(1, NC);\n  if (dist || s_last) {\n  __threadfence();\n  {\n    const int r4n = rows / 4;\n    const int nch = M * r4n;\n    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;\n    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;\n    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {\n      float4 acc4[2];\n      int tt[2], rr[2];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int c = c0 + u * NC;\n        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;\n        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);\n      }\n      for (int q = 0; q < splits; q += 4) {\n        float4 v[2][4];\n#pragma unroll\n        for (int u = 0; u < 2; ++u)\n#pragma unroll\n          for (int qq = 0; qq < 4; ++qq) {\n            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);\n            if (c0 + u * NC < c_hi && q + qq < splits)\n              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));\n          }\n#pragma unroll\n        for (int u = 0; u < 2; ++u)\n#pragma unroll\n          for (int qq = 0; qq < 4; ++qq) {\n            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;\n          }\n      }\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        if (c0 + u * NC < c_hi) {\n          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];\n          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);\n          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);\n        }\n      }\n    }\n  }\n  }  // dist || s_last\n}\n\ntemplate <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>\nstatic void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,\n                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,\n                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {\n  constexpr int NW = RG * WS;\n  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);\n  int Kc = Kp / splits;\n  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);\n  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;\n  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    int dev = 0, optin = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n    attr_done = true;\n  }\n  dim3 grid(N / (RG * 16), splits);\n  int dev = 0, nsm = 0, per_sm = 0;\n  cudaGetDevice(&dev);\n  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);\n  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);\n  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;\n  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const uint4*>(Wp.data_ptr()),\n      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,\n      M, N, Kp, Kx, splits, nrg, dist, dg);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,\n                at::Tensor ptab, int64_t pmax, int64_t base4,\n                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,\n                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {\n  bool out_f32 = out.scalar_type() == at::kFloat;\n  @@TMA_DISPATCH@@\n  TORCH_CHECK(false, "skinny_tma: no config");\n}\n'
    MAP_SRC = '\n#include <cudaTypedefs.h>\n#include <cstring>\n__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());\n}\n__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());\n}\n__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 get_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult q;\n    void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);\n    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\n\n// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]\nstatic CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {\n  CUtensorMap mp;\n  cuuint64_t dims[3] = {64, m, k / 64};\n  cuuint64_t strides[2] = {k * 2, 128};\n  cuuint32_t box[3] = {64, box_rows, units};\n  cuuint32_t estr[3] = {1, 1, 1};\n  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);\n  return mp;\n}\n\nstatic CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows};\n  cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, box_rows};\n  cuuint32_t estr[2] = {1, 1};\n  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n  return m;\n}\n\n'
    GEMM_SRC = '\n\n@@WGMMA_SS_DEFS@@\n\ntemplate <int NWG, int BN, int STAGES, bool AS, typename OutT>\n__global__ void __launch_bounds__(NWG * 128 + 128, 1)\ngemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,\n              const uint8_t* __restrict__ Wst,\n              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,\n              int M, int N, int Kp, int Kx, int splits) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16\n  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16\n  constexpr int ST_BYTES = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  constexpr int NT = NWG * 128;           // consumer threads\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]\n  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;\n\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x, sp = blockIdx.y;\n  const int nkb_all = Kp >> 6;\n  const int kb0 = (int)(((long long)sp * nkb_all) / splits);\n  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);\n  const int nkb = kb1 - kb0;\n\n  if (tid == 0) {\n    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));\n  }\n  __syncthreads();\n\n  if (warp >= NWG * 4) {\n    // ---------------- producer warp (one lane)\n    if (warp == NWG * 4 && lane == 0) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");\n      for (int i = 0; i < nkb; ++i) {\n        const int slot = i % STAGES;\n        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);\n        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);\n        const int kg = (kb0 + i) * 64;\n          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);\n      }\n    }\n    return;\n  }\n\n  // ---------------- consumers\n  const int wg = warp >> 2;\n  float acc[NACC];\n#pragma unroll\n  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;\n\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % STAGES;\n    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);\n    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j)\n      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    // release the previous stage once its wgmmas are done (keep one group in flight)\n    wg_wait<1>();\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  const int g = lane >> 2, t4 = lane & 3;\n  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;\n  if (splits == 1) {\n#pragma unroll\n    for (int j = 0; j < BN / 8; ++j) {\n      const int t0 = 8 * j + 2 * t4;\n      if (t0 < M) {\n        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);\n        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);\n      }\n      if (t0 + 1 < M) {\n        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);\n        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);\n      }\n    }\n    return;\n  }\n  {\n    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;\n#pragma unroll\n    for (int j = 0; j < NACC / 4; ++j)\n      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));\n  }\n  __threadfence();\n  named_bar(1, NT);\n  if (tid == 0) {\n    int old = atomicAdd(counters + rb, 1);\n    int target = (old / splits + 1) * splits;\n    while (true) {\n      int v = *((volatile int*)(counters + rb));\n      if (v - target >= 0) break;\n      __nanosleep(32);\n    }\n  }\n  named_bar(1, NT);\n  __threadfence();\n  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);\n  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);\n  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;\n  for (int j = j0; j < j1; ++j) {\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n    int q = 0;\n    for (; q + 4 <= splits; q += 4) {\n      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);\n      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);\n      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);\n      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);\n      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;\n      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;\n    }\n    for (; q < splits; ++q) {\n      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);\n      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;\n    }\n    const int t0 = 8 * j + 2 * t4;\n    if (t0 < M) {\n      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);\n      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);\n    }\n    if (t0 + 1 < M) {\n      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);\n      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);\n    }\n  }\n}\n\ntemplate <int NWG, int BN, int STAGES, bool AS, typename OutT>\nstatic void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,\n                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {\n  constexpr int BM = NWG * 64;\n  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;\n  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    attr_done = true;\n  }\n  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);\n  dim3 grid(N / BM, splits);\n  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(\n      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      M, N, Kp, Kx, splits);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,\n            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {\n  bool out_f32 = out.scalar_type() == at::kFloat;\n  @@GEMM_DISPATCH@@\n  TORCH_CHECK(false, "gemm90: no config");\n}\n'
    SK2_SRC = '\n\n#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))\n\n__device__ __forceinline__ uint32_t sk2_rol4(uint32_t v) { uint32_t r; asm("shf.l.wrap.b32 %0, %1, %2, 4;" : "=r"(r) : "r"(v), "r"(v)); return r; }\n__device__ __forceinline__ void decode7(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t bR, uint32_t* r) {\n  const uint32_t ha = (nw & 0x87878787u) | bR, hb = (sk2_rol4(nw) & 0x87878787u) | bR;\n  r[0] = prmt(lw0, ha, 0x5140);\n  r[1] = prmt(lw0, ha, 0x7362);\n  r[2] = prmt(lw1, hb, 0x5140);\n  r[3] = prmt(lw1, hb, 0x7362);\n}\n// ============================================================================ sk2 (m <= 32): swapped operands\n// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),\n// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole\n// K: no cross-CTA reduction.  Warps split the CTA\'s rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).\n// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA\'s weights.\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,\n          bool PK, bool LAST, bool D7, bool MRG>\n__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)\nsk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,\n           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,\n           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,\n           unsigned long long* __restrict__ dbg) {\n\n  constexpr int NW = NWR * WSK;\n  constexpr int NC = NW * 32;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XT = TOKR * 128;\n  constexpr int XBY = UPS * XT;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores\n  constexpr int CP = COMP ? RP : R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * SST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;\n  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");\n  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);\n  constexpr int CSZ = (TOKS * CP + 3) & ~3;\n  float* peer = corr + CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums\n  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes\n  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)\n  const uint32_t xlb = zrow + 128, wlb = zrow + 136;   // LAST: the last stage\'s barriers, x and one per consumer warp\n  static_assert(!COMP || CL == 1, "sk2: row-owned escapes are written for one CTA per row block");\n  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)\n  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M\n  // read zrow); else the full TOKR-row tile with compile-time addressing\n  const int Mb = PK ? M : TOKR;\n  const uint32_t XU = (uint32_t)Mb * 128u;\n  const uint32_t XBYr = UPS * XU;\n  // the ring is reused once every stage is consumed; a merged epilogue has its own region and no first barrier\n  float* red = MRG ? reinterpret_cast<float*>(gbase + ((((reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128 + 8 * (NW + 1)) - gbase) + 15) & ~15)) : reinterpret_cast<float*>(gbase);\n\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0\n  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n  const int tst = K / (UPS * 64);                      // stages over all of K\n  const int gs0 = (crank * tst) / CL;                  // this CTA\'s first stage (uneven split for CL = 3)\n  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count\n  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)\n  const uint8_t* wsrc = Ws + (size_t)cta * WBY;\n  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;\n\n  if (tid == 0) {\n    // stage 0 first of all (the first bytes\' latency is the ramp of the whole kernel): the weight copy needs only\n    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster\n    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier\n    // is initialized and fenced before the first copy.\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");\n    mbar_init(full0, 1);\n    if constexpr (CL > 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    mbar_expect_tx(full0, XBYr + WBY);\n    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);\n    if (COMP) {   // this CTA\'s escape table\n      if constexpr (CL == 1) {\n        mbar_init(pbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n      }\n      mbar_expect_tx(pbar, pmax * 8);\n      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);\n    }\n    if constexpr (CL == 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      if (!COMP) mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      if constexpr (LAST) { mbar_init(xlb, 1); for (int i = 0; i < NW; ++i) mbar_init(wlb + 8 * i, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n  }\n  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;\n  if constexpr (COMP) { if (warp == NW + 1) { for (int i = lane; i < TOKS * CP; i += 32) corr[i] = 0.f; } }   // one correction array, zero before anyone starts\n  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0\'s qbar initialized before\n  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores\n  __syncthreads();\n  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above\n\n  if (warp == NW) {\n    // producer warp: lane 0 refills the ring\n    if (lane == 0) {\n      for (int st = 1; st < nst; ++st) {\n        const int slot = st % NSTAGE;\n        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);\n        const uint32_t s0 = sbase + slot * SST;\n        if constexpr (LAST) {\n          if (st == nst - 1) {\n            mbar_expect_tx(xlb, XBYr);\n            tma_load_3d(s0, &xmap, xlb, 0, 0, (gs0 + st) * UPS);\n            for (int w_ = 0; w_ < NW; ++w_) {\n              mbar_expect_tx(wlb + 8 * w_, WBY / NW);\n              bulk_g2s(s0 + XBY + w_ * (WBY / NW), wsrc + (size_t)(gs0 + st) * wstride + w_ * (WBY / NW), WBY / NW, wlb + 8 * w_);\n            }\n            continue;\n          }\n        }\n        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);\n        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n  if (warp >= NW + 1) {\n    // NESC escape warps: each owns the rows with row % NESC == its index and walks its own list (k order, ends at k 0xFFFF), so the\n    // warps share one correction array with no atomics. Every warp observes every stage and hands it back. Lane t owns token t.\n    const int ew = warp - (NW + 1);\n    if (COMP) {\n      mbar_wait_sleep(pbar, 0);\n      const uint32_t bq = base4 & 0xFFu;\n      const int2 h_ = ptab_s[0];\n      int pe = (ew < 2 ? (h_.x >> (16 * ew)) : (h_.y >> (16 * (ew - 2)))) & 0xFFFF;\n      constexpr int KST = UPS * 64;\n      for (int st = 0; st < nst; ++st) {\n        const int kbeg = st * KST, kend = kbeg + KST, slot = st % NSTAGE;\n        if constexpr (LAST) { if (st == nst - 1) SK2_WAIT(xlb, 0); else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1); }\n        else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);\n        const unsigned char* xs = gbase + slot * SST;\n        for (;;) {\n          const int2 e = ptab_s[pe];\n          const int kk = e.x & 0xFFFF;\n          if (kk >= kend) break;\n          if (lane < M) {\n            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;\n            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(\n                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);\n            corr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);\n          }\n          ++pe;\n        }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n    }\n    mbar_arrive(cbar);\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n\n  // ---------------- consumers\n  const int wr = warp / WSK, wk = warp % WSK;\n  const uint32_t bR_ = ((base4 >> 8) & 0xFFu) * 0x01010101u;\n  const float wsc_ = D7 ? __uint_as_float((uint32_t)(127 - 2 * ((int)((base4 >> 8) & 0xFFu) - (int)(base4 & 0xFFu))) << 23) : 1.f;\n  const int g = lane >> 2, t4 = lane & 3;\n  const int q = lane >> 3;\n  const int chi = q >> 1;\n  int trow[MT];\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);\n  float acc[NACC][MT][NT][4];\n#pragma unroll\n  for (int c = 0; c < NACC; ++c)\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;\n\n  for (int st = 0; st < (LAST ? nst - 1 : nst); ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    const uint32_t s0 = sbase + slot * SST;\n#pragma unroll\n    for (int uu = 0; uu < UPW; ++uu) {\n      const int ui = wk * UPW + uu;\n      const uint32_t xt = s0 + ui * XU;\n      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;\n      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)\n      uint4 lw[NT];\n      uint2 cw[NT];\n      uint32_t b[NT][8];\n      uint32_t bl[HL ? NT : 1][8];\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if constexpr (COMP) {\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));\n          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));\n        } else {\n          const uint32_t a0 = wb + nt * TU + lane * 32;\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));\n          if constexpr (HL) {\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));\n          }\n        }\n      }\n      uint32_t a[4][MT][4];\n      {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n          for (int mt = 0; mt < MT; ++mt)\n            ldsm_x4((PK && trow[mt] >= M) ? zrow\n                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),\n                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);\n      }\n      // the stage\'s shared memory is in registers now: hand the slot back before decoding and multiplying\n      if (UPW == 1 && uu == 0) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n      // 2) decode\n      if constexpr (COMP) {\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          if constexpr (D7) {\n            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);\n            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);\n          } else {\n            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);\n            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);\n          }\n        }\n      }\n      // 3) tensor-core work: independent accumulators per k-step\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n#pragma unroll\n        for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n          for (int nt = 0; nt < NT; ++nt) {\n            constexpr int HM = HL ? 2 : 1;\n            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);\n            if constexpr (HL)\n              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n    }\n    if (UPW > 1) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n    }\n  }\n\n  if constexpr (LAST) {   // the last stage runs as soon as this warp\'s own bytes are in\n    const int st = nst - 1, slot = st % NSTAGE;\n    mbar_wait(xlb, 0);\n    mbar_wait(wlb + 8 * warp, 0);\n    const uint32_t s0 = sbase + slot * SST;\n#pragma unroll\n    for (int uu = 0; uu < UPW; ++uu) {\n      const int ui = wk * UPW + uu;\n      const uint32_t xt = s0 + ui * XU;\n      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;\n      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)\n      uint4 lw[NT];\n      uint2 cw[NT];\n      uint32_t b[NT][8];\n      uint32_t bl[HL ? NT : 1][8];\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if constexpr (COMP) {\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));\n          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));\n        } else {\n          const uint32_t a0 = wb + nt * TU + lane * 32;\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));\n          if constexpr (HL) {\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));\n          }\n        }\n      }\n      uint32_t a[4][MT][4];\n      {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n          for (int mt = 0; mt < MT; ++mt)\n            ldsm_x4((PK && trow[mt] >= M) ? zrow\n                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),\n                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);\n      }\n      // the stage\'s shared memory is in registers now: hand the slot back before decoding and multiplying\n      if (false) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n      // 2) decode\n      if constexpr (COMP) {\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          if constexpr (D7) {\n            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);\n            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);\n          } else {\n            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);\n            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);\n          }\n        }\n      }\n      // 3) tensor-core work: independent accumulators per k-step\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n#pragma unroll\n        for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n          for (int nt = 0; nt < NT; ++nt) {\n            constexpr int HM = HL ? 2 : 1;\n            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);\n            if constexpr (HL)\n              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n\n    }\n  }\n  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)\n  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring\'s x tiles until it is done\n  if (CL > 1 && crank > 0) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0\'s qbar is initialized\n    // ranks > 0: every accumulator goes straight into rank 0\'s peer buffer (slot crank - 1) by st.async\n    // (completes rank 0\'s qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0\'s\n    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);\n    uint32_t peer_r, qbar_r;\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        const int row = (wr * NT + nt) * 8 + 2 * t4;\n        const int tok = mt * 16 + g;\n        float v[4];\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          v[e] = acc[0][mt][nt][e];\n#pragma unroll\n          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n        }\n        if (COMP && wk == 0) {\n          v[0] += corr[tok * CP + row];\n          v[1] += corr[tok * CP + row + 1];\n          if (tok + 8 < 32) {\n            v[2] += corr[(tok + 8) * CP + row];\n            v[3] += corr[(tok + 8) * CP + row + 1];\n          }\n        }\n        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");\n      }\n    return;\n  }\n  if constexpr (MRG) {\n    if (wk > 0) {\n#pragma unroll\n      for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;\n          float v[4];\n#pragma unroll\n          for (int e = 0; e < 4; ++e) {\n            v[e] = acc[0][mt][nt][e];\n#pragma unroll\n            for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n          }\n          float* r0 = red + ((wk - 1) * TOKS + tok) * RP + row;\n          *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);\n          *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);\n        }\n    }\n    named_bar(1, NC);\n    if (wk > 0) return;\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;\n        float v[4];\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          v[e] = acc[0][mt][nt][e];\n#pragma unroll\n          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n        }\n#pragma unroll\n        for (int w_ = 1; w_ < WSK; ++w_) {\n          const float2 a0 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok) * RP + row), a1 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok + 8) * RP + row);\n          v[0] += a0.x; v[1] += a0.y; v[2] += a1.x; v[3] += a1.y;\n        }\n        const float2 c0 = *reinterpret_cast<const float2*>(corr + tok * CP + row), c1 = *reinterpret_cast<const float2*>(corr + (tok + 8) * CP + row);\n        const __nv_bfloat162 lo_ = __floats2bfloat162_rn(v[0] * wsc_ + c0.x, v[1] * wsc_ + c0.y), hi_ = __floats2bfloat162_rn(v[2] * wsc_ + c1.x, v[3] * wsc_ + c1.y);\n        if (tok < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + cta * R + row) = lo_;\n        if (tok + 8 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok + 8) * N + cta * R + row) = hi_;\n      }\n    return;\n  }\n  named_bar(1, NC);\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int row = (wr * NT + nt) * 8 + 2 * t4;\n      const int tok = mt * 16 + g;\n      float* r0 = red + (wk * TOKS + tok) * RP + row;\n      float v[4];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) {\n        v[e] = acc[0][mt][nt][e];\n#pragma unroll\n        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n      }\n      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);\n      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);\n    }\n  named_bar(1, NC);\n  if constexpr (CL > 1) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    mbar_wait_cluster(qbar, 0);\n  }\n  constexpr int R4 = R / 4;\n  for (int idx = tid; idx < R4 * M; idx += NC) {\n    const int tt = idx / R4, row = (idx - tt * R4) * 4;\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    if constexpr (COMP) v = *reinterpret_cast<const float4*>(corr + tt * CP + row);\n#pragma unroll\n    for (int w = 0; w < WSK; ++w) {\n      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);\n      v.x += p.x * wsc_; v.y += p.y * wsc_; v.z += p.z * wsc_; v.w += p.w * wsc_;\n#pragma unroll\n      for (int c = 0; c < CL - 1; ++c) {\n        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);\n        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;\n      }\n    }\n    OutT* o = out + (size_t)tt * N + cta * R + row;\n    if (COMP && ptab_s[1].x != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous\n      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[1].x)[row];\n    if constexpr (sizeof(OutT) == 4) {\n      *reinterpret_cast<float4*>(o) = v;\n    } else {\n      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);\n      uint2 pk;\n      pk.x = *reinterpret_cast<uint32_t*>(&lo);\n      pk.y = *reinterpret_cast<uint32_t*>(&hi);\n      *reinterpret_cast<uint2*>(o) = pk;\n    }\n  }\n}\n\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT, bool LAST, bool D7, bool MRG>\nstatic void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,\n                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {\n  constexpr int NW = NWR * WSK;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XBY = UPS * TOKR * 128;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);\n  constexpr int CP = COMP ? RP : R + 1;\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)((TOKS * CP + 3) & ~3) * 4 +\n                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128 + 8 * (NW + 1) + (MRG ? (size_t)WSK * TOKS * RP * 4 + 16 : 0);\n  auto go = [&](auto pkc) {\n    constexpr bool PK = decltype(pkc)::value;\n    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, LAST, D7, MRG>;\n    static bool attr_done = false;\n    if (!attr_done) {\n      int dev = 0, optin = 0;\n      cudaGetDevice(&dev);\n      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n      cudaFuncAttributes fa;\n      cudaFuncGetAttributes(&fa, kern);\n      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n      attr_done = true;\n    }\n    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);\n    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());\n    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());\n    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());\n    if constexpr (CL > 1) {\n      cudaLaunchConfig_t lc = {};\n      lc.gridDim = dim3(N / R * CL);\n      lc.blockDim = dim3((NW + 1 + NESC) * 32);\n      lc.dynamicSmemBytes = smem;\n      lc.stream = at::cuda::getCurrentCUDAStream();\n      cudaLaunchAttribute at_[1];\n      at_[0].id = cudaLaunchAttributeClusterDimension;\n      at_[0].val.clusterDim.x = CL;\n      at_[0].val.clusterDim.y = 1;\n      at_[0].val.clusterDim.z = 1;\n      lc.attrs = at_;\n      lc.numAttrs = 1;\n      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));\n    } else {\n      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,\n                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);\n      C10_CUDA_KERNEL_LAUNCH_CHECK();\n    }\n  };\n  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});\n}\n\nvoid sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {\n  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;\n  @@SK2_DISPATCH@@\n  TORCH_CHECK(false, "sk2: no config");\n}\n'
    WIDE_SRC = '\n// ============================================================================ wide kernel (m 33..128)\n// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),\n// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the\n// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check\n// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.\ntemplate <int NWG, int TOK, int STAGES, bool HLW, typename OutT>\n__global__ void __launch_bounds__(NWG * 128, 1)\nwide_kernel(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapA, const uint8_t* __restrict__ Wst,\n            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,\n            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,\n            int M, int N, int K, int splits, int dist) {\n  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):\n  // thread 0 issues the stage copies.\n  constexpr int NWARP = NWG * 4;\n  constexpr int NT = NWG * 128;\n  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order\n  constexpr int WB = HLW ? 4096 : 1536;\n  constexpr int A_BYTES = NWARP * WB;\n  constexpr int B_BYTES = TOK * 128;\n  constexpr int ST_BYTES = A_BYTES + B_BYTES;\n  constexpr int NACC = TOK / 2;\n  static_assert(ST_BYTES % 1024 == 0, "stage alignment");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ int s_last;\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;\n  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);\n  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);\n\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;\n  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out\n  const int t0z = zh * TOK;\n  const int Mz = min(TOK, M - t0z);\n  const int U = K >> 6;\n  const int u0 = (int)(((long long)sp * U) / splits);\n  const int u1 = (int)(((long long)(sp + 1) * U) / splits);\n  const int nst = u1 - u0;\n  const int cta = sp * nrb + rb;\n  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;\n\n  if (tid == 0) {\n    for (int i = 0; i < STAGES; ++i) {\n      mbar_init(full0 + 8 * i, 1);\n      mbar_init(empty0 + 8 * i, NWG);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));\n  }\n\n  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)\n  auto issue = [&](int i) {\n    const int slot = i % STAGES;\n    const uint32_t st = sbase + slot * ST_BYTES;\n    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);\n    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);\n    if constexpr (HLW) {   // router: BF16 hi and lo tiles [64 rows x 64 k] by TMA (128B swizzle) from [hi | lo]\n      tma_load_2d_ef(st + B_BYTES, &mapA, full0 + 8 * slot, (u0 + i) * 64, rb * 64);\n      tma_load_2d_ef(st + B_BYTES + 8192, &mapA, full0 + 8 * slot, K + (u0 + i) * 64, rb * 64);\n    } else {\n      bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);\n    }\n  };\n  const bool producer = tid == 0;\n  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");\n    if constexpr (HLW) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");\n    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);\n  }\n  __syncthreads();\n  // escape table + the x values it needs -> shared memory (used after the main loop)\n  {\n    const int2* tab = ptab + (size_t)cta * pmax;\n    const int cnt = pmax ? tab[0].x : 0;\n    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];\n    for (int idx = tid; idx < cnt * TOK; idx += NT) {\n      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;\n      const int kl = tab[p].x & 0xFFFF;\n      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);\n    }\n  }\n\n  // ---------------- consumers\n  const int g = lane >> 2, t4 = lane & 3;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  uint32_t afrag[2][4];\n  for (int i = 0; i < nst; ++i) {\n    const int slot = i % STAGES;\n    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);\n    const uint32_t st = sbase + slot * ST_BYTES;\n    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;\n    if constexpr (HLW) {\n      // router: SS-wgmma on the TMA\'d hi and lo tiles (no register-sourced operands: the wgmma pipeline stays full)\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n      wg_fence();\n#pragma unroll\n      for (int j = 0; j < 4; ++j) wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + j * 32), make_desc_sw128(st + j * 32));\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n        wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + 8192 + j * 32), make_desc_sw128(st + j * 32));\n      wg_commit();\n      wg_wait<1>();\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    } else {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)\n      uint32_t lw0, lw1, cw;\n      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));\n      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));\n      uint32_t* af = afrag[j & 1];\n      decode8(lw0, lw1, cw, base4, af);\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n      wg_fence();\n      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));\n      wg_commit();\n      wg_wait<1>();\n#pragma unroll\n      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");\n    }\n    }  // !HLW\n    // stage i-1\'s wgmmas are complete (one group in flight) -> its slot can be refilled\n    if (i > 0) {\n      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));\n      if (producer && i - 1 + STAGES < nst) {\n        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);\n        issue(i - 1 + STAGES);\n      }\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  // ---------------- exact corrections for escapes (table + x values staged at kernel start)\n  named_bar(1, NT);\n  {\n    const int cnt = pmax ? ptab_s[0].x : 0;\n    for (int p = 1; p <= cnt; ++p) {\n      const int2 e = ptab_s[p];\n      const int rl = e.x >> 16;\n      if ((rl >> 4) != warp) continue;\n      const int r16 = rl & 15;\n      if (g != (r16 & 7)) continue;\n      const float d = __int_as_float(e.y);\n      const __nv_bfloat16* xv = xpatch + p * TOK;\n      const bool hi = r16 >= 8;\n#pragma unroll\n      for (int jj = 0; jj < TOK / 8; ++jj) {\n        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);\n        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);\n        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }\n        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }\n      }\n    }\n  }\n\n  const int row_w = rb * (NWARP * 16) + warp * 16;\n  if (splits == 1) {\n#pragma unroll\n    for (int j = 0; j < TOK / 8; ++j) {\n      const int t0 = 8 * j + 2 * t4;\n      if (t0 < Mz) {\n        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);\n        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);\n      }\n      if (t0 + 1 < Mz) {\n        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);\n        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);\n      }\n    }\n    return;\n  }\n  {\n    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;\n#pragma unroll\n    for (int j = 0; j < NACC / 4; ++j)\n      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));\n  }\n  named_bar(1, NT);\n  if (tid == 0) {\n    // release: every thread\'s partial (ordered before the CTA barrier) is visible before the count; acquire on the\n    // spin makes the other CTAs\' partials visible to this CTA after the barrier below\n    int old;\n    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(counters + zh * nrb + rb) : "memory");\n    s_last = (old % splits) == splits - 1;\n    if (dist) {\n      const int target = (old / splits + 1) * splits;\n      int v;\n      do {\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counters + zh * nrb + rb) : "memory");\n      } while (v - target < 0);\n    } else if (s_last) {\n      asm volatile("fence.acq_rel.gpu;" ::: "memory");\n    }\n  }\n  named_bar(1, NT);\n  if (!dist && !s_last) return;\n  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;\n  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;\n  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;\n  for (int j = j0; j < j1; ++j) {\n    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);\n    int q = 0;\n    for (; q + 4 <= splits; q += 4) {\n      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);\n      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);\n      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);\n      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);\n      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;\n      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;\n    }\n    for (; q < splits; ++q) {\n      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);\n      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;\n    }\n    const int t0 = 8 * j + 2 * t4;\n    if (t0 < Mz) {\n      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);\n      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);\n    }\n    if (t0 + 1 < Mz) {\n      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);\n      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);\n    }\n  }\n}\n\ntemplate <int NWG, int TOK, int STAGES, bool HLW, typename OutT>\nstatic void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,\n                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,\n                        int M, int N, int K, int splits) {\n  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;\n  const int nz = (M + TOK - 1) / TOK;   // token blocks (same weight stream: concurrent CTAs share it in L2)\n  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;\n  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;\n  int dev = 0;\n  cudaGetDevice(&dev);\n  static bool attr_done = false;\n  if (!attr_done) {\n    int optin = 0;\n    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n    attr_done = true;\n  }\n  int major = 0;\n  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);\n  CUtensorMap mB, mA;\n  memset(&mB, 0, sizeof(mB));\n  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);\n  mA = mB;\n  if (HLW && major >= 9) mA = make_map_2d(Wst.data_ptr(), (uint64_t)Wst.size(0), (uint64_t)Wst.size(1), 64);   // [hi | lo]\n  dim3 grid(N / (NWG * 64), splits, nz);\n  int nsm = 0, per_sm = 0;\n  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);\n  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);\n  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;\n  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(\n      mB, mA, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,\n          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {\n  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;\n  @@WIDE_DISPATCH@@\n  TORCH_CHECK(false, "wide: no config");\n}\n'

    def wgmma_ss_defs(bns):
        out = []
        for bn in bns:
            nacc = bn // 2
            regs = ', '.join((f'%{i}' for i in range(nacc)))
            cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
            a, b, p = (nacc, nacc + 1, nacc + 2)
            out.append(f'\n    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\n    wgmma_ss(float* d, uint64_t da, uint64_t db) {{\n      asm volatile("{{\\n"\n          ".reg .pred p;\\n"\n          "setp.ne.b32 p, %{p}, 0;\\n"\n          "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n          "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"\n          "}}\\n"\n          : {cons}\n          : "l"(da), "l"(db), "r"(1));\n    }}')
        return '\n'.join(out)
    CPP_SRC = '\nvoid skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n                torch::Tensor ptab, int64_t pmax, int64_t base4,\n                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,\n                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);\nvoid gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);\nvoid wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,\n          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);\nvoid gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n        int64_t cl, int64_t nstage);\nvoid sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);\nvoid rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);\nvoid sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);\nvoid cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);\nvoid gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n         int64_t cl, int64_t nstage);\nvoid rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);\n\nvoid rkz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc, int64_t dly);'
    WEIGHT_ROWS = {'qkv_gate': 2304, 'o': 8192, 'pooler': 4096, 'unpooler': 8192, 'router': 256}
    COMPRESSED_LAYERS = {'qkv_gate', 'o', 'pooler', 'unpooler'}
    UNPOOLER_SLICE_ROWS = 1024
    _ext = None
    TMA_CONFIGS = {('pooler', 0): (1, 2, 8, 4), ('pooler', 1): (2, 4, 4, 4), ('pooler', 2): (4, 8, 2, 4), ('pooler', 4): (8, 16, 1, 4), ('unpooler', 0): (2, 1, 8, 4), ('unpooler', 1): (2, 1, 8, 4), ('unpooler', 2): (2, 8, 2, 4), ('unpooler', 4): (4, 16, 1, 4), ('qkv_gate', 0): (8, 9, 2, 4), ('qkv_gate', 1): (8, 9, 2, 4), ('qkv_gate', 2): (8, 9, 2, 4), ('qkv_gate', 4): (8, 9, 1, 8), ('o', 0): (1, 4, 4, 4), ('o', 1): (1, 4, 4, 4), ('o', 2): (1, 4, 4, 4), ('o', 4): (1, 4, 4, 4), ('router', 0): (8, 1, 8, 4), ('router', 1): (8, 1, 8, 4), ('router', 2): (8, 1, 8, 4), ('router', 4): (8, 1, 8, 4)}
    USE_WGM = True
    WGM_SM80_TEST = False

    def _tma_nstage(nw, comp, sm90, ks, hl=False):
        chunk = ks // 4 * 1536 if comp else ks * 512 * (2 if hl else 1)
        budget = SM90_SMEM_BUDGET_BYTES if sm90 else SM80_SMEM_BUDGET_BYTES
        return max(TMA_MIN_STAGES, min(TMA_MAX_STAGES, budget // (nw * chunk)))
    TMA_ALT = {('pooler', 8): (8, 16, 1, 4), ('pooler', 16): (8, 16, 1, 4), ('unpooler', 1): (8, 4, 1, 4), ('unpooler', 8): (8, 4, 1, 4), ('unpooler', 16): (4, 16, 1, 4), ('o', 16): (4, 16, 1, 4), ('o', 32): (4, 16, 1, 4)}

    def _tma_cfg_items():
        items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(TMA_CONFIGS.items())]
        items += [(('alt', layer, m), cfg) for (layer, m), cfg in sorted(TMA_ALT.items())]
        return items

    def _tma_srcs(sm90):
        lines = {}
        for key, (splits, rg, wsn, ks) in _tma_cfg_items():
            if key[0] == 'alt':
                layer, mtk = (key[1], _mt_key(key[2]))
            else:
                layer, mtk = key
            mt = max(mtk, 1)
            f32 = layer == 'router'
            ot = 'float' if f32 else '__nv_bfloat16'
            comp = 0 if f32 else 1
            hl = f32
            ns = _tma_nstage(rg * wsn, comp, sm90, ks, hl)
            if f32 and mt >= 4:
                ns = min(ns, 3)
            n_cfg = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and mtk <= 1 else WEIGHT_ROWS[layer]
            wgm = bool((sm90 or WGM_SM80_TEST) and comp and USE_WGM and (rg % 4 == 0) and (mtk >= 2))
            line = f'if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) {{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}'
            lines.setdefault(line, []).append(key)
        return TMA_SRC.replace('@@TMA_DISPATCH@@', '\n  '.join(lines)).replace('@@TMA_NAME@@', 'skinny_tma_a')
    GEMM_CONFIGS = {('pooler', 64): (2, 4, 8), ('unpooler', 64): (2, 2, 8), ('qkv_gate', 64): (2, 7, 8), ('o', 64): (2, 2, 8), ('router', 64): (2, 32, 8), ('pooler', 128): (2, 4, 6), ('unpooler', 128): (2, 2, 6), ('qkv_gate', 128): (2, 7, 6), ('o', 128): (2, 2, 6), ('router', 128): (2, 32, 6), ('pooler', 256): (2, 4, 4), ('unpooler', 256): (2, 2, 4), ('qkv_gate', 256): (2, 7, 4), ('o', 256): (2, 2, 4), ('router', 256): (2, 32, 4)}

    def _gemm_src(sm90):
        lines = []
        for (layer, bn), (nwg, splits, stages) in sorted(GEMM_CONFIGS.items()):
            f32 = layer == 'router'
            ot = 'float' if f32 else '__nv_bfloat16'
            for a_s in (0, 1) if not f32 and 0 else (0,):
                lines.append(f'if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) {{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}')
        bns = sorted({bn for _, bn in GEMM_CONFIGS})
        return GEMM_SRC.replace('@@WGMMA_SS_DEFS@@', wgmma_ss_defs(bns)).replace('@@GEMM_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
    GQ_SRC = '\n// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma\n// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B\n// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share\n// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their\n// accumulators to rank 0 by st.async (completing rank 0\'s barrier transaction count); rank 0 adds and stores BF16.\ntemplate <int BN, int NWG, int NSTAGE, int CL>\n__global__ void __launch_bounds__(NWG * 128 + 32, 1)\ngq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n          __nv_bfloat16* __restrict__ out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;\n  constexpr int B_BYTES = BN * 128;\n  constexpr int ST = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * ST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;\n  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n  const int U = K >> 6;\n  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;\n  const int nkb = u1 - u0;\n  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)\n\n  if (tid == 0) {\n    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    mbar_init(qbar, 1);\n    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer\'s half of our rows\n    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release\n    // issued after a copy is in flight waits for it, and the stages only need this CTA\'s barriers)\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < NSTAGE && i < nkb; ++i) {\n      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);\n      const int kg = (u0 + i) * 64;\n      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);\n      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);\n    }\n  }\n  __syncthreads();\n  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores\n  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n\n  if (warp == NWG * 4) {\n    if (lane == 0) {\n      for (int i = NSTAGE; i < nkb; ++i) {\n        const int slot = i % NSTAGE;\n        if (i >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait\n        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);\n        const int kg = (u0 + i) * 64;\n        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n\n  const int wg = warp >> 2, t = tid & 127;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % NSTAGE;\n    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);\n    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    wg_wait<1>();   // the previous stage\'s group is done: hand its slot back\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  if constexpr (CL <= 2) {\n    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums\n    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory\n    // staging tile [wg][token][rows] so that each token\'s rows are written as contiguous 16-byte chunks.\n    constexpr int RS = NACC + 4;\n    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup\n    const int q = warp & 3;\n    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup\n    const bool keep = CL == 1 || (q >> 1) == crank;\n    if (CL == 2 && !keep) {\n      const int ql = q & 1;\n      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);\n      uint32_t rr, qb;\n      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer\'s qbar is initialized\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));\n#pragma unroll\n      for (int i = 0; i < NACC; i += 4)\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"\n                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),\n                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");\n      return;\n    }\n    if constexpr (CL == 2) {\n      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n      mbar_wait_cluster(qbar, 0);\n      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;\n#pragma unroll\n      for (int i = 0; i < NACC; i += 4) {\n        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);\n        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;\n      }\n    }\n    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup\'s ring reads are over: wg_wait<0> above;\n    // the TMA writes all landed before the last full-barrier wait)\n    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));\n    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);\n    {\n      const int g = lane >> 2, t4 = lane & 3;\n      const int rk = (q - keep_lo) * 16;   // this warp\'s first kept row\n#pragma unroll\n      for (int j = 0; j < BN / 8; ++j) {\n        const int t0 = 8 * j + 2 * t4;\n        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;\n        s0[0] = __float2bfloat16_rn(acc[4 * j]);\n        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);\n        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);\n        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);\n      }\n    }\n    named_bar(2, NWG * (CL == 2 ? 64 : 128));\n    {\n      constexpr int CH = KR / 8;               // 16-byte chunks per token row\n      const int nkt = NWG * (CL == 2 ? 64 : 128);\n      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);\n      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {\n        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);\n        if (tt < M) {\n          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);\n          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;\n        }\n      }\n    }\n    return;\n  }\n}\n\ntemplate <int BN, int NWG, int NSTAGE, int CL>\nstatic void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int ST = BM * 128 + BN * 128;\n  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +\n                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);\n  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    attr_done = true;\n  }\n  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));\n  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  if constexpr (CL > 1) {\n    cudaLaunchConfig_t lc = {};\n    lc.gridDim = dim3(N / BM * CL);\n    lc.blockDim = dim3(NWG * 128 + 32);\n    lc.dynamicSmemBytes = smem;\n    lc.stream = at::cuda::getCurrentCUDAStream();\n    cudaLaunchAttribute at_[1];\n    at_[0].id = cudaLaunchAttributeClusterDimension;\n    at_[0].val.clusterDim.x = CL;\n    at_[0].val.clusterDim.y = 1;\n    at_[0].val.clusterDim.z = 1;\n    lc.attrs = at_;\n    lc.numAttrs = 1;\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));\n  } else {\n  }\n}\n\nvoid gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n        int64_t cl, int64_t nstage) {\n  @@GQ_DISPATCH@@\n  TORCH_CHECK(false, "gq: no config");\n}\n'
    GQ_CONFIGS = {('pooler', 64): (1, 2, 10), ('pooler', 128): (1, 2, 8)}
    USE_GQ = True
    GQX_SRC = '\n// ============================================================================ gqx (m 33..256): BF16 weights, big tiles\n// CTA = BM = 64 NWG weight rows x BN tokens over 1/CL of K; a cluster of CL CTAs covers all of K for one row block.\n// Ring of TMA\'d W [BM x 64] and x [BN x 64] tiles (128B swizzle) fed by a producer warp; warpgroup w runs SS-wgmma\n// m64nBN on rows [64w, 64w + 64). Reduction: after every rank\'s main loop (cluster barrier: every ring is free), each\n// rank owns BN/CL tokens; every thread st.async\'s the other ranks\' token blocks of its accumulator fragment into the\n\ntemplate <int BN, int NWG, int NSTAGE, int CL>\n__global__ void __launch_bounds__(NWG * 128 + 32, 1)\ngqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n           __nv_bfloat16* __restrict__ out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;\n  constexpr int B_BYTES = BN * 128;\n  constexpr int ST = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  constexpr int NTH = NWG * 128;\n  constexpr int NB = BN / 8;                 // 8-token blocks of the tile; rank r owns blocks [r NB / CL, (r+1) NB / CL)\n  constexpr int JM = (NB + CL - 1) / CL;     // most blocks a rank owns\n  static_assert(CL <= NB, "gqx: every rank owns at least one token block");\n  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * ST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;\n  // CL > 1: this rank\'s accumulator fragments [NB][NTH] float4, outside the ring (written right after the main loop)\n  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);\n  float* recv = reinterpret_cast<float*>(gbase);   // [CL][NTH][4 JM] (the ring, once every rank is done with it)\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  uint32_t crank = 0;\n  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));\n  const int rb = blockIdx.x / CL;\n  const int U = K >> 6;\n  const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;\n  const int nkb = u1 - u0;\n  const int xrows = min(M, BN);\n\n  if (tid == 0) {\n    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    mbar_init(rbar, 1);\n\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < NSTAGE && i < nkb; ++i) {\n      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);\n      const int kg = (u0 + i) * 64;\n      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);\n      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);\n    }\n  }\n  __syncthreads();\n\n  if (warp == NWG * 4) {   // producer: refills; then joins the cluster barrier\n    if (lane == 0) {\n      for (int i = NSTAGE; i < nkb; ++i) {\n        const int slot = i % NSTAGE;\n        mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait: a sleeping producer refills late\n        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);\n        const int kg = (u0 + i) * 64;\n        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) {   // the consumers\' two cluster barriers (fragments written, reads done)\n      asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n      asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    }\n    return;\n  }\n\n  const int wg = warp >> 2, t = tid & 127;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);\n    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    wg_wait<1>();\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  const int g = lane >> 2, t4 = lane & 3;\n  if constexpr (CL > 1) {\n    // 1) fragments out right away (own area: no need to wait for the other ranks\' main loops), 2) one cluster\n    \n    // in its own (free) ring and 4) writes each token\'s 64 rows as 128 contiguous bytes; 5) exit barrier\n#pragma unroll\n    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);\n    asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);\n    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);   // [owned tokens][BM rows]\n    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;\n    const int rl = wg * 64 + (warp & 3) * 16 + g;   // this thread\'s first row within the tile\n#pragma unroll\n    for (int r = 0; r < CL; ++r) {\n      if (r != (int)crank) continue;\n#pragma unroll\n      for (int j = 0; j < NB; ++j) {\n        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;\n        float4 pv[CL];\n#pragma unroll\n        for (int r2 = 0; r2 < CL; ++r2) {\n          if (r2 == r) continue;\n          uint32_t ra;\n          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));\n          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"\n                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");\n        }\n        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];\n#pragma unroll\n        for (int r2 = 0; r2 < CL; ++r2) {\n          if (r2 == r) continue;\n          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;\n        }\n        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;   // token within the owned slice\n        stg[tl * BM + rl] = __float2bfloat16_rn(v0);\n        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);\n        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);\n        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);\n      }\n    }\n    named_bar(1, NTH);\n    {\n      constexpr int CH = BM / 8;                 // 16-byte chunks per token row\n      const int nt = 8 * (jhi - jlo);\n      for (int idx = tid; idx < nt * CH; idx += NTH) {\n        const int tt = idx / CH, c = idx - tt * CH;\n        const int tok = 8 * jlo + tt;\n        if (tok < M)\n          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =\n              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);\n      }\n    }\n    // nobody leaves while another rank may still read its fragments\n    asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n  } else {\n  }\n}\n\ntemplate <int BN, int NWG, int NSTAGE, int CL>\nstatic void launch_gqx(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int ST = BM * 128 + BN * 128;\n  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 + (CL > 1 ? (size_t)(BN / 8) * NWG * 128 * 16 : 0);\n  auto kern = gqx_kernel<BN, NWG, NSTAGE, CL>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n    attr_done = true;\n  }\n  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));\n  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  cudaLaunchConfig_t lc = {};\n  lc.gridDim = dim3(N / BM * CL);\n  lc.blockDim = dim3(NWG * 128 + 32);\n  lc.dynamicSmemBytes = smem;\n  lc.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute at_[1];\n  at_[0].id = cudaLaunchAttributeClusterDimension;\n  at_[0].val.clusterDim.x = CL;\n  at_[0].val.clusterDim.y = 1;\n  at_[0].val.clusterDim.z = 1;\n  lc.attrs = at_;\n  lc.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));\n}\n\nvoid gqx(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n         int64_t cl, int64_t nstage) {\n  @@GQX_DISPATCH@@\n  TORCH_CHECK(false, "gqx: no config");\n}\n'
    GQX_CONFIGS = {('qkv_gate', 128): (1, 3, 8)}
    USE_GQX = True
    TORCHT_LAYERS = ('unpooler', 'o')

    def _gqx_src(sm90):
        lines = []
        for (layer, bn), (nwg, cl, ns) in sorted(GQX_CONFIGS.items()):
            lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gqx<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
        return GQX_SRC.replace('@@GQX_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

    def _gqx_bn(m):
        return 128 if m <= 128 else 256

    def _run_gq_family(x, layer, m, n, k, state, configs, bn_of_m, method):
        bn = bn_of_m(m)
        nwg, cl, ns = configs[layer, bn]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        getattr(_get_ext(), method)(state['raw'][layer], x, out, m, n, k, bn, nwg, cl, ns)
        return out

    def _run_gqx(x, layer, m, n, k, state):
        return _run_gq_family(x, layer, m, n, k, state, GQX_CONFIGS, _gqx_bn, 'gqx')
    RGEMV_SRC = '\n// ============================================================================ router GEMV (m = 1): FP32 weights\n// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every\n// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).\ntemplate <int ROWS, int MMAX>\n__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,\n                                                    float* __restrict__ out, int M, int N) {\n  constexpr int K = 8192;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  float4 w[ROWS][8];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);\n      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);\n    }\n  float acc[ROWS][MMAX];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;\n#pragma unroll\n  for (int t = 0; t < MMAX; ++t) {\n    if (t >= M) break;\n    uint4 xv[4];\n#pragma unroll\n    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);\n      float xf[8];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }\n#pragma unroll\n      for (int r = 0; r < ROWS; ++r) {\n        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];\n        float v = acc[r][t];\n        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);\n        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);\n        acc[r][t] = v;\n      }\n    }\n  }\n  __shared__ float red[ROWS][MMAX][8];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int t = 0; t < MMAX; ++t) {\n      float v = acc[r][t];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][t][warp] = v;\n    }\n  __syncthreads();\n  if (tid < ROWS * MMAX) {\n    const int r = tid / MMAX, t = tid % MMAX;\n    if (t < M) {\n      float v = 0.f;\n#pragma unroll\n      for (int q = 0; q < 8; ++q) v += red[r][t][q];\n      out[(size_t)t * N + r0 + r] = v;\n    }\n  }\n}\n\n\n// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV\n// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of\n// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are\n// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).\n// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    __nv_bfloat16* __restrict__ out, uint32_t base4) {\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH");\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  __shared__ float red[ROWS][NWARP + 1];\n  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row\n    const int2* tb = etab + (size_t)blockIdx.x * pmax;\n    int2 mine = make_int2(0, 0);\n    if (lane < pmax) mine = __ldg(&tb[lane]);\n    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);\n    float ec[ROWS];\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;\n    for (int i0 = 0; i0 <= cnt; i0 += 32) {\n      const int i = i0 + lane;\n      int2 en = mine;\n      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);\n      if (i >= 1 && i <= cnt) {\n        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);\n        const int rl = en.x >> 16;\n#pragma unroll\n        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      float v = ec[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][NWARP] = v;\n    }\n    __syncthreads();\n    return;\n  }\n  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;\n      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));\n      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));\n    }\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;\n    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));\n    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));\n  }\n  float acc[ROWS];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    float xf[16];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};\n      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};\n      float v = acc[r];\n#pragma unroll\n      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]\n        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3\n        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7\n        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];\n        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);\n        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);\n        const float* xg = xf + 8 * g;\n        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);\n        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);\n        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);\n        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);\n      }\n      acc[r] = v;\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v = acc[r];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,\n           int64_t rows, int64_t nth) {\n  const int N = out.size(1), K = L.size(1);\n  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");\n  auto st = at::cuda::getCurrentCUDAStream();\n  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();\n  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());\n  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  const uint32_t b4 = (uint32_t)base4;\n  const int pm = (int)pmax;\n  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns\n// k = 8i (one 16 B load per row and one of x), fixed-order reductions.\ntemplate <int ROWS, int NTH, int K>\n__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,\n                                                    __nv_bfloat16* __restrict__ out) {\n  constexpr int PER = K / NTH / 8;\n  constexpr int NWARP = NTH / 32;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  uint4 w[ROWS][PER], xv[PER];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));\n#pragma unroll\n  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));\n  float acc[ROWS];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);\n    float xf[8];\n#pragma unroll\n    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);\n      float v = acc[r];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }\n      acc[r] = v;\n    }\n  }\n  __shared__ float red[ROWS][NWARP];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v = acc[r];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q < NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {\n  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");\n  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {\n  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");\n  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(\n      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,\n      (int)W.size(0));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'

    def _gq_src(sm90):
        lines = []
        for (layer, bn), (nwg, cl, ns) in sorted(GQ_CONFIGS.items()):
            lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
        return GQ_SRC.replace('@@GQ_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

    def _gq_bn(m):
        return 64 if m <= 64 else 128 if m <= 128 else 256

    def _run_gq(x, layer, m, n, k, state):
        return _run_gq_family(x, layer, m, n, k, state, GQ_CONFIGS, _gq_bn, 'gq')
    WIDE_CONFIGS = {('pooler', 64, 1): (1, 2, 8), ('unpooler', 64, 1): (1, 1, 8), ('qkv_gate', 64, 1): (1, 3, 8), ('o', 64, 1): (1, 1, 8), ('pooler', 128, 1): (1, 2, 7), ('unpooler', 128, 1): (1, 1, 7), ('qkv_gate', 128, 1): (1, 3, 7), ('o', 128, 1): (1, 1, 7), ('pooler', 128, 2): (2, 1, 5), ('unpooler', 128, 2): (4, 1, 4), ('qkv_gate', 128, 2): (1, 1, 7), ('o', 128, 2): (4, 1, 4), ('router', 64, 1): (1, 32, 4), ('router', 128, 1): (1, 32, 4), ('router', 128, 2): (1, 16, 4)}

    def _wide_key(m):
        return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)

    def _wide_src(sm90):
        lines = []
        for (layer, tok, nz), (nwg, splits, stages) in sorted(WIDE_CONFIGS.items()):
            hl = layer == 'router'
            ot = 'float' if hl else '__nv_bfloat16'
            lines.append(f'if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) {{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, M, N, K, splits); return; }}')
        return WIDE_SRC.replace('@@WIDE_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
    RK_SRC = '\n// ============================================================================ rk: router GEMM, m 33..256 (sm_90)\n// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).\n// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)\n// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.\n// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).\n// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is\n// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is\n// cleared inside the kernel: every CTA\'s helper warp reads the grid counter of this grid size (generation =\n// value / grid: earlier launches\' counts are complete and this CTA has not counted yet), clears its slice of out,\n// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers\'\n// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.\n#define RK_QS 6\n__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024\n  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }\n__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\n__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n.reg .pred P1;\\nRKW_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@!P1 bra RKW_%=;\\n}\\n" :: "r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\n__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\\n"\n               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])\n               : "l"(da), "l"(db));\n}\n\n__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {\n  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;\n  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;\n  extern __shared__ __align__(1024) unsigned char rk_smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;\n  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;\n  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }\n    rk_mbar_init(zbar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == 5) {   // helper: clear this CTA\'s slice of out, count it, wait for every slice, release the adds\n    int target = 0;\n    if (lane == 0) {\n      int v;\n      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;\n    }\n    const int n4 = M * 64;   // float4s in out\n    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;\n    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);\n    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n    __syncwarp();\n    if (lane == 0) {\n      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      unsigned long long t0, t1;\n      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n      for (;;) {\n        int v;\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n        if (v - target >= 0) break;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));\n        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node\n        __nanosleep(128);\n      }\n      rk_mbar_arrive(zbar);\n    }\n    return;\n  }\n  if (warp == 4) {   // producer\n    if (lane == 0) {\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % QS;\n        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);\n        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;\n        rk_mbar_expect(fb, ST);\n        const int kb = kb0 + i;\n        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);\n        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);\n        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);\n      }\n    }\n    return;\n  }\n  // consumer warpgroup\n  float d[NJ][8];\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;\n  for (int i = 0; i < nk; ++i) {\n    const int s = i % QS;\n    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    const uint32_t a = sbase + s * ST, b = a + W_BYTES;\n#pragma unroll\n    for (int k16 = 0; k16 < 4; ++k16) {\n      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));\n      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1\'s wgmmas are done\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");\n  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds\n  constexpr int TP = 68;\n  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));\n  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int cl = j * 16 + h * 8 + (tid & 3) * 2;\n      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];\n      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];\n    }\n  asm volatile("bar.sync 1, 128;" ::: "memory");\n  rk_mbar_wait(zbar, 0);   // every CTA\'s slice of out is clear (acquired by the helper warp)\n  for (int idx = tid; idx < BN * 16; idx += 128) {\n    const int tk = idx >> 4, qd = idx & 15;\n    const int c = tt * BN + tk;\n    if (c < M) {\n      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);\n      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"\n                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n  }\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult qr; void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);\n    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\nstatic CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};\n  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);\n  return m;\n}\nvoid rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {\n  const int M = x.size(0);\n  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");\n  const int ntt = (M + 63) / 64;\n  const int grid = 4 * ntt * (int)S;\n  static int nsm = 0;\n  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }\n  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");\n  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);\n  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;\n  static bool attr = false;\n  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }\n  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);\n  C10_CUDA_CHECK(cudaGetLastError());\n}\n' + '\n// ============================================================================ rkz: router GEMM, m 33..256 (sm_90)\n// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T, FP32 accumulation, on a stage-major copy of the\n// BF16 hi + lo pair: Wp = [4 row tiles][128 k-blocks][hi 64 x 64 | lo 64 x 64], each 16 KB block stored in the\n// 128B-swizzled order the SS-wgmma descriptor reads (16 B chunk c of row r at chunk c ^ (r % 8)), so one bulk copy\n// lands a block as a tensor copy would. x arrives by TMA (64 x 64 boxes, 128B swizzle).\n// CTA = 64 W rows x 64 tokens over a contiguous 1/S of the 128 k-blocks (grid 4 x ntt x S <= SM count, one CTA per SM).\n// NW consumer warpgroups take the CTA\'s k-blocks round robin into their own FP32 accumulators (hi, then lo, into the\n// same accumulators), summed in shared memory at the end; one producer lane streams W + x through a QS-slot ring, the\n// first slot issued before the CTA barrier; one helper warp clears this CTA\'s slice of out and waits until every CTA has\n// cleared its slice (rk\'s counter protocol), and the partial tile is then added with 16 B FP32 reds (order-dependent\n// FP32 sums, run-to-run differences ~1e-7 relative). With ZX, four extra CTAs on otherwise idle SMs clear `out` and count\n// with a release; the work CTAs only count (relaxed: they publish nothing) and acquire the count before their adds, so no\n// release fence runs on an SM that is streaming operands (a gpu-scope release there stalls the SM\'s own loads).\n__device__ __forceinline__ void rkz_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\ntemplate <int QS, int NW, int ZX>\n__global__ void __launch_bounds__(NW * 128 + 64, 1) rkz_kernel(const __grid_constant__ CUtensorMap mapX, const unsigned char* __restrict__ Wp,\n                                                               float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt, int dly, int xrows) {\n  constexpr int BM = 64, NJ = 4, WB = 2 * BM * 128, ST = WB + 64 * 128, NCT = NW * 128;\n  extern __shared__ __align__(1024) unsigned char rkz_smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rkz_smem);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;\n  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;\n  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const unsigned char* wsrc = Wp + ((size_t)(rt * 128 + kb0) << 14);\n  if constexpr (ZX) {\n    const int nwk = (int)gridDim.x - 4;\n    if ((int)blockIdx.x >= nwk) {   // clearing CTA\n      const int n4 = M * 64, per = (n4 + 3) / 4, z0 = ((int)blockIdx.x - nwk) * per, z1 = min(n4, z0 + per);\n      for (int i = z0 + tid; i < z1; i += (int)blockDim.x) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n      __syncthreads();\n      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      return;\n    }\n  }\n  if (tid == NCT) {   // producer lane: barriers and the first slot, before the CTA barrier\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }\n    rk_mbar_init(zbar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (nk > 0) {\n      rk_mbar_expect(fullb, WB + xrows * 128);\n      rkz_bulk(sbase, wsrc, WB, fullb);\n      rk_tma2d(sbase + WB, &mapX, fullb, kb0 * 64, tt * 64);\n    }\n  }\n  __syncthreads();\n  if (warp == NW * 4 + 1) {   // helper: clear this CTA\'s slice of out, count it, wait for every slice, release the adds\n    int target = 0;\n    if (lane == 0) {\n      int v;\n      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;\n    }\n    const int n4 = M * 64;\n    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;\n    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);\n    if constexpr (!ZX) { for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f); }\n    __syncwarp();\n    if (lane == 0) {\n      if constexpr (ZX) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      else asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      unsigned long long t0, t1;\n      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n      for (;;) {\n        int v;\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n        if (v - target >= 0) break;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));\n        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node\n        __nanosleep(128);\n      }\n      rk_mbar_arrive(zbar);\n    }\n    return;\n  }\n  if (warp == NW * 4) {   // producer: the rest of the ring (after dly ns, so that the first slot lands first)\n    if (lane == 0) {\n      if (dly > 0) {\n        unsigned long long t0, t1;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n        do { __nanosleep(32); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < (unsigned long long)dly);\n      }\n      for (int i = 1; i < nk; ++i) {\n        const int s = i % QS;\n        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);\n        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;\n        rk_mbar_expect(fb, WB + xrows * 128);\n        rkz_bulk(st, wsrc + ((size_t)i << 14), WB, fb);\n        rk_tma2d(st + WB, &mapX, fb, (kb0 + i) * 64, tt * 64);\n      }\n    }\n    return;\n  }\n  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), ltid = tid & 127;   // uniform: descriptors stay in uniform registers\n  float d[NJ][8];\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;\n  int prev = -1;\n  for (int i = wg; i < nk; i += NW) {\n    const int s = i % QS;\n    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    const uint32_t a = sbase + s * ST, b = a + WB;\n#pragma unroll\n    for (int k16 = 0; k16 < 4; ++k16) {\n      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));\n      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n    if (prev >= 0 && ltid == 0) rk_mbar_arrive(emptyb + 8 * (prev % QS));   // that slot\'s wgmmas are done\n    prev = i;\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");\n  asm volatile("bar.sync 1, %0;" :: "r"(NCT) : "memory");   // every warpgroup is done reading the ring\n  // partial tiles -> shared memory [token][row], one per warpgroup, then summed and added with 16 B reds\n  constexpr int TP = 68;\n  float* T0 = reinterpret_cast<float*>(rkz_smem + (sbase - sraw));\n  float* T = T0 + wg * 64 * TP;\n  const int rl = (ltid >> 5) * 16 + ((ltid & 31) >> 2);\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int cl = j * 16 + h * 8 + (ltid & 3) * 2;\n      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];\n      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];\n    }\n  asm volatile("bar.sync 2, %0;" :: "r"(NCT) : "memory");\n  rk_mbar_wait(zbar, 0);   // every CTA\'s slice of out is clear (acquired by the helper warp)\n  for (int idx = tid; idx < 64 * 16; idx += NCT) {\n    const int tk = idx >> 4, qd = idx & 15;\n    const int c = tt * 64 + tk;\n    if (c < M) {\n      float4 v = *reinterpret_cast<const float4*>(T0 + tk * TP + qd * 4);\n#pragma unroll\n      for (int g = 1; g < NW; ++g) {\n        const float4 w = *reinterpret_cast<const float4*>(T0 + g * 64 * TP + tk * TP + qd * 4);\n        v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;\n      }\n      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"\n                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n  }\n}\ntemplate <int QS, int NW, int ZX>\nstatic void rkz_launch(const CUtensorMap& mx, const unsigned char* wp, float* out, int M, int S, int ntt, int* zc, int grid, int dly, int xrows, cudaStream_t st) {\n  constexpr int ST = 2 * 64 * 128 + 64 * 128;\n  const int smem = 1024 + QS * ST + 8 * (2 * QS + 1) + 64;\n  static bool attr = false;   // one per instance\n  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rkz_kernel<QS, NW, ZX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }\n  rkz_kernel<QS, NW, ZX><<<grid + (ZX ? 4 : 0), NW * 128 + 64, smem, st>>>(mx, wp, out, M, S, ntt, zc, dly, xrows);\n}\nvoid rkz(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc, int64_t dly) {\n  const int M = x.size(0);\n  TORCH_CHECK(Wp.numel() == 256 * 8192 * 2 && x.size(1) == 8192 && M >= 1 && M <= 256 && zc.numel() >= 256, "rkz: shape");\n  const int ntt = (M + 63) / 64;\n  const int grid = 4 * ntt * (int)S;\n  static int nsm = 0;\n  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }\n  TORCH_CHECK(S >= 1 && S <= 128 && grid <= nsm, "rkz: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");\n  const int xrows = M >= 64 ? 64 : ((M + 7) / 8) * 8;   // a box of the tokens present: rows past it are never read into the kept outputs\n  CUtensorMap mx;\n  {\n    cuuint64_t dims[2] = {8192, (cuuint64_t)M}; cuuint64_t strides[1] = {8192 * 2};\n    cuuint32_t box[2] = {64, (cuuint32_t)xrows}; cuuint32_t estr[2] = {1, 1};\n    CUresult r = rk_encode()(&mx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,\n                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n    TORCH_CHECK(r == CUDA_SUCCESS, "rkz: cuTensorMapEncodeTiled failed: ", (int)r);\n  }\n  const bool zx = ntt <= 2 && grid + 4 <= nsm;   // clearing CTAs on the idle SMs (not above M 128: no gain there)\n  int* z = zc.data_ptr<int>() + ((grid + (zx ? 4 : 0)) % 256);   // one generation counter per launched grid size\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  const unsigned char* wp = (const unsigned char*)Wp.data_ptr();\n  if (ntt >= 3) rkz_launch<8, 2, 0>(mx, wp, out.data_ptr<float>(), M, (int)S, ntt, z, grid, (int)dly, xrows, st);\n  else if (zx) rkz_launch<6, 1, 1>(mx, wp, out.data_ptr<float>(), M, (int)S, ntt, z, grid, (int)dly, xrows, st);\n  else rkz_launch<6, 1, 0>(mx, wp, out.data_ptr<float>(), M, (int)S, ntt, z, grid, (int)dly, xrows, st);\n  C10_CUDA_CHECK(cudaGetLastError());\n}\n'

    def _rk_src(sm90):
        if sm90:
            return RK_SRC

    def _get_ext():
        nonlocal _ext
        if _ext is None:
            major, minor = torch.cuda.get_device_capability()
            sm90 = major >= 9
            arch = f'{major}{minor}a' if sm90 else f'{major}{minor}'
            skinny = CUDA_SRC.replace('@@MBAR@@', MBAR_HELPERS).replace('@@BODY@@', WG_HELPERS if sm90 else '')
            rs_defs = wgmma_rs_defs([8, 16, 32, 64, 128]) if sm90 else ''
            cuda_src = skinny + rs_defs + _tma_srcs(sm90) + MAP_SRC + _gemm_src(sm90) + _wide_src(sm90) + _sk2_src(sm90) + _gq_src(sm90) + _gqx_src(sm90) + RGEMV_SRC + _rk_src(sm90)
            _ext = _prep_inline(name=f'okc_bf16proj_sk2s_{arch}', cpp_sources='#include <torch/extension.h>\n' + CPP_SRC, cuda_sources=cuda_src, functions=['skinny_tma_a', 'gemm90', 'wide', 'sk2', 'gq', 'gqx', 'rgemv', 'sgemv', 'cgemv', 'rk', 'rkz'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}'], no_implicit_headers=True, verbose=False)
        return _ext
    CUTLASS_LAYERS = set()
    CUTLASS_BUILD_TIMEOUT = 170
    CUTLASS_SRC = '\n/***************************************************************************************************\n * The GEMM below instantiates NVIDIA CUTLASS 3.x/4.x templates (header-only, compiled from the CUTLASS headers that\n * ship in this image\'s FlashInfer package; nothing prebuilt is linked). Its type composition follows CUTLASS\'s Hopper\n * GEMM examples (examples/48_hopper_warp_specialized_gemm, 49_hopper_gemm_with_collective_builder), so it carries\n * CUTLASS\'s license notice:\n *\n * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n * SPDX-License-Identifier: BSD-3-Clause\n *\n * Redistribution and use in source and binary forms, with or without\n * modification, are permitted provided that the following conditions are met:\n *\n * 1. Redistributions of source code must retain the above copyright notice, this\n * list of conditions and the following disclaimer.\n *\n * 2. Redistributions in binary form must reproduce the above copyright notice,\n * this list of conditions and the following disclaimer in the documentation\n * and/or other materials provided with the distribution.\n *\n * 3. Neither the name of the copyright holder nor the names of its\n * contributors may be used to endorse or promote products derived from\n * this software without specific prior written permission.\n *\n * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"\n * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE\n * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE\n * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE\n * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL\n * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR\n * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER\n * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,\n * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE\n * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.\n **************************************************************************************************/\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cutlass/cutlass.h>\n#include <cute/tensor.hpp>\n#include <cutlass/gemm/device/gemm_universal_adapter.h>\n#include <cutlass/gemm/collective/collective_builder.hpp>\n#include <cutlass/epilogue/collective/collective_builder.hpp>\n#include <cutlass/gemm/kernel/gemm_universal.hpp>\n#include <cutlass/util/packed_stride.hpp>\nusing namespace cute;\nusing EA = cutlass::bfloat16_t; using LA = cutlass::layout::RowMajor;\nusing EB = cutlass::bfloat16_t; using LB = cutlass::layout::ColumnMajor;\nusing EC = cutlass::bfloat16_t; using LC = cutlass::layout::ColumnMajor;\nusing TileShape = Shape<_128, _64, _64>;\nusing ClusterShape = Shape<_1, _1, _1>;\nusing Epi = typename cutlass::epilogue::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,\n    cutlass::epilogue::collective::EpilogueTileAuto, float, float, EC, LC, 8, EC, LC, 8,\n    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;\nusing Main = typename cutlass::gemm::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,\n    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,\n    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;\nusing Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;\nusing Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out) {\n  const int M = W.size(0), K = W.size(1), N = x.size(0);\n  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));\n  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));\n  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));\n  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},\n      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},\n      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};\n  return (int64_t)Gemm::get_workspace_size(args);\n}\nvoid cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws) {\n  const int M = W.size(0), K = W.size(1), N = x.size(0);\n  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));\n  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));\n  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));\n  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},\n      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},\n      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};\n  Gemm gemm;\n  TORCH_CHECK((size_t)ws.numel() >= Gemm::get_workspace_size(args), "cut_gemm: workspace");\n  auto st = at::cuda::getCurrentCUDAStream();\n  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cut_gemm: cannot implement");\n  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "cut_gemm: init");\n  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "cut_gemm: run");\n}\n'
    _cut_ext = None
    _cut_err = None

    def _build_cutlass():
        nonlocal _cut_ext, _cut_err
        try:
            major, minor = torch.cuda.get_device_capability()
            spec = importlib.util.find_spec('flashinfer')
            if spec is None or not spec.submodule_search_locations:
                raise RuntimeError('flashinfer (CUTLASS headers) not installed')
            root = os.path.join(list(spec.submodule_search_locations)[0], 'data', 'cutlass')
            inc = [os.path.join(root, 'include'), os.path.join(root, 'tools', 'util', 'include')]
            if not all((os.path.isdir(d) for d in inc)):
                raise RuntimeError('CUTLASS headers missing under ' + root)
            _cut_ext = _prep_inline(name=f'okc_bf16proj_sk2s_cutlass_{major}{minor}a', cpp_sources='#include <torch/extension.h>\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out);\nvoid cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws);', cuda_sources=CUTLASS_SRC, functions=['cut_ws', 'cut_gemm'], extra_include_paths=inc, extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', f'-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a', '-DNDEBUG'], verbose=False)
        except Exception as e:
            _cut_ext, _cut_err = (None, f'{type(e).__name__}: {str(e)[:200]}')

    def _exponent_window(e71):
        hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
        win = torch.stack([hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)])
        base = int(win.argmax())
        return (base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1))

    def _escapes(e71, base):
        return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)

    def pack_fragments(w: torch.Tensor) -> torch.Tensor:
        n, k = w.shape
        t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
        t = t.permute(0, 3, 2, 5, 4, 1, 6)
        return t.contiguous().view(n // 16, k // 16, 32, 8)

    def pack_compressed(w: torch.Tensor):
        n, k = w.shape
        if n % 16 or k % 64:
            return None
        bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi = bits >> 8
        e71 = hi & 127
        base, o = _exponent_window(e71)
        code = hi >> 7 << 3 | o
        dec_hi = hi >> 7 << 7 | base + o
        dec = (dec_hi << 8 | bits & 255).to(torch.int16).view(torch.bfloat16)
        esc = _escapes(e71, base)
        n_esc = int(esc.sum())
        if n_esc > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        rows, cols = esc.nonzero(as_tuple=True)
        wtrue = w[rows, cols].float()
        wdec = dec[rows, cols].float()
        delta = wtrue - wdec
        if not bool((wdec + delta == wtrue).all()):
            return None
        lo_f = pack_fragments((bits & 255).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 255
        cd_f = pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 15
        nrg, S = (n // 16, k // 16)
        lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
        cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
        lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
        cw = cd_f[..., 0:4] | cd_f[..., 4:8] << 4
        cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
        packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
        order = torch.argsort(rows * k + cols)
        rows, cols, delta = (rows[order], cols[order], delta[order])
        rg_idx = rows // 16
        poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
        poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
        return {'packed': packed, 'base4': base * BASE4_REPLICATE, 'poff': poff, 'pk': cols.to(torch.int32).contiguous(), 'pr': (rows % 16).to(torch.int32).contiguous(), 'pd': delta.to(torch.float32).contiguous(), 'n_esc': n_esc}

    def build_patch_table(c, n_cfg, k, splits, rg):
        dev = c['pk'].device
        rows_cta = rg * 16
        nrb = n_cfg // rows_cta
        nunits = k // 64
        poff = c['poff'].long()
        nrg_all = poff.numel() - 1
        rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
        rows = rgi * 16 + c['pr'].long()
        cols = c['pk'].long()
        keep = rows < n_cfg
        rows, cols, delta = (rows[keep], cols[keep], c['pd'][keep])
        unit = cols // 64
        spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
        k_start = spl * nunits // splits * 64
        cta = spl * nrb + rows // rows_cta
        ncta = nrb * splits
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max().item()) + 1 if rows.numel() else 1
        pmax += pmax % 2
        order = torch.argsort(cta, stable=True)
        cta, rows, cols, delta, k_start = (cta[order], rows[order], cols[order], delta[order], k_start[order])
        start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, slot, 0] = (rows % rows_cta << 16 | cols - k_start).to(torch.int32)
        tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
        return (tab.contiguous(), pmax)

    def build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
        dev = src.device
        nw = rg * wsn
        nrb = n_cfg // 16 // rg
        ar = lambda n: torch.arange(n, device=dev)
        if wsn == 1:
            s_all = k // 16 // ks
            rb = ar(nrb).view(-1, 1, 1, 1)
            st = ar(s_all).view(1, -1, 1, 1)
            w = ar(nw).view(1, 1, -1, 1)
            rg_idx = rb * rg + w
            if comp:
                u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
                return src[rg_idx, u_idx].contiguous()
            s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
            return src[rg_idx, s_idx].contiguous()
        kc = k // splits
        ns = kc // (16 * wsn)
        nst = ns // ks
        sp = ar(splits).view(-1, 1, 1, 1, 1)
        rb = ar(nrb).view(1, -1, 1, 1, 1)
        st = ar(nst).view(1, 1, -1, 1, 1)
        w = ar(nw).view(1, 1, 1, -1, 1)
        rg_idx = rb * rg + w % rg
        if comp:
            ku = ar(ks // 4).view(1, 1, 1, 1, -1)
            u_idx = sp * (kc // 64) + w // rg * (ns // 4) + st * (ks // 4) + ku
            out = src[rg_idx, u_idx]
        else:
            j = ar(ks).view(1, 1, 1, 1, -1)
            s_idx = sp * (kc // 16) + w // rg * ns + st * ks + j
            out = src[rg_idx, s_idx]
        return out.contiguous()
    SK2_CONFIGS = [('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1), ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1), ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3), ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1), ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1), ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1), ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1)]
    SK2_PICK = {('o', 8): 'o8h_r88', ('o', 16): 'o16t_r68', ('o', 32): 'o32h_r100', ('pooler', 8): 'pooler8h_r72', ('pooler', 16): 'pooler16t_r192', ('pooler', 32): 'pooler32_r144', ('qkv_gate', 8): 'qkv8t_r144', ('qkv_gate', 16): 'qkv16t_r200', ('qkv_gate', 32): 'qkv32_r208', ('router', 8): 'router', ('router', 16): 'router', ('router', 32): 'router', ('unpooler', 8): 'slice8_r192', ('unpooler', 16): 'unpooler16t_r72', ('unpooler', 32): 'unpooler32_r144'}
    SK2_K = {'pooler': 8192, 'unpooler': 4096, 'o': 1024, 'qkv_gate': 8192, 'router': 8192}
    USE_SK2 = True
    WIDE_BF16 = False

    def _sk2_name(layer, m):
        return SK2_PICK[layer, _sk2_tokr(m)]

    def _sk2_tokr(m):
        return 8 if m <= 8 else 16 if m <= 16 else 32

    def _sk2_geom(cfg, tokr):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        hl = layer == 'router'
        tu = 2048 if hl else 768
        ups = WSK * UPW
        wby = NWR * WSK * UPW * NT * tu
        xby = ups * tokr * 128
        sst = (xby + wby + 1023) // 1024 * 1024
        nst = -(-(SK2_K[layer] // (ups * 64)) // CL)
        mt = 2 if tokr == 32 else 1
        toks = 16 * mt
        cp = R + 1
        nesc = 4 if not hl else 1
        rp = R + (40 - R % 32) % 32
        extra = 1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0) + 64 * 8 + 128
        cap_kb = SK2_DEFAULT_RING_CAP_KB
        tail = name.rsplit('_r', 1)
        if len(tail) == 2 and tail[1].isdigit():
            cap_kb = int(tail[1])
        ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
        nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
        return (hl, nstage)

    def _sk2_src(sm90):
        lines = []
        for ci, cfg in enumerate(SK2_CONFIGS):
            name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            for tokr in (8, 16, 32):
                if SK2_PICK.get((layer, tokr)) != name:
                    continue
                hl, nstage = _sk2_geom(cfg, tokr)
                mt = 2 if tokr == 32 else 1
                ot = 'float' if hl else '__nv_bfloat16'
                lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, {(1 if mt == 2 and (not hl) and (nstage >= 4) and (NT == 4) else NACC)}, {CL}, {ot}, {('true' if name in ['pooler8h_r72', 'unpooler32_r144'] and (not hl) else 'false')}, {('true' if name in ['o16t_r68', 'o32h_r100', 'pooler16t_r192', 'pooler32_r144', 'pooler8h_r72', 'qkv16t_r200', 'qkv32_r208', 'qkv8t_r144', 'unpooler32_r144'] and (not hl) else 'false')}, {('true' if name in ['o16t_r68', 'o32h_r100', 'pooler16t_r192', 'pooler32_r144', 'unpooler32_r144'] and (not hl) else 'false')}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
        return SK2_SRC.replace('@@SK2_DISPATCH@@', '\n  '.join(lines))

    def sk2_tileunits(w):
        n, k = w.shape
        t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
        return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

    def sk2_compress(w):
        n, k = w.shape
        tu = sk2_tileunits(w)
        bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi = bits >> 8
        low = bits & 255
        e71 = hi & 127
        sign = hi >> 7
        base, o = _exponent_window(e71)
        code = sign << 3 | o
        esc = _escapes(e71, base)
        if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        T, U = (n // 8, k // 64)
        c8 = code.to(torch.uint8)
        w0 = c8[..., 0:4] | c8[..., 4:8] << 4
        w1 = c8[..., 8:12] | c8[..., 12:16] << 4
        codes = torch.cat([w0, w1], dim=-1)
        packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
        idx = esc.nonzero()
        dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
        wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
        wtrue = tu[esc].float()
        delta = wtrue - wdec
        if not bool((wdec + delta == wtrue).all()):
            return None
        lane, v = (idx[:, 2], idx[:, 3])
        rows = idx[:, 0] * 8 + (lane >> 2)
        cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
        wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
        return {'packed': packed, 'base4': base * BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}
    CG_CONFIGS = {'qkv_gate': (2, 256), 'o': (2, 64), 'unpooler': (2, 128), 'pooler': (2, 512)}

    def cg_compress(w, rows_per_cta):
        n, k = w.shape
        bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi, low = (bits >> 8, bits & 255)
        e71, sign = (hi & 127, hi >> 7)
        base, o = _exponent_window(e71)
        code = (sign << 3 | o).to(torch.uint8)
        esc = _escapes(e71, base)
        if not _correction_plan_safe(bits, esc):
            return None
        if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        g = code.view(n, k // 8, 8)
        C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
        L = low.to(torch.uint8).contiguous()
        rows, cols = esc.nonzero(as_tuple=True)
        dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
        wtrue = w[rows, cols].float()
        delta = (wtrue - dec).contiguous()
        if not bool((dec + delta == wtrue).all()):
            return None
        ncta = n // rows_per_cta
        cta = rows // rows_per_cta
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max()) + 1 if rows.numel() else 1
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, pos, 0] = (rows - cta * rows_per_cta << 16 | cols).to(torch.int32)
        tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
        return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * BASE4_REPLICATE}

    def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
        dev = tub.device
        U = tub.shape[1]
        ups = WSK * UPW
        ar = lambda v: torch.arange(v, device=dev)
        s = ar(U // ups).view(-1, 1, 1, 1, 1)
        c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
        w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
        uu = ar(UPW).view(1, 1, 1, -1, 1)
        nt = ar(NT).view(1, 1, 1, 1, -1)
        tile = c * (R // 8) + w // WSK * NT + nt
        unit = s * ups + w % WSK * UPW + uu
        return tub[tile, unit].contiguous()
    SK2_BALANCE = True
    SK2_BALANCE_LAYERS = {'qkv_gate'}

    def sk2_balance_perm(w, n_rows, R):
        wl = w[:n_rows]
        bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
        e71 = bits >> 8 & 127
        base, _ = _exponent_window(e71)
        cnt = _escapes(e71, base).sum(1)
        G4 = 4
        tcnt = cnt.view(n_rows // G4, G4).sum(1)
        order = torch.argsort(tcnt, descending=True, stable=True)
        TB = R // G4
        nb = n_rows // R
        i = torch.arange(n_rows // G4, device=w.device)
        rnd, pos = (i // nb, i % nb)
        blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
        tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
        tperm[blk * TB + rnd] = order
        return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)

    def sk2_table_add_perm(tab, pmax, perm, R):
        ncta = tab.shape[0]
        pm2 = pmax + R // 2
        pm2 += pm2 % 2
        out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
        out[:, :pmax] = tab
        out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
        out[:, 0, 1] = pmax
        return (out.contiguous(), pm2)

    def sk2_table(comp, n_cfg, R):
        dev = comp['rows'].device
        rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
        keep = rows < n_cfg
        rows, cols, delta = (rows[keep], cols[keep], delta[keep])
        ncta = n_cfg // R
        cta = rows // R
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max().item()) + 1 if rows.numel() else 1
        pmax += pmax % 2
        order = torch.argsort(cta.long() * 65536 + cols.long())
        cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
        start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
        tab[cta, slot, 1] = delta.to(torch.int32)
        return (tab.contiguous(), pmax)

    def sk2_recode(packed):
        T, U = (packed.shape[0], packed.shape[1])
        code = packed[..., 512:].reshape(T, U, 32, 8).long()
        out = torch.zeros_like(code)
        for w_ in range(2):
            c_ = code[..., w_ * 4:w_ * 4 + 4]
            sa, oa = (c_ >> 3 & 1, c_ & 7)
            sb, ob = (c_ >> 7 & 1, c_ >> 4 & 7)
            out[..., w_ * 4:w_ * 4 + 4] = sa << 7 | oa | sb << 3 | torch.roll(ob, -1, dims=-1) << 4
        return torch.cat([packed[..., :512], out.reshape(T, U, 256).to(torch.uint8)], dim=-1).contiguous()

    def sk2_table_rows(tab, pmax, nesc):
        dev = tab.device
        t = tab.long()
        ncta = t.shape[0]
        rmo = t[:, 0, 1].cpu().tolist()
        counts = t[:, 0, 0].cpu().tolist()
        rm = pmax - max(rmo) if max(rmo) > 0 else 0
        cap = 2 + max(counts) + nesc
        pm2 = cap + rm
        pm2 += pm2 % 2
        new = torch.zeros((ncta, pm2, 2), dtype=torch.int64, device=dev)
        tc = t.cpu()
        out_ = torch.zeros((ncta, pm2, 2), dtype=torch.int64)
        for a_ in range(ncta):
            ent = tc[a_, 1:counts[a_] + 1]
            p_, h_ = (2, [0, 0])
            for w_ in range(nesc):
                q = ent[(ent[:, 0] >> 16) % nesc == w_]
                h_[w_ // 2] |= p_ << 16 * (w_ % 2)
                out_[a_, p_:p_ + len(q)] = q
                p_ += len(q)
                out_[a_, p_, 0] = 65535
                p_ += 1
            out_[a_, 0, 0], out_[a_, 0, 1] = (h_[0], h_[1])
            if rm:
                out_[a_, 1, 0] = cap
                out_[a_, cap:cap + rm] = tc[a_, rmo[a_]:rmo[a_] + rm]
        new = out_.to(dev)
        new = new.where(new < 1 << 31, new - (1 << 32)).to(torch.int32).contiguous()
        return (new, pm2)

    def sk2_prepare(weights, state):
        state['sk2'] = {}
        dev = weights['o'].device
        shared = {}
        for ci, cfg in enumerate(SK2_CONFIGS):
            name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            w = weights[layer]
            if layer == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                T, U = (w.shape[0] // 8, w.shape[1] // 64)
                tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024), sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
                stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
                tab, pmax, b4 = (state['dummy'], 0, 0)
            else:
                perm = None
                if SK2_BALANCE and CL == 1 and (layer in SK2_BALANCE_LAYERS):
                    pkey = (layer, n_rows, R)
                    bal = state.setdefault('sk2_bal', {})
                    if pkey not in bal:
                        pr = sk2_balance_perm(w, n_rows, R)
                        bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                    perm, comp = bal[pkey]
                    if comp is None:
                        perm = None
                if perm is None:
                    comp = state.setdefault('sk2_comp', {}).get(layer)
                    if comp is None:
                        comp = sk2_compress(w.contiguous())
                        state['sk2_comp'][layer] = comp
                if comp is None:
                    continue
                d7_ = name in ['o16t_r68', 'o32h_r100', 'pooler16t_r192', 'pooler32_r144', 'pooler8h_r72', 'qkv16t_r200', 'qkv32_r208', 'qkv8t_r144', 'unpooler32_r144']
                lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None, d7_)
                if lkey not in shared:
                    tab, pmax = sk2_table(comp, n_rows, R)
                    if perm is not None:
                        tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                    shared[lkey] = (sk2_stream(sk2_recode(comp['packed']) if d7_ else comp['packed'], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
                stream, tab, pmax = shared[lkey]
                b4 = comp['base4']
                tokrs_ = [t_ for (l_, t_), n_ in SK2_PICK.items() if n_ == name]
                ns_ = _sk2_geom(cfg, tokrs_[0] if tokrs_ else 32)[1] if tokrs_ else 4
                tab, pmax = sk2_table_rows(tab, pmax, 4 if ns_ >= 4 else ns_)
                if d7_:
                    bq_ = int(b4) & 255
                    dl_ = -(bq_ % 8)
                    if bq_ + dl_ < 8:
                        dl_ += 8
                    if bq_ + dl_ + 7 > 127:
                        dl_ -= 8
                    if not _sk2_d7_exact(w[:n_rows], bq_, dl_):
                        continue
                    b4 = bq_ | bq_ + dl_ << 8
            state['sk2'][name] = (ci, stream, tab, pmax, b4, n_rows)
        state.pop('sk2_comp', None)
        state.pop('sk2_bal', None)

    def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
        name = _sk2_name(layer, m)
        ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
        return out

    def _mt_key(m):
        return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8

    def _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg):
        key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
        if key not in state['streams']:
            state['streams'][key] = build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
        ckey = (name, splits, rgc, wsn, ks, n_cfg)
        if ckey not in state['cnt']:
            state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        if comp and (name, splits, rgc, n_cfg) not in state['tabs']:
            state['tabs'][name, splits, rgc, n_cfg] = build_patch_table(c, n_cfg, kk, splits, rgc)

    def prepare(weights):
        _get_ext()
        cut_thread = None
        if CUTLASS_LAYERS and torch.cuda.get_device_capability()[0] >= 9 and (_cut_ext is None) and (_cut_err is None):
            cut_thread = threading.Thread(target=_build_cutlass, daemon=True)
            cut_thread.start()
        dev = weights['qkv_gate'].device
        sm90_ = torch.cuda.get_device_capability()[0] >= 9
        old_paths = not (sm90_ and USE_SK2)
        state = {'raw': {}, 'cnt': {}, 'comp': {}, 'mid_cnt': {}, 'streams': {}, 'tabs': {}, 'base4': {}}
        state['dummy'] = torch.zeros(2, dtype=torch.int32, device=dev)
        ws_floats = 0
        for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
            mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
            ws_floats = max(ws_floats, splits * mmax * WEIGHT_ROWS[lname])
        for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
            ws_floats = max(ws_floats, splits * mm * WEIGHT_ROWS[lname])
        state['ws_shared'] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
        gemm_floats = 0
        for (lname, bn), (nwg, splits, stages) in GEMM_CONFIGS.items():
            gemm_floats = max(gemm_floats, WEIGHT_ROWS[lname] // (64 * nwg) * splits * (nwg * 128) * (bn // 2))
        for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
            gemm_floats = max(gemm_floats, nz * (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
        state['mid_ws_shared'] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
        for name, w in weights.items():
            if name == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                state['router_hi_t'] = hi.t().contiguous()
                state['router_f32'] = w.float().contiguous()
                state['router_lo_t'] = lo.t().contiguous()
                state['router_cat'] = torch.cat([hi, lo], dim=1).contiguous()
                state['rk_zc'] = torch.zeros(8, dtype=torch.int32, device=w.device)
                _t = torch.stack([hi, lo], 0).view(2, 4, 64, 128, 8, 8)
                _r = torch.arange(64, device=w.device)
                _c = torch.arange(8, device=w.device)
                _ix = (_c[None, :] ^ (_r[:, None] % 8))[None, None, :, None, :, None].expand(2, 4, 64, 128, 8, 8)
                state['rkz_wp'] = torch.gather(_t, 4, _ix).permute(1, 3, 0, 2, 4, 5).contiguous()
                state['rkz_zc'] = torch.zeros(256, dtype=torch.int32, device=w.device)
                del _t, _r, _c, _ix
                src = torch.stack([pack_fragments(hi), pack_fragments(lo)], dim=2).contiguous()
                comp, kk = (False, w.shape[1])
                c = None
                nrg_r = w.shape[0] // 16
                u_all = w.shape[1] // 64
                t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
                nwg_r = WIDE_CONFIGS['router', 128, 1][0]
                t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
                del t
                for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                    if lname == 'router':
                        state['cnt']['router', 'wide', tok, nz] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
            else:
                w = w.contiguous()
                state['raw'][name] = w
                if name in CG_CONFIGS:
                    wc = w[:UNPOOLER_SLICE_ROWS] if name == 'unpooler' else w
                    cg = None if _structured_zeros(w) else cg_compress(wc.contiguous(), CG_CONFIGS[name][0])
                    if cg is not None:
                        state.setdefault('cg', {})[name] = cg
                if name in TORCHT_LAYERS and sm90_:
                    state.setdefault('rawT', {})[name] = w.t().contiguous()
                c = pack_compressed(w) if name in COMPRESSED_LAYERS else None
                if c is not None:
                    src, comp = (c['packed'].transpose(0, 1).contiguous(), True)
                    state['base4'][name] = c['base4']
                    del c['packed']
                else:
                    src, comp = (pack_fragments(w), False)
                kk = w.shape[1]
            n = w.shape[0]
            state['comp'][name] = comp
            for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
                if lname != name or not old_paths:
                    continue
                n_cfg = UNPOOLER_SLICE_ROWS if name == 'unpooler' and mtk <= 1 else n
                _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
            if comp and old_paths:
                for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
                    if lname != name:
                        continue
                    n_cfg = UNPOOLER_SLICE_ROWS if name == 'unpooler' and mm <= 8 else n
                    _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
            for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                if lname != name or not comp or (not (old_paths or WIDE_BF16)):
                    continue
                rgc = 4 * nwg
                key = (name, 0, rgc, 1, 4, n)
                if key not in state['streams']:
                    state['streams'][key] = build_stream(src, comp, n, kk, splits, rgc, 1, 4)
                if (name, splits, rgc, n) not in state['tabs']:
                    state['tabs'][name, splits, rgc, n] = build_patch_table(c, n, kk, splits, rgc)
                state['cnt'][name, 'wide', tok, nz] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
            del src
            state['mid_cnt'][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        state['sm90'] = sm90_
        state['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
        state['old_paths'] = old_paths
        sk2_prepare(weights, state)
        if cut_thread is not None:
            cut_thread.join(timeout=CUTLASS_BUILD_TIMEOUT)
            if cut_thread.is_alive():
                pass
        if _cut_ext is not None and (cut_thread is None or not cut_thread.is_alive()):
            state['cut_ws'] = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
            state['cut_layers'] = set(CUTLASS_LAYERS) & set(state['raw'])
        elif _cut_err is not None:
            pass
        _selftest(weights, state)
        _autotune(weights, state)
        torch.cuda.empty_cache()
        return state
    ROUTE_BF16 = [(32, 'skinny'), (256, 'wide')]
    ROUTE_ROUTER = [(32, 'skinny'), (256, 'wide')]

    def _route(layer, m, sm90):
        for mmax, r in ROUTE_ROUTER if layer == 'router' else ROUTE_BF16:
            if m <= mmax:
                return r
        return 'torch'
    USE_RK = True

    def _route_key(layer, m, route):
        if route == 'sk2':
            return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
        if route == 'skinny':
            return (layer, route, _mt_key(m))
        if route == 'wide':
            return (layer, route) + _wide_key(m)
        if route == 'rk':
            return (layer, route, (m + 63) // 64)
        return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)
    SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)

    def _selftest(weights, state):
        state['disabled'] = set()
        g = torch.Generator(device=weights['o'].device)
        g.manual_seed(SELFTEST_SEED)
        for layer, w in weights.items():
            n, k = w.shape
            for m in SELFTEST_M:
                if _TABLE.get('%s:%d' % (layer, m), _DEFAULT) != 'vjeux':
                    continue
                nn = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and m <= 8 else n
                x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
                ref = x.double() @ w[:nn].double().T
                if layer != 'router':
                    ref = ref.to(torch.bfloat16).double()
                tol = 2e-05 if layer == 'router' else 0.005
                for ch in _candidates(layer, m, state):
                    if ch[0] == 'torch':
                        continue
                    key = ('skinny_alt', layer, m) if ch[0] == 'skinny' and ch[2][0] == 'alt' else _route_key(layer, m, ch[0])
                    try:
                        out = _run(ch, x, layer, m, nn, k, state).double()
                        torch.cuda.synchronize()
                        err = ((out - ref).norm() / ref.norm()).item()
                    except RuntimeError as e:
                        err = float('inf')
                    if not err < tol:
                        state['disabled'].add(key)

    def _run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
        splits, rg, wsn, ks = cfg
        mtk = _mt_key(m)
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        stream = state['streams'][layer, 0 if wsn == 1 else splits, rg, wsn, ks, n]
        cnt = state['cnt'][layer, splits, rg, wsn, ks, n]
        fn = _get_ext().skinny_tma_a
        if state['comp'][layer]:
            tab, pmax = state['tabs'][layer, splits, rg, n]
            fn(stream, x, out, state['ws_shared'], cnt, tab, pmax, state['base4'][layer], m, n, k, k, splits, max(mtk, 1), rg, wsn, 1, WEIGHT_ROWS[layer] // 16, ks, dg)
        else:
            fn(stream, x, out, state['ws_shared'], cnt, state['dummy'], 2, 0, m, n, k, k, splits, max(mtk, 1), rg, wsn, 0, WEIGHT_ROWS[layer] // 16, ks, dg)
        return out

    def _run_wide(x, layer, m, n, k, state):
        tok, nz = _wide_key(m)
        nwg, splits, _ = WIDE_CONFIGS[layer, tok, nz]
        rgc = 4 * nwg
        if layer == 'router':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            tab, pmax, b4 = (state['dummy'], 0, 0)
        else:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            (tab, pmax), b4 = (state['tabs'][layer, splits, rgc, n], state['base4'][layer])
        wst = state['router_cat'] if layer == 'router' else state['streams'][layer, 0, rgc, 1, 4, n]
        _get_ext().wide(wst, x, out, state['mid_ws_shared'], state['cnt'][layer, 'wide', tok, nz], tab, pmax, b4, m, n, k, splits, nwg, tok)
        return out

    def _run_gemm(x, layer, m, n, k, state):
        bn = 64 if m <= 64 else 128 if m <= 128 else 256
        nwg, splits, _ = GEMM_CONFIGS[layer, bn]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        w = state['router_cat'] if layer == 'router' else state['raw'][layer]
        _get_ext().gemm90(w, state['dummy'], x, out, state['mid_ws_shared'], state['mid_cnt'][layer], m, n, w.shape[1], k, splits, nwg, bn, 0)
        return out

    def _run_torch(x, layer, m, n, k, state):
        if layer == 'router':
            acc = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
            acc += torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
            return acc
        return F.linear(x, state['raw'][layer][:n])

    def _run(choice, x, layer, m, n, k, state):
        kind = choice[0]
        if kind == 'skinny':
            return _run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
        if kind == 'wide':
            return _run_wide(x, layer, m, n, k, state)
        if kind == 'sk2':
            return _run_sk2(x, layer, m, n, k, state)
        if kind == 'gemm':
            return _run_gemm(x, layer, m, n, k, state)
        if kind == 'gq':
            return _run_gq(x, layer, m, n, k, state)
        if kind == 'gqx':
            return _run_gqx(x, layer, m, n, k, state)
        if kind == 'cgemv':
            cg = state['cg'][layer]
            rows, nth = CG_CONFIGS[layer]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_ext().cgemv(cg['L'], cg['C'], x, cg['tab'], cg['pmax'], out, cg['base4'], rows, nth)
            return out
        if kind == 'sgemv':
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_ext().sgemv(state['raw'][layer], x, out, n)
            return out
        if kind == 'rgemv':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_ext().rgemv(state['router_f32'], x, out, m)
            return out
        if kind == 'cutlass':
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _cut_ext.cut_gemm(state['raw'][layer], x, out, state['cut_ws'])
            return out
        if kind == 'rk':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            if 'rkz_wp' in state:
                _get_ext().rkz(state['rkz_wp'], x, out, _rk_splits(m, state['nsm']), state['rkz_zc'], 0)
            else:
                _get_ext().rk(state['router_cat'], x, out, _rk_splits(m, state['nsm']), state['rk_zc'])
            return out
        if kind == 'torchT':
            return torch.mm(x, state['rawT'][layer])
        return _run_torch(x, layer, m, n, k, state)
    RK_SPLITS = {1: 16, 2: 16, 3: 10, 4: 8}

    def _rk_splits(m, nsm=132):
        ntt = (m + 63) // 64
        return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))

    def _static_choice(layer, m, state):
        route = _route(layer, m, state['sm90'])
        if not state.get('old_paths', True):
            if route == 'skinny':
                route = 'sk2' if _sk2_name(layer, m) in state.get('sk2', {}) and _route_key(layer, m, 'sk2') not in state.get('disabled', ()) else 'torch'
            elif route == 'wide' and layer != 'router' and (not WIDE_BF16):
                route = 'torch'
        if route != 'torch' and _route_key(layer, m, route) in state.get('disabled', ()):
            route = 'gemm' if layer == 'router' and route == 'wide' and state['sm90'] and (_route_key(layer, m, 'gemm') not in state['disabled']) else 'torch'
        if route == 'skinny':
            mtk = _mt_key(m)
            return ('skinny', TMA_CONFIGS[layer, mtk], (layer, mtk))
        return (route,)

    def _candidates(layer, m, state):
        c = [_static_choice(layer, m, state)]
        if c[0][0] == 'skinny' and (layer, m) in TMA_ALT and (('skinny_alt', layer, m) not in state['disabled']):
            c.append(('skinny', TMA_ALT[layer, m], ('alt', layer, m)))
        if c[0][0] == 'wide' and layer == 'router' and state['sm90'] and (_route_key(layer, m, 'gemm') not in state['disabled']):
            c.append(('gemm',))
        if m <= 32 and c[0][0] != 'sk2' and (_sk2_name(layer, m) in state.get('sk2', {})) and (_route_key(layer, m, 'sk2') not in state['disabled']):
            c.insert(0, ('sk2',))
        if USE_GQ and state['sm90'] and (32 < m <= 256) and (layer != 'router') and ((layer, _gq_bn(m)) in GQ_CONFIGS) and (_route_key(layer, m, 'gq') not in state['disabled']):
            c.insert(0, ('gq',))
        if USE_GQX and state['sm90'] and (32 < m <= 256) and (layer != 'router') and ((layer, _gqx_bn(m)) in GQX_CONFIGS) and (_route_key(layer, m, 'gqx') not in state['disabled']):
            c.insert(0, ('gqx',))
        if layer == 'router' and m == 1 and ('router_f32' in state):
            c.insert(0, ('rgemv',))
        if USE_RK and layer == 'router' and (32 < m <= 256) and state['sm90'] and ('rk_zc' in state) and (state.get('nsm', 0) >= 16) and (_route_key(layer, m, 'rk') not in state['disabled']):
            c.insert(0, ('rk',))
        if layer == 'unpooler' and m == 1:
            c.insert(0, ('sgemv',))
        if m == 1 and layer in state.get('cg', {}) and (_route_key(layer, m, 'cgemv') not in state['disabled']):
            c.insert(0, ('cgemv',))
        if layer in TORCHT_LAYERS and 32 < m <= 256 and (layer in state.get('rawT', {})):
            c.append(('torchT',))
        if 128 < m <= 256 and layer in state.get('cut_layers', ()) and (_cut_ext is not None) and (_route_key(layer, m, 'cutlass') not in state['disabled']):
            c.append(('cutlass',))
        if c[-1][0] != 'torch' and all((ch[0] != 'torch' for ch in c)):
            c.append(('torch',))
        return c
    AUTOTUNE = True
    TUNE_M = (1, 16, 32, 8, 128, 256)

    def _autotune(weights, state):
        state['choice'] = {}
        if not AUTOTUNE:
            return
        dev = weights['o'].device
        flush = torch.ones(L2_FLUSH_ROWS, 1024, dtype=torch.float32, device=dev)
        sink = torch.empty(flush.shape[1], dtype=torch.float32, device=dev)
        g = torch.Generator(device=dev)
        g.manual_seed(AUTOTUNE_SEED)
        reps = AUTOTUNE_REPS
        for m in TUNE_M:
            for layer, w in weights.items():
                if _TABLE.get('%s:%d' % (layer, m), _DEFAULT) != 'vjeux':
                    continue
                n = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and m <= 8 else w.shape[0]
                k = w.shape[1]
                cands = _candidates(layer, m, state)
                if len(cands) < 2:
                    continue
                x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
                graphs = []
                for ch in cands:
                    _run(ch, x, layer, m, n, k, state)
                    torch.cuda.synchronize()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        _run(ch, x, layer, m, n, k, state)
                    graphs.append(gr)
                evs = []
                for r in range(reps):
                    order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                    for i in order:
                        torch.sum(flush, dim=0, out=sink)
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        graphs[i].replay()
                        e1.record()
                        evs.append((i, e0, e1))
                torch.cuda.synchronize()
                per = [[] for _ in cands]
                for i, e0, e1 in evs:
                    per[i].append(e0.elapsed_time(e1))
                med = [sorted(v)[len(v) // 2] for v in per]
                best = min(range(len(cands)), key=lambda i: med[i])
                state['choice'][layer, m] = cands[best]
                alt = [i for i in range(len(cands)) if cands[i][0] != 'cutlass']
                if alt:
                    state.setdefault('choice_alt', {})[layer, m] = cands[min(alt, key=lambda i: med[i])]
                state.setdefault('tune_log', []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
                del graphs
        del flush
        torch.cuda.synchronize()
        for layer, m, tl in state.get('tune_log', []):
            ch = state['choice'][layer, m]
            desc = ' '.join((f"{name}{('/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else '')}={t}" for (name, t), c in zip(tl, _candidates(layer, m, state))))
            pick = ch[0] + ('/' + 'x'.join(map(str, ch[1])) if ch[0] == 'skinny' else '')

    def _nearby_choice(layer, m, state):
        tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
        if not tm:
            return None
        if tm == 256 and m != 256 and (layer != 'router'):
            return ('torch',)
        ch = state.get('choice', {}).get((layer, tm))
        if ch is None:
            return None
        if ch[0] == 'cutlass' and m != tm:
            ch = state.get('choice_alt', {}).get((layer, tm))
            if ch is None:
                return None
        if ch[0] == 'gq' and (layer, _gq_bn(m)) not in GQ_CONFIGS:
            return None
        return ch

    def kernel_fn(data, state):
        x = data['x']
        cfg = data['config']
        layer, m, n, k = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
        choice = state.get('choice', {}).get((layer, m)) or _nearby_choice(layer, m, state) or _static_choice(layer, m, state)
        out = _run(choice, x, layer, m, n, k, state)
        return out
    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'warm': _get_ext}
_NB_C12 = False

def _make_ag():
    import ctypes as C
    import threading
    import torch

    class _Ptr(C.c_void_p):

        def __deepcopy__(self, memo):
            return self
    P, I, SZ = (_Ptr, C.c_int, C.c_size_t)
    TLS = threading.local()
    CUDA = []

    def ctx_bind(x):
        if getattr(TLS, 'device', None) == x.device.index:
            return
        if not CUDA:
            cu = C.CDLL('libcuda.so.1')
            for name, args in (('cuCtxGetCurrent', [C.POINTER(C.c_void_p)]), ('cuDeviceGet', [C.POINTER(C.c_int), C.c_int]), ('cuDevicePrimaryCtxRetain', [C.POINTER(C.c_void_p), C.c_int]), ('cuCtxSetCurrent', [C.c_void_p])):
                fn = getattr(cu, name)
                fn.argtypes, fn.restype = (args, C.c_int)
            CUDA.append(cu)
        cu = CUDA[0]
        ctx = C.c_void_p()
        cu.cuCtxGetCurrent(C.byref(ctx))
        if not ctx.value:
            dev, primary = (C.c_int(), C.c_void_p())
            if cu.cuDeviceGet(C.byref(dev), x.device.index or 0) == 0 and cu.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
                cu.cuCtxSetCurrent(primary)
        TLS.device = x.device.index

    class Algo(C.Structure):
        _fields_ = [('data', C.c_uint64 * 8)]

    class Heur(C.Structure):
        _fields_ = [('algo', Algo), ('workspaceSize', C.c_size_t), ('state', C.c_int), ('wavesCount', C.c_float), ('reserved', C.c_int * 4)]

    def load_lib():
        for name in ('libcublasLt.so.13', 'libcublasLt.so.12', 'libcublasLt.so'):
            try:
                return C.CDLL(name)
            except OSError:
                pass
        raise RuntimeError('no libcublasLt')

    class Lt:

        def __init__(self):
            self.lib = load_lib()
            sigs = {'cublasLtCreate': [C.POINTER(P)], 'cublasLtMatmulDescCreate': [C.POINTER(P), I, I], 'cublasLtMatmulDescSetAttribute': [P, I, P, SZ], 'cublasLtMatrixLayoutCreate': [C.POINTER(P), I, C.c_uint64, C.c_uint64, C.c_int64], 'cublasLtMatrixLayoutSetAttribute': [P, I, P, SZ], 'cublasLtMatmul': [P] * 12 + [C.POINTER(Algo), P, SZ, P], 'cublasLtMatmulAlgoInit': [P, I, I, I, I, I, I, I, C.POINTER(Algo)], 'cublasLtMatmulAlgoConfigSetAttribute': [C.POINTER(Algo), I, P, SZ], 'cublasLtMatmulAlgoCheck': [P, P, P, P, P, P, C.POINTER(Algo), C.POINTER(Heur)]}
            for name, argtypes in sigs.items():
                fn = getattr(self.lib, name)
                fn.argtypes, fn.restype = (argtypes, I)
            self.handle = P()
            self.call('cublasLtCreate', C.byref(self.handle))
            self.desc = {}
            for mode, transpose in (('tn', 1), ('nn', 0)):
                desc = P()
                self.call('cublasLtMatmulDescCreate', C.byref(desc), 68, 0)
                op = I(transpose)
                self.call('cublasLtMatmulDescSetAttribute', desc, 3, C.byref(op), C.sizeof(op))
                self.desc[mode] = desc
            self.workspace = torch.empty(0, device='cuda', dtype=torch.uint8)
            self.required_workspace = 0
            self.alpha, self.beta = (C.c_float(1), C.c_float(0))

        def __deepcopy__(self, memo):
            clone = self.__class__.__new__(self.__class__)
            clone.lib, clone.handle, clone.desc = (self.lib, self.handle, dict(self.desc))
            clone.workspace = self.workspace.clone()
            clone.required_workspace = self.required_workspace
            clone.alpha, clone.beta = (self.alpha, self.beta)
            return clone

        def call(self, name, *args):
            status = getattr(self.lib, name)(*args)
            if status:
                raise RuntimeError(f'{name} status {status}')

        def layouts(self, mode, m, n, k):
            specs = ((k, n, k, k * n), (k, m, k, 0), (n, m, n, n))
            if mode == 'nn':
                specs = ((n, k, n, n),) + specs[1:]
            elif mode == 'rownn':
                specs = ((m, k, k, 0), (k, n, n, 0), (m, n, n, 0))
            out = []
            for rows, cols, ld, stride in specs:
                desc = P()
                self.call('cublasLtMatrixLayoutCreate', C.byref(desc), 14, rows, cols, ld)
                if mode == 'rownn':
                    order = I(1)
                    self.call('cublasLtMatrixLayoutSetAttribute', desc, 1, C.byref(order), C.sizeof(order))
                count, offset = (I(1), C.c_int64(stride))
                self.call('cublasLtMatrixLayoutSetAttribute', desc, 5, C.byref(count), C.sizeof(count))
                self.call('cublasLtMatrixLayoutSetAttribute', desc, 6, C.byref(offset), C.sizeof(offset))
                out.append(desc)
            return out

        def plan(self, mode, m, n, k, cfg):
            layouts = self.layouts(mode, m, n, k)
            algo = Algo()
            self.call('cublasLtMatmulAlgoInit', self.handle, 68, 0, 14, 14, 14, 14, 66, C.byref(algo))
            for name, attr, ctype in (('tile', 1, C.c_uint32), ('splitk', 2, C.c_int32), ('red', 3, C.c_uint32), ('swz', 4, C.c_uint32), ('custom', 5, C.c_uint32), ('stages', 6, C.c_uint32), ('cluster', 8, C.c_uint16)):
                value = ctype(cfg[name])
                status = self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(value), C.sizeof(value))
                if status:
                    raise RuntimeError(f'ag config {name} status {status}')
            result = Heur()
            status = self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc['nn' if mode == 'rownn' else mode], *layouts, layouts[2], C.byref(algo), C.byref(result))
            if status:
                raise RuntimeError(f'ag AlgoCheck status {status}')
            self.required_workspace = max(self.required_workspace, int(result.workspaceSize))
            return (mode, layouts, algo)

        def run(self, x, weight, n, plan):
            ctx_bind(x)
            mode, (a, b, c), algo = plan
            out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
            ap = P(x.data_ptr() if mode == 'rownn' else weight.data_ptr())
            bp = P(weight.data_ptr() if mode == 'rownn' else x.data_ptr())
            self.call('cublasLtMatmul', self.handle, self.desc['nn' if mode == 'rownn' else mode], C.byref(self.alpha), ap, a, bp, b, C.byref(self.beta), P(out.data_ptr()), c, P(out.data_ptr()), c, C.byref(algo), P(self.workspace.data_ptr()), self.workspace.numel(), P(torch.cuda.current_stream().cuda_stream))
            return out

    def cfg_of(tile, custom, cluster):
        return {'tile': tile, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': custom, 'cluster': cluster}
    PINS = {('qkv_gate', 256): ('tn', 124, 0, 2), ('pooler', 256): ('rownn', 18, 0, 2), ('o', 256): ('tn', 20, 6, 2), ('unpooler', 256): ('rownn', 20, 4, 2), ('pooler', 128): ('nn', 15, 4, 2)}
    TRANSPOSED = {('unpooler', 256), ('pooler', 256), ('pooler', 128)}

    def prepare(weights):
        lt = Lt()
        st = {'lt': lt, 'plans': {}, 'w': {}}
        wt = {}
        for key, (mode, tile, custom, cluster) in PINS.items():
            layer, m = key
            w = weights[layer]
            n, k = w.shape
            try:
                plan = lt.plan(mode, m, n, k, cfg_of(tile, custom, cluster))
                if key in TRANSPOSED:
                    if layer not in wt:
                        wt[layer] = w.t().contiguous()
                    weight = wt[layer]
                else:
                    weight = w
                lt.workspace = torch.empty(max(lt.required_workspace, lt.workspace.numel()), device='cuda', dtype=torch.uint8)
                g = torch.Generator(device=w.device).manual_seed(7 + m)
                x = torch.randn((m, k), generator=g, device=w.device).to(torch.bfloat16)
                got = lt.run(x, weight, n, plan)
                torch.cuda.synchronize()
                ref = x.float() @ w.float().T
                if bool(torch.isfinite(got).all()) and float((got.float() - ref).norm() / ref.norm()) < 0.01:
                    st['plans'][key] = plan
                    st['w'][key] = weight
                else:
                    print(f'AG pin {key} failed the self-test', flush=True)
            except Exception as error:
                pass
        return st

    def kernel_fn(data, state):
        x = data['x']
        key = (data['config']['layer'], x.shape[0])
        return state['lt'].run(x, state['w'][key], data['config']['n'], state['plans'][key])
    DIMS = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192), 'unpooler': (8192, 4096)}

    def extra_plan(st, layer, m):
        key = (layer, m)
        if key in st['plans']:
            return True
        if (layer, 256) not in st['plans'] or (layer, 256) not in PINS or layer not in DIMS:
            return False
        mode, tile, custom, cluster = PINS[layer, 256]
        n, k = DIMS[layer]
        try:
            lt = st['lt']
            plan = lt.plan(mode, m, n, k, cfg_of(tile, custom, cluster))
            if lt.required_workspace > lt.workspace.numel():
                lt.workspace = torch.empty(lt.required_workspace, device='cuda', dtype=torch.uint8)
        except Exception:
            return False
        st['plans'][key] = plan
        st['w'][key] = st['w'][layer, 256]
        return True
    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'has': lambda state, key: key in state['plans'], 'extra_plan': extra_plan}
_TABLE = {'o:1': 'vjeux', 'o:128': 'ext_dense8', 'o:16': 'vjeux', 'o:256': 'ext_dense8', 'o:32': 'ext_sk2t4', 'o:8': 'ext_sk2t4', 'pooler:1': 'ext_gm12', 'pooler:128': 'chenwainuo', 'pooler:16': 'ext_sk2t4', 'pooler:256': 'ag', 'pooler:32': 'vjeux', 'pooler:8': 'ext_dense8', 'qkv_gate:1': 'ext_gm12', 'qkv_gate:128': 'chenwainuo', 'qkv_gate:16': 'vjeux', 'qkv_gate:256': 'ag', 'qkv_gate:32': 'chenwainuo', 'qkv_gate:8': 'vjeux', 'router:1': 'vjeux', 'router:128': 'vjeux', 'router:16': 'ext_router6d3', 'router:256': 'ext_router_c', 'router:32': 'ext_router6d3', 'router:8': 'ext_router_c', 'unpooler:1': 'ext_cg1', 'unpooler:128': 'chenwainuo', 'unpooler:16': 'ext_sk2t4', 'unpooler:256': 'ag', 'unpooler:32': 'vjeux', 'unpooler:8': 'vjeux'}
_DEFAULT = 'chenwainuo'
_K = {name: factory() for name, factory in {'chenwainuo': _make_chenwainuo, 'vjeux': _make_vjeux, 'ag': _make_ag}.items() if name in set(_TABLE.values()) | {_DEFAULT}}
import torch
from torch.utils.cpp_extension import load_inline
_p0_EXPONENT_WINDOW = 8
_p0_EXPONENT_VALUES = 128
_p0_MAX_ESCAPE_DENOMINATOR = 200
_p0_BASE4_REPLICATE = 16843009

def _p0__exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=_p0_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + _p0_EXPONENT_WINDOW].sum() for b in range(_p0_EXPONENT_VALUES - _p0_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, _p0_EXPONENT_WINDOW - 1))

def _p0__escapes(e71, base):
    return (e71 < base) | (e71 > base + _p0_EXPONENT_WINDOW - 1)

def _p0_cg_compress(w, rows_per_cta):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi, low = (bits >> 8, bits & 255)
    e71, sign = (hi & 127, hi >> 7)
    base, o = _p0__exponent_window(e71)
    code = (sign << 3 | o).to(torch.uint8)
    esc = _p0__escapes(e71, base)
    if int(esc.sum()) > n * k // _p0_MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    if not _correction_plan_safe(bits, esc):
        return None
    rows, cols = esc.nonzero(as_tuple=True)
    dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool((dec + delta == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (rows - cta * rows_per_cta << 16 | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
    return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * _p0_BASE4_REPLICATE}

def _p0_prepare(weights):
    from torch.utils.cpp_extension import load_inline
    ext = _p2__build()
    return dict(weights=weights, ext=ext, packed=None if _structured_zeros(weights['unpooler']) else _p0_cg_compress(weights['unpooler'][:1024].contiguous(), 1))

def _p0_kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    if c['layer'] == 'unpooler' and x.shape[0] == 1 and (c['n'] == 1024) and (state['packed'] is not None):
        p = state['packed']
        out = torch.empty((1, 1024), device=x.device, dtype=torch.bfloat16)
        state['ext'].cg_call(p['L'], p['C'], x.contiguous(), p['tab'], out, p['pmax'], p['base4'], 0)
        return out
    w = state['weights'][c['layer']][:c['n']]
    return torch.nn.functional.linear(x.float(), w) if c['layer'] == 'router' else torch.nn.functional.linear(x, w)
_K['ext_cg1'] = {'prepare': _p0_prepare, 'kernel_fn': _p0_kernel_fn}
import ctypes as C
import hashlib as _oc_hashlib
import hashlib
from torch.utils.cpp_extension import load_inline
import torch
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
_p1__p0__OC_OLAYER_CUDA = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define OD __device__ __forceinline__\nOD uint32_t p0_ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nOD void p0_ol_wait(uint32_t b,int ph) {\n  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");\n}\nOD void p0_ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }\nOD uint64_t p0_ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }\nOD void p0_ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");\n}\n@@MMA@@\n\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\n__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void p0_ol_projection(\n    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,\n    const uint8_t* w,__nv_bfloat16* out,int m) {\n  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;\n  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);\n  extern __shared__ __align__(1024) uint8_t sm[];\n  uint32_t base=p0_ol_addr(sm),full=base+ST*SB,empty=full+ST*8;\n  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;\n  uint64_t pw,px;\n  if constexpr(HINT) {\n    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));\n    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));\n  } else {\n    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;\n  }\n  auto load=[&](int i) {\n    int s=i%ST;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");\n    if constexpr(PACK==1) {\n      const uint8_t* src=w+((long)nt*IT+i)*AB;\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n    } else if constexpr(PACK==2) p0_ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);\n    else p0_ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);\n    p0_ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);\n  };\n  if(tid==((PIPE&2)?CT:0)) {\n    #pragma unroll\n    for(int s=0;s<ST;s++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");\n      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) load(i);\n  }\n  __syncthreads();\n  if((PIPE&2) && tid>=CT) {\n    if(tid==CT) {\n      #pragma unroll 1\n      for(int i=ST;i<IT;i++) {p0_ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}\n    }\n  } else {\n    float a[BN/2];\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");\n    #pragma unroll 1\n    for(int i=0;i<IT;i++) {\n      int s=i%ST;\n      p0_ol_wait(full+s*8,(i/ST)&1);\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n      #pragma unroll\n      for(int kk=0;kk<BK/16;kk++) {\n        uint64_t aw=p0_ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n        uint64_t ax=p0_ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n        @@CALL@@\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      int done=i-((PIPE&1)?1:0);\n      if(done>=0 && done+ST<IT && tid%128==0) {\n        if constexpr(PIPE&2) p0_ol_arrive(empty+(done%ST)*8);\n        else load(done+ST);\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");\n    #pragma unroll\n    for(int j=0;j<BN/8;j++) {\n      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);\n      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);\n      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);\n      uint32_t d=base+2*(cb*72+rb);\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");\n    }\n  }\n  __syncthreads();\n  for(int q=tid;q<T*(R/8);q+=TH) {\n    int token=q/(R/8),row=(q%(R/8))*8;\n    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);\n  }\n}\n\nusing OLEncode=decltype(&cuTensorMapEncodeTiled);\nint p0_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {\n  static OLEncode encode=nullptr;\n  if(!encode) {\n    cudaDriverEntryPointQueryResult q;\n    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);\n    if(rc!=cudaSuccess || !encode) return -100;\n  }\n  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};\n  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};\n  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n}\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nint p0_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  constexpr int T=BN*TW,R=PACK==2?32:64;\n  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;\n  auto fn=p0_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;\n  static bool configured=false;\n  if(!configured) {\n    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;\n    configured=true;\n  }\n  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}\n  CUtensorMap tw,tx;\n  int rc=p0_ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;\n  rc=p0_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;\n  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);\n  return int(cudaGetLastError());\n}\nint p0_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  switch(id) {@@CASES@@ default:return -99;}\n}\n'
_p1__p0__OC_RL_CUDA = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define OD __device__ __forceinline__\nOD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nOD void rl_wait(uint32_t b,int ph) {\n  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");\n}\nOD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }\nOD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }\nOD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");\n}\n@@MMA@@\n\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\n__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(\n    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,\n    const uint8_t* w,__nv_bfloat16* out,int m) {\n  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;\n  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);\n  extern __shared__ __align__(1024) uint8_t sm[];\n  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;\n  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;\n  uint64_t pw,px;\n  if constexpr(HINT) {\n    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));\n    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));\n  } else {\n    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;\n  }\n  auto load=[&](int i) {\n    int s=i%ST;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");\n    if constexpr(PACK==1) {\n      const uint8_t* src=w+((long)nt*IT+i)*AB;\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);\n    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);\n    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);\n  };\n  if(tid==((PIPE&2)?CT:0)) {\n    #pragma unroll\n    for(int s=0;s<ST;s++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");\n      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  if constexpr(PIPE&4) __syncthreads();\n  if(tid==((PIPE&2)?CT:0)) {\n    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) load(i);\n  }\n  if constexpr(!(PIPE&4)) __syncthreads();\n  if((PIPE&2) && tid>=CT) {\n    if(tid==CT) {\n      #pragma unroll 1\n      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}\n    }\n  } else {\n    float a[BN/2];\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");\n    #pragma unroll 1\n    for(int i=0;i<IT;i++) {\n      int s=i%ST;\n      rl_wait(full+s*8,(i/ST)&1);\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n      #pragma unroll\n      for(int kk=0;kk<BK/16;kk++) {\n        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n        @@CALL@@\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      int done=i-((PIPE&1)?1:0);\n      if(done>=0 && done+ST<IT && tid%128==0) {\n        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);\n        else load(done+ST);\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");\n    #pragma unroll\n    for(int j=0;j<BN/8;j++) {\n      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);\n      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);\n      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);\n      uint32_t d=base+2*(cb*72+rb);\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");\n    }\n  }\n  __syncthreads();\n  for(int q=tid;q<T*(R/8);q+=TH) {\n    int token=q/(R/8),row=(q%(R/8))*8;\n    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);\n  }\n}\n\nusing OLEncode=decltype(&cuTensorMapEncodeTiled);\nint rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {\n  static OLEncode encode=nullptr;\n  if(!encode) {\n    cudaDriverEntryPointQueryResult q;\n    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);\n    if(rc!=cudaSuccess || !encode) return -100;\n  }\n  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};\n  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};\n  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n}\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nint rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  constexpr int T=BN*TW,R=PACK==2?32:64;\n  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;\n  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;\n  static bool configured=false;\n  if(!configured) {\n    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;\n    configured=true;\n  }\n  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}\n  CUtensorMap tw,tx;\n  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;\n  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;\n  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);\n  return int(cudaGetLastError());\n}\nint rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  switch(id) {@@CASES@@ default:return -99;}\n}\n'
_p1__p0__OC_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint p0_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_p1__p0__OC_RL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def _p1__p0__oc_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void p0_ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return p0_ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) p0_ol_mma{n}(a,aw,ax);' for n in ns))
    return _p1__p0__OC_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _p1__p0__oc_build_olayer(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = _p1__p0__oc_olayer_source(configs)
    name = 'olayer_' + _oc_hashlib.sha256(source.encode()).hexdigest()[:12]
    return _prep_inline(name, _p1__p0__OC_OLAYER_CPP, cuda_sources=source, functions=['p0_ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _p1__p0__oc_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()

def _p1__p0__oc_rl_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
    return _p1__p0__OC_RL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _p1__p0__oc_build_rl(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported rl configuration: {cfg}')
    tt_v10_tune_source = _p1__p0__oc_rl_source(configs)
    name = 'rl_' + _oc_hashlib.sha256(tt_v10_tune_source.encode()).hexdigest()[:12]
    return _prep_inline(name, _p1__p0__OC_RL_CPP, cuda_sources=tt_v10_tune_source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _p1__p0__oc_rl_pack(w: torch.Tensor, rows: int) -> torch.Tensor:
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()
_p1__p0__OC_OL_CONFIG = (128, 128, 4, 3, 1, 1)
_p1__p0__OC_RL_CONFIG = (256, 64, 5, 3, 1, 1, 1)
_p1__p0__NDD_CPSSM_CUDA_TEMPLATE = '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define CPSSD __device__ __forceinline__\n\nCPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nCPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nCPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  uint32_t rotated;\n  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));\n  const uint32_t low_high = (C & 0x87878787u) + T0;\n  const uint32_t high_high = (rotated & 0x87878787u) + T0;\n  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);\n  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);\n  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);\n  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);\n}\n\n__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nCPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nCPSSD uint32_t dd_cap2_b_cpssm_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nCPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nCPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nCPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nCPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nCPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nCPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nCPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nCPSSD uint64_t dd_cap2_b_cpssm_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.\nCPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {\n  if (dd_cap2_b_cpssm_mbar_try(bar)) return;\n  const uint64_t t0 = dd_cap2_b_cpssm_gtime();\n  while (!dd_cap2_b_cpssm_mbar_try(bar))\n    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();\n}\n\nCPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nCPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nCPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nCPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct CpsSmFmt;\ntemplate <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nCPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nCPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nCPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\n__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  const int rawbytes = CP * WR * WK * RT * NL * 512;\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = min(4 * MT, (m + 1) >> 1);\n    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);\n    uint32_t rank = 0;\n    if constexpr (PUSH) {\n      rank = dd_cap2_b_cpssm_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        dd_cap2_b_cpssm_mbar_init(bar, 1);\n        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);\n        dd_cap2_b_cpssm_fence_init();\n      }\n      dd_cap2_b_cpssm_cl_arrive();\n    }\n\n    uint32_t my_e = 0xFFFFFFFFu;\n    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;\n\n    int4* rawring = reinterpret_cast<int4*>(smem);\n    auto stage_weights = [&](int slot, int si) {\n      if constexpr (CP > 0) {\n        if (si < KU) {\n#pragma unroll\n          for (int j=0; j<RT; ++j)\n#pragma unroll\n            for (int l=0; l<NL; ++l) {\n              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);\n              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;\n              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");\n            }\n        }\n        asm volatile("cp.async.commit_group;" ::: "memory");\n      }\n    };\n#pragma unroll\n    for (int q=0; q<CP; ++q) stage_weights(q,q);\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);\n          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    dd_cap2_b_cpssm_order_point(m, outp);\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          dd_cap2_b_cpssm_order_point(m, outp);\n        } else {\n          if constexpr (CP > 0) {\n            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");\n#pragma unroll\n            for (int j=0; j<RT; ++j)\n#pragma unroll\n              for (int l=0; l<NL; ++l) {\n                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);\n                int4& v=w[s][j][l];\n                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");\n              }\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n          if constexpr (CP > 0) stage_weights(si%CP,si+CP);\n          uint32_t b[MT][8];\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n          if (si + ST < KU) load(s, si + ST);\n          dd_cap2_b_cpssm_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];\n                } else {\n                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                }\n              }\n        }\n      }\n    }\n\n    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem + rawbytes);\n          const int NI = WR * RT * MT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);\n          } else {\n            float4* csum = part + (size_t)NW * RT * MT * 32;\n            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2) {\n            dd_cap2_b_cpssm_cl_wait();\n            if (t < TV) {\n              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = n * 4 + t;\n                  if (tn < TV) {\n                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            dd_cap2_b_cpssm_wait_bar(bar);\n            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if (n * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            dd_cap2_b_cpssm_cl_wait();\n            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);\n            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            dd_cap2_b_cpssm_wait_bar(bar);\n            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int dd_cap2_b_cpssm_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\nstatic int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;\n  const int policy = query / 100;\n  query %= 100;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = std::min(4 * MT, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;\n    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[2];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;\n    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);\n    lc.numAttrs = 2;\n  }\n  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }\n  if (query == 4) return (int)sm;\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\n@@CASES@@\n    default: return -99;\n  }\n}\n'
_p1__p0__NDD_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
_p1__p0__NDD_CPSSM_ESC_CAP = 32

def _p1__p0__NDD_dd_cap2_b_cpssm_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _p1__p0__NDD_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _p1__p0__NDD_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _p1__p0__NDD_dd_cap2_b_cpssm_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _p1__p0__NDD_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _p1__p0__NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _p1__p0__NDD_dd_cap2_b_cpssm_table(base):
    return base * 16843009

def _p1__p0__NDD_dd_cap2_b_cpssm_pack_format(w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_p1__p0__NDD_dd_cap2_b_cpssm_units(hi), _p1__p0__NDD_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [_p1__p0__NDD_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_p1__p0__NDD_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _p1__p0__NDD_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(_p1__p0__NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_p1__p0__NDD_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _p1__p0__NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _p1__p0__NDD_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = _p1__p0__NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _p1__p0__NDD_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _p1__p0__NDD_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _p1__p0__NDD_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _p1__p0__NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def _p1__p0__NDD_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _p1__p0__NDD_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _p1__p0__NDD_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = _p1__p0__NDD_CPSSM_CUDA_TEMPLATE
    cpp = _p1__p0__NDD_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        instance_depth = depth[i] if isinstance(depth, (tuple, list)) else depth
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, instance_depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return _prep_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
_p1_CPS32_CUDA_TEMPLATE = '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define M32D __device__ __forceinline__\n\nM32D int4 cps32_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nM32D uint4 cps32_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nM32D uint32_t cps32_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nM32D uint32_t cps32_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nM32D void cps32_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nM32D void cps32_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hlo = cps32_prmt(T0, T1, cm);\n  const uint32_t hhi = cps32_prmt(T0, T1, cm >> 16);\n  a[0] = cps32_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);\n  a[1] = cps32_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);\n  a[2] = cps32_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);\n  a[3] = cps32_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);\n}\n\n__device__ __noinline__ void cps32_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nM32D void cps32_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) cps32_never(p);\n}\n\nM32D uint32_t cps32_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nM32D uint32_t cps32_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nM32D uint32_t cps32_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nM32D void cps32_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nM32D void cps32_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nM32D void cps32_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nM32D void cps32_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nM32D void cps32_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nM32D void cps32_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nM32D bool cps32_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nM32D uint64_t cps32_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.\nM32D void cps32_wait_bar(uint32_t bar) {\n  if (cps32_mbar_try(bar)) return;\n  const uint64_t t0 = cps32_gtime();\n  while (!cps32_mbar_try(bar))\n    if (cps32_gtime() - t0 > 20000000ull) __trap();\n}\n\nM32D void cps32_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nM32D float4 cps32_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nM32D void cps32_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nM32D void cps32_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct M32Fmt;\ntemplate <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nM32D void cps32_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      cps32_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      cps32_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      cps32_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      cps32_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nM32D void cps32_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nM32D void cps32_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) cps32_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>\n__global__ void __launch_bounds__(NTMAX) cps32_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;\n  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);\n  const int rawbytes = CP * WR * WK * RT * NL * 512;\n  const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);\n  int4* sw = reinterpret_cast<int4*>(smem + xbytes);\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;\n    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = min(4 * MTT, (m + 1) >> 1);\n    const uint32_t bar = cps32_smem_u32(&s_bar);\n    uint32_t rank = 0;\n    if constexpr (PUSH) {\n      rank = cps32_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        cps32_mbar_init(bar, 1);\n        cps32_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);\n        cps32_fence_init();\n      }\n      cps32_cl_arrive();\n    }\n\n    if constexpr (XM == 2 || XM == 3 || XM == 5) {\n      const int ks = K / S;\n      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {\n        const int t = v / (ks / 8), c = v % (ks / 8);\n        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;\n        void* dst = sx + t * (ks + 8) + c * 8;\n        if constexpr (XM == 3 || XM == 5) {\n          const uint32_t sa = cps32_smem_u32(dst);\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");\n        } else *reinterpret_cast<uint4*>(dst) = cps32_ldx(src);\n      }\n      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");\n      else __syncthreads();\n    }\n    uint32_t my_e = 0xFFFFFFFFu;\n    if constexpr (C12 && !RO) my_e = cps32_lde(esc + (size_t)gw * 32 + lane);\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);\n\n    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);\n    auto stage_weights = [&](int slot, int si) {\n      if constexpr (CP > 0) {\n        if (si < KU) {\n#pragma unroll\n          for (int j=0; j<RT; ++j)\n#pragma unroll\n            for (int l=0; l<NL; ++l) {\n              const uint32_t dst=cps32_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);\n              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;\n              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");\n            }\n        }\n        asm volatile("cp.async.commit_group;" ::: "memory");\n      }\n    };\n#pragma unroll\n    for (int q=0; q<CP; ++q) stage_weights(q,q);\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) if (XM != 4 || tg == 0) w[slot][j][l] = cps32_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = cps32_ldx(xp);\n          xv[slot][n][1] = cps32_ldx(xp + (XM >= 9 ? 32 : 8));\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    cps32_order_point(m, outp);\n    if constexpr (XM == 3 || XM == 5) {\n      asm volatile("cp.async.wait_group 0;" ::: "memory");\n      __syncthreads();\n    }\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          cps32_order_point(m, outp);\n        } else {\n          uint32_t b[MT][8];\n          if constexpr (XM == 7 || XM == 8 || XM == 11) {\n#pragma unroll\n            for (int n = 0; n < MT; ++n) {\n              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;\n              const uint4 z0=cps32_ldx(xp), z1=cps32_ldx(xp+(XM >= 9 ? 32 : 8));\n              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;\n              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;\n            }\n            cps32_order_point(m, outp);\n          }\n          if constexpr (CP > 0) {\n            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");\n#pragma unroll\n            for (int j=0; j<RT; ++j)\n#pragma unroll\n              for (int l=0; l<NL; ++l) {\n                const uint32_t src=cps32_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);\n                int4& v=w[s][j][l];\n                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");\n              }\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) cps32_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n          if constexpr (CP > 0) stage_weights(si%CP,si+CP);\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n          if (si + ST < KU) load(s, si + ST);\n          cps32_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) cps32_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n          if constexpr (XM == 4) {\n            if (tg == 0) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int q = 0; q < NA * 4; ++q)\n                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =\n                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);\n            }\n            __syncthreads();\n            if (tg != 0) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int q = 0; q < NA * 4; ++q) {\n                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];\n                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;\n                }\n            }\n          }\n          if constexpr (XM == 6 || XM == 8 || XM == 10) {\n#pragma unroll\n            for (int q = 0; q < 4; ++q)\n#pragma unroll\n              for (int n = 0; n < MT; ++n)\n#pragma unroll\n                for (int j = 0; j < RT; ++j)\n                  cps32_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);\n          } else if constexpr (XM == 5) {\n#pragma unroll\n            for (int q = 0; q < 4; ++q) {\n#pragma unroll\n              for (int np = 0; np < (MT + 1) / 2; ++np) {\n                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);\n                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;\n                const uint32_t addr = cps32_smem_u32(sx + tok * (K / S + 8) + col);\n                uint32_t b0,b1,b2,b3;\n                if constexpr (MT == 1)\n                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));\n                else\n                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));\n#pragma unroll\n                for (int j = 0; j < RT; ++j) {\n                  cps32_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);\n                  if constexpr (MT > 1) cps32_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);\n                }\n              }\n            }\n          } else {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n) {\n              uint32_t bx[8];\n              if constexpr (XM >= 1 && XM <= 4 && !NOX) {\n                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);\n                const __nv_bfloat16* xp;\n                if constexpr (XM == 2 || XM == 3 || XM == 5)\n                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;\n                else xp = x0 + (size_t)tok * K + si * 64;\n                uint4 z0, z1;\n                if constexpr (XM == 2 || XM == 3 || XM == 5) {\n                  z0 = *reinterpret_cast<const uint4*>(xp);\n                  z1 = *reinterpret_cast<const uint4*>(xp + 8);\n                } else {\n                  z0 = cps32_ldx(xp); z1 = cps32_ldx(xp + (XM >= 9 ? 32 : 8));\n                }\n                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;\n                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;\n              }\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);\n                } else {\n                  cps32_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));\n                  if constexpr (HILO) cps32_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));\n                }\n              }\n            }\n          }\n          if constexpr (XM == 4) __syncthreads();\n        }\n      }\n    }\n\n    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          cps32_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) cps32_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                cps32_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) cps32_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) cps32_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);\n          const int NI = WR * RT * MTT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            cps32_reduce(part, NI, WK, NI, tid, nt, emit_full);\n          } else {\n            float4* csum = part + (size_t)NW * RT * MTT * 32;\n            cps32_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) cps32_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2 || RED == 4) {\n            cps32_cl_wait();\n            if (RED == 4 || t < TV) {\n              const uint32_t rbar = cps32_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = (tg * MT + n) * 4 + t;\n                  if (RED == 4 || tn < TV) {\n                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else cps32_st_async4(cps32_mapa(cps32_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            cps32_wait_bar(bar);\n            if constexpr (RED == 4) cps32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);\n            else cps32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (RED == 4 || t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if ((tg * MT + n) * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            cps32_cl_wait();\n            const uint32_t rbar = cps32_mapa(bar, 0);\n            cps32_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else cps32_st_async4(cps32_mapa(cps32_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            cps32_wait_bar(bar);\n            cps32_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int cps32_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>\nstatic int cps32_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = cps32_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;\n  const int policy = query / 100;\n  query %= 100;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * TG * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = std::min(4 * MT * TG, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;\n    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;\n  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;\n  sm += (size_t)CP * NW * RT * M32Fmt<FMT>::NL * 512;\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = cps32_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[2];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;\n    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);\n    lc.numAttrs = 2;\n  }\n  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }\n  if (query == 4) return (int)sm;\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint cps32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\n@@CASES@@\n    default: return -99;\n  }\n}\n'
_p1_CPS32_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint cps32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
_p1_CPS32_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
_p1_CPS32_ESC_CAP = 32

def _p1_cps32_units(w, layout=0):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _p1_cps32_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _p1_cps32_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _p1_cps32_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _p1_cps32_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _p1_cps32_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_p1_CPS32_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _p1_cps32_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _p1_cps32_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_p1_CPS32_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _p1_cps32_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def _p1_cps32_pack_format(w, fmt, layout=0):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_p1_cps32_units(hi), _p1_cps32_units(lo)]
    else:
        mats = [_p1_cps32_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([_p1_cps32_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _p1_cps32_c12_bytes(v)
        if not torch.equal(_p1_cps32_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_p1_cps32_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _p1_cps32_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _p1_cps32_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = _p1_cps32_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _p1_CPS32_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _p1_CPS32_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _p1_cps32_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _p1_cps32_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.cps32_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
_p1_CPSSM_CUDA_TEMPLATE = '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define CPSSD __device__ __forceinline__\n\nCPSSD int4 cpssm_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint4 cpssm_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t cpssm_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nCPSSD void cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nCPSSD void cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hlo = cpssm_prmt(T0, T1, cm);\n  const uint32_t hhi = cpssm_prmt(T0, T1, cm >> 16);\n  a[0] = cpssm_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);\n  a[1] = cpssm_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);\n  a[2] = cpssm_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);\n  a[3] = cpssm_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);\n}\n\n__device__ __noinline__ void cpssm_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nCPSSD void cpssm_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) cpssm_never(p);\n}\n\nCPSSD uint32_t cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nCPSSD uint32_t cpssm_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nCPSSD uint32_t cpssm_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nCPSSD void cpssm_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nCPSSD void cpssm_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nCPSSD void cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nCPSSD void cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nCPSSD void cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nCPSSD void cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nCPSSD bool cpssm_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nCPSSD uint64_t cpssm_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.\nCPSSD void cpssm_wait_bar(uint32_t bar) {\n  if (cpssm_mbar_try(bar)) return;\n  const uint64_t t0 = cpssm_gtime();\n  while (!cpssm_mbar_try(bar))\n    if (cpssm_gtime() - t0 > 20000000ull) __trap();\n}\n\nCPSSD void cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nCPSSD float4 cpssm_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nCPSSD void cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nCPSSD void cpssm_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct CpsSmFmt;\ntemplate <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nCPSSD void cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nCPSSD void cpssm_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nCPSSD void cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) cpssm_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\n__global__ void __launch_bounds__(NTMAX) cpssm_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  const int rawbytes = CP * WR * WK * RT * NL * 512;\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = min(4 * MT, (m + 1) >> 1);\n    const uint32_t bar = cpssm_smem_u32(&s_bar);\n    uint32_t rank = 0;\n    if constexpr (PUSH) {\n      rank = cpssm_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        cpssm_mbar_init(bar, 1);\n        cpssm_mbar_expect(bar, parts * RT * TV * 128u);\n        cpssm_fence_init();\n      }\n      cpssm_cl_arrive();\n    }\n\n    uint32_t my_e = 0xFFFFFFFFu;\n    if constexpr (C12 && !RO) my_e = cpssm_lde(esc + (size_t)gw * 32 + lane);\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;\n\n    int4* rawring = reinterpret_cast<int4*>(smem);\n    auto stage_weights = [&](int slot, int si) {\n      if constexpr (CP > 0) {\n        if (si < KU) {\n#pragma unroll\n          for (int j=0; j<RT; ++j)\n#pragma unroll\n            for (int l=0; l<NL; ++l) {\n              const uint32_t dst=cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);\n              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;\n              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");\n            }\n        }\n        asm volatile("cp.async.commit_group;" ::: "memory");\n      }\n    };\n#pragma unroll\n    for (int q=0; q<CP; ++q) stage_weights(q,q);\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = cpssm_ldx(xp);\n          xv[slot][n][1] = cpssm_ldx(xp + 8);\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    cpssm_order_point(m, outp);\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          cpssm_order_point(m, outp);\n        } else {\n          if constexpr (CP > 0) {\n            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");\n#pragma unroll\n            for (int j=0; j<RT; ++j)\n#pragma unroll\n              for (int l=0; l<NL; ++l) {\n                const uint32_t src=cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);\n                int4& v=w[s][j][l];\n                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");\n              }\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n          if constexpr (CP > 0) stage_weights(si%CP,si+CP);\n          uint32_t b[MT][8];\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n          if (si + ST < KU) load(s, si + ST);\n          cpssm_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) cpssm_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];\n                } else {\n                  cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                  if constexpr (HILO) cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                }\n              }\n        }\n      }\n    }\n\n    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) cpssm_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem + rawbytes);\n          const int NI = WR * RT * MT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);\n          } else {\n            float4* csum = part + (size_t)NW * RT * MT * 32;\n            cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2) {\n            cpssm_cl_wait();\n            if (t < TV) {\n              const uint32_t rbar = cpssm_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = n * 4 + t;\n                  if (tn < TV) {\n                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            cpssm_wait_bar(bar);\n            cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if (n * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            cpssm_cl_wait();\n            const uint32_t rbar = cpssm_mapa(bar, 0);\n            cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            cpssm_wait_bar(bar);\n            cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int cpssm_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\nstatic int cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;\n  const int policy = query / 100;\n  query %= 100;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = std::min(4 * MT, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;\n    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = cpssm_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[2];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;\n    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);\n    lc.numAttrs = 2;\n  }\n  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }\n  if (query == 4) return (int)sm;\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\n@@CASES@@\n    default: return -99;\n  }\n}\n'
_p1_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

def _p1_cps_build(family, instances, depth):
    is32 = family == 'm32'
    prefix = 'cps32_' if is32 else 'cpssm_'
    template = _p1_CPS32_CUDA_TEMPLATE if is32 else _p1_CPSSM_CUDA_TEMPLATE
    cpp = _p1_CPS32_CPP if is32 else _p1_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == (16 if is32 else 14) else inst + (0, 1) if is32 and len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return _prep_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
_p1__SETTING = (1, 1, 1, 4, 0, 0, 512, 8, 4096, 8192, 1, 8, 16, 1)
_p1__GEOMETRY = (1, 8, 16, 1)

def _p1__stream_prepare(weights):
    state = {'weights': weights, 'plan': None}
    ext = _p1_cps_build('m32', [_p1__SETTING], 2)
    packed = _p1_cps32_pack_format(weights['pooler'].contiguous(), _p1__SETTING[0])
    if packed is not None:
        state['plan'] = _p1_cps32_stream(packed, _p1__SETTING[2], *_p1__GEOMETRY)
    state['ext'] = ext
    return state

def _p1__stream_kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    w = state['weights'][c['layer']][:c['n']]
    if c['layer'] == 'pooler' and x.shape[0] == 8 and (state['plan'] is not None):
        out = torch.empty((x.shape[0], c['n']), device=x.device, dtype=torch.float32 if c['layer'] == 'router' else torch.bfloat16)
        rc = _p1_cps32_launch_raw(state['ext'], 0, state['plan'], x.contiguous(), out, c['n'], _p1__GEOMETRY)
        if rc:
            raise RuntimeError('stream launch failed: ' + str(rc))
        return out
    return torch.nn.functional.linear(x.float(), w) if c['layer'] == 'router' else torch.nn.functional.linear(x, w)
_p1__P16_INST = (1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1)
_p1__P16_CFG = (1, 8, 16, 1)
_p1_STREAM_SETTINGS = {'unpooler:16': {'inst': [1, 2, 2, 1, 0, 0, 512, 16, 8192, 4096, 1, 8, 8, 1], 'cfg': [1, 8, 8, 1], 'depth': 1}, 'pooler:16': {'inst': [1, 2, 1, 2, 0, 0, 512, 16, 4096, 8192, 1, 8, 16, 1], 'cfg': [1, 8, 16, 1], 'depth': 2}, 'o:1': {'inst': [1, 1, 1, 4, 0, 0, 512, 1, 8192, 1024, 2, 4, 4, 1], 'cfg': [2, 4, 4, 1], 'depth': 2}}

def _p1_prepare(weights):
    state = dict(weights=weights, p8=_p1__stream_prepare(weights), streams={})
    items = sorted(_p1_STREAM_SETTINGS.items())
    ext = _p1__p0__NDD_cps_build('sm', [r['inst'] for _, r in items], [r['depth'] for _, r in items])
    for index, (cell, row) in enumerate(items):
        layer = cell.split(':')[0]
        packed = _p1__p0__NDD_dd_cap2_b_cpssm_pack_format(weights[layer].contiguous(), row['inst'][0])
        plan = None if packed is None else _p1__p0__NDD_dd_cap2_b_cpssm_stream(packed, row['inst'][2], *row['cfg'])
        if plan is not None:
            state['streams'][cell] = (index, ext, plan, row['cfg'])
    state['o128'] = (_p1__p0__oc_build_olayer([_p1__p0__OC_OL_CONFIG]), _p1__p0__oc_pack_olayer(weights['o']))
    state['o256'] = (_p1__p0__oc_build_rl([_p1__p0__OC_RL_CONFIG]), _p1__p0__oc_rl_pack(weights['o'], 64))
    return state

def _p1_kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    layer, m, n = (c['layer'], x.shape[0], c['n'])
    plan = state['streams'].get(layer + ':' + str(m))
    if plan is not None:
        index, ext, stream, cfg = plan
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        rc = _p1__p0__NDD_dd_cap2_b_cpssm_launch_raw(ext, index, stream, x.contiguous(), out, n, cfg)
        if rc:
            raise RuntimeError('coded projection launch failed: ' + str(rc))
        return out
    if layer == 'pooler' and m == 8:
        return _p1__stream_kernel_fn(data, state['p8'])
    if layer == 'o' and m in (128, 256):
        ext, w = state['o128' if m == 128 else 'o256']
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn = ext.p0_ol_launch if m == 128 else ext.rl_launch
        rc = fn(0, x.contiguous().data_ptr(), w.data_ptr(), out.data_ptr(), m, torch.cuda.current_stream().cuda_stream, 0)
        if rc:
            raise RuntimeError('projection launch failed: ' + str(rc))
        return out
    w = state['weights'][layer][:n]
    return torch.nn.functional.linear(x.float(), w) if layer == 'router' else torch.nn.functional.linear(x, w)
_K['ext_dense8'] = {'prepare': _p1_prepare, 'kernel_fn': _p1_kernel_fn}
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
_p2_SRC = '\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#define IN __device__ __forceinline__\nIN uint4 load_w(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }\nIN uint4 load_x(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }\nIN uint32_t bytes_of(uint32_t a, uint32_t b, uint32_t pick) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(pick)); return d; }\nIN void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n// code byte i: bits 0-2 offset and bit 7 sign of value A_i; bits 4-6 offset of value B_i; bit 3 sign of B_(i+3)%4.\n// tb = the window base (a multiple of 8) in every byte, so OR adds it.\nIN void step7(uint32_t lg, uint32_t lh, uint32_t c, uint32_t tb, uint32_t* a) {\n  const uint32_t hg = (c & 0x87878787u) | tb;\n  const uint32_t hh = (__funnelshift_r(c, c, 4) & 0x87878787u) | tb;\n  a[0] = bytes_of(lg, hg, 0x5140u); a[2] = bytes_of(lg, hg, 0x7362u);\n  a[1] = bytes_of(lh, hh, 0x5140u); a[3] = bytes_of(lh, hh, 0x7362u);\n}\nIN void step(uint32_t lg, uint32_t lh, uint32_t c, uint32_t t0, uint32_t t1, uint32_t* a) {\n  const uint32_t pick = c & 0x77777777u;\n  const uint32_t hg = bytes_of(t0, t1, pick) | (c & 0x80808080u);\n  const uint32_t hh = bytes_of(t0, t1, pick >> 16) | ((c << 4) & 0x80808080u);\n  a[0] = bytes_of(lg, hg, 0x5140u); a[2] = bytes_of(lg, hg, 0x7362u);\n  a[1] = bytes_of(lh, hh, 0x5140u); a[3] = bytes_of(lh, hh, 0x7362u);\n}\n#define FENCE(val, ptr) do { uint32_t _g; asm volatile("mov.b32 %0, %1;" : "=r"(_g) : "r"(val)); \\\n    if (__builtin_expect(_g == 0x12345u, 0)) { _Pragma("unroll 1") for (uint32_t _q = 0; _q < _g; ++_q) { volatile uint32_t* _z = reinterpret_cast<volatile uint32_t*>(ptr) + _q; *_z = _q; } } } while (0)\nIN float esc_delta(uint32_t t, uint32_t bq) {   // true weight minus the decoded one (offset 0 of the window, the true sign and low byte)\n  const uint32_t hi = (t >> 8) & 0xFFu;\n  return __uint_as_float(t << 16) - __uint_as_float((((hi & 0x80u) | bq) << 8 | (t & 0xFFu)) << 16);\n}\nIN uint32_t ld32(const void* p) { uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }\nIN uint32_t ldx16(const void* p) { uint32_t v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }\ntemplate <int KS, int D, int F0>\n__global__ void __launch_bounds__(KS * 32 + ((F0 & 1) ? 0 : 32)) gm(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    __nv_bfloat16* __restrict__ out, uint32_t t0, uint32_t t1, uint32_t bq, int sa, int sb, int sc) {\n  constexpr int F = F0 % 1000, ER = F0 / 1000;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;\n  __shared__ float red[2][KS + 1];\n  if constexpr (!(F & 1) && ER > 0) { if (warp == KS) {\n    const uint32_t* tb = reinterpret_cast<const uint32_t*>(etab) + (size_t)cta * (ER * 32) + lane;\n    uint32_t e[ER];\n    #pragma unroll\n    for (int r = 0; r < ER; ++r) e[r] = ld32(tb + r * 32);\n    FENCE(t0, out);\n    uint32_t xb[ER];\n    #pragma unroll\n    for (int r = 0; r < ER; ++r) xb[r] = ldx16(x + ((e[r] >> 16) & 0x1FFFu));\n    FENCE(t0, out);\n    float ec[2] = {0.f, 0.f};\n    #pragma unroll\n    for (int r = 0; r < ER; ++r) {\n      const float c = __uint_as_float(xb[r] << 16) * esc_delta(e[r], bq);\n      const bool ok = e[r] != 0xFFFFFFFFu;\n      const float cv = ok ? c : 0.f;\n      if (e[r] >> 31) ec[1] += cv; else ec[0] += cv;\n    }\n    #pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      float v = ec[r];\n      #pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][KS] = v;\n    }\n    __syncthreads();\n    return;\n  } }\n  const int g = lane >> 2, j = lane & 3;\n  const uint4* wp = wq + (size_t)cta * sa + (size_t)warp * sb + lane;\n  const __nv_bfloat16* xb = x + (warp * D * 4 + (j >> 1)) * 128 + g * 16 + 8 * (j & 1);\n  uint4 w[D][3], xv[D][2];\n  #pragma unroll\n  for (int u = 0; u < D; ++u) {\n    w[u][0] = load_w(wp + (size_t)u * sc); w[u][1] = load_w(wp + (size_t)u * sc + 32);\n    w[u][2] = load_w(wp + (size_t)u * sc + 64);\n    if constexpr (!(F & 8)) { xv[u][0] = load_x(xb + u * 4 * 128); xv[u][1] = load_x(xb + (u * 4 + 2) * 128); }\n  }\n  if constexpr (!(F & 2)) FENCE(t0, out);\n  if constexpr (F & 8) {\n    uint32_t f = 0;\n    #pragma unroll\n    for (int u = 0; u < D; ++u) f ^= w[u][0].x ^ w[u][0].y ^ w[u][0].z ^ w[u][0].w ^ w[u][1].x ^ w[u][1].y ^ w[u][1].z ^ w[u][1].w ^ w[u][2].x ^ w[u][2].y ^ w[u][2].z ^ w[u][2].w;\n    if (tid == 0) reinterpret_cast<uint32_t*>(out)[cta] = f;\n    return;\n  } else {\n  float acc[4] = {0.f, 0.f, 0.f, 0.f};\n  #pragma unroll\n  for (int u = 0; u < D; ++u) {\n    uint32_t a[4][4];\n    if constexpr (F & 32) step7(w[u][0].x, w[u][0].z, w[u][2].x, t0, a[0]); else step(w[u][0].x, w[u][0].z, w[u][2].x, t0, t1, a[0]);\n    mma(acc, a[0][0], a[0][1], a[0][2], a[0][3], xv[u][0].x, xv[u][0].y);\n    if constexpr (F & 32) step7(w[u][0].y, w[u][0].w, w[u][2].y, t0, a[1]); else step(w[u][0].y, w[u][0].w, w[u][2].y, t0, t1, a[1]);\n    mma(acc, a[1][0], a[1][1], a[1][2], a[1][3], xv[u][0].z, xv[u][0].w);\n    if constexpr (F & 32) step7(w[u][1].x, w[u][1].z, w[u][2].z, t0, a[2]); else step(w[u][1].x, w[u][1].z, w[u][2].z, t0, t1, a[2]);\n    mma(acc, a[2][0], a[2][1], a[2][2], a[2][3], xv[u][1].x, xv[u][1].y);\n    if constexpr (F & 32) step7(w[u][1].y, w[u][1].w, w[u][2].w, t0, a[3]); else step(w[u][1].y, w[u][1].w, w[u][2].w, t0, t1, a[3]);\n    mma(acc, a[3][0], a[3][1], a[3][2], a[3][3], xv[u][1].z, xv[u][1].w);\n  }\n  // the diagonal: column = pseudo row\'s block. Lane 4g + j holds columns 2j, 2j + 1 of pseudo rows g and g + 8\n  const bool diag = j == (g >> 1);\n  const float v0 = diag ? acc[g & 1] : 0.f, v1 = diag ? acc[2 + (g & 1)] : 0.f;\n  const float vs[2] = {v0, v1};\n  #pragma unroll\n  for (int r = 0; r < 2; ++r) {\n    float v = vs[r];\n    #pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < 2) {\n    float v = 0.f;\n    #pragma unroll\n    for (int q = 0; q < KS; ++q) v += red[tid][q];\n    if constexpr (F & 32) v *= __uint_as_float(t1);   // undo the 2^(2d) weight scale before the unscaled escape corrections\n    if constexpr (!(F & 1)) v += red[tid][KS];\n    out[cta * 2 + tid] = __float2bfloat16_rn(v);\n  }\n  }\n}\ntemplate <int KS, int D, int F> static void lau(torch::Tensor wq, torch::Tensor x, torch::Tensor t, int64_t pmax, torch::Tensor out, int64_t t0, int64_t t1, int64_t bq, int64_t sa, int64_t sb, int64_t sc) {\n  gm<KS, D, F><<<(int)(out.size(1) / 2), KS * 32 + ((F & 1) ? 0 : 32), 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)wq.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (const int2*)t.data_ptr(), (int)pmax, (__nv_bfloat16*)out.data_ptr(), (uint32_t)t0, (uint32_t)t1, (uint32_t)bq, (int)sa, (int)sb, (int)sc);\n}\nvoid run(torch::Tensor wq, torch::Tensor x, torch::Tensor t, int64_t pmax, torch::Tensor out, int64_t t0, int64_t t1, int64_t bq, int64_t sa, int64_t sb, int64_t sc, int64_t ks, int64_t d, int64_t f) {\n  switch (ks * 10000000 + d * 100000 + f) {\nCASES\n  default: TORCH_CHECK(false, "no case");\n  }\n}\n\n#undef FENCE\n#undef IN\n#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nnamespace cgsmall {\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K, int NACC>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    __nv_bfloat16* __restrict__ out, uint32_t base4) {\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH");\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  __shared__ float red[ROWS][NWARP + 1];\n  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row\n    const int2* tb = etab + (size_t)blockIdx.x * pmax;\n    int2 mine = make_int2(0, 0);\n    if (lane < pmax) mine = __ldg(&tb[lane]);\n    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);\n    float ec[ROWS];\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;\n    for (int i0 = 0; i0 <= cnt; i0 += 32) {\n      const int i = i0 + lane;\n      int2 en = mine;\n      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);\n      if (i >= 1 && i <= cnt) {\n        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);\n        const int rl = en.x >> 16;\n#pragma unroll\n        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      float v = ec[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][NWARP] = v;\n    }\n    __syncthreads();\n    return;\n  }\n  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;\n      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));\n      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));\n    }\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;\n    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));\n    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));\n  }\n  float acc[ROWS][NACC];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) for(int a=0;a<NACC;++a) acc[r][a] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    float xf[16];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};\n      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};\n      float v[NACC]; for(int a=0;a<NACC;++a) v[a]=acc[r][a];\n#pragma unroll\n      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]\n        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3\n        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7\n        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];\n        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);\n        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);\n        const float* xg = xf + 8 * g;\n        v[0%NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0%NACC]); v[1%NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1%NACC]);\n        v[2%NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2%NACC]); v[3%NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3%NACC]);\n        v[4%NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4%NACC]); v[5%NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5%NACC]);\n        v[6%NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6%NACC]); v[7%NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7%NACC]);\n      }\n      for(int a=0;a<NACC;++a) acc[r][a]=v[a];\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v=0.f; for(int a=0;a<NACC;++a) v+=acc[r][a];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid invoke(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,at::Tensor out,int64_t pmax,int64_t b4,int64_t cfg){\n auto st=at::cuda::getCurrentCUDAStream();int N=out.size(1);\n auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();auto xp=(const __nv_bfloat16*)x.data_ptr();auto tp=(const int2*)tab.data_ptr<int>();auto op=(__nv_bfloat16*)out.data_ptr();\n cgemv_kernel<1,128,4096,1><<<N/1,128+32,0,st>>>(lp,cp,xp,tp,pmax,op,b4);\n C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n}\n\nvoid cg_call(torch::Tensor L,torch::Tensor C,torch::Tensor x,torch::Tensor E,torch::Tensor out,int64_t pmax,int64_t base4,int64_t flags) {\n  cgsmall::invoke(L,C,x,E,out,pmax,base4,flags);\n}\n'
_p2_CPP = 'void run(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\nvoid cg_call(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);'
_p2_INST = [(8, 2, 1000), (8, 2, 2000), (16, 1, 1000), (16, 1, 2000), (8, 2, 1032), (8, 2, 2032)]
_p2_PLAN = {'qkv_gate': (8, 2), 'pooler': (8, 2)}

def _p2_prep(w):
    N, K = w.shape
    dev = w.device
    assert N % 16 == 0 and K % 64 == 0
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    low, high7, sign = (bits & 255, bits >> 8 & 127, bits >> 15)
    counts = torch.bincount(high7.flatten(), minlength=128)
    base = int(torch.stack([counts[b:b + 8].sum() for b in range(121)]).argmax())
    off = high7 - base
    outside = (off < 0) | (off > 7)
    off = off.masked_fill(outside, 0)
    T, U = (N // 16, K // 64)
    lane, d, rh, kh, q = (torch.arange(n, device=dev) for n in (32, 2, 2, 2, 4))
    row = (16 * torch.arange(T, device=dev)).view(-1, 1, 1, 1, 1, 1, 1) + (lane // 4).view(1, 1, -1, 1, 1, 1, 1) + 8 * rh.view(1, 1, 1, 1, -1, 1, 1)
    col = (64 * torch.arange(U, device=dev)).view(1, -1, 1, 1, 1, 1, 1) + 32 * d.view(1, 1, 1, -1, 1, 1, 1) + 8 * (lane % 4).view(1, 1, -1, 1, 1, 1, 1) + 4 * kh.view(1, 1, 1, 1, 1, -1, 1) + q.view(1, 1, 1, 1, 1, 1, -1)
    row, col = torch.broadcast_tensors(row, col)
    lo, of, sg = (low[row, col], off[row, col], sign[row, col])
    bytes_lo = lo.to(torch.uint8).permute(0, 1, 3, 2, 4, 5, 6).reshape(T, U, 1024)
    sh4 = 4 * q.view(1, 1, 1, 1, 1, -1)
    code = of[:, :, :, :, 0].long() << sh4 | of[:, :, :, :, 1].long() << 16 + sh4 | sg[:, :, :, :, 0].long() << 2 * sh4 + 7 | sg[:, :, :, :, 1].long() << 2 * sh4 + 3
    word = torch.zeros(code.shape[:-1], dtype=torch.int64, device=dev)
    for i in range(4):
        word |= code[..., i]
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).contiguous()
    bytes_code = word.view(torch.uint8).reshape(T, U, 512)
    wq = torch.cat([bytes_lo, bytes_code], -1).reshape(-1)
    wq = wq.contiguous()
    d7 = -(base % 8)
    if base + d7 < 8:
        d7 += 8
    if base + d7 + 7 > 126:
        d7 -= 8
    ofA, ofB, sgA, sgB = (of[:, :, :, :, 0].long(), of[:, :, :, :, 1].long(), sg[:, :, :, :, 0].long(), sg[:, :, :, :, 1].long())
    sgBr = torch.roll(sgB, shifts=1, dims=-1)
    code7 = ofA << 2 * sh4 | sgA << 2 * sh4 + 7 | ofB << 2 * sh4 + 4 | sgBr << 2 * sh4 + 3
    word7 = torch.zeros(code7.shape[:-1], dtype=torch.int64, device=dev)
    for i in range(4):
        word7 |= code7[..., i]
    word7 = torch.where(word7 >= 2 ** 31, word7 - 2 ** 32, word7).to(torch.int32).contiguous()
    wq7 = torch.cat([bytes_lo, word7.view(torch.uint8).reshape(T, U, 512)], -1).reshape(-1).contiguous()
    inw = ~outside
    hb = sign << 7 | high7 + d7
    scaled = ((hb << 8 | low) << 16).contiguous().view(torch.float32)
    orig = (bits << 16).contiguous().view(torch.float32)
    ok7 = 0 <= base + d7 and base + d7 + 7 <= 126 and bool(torch.isfinite(scaled[inw]).all()) and bool((hb[inw] & 127 > 0).all()) and torch.equal((scaled[inw] * 2.0 ** (-2 * d7)).view(torch.int32), orig[inw].view(torch.int32))
    t07 = (base + d7) * 16843009
    t17 = int(torch.tensor([2.0 ** (-2 * d7)], dtype=torch.float32).view(torch.int32).item()) & 4294967295
    er, ec = outside.nonzero().unbind(1)
    flip = high7[er, ec] ^ base
    t0 = sum((base + i << 8 * i for i in range(4)))
    t1 = sum((base + 4 + i << 8 * i for i in range(4)))
    return dict(wq=wq, base=base, t0=t0, t1=t1, N=N, K=K, er=er, ec=ec, flip=flip, escapes=int(er.numel()), bytes=T * U * 1536, wq7=wq7, ok7=ok7, t07=t07, t17=t17)

def _p2_layout(p, ks, order):
    T, U = (p['N'] // 16, p['K'] // 64)
    if order == 'tile':
        return (p['wq'], U * 96, U // ks * 96, 96)
    units = U // ks
    w = p['wq'].view(T, ks, units, 1536).permute(2, 0, 1, 3).reshape(-1)
    return (w.contiguous(), ks * 96, 96, T * ks * 96)

def _p2_pseudo(w):
    N, K = w.shape
    dev = w.device
    c, Rb, kp = (torch.arange(N // 2, device=dev), torch.arange(16, device=dev), torch.arange(K // 8, device=dev))
    rr = 2 * c.view(-1, 1, 1) + (Rb // 8).view(1, -1, 1)
    kk = (kp // 16).view(1, 1, -1) * 128 + (Rb % 8).view(1, -1, 1) * 16 + (kp % 16).view(1, 1, -1)
    rr, kk = torch.broadcast_tensors(rr, kk)
    return w[rr.reshape(-1), kk.reshape(-1)].reshape(N // 2 * 16, K // 8).contiguous()

def _p2_table_flat(w, base, width, R):
    n = w.shape[0]
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    e71 = bits >> 8 & 127
    rows, cols = ((e71 < base) | (e71 > base + width - 1)).nonzero(as_tuple=True)
    ncta = n // 2
    cta = rows // 2
    counts = torch.bincount(cta, minlength=ncta)
    S = R * 32
    over = int((counts > S).sum())
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=dev) - start[cta]
    keep = pos < S
    tab = torch.full((ncta, S), -1, dtype=torch.int64, device=dev)
    ent = (rows - cta * 2).long() << 31 | cols.long() << 16 | bits[rows, cols].long()
    tab[cta[keep], pos[keep]] = ent[keep]
    tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous()
    return (tab, int(rows.numel()), int(counts.max()), over)
_p2__mod = None

def _p2__build():
    global _p2__mod
    if _p2__mod is None:
        lines = ['  case %d: lau<%d, %d, %d>(wq, x, t, pmax, out, t0, t1, bq, sa, sb, sc); break;' % (a * 10000000 + b * 100000 + c, a, b, c) for a, b, c in _p2_INST]
        src = _p2_SRC.replace('CASES', '\n'.join(lines))
        _p2__mod = _prep_inline('gm12_' + hashlib.md5(src.encode()).hexdigest()[:10], _p2_CPP, cuda_sources=src, functions=['run', 'cg_call'], extra_cuda_cflags=['-O3', '-arch=sm_90a'], verbose=False)
    return _p2__mod

def _p2_exact_escapes(w, base):
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8 & 127
    if not _correction_plan_safe(bits, (hi < base) | (hi > base + 7)):
        return False
    escaped = bits[(hi < base) | (hi > base + 7)]
    actual = (escaped << 16).contiguous().view(torch.float32)
    proxy = ((escaped & 33023 | base << 8) << 16).contiguous().view(torch.float32)
    restored = proxy + (actual - proxy)
    return bool(torch.isfinite(actual).all()) and torch.equal(restored.view(torch.int32), actual.view(torch.int32))

def _p2_prepare(weights):
    st = {'w': weights, 'cells': {}}
    _p2__build()
    for layer, (ks, dd) in _p2_PLAN.items():
        w = weights[layer].contiguous()
        if _structured_zeros(w):
            continue
        if w.shape[1] != 8192 or w.shape[0] % 2 or w.shape[0] % 16:
            continue
        p = _p2_prep(_p2_pseudo(w))
        if not _p2_exact_escapes(w, p['base']):
            continue
        torch.cuda.synchronize()
        for R in (1, 2):
            tab, esc, mx, over = _p2_table_flat(w, p['base'], 8, R)
            if not over:
                break
        if over:
            continue
        if p['ok7']:
            p = dict(p, wq=p['wq7'], t0=p['t07'], t1=p['t17'])
        wq, sa, sb, sc = _p2_layout(p, ks, 'sweep')
        st['cells'][layer] = dict(wq=wq, tab=tab, t0=p['t0'], t1=p['t1'], base=p['base'], sa=sa, sb=sb, sc=sc, ks=ks, d=dd, f=R * 1000 + (32 if p['ok7'] else 0))
    return st

def _p2_kernel_fn(data, state):
    x, cfg = (data['x'], data['config'])
    layer, m, n = (cfg['layer'], cfg['m'], cfg['n'])
    c = state['cells'].get(layer)
    if m == 1 and c is not None and (n == state['w'][layer].shape[0]):
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        _p2__build().run(c['wq'], x.contiguous(), c['tab'], 0, out, c['t0'], c['t1'], c['base'], c['sa'], c['sb'], c['sc'], c['ks'], c['d'], c['f'])
        return out
    W = state['w'][layer][:n]
    if layer == 'router':
        return x.float() @ W.T
    return torch.mm(x, W.T)
_K['ext_gm12'] = {'prepare': _p2_prepare, 'kernel_fn': _p2_kernel_fn}
import os
import torch
from torch.utils.cpp_extension import load_inline
_p3_SRC = '\n\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n#include <cuda.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\ntypedef CUresult (*PFN_cuTensorMapEncodeTiled_v12000)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\ntemplate <int N> __device__ __forceinline__ void rtx_rk_wg(float* d, uint64_t a, uint64_t b);\ntemplate <> __device__ __forceinline__ void rtx_rk_wg<64>(float* d, uint64_t a, uint64_t b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));\n}\n\n#define STAMP(i) do { if constexpr (MD & 8) { if (tid == 0) { unsigned long long tt_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt_)); STP[blockIdx.x * 8 + (i)] = tt_; } } } while (0)\n#include <cuda_device_runtime_api.h>\n__device__ __forceinline__ uint4 ldnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\n__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void redv4(float* d, const float4& v) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};\\n" :: "l"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n}\ntemplate <int NB, int WN, int STG, int MINB, int EW>\n__global__ void __launch_bounds__(WN * 32, MINB) rtx_g(const uint8_t* A, const uint8_t* x, float* out, int M) {\n  constexpr int TW = NB * 8, PS = 2 / STG * 2, CH = 16 / WN;\n  __shared__ float red[WN * TW * 16];    // [warp][token][row]\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, rtx_g = lane >> 2, t = lane & 3;\n  const int ks = blockIdx.x, mt = blockIdx.y;\n  const bool zw = ks == 0 && w == 0;\n  if (zw && lane < M && lane < TW) {\n    uint4* z = (uint4*)(out + (size_t)lane * 256 + mt * 16);\n    const uint4 zz = make_uint4(0, 0, 0, 0);\n#pragma unroll\n    for (int i = 0; i < 4; i++) z[i] = zz;\n  }\n  if (zw) asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory");\n  float acc[NB][4];\n#pragma unroll\n  for (int n = 0; n < NB; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n  for (int ch = 0; ch < CH; ch++) {\n   const int c = (ks * WN + w) * CH + ch;\n   const uint8_t* ap = A + ((size_t)mt * 128 + c) * 4096 + lane * 16;\n#pragma unroll\n   for (int s = 0; s < STG; s++) {\n    uint4 a[PS], h[PS], b[NB][PS / 2];\n#pragma unroll\n    for (int j = 0; j < PS; j++) { a[j] = ldnc(ap + (s * PS + j) * 512); h[j] = ldnc(ap + 2048 + (s * PS + j) * 512); }\n#pragma unroll\n    for (int n = 0; n < NB; n++) {\n      const int q = n * 8 + rtx_g;\n      const uint8_t* xr = x + (size_t)(q < M ? q : M - 1) * 16384 + c * 128 + t * 32;\n#pragma unroll\n      for (int i = 0; i < PS / 2; i++) {\n        if (q < M) b[n][i] = __ldg((const uint4*)xr + s * (PS / 2) + i); else b[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    if (ch == 0 && s == 0) { if (!zw) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory"); if (EW == 1) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); }\n#pragma unroll\n    for (int j = 0; j < PS; j++)\n#pragma unroll\n      for (int n = 0; n < NB; n++) {\n        const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];\n        mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n        mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      }\n   }\n  }\n  if constexpr (EW == 0) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\n#pragma unroll\n  for (int n = 0; n < NB; n++) {\n    float* r = red + w * TW * 16 + (n * 8 + 2 * t) * 16 + rtx_g;\n    r[0] = acc[n][0]; r[16] = acc[n][1]; r[8] = acc[n][2]; r[24] = acc[n][3];\n  }\n  __syncthreads();\n  const int tok = tid >> 2, r0 = (tid & 3) * 4;\n  if (tok < M && tok < TW) {\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int ww = 0; ww < WN; ww++) {\n      const float4 v = *(const float4*)(red + ww * TW * 16 + tok * 16 + r0);\n      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;\n    }\n    redv4(out + (size_t)tok * 256 + mt * 16 + r0, s);\n  }\n}\n\n// clusters of S with every cluster on its own SMs: K ranges uneven by one unit, warps balanced, same ordered zero and reds.\ntemplate <int NB, int S, int WN, int PS, int NU>\n__global__ void __launch_bounds__(WN * 32, 1) rtx_gs(const uint8_t* A, const uint8_t* x, float* out, int M) {\n  constexpr int TW = NB * 8, NSPL = 4 / PS, TU = 128 * NSPL;\n  __shared__ float red[WN * TW * 16];    // [warp][token][row]\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, rtx_g = lane >> 2, t = lane & 3;\n  const int ks = blockIdx.x, mt = blockIdx.y;\n  const bool zw = ks == 0 && w == 0;\n  const int b0 = ks * TU / S, nn = (ks + 1) * TU / S - b0, ub = b0 + nn * w / WN, ue = b0 + nn * (w + 1) / WN;\n  if (zw && lane < M && lane < TW) {\n    uint4* z = (uint4*)(out + (size_t)lane * 256 + mt * 16);\n    const uint4 zz = make_uint4(0, 0, 0, 0);\n#pragma unroll\n    for (int i = 0; i < 4; i++) z[i] = zz;\n  }\n  if (zw) asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory");\n  float acc[NB][4];\n#pragma unroll\n  for (int n = 0; n < NB; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n  for (int u = 0; u < NU; u++) {\n    // no branch around the loads: a warp short of a unit reads its last unit again and skips the math\n    const int uq = ub + u, uu = uq < ue ? uq : (ue > b0 ? ue - 1 : b0), c = uu / NSPL, s = uu % NSPL;\n    const uint8_t* ap = A + ((size_t)mt * 128 + c) * 4096 + lane * 16;\n    uint4 a[PS], h[PS], b[NB][PS / 2];\n#pragma unroll\n    for (int j = 0; j < PS; j++) { a[j] = ldnc(ap + (s * PS + j) * 512); h[j] = ldnc(ap + 2048 + (s * PS + j) * 512); }\n#pragma unroll\n    for (int n = 0; n < NB; n++) {\n      const int q = n * 8 + rtx_g;\n      const uint8_t* xr = x + (size_t)(q < M ? q : M - 1) * 16384 + c * 128 + t * 32;\n#pragma unroll\n      for (int i = 0; i < PS / 2; i++) {\n        if (q < M) b[n][i] = __ldg((const uint4*)xr + s * (PS / 2) + i); else b[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    if (u == 0) { if (!zw) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory"); asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); }\n    if (uq < ue) {\n#pragma unroll\n      for (int j = 0; j < PS; j++)\n#pragma unroll\n        for (int n = 0; n < NB; n++) {\n          const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];\n          mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n          mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n        }\n    }\n  }\n#pragma unroll\n  for (int n = 0; n < NB; n++) {\n    float* r = red + w * TW * 16 + (n * 8 + 2 * t) * 16 + rtx_g;\n    r[0] = acc[n][0]; r[16] = acc[n][1]; r[8] = acc[n][2]; r[24] = acc[n][3];\n  }\n  __syncthreads();\n  const int tok = tid >> 2, r0 = (tid & 3) * 4;\n  if (tok < M && tok < TW) {\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int ww = 0; ww < WN; ww++) {\n      const float4 v = *(const float4*)(red + ww * TW * 16 + tok * 16 + r0);\n      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;\n    }\n    redv4(out + (size_t)tok * 256 + mt * 16 + r0, s);\n  }\n}\n#define GS16 rtx_gs<2, 6, 11, 4, 2>\n#define GS32 rtx_gs<4, 6, 11, 4, 2>\ntemplate <typename F> static int rtx_gs_occ(F f, int S, int T) {\n  cudaLaunchConfig_t cf{}; cf.gridDim = dim3(S, 16); cf.blockDim = dim3(T); cf.dynamicSmemBytes = 0; cf.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n  cf.attrs = at; cf.numAttrs = 1; int n = 0;\n  if (cudaOccupancyMaxActiveClusters(&n, f, &cf) != cudaSuccess) { cudaGetLastError(); return -1; }\n  return n;\n}\n// clusters that fit at S CTAs per cluster with that M\'s kernel; S == 0: CTAs of that kernel per SM\nint64_t rtx_occ(int64_t which, int64_t S) {\n  if (S == 0) {\n    int n = 0;\n    cudaError_t e = which == 16 ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, GS16, 11 * 32, 0) : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, GS32, 11 * 32, 0);\n    if (e != cudaSuccess) { cudaGetLastError(); return -1; }\n    return n;\n  }\n  if (which == 16) return rtx_gs_occ(GS16, S, 11 * 32);\n  return rtx_gs_occ(GS32, S, 11 * 32);\n}\nvoid rtx_run6(torch::Tensor A, torch::Tensor x, torch::Tensor out) {\n  const int M = x.size(0);\n  const uint8_t* a = (const uint8_t*)A.data_ptr(); const uint8_t* xp = (const uint8_t*)x.data_ptr(); float* o = out.data_ptr<float>();\n  const int WN = M <= 16 ? 11 : 11;\n  cudaLaunchConfig_t cf{}; cf.gridDim = dim3(6, 16); cf.blockDim = dim3(WN * 32); cf.dynamicSmemBytes = 0; cf.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 6; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n  cf.attrs = at; cf.numAttrs = 1;\n  if (M <= 16) cudaLaunchKernelEx(&cf, GS16, a, xp, o, M); else cudaLaunchKernelEx(&cf, GS32, a, xp, o, M);\n}\nint64_t rtx_run(torch::Tensor A, torch::Tensor x, torch::Tensor out, int64_t WN, int64_t STG, int64_t MINB, int64_t EW) {\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int M = x.size(0), NB = M <= 8 ? 1 : M <= 16 ? 2 : 4;\n  const uint8_t* a = (const uint8_t*)A.data_ptr(); const uint8_t* xp = (const uint8_t*)x.data_ptr(); float* o = out.data_ptr<float>();\n  cudaLaunchConfig_t cf{}; cf.gridDim = dim3(8, 16); cf.blockDim = dim3(WN * 32); cf.dynamicSmemBytes = 0; cf.stream = st; cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n  cf.attrs = at; cf.numAttrs = 1;\n#define L(nb, wn, sg, mb, ew) if (NB == nb && WN == wn && STG == sg && MINB == mb && EW == ew) { int n = 0; cudaOccupancyMaxActiveClusters(&n, rtx_g<nb, wn, sg, mb, ew>, &cf); cudaLaunchKernelEx(&cf, rtx_g<nb, wn, sg, mb, ew>, a, xp, o, M); return n; }\n#define LN(wn, sg, mb) L(1, wn, sg, mb, 1) L(2, wn, sg, mb, 1) L(4, wn, sg, mb, 1)\n  L(1, 16, 2, 2, 1) L(2, 16, 2, 2, 1) L(4, 8, 1, 2, 1)\n  return -1;\n}\n\n\n#undef GS16\n#undef GS32\n#undef L\n#undef LN\n#undef STAMP\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n#include <cuda.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_device_runtime_api.h>\n\nnamespace routertail {\n\n\ntypedef CUresult (*PFN_cuTensorMapEncodeTiled_v12000)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\ntemplate <int N> __device__ __forceinline__ void rk_wg(float* d, uint64_t a, uint64_t b);\ntemplate <> __device__ __forceinline__ void rk_wg<64>(float* d, uint64_t a, uint64_t b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));\n}\n\n#define STAMP(i) do { if constexpr (MD & 8) { if (tid == 0) { unsigned long long tt_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt_)); STP[blockIdx.x * 8 + (i)] = tt_; } } } while (0)\n__device__ __forceinline__ uint4 tail_ldnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\n__device__ __forceinline__ void tail_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void tail_redv4(float* d, const float4& v) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};\\n" :: "l"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n}\ntemplate <int NB, int WN, int STG, int MINB, int EW>\n__global__ void __launch_bounds__(WN * 32, MINB) g(const uint8_t* A, const uint8_t* x, float* out, int M) {\n  constexpr int TW = NB * 8, PS = 2 / STG * 2, CH = 16 / WN;\n  __shared__ float red[WN * TW * 16];    // [warp][token][row]\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n  const int ks = blockIdx.x, mt = blockIdx.y;\n  const bool zw = ks == 0 && w == 0;\n  if (zw && lane < M && lane < TW) {\n    uint4* z = (uint4*)(out + (size_t)lane * 256 + mt * 16);\n    const uint4 zz = make_uint4(0, 0, 0, 0);\n#pragma unroll\n    for (int i = 0; i < 4; i++) z[i] = zz;\n  }\n  if (zw) asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory");\n  float acc[NB][4];\n#pragma unroll\n  for (int n = 0; n < NB; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n  for (int ch = 0; ch < CH; ch++) {\n   const int c = (ks * WN + w) * CH + ch;\n   const uint8_t* ap = A + ((size_t)mt * 128 + c) * 4096 + lane * 16;\n#pragma unroll\n   for (int s = 0; s < STG; s++) {\n    uint4 a[PS], h[PS], b[NB][PS / 2];\n#pragma unroll\n    for (int j = 0; j < PS; j++) { a[j] = tail_ldnc(ap + (s * PS + j) * 512); h[j] = tail_ldnc(ap + 2048 + (s * PS + j) * 512); }\n#pragma unroll\n    for (int n = 0; n < NB; n++) {\n      const int q = n * 8 + g;\n      const uint8_t* xr = x + (size_t)(q < M ? q : M - 1) * 16384 + c * 128 + t * 32;\n#pragma unroll\n      for (int i = 0; i < PS / 2; i++) {\n        if (q < M) b[n][i] = __ldg((const uint4*)xr + s * (PS / 2) + i); else b[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    if (ch == 0 && s == 0) { if (!zw) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory"); if (EW == 1) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); }\n#pragma unroll\n    for (int j = 0; j < PS; j++)\n#pragma unroll\n      for (int n = 0; n < NB; n++) {\n        const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];\n        tail_mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n        tail_mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      }\n   }\n  }\n  if constexpr (EW == 0) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\n#pragma unroll\n  for (int n = 0; n < NB; n++) {\n    float* r = red + w * TW * 16 + (n * 8 + 2 * t) * 16 + g;\n    r[0] = acc[n][0]; r[16] = acc[n][1]; r[8] = acc[n][2]; r[24] = acc[n][3];\n  }\n  __syncthreads();\n  const int tok = tid >> 2, r0 = (tid & 3) * 4;\n  if (tok < M && tok < TW) {\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int ww = 0; ww < WN; ww++) {\n      const float4 v = *(const float4*)(red + ww * TW * 16 + tok * 16 + r0);\n      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;\n    }\n    tail_redv4(out + (size_t)tok * 256 + mt * 16 + r0, s);\n  }\n}\nint64_t run(torch::Tensor A, torch::Tensor x, torch::Tensor out, int64_t WN, int64_t STG, int64_t MINB, int64_t EW) {\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int M = x.size(0), NB = M <= 8 ? 1 : M <= 16 ? 2 : 4;\n  const uint8_t* a = (const uint8_t*)A.data_ptr(); const uint8_t* xp = (const uint8_t*)x.data_ptr(); float* o = out.data_ptr<float>();\n  cudaLaunchConfig_t cf{}; cf.gridDim = dim3(8, 16); cf.blockDim = dim3(WN * 32); cf.dynamicSmemBytes = 0; cf.stream = st; cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n  cf.attrs = at; cf.numAttrs = 1;\n#define L(nb, wn, sg, mb, ew) if (NB == nb && WN == wn && STG == sg && MINB == mb && EW == ew) { int n = 0; cudaOccupancyMaxActiveClusters(&n, g<nb, wn, sg, mb, ew>, &cf); cudaLaunchKernelEx(&cf, g<nb, wn, sg, mb, ew>, a, xp, o, M); return n; }\n#define LN(wn, sg, mb) L(1, wn, sg, mb, 1) L(2, wn, sg, mb, 1) L(4, wn, sg, mb, 1)\n  L(1, 16, 2, 2, 1) L(2, 16, 2, 2, 1) L(4, 8, 1, 2, 1)\n  return -1;\n}\n\n// ============================================================================ rk: router GEMM, m 33..256 (sm_90)\n// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).\n// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)\n// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.\n// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).\n// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is\n// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is\n// cleared inside the kernel: every CTA\'s helper warp reads the grid counter of this grid size (generation =\n// value / grid: earlier launches\' counts are complete and this CTA has not counted yet), clears its slice of out,\n// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers\'\n// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.\n#define RK_QS 6\n__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024\n  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }\n__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\n__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n.reg .pred P1;\\nRKW_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@!P1 bra RKW_%=;\\n}\\n" :: "r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\n__device__ __forceinline__ void rk_wgmma_old(float d[4][8], uint64_t da, uint64_t db) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\\n"\n               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])\n               : "l"(da), "l"(db));\n}\n\ntemplate <int MD, int BN, int QS, int ET>\n__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX, unsigned long long* STP,\n                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {\n  constexpr int BM = 64, NJ = BN / 16;\n  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;\n  extern __shared__ __align__(1024) unsigned char rk_smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;\n  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;\n  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  STAMP(0);\n  if constexpr (ET) {\n    if (tid == 128) {\n      for (int i = 0; i < QS; ++i) rk_mbar_init(fullb + 8 * i, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n      rk_mbar_expect(fullb, ST);\n      rk_tma2d(sbase, &mapW, fullb, kb0 * 64, rt * BM);\n      rk_tma2d(sbase + BM * 128, &mapW, fullb, 8192 + kb0 * 64, rt * BM);\n      rk_tma2d(sbase + W_BYTES, &mapX, fullb, kb0 * 64, tt * BN);\n    }\n    if (tid == 0) {\n      for (int i = 0; i < QS; ++i) rk_mbar_init(emptyb + 8 * i, 1);\n      rk_mbar_init(zbar, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n  } else if (tid == 0) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }\n    rk_mbar_init(zbar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  STAMP(1);\n  if (warp == 5) {\n    if constexpr (MD & 2) { if (lane == 0) rk_mbar_arrive(zbar); return; }   // helper: clear this CTA\'s slice of out, count it, wait for every slice, release the adds\n    int target = 0;\n    if (lane == 0) {\n      int v;\n      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;\n    }\n    const int n4 = M * 64;   // float4s in out\n    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;\n    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);\n    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n    __syncwarp();\n    if (lane == 0) {\n      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      unsigned long long t0, t1;\n      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n      for (;;) {\n        int v;\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n        if (v - target >= 0) break;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));\n        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node\n        __nanosleep(128);\n      }\n      rk_mbar_arrive(zbar);\n    }\n    return;\n  }\n  if (warp == 4) {   // producer\n    if (lane == 0) {\n      for (int i = ET ? 1 : 0; i < nk; ++i) {\n        const int s = i % QS;\n        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);\n        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;\n        rk_mbar_expect(fb, ST);\n        const int kb = kb0 + i;\n        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);\n        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);\n        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);\n      }\n    }\n    return;\n  }\n  // consumer warpgroup\n  float d[NJ][8];\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;\n  for (int i = 0; i < nk; ++i) {\n    const int s = i % QS;\n    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);\n    if (i == 0) STAMP(2);\n    if (i == nk - 1) STAMP(3);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    const uint32_t a = sbase + s * ST, b = a + W_BYTES;\n#pragma unroll\n    for (int k16 = 0; k16 < 4; ++k16) {\n      rk_wg<BN>(&d[0][0], rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));\n      rk_wg<BN>(&d[0][0], rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1\'s wgmmas are done\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n  STAMP(4);\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");\n  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds\n  constexpr int TP = 68;\n  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));\n  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int cl = j * 16 + h * 8 + (tid & 3) * 2;\n      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];\n      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];\n    }\n  asm volatile("bar.sync 1, 128;" ::: "memory");\n  STAMP(5);\n  rk_mbar_wait(zbar, 0);\n  STAMP(6);   // every CTA\'s slice of out is clear (acquired by the helper warp)\n  if constexpr (!(MD & 1)) for (int idx = tid; idx < BN * 16; idx += 128) {\n    const int tk = idx >> 4, qd = idx & 15;\n    const int c = tt * BN + tk;\n    if (c < M) {\n      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);\n      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"\n                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n  }\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult qr; void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);\n    \n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\nstatic CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols, int bx) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)bx}; cuuint32_t estr[2] = {1, 1};\n  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  \n  return m;\n}\n\ntemplate <int MD, int BN, int QS, int ET>\nvoid go(const CUtensorMap& mw, const CUtensorMap& mx, float* o, int M, int S, int ntt, int* z, unsigned long long* st) {\n  const int smem = 1024 + QS * (2 * 64 * 128 + BN * 128) + 8 * (2 * QS + 1) + 64;\n  static bool attr = false;\n  if (!attr) { cudaFuncSetAttribute(rk_kernel<MD, BN, QS, ET>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }\n  rk_kernel<MD, BN, QS, ET><<<4 * ntt * S, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, st, o, M, S, ntt, z);\n}\nvoid rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc, at::Tensor st, int64_t ET, int64_t BN, int64_t QS) {\n  const int M = x.size(0), ntt = (M + BN - 1) / BN;\n  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384, 64), mx = rk_map(x.data_ptr(), M, 8192, (int)BN);\n  unsigned long long* sp = (unsigned long long*)st.data_ptr();\n  int* z = zc.data_ptr<int>() + ntt; float* o = out.data_ptr<float>();\n#define C(et, bn, qs) if (ET == et && BN == bn && QS == qs) { go<0, bn, qs, et>(mw, mx, o, M, (int)S, ntt, z, sp); return; }\n  C(1, 64, 6) C(1, 64, 8)\n}\n\n}\n\nint64_t tail_run(torch::Tensor A,torch::Tensor x,torch::Tensor out,int64_t wn,int64_t stg,int64_t mb,int64_t ew) {\n  return routertail::run(A,x,out,wn,stg,mb,ew);\n}\nvoid tail_rk(torch::Tensor W,torch::Tensor x,torch::Tensor out,int64_t split,torch::Tensor zc,torch::Tensor stamps,int64_t a,int64_t b,int64_t c) {\n  routertail::rk(W,x,out,split,zc,stamps,a,b,c);\n}\n'
_p3_DECL = 'int64_t rtx_run(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);  void rtx_run6(torch::Tensor, torch::Tensor, torch::Tensor); int64_t rtx_occ(int64_t, int64_t); int64_t tail_run(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t,int64_t); void tail_rk(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);'
_p3_PLAN6 = None

def _p3__ext():
    os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
    return _prep_inline('router_all_d303aca1e31f', cpp_sources=_p3_DECL, cuda_sources=_p3_SRC, functions=['rtx_run', 'rtx_run6', 'rtx_occ', 'tail_run', 'tail_rk'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-DNDEBUG'], verbose=False)

def _p3__pack(w):
    N, K = w.shape
    v = w.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

def _p3__cfg(m):
    return (16, 2, 2, 1) if m <= 16 else (8, 1, 2, 1)

def _p3__plan6(ext):
    per_sm, c8, c6 = (ext.rtx_occ(32, 0), ext.rtx_occ(32, 8), ext.rtx_occ(32, 6))
    ok = per_sm == 1 and 0 <= c8 < 16 and (c6 >= 16) and (ext.rtx_occ(16, 6) >= 16)
    return ok

def _p3_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    r = weights['router']
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state['router_hi_t'] = hi.t().contiguous()
    state['router_lo_t'] = lo.t().contiguous()
    state['A'] = torch.stack([_p3__pack(hi), _p3__pack(lo)], 2).reshape(16, 128, -1).contiguous()
    state['Wc'] = torch.cat([hi, lo], 1).contiguous()
    state['zc'] = torch.zeros(16, dtype=torch.int32, device=r.device)
    state['st'] = torch.zeros(64, dtype=torch.int64, device=r.device)
    state['ext'] = None
    try:
        ext = _p3__ext()
        ok = True
        for m in (1, 16, 32):
            x = torch.zeros((m, 8192), dtype=torch.bfloat16, device=r.device)
            o = torch.empty((m, 256), dtype=torch.float32, device=r.device)
            ok = ok and ext.rtx_run(state['A'], x, o, *_p3__cfg(m)) >= 16
        torch.cuda.synchronize()
        state['ext'] = ext if ok else None
        state['plan6'] = False
        if ok:
            pl = _p3__plan6(ext) if _p3_PLAN6 is None else _p3_PLAN6
            if pl:
                for m in (16, 32):
                    x = torch.zeros((m, 8192), dtype=torch.bfloat16, device=r.device)
                    ext.rtx_run6(state['A'], x, torch.empty((m, 256), dtype=torch.float32, device=r.device))
                torch.cuda.synchronize()
            state['plan6'] = pl
    except Exception as e:
        pass
    return state

def _p3_kernel_fn(data, state):
    x, layer, n = (data['x'], data['config']['layer'], data['config']['n'])
    m = x.shape[0]
    if m <= 32 and state['ext'] is not None:
        x = x.contiguous()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        if m > 8 and state['plan6']:
            state['ext'].rtx_run6(state['A'], x, out)
        else:
            state['ext'].rtx_run(state['A'], x, out, *_p3__cfg(m))
        return out
    w = state[layer][:n]
    return torch.nn.functional.linear(x.float(), w) if layer == 'router' else torch.nn.functional.linear(x, w)
_K['ext_router6d3'] = {'prepare': _p3_prepare, 'kernel_fn': _p3_kernel_fn}
import os
import torch
from torch.utils.cpp_extension import load_inline

def _p4__ext():
    return _p3__ext()

def _p4__pack(w):
    N, K = w.shape
    v = w.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

def _p4__cfg(m):
    return (16, 2, 2, 1) if m <= 16 else (8, 1, 2, 1)

def _p4_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    r = weights['router']
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state['router_hi_t'] = hi.t().contiguous()
    state['router_lo_t'] = lo.t().contiguous()
    state['A'] = torch.stack([_p4__pack(hi), _p4__pack(lo)], 2).reshape(16, 128, -1).contiguous()
    state['Wc'] = torch.cat([hi, lo], 1).contiguous()
    state['zc'] = torch.zeros(16, dtype=torch.int32, device=r.device)
    state['st'] = torch.zeros(64, dtype=torch.int64, device=r.device)
    state['ext'] = None
    try:
        ext = _p4__ext()
        ok = True
        for m in (1, 16, 32):
            x = torch.zeros((m, 8192), dtype=torch.bfloat16, device=r.device)
            o = torch.empty((m, 256), dtype=torch.float32, device=r.device)
            ok = ok and ext.tail_run(state['A'], x, o, *_p4__cfg(m)) >= 16
        torch.cuda.synchronize()
        state['ext'] = ext if ok else None
    except Exception as e:
        pass
    return state

def _p4_kernel_fn(data, state):
    x, layer, n = (data['x'], data['config']['layer'], data['config']['n'])
    if layer != 'router':
        return torch.mm(x, state[layer][:n].t())
    m = x.shape[0]
    if m <= 32 and state['ext'] is not None:
        x = x.contiguous()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        state['ext'].tail_run(state['A'], x, out, *_p4__cfg(m))
        return out
    if m <= 256 and state['ext'] is not None:
        x = x.contiguous()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        ntt = (m + 63) // 64
        state['ext'].tail_rk(state['Wc'], x, out, min({1: 32, 2: 16, 3: 11, 4: 8}[ntt], 132 // (4 * ntt)), state['zc'], state['st'], 1, 64, 8 if ntt == 4 else 6)
        return out
    acc = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
    acc += torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
    return acc
_K['ext_router_c'] = {'prepare': _p4_prepare, 'kernel_fn': _p4_kernel_fn}
import torch
from torch.utils.cpp_extension import load_inline
_p5_EXPONENT_WINDOW = 8
_p5_EXPONENT_VALUES = 128
_p5_MAX_ESCAPE_DENOMINATOR = 200
_p5_BASE4_REPLICATE = 16843009
_p5_CUDA_SRC = '\n#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n\n__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));\n  return d;\n}\n\n__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {\n  // c ? b : a, bitwise\n  uint32_t d;\n  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));\n  return d;\n}\n\n// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw\n// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).\n// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).\n__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {\n  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;\n  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;\n  r[0] = prmt(lw0, ha, 0x5140);\n  r[1] = prmt(lw0, ha, 0x7362);\n  r[2] = prmt(lw1, hb, 0x5140);\n  r[3] = prmt(lw1, hb, 0x7362);\n}\n\ntemplate <typename T> __device__ __forceinline__ T cvt_out(float v);\ntemplate <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }\ntemplate <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }\n\n// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.\n// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low\n//   bytes of the lane\'s 32 weights of 4 k-steps, part 2 = their 32 codes.\n// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).\n// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).\n// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).\n// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).\n@@MBAR@@\n@@BODY@@\n'
_p5_MBAR_HELPERS = '\n// ------------------------------------------------------------------ mbarrier / bulk copy helpers\n__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {\n  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\n__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {\n  while (!mbar_test(bar, parity)) {}\n}\n// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the\n// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling\n__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");\n  } while (!ok);\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t bar) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");\n}\n__device__ __forceinline__ void named_bar(int id, int n) {\n  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");\n}\n__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");\n}\n// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,\n// x evict_last\n__device__ __forceinline__ uint64_t l2_pol_ef() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ uint64_t l2_pol_el() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)\n__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"\n                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  } while (!ok);\n}\n\n'
_p5_WG_HELPERS = '\n// ---------------------------------------------------------------- wgmma helpers (sm_90a)\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\n// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)\n__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32;       // SBO\n  d |= (uint64_t)1 << 62;                 // 128B swizzle\n  return d;\n}\n\n\n'

def _p5_wgmma_rs_defs(bns):
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ', '.join((f'%{i}' for i in range(nacc)))
        a0 = nacc
        cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
        pi = a0 + 5
        out.append(f'\n    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\n    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n      asm volatile("{{\\n"\n          ".reg .pred p;\\n"\n          "setp.ne.b32 p, %{pi}, 0;\\n"\n          "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n          "{{{regs}}}, {{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n"\n          "}}\\n"\n          : {cons}\n          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n    }}')
    return '\n'.join(out)
_p5_MAP_SRC = '\n#include <cudaTypedefs.h>\n#include <cstring>\n__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());\n}\n__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());\n}\n__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 get_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult q;\n    void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);\n    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\n\n// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]\nstatic CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {\n  CUtensorMap mp;\n  cuuint64_t dims[3] = {64, m, k / 64};\n  cuuint64_t strides[2] = {k * 2, 128};\n  cuuint32_t box[3] = {64, box_rows, units};\n  cuuint32_t estr[3] = {1, 1, 1};\n  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);\n  return mp;\n}\n\nstatic CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows};\n  cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, box_rows};\n  cuuint32_t estr[2] = {1, 1};\n  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n  return m;\n}\n\n'
_p5_SK2_SRC = '\n\n#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))\n\n__device__ __forceinline__ uint32_t sk2_rol4(uint32_t v) { uint32_t r; asm("shf.l.wrap.b32 %0, %1, %2, 4;" : "=r"(r) : "r"(v), "r"(v)); return r; }\n__device__ __forceinline__ void decode7(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t bR, uint32_t* r) {\n  const uint32_t ha = (nw & 0x87878787u) | bR, hb = (sk2_rol4(nw) & 0x87878787u) | bR;\n  r[0] = prmt(lw0, ha, 0x5140);\n  r[1] = prmt(lw0, ha, 0x7362);\n  r[2] = prmt(lw1, hb, 0x5140);\n  r[3] = prmt(lw1, hb, 0x7362);\n}\n// ============================================================================ sk2 (m <= 32): swapped operands\n// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),\n// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole\n// K: no cross-CTA reduction.  Warps split the CTA\'s rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).\n// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA\'s weights.\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,\n          bool PK, bool LAST, bool D7, bool MRG>\n__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)\nsk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,\n           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,\n           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,\n           unsigned long long* __restrict__ dbg) {\n\n  constexpr int NW = NWR * WSK;\n  constexpr int NC = NW * 32;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XT = TOKR * 128;\n  constexpr int XBY = UPS * XT;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores\n  constexpr int CP = COMP ? RP : R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * SST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;\n  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");\n  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);\n  constexpr int CSZ = (TOKS * CP + 3) & ~3;\n  float* peer = corr + CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums\n  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes\n  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)\n  const uint32_t xlb = zrow + 128, wlb = zrow + 136;   // LAST: the last stage\'s barriers, x and one per consumer warp\n  static_assert(!COMP || CL == 1, "sk2: row-owned escapes are written for one CTA per row block");\n  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)\n  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M\n  // read zrow); else the full TOKR-row tile with compile-time addressing\n  const int Mb = PK ? M : TOKR;\n  const uint32_t XU = (uint32_t)Mb * 128u;\n  const uint32_t XBYr = UPS * XU;\n  // the ring is reused once every stage is consumed; a merged epilogue has its own region and no first barrier\n  float* red = MRG ? reinterpret_cast<float*>(gbase + ((((reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128 + 8 * (NW + 1)) - gbase) + 15) & ~15)) : reinterpret_cast<float*>(gbase);\n\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0\n  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n  const int tst = K / (UPS * 64);                      // stages over all of K\n  const int gs0 = (crank * tst) / CL;                  // this CTA\'s first stage (uneven split for CL = 3)\n  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count\n  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)\n  const uint8_t* wsrc = Ws + (size_t)cta * WBY;\n  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;\n\n  if (tid == 0) {\n    // stage 0 first of all (the first bytes\' latency is the ramp of the whole kernel): the weight copy needs only\n    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster\n    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier\n    // is initialized and fenced before the first copy.\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");\n    mbar_init(full0, 1);\n    if constexpr (CL > 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    mbar_expect_tx(full0, XBYr + WBY);\n    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);\n    if (COMP) {   // this CTA\'s escape table\n      if constexpr (CL == 1) {\n        mbar_init(pbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n      }\n      mbar_expect_tx(pbar, pmax * 8);\n      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);\n    }\n    if constexpr (CL == 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      if (!COMP) mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      if constexpr (LAST) { mbar_init(xlb, 1); for (int i = 0; i < NW; ++i) mbar_init(wlb + 8 * i, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n  }\n  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;\n  if constexpr (COMP) { if (warp == NW + 1) { for (int i = lane; i < TOKS * CP; i += 32) corr[i] = 0.f; } }   // one correction array, zero before anyone starts\n  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0\'s qbar initialized before\n  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores\n  __syncthreads();\n  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above\n\n  if (warp == NW) {\n    // producer warp: lane 0 refills the ring\n    if (lane == 0) {\n      for (int st = 1; st < nst; ++st) {\n        const int slot = st % NSTAGE;\n        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);\n        const uint32_t s0 = sbase + slot * SST;\n        if constexpr (LAST) {\n          if (st == nst - 1) {\n            mbar_expect_tx(xlb, XBYr);\n            tma_load_3d(s0, &xmap, xlb, 0, 0, (gs0 + st) * UPS);\n            for (int w_ = 0; w_ < NW; ++w_) {\n              mbar_expect_tx(wlb + 8 * w_, WBY / NW);\n              bulk_g2s(s0 + XBY + w_ * (WBY / NW), wsrc + (size_t)(gs0 + st) * wstride + w_ * (WBY / NW), WBY / NW, wlb + 8 * w_);\n            }\n            continue;\n          }\n        }\n        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);\n        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n  if (warp >= NW + 1) {\n    // NESC escape warps: each owns the rows with row % NESC == its index and walks its own list (k order, ends at k 0xFFFF), so the\n    // warps share one correction array with no atomics. Every warp observes every stage and hands it back. Lane t owns token t.\n    const int ew = warp - (NW + 1);\n    if (COMP) {\n      mbar_wait_sleep(pbar, 0);\n      const uint32_t bq = base4 & 0xFFu;\n      const int2 h_ = ptab_s[0];\n      int pe = (ew < 2 ? (h_.x >> (16 * ew)) : (h_.y >> (16 * (ew - 2)))) & 0xFFFF;\n      constexpr int KST = UPS * 64;\n      for (int st = 0; st < nst; ++st) {\n        const int kbeg = st * KST, kend = kbeg + KST, slot = st % NSTAGE;\n        if constexpr (LAST) { if (st == nst - 1) SK2_WAIT(xlb, 0); else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1); }\n        else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);\n        const unsigned char* xs = gbase + slot * SST;\n        for (;;) {\n          const int2 e = ptab_s[pe];\n          const int kk = e.x & 0xFFFF;\n          if (kk >= kend) break;\n          if (lane < M) {\n            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;\n            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(\n                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);\n            corr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);\n          }\n          ++pe;\n        }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n    }\n    mbar_arrive(cbar);\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n\n  // ---------------- consumers\n  const int wr = warp / WSK, wk = warp % WSK;\n  const uint32_t bR_ = ((base4 >> 8) & 0xFFu) * 0x01010101u;\n  const float wsc_ = D7 ? __uint_as_float((uint32_t)(127 - 2 * ((int)((base4 >> 8) & 0xFFu) - (int)(base4 & 0xFFu))) << 23) : 1.f;\n  const int g = lane >> 2, t4 = lane & 3;\n  const int q = lane >> 3;\n  const int chi = q >> 1;\n  int trow[MT];\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);\n  float acc[NACC][MT][NT][4];\n#pragma unroll\n  for (int c = 0; c < NACC; ++c)\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;\n\n  for (int st = 0; st < (LAST ? nst - 1 : nst); ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    const uint32_t s0 = sbase + slot * SST;\n#pragma unroll\n    for (int uu = 0; uu < UPW; ++uu) {\n      const int ui = wk * UPW + uu;\n      const uint32_t xt = s0 + ui * XU;\n      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;\n      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)\n      uint4 lw[NT];\n      uint2 cw[NT];\n      uint32_t b[NT][8];\n      uint32_t bl[HL ? NT : 1][8];\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if constexpr (COMP) {\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));\n          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));\n        } else {\n          const uint32_t a0 = wb + nt * TU + lane * 32;\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));\n          if constexpr (HL) {\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));\n          }\n        }\n      }\n      uint32_t a[4][MT][4];\n      {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n          for (int mt = 0; mt < MT; ++mt)\n            ldsm_x4((PK && trow[mt] >= M) ? zrow\n                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),\n                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);\n      }\n      // the stage\'s shared memory is in registers now: hand the slot back before decoding and multiplying\n      if (UPW == 1 && uu == 0) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n      // 2) decode\n      if constexpr (COMP) {\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          if constexpr (D7) {\n            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);\n            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);\n          } else {\n            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);\n            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);\n          }\n        }\n      }\n      // 3) tensor-core work: independent accumulators per k-step\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n#pragma unroll\n        for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n          for (int nt = 0; nt < NT; ++nt) {\n            constexpr int HM = HL ? 2 : 1;\n            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);\n            if constexpr (HL)\n              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n    }\n    if (UPW > 1) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n    }\n  }\n\n  if constexpr (LAST) {   // the last stage runs as soon as this warp\'s own bytes are in\n    const int st = nst - 1, slot = st % NSTAGE;\n    mbar_wait(xlb, 0);\n    mbar_wait(wlb + 8 * warp, 0);\n    const uint32_t s0 = sbase + slot * SST;\n#pragma unroll\n    for (int uu = 0; uu < UPW; ++uu) {\n      const int ui = wk * UPW + uu;\n      const uint32_t xt = s0 + ui * XU;\n      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;\n      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)\n      uint4 lw[NT];\n      uint2 cw[NT];\n      uint32_t b[NT][8];\n      uint32_t bl[HL ? NT : 1][8];\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if constexpr (COMP) {\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));\n          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));\n        } else {\n          const uint32_t a0 = wb + nt * TU + lane * 32;\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));\n          if constexpr (HL) {\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));\n          }\n        }\n      }\n      uint32_t a[4][MT][4];\n      {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n          for (int mt = 0; mt < MT; ++mt)\n            ldsm_x4((PK && trow[mt] >= M) ? zrow\n                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),\n                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);\n      }\n      // the stage\'s shared memory is in registers now: hand the slot back before decoding and multiplying\n      if (false) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n      // 2) decode\n      if constexpr (COMP) {\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          if constexpr (D7) {\n            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);\n            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);\n          } else {\n            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);\n            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);\n          }\n        }\n      }\n      // 3) tensor-core work: independent accumulators per k-step\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n#pragma unroll\n        for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n          for (int nt = 0; nt < NT; ++nt) {\n            constexpr int HM = HL ? 2 : 1;\n            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);\n            if constexpr (HL)\n              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n\n    }\n  }\n  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)\n  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring\'s x tiles until it is done\n  if (CL > 1 && crank > 0) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0\'s qbar is initialized\n    // ranks > 0: every accumulator goes straight into rank 0\'s peer buffer (slot crank - 1) by st.async\n    // (completes rank 0\'s qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0\'s\n    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);\n    uint32_t peer_r, qbar_r;\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        const int row = (wr * NT + nt) * 8 + 2 * t4;\n        const int tok = mt * 16 + g;\n        float v[4];\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          v[e] = acc[0][mt][nt][e];\n#pragma unroll\n          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n        }\n        if (COMP && wk == 0) {\n          v[0] += corr[tok * CP + row];\n          v[1] += corr[tok * CP + row + 1];\n          if (tok + 8 < 32) {\n            v[2] += corr[(tok + 8) * CP + row];\n            v[3] += corr[(tok + 8) * CP + row + 1];\n          }\n        }\n        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");\n      }\n    return;\n  }\n  if constexpr (MRG) {\n    if (wk > 0) {\n#pragma unroll\n      for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;\n          float v[4];\n#pragma unroll\n          for (int e = 0; e < 4; ++e) {\n            v[e] = acc[0][mt][nt][e];\n#pragma unroll\n            for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n          }\n          float* r0 = red + ((wk - 1) * TOKS + tok) * RP + row;\n          *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);\n          *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);\n        }\n    }\n    named_bar(1, NC);\n    if (wk > 0) return;\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;\n        float v[4];\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          v[e] = acc[0][mt][nt][e];\n#pragma unroll\n          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n        }\n#pragma unroll\n        for (int w_ = 1; w_ < WSK; ++w_) {\n          const float2 a0 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok) * RP + row), a1 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok + 8) * RP + row);\n          v[0] += a0.x; v[1] += a0.y; v[2] += a1.x; v[3] += a1.y;\n        }\n        const float2 c0 = *reinterpret_cast<const float2*>(corr + tok * CP + row), c1 = *reinterpret_cast<const float2*>(corr + (tok + 8) * CP + row);\n        const __nv_bfloat162 lo_ = __floats2bfloat162_rn(v[0] * wsc_ + c0.x, v[1] * wsc_ + c0.y), hi_ = __floats2bfloat162_rn(v[2] * wsc_ + c1.x, v[3] * wsc_ + c1.y);\n        if (tok < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + cta * R + row) = lo_;\n        if (tok + 8 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok + 8) * N + cta * R + row) = hi_;\n      }\n    return;\n  }\n  named_bar(1, NC);\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int row = (wr * NT + nt) * 8 + 2 * t4;\n      const int tok = mt * 16 + g;\n      float* r0 = red + (wk * TOKS + tok) * RP + row;\n      float v[4];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) {\n        v[e] = acc[0][mt][nt][e];\n#pragma unroll\n        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n      }\n      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);\n      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);\n    }\n  named_bar(1, NC);\n  if constexpr (CL > 1) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    mbar_wait_cluster(qbar, 0);\n  }\n  constexpr int R4 = R / 4;\n  for (int idx = tid; idx < R4 * M; idx += NC) {\n    const int tt = idx / R4, row = (idx - tt * R4) * 4;\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    if constexpr (COMP) v = *reinterpret_cast<const float4*>(corr + tt * CP + row);\n#pragma unroll\n    for (int w = 0; w < WSK; ++w) {\n      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);\n      v.x += p.x * wsc_; v.y += p.y * wsc_; v.z += p.z * wsc_; v.w += p.w * wsc_;\n#pragma unroll\n      for (int c = 0; c < CL - 1; ++c) {\n        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);\n        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;\n      }\n    }\n    OutT* o = out + (size_t)tt * N + cta * R + row;\n    if (COMP && ptab_s[1].x != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous\n      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[1].x)[row];\n    if constexpr (sizeof(OutT) == 4) {\n      *reinterpret_cast<float4*>(o) = v;\n    } else {\n      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);\n      uint2 pk;\n      pk.x = *reinterpret_cast<uint32_t*>(&lo);\n      pk.y = *reinterpret_cast<uint32_t*>(&hi);\n      *reinterpret_cast<uint2*>(o) = pk;\n    }\n  }\n}\n\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT, bool LAST, bool D7, bool MRG>\nstatic void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,\n                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {\n  constexpr int NW = NWR * WSK;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XBY = UPS * TOKR * 128;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);\n  constexpr int CP = COMP ? RP : R + 1;\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)((TOKS * CP + 3) & ~3) * 4 +\n                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128 + 8 * (NW + 1) + (MRG ? (size_t)WSK * TOKS * RP * 4 + 16 : 0);\n  auto go = [&](auto pkc) {\n    constexpr bool PK = decltype(pkc)::value;\n    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, LAST, D7, MRG>;\n    static bool attr_done = false;\n    if (!attr_done) {\n      int dev = 0, optin = 0;\n      cudaGetDevice(&dev);\n      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n      cudaFuncAttributes fa;\n      cudaFuncGetAttributes(&fa, kern);\n      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n      attr_done = true;\n    }\n    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);\n    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());\n    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());\n    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());\n    if constexpr (CL > 1) {\n      cudaLaunchConfig_t lc = {};\n      lc.gridDim = dim3(N / R * CL);\n      lc.blockDim = dim3((NW + 1 + NESC) * 32);\n      lc.dynamicSmemBytes = smem;\n      lc.stream = at::cuda::getCurrentCUDAStream();\n      cudaLaunchAttribute at_[1];\n      at_[0].id = cudaLaunchAttributeClusterDimension;\n      at_[0].val.clusterDim.x = CL;\n      at_[0].val.clusterDim.y = 1;\n      at_[0].val.clusterDim.z = 1;\n      lc.attrs = at_;\n      lc.numAttrs = 1;\n      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));\n    } else {\n      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,\n                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);\n      C10_CUDA_KERNEL_LAUNCH_CHECK();\n    }\n  };\n  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});\n}\n\nvoid sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {\n  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;\n  @@SK2_DISPATCH@@\n  TORCH_CHECK(false, "sk2: no config");\n}\n'
_p5_CPP_SRC = '\nvoid skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n                torch::Tensor ptab, int64_t pmax, int64_t base4,\n                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,\n                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);\nvoid gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);\nvoid wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,\n          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);\nvoid gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n        int64_t cl, int64_t nstage);\nvoid sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);\nvoid rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);\nvoid sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);\nvoid cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);\nvoid gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n         int64_t cl, int64_t nstage);\nvoid rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);\n'

def _p5__exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=_p5_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + _p5_EXPONENT_WINDOW].sum() for b in range(_p5_EXPONENT_VALUES - _p5_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, _p5_EXPONENT_WINDOW - 1))

def _p5__escapes(e71, base):
    return (e71 < base) | (e71 > base + _p5_EXPONENT_WINDOW - 1)

def _p5_sk2_tileunits(w):
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def _p5_sk2_compress(w):
    n, k = w.shape
    tu = _p5_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8
    low = bits & 255
    e71 = hi & 127
    sign = hi >> 7
    base, o = _p5__exponent_window(e71)
    code = sign << 3 | o
    esc = _p5__escapes(e71, base)
    original_bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    original_exp = original_bits >> 8 & 127
    if not _correction_plan_safe(original_bits, _p5__escapes(original_exp, base)):
        return None
    if int(esc.sum()) > n * k // _p5_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * _p5_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

def _p5_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()

def _p5_sk2_table(comp, n_cfg, R):
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    keep = rows < n_cfg
    rows, cols, delta = (rows[keep], cols[keep], delta[keep])
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)

def _p5_sk2_recode(packed):
    T, U = (packed.shape[0], packed.shape[1])
    code = packed[..., 512:].reshape(T, U, 32, 8).long()
    out = torch.zeros_like(code)
    for w_ in range(2):
        c_ = code[..., w_ * 4:w_ * 4 + 4]
        sa, oa = (c_ >> 3 & 1, c_ & 7)
        sb, ob = (c_ >> 7 & 1, c_ >> 4 & 7)
        out[..., w_ * 4:w_ * 4 + 4] = sa << 7 | oa | sb << 3 | torch.roll(ob, -1, dims=-1) << 4
    return torch.cat([packed[..., :512], out.reshape(T, U, 256).to(torch.uint8)], dim=-1).contiguous()

def _p5_sk2_table_rows(tab, pmax, nesc):
    dev = tab.device
    t = tab.long()
    ncta = t.shape[0]
    rmo = t[:, 0, 1].cpu().tolist()
    counts = t[:, 0, 0].cpu().tolist()
    rm = pmax - max(rmo) if max(rmo) > 0 else 0
    cap = 2 + max(counts) + nesc
    pm2 = cap + rm
    pm2 += pm2 % 2
    new = torch.zeros((ncta, pm2, 2), dtype=torch.int64, device=dev)
    tc = t.cpu()
    out_ = torch.zeros((ncta, pm2, 2), dtype=torch.int64)
    for a_ in range(ncta):
        ent = tc[a_, 1:counts[a_] + 1]
        p_, h_ = (2, [0, 0])
        for w_ in range(nesc):
            q = ent[(ent[:, 0] >> 16) % nesc == w_]
            h_[w_ // 2] |= p_ << 16 * (w_ % 2)
            out_[a_, p_:p_ + len(q)] = q
            p_ += len(q)
            out_[a_, p_, 0] = 65535
            p_ += 1
        out_[a_, 0, 0], out_[a_, 0, 1] = (h_[0], h_[1])
        if rm:
            out_[a_, 1, 0] = cap
            out_[a_, cap:cap + rm] = tc[a_, rmo[a_]:rmo[a_] + rm]
    new = out_.to(dev)
    new = new.where(new < 1 << 31, new - (1 << 32)).to(torch.int32).contiguous()
    return (new, pm2)
_p5__SETTINGS = {'o:32': {'config': [64, 4, 2, 2, 2, 1, 1, 3, True, True, True], 'tile': 32}, 'o:8': {'config': [32, 2, 2, 2, 2, 1, 1, 3, False, True, False], 'tile': 8}}
_p5__DISPATCH = 'if(cfg==0) { launch_sk2<2,32,4,2,2,2,3,true,false,1,1,__nv_bfloat16,true,true,true>(Ws,x,out,ptab,pmax,base4,M,N,K,dg,dbg); return; }\nif(cfg==1) { launch_sk2<1,8,2,2,2,2,3,true,false,1,1,__nv_bfloat16,false,true,false>(Ws,x,out,ptab,pmax,base4,M,N,K,dg,dbg); return; }'
_p5__SOURCE = _p5_CUDA_SRC.replace('@@MBAR@@', _p5_MBAR_HELPERS).replace('@@BODY@@', _p5_WG_HELPERS) + _p5_wgmma_rs_defs([8, 16, 32, 64, 128]) + _p5_MAP_SRC + _p5_SK2_SRC.replace('@@SK2_DISPATCH@@', _p5__DISPATCH)

def _p5_prepare(weights):
    import hashlib
    ext = _prep_sk2_compile()
    plans, packs = ({}, {})
    for index, (cell, row) in enumerate(_p5__SETTINGS.items()):
        layer, m = cell.split(':')
        if _structured_zeros(weights[layer]):
            continue
        rows, nt, nwr, wsk, upw, acc, cl, st, last, d7, mrg = row['config']
        n = 1024 if layer == 'unpooler' and int(m) <= 8 else weights[layer].shape[0]
        if (layer, n) not in packs:
            packs[layer, n] = _p5_sk2_compress(weights[layer][:n].contiguous())
        comp = packs[layer, n]
        if comp is None:
            continue
        tub = _p5_sk2_recode(comp['packed']) if d7 else comp['packed']
        stream = _p5_sk2_stream(tub, n, rows, nt, nwr, wsk, upw)
        tab, pmax = _p5_sk2_table(comp, n, rows)
        tab, pmax = _p5_sk2_table_rows(tab, pmax, 4 if st >= 4 else st)
        b4 = comp['base4']
        if d7:
            bq = int(b4) & 255
            delta = -(bq % 8)
            if bq + delta < 8:
                delta += 8
            if bq + delta + 7 > 127:
                delta -= 8
            if not _sk2_d7_exact(weights[layer][:n], bq, delta):
                continue
            b4 = bq | bq + delta << 8
        plans[cell] = (index, stream, tab, pmax, b4, row['tile'])
    return dict(weights=weights, ext=ext, plans=plans, dummy=torch.zeros(1, dtype=torch.int64, device='cuda'))

def _p5_kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    cell = c['layer'] + ':' + str(x.shape[0])
    if cell in state['plans']:
        index, stream, tab, pmax, b4, tile = state['plans'][cell]
        out = torch.empty((x.shape[0], c['n']), device=x.device, dtype=torch.bfloat16)
        state['ext'].sk2(stream, x.contiguous(), out, tab, pmax, b4, x.shape[0], c['n'], x.shape[1], index, tile, 0, state['dummy'])
        return out
    w = state['weights'][c['layer']][:c['n']]
    return torch.nn.functional.linear(x.float(), w) if c['layer'] == 'router' else torch.nn.functional.linear(x, w)
_K['ext_sk2t4'] = {'prepare': _p5_prepare, 'kernel_fn': _p5_kernel_fn}
import torch

def prepare(weights):
    import threading
    warm = []
    for backend in _K.values():
        if backend.get('warm'):

            def compile_backend(fn=backend['warm']):
                try:
                    _ctx_bind(next(iter(weights.values())))
                    fn()
                except Exception:
                    pass
            thread = threading.Thread(target=compile_backend, daemon=True)
            thread.start()
            warm.append(thread)
    state = {'weights': dict(weights)}
    for name, backend in _K.items():
        if name == 'vjeux':
            for thread in warm:
                thread.join()
        try:
            state[name] = backend['prepare'](weights)
            if name == 'ext_alygg77' and _TABLE.get('qkv_gate:1') == name and (state[name].get('cg', {}).get('qkv_gate') is not None):
                w = weights['qkv_gate']
                gen = torch.Generator(device=w.device).manual_seed(27181)
                probe = torch.randn((1, w.shape[1]), generator=gen, device=w.device, dtype=torch.bfloat16)
                native = backend['qkv_m1'](state[name]['cg']['qkv_gate'], probe, w.shape[0], 1)
                reference = probe.double() @ w.double().T
                error = (native.double() - reference).norm() / reference.norm().clamp_min(1e-30)
                if bool(torch.isfinite(native).all()) and float(error) < 0.006:
                    state[name].setdefault('iv_cg_choice', {})['qkv_gate'] = 1
        except Exception as error:
            state[name] = None
    return state

def kernel_fn(data, state):
    cfg, x = (data['config'], data['x'])
    layer, m, n = (cfg['layer'], x.shape[0], cfg['n'])
    name = _TABLE.get(f'{layer}:{m}')
    weight = state['weights'][layer][:n]
    expected_k = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
    expected_n = {'qkv_gate': 2304, 'o': 8192, 'pooler': 4096, 'unpooler': 1024 if m <= 8 else 8192, 'router': 256}
    if name is None or state.get(name) is None or x.shape[1] != expected_k.get(layer) or (n != expected_n.get(layer)):
        return torch.nn.functional.linear(x.float(), weight) if layer == 'router' else torch.nn.functional.linear(x, weight)
    if name == 'ag' and (not _K['ag']['has'](state['ag'], (layer, m))):
        return torch.nn.functional.linear(x, weight)
    return _K[name]['kernel_fn'](data, state[name])
import ctypes as _CtxC
import threading as _CtxThreading
_CTX_TLS = _CtxThreading.local()
_CTX_API = None

def _ctx_api():
    global _CTX_API
    if _CTX_API is None:
        api = _CtxC.CDLL('libcuda.so.1')
        for name, args in (('cuCtxGetCurrent', [_CtxC.POINTER(_CtxC.c_void_p)]), ('cuCtxGetDevice', [_CtxC.POINTER(_CtxC.c_int)]), ('cuDeviceGet', [_CtxC.POINTER(_CtxC.c_int), _CtxC.c_int]), ('cuDevicePrimaryCtxRetain', [_CtxC.POINTER(_CtxC.c_void_p), _CtxC.c_int]), ('cuCtxSetCurrent', [_CtxC.c_void_p])):
            f = getattr(api, name)
            f.argtypes, f.restype = (args, _CtxC.c_int)
        _CTX_API = api
    return _CTX_API

def _ctx_check(status, op):
    if status:
        raise RuntimeError(f'{op} failed with CUDA driver status {status}')

def _ctx_bind(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CTX_TLS, 'device', None) == index:
        return
    api = _ctx_api()
    ctx = _CtxC.c_void_p()
    _ctx_check(api.cuCtxGetCurrent(_CtxC.byref(ctx)), 'cuCtxGetCurrent')
    cur = _CtxC.c_int(-1)
    if ctx.value:
        _ctx_check(api.cuCtxGetDevice(_CtxC.byref(cur)), 'cuCtxGetDevice')
    if not ctx.value or cur.value != index:
        dev, primary = (_CtxC.c_int(), _CtxC.c_void_p())
        _ctx_check(api.cuDeviceGet(_CtxC.byref(dev), index), 'cuDeviceGet')
        _ctx_check(api.cuDevicePrimaryCtxRetain(_CtxC.byref(primary), dev), 'cuDevicePrimaryCtxRetain')
        _ctx_check(api.cuCtxSetCurrent(primary), 'cuCtxSetCurrent')
    _CTX_TLS.device = index
_ctx_parent_kernel_fn = kernel_fn

def kernel_fn(data, state):
    _ctx_bind(data['x'])
    return _ctx_parent_kernel_fn(data, state)
import ctypes as C, hashlib, threading
import torch
from torch.utils.cpp_extension import load_inline
_TABLE.update({'unpooler:16': 'ext_dense8', 'pooler:16': 'ext_dense8', 'o:1': 'ext_dense8'})
_TABLE['qkv_gate:256'] = 'ag'
_NB_SPANS = {'o': {'ag': [(242, 243), (245, 245), (247, 247), (249, 249), (252, 252), (254, 255)], 'ol128': [(113, 123), (126, 127)], 'rl256': [(244, 244), (248, 248), (253, 253)], 'sk2t32': [(23, 23)], 'sk2t8': [(2, 7)], 'vjeux': [(9, 15), (17, 22), (24, 31)]}, 'pooler': {'ag': [(162, 162), (167, 192), (216, 255), (369, 369), (372, 372), (378, 378)], 'rq128': [(48, 48), (56, 72), (77, 127)], 'vjeux': [(2, 7), (9, 15), (17, 31)]}, 'qkv_gate': {'ag': [(242, 242), (244, 245), (248, 255)], 'rq128': [(48, 48), (51, 68), (70, 127)], 'rq32': [(21, 23), (25, 31)], 'rqx128': [(193, 200)], 'vjeux': [(2, 7), (9, 15), (17, 20), (24, 24)]}, 'router': {'r6d3': [(6, 6), (9, 15), (17, 31)], 'rc': [(2, 5), (7, 7), (33, 127), (129, 255)], 'rkx256': [(257, 783), (785, 792), (800, 800), (810, 810), (816, 816), (833, 880), (896, 927), (932, 932), (936, 936), (960, 1000)]}, 'unpooler': {'ag': [(224, 224), (241, 246), (249, 251), (253, 255)], 'rq128': [(97, 97), (100, 127)], 'vjeux': [(2, 7), (9, 15), (17, 31)]}}
_NB_ROUTE = {(layer, m): route for layer, routes in _NB_SPANS.items() for route, runs in routes.items() for lo, hi in runs for m in range(lo, hi + 1)}
_NB_KN = {'qkv_gate': (8192, 2304), 'o': (1024, 8192), 'pooler': (8192, 4096), 'unpooler': (4096, 8192), 'router': (8192, 256)}
_NB_SGLANG_FP32_MAX = 8
_nb_prepare_table = prepare
_nb_kernel_table = kernel_fn

def prepare(weights):
    state = _nb_prepare_table(weights)
    router = weights['router']
    hi = router.to(torch.bfloat16)
    state['nb_router_t'] = (hi.t().contiguous(), (router - hi.float()).to(torch.bfloat16).t().contiguous())
    ag = state.get('ag')
    for (layer, m), route in list(_NB_ROUTE.items()):
        if route == 'ag' and (ag is None or not _K['ag']['extra_plan'](ag, layer, m)):
            del _NB_ROUTE[layer, m]
    return state

def _nb_sglang(x, layer, m, n, state):
    w = state['weights'][layer][:n]
    if layer != 'router':
        return torch.nn.functional.linear(x, w)
    if m <= _NB_SGLANG_FP32_MAX:
        return torch.nn.functional.linear(x.float(), w)
    hi, lo = state['nb_router_t']
    acc = torch.mm(x, hi, out_dtype=torch.float32)
    acc += torch.mm(x, lo, out_dtype=torch.float32)
    return acc

def _nb_rk(x, out, rc):
    ext = rc.get('ext')
    rk = None if ext is None else getattr(ext, 'rk', None) or getattr(ext, 'tail_rk', None)
    if rk is None:
        return False
    for a in range(0, x.shape[0], 256):
        b = min(a + 256, x.shape[0])
        ntt = (b - a + 63) // 64
        rk(rc['Wc'], x[a:b], out[a:b], min({1: 32, 2: 16, 3: 11, 4: 8}[ntt], 132 // (4 * ntt)), rc['zc'], rc['st'], 1, 64, 8 if ntt == 4 else 6)
    return True

def _nb_run(route, data, x, layer, m, n, state):
    dtype = torch.float32 if layer == 'router' else torch.bfloat16
    if route == 'vjeux':
        return None if state.get('vjeux') is None else _K['vjeux']['kernel_fn'](data, state['vjeux'])
    if route == 'ag':
        return None if state.get('ag') is None else _K['ag']['kernel_fn'](data, state['ag'])
    if route in ('rc', 'r6d3'):
        name = 'ext_router_c' if route == 'rc' else 'ext_router6d3'
        st = state.get(name)
        return None if st is None or st.get('ext') is None else _K[name]['kernel_fn'](data, st)
    if route == 'rkx256':
        rc = state.get('ext_router_c')
        if rc is None:
            return None
        out = torch.empty((m, n), dtype=dtype, device=x.device)
        return out if _nb_rk(x.contiguous(), out, rc) else None
    if route.startswith('rqx') or route.startswith('rq'):
        size = int(route[3:] if route.startswith('rqx') else route[2:])
        cw = state.get('chenwainuo')
        plan = None if cw is None else (cw.get('rq') or {}).get((layer, size))
        if plan is None or plan['n'] != n:
            return None
        out = torch.empty((m, n), dtype=dtype, device=x.device)
        x = x.contiguous()
        step = size if route.startswith('rqx') else m
        for a in range(0, m, step):
            if _K['chenwainuo']['rqcall'](cw, plan, x[a:a + step], out[a:a + step]):
                return None
        return out
    if route.startswith('sk2t'):
        sk = state.get('ext_sk2t4')
        plan = None if sk is None else sk['plans'].get('%s:%s' % (layer, route[4:]))
        if plan is None:
            return None
        index, stream, tab, pmax, b4, tile = plan
        out = torch.empty((m, n), dtype=dtype, device=x.device)
        sk['ext'].sk2(stream, x.contiguous(), out, tab, pmax, b4, m, n, x.shape[1], index, tile, 0, sk['dummy'])
        return out
    if route in ('ol128', 'rl256'):
        d8 = state.get('ext_dense8')
        if d8 is None:
            return None
        ext, w = d8['o128' if route == 'ol128' else 'o256']
        out = torch.empty((m, n), dtype=dtype, device=x.device)
        launch = ext.p0_ol_launch if route == 'ol128' else ext.rl_launch
        return None if launch(0, x.contiguous().data_ptr(), w.data_ptr(), out.data_ptr(), m, torch.cuda.current_stream().cuda_stream, 0) else out
    return None

def kernel_fn(data, state):
    x, cfg = (data['x'], data['config'])
    layer, m, n = (cfg['layer'], x.shape[0], cfg['n'])
    name = _TABLE.get('%s:%d' % (layer, m))
    if name is not None:
        if layer == 'router' and m > _NB_SGLANG_FP32_MAX and name.startswith('ext_') and (state.get(name) is None or state[name].get('ext') is None):
            return _nb_sglang(x, layer, m, n, state)
        return _nb_kernel_table(data, state)
    _ctx_bind(x)
    kn = _NB_KN.get(layer)
    if kn is not None and x.shape[1] == kn[0] and (n == (1024 if layer == 'unpooler' and m <= _NB_SGLANG_FP32_MAX else kn[1])):
        route = _NB_ROUTE.get((layer, m))
        if route is None and layer == 'router' and (m > 1000):
            route = 'rkx256'
        if route is not None:
            try:
                out = _nb_run(route, data, x, layer, m, n, state)
            except Exception as error:
                _NB_ROUTE.pop((layer, m), None)
                out = None
            if out is not None:
                return out
    return _nb_sglang(x, layer, m, n, state)
import ctypes as C, hashlib, threading
import torch
from torch.utils.cpp_extension import load_inline
_d256_CU = '#define DBG 0\n// K-full dense kernel for M 256: each CTA owns a block of the output for the whole K, so no partials and no reduce. Four warps of wgmma, one warp per TMA copy.\n// Roles split by bra.uni, so ptxas keeps loop state in uniform registers; slots are unrolled, so descriptors and barrier addresses are immediates. Loader and consumer instructions are the budget: a few more cost tenths of a us.\n// Forms of wgmma and stmatrix follow chenwainuo\'s rq kernel (Apache-2.0, via keell0renz/muse-open-kernel-challenge); the block design was read from cuBLAS\'s kernels.\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\nstruct alignas(64) Tm { unsigned long long v[16]; };\nstruct P { unsigned long long* prof; const uint8_t* Wp; uint32_t* flag; int KC, NBX, MT, pat, ms; };\n__device__ __forceinline__ uint64_t dsc(uint32_t a) { return (uint64_t)((a & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }\n__device__ __forceinline__ uint64_t dsct(uint32_t a) { return (uint64_t)((a & 0x3FFFFu) >> 4) | ((uint64_t)0x200 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }\n__device__ __forceinline__ uint32_t pk(float lo, float hi) { uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(d) : "f"(hi), "f"(lo)); return d; }\n__device__ __forceinline__ void stm(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) { asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory"); }\n__device__ __forceinline__ void poll(uint32_t b, uint32_t ph) { asm volatile("{\\n.reg .pred q;\\nKJ_P_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\\n@!q bra.uni KJ_P_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory"); }\n__device__ __forceinline__ void polls(uint32_t b, uint32_t ph) { asm volatile("{\\n.reg .pred q;\\nKJ_S_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1, 50000;\\n@!q bra.uni KJ_S_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory"); }\n__device__ __forceinline__ void tile(int lane, uint32_t d, unsigned long long t, int c0, int c1, uint32_t b) {\n  asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %5, 0;\\n@q cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n}\\n" :: "r"(d), "l"(t), "r"(c0), "r"(c1), "r"(b), "r"(lane) : "memory");\n}\n__device__ __forceinline__ void bulk(int lane, uint32_t d, unsigned long long s, uint32_t n, uint32_t b) {\n  asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n}\\n" :: "r"(d), "l"(s), "r"(n), "r"(b), "r"(lane) : "memory");\n}\n// FL 2^30: L2 policies on the copies: W evict-first (streamed once), x evict-last (re-read by every column block)\n__device__ __forceinline__ uint64_t pol_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q)); return q; }\n__device__ __forceinline__ uint64_t pol_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(q)); return q; }\n__device__ __forceinline__ void tileh(int lane, uint32_t d, unsigned long long t, int c0, int c1, uint32_t b, uint64_t pol) {\n  asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %5, 0;\\n@q cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %6;\\n}\\n" :: "r"(d), "l"(t), "r"(c0), "r"(c1), "r"(b), "r"(lane), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void bulkh(int lane, uint32_t d, unsigned long long s, uint32_t n, uint32_t b, uint64_t pol) {\n  asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %5;\\n}\\n" :: "r"(d), "l"(s), "r"(n), "r"(b), "r"(lane), "l"(pol) : "memory");\n}\n#define HB(l, d, s, n, b) do { if constexpr ((FL & 1073741824) != 0) bulkh(l, d, s, n, b, pol_first()); else bulk(l, d, s, n, b); } while (0)\n#define HX(l, d, t, c0, c1, b) do { if constexpr ((FL & 1073741824) != 0) tileh(l, d, t, c0, c1, b, pol_last()); else tile(l, d, t, c0, c1, b); } while (0)\n__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n__device__ __forceinline__ uint32_t opq(uint32_t v) { uint32_t o; asm volatile("mov.u32 %0, %1;\\n" : "=r"(o) : "r"(v)); return o; }\n#ifndef DBG\n#define DBG 0\n#endif\n// race test only (DBG 1x: role x delayed each stage; DBG 2x: role x delayed at its start). Roles: 0 consumer, 1 expected bytes, 2 W, 3 zero, 4 x. DBG 0 compiles to nothing.\ntemplate <int ROLE> __device__ __forceinline__ void dly_stage() { if constexpr (DBG / 10 == 1 && DBG % 10 == ROLE) { const unsigned long long t_ = clock64(); while (clock64() - t_ < 400) {} } }\ntemplate <int ROLE> __device__ __forceinline__ void dly_start() { if constexpr (DBG / 10 == 2 && DBG % 10 == ROLE) { const unsigned long long t_ = clock64(); while (clock64() - t_ < 60000) {} } }\ntemplate <int V> __device__ __forceinline__ uint32_t opc() { uint32_t o; asm volatile("mov.u32 %0, %1;\\n" : "=r"(o) : "n"(V)); return o; }\n__device__ __forceinline__ unsigned long long opl(unsigned long long v) { unsigned long long o; asm volatile("mov.u64 %0, %1;\\n" : "=l"(o) : "l"(v)); return o; }\ntemplate <int NT> __device__ __forceinline__ void wgsb(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);\ntemplate <int NT> __device__ __forceinline__ void wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);\ntemplate <> __device__ __forceinline__ void wgsb<144>(float (&D)[72], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %74, 0;\\nwgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 1;\\n}\\n"\n    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71])\n    : "l"(da), "l"(db), "r"(scd));\n}\ntemplate <> __device__ __forceinline__ void wgss<144>(float (&D)[72], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %74, 0;\\nwgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\\n}\\n"\n    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71])\n    : "l"(da), "l"(db), "r"(scd));\n}\n\ntemplate <> __device__ __forceinline__ void wgsb<128>(float (&D)[64], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 1;\\n}\\n"\n    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])\n    : "l"(da), "l"(db), "r"(scd));\n}\ntemplate <> __device__ __forceinline__ void wgss<128>(float (&D)[64], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\\n}\\n"\n    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])\n    : "l"(da), "l"(db), "r"(scd));\n}\ntemplate <int NT, int ST, int FL, int G>\n__device__ __forceinline__ void consumer(const P& p, const Tm& tx, const Tm& to, const Tm& tw, const Tm& t8, const Tm& tz, const Tm& tr, uint32_t sb0, uint32_t kc0, uint32_t nb0, uint32_t mb0, uint32_t tid0, unsigned long long to0, unsigned long long t80, unsigned long long tz0c, unsigned long long t60c, unsigned long long st1, unsigned long long cc0, unsigned long long pr0) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  constexpr int NW = (FL & 524288) ? 2 : 1, GAP = (FL & 4194304) ? 1 : (FL & 8388608) ? 2 : (FL & 16777216) ? 3 : 0;\n  constexpr int WB = NT * 128, XB = 8192 * NW, SB = WB + XB, NH = NT / 64; constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0; constexpr bool KS2 = (FL & 131072) != 0; (void)KM;\n  {\n    const uint32_t sb2 = opq(sb0); const int tidc = (int)opq(tid0), nbc = (int)opq(nb0), mbc = (int)opq(mb0); const unsigned long long toc = opl(to0), t8c = opl(t80);\n    const uint32_t full = sb2, empty = sb2 + 8 * ST, ring = sb2 + 1024, slab = NW == 2 ? ring + ST * SB : ring;\n    float D[NT / 2];\n    const int RN = (int)opq(kc0);\n    const uint64_t da0 = dsc(ring + WB + G * 8192), db0 = KM ? dsc(ring) : dsct(ring);\n    const int KCc = RN;\n    int slot = (int)opc<0>(), prev = (int)opc<ST - 1>(); uint32_t ph = opc<0>();\n    dly_start<0>();\n#pragma unroll 1\n    for (int s_ = (int)opc<0>(); s_ < KCc; s_++) {\n      dly_stage<0>();\n      if constexpr (FL & 512) polls(full + 8 * slot, ph); else poll(full + 8 * slot, ph);\n      if constexpr (G == 1 && GAP > 0) {\n        if (s_ + GAP < KCc) { const int sg = slot + GAP; poll(full + 8 * (sg >= ST ? sg - ST : sg), sg >= ST ? (ph ^ 1) : ph); }\n      }\n#pragma unroll\n      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");\n      if constexpr (!(FL & 64)) {\n      asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n      const uint64_t da = da0 + (uint32_t)(slot * (SB >> 4)), db = db0 + (uint32_t)(slot * (SB >> 4));\n      if constexpr (KM) {\n        wgss<NT>(D, da, db, s_);\n        wgss<NT>(D, da + 2, db + 2, 1);\n        wgss<NT>(D, da + 4, db + 4, 1);\n        wgss<NT>(D, da + 6, db + 6, 1);\n      } else {\n        wgsb<NT>(D, da, db, s_);\n        wgsb<NT>(D, da + 2, db + 0x80, 1);\n        wgsb<NT>(D, da + 4, db + 0x100, 1);\n        wgsb<NT>(D, da + 6, db + 0x180, 1);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n#pragma unroll\n      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n      }\n      if (s_) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, %2;\\n@q mbarrier.arrive.shared::cta.b64 _, [%1];\\n}\\n" :: "r"(tidc), "r"(empty + 8 * prev), "n"(G * 128) : "memory");\n      prev = slot;\n      if (slot == ST - 1) { slot = 0; ph ^= 1; } else slot++;\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n#pragma unroll\n    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");\n    unsigned long long t2 = 0, c2 = 0;\n    if constexpr (FL & (16 | 268435456)) { t2 = gt(); c2 = clock64(); }\n    if constexpr (KS2 && (FL & 64)) asm volatile("ret;\\n");\n    if constexpr (KS2) poll(sb2 + 8 * 2 * ST, 0);\n    if constexpr (FL & 1048576) {   // one tile per 64 columns: all warps write, sync, one thread issues\n      const int lane = tidc & 31, w = (tidc >> 5) & 3, j = lane >> 3, rr = lane & 7;\n      const uint32_t aL = (((rr * 9) ^ j) << 4), aH = (((rr * 9) ^ (j + 4)) << 4);\n      const uint32_t sl = slab + G * 0x8000;\n      const int m0 = mbc * 64 * NW + G * 64;\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n#pragma unroll\n        for (int a = 0; a < 2; a++) {\n          const uint32_t b_ = sl + h * 0x2000 + (w * 16 + a * 8) * 128; const int o = h * 32 + 2 * a;\n          stm(b_ + aL, pk(D[o], D[o + 1]), pk(D[o + 4], D[o + 5]), pk(D[o + 8], D[o + 9]), pk(D[o + 12], D[o + 13]));\n          stm(b_ + aH, pk(D[o + 16], D[o + 17]), pk(D[o + 20], D[o + 21]), pk(D[o + 24], D[o + 25]), pk(D[o + 28], D[o + 29]));\n        }\n      }\n      if constexpr ((NT % 64) != 0) {\n#pragma unroll\n        for (int g = 0; g < (NT % 64) / 8; g++) {\n#pragma unroll\n          for (int a = 0; a < 2; a++) {\n            const uint32_t b_ = sl + (NH + g) * 0x2000 + (w * 16 + a * 8) * 128; const int o = NH * 32 + 2 * a + 4 * g;\n            asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};\\n" :: "r"(b_ + aL), "r"(pk(D[o], D[o + 1])) : "memory");\n          }\n        }\n      }\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, %1;\\n" :: "r"(2 + G), "n"(128) : "memory");\n      const unsigned long long tzc = opl(tz0c);\n      const int issue = (tidc & 127);\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n        if constexpr (KS2 && !(FL & 262144)) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(tzc), "r"(nbc * NT + h * 64), "r"(m0), "r"(sl + h * 0x2000), "r"(issue) : "memory");\n        else asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(tzc), "r"(nbc * NT + h * 64), "r"(m0), "r"(sl + h * 0x2000), "r"(issue) : "memory");\n      }\n      if constexpr ((NT % 64) != 0) {\n        const unsigned long long t6c = opl(t60c);\n#pragma unroll\n        for (int g = 0; g < (NT % 64) / 8; g++) {\n          if constexpr (KS2 && !(FL & 262144)) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(t6c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0), "r"(sl + (NH + g) * 0x2000), "r"(issue) : "memory");\n          else asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(t6c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0), "r"(sl + (NH + g) * 0x2000), "r"(issue) : "memory");\n        }\n      }\n    } else {\n    const int lane = tidc & 31, w = (tidc >> 5) & 3, j = lane >> 3, rr = lane & 7;\n    const uint32_t base = slab + G * 0x4000 + w * 0x400, aL = (((rr * 9) ^ j) << 4), aH = (((rr * 9) ^ (j + 4)) << 4);\n    const int m0 = mbc * 64 * NW;\n#pragma unroll\n    for (int h = 0; h < NH; h++) {\n      const int dh = h * 32, c0 = nbc * NT + h * 64;\n#pragma unroll\n      for (int a = 0; a < 2; a++) {\n        const uint32_t b_ = base + a * 0x1000 + h * 0x2000; const int o = dh + 2 * a;\n        stm(b_ + aL, pk(D[o], D[o + 1]), pk(D[o + 4], D[o + 5]), pk(D[o + 8], D[o + 9]), pk(D[o + 12], D[o + 13]));\n        stm(b_ + aH, pk(D[o + 16], D[o + 17]), pk(D[o + 20], D[o + 21]), pk(D[o + 24], D[o + 25]), pk(D[o + 28], D[o + 29]));\n        if constexpr (FL & 1024) asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory"); else asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n        if constexpr (KS2 && !(FL & 262144)) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(toc), "r"(c0), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");\n        else if constexpr (!(FL & 33554432)) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(toc), "r"(c0), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");\n      }\n    }\n    if constexpr ((NT % 64) != 0) {\n#pragma unroll\n      for (int g = 0; g < (NT % 64) / 8; g++) {\n#pragma unroll\n        for (int a = 0; a < 2; a++) {\n          const uint32_t b_ = base + a * 0x1000 + (NH + g) * 0x2000; const int o = NH * 32 + 2 * a + 4 * g;\n          asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};\\n" :: "r"(b_ + aL), "r"(pk(D[o], D[o + 1])) : "memory");\n          if constexpr (FL & 1024) asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory"); else asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n          if constexpr (KS2 && !(FL & 262144)) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(t8c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");\n          else asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(t8c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");\n        }\n      }\n    }\n    }\n    if constexpr (FL & (16 | 268435456)) {\n      if (tidc == 0) { const unsigned long long t3 = gt(); unsigned long long* o = (unsigned long long*)pr0 + opq(blockIdx.x) * 32; o[0] = st1; o[1] = t2; o[2] = c2; o[3] = t3; unsigned sm_; asm("mov.u32 %0, %%smid;" : "=r"(sm_)); o[4] = sm_; o[5] = cc0; }\n    }\n    asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");   // this thread\'s committed bulk groups have read their shared memory\n    asm volatile("ret;\\n");\n  }\n#endif\n}\n// FL: 1 x before W in the slot order of arrival (x warp first); 4 no x after the first pass, 8 no W after it (timing cuts); 16 end stamps; 32 the W0 warp also does expect_tx, warp 4 only leaves\ntemplate <int NT, int ST, int FL>\n__global__ void __launch_bounds__((FL & 524288) ? 384 : 256, 1) kj(const P p, const __grid_constant__ Tm tx, const __grid_constant__ Tm to, const __grid_constant__ Tm tw, const __grid_constant__ Tm t8, const __grid_constant__ Tm tz, const __grid_constant__ Tm tr, const __grid_constant__ Tm t6) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  constexpr int NW = (FL & 524288) ? 2 : 1, T0 = 128 * NW;\n  constexpr int WB = NT * 128, XB = 8192 * NW, SB = WB + XB, NH = NT / 64; constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0; (void)KM;\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  const int tid = threadIdx.x, cta = blockIdx.x;\n  const int mb = cta & (p.MT - 1), nb0_ = cta >> p.ms;\n  constexpr bool KS2 = (FL & 131072) != 0;\n  const int ks = KS2 ? (nb0_ & 1) : 0, nb = KS2 ? (nb0_ >> 1) : nb0_;\n  // FL 2: the barrier thread makes full[0] and issues stage 0 first, then makes the other barriers (each costs about 50 clocks)\n  if constexpr (FL & 2) {\n    if (tid == T0) {\n      const int kh = KS2 ? ks * (p.KC / 2) : 0;\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\nfence.mbarrier_init.release.cluster;\\nfence.proxy.async.shared::cta;\\n" :: "r"(sb) : "memory");\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(sb), "r"(WB + XB) : "memory");\n      HB(0, sb + 1024, (unsigned long long)p.Wp + (unsigned long long)nb * WB + (unsigned long long)kh * p.NBX * WB, WB, sb);\n      HX(0, sb + 1024 + WB, (unsigned long long)&tx, kh * 64, mb * 64 * NW, sb);\n#pragma unroll 1\n      for (int i = 1; i < 2 * ST + 1; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(sb + 8 * i), "r"((i >= ST && i < 2 * ST) ? NW : 1) : "memory");\n    }\n  } else {\n#pragma unroll 1\n  for (int i = 0; i < 2 * ST + 1; i++) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, %3;\\n@q mbarrier.init.shared::cta.b64 [%1], %2;\\n}\\n" :: "r"(tid), "r"(sb + 8 * i), "r"((i >= ST && i < 2 * ST) ? NW : 1), "n"(T0) : "memory");\n  }\n  asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, %1;\\n@q fence.mbarrier_init.release.cluster;\\n}\\n" :: "r"(tid), "n"(T0) : "memory");\n  unsigned long long st0 = 0, cc00 = 0;\n  if constexpr (FL & (16 | 134217728)) { st0 = gt(); cc00 = clock64(); }\n  // FL 4096: the thread that made the barriers issues the first stages (expected bytes, W, x) here, before the CTA barrier; FL 16384: all ST of them. The roles skip those stages.\n  if constexpr (FL & 4096) {\n    if (tid == T0) {\n      constexpr int EN = (FL & 16384) ? ST : 1;\n      const int kh = KS2 ? ks * (p.KC / 2) : 0;\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#pragma unroll\n      for (int e = ((FL & 2) ? 1 : 0); e < EN; e++) {\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(sb + 8 * e), "r"(WB + XB) : "memory");\n        HB(0, sb + 1024 + e * SB, (unsigned long long)p.Wp + (unsigned long long)nb * WB + (unsigned long long)(kh + e) * p.NBX * WB, WB, sb + 8 * e);\n        HX(0, sb + 1024 + e * SB + WB, (unsigned long long)&tx, (kh + e) * 64, mb * 64 * NW, sb + 8 * e);\n      }\n    }\n  }\n  __syncthreads();\n  // everything the roles share is made here: the compiler sees one straight line and would otherwise define it in one role and reuse it in another\n  const uint32_t sb0 = opq(sb), kc0 = opq(KS2 ? p.KC / 2 : p.KC), ko0 = opq(ks * (p.KC / 2) * 64), nb0 = opq(nb), mb0 = opq(mb), tid0 = opq(tid);\n  const unsigned long long tw0 = opl((unsigned long long)&tw), tx0 = opl((unsigned long long)&tx), wp0 = opl((unsigned long long)p.Wp), nx0 = opl((unsigned long long)p.NBX), to0 = opl((unsigned long long)&to), t80 = opl((unsigned long long)&t8), t60 = opl((unsigned long long)&t6), tz0 = opl((unsigned long long)&tz), tr0 = opl((unsigned long long)&tr), fl0 = opl((unsigned long long)(p.flag + (nb * p.MT + mb) * 16)), ks0 = opl(ks), st1 = opl(st0), cc0 = opl(cc00), pr0 = opl((unsigned long long)p.prof);\n  asm volatile("{\\n.reg .pred q;\\nsetp.ge.s32 q, %0, %1;\\n@q bra.uni KJ_LOAD;\\n}\\n" :: "r"(tid0), "n"(T0) : "memory");\n  if constexpr (NW == 2) asm volatile("{\\n.reg .pred q;\\nsetp.ge.s32 q, %0, 128;\\n@q bra.uni KJ_C1;\\n}\\n" :: "r"(tid0) : "memory");\n  consumer<NT, ST, FL, 0>(p, tx, to, tw, t8, tz, tr, sb0, kc0, nb0, mb0, tid0, to0, t80, tz0, t60, st1, cc0, pr0);\n  if constexpr (NW == 2) {\n    asm volatile("KJ_C1:\\n");\n    consumer<NT, ST, FL, 1>(p, tx, to, tw, t8, tz, tr, sb0, kc0, nb0, mb0, tid0, to0, t80, tz0, t60, st1, cc0, pr0);\n  }\n  asm volatile("KJ_LOAD:\\n{\\n.reg .pred q;\\nsetp.ge.s32 q, %0, %1;\\n@q bra.uni KJ_LX;\\nsetp.ge.s32 q, %0, %2;\\n@q bra.uni KJ_LW;\\nsetp.ge.s32 q, %0, %3;\\n@q bra.uni KJ_LV;\\n}\\n" :: "r"(tid0), "n"(T0 + 96), "n"(T0 + 64), "n"(T0 + 32) : "memory");\n  {  // warp 4: the slots\' expected bytes\n    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0);\n    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;\n    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();\n    dly_start<1>();\n#pragma unroll 1\n    for (int s_ = (int)opc<0>(); s_ < ((FL & 2097152) ? 0 : RN); s_++) {\n      dly_stage<1>();\n      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }\n      const bool wr = !(FL & 8) || fr, xr = !(FL & 4) || fr; const uint32_t wbv = opc<WB>(), xbv = opc<XB>();\n      if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1)))\n      asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, %3;\\n@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %2;\\n}\\n" :: "r"(tidl), "r"(full + 8 * slot), "r"((wr ? wbv : 0u) + (xr ? xbv : 0u)), "n"(T0) : "memory");\n      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;\n    }\n    asm volatile("ret;\\n");\n  }\n  asm volatile("KJ_LV:\\n");\n  {  // warp 5: W, first half of the N block\n    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), n0 = (int)opq(nb0) * NT; const unsigned long long twl = opl(tw0), wps = opl(nx0) * WB; unsigned long long wpa = opl(wp0) + (unsigned long long)opq(nb0) * WB + (unsigned long long)(opq(ko0) / 64) * wps;\n    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;\n    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();\n    dly_start<2>();\n#pragma unroll 1\n    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {\n      dly_stage<2>();\n      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }\n      if constexpr (FL & 2097152) { const uint32_t tb_ = opc<SB>(); asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, 0;\\n@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %2;\\n}\\n" :: "r"(ll), "r"(full + 8 * slot), "r"(tb_) : "memory"); }\n      if (!(FL & 8) || fr) {\n        if constexpr ((FL & 32768) != 0) { if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) HB(ll, ring + slot * SB, wpa, WB, full + 8 * slot); wpa += wps; }\n        else if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) { if constexpr (KM) tile(ll, ring + slot * SB, twl, ko + s_ * 64, n0, full + 8 * slot); else tile(ll, ring + slot * SB, twl, n0, ko + s_ * 64, full + 8 * slot); }\n      }\n      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;\n    }\n    asm volatile("ret;\\n");\n  }\n  asm volatile("KJ_LW:\\n");\n  if constexpr (KS2) {  // warp 6: the block\'s output is zeroed once, behind the math, by the CTA with the first half of K; its partner waits on a flag. A local barrier then releases this CTA\'s reduce-adds.\n    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31; const uint32_t ring = sb1 + 1024, zs = ring + ST * SB;\n    uint32_t* fl = (uint32_t*)opl(fl0); const uint32_t z0 = opc<0>(), o1 = opc<1>();\n    dly_start<3>();\n#if DBG != 3\n    if (opl(ks0) == 0) {\n#if DBG != 4\n#pragma unroll\n      for (int it = 0; it < 16; it++) asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\\n" :: "r"(zs + it * 512 + ll * 16), "r"(z0) : "memory");\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if DBG != 1 && DBG != 4\n      const unsigned long long tzl = opl(tz0), trl = opl(tr0); const int n0 = (int)opq(nb0) * NT, m0 = (int)opq(mb0) * 64 * NW;\n#pragma unroll\n      for (int g = 0; g < NW; g++)\n#pragma unroll\n      for (int h = 0; h < NH; h++) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(tzl), "r"(n0 + h * 64), "r"(m0 + g * 64), "r"(zs), "r"(ll) : "memory");\n#if DBG != 2\n      if constexpr ((NT % 64) != 0) asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %4, 0;\\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n@q cp.async.bulk.commit_group;\\n}\\n" :: "l"(trl), "r"(n0 + NH * 64), "r"(m0), "r"(zs), "r"(ll) : "memory");\n#endif\n      asm volatile("cp.async.bulk.wait_group 0;\\n" ::: "memory");\n#endif\n      if (ll == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;\\n" :: "l"(fl), "r"(o1) : "memory");\n    } else {\n      if (ll == 0) {\n        uint32_t f = 0;\n        for (;;) { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(f) : "l"(fl) : "memory"); if (f) break; __nanosleep(128); }\n        asm volatile("st.global.u32 [%0], %1;\\n" :: "l"(fl), "r"(z0) : "memory");\n      }\n    }\n#endif\n    asm volatile("{\\n.reg .pred q;\\nsetp.eq.s32 q, %0, 0;\\n@q mbarrier.arrive.shared::cta.b64 _, [%1];\\n}\\n" :: "r"(ll), "r"(sb1 + 8 * 2 * ST) : "memory");\n    asm volatile("ret;\\n");\n  }\n  {  // warp 6: W, second half\n    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), n0 = (int)opq(nb0) * NT + 64; const unsigned long long twl = opl(tw0);\n    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;\n    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();\n    dly_start<2>();\n#pragma unroll 1\n    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {\n      dly_stage<2>();\n      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }\n      if constexpr (!KM && !(FL & 32768) && NT >= 128) { if (!(FL & 8) || fr) tile(ll, ring + slot * SB + 8192, twl, n0, ko + s_ * 64, full + 8 * slot); }\n      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;\n    }\n    asm volatile("ret;\\n");\n  }\n  asm volatile("KJ_LX:\\n");\n  {  // warp 7: x\n    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), m0 = (int)opq(mb0) * 64 * NW; const unsigned long long txl = opl(tx0);\n    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;\n    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();\n    dly_start<4>();\n#pragma unroll 1\n    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {\n      dly_stage<4>();\n      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }\n      if ((!(FL & 4) || fr) && !((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) HX(ll, ring + slot * SB + WB, txl, ko + s_ * 64, m0, full + 8 * slot);\n      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;\n    }\n  }\n#endif\n}\ntypedef CUresult (*EncF)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\nstatic EncF enc = nullptr;\nstatic int mkmap(Tm& t, void* ptr, long inner, long outer, int box0, int box1, int l2p) {\n  if (!enc) {\n    void* fn = nullptr; cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (EncF)fn;\n  }\n  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer}, strides[1] = {(cuuint64_t)inner * 2};\n  cuuint32_t box[2] = {(cuuint32_t)box0, (cuuint32_t)box1}, estr[2] = {1, 1};\n  return enc((CUtensorMap*)&t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, (CUtensorMapL2promotion)l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\ntemplate <int NT, int ST, int FL>\nstatic int go(torch::Tensor Fl, torch::Tensor Wp, torch::Tensor Wn, torch::Tensor Wt, torch::Tensor x, torch::Tensor out, torch::Tensor prof, int l2p, int grid, int pat) {\n  auto k = kj<NT, ST, FL>;\n  P p; p.prof = (unsigned long long*)prof.data_ptr(); p.Wp = (const uint8_t*)Wp.data_ptr(); p.flag = (uint32_t*)Fl.data_ptr();\n  const int M = x.size(0), K = x.size(1), N = out.size(1);\n  constexpr int NW = (FL & 524288) ? 2 : 1;\n  p.KC = K / 64; p.MT = M / (64 * NW); p.ms = 31 - __builtin_clz(p.MT); p.NBX = N / NT; p.pat = pat;\n  Tm tx, to, tw;\n  int r = mkmap(tx, x.data_ptr(), K, M, 64, 64 * NW, l2p); if (r) return r;\n  constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0;\n  if constexpr (KM) r = mkmap(tw, Wn.data_ptr(), K, N, 64, NT, l2p); else r = mkmap(tw, Wt.data_ptr(), N, K, 64, 64, l2p);\n  if (r) return r;\n  r = mkmap(to, out.data_ptr(), N, M, 64, 8, (FL & 2048) ? 0 : l2p); if (r) return r;\n  const int RC = (NT % 64) ? (NT % 64) : 8;\n  Tm t8; r = mkmap(t8, out.data_ptr(), N, M, 8, 8, (FL & 2048) ? 0 : l2p); if (r) return r;\n  Tm tz, tr, t6; r = mkmap(tz, out.data_ptr(), N, M, 64, 64, 0); if (r) return r;\n  r = mkmap(t6, out.data_ptr(), N, M, 8, 64, 0); if (r) return r;\n  r = mkmap(tr, out.data_ptr(), N, M, RC, 64, 0); if (r) return r;\n  const int SM = 1024 + ST * (NT * 128 + 8192 * NW) + ((FL & 131072) ? 8192 : 0) + (NW == 2 ? 32768 : 0);\n  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3((FL & 524288) ? 384 : 256, 1, 1); cfg.dynamicSmemBytes = SM; cfg.stream = at::cuda::getCurrentCUDAStream();\n  if (cudaLaunchKernelEx(&cfg, k, p, tx, to, tw, t8, tz, tr, t6) != cudaSuccess) return (int)cudaGetLastError();\n  return 0;\n}\nint64_t run(int64_t v, torch::Tensor Fl, torch::Tensor Wp, torch::Tensor Wn, torch::Tensor Wt, torch::Tensor x, torch::Tensor out, torch::Tensor prof, int64_t l2p, int64_t grid, int64_t pat) {\n  switch (v) {\n    case 0: return go<144, 8, 184320>(Fl, Wp, Wn, Wt, x, out, prof, (int)l2p, (int)grid, (int)pat);\n    case 1: return go<128, 5, 577538>(Fl, Wp, Wn, Wt, x, out, prof, (int)l2p, (int)grid, (int)pat);\n    case 2: return go<128, 5, 1074450434>(Fl, Wp, Wn, Wt, x, out, prof, (int)l2p, (int)grid, (int)pat);\n  }\n  return -1;\n}\n'
_d256_ROUTES = {'qkv_gate': (144, 8, 184320), 'unpooler': (128, 5, 577538), 'pooler': (128, 5, 1074450434), 'o': (128, 5, 577538)}
_d256_TEMPLATES = [(144, 8, 184320), (128, 5, 577538), (128, 5, 1074450434)]
_d256__tls = threading.local()
_d256__cuda = []

def _d256__bind(x):
    if getattr(_d256__tls, 'device', None) == x.device.index:
        return
    if not _d256__cuda:
        cu = C.CDLL('libcuda.so.1')
        for name, args in (('cuCtxGetCurrent', [C.POINTER(C.c_void_p)]), ('cuDeviceGet', [C.POINTER(C.c_int), C.c_int]), ('cuDevicePrimaryCtxRetain', [C.POINTER(C.c_void_p), C.c_int]), ('cuCtxSetCurrent', [C.c_void_p])):
            fn = getattr(cu, name)
            fn.argtypes, fn.restype = (args, C.c_int)
        _d256__cuda.append(cu)
    cu = _d256__cuda[0]
    ctx = C.c_void_p()
    cu.cuCtxGetCurrent(C.byref(ctx))
    if not ctx.value:
        dev, primary = (C.c_int(), C.c_void_p())
        if cu.cuDeviceGet(C.byref(dev), x.device.index or 0) == 0 and cu.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
            cu.cuCtxSetCurrent(primary)
    _d256__tls.device = x.device.index

def _d256__pack(w, nt):
    n, k = w.shape
    nb, kc = (n // nt, k // 64)
    r = torch.arange(nt, device=w.device)[:, None].expand(nt, 64)
    c = torch.arange(64, device=w.device)[None, :].expand(nt, 64)
    pos = (r * 64 + (c // 8 ^ r & 7) * 8 + c % 8).reshape(-1)
    t = w.view(nb, nt, kc, 64).permute(2, 0, 1, 3).reshape(kc, nb, nt * 64)
    o = torch.empty_like(t)
    o[:, :, pos] = t
    return o.contiguous()

def _d256_prepare(weights):
    mod = _near_extension()
    dev = next(iter(weights.values())).device
    st = {'mod': mod, 'w': {}, 'wt': {}, 'p': {}, 'flag': torch.zeros(16 * 400, dtype=torch.int32, device=dev), 'prof': torch.zeros(1, dtype=torch.int64, device=dev), 'weights': weights}
    for layer, (nt, ST, fl) in _d256_ROUTES.items():
        w = weights[layer].contiguous()
        st['w'][layer] = w
        st['p'][layer] = _d256__pack(w, nt)
    return st

def _d256_kernel_fn(data, state):
    x, layer, n = (data['x'], data['config']['layer'], data['config']['n'])
    m = x.shape[0]
    if m != 256 or layer not in _d256_ROUTES:
        w = state['weights'][layer][:n]
        if w.dtype == torch.float32:
            return x.float() @ w.T
        return x @ w.T
    _d256__bind(x)
    nt, ST, fl = _d256_ROUTES[layer]
    t = (nt, ST, fl)
    grid = m // (128 if fl & 524288 else 64) * (n // nt) * (2 if fl & 131072 else 1)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    w = state['w'][layer]
    r = state['mod'].run(_d256_TEMPLATES.index(t), state['flag'], state['p'][layer], w, w, x.contiguous(), out, state['prof'], 3, grid, 0)
    if r != 0:
        raise RuntimeError('kernel launch %d' % r)
    return out
_K['ext_dense256'] = {'prepare': _d256_prepare, 'kernel_fn': _d256_kernel_fn}
_TABLE['qkv_gate:256'] = 'ext_dense256'
_TABLE['unpooler:256'] = 'ext_dense256'
_TABLE['pooler:256'] = 'ext_dense256'
_TABLE['o:256'] = 'ext_dense256'


from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _near_linear
_near_prepare_parent = prepare
_near_kernel_parent = kernel_fn
_near_scored = frozenset((1, 8, 16, 32, 128, 256))
_near_policy = {'pooler': [[33, 40, 'stock_c64'], [56, 72, 'stock_c64'], [137, 152, 'stock_t'], [257, 272, 'stock_t']], 'unpooler': [[33, 40, 'stock_c64'], [49, 64, 'stock_t'], [129, 152, 'stock_c64'], [153, 176, 'stock_t']], 'o': [[57, 64, 'stock_c64'], [129, 136, 'stock_copy']], 'qkv_gate': [[33, 40, 'stock_c64'], [129, 152, 'stock_c64'], [153, 176, 'stock_copy'], [208, 223, 'stock_c64'], [224, 255, 'kj_tail'], [304, 336, 'stock_r512']]}
_near_mod = None
_near_lock = threading.Lock()
_near_source = _d256_CU.replace('p.MT = M / (64 * NW);', 'p.MT = (M + 64 * NW - 1) / (64 * NW);')

def _near_extension():
    global _near_mod
    with _near_lock:
        if _near_mod is None:
            name = 'okc_tail_' + hashlib.sha256(_near_source.encode()).hexdigest()[:12]
            _near_mod = _prep_inline(name, cpp_sources='int64_t run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);', cuda_sources=_near_source, functions=['run'], extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr'], verbose=False)
    return _near_mod

def prepare(weights):
    compiled = []
    def compile_nearby():
        try:
            compiled.append((_near_extension(), None))
        except Exception as error:
            compiled.append((None, error))
    thread = _CtxThreading.Thread(target=compile_nearby, daemon=True)
    thread.start()
    state = _near_prepare_parent(weights)
    thread.join()
    if compiled[0][1] is not None:
        raise compiled[0][1]
    dense = state.get('ext_dense256')
    state['near_tail'] = None if dense is None else (compiled[0][0], torch.zeros_like(dense['flag']))
    packed = {}
    for layer, ranges in _near_policy.items():
        w = state['weights'][layer]
        for lo, hi, mode in ranges:
            if (layer, mode) in packed:
                continue
            if mode == 'kj_tail':
                continue
            elif mode == 'stock':
                packed[layer, mode] = w
            elif mode == 'stock_copy':
                packed[layer, mode] = w.clone(memory_format=torch.contiguous_format)
            elif mode == 'stock_t':
                packed[layer, mode] = w.t().contiguous().t()
            elif mode.startswith('stock_r'):
                pad = int(mode[7:])
                storage = torch.zeros((w.shape[0], w.shape[1] + pad), dtype=w.dtype, device=w.device)
                storage[:, :w.shape[1]].copy_(w)
                packed[layer, mode] = storage[:, :w.shape[1]]
            elif mode.startswith('stock_c'):
                pad = int(mode[7:])
                storage = torch.zeros((w.shape[1], w.shape[0] + pad), dtype=w.dtype, device=w.device)
                storage[:, :w.shape[0]].copy_(w.t())
                packed[layer, mode] = storage[:, :w.shape[0]].t()
            else:
                raise ValueError('unsupported nearby layout')
    state['near_weights'] = packed
    return state

def kernel_fn(data, state):
    x, cfg = data['x'], data['config']
    m, layer = x.shape[0], cfg['layer']
    if m in _near_scored:
        return _near_kernel_parent(data, state)
    expected = _NB_KN.get(layer)
    if expected is not None and x.shape[1] == expected[0] and cfg['n'] == expected[1]:
        for lo, hi, mode in _near_policy.get(layer, ()):
            if lo <= m <= hi:
                if mode == 'kj_tail':
                    dense, tail = state.get('ext_dense256'), state.get('near_tail')
                    if layer == 'qkv_gate' and 193 <= m <= 255 and dense is not None and tail is not None:
                        _d256__bind(x)
                        ext, flags = tail
                        out = torch.empty((m, cfg['n']), dtype=x.dtype, device=x.device)
                        weight = dense['w'][layer]
                        rc = ext.run(0, flags, dense['p'][layer], weight, weight, x.contiguous(), out, dense['prof'], 3, 128, 0)
                        if rc:
                            raise RuntimeError('nearby launch failed: ' + str(rc))
                        return out
                    return _near_linear(x, state['weights'][layer][:cfg['n']], None)
                weight = state['near_weights'][layer, mode]
                return _near_linear(x, weight[:cfg['n']], None)
    return _near_kernel_parent(data, state)


def _prep_sk2_compile():
    return _prep_inline('selected_sk2_' + hashlib.sha256(_p5__SOURCE.encode()).hexdigest()[:12], '#include <torch/extension.h>\n' + _p5_CPP_SRC, cuda_sources=_p5__SOURCE, functions=['sk2'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)

def _prep_dense_compile():
    _p1_cps_build('m32', [_p1__SETTING], 2)
    items = sorted(_p1_STREAM_SETTINGS.items())
    _p1__p0__NDD_cps_build('sm', [r['inst'] for _, r in items], [r['depth'] for _, r in items])
    _p1__p0__oc_build_olayer([_p1__p0__OC_OL_CONFIG])
    _p1__p0__oc_build_rl([_p1__p0__OC_RL_CONFIG])

_K['ext_gm12']['warm'] = _p2__build
_K['ext_dense8']['warm'] = _prep_dense_compile
_K['ext_router6d3']['warm'] = _p3__ext
_K['ext_sk2t4']['warm'] = _prep_sk2_compile

_G11_STEP = r'''
template <int J, int KH> IN void step11(uint32_t lg, uint32_t lh, uint32_t c, uint32_t s, uint32_t tb, uint32_t* a) {
  uint32_t cg = c, ch, sg = s, sh;
  if constexpr (KH) asm("mul.hi.u32 %0, %1, %2;" : "=r"(cg) : "r"(c), "r"(1u << 28));
  asm("mul.hi.u32 %0, %1, %2;" : "=r"(ch) : "r"(c), "r"(KH ? (1u << 26) : (1u << 30)));
  if constexpr (J) asm("mul.lo.u32 %0, %1, %2;" : "=r"(sg) : "r"(s), "r"(1u << J));
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(sh) : "r"(s), "r"(2u << J));
  const uint32_t hg = (cg & 0x03030303u) | tb | (sg & 0x80808080u);
  const uint32_t hh = (ch & 0x03030303u) | tb | (sh & 0x80808080u);
  a[0] = bytes_of(lg, hg, 0x5140u); a[2] = bytes_of(lg, hg, 0x7362u);
  a[1] = bytes_of(lh, hh, 0x5140u); a[3] = bytes_of(lh, hh, 0x7362u);
}
IN uint2 load_w2(const void* p) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
#define FENCE'''
_G11_LOADS_OLD = '''    w[u][0] = load_w(wp + (size_t)u * sc); w[u][1] = load_w(wp + (size_t)u * sc + 32);
    w[u][2] = load_w(wp + (size_t)u * sc + 64);'''
_G11_LOADS_NEW = '''    if constexpr (F & 64) {
      const uint4* bq = wq + (size_t)cta * sa + (size_t)warp * sb + (size_t)(u >> 1) * sc;
      w[u][0] = load_w(bq + (u & 1) * 64 + lane); w[u][1] = load_w(bq + (u & 1) * 64 + 32 + lane);
      if ((u & 1) == 0) w[u][2] = load_w(bq + 128 + lane);
      else { const uint2 s2 = load_w2(reinterpret_cast<const uint2*>(bq + 160) + lane); w[u][2] = make_uint4(s2.x, s2.y, 0u, 0u); }
    } else {
    w[u][0] = load_w(wp + (size_t)u * sc); w[u][1] = load_w(wp + (size_t)u * sc + 32);
    w[u][2] = load_w(wp + (size_t)u * sc + 64);
    }'''
_G11_COMP_OLD = '''    uint32_t a[4][4];
    if constexpr (F & 32) step7(w[u][0].x, w[u][0].z, w[u][2].x, t0, a[0]); else step(w[u][0].x, w[u][0].z, w[u][2].x, t0, t1, a[0]);'''
_G11_COMP_NEW = '''    uint32_t a[4][4];
    if constexpr (F & 64) {
      const uint4 cq = w[u & ~1][2];
      const uint32_t sw = (u & 1) ? w[u | 1][2].y : w[u | 1][2].x, c0 = (u & 1) ? cq.z : cq.x, c1 = (u & 1) ? cq.w : cq.y;
      step11<0, 0>(w[u][0].x, w[u][0].z, c0, sw, t0, a[0]);
      mma(acc, a[0][0], a[0][1], a[0][2], a[0][3], xv[u][0].x, xv[u][0].y);
      step11<2, 1>(w[u][0].y, w[u][0].w, c0, sw, t0, a[1]);
      mma(acc, a[1][0], a[1][1], a[1][2], a[1][3], xv[u][0].z, xv[u][0].w);
      step11<4, 0>(w[u][1].x, w[u][1].z, c1, sw, t0, a[2]);
      mma(acc, a[2][0], a[2][1], a[2][2], a[2][3], xv[u][1].x, xv[u][1].y);
      step11<6, 1>(w[u][1].y, w[u][1].w, c1, sw, t0, a[3]);
      mma(acc, a[3][0], a[3][1], a[3][2], a[3][3], xv[u][1].z, xv[u][1].w);
      continue;
    }
    if constexpr (F & 32) step7(w[u][0].x, w[u][0].z, w[u][2].x, t0, a[0]); else step(w[u][0].x, w[u][0].z, w[u][2].x, t0, t1, a[0]);'''
_G11_ESC_OLD = """      const float c = __uint_as_float(xb[r] << 16) * esc_delta(e[r], bq);
      const bool ok = e[r] != 0xFFFFFFFFu;
      const float cv = ok ? c : 0.f;
      if (e[r] >> 31) ec[1] += cv; else ec[0] += cv;
    }"""
_G11_ESC_NEW = """      const bool ok = e[r] != 0xFFFFFFFFu;
      if constexpr (F & 16) {
        // x * true and x * decoded are exact products; kept apart so a lone term cancels exactly against the main sum
        const float xf = __uint_as_float(xb[r] << 16);
        const uint32_t t = e[r], dh = ((t >> 8) & 0x80u) | bq;
        const float pv = ok ? xf * __uint_as_float(t << 16) : 0.f, nv = ok ? -(xf * __uint_as_float(((dh << 8) | (t & 0xFFu)) << 16)) : 0.f;
        if (t >> 31) { ec[1] += nv; ep[1] += pv; } else { ec[0] += nv; ep[0] += pv; }
      } else {
      const float c = __uint_as_float(xb[r] << 16) * esc_delta(e[r], bq);
      const float cv = ok ? c : 0.f;
      if (e[r] >> 31) ec[1] += cv; else ec[0] += cv;
      }
    }"""
_G11_EC_OLD = "    float ec[2] = {0.f, 0.f};\n    #pragma unroll\n    for (int r = 0; r < ER; ++r) {"
_G11_EC_NEW = "    float ec[2] = {0.f, 0.f}, ep[2] = {0.f, 0.f};\n    #pragma unroll\n    for (int r = 0; r < ER; ++r) {"
_G11_RED_OLD = "      if (lane == 0) red[r][KS] = v;\n    }\n    __syncthreads();"
_G11_RED_NEW = """      if (lane == 0) red[r][KS] = v;
      if constexpr (F & 16) {
        float u = ep[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) u += __shfl_xor_sync(0xffffffffu, u, o);
        if (lane == 0) red2[r] = u;
      }
    }
    __syncthreads();"""
_G11_DECL_OLD = "  __shared__ float red[2][KS + 1];\n"
_G11_DECL_NEW = "  __shared__ float red[2][KS + 1];\n  __shared__ float red2[2];\n"
_G11_FIN_OLD = "    if constexpr (!(F & 1)) v += red[tid][KS];\n"
_G11_FIN_NEW = "    if constexpr (!(F & 1)) v += red[tid][KS];\n    if constexpr (!(F & 1) && (F & 16)) v += red2[tid];\n"
_G11_PAIRS = ((_G11_ESC_OLD, _G11_ESC_NEW), (_G11_EC_OLD, _G11_EC_NEW), (_G11_RED_OLD, _G11_RED_NEW), (_G11_DECL_OLD, _G11_DECL_NEW), (_G11_FIN_OLD, _G11_FIN_NEW))
_G11_OK = (_p2_SRC.count('\n#define FENCE') == 1 and _p2_SRC.count(_G11_LOADS_OLD) == 1 and _p2_SRC.count(_G11_COMP_OLD) == 1
           and all(_p2_SRC.count(a_) == 1 for a_, _ in _G11_PAIRS))
if _G11_OK:
    _p2_SRC = _p2_SRC.replace('\n#define FENCE', _G11_STEP, 1).replace(_G11_LOADS_OLD, _G11_LOADS_NEW).replace(_G11_COMP_OLD, _G11_COMP_NEW)
    for _a, _b in _G11_PAIRS:
        _p2_SRC = _p2_SRC.replace(_a, _b)
    _p2_INST = list(_p2_INST) + [(8, 2, _r * 1000 + 112) for _r in (8, 9, 10)]
_G11_BLK = 2816


def _g11_pack(w, ks):
    """11-bit payload in blocks of two units of the 12-bit pseudo-row layout, stored [pair][tile][warp]."""
    pw = _p2_pseudo(w)
    N2, K2 = pw.shape
    dev = w.device
    T, U = N2 // 16, K2 // 64
    if U % (2 * ks) or U // 2 != ks:
        return None
    bits = pw.view(torch.int16).to(torch.int32) & 0xFFFF
    low, e71, sign = bits & 255, (bits >> 8) & 127, bits >> 15
    counts = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([counts[b:b + 4].sum() for b in range(125)]).argmax())
    off = e71 - base
    outside = (off < 0) | (off > 3)
    off = off.masked_fill(outside, 0)
    dsh = (-base) % 4
    if base + dsh + 3 > 126:
        dsh -= 4
    if base + dsh < 1:
        return None
    lane, d, rh, kh, q = (torch.arange(n, device=dev) for n in (32, 2, 2, 2, 4))
    row = (16 * torch.arange(T, device=dev)).view(-1, 1, 1, 1, 1, 1, 1) + (lane // 4).view(1, 1, -1, 1, 1, 1, 1) + 8 * rh.view(1, 1, 1, 1, -1, 1, 1)
    col = (64 * torch.arange(U, device=dev)).view(1, -1, 1, 1, 1, 1, 1) + 32 * d.view(1, 1, 1, -1, 1, 1, 1) + 8 * (lane % 4).view(1, 1, -1, 1, 1, 1, 1) + 4 * kh.view(1, 1, 1, 1, 1, -1, 1) + q.view(1, 1, 1, 1, 1, 1, -1)
    row, col = torch.broadcast_tensors(row, col)
    lo, of, sg = low[row, col].long(), off[row, col].long(), sign[row, col].long()
    lob = lo.to(torch.uint8).permute(0, 1, 3, 2, 4, 5, 6).reshape(T, U, 1024)
    qs = (8 * q).view(1, 1, 1, 1, -1)
    C = ((of[:, :, :, :, 0, 0, :] << qs) | (of[:, :, :, :, 1, 0, :] << (qs + 2)) |
         (of[:, :, :, :, 0, 1, :] << (qs + 4)) | (of[:, :, :, :, 1, 1, :] << (qs + 6))).sum(-1)
    S = torch.zeros(T, U, 32, dtype=torch.long, device=dev)
    for dd in range(2):
        for kk in range(2):
            j = 2 * (2 * dd + kk)
            S |= ((sg[:, :, :, dd, 0, kk, :] << (qs[..., 0, :] + 7 - j)) | (sg[:, :, :, dd, 1, kk, :] << (qs[..., 0, :] + 6 - j))).sum(-1)

    def u32(t):
        return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
    P2 = U // 2
    Cp = u32(C.view(T, P2, 2, 32, 2).permute(0, 1, 3, 2, 4).reshape(T, P2, 32, 4)).contiguous().view(torch.uint8).reshape(T, P2, 512)
    Sp = u32(S.view(T, P2, 2, 32).permute(0, 1, 3, 2).reshape(T, P2, 32, 2)).contiguous().view(torch.uint8).reshape(T, P2, 256)
    blk = torch.cat([lob.view(T, P2, 2048), Cp, Sp], -1)
    wq = blk.view(T, ks, P2 // ks, _G11_BLK).permute(2, 0, 1, 3).contiguous().reshape(-1)
    hb = (sign << 7) | (e71 + dsh)
    scaled = ((hb << 8 | low) << 16).contiguous().view(torch.float32)
    orig = (bits << 16).contiguous().view(torch.float32)
    inw = ~outside
    ok = bool(torch.isfinite(scaled[inw]).all()) and bool(((e71[inw] + dsh) > 0).all()) and torch.equal((scaled[inw] * 2.0 ** (-2 * dsh)).view(torch.int32), orig[inw].view(torch.int32))
    if not ok:
        return None
    tb4 = (base + dsh) * 0x01010101
    t1 = int(torch.tensor([2.0 ** (-2 * dsh)], dtype=torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
    blk16 = _G11_BLK // 16
    return dict(wq=wq, base=base, tb4=tb4, t1=t1, sa=ks * blk16, sb=blk16, sc=T * ks * blk16)


def _g11_exact_escapes(w, base):
    """The escape terms x * true and x * decoded are single BF16 x BF16 products, exact in FP32 when finite."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8 & 127
    esc = (hi < base) | (hi > base + 3)
    zero = bits & 32767 == 0
    if int(zero.sum()) > 32:
        return False
    unsafe = zero | esc  # structured escapes (a row or column at 10x the ordinary 1.35%) stay on the 12-bit path
    if bool((unsafe.sum(dim=1) * 10 > bits.shape[1]).any() | (unsafe.sum(dim=0) * 10 > bits.shape[0]).any()):
        return False
    escaped = bits[esc]
    actual = (escaped << 16).contiguous().view(torch.float32)
    proxy = ((escaped & 33023 | base << 8) << 16).contiguous().view(torch.float32)
    return bool(torch.isfinite(actual).all()) and bool(torch.isfinite(proxy).all())


_g11_parent_prepare, _g11_parent_kernel = prepare, kernel_fn


def prepare(weights):
    state = _g11_parent_prepare(weights)
    try:
        w = weights.get('pooler') if hasattr(weights, 'get') else None
        if _G11_OK and w is not None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] == 8192 and w.shape[0] % 16 == 0 and not _structured_zeros(w):
            w = w.contiguous()
            p = _g11_pack(w, 8)
            if p is not None and _g11_exact_escapes(w, p['base']):
                for R in (8, 9, 10):
                    tab, ne, mx, over = _p2_table_flat(w, p['base'], 4, R)
                    if not over:
                        break
                if not over:
                    _p2__build()
                    torch.cuda.synchronize()
                    p.update(tab=tab, f=R * 1000 + 112, N=w.shape[0])
                    if isinstance(state, dict):
                        state['_g11'] = p
    except Exception:
        if isinstance(state, dict):
            state.pop('_g11', None)
    return state


def kernel_fn(data, state):
    p = state.get('_g11') if isinstance(state, dict) else None
    if p is not None:
        cfg = data['config']
        if cfg['layer'] == 'pooler' and cfg['m'] == 1 and cfg['n'] == p['N']:
            x = data['x']
            out = torch.empty((1, p['N']), dtype=torch.bfloat16, device=x.device)
            _p2__build().run(p['wq'], x.contiguous(), p['tab'], 0, out, p['tb4'], p['t1'], p['base'], p['sa'], p['sb'], p['sc'], 8, 2, p['f'])
            return out
    return _g11_parent_kernel(data, state)
