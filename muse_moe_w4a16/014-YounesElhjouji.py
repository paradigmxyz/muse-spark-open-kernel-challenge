# okc: problem=muse_moe_w4a16
# SPDX-License-Identifier: Apache-2.0
# Portions Copyright vjeux, licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions Copyright 2026 alygg77.
# Portions Copyright 2026 team keell0renz (Bohdan Agarkov).
# Portions derived from keell0renz/muse-open-kernel-challenge, licensed under Apache 2.0.
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com. This attribution is retained under the Apache License 2.0.
# Modifications: remove diagnostics, rename symbols, combine with a fused small-batch path, guard empty work ranges; preserve lossless scale compression and per-expert completion counters.
# Modifications: the unit-done counters of the stream kernel are released once a unit (one CTA-wide barrier and one value-4 red.release.gpu by thread 0) instead of once per warpgroup; the plan of the stream kernel is computed by a warp scan instead of one lane; the final pass handles two tokens a round and keeps their rows in registers.
# Modifications: apply global scales to accumulators before norm weights; normalize expert outputs before multiplying routing weights, with explicit FP32 multiplication order.
# Modifications: fence generic global row stores before releasing counters for asynchronous global row reads, in the gather and both phase-A completion paths.
# Modifications: use a two-tile kernel with early weight fills and 256-pair routing tables for token counts 9 through 32; retain the existing kernels outside that range and the arithmetic and proxy-fence fixes.
# Modifications: the small kernel waits for intermediate slices using a reserved BF16 NaN pattern, resets scratch after the final barrier, and handles token counts 1 through 3.
# Modifications: a one-token routing fast path uses one warp and one early weight fill.
# Modifications: one-tile passes use two FP32 accumulator chains; for at most eight tokens the first fills count routed experts by a warp OR reduction, retaining one early fill for one token.
# Modifications: token counts 1 through 16 use the one-tile small kernel; counts 17 through 32 retain the original mid kernel. Only these two small modules are prepared.
# Modifications: for at most eight tokens the producer starts initial fills before the rest of the CTA. In both small modules only the helper fences and announces phase-B completion; readers wait with GPU acquire before the retained final CTA barrier. One-token calls retain one early fill.
# Modifications: the one-tile kernel uses 128 resident CTAs; the middle kernel retains 132.
# Modifications: specialize compiled sources to their reachable paths; remove unused kernel instances, debug and ablation scaffolding, and unnecessary tiny-module preparation. Retain the peeled asynchronous first stage.
# Modifications: read immutable per-expert global scales through read-only loads in the stream epilogue.
# Modifications: the middle module keeps both tile partials in registers and releases their shared slot before epilogues; its routing metadata uses the bounded middle-range capacity.
# Modifications: rotate middle down-phase CTA ownership by 67 ranks, with matching planned and executed ranges.
# Modifications: specialize one-token routing from producer-loaded ids while retaining epoch publication; accumulate FP32 interval norm sums before warp shuffles and atomics.
# Modifications: the stream kernel stores each NVFP4 code word in the multiply-based bit placement of the middle small kernel and decodes it with two rotations and one multiply-and-mask; values and scale pairing are unchanged.
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy at www.apache.org/licenses/LICENSE-2.0 .
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.
"""Routed NVFP4 experts. Weight repacking preserves every code and scale byte."""
import hashlib

import torch
from torch.utils.cpp_extension import load_inline


HIDDEN = 4096
SMS = 132
POST_NORM_EPS = 1e-8
RB8 = 36864   
RB5 = 35968   
TAB_LIST = 901     
TAB_PAIRS = 4096   
GS_SHIFT = 2.0 ** 62
MAX_M = TAB_PAIRS // 8
M_ = 0x81C081C0


CPP = """void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,
             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl);"""

_RING_SOURCES = {False: '\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <ATen/cuda/CUDAContext.h>\n__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n"\n               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));\n}\n\n__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }\ntemplate <int SEL>\n__device__ __forceinline__ uint32_t prmt(uint32_t a) {\n  uint32_t r; asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r;\n}\n__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }\n__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\n__device__ __forceinline__ void decode(uint32_t w, uint32_t sa, uint32_t sb, uint32_t* a) {\n  const uint32_t M = 0x81C081C0;\n  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;\n  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);\n  a[0] = as32(__hmul2(as2(r0), as2(sa)));\n  a[1] = as32(__hmul2(as2(r1), as2(sb)));\n  a[2] = as32(__hmul2(as2(r2), as2(sa)));\n  a[3] = as32(__hmul2(as2(r3), as2(sb)));\n}\n\n__device__ __forceinline__ uint32_t scale2(uint32_t b) {\n  return b * 0x10u + 0x5C005C00u;\n}\n__device__ __forceinline__ void ldx(uint4& v, const void* p) {\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n}\nstruct GS { float v[64]; };\n__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }\n__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {\n  asm volatile("{\\n.reg .pred P1;\\nBARRIER_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra BARRIER_WAIT;\\nDONE:\\n}\\n" ::"r"(b), "r"(par) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }\n__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");\n  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");\n}\ntemplate <int NT, int S>\n__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,\n                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;\n  int end = first + cnt;\n  const int WW = 64 / S, w0 = u * WW;\n  uint4 xv[NT][2 * WW];\n  for (;;) {\n    uint32_t bad_ = 0;\n#pragma unroll\n    for (int n = 0; n < NT; ++n) {\n      int idx = first + n * 8 + r;\n      if (idx < end) {\n        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;\n        if (div == 0) {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }\n#pragma unroll\n          for (int i = 0; i < 2 * WW; ++i) {\n            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};\n#pragma unroll\n            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }\n        }\n      } else {\n#pragma unroll\n        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;\n    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;\n    __nanosleep(100);\n  }\n  for (; b < bend; ++b, ++j) {\n    int s = j % 4;\n    mbar_wait(su32(&fullb[s]), (j / 4) & 1);\n    const char* wg = ring + s * 36864 + (w0 >> 3) * 4608 + t * 16;\n    const char* wl = wg + (w0 & 7) * 512;\n    uint4 qs = *(const uint4*)(wg + 4096);\n    uint32_t sw[4] = {qs.x, qs.y, qs.z, qs.w};\n    if (S == 16 && (u & 1)) { sw[0] = qs.z; sw[1] = qs.w; }\n    float acc[NT][4];\n#pragma unroll\n    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n    float ch_[2][4] = {};\n#pragma unroll\n    for (int wi = 0; wi < WW; ++wi) {\n      uint4 q = *(const uint4*)(wl + wi * 512);\n      uint32_t sv = sw[wi >> 1];\n      uint32_t sa = scale2((wi & 1) ? prmt<0x4242>(sv) : prmt<0x4040>(sv));\n      uint32_t sb = scale2((wi & 1) ? prmt<0x4343>(sv) : prmt<0x4141>(sv));\n      uint32_t wd[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        uint32_t a[4];\n        decode(wd[k], sa, sb, a);\n#pragma unroll\n        for (int n = 0; n < NT; ++n) {\n          const uint4& v = xv[n][2 * wi + (k >> 1)];\n          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;\n          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);\n        }\n      }\n    }\n    if (NT == 1) {\n#pragma unroll\n      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];\n    }\n    float4* rs = (float4*)(red + s * (S * 8 * 32));\n#pragma unroll\n    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);\n    __syncwarp();\n    if (t == 0) mbar_arrive(su32(&doneb[s]));\n  }\n}\n__device__ __forceinline__ float silu_(float s) {\n  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));\n  return s * r;\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  const int end = first + cnt, ra = b * 8 + r;\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    const int i0 = first + n * 8 + c2 * 2;\n    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;\n    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n  }\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, float (&ns)[2][2]) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  int end = first + cnt;\n  const int row = b * 16 + r;\n  const float f0 = nw[row], f1 = nw[row + 8];\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;\n    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];\n    const int i0 = first + n * 8 + c2 * 2;\n    if (i0 < end) {\n      const int q = list[i0];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[0]; o[row + 8] = c[2];\n      ns[n][0] += p0;\n    }\n    if (i0 + 1 < end) {\n      const int q = list[i0 + 1];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[1]; o[row + 8] = c[3];\n      ns[n][1] += p1;\n    }\n  }\n}\ntemplate <int S, int NTM>\n__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,\n                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {\n  const int th = threadIdx.x, u = th >> 5, tl = th & 31;\n  __shared__ int epS;\n  int* const gctl = (int*)sb;\n  int ev[8]; int nfast = 0;\n  const bool st0 = NTM == 1 && n <= 64;\n  if constexpr (NTM == 1) {\n    if (st0 && u == S) {\n      const int e0_ = tl < n ? __ldg(gids + tl) : -1, e1_ = tl + 32 < n ? __ldg(gids + tl + 32) : -1;\n      if (tl == 0) {\n#pragma unroll\n        for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n        mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n        tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384);\n      }\n      __syncwarp();\n      unsigned bits_ = 0;\n      if ((unsigned)e0_ < 32u) bits_ |= 1u << e0_;\n      if ((unsigned)e1_ < 32u) bits_ |= 1u << e1_;\n      const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n      const int np_ = __popc(pm_);\n      const int TC_ = 2048 * np_, lo_ = (int)blockIdx.x * TC_ / 128, hi_ = ((int)blockIdx.x + 1) * TC_ / 128;\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      const int pn_ = __popc(pm_ & ((2u << tl) - 1u));\n      const int e0f = __ffs(__ballot_sync(0xffffffffu, pn_ > (Gs >> 9))) - 1, e1f = __ffs(__ballot_sync(0xffffffffu, pn_ > ((Gs + 1) >> 9))) - 1;\n      if (tl == 0) {\n        if (nfast > 0) tma(su32(&fullb[0]), su32(ring), W13 + (long)e0f * eb13 + (long)(Gs & 511) * 36864, 36864);\n        if (nfast > 1) tma(su32(&fullb[1]), su32(ring + 36864), W13 + (long)e1f * eb13 + (long)((Gs + 1) & 511) * 36864, 36864);\n      }\n    }\n  }\n  int ep_ = 0;\n  if (th == 0) ep_ = *(volatile int*)gctl;\n  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n#pragma unroll\n      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;\n    }\n  }\n  if (th == 0 && !st0) {\n#pragma unroll\n    for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n  }\n  __syncthreads();\n  if (th == S * 32 && !st0) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n      int pn_, np_;\n      if (n <= 64) {\n        unsigned bits_ = 0;\n#pragma unroll\n        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];\n        const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n        pn_ = __popc(pm_ & ((2u << tl) - 1u)); np_ = __popc(pm_);\n      } else {\n        fcnt[tl] = 0;\n        __syncwarp();\n#pragma unroll\n        for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);\n        __syncwarp();\n        const int c_ = fcnt[tl], npc_ = (c_ + 7) >> 3;\n        pn_ = npc_;\n#pragma unroll\n        for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, pn_, d); if (tl >= d) pn_ += b_; }\n        np_ = __shfl_sync(0xffffffffu, pn_, 31);\n      }\n      const long TC_ = 2048L * np_;\n      const int lo_ = (int)((long)blockIdx.x * TC_ / 128), hi_ = (int)((long)(blockIdx.x + 1) * TC_ / 128);\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      for (int u2 = 0; u2 < nfast; ++u2) {\n        const int G = Gs + u2, p_ = G >> 9, b_ = G & 511;\n        const unsigned m_ = __ballot_sync(0xffffffffu, pn_ > p_);\n        const int e_ = __ffs(m_) - 1;\n        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 36864), W13 + (long)e_ * eb13 + (long)b_ * 36864, 36864);\n      }\n    }\n  }\n  mbar_wait(su32(tabb), 0);\n  if (th == 0) epS = ep_;\n  int* pass = tab + 1;\n  int* list = tab + 193;\n{\n  const int MW = (n / 8 + 31) >> 5;\n  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    bool l = (unsigned)e < 32u;\n    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }\n  }\n  __syncthreads();\n  if (th < 32) {\n    int p = 0;\n    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }\n    cnt[th] = p;\n  }\n  __syncthreads();\n  if (th < 32) {\n    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);\n    const int wf = NTM == 1 ? 4 : 5;\n    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 4 : 5) : 0;\n    int ps = c, pn = npc, cs = own;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) {\n      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);\n      if (th >= d) { ps += a_; pn += b_; cs += e_; }\n    }\n    const int cs_in = cs;\n    ps -= c; pn -= npc; cs -= own;\n    off[th] = ps;\n    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {\n      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;\n      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];\n    }\n    if (th == 31) tab[0] = pn + npc;\n    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);\n    if (th == 0) dl[0] = T_;\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const int lo_ = (int)((long)blockIdx.x * ((long)T_ << (9 - f)) / 128);\n      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);\n      const int e = m ? __ffs(m) - 1 : 31;\n      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);\n      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;\n      if (ql > n_e - 1) ql = n_e - 1;\n      if (ql < 0) ql = 0;\n      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }\n    }\n  }\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    if ((unsigned)e < 32u) {\n      int t = i >> 3, w = e * MW + (t >> 5);\n      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;\n    }\n  }\n  __syncthreads();\n  }\n  const int np = tab[0], G = gridDim.x;\n  const int P = epS & 1;\n  ssg += P * 256;\n  {\n    float* sso = ssg + (1 - 2 * P) * 256;\n    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;\n  }\n  int j = 0;\n  for (int ph = 0; ph < 2; ++ph) {\n    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;\n    const char* W = ph ? W2 : W13;\n    const long eb = ph ? eb2 : eb13;\n    const char* in = ph ? a : x;\n    char* out = ph ? y : (char*)a;\n    const int div = ph ? 0 : 3;\n    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];\n    const int c = blockIdx.x, lo = (int)((long)c * TC / 128), hi = (int)((long)(c + 1) * TC / 128);\n    if (u < S) {\n      int C = C0;\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }\n      }\n    } else if (u == S) {\n      if (tl == 0) {\n        int C = C0;\n        for (int p = p0; p < np && C < hi; ++p) {\n          int e = pass[3 * p];\n          const char* we = W + (long)e * eb;\n          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 4; if (j >= 4) mbar_wait(su32(&helpb[s]), ((j - 4) / 4) & 1); tma(su32(&fullb[s]), su32(ring + s * 36864), we + (long)b * 36864, 36864); } } } (C) = C1; }\n        }\n      }\n    } else {\n      int C = C0;\n      if (ph) mbar_wait(su32(nwb), 0);\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        int nt = (cnt_ + 7) >> 3;\n        const float gsf = gsp[2 * p + ph];\n       \n#pragma unroll\n#pragma unroll\n { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { float ns[2][2] = {}; for (; b < bend; ++b, ++j) { int s = j % 4; mbar_wait(su32(&doneb[s]), (j / 4) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf); __syncwarp(); if (tl == 0) mbar_arrive(su32(&helpb[s])); } if (ph) { for (int nn = 0; nn < 2; ++nn) { if (nn >= nt) break; float p0 = ns[nn][0], p1 = ns[nn][1]; for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); } const int i0 = first + nn * 8 + (tl & 3) * 2; if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + list[i0], p0); if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + list[i0 + 1], p1); } } } } (C) = C1; }\n      }\n    }\n  }\n  if (u == S + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }\n  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {\n    float ssv[8]; float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (lv[s]) {\n        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);\n        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;\n  };\n  const bool fin_ok = th < 256;\n  int it = blockIdx.x;\n  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;\n  bool lv[8]; float wv[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n  if (th == 0) {\n    int v_;\n    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);\n  }\n  __syncthreads();\n  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }\n  if (th >= 256 && np > 0) {\n    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];\n    uint4* ao = (uint4*)a;\n    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);\n  for (it += G; fin_ok && it < M * 4; it += G) {\n    tk = it >> 2; col = (it & 3) * 1024 + th * 4;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n    fin(tk, col, lv, wv);\n  }\n}\ntemplate <int NTM>\n__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {\n  __shared__ __align__(64) char ring[4 * 36864];\n  __shared__ __align__(16) float red[4 * 8 * 8 * 32];\n  __shared__ uint64_t fullb[4], doneb[4], helpb[4], tabb[1], gateb[1], nwb[1];\n  __shared__ int fcnt[32];\n  __shared__ __align__(128) float nw[4096];\n  __shared__ __align__(16) int tab[193 + 256];\n  __shared__ __align__(16) int ids[256];\n  __shared__ float gsp[2 * 64];\n  __shared__ __align__(16) int cnt[32];\n  __shared__ __align__(16) int off[32];\n  __shared__ uint32_t mask[32];\n  __shared__ int pre[32];\n  __shared__ int dl[5];\n  all_body<8, NTM>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);\n}\nvoid run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {\n  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));\n  const int M = (int)out.size(0);\n  w4all<1><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n}\n', True: '\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <ATen/cuda/CUDAContext.h>\n__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n"\n               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));\n}\n\n__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }\n\n__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }\n__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\n\n__device__ __forceinline__ void decode2(uint32_t w, uint32_t T, uint32_t* a) {\n  const uint32_t M = 0x81C081C0;\n  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;\n  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);\n  const nv_bfloat162 t2 = as2(T), sa = __low2bfloat162(t2), sb = __high2bfloat162(t2);\n  a[0] = as32(__hmul2(as2(r0), sa));\n  a[1] = as32(__hmul2(as2(r1), sb));\n  a[2] = as32(__hmul2(as2(r2), sa));\n  a[3] = as32(__hmul2(as2(r3), sb));\n}\n\n__device__ __forceinline__ void ldx(uint4& v, const void* p) {\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n}\nstruct GS { float v[64]; };\n__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }\n__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {\n  asm volatile("{\\n.reg .pred P1;\\nBARRIER_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra BARRIER_WAIT;\\nDONE:\\n}\\n" ::"r"(b), "r"(par) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }\n__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");\n  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");\n}\ntemplate <int NT, int S>\n__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,\n                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;\n  int end = first + cnt;\n  const int WW = 64 / S, w0 = u * WW;\n  uint4 xv[NT][2 * WW];\n  for (;;) {\n    uint32_t bad_ = 0;\n#pragma unroll\n    for (int n = 0; n < NT; ++n) {\n      int idx = first + n * 8 + r;\n      if (idx < end) {\n        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;\n        if (div == 0) {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }\n#pragma unroll\n          for (int i = 0; i < 2 * WW; ++i) {\n            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};\n#pragma unroll\n            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }\n        }\n      } else {\n#pragma unroll\n        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;\n    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;\n    __nanosleep(100);\n  }\n  for (; b < bend; ++b, ++j) {\n    int s = j % 4;\n    mbar_wait(su32(&fullb[s]), (j / 4) & 1);\n    static_assert(S == 8, "the paired 5-bit scale layout is for 8 consumer warps");\n    const char* ub = ring + s * 35968;\n    const char* wg = ub + u * 4480 + t * 16;\n    const char* wl = wg;\n    const uint32_t* sp = (const uint32_t*)(ub + u * 4480 + 4096) + 3 * t;\n    const uint32_t sq[3] = {sp[0], sp[1], sp[2]};\n    const uint32_t Kc = *(const uint32_t*)(ub + 35840 + u * 4);\n    float acc[NT][4];\n#pragma unroll\n    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n    float ch_[2][4] = {};\n#pragma unroll\n    for (int wi = 0; wi < WW; ++wi) {\n      uint4 q = *(const uint4*)(wl + wi * 512);\n      const uint32_t T = (((wi % 3) ? (sq[wi / 3] >> (5 * (wi % 3))) : sq[wi / 3]) & 0x001F001Fu) * 16u + Kc;\n      uint32_t wd[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        uint32_t a[4];\n        decode2(wd[k], T, a);\n#pragma unroll\n        for (int n = 0; n < NT; ++n) {\n          const uint4& v = xv[n][2 * wi + (k >> 1)];\n          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;\n          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);\n        }\n      }\n    }\n    if (NT == 1) {\n#pragma unroll\n      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];\n    }\n    float4* rs = (float4*)(red + s * (S * 8 * 32));\n#pragma unroll\n    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);\n    __syncwarp();\n    if (t == 0) mbar_arrive(su32(&doneb[s]));\n  }\n}\n__device__ __forceinline__ float silu_(float s) {\n  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));\n  return s * r;\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  const int end = first + cnt, ra = b * 8 + r;\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    const int i0 = first + n * 8 + c2 * 2;\n    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;\n    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n  }\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, float (&ns)[2][2]) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  int end = first + cnt;\n  const int row = b * 16 + r;\n  const float f0 = nw[row], f1 = nw[row + 8];\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;\n    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];\n    const int i0 = first + n * 8 + c2 * 2;\n    if (i0 < end) {\n      const int q = list[i0];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[0]; o[row + 8] = c[2];\n      ns[n][0] += p0;\n    }\n    if (i0 + 1 < end) {\n      const int q = list[i0 + 1];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[1]; o[row + 8] = c[3];\n      ns[n][1] += p1;\n    }\n  }\n}\ntemplate <int S, int NTM>\n__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,\n                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {\n  const int th = threadIdx.x, u = th >> 5, tl = th & 31;\n  __shared__ int epS;\n  int* const gctl = (int*)sb;\n  int ev[8]; int nfast = 0;\n  const bool st0 = NTM == 1 && n <= 64;\n  if constexpr (NTM == 1) {\n    if (st0 && u == S) {\n      const int e0_ = tl < n ? __ldg(gids + tl) : -1, e1_ = tl + 32 < n ? __ldg(gids + tl + 32) : -1;\n      if (tl == 0) {\n#pragma unroll\n        for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n        mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n        tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384);\n      }\n      __syncwarp();\n      unsigned bits_ = 0;\n      if ((unsigned)e0_ < 32u) bits_ |= 1u << e0_;\n      if ((unsigned)e1_ < 32u) bits_ |= 1u << e1_;\n      const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n      const int np_ = __popc(pm_);\n      const int TC_ = 2048 * np_, lo_ = (int)blockIdx.x * TC_ / 128, hi_ = ((int)blockIdx.x + 1) * TC_ / 128;\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      const int pn_ = __popc(pm_ & ((2u << tl) - 1u));\n      const int e0f = __ffs(__ballot_sync(0xffffffffu, pn_ > (Gs >> 9))) - 1, e1f = __ffs(__ballot_sync(0xffffffffu, pn_ > ((Gs + 1) >> 9))) - 1;\n      if (tl == 0) {\n        if (nfast > 0) tma(su32(&fullb[0]), su32(ring), W13 + (long)e0f * eb13 + (long)(Gs & 511) * 35968, 35968);\n        if (nfast > 1) tma(su32(&fullb[1]), su32(ring + 35968), W13 + (long)e1f * eb13 + (long)((Gs + 1) & 511) * 35968, 35968);\n      }\n    }\n  }\n  int ep_ = 0;\n  if (th == 0) ep_ = *(volatile int*)gctl;\n  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n#pragma unroll\n      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;\n    }\n  }\n  if (th == 0 && !st0) {\n#pragma unroll\n    for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n  }\n  __syncthreads();\n  if (th == S * 32 && !st0) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n      int pn_, np_;\n      if (n <= 64) {\n        unsigned bits_ = 0;\n#pragma unroll\n        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];\n        const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n        pn_ = __popc(pm_ & ((2u << tl) - 1u)); np_ = __popc(pm_);\n      } else {\n        fcnt[tl] = 0;\n        __syncwarp();\n#pragma unroll\n        for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);\n        __syncwarp();\n        const int c_ = fcnt[tl], npc_ = (c_ + 7) >> 3;\n        pn_ = npc_;\n#pragma unroll\n        for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, pn_, d); if (tl >= d) pn_ += b_; }\n        np_ = __shfl_sync(0xffffffffu, pn_, 31);\n      }\n      const long TC_ = 2048L * np_;\n      const int lo_ = (int)((long)blockIdx.x * TC_ / 128), hi_ = (int)((long)(blockIdx.x + 1) * TC_ / 128);\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      for (int u2 = 0; u2 < nfast; ++u2) {\n        const int G = Gs + u2, p_ = G >> 9, b_ = G & 511;\n        const unsigned m_ = __ballot_sync(0xffffffffu, pn_ > p_);\n        const int e_ = __ffs(m_) - 1;\n        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 35968), W13 + (long)e_ * eb13 + (long)b_ * 35968, 35968);\n      }\n    }\n  }\n  mbar_wait(su32(tabb), 0);\n  if (th == 0) epS = ep_;\n  int* pass = tab + 1;\n  int* list = tab + 193;\n{\n  const int MW = (n / 8 + 31) >> 5;\n  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    bool l = (unsigned)e < 32u;\n    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }\n  }\n  __syncthreads();\n  if (th < 32) {\n    int p = 0;\n    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }\n    cnt[th] = p;\n  }\n  __syncthreads();\n  if (th < 32) {\n    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);\n    const int wf = NTM == 1 ? 4 : 5;\n    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 4 : 5) : 0;\n    int ps = c, pn = npc, cs = own;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) {\n      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);\n      if (th >= d) { ps += a_; pn += b_; cs += e_; }\n    }\n    const int cs_in = cs;\n    ps -= c; pn -= npc; cs -= own;\n    off[th] = ps;\n    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {\n      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;\n      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];\n    }\n    if (th == 31) tab[0] = pn + npc;\n    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);\n    if (th == 0) dl[0] = T_;\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const int lo_ = (int)((long)blockIdx.x * ((long)T_ << (9 - f)) / 128);\n      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);\n      const int e = m ? __ffs(m) - 1 : 31;\n      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);\n      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;\n      if (ql > n_e - 1) ql = n_e - 1;\n      if (ql < 0) ql = 0;\n      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }\n    }\n  }\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    if ((unsigned)e < 32u) {\n      int t = i >> 3, w = e * MW + (t >> 5);\n      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;\n    }\n  }\n  __syncthreads();\n  }\n  const int np = tab[0], G = gridDim.x;\n  const int P = epS & 1;\n  ssg += P * 256;\n  {\n    float* sso = ssg + (1 - 2 * P) * 256;\n    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;\n  }\n  int j = 0;\n  for (int ph = 0; ph < 2; ++ph) {\n    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;\n    const char* W = ph ? W2 : W13;\n    const long eb = ph ? eb2 : eb13;\n    const char* in = ph ? a : x;\n    char* out = ph ? y : (char*)a;\n    const int div = ph ? 0 : 3;\n    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];\n    const int c = blockIdx.x, lo = (int)((long)c * TC / 128), hi = (int)((long)(c + 1) * TC / 128);\n    if (u < S) {\n      int C = C0;\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }\n      }\n    } else if (u == S) {\n      if (tl == 0) {\n        int C = C0;\n        for (int p = p0; p < np && C < hi; ++p) {\n          int e = pass[3 * p];\n          const char* we = W + (long)e * eb;\n          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 4; if (j >= 4) mbar_wait(su32(&helpb[s]), ((j - 4) / 4) & 1); tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968); } } } (C) = C1; }\n        }\n      }\n    } else {\n      int C = C0;\n      if (ph) mbar_wait(su32(nwb), 0);\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        int nt = (cnt_ + 7) >> 3;\n        const float gsf = gsp[2 * p + ph];\n       \n#pragma unroll\n#pragma unroll\n { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { float ns[2][2] = {}; for (; b < bend; ++b, ++j) { int s = j % 4; mbar_wait(su32(&doneb[s]), (j / 4) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf); __syncwarp(); if (tl == 0) mbar_arrive(su32(&helpb[s])); } if (ph) { for (int nn = 0; nn < 2; ++nn) { if (nn >= nt) break; float p0 = ns[nn][0], p1 = ns[nn][1]; for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); } const int i0 = first + nn * 8 + (tl & 3) * 2; if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + list[i0], p0); if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + list[i0 + 1], p1); } } } } (C) = C1; }\n      }\n    }\n  }\n  if (u == S + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }\n  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {\n    float ssv[8]; float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (lv[s]) {\n        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);\n        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;\n  };\n  const bool fin_ok = th < 256;\n  int it = blockIdx.x;\n  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;\n  bool lv[8]; float wv[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n  if (th == 0) {\n    int v_;\n    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);\n  }\n  __syncthreads();\n  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }\n  if (th >= 256 && np > 0) {\n    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];\n    uint4* ao = (uint4*)a;\n    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);\n  for (it += G; fin_ok && it < M * 4; it += G) {\n    tk = it >> 2; col = (it & 3) * 1024 + th * 4;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n    fin(tk, col, lv, wv);\n  }\n}\ntemplate <int NTM>\n__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {\n  __shared__ __align__(64) char ring[4 * 35968];\n  __shared__ __align__(16) float red[4 * 8 * 8 * 32];\n  __shared__ uint64_t fullb[4], doneb[4], helpb[4], tabb[1], gateb[1], nwb[1];\n  __shared__ int fcnt[32];\n  __shared__ __align__(128) float nw[4096];\n  __shared__ __align__(16) int tab[193 + 256];\n  __shared__ __align__(16) int ids[256];\n  __shared__ float gsp[2 * 64];\n  __shared__ __align__(16) int cnt[32];\n  __shared__ __align__(16) int off[32];\n  __shared__ uint32_t mask[32];\n  __shared__ int pre[32];\n  __shared__ int dl[5];\n  all_body<8, NTM>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);\n}\nvoid run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {\n  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));\n  const int M = (int)out.size(0);\n  w4all<1><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n}\n'}

_mods = {}


_SMALL_SOURCES = {(False, False): '\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <ATen/cuda/CUDAContext.h>\n__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n"\n               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));\n}\n\n__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }\ntemplate <int SEL>\n__device__ __forceinline__ uint32_t prmt(uint32_t a) {\n  uint32_t r; asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r;\n}\n__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }\n__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\n__device__ __forceinline__ void decode(uint32_t w, uint32_t sa, uint32_t sb, uint32_t* a) {\n  const uint32_t M = 0x81C081C0;\n  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;\n  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);\n  a[0] = as32(__hmul2(as2(r0), as2(sa)));\n  a[1] = as32(__hmul2(as2(r1), as2(sb)));\n  a[2] = as32(__hmul2(as2(r2), as2(sa)));\n  a[3] = as32(__hmul2(as2(r3), as2(sb)));\n}\n\n__device__ __forceinline__ uint32_t scale2(uint32_t b) {\n  return b * 0x10u + 0x5C005C00u;\n}\n__device__ __forceinline__ void ldx(uint4& v, const void* p) {\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n}\nstruct GS { float v[64]; };\n__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }\n__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {\n  asm volatile("{\\n.reg .pred P1;\\nBARRIER_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra BARRIER_WAIT;\\nDONE:\\n}\\n" ::"r"(b), "r"(par) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }\n__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");\n  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");\n}\ntemplate <int NT, int S>\n__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,\n                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;\n  int end = first + cnt;\n  const int WW = 64 / S, w0 = u * WW;\n  uint4 xv[NT][2 * WW];\n  for (;;) {\n    uint32_t bad_ = 0;\n#pragma unroll\n    for (int n = 0; n < NT; ++n) {\n      int idx = first + n * 8 + r;\n      if (idx < end) {\n        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;\n        if (div == 0) {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }\n#pragma unroll\n          for (int i = 0; i < 2 * WW; ++i) {\n            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};\n#pragma unroll\n            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }\n        }\n      } else {\n#pragma unroll\n        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;\n    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;\n    __nanosleep(100);\n  }\n  for (; b < bend; ++b, ++j) {\n    int s = j % 3;\n    mbar_wait(su32(&fullb[s]), (j / 3) & 1);\n    const char* wg = ring + s * 36864 + (w0 >> 3) * 4608 + t * 16;\n    const char* wl = wg + (w0 & 7) * 512;\n    uint4 qs = *(const uint4*)(wg + 4096);\n    uint32_t sw[4] = {qs.x, qs.y, qs.z, qs.w};\n    if (S == 16 && (u & 1)) { sw[0] = qs.z; sw[1] = qs.w; }\n    float acc[NT][4];\n#pragma unroll\n    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n    float ch_[2][4] = {};\n#pragma unroll\n    for (int wi = 0; wi < WW; ++wi) {\n      uint4 q = *(const uint4*)(wl + wi * 512);\n      uint32_t sv = sw[wi >> 1];\n      uint32_t sa = scale2((wi & 1) ? prmt<0x4242>(sv) : prmt<0x4040>(sv));\n      uint32_t sb = scale2((wi & 1) ? prmt<0x4343>(sv) : prmt<0x4141>(sv));\n      uint32_t wd[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        uint32_t a[4];\n        decode(wd[k], sa, sb, a);\n#pragma unroll\n        for (int n = 0; n < NT; ++n) {\n          const uint4& v = xv[n][2 * wi + (k >> 1)];\n          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;\n          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);\n        }\n      }\n    }\n    if (NT == 1) {\n#pragma unroll\n      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];\n    }\n    float4* rs = (float4*)(red + s * (S * 8 * 32));\n#pragma unroll\n    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);\n    __syncwarp();\n    if (t == 0) mbar_arrive(su32(&doneb[s]));\n  }\n}\n__device__ __forceinline__ float silu_(float s) {\n  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));\n  return s * r;\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  const int end = first + cnt, ra = b * 8 + r;\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    const int i0 = first + n * 8 + c2 * 2;\n    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;\n    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n  }\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, float (&ns)[2][2]) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  int end = first + cnt;\n  const int row = b * 16 + r;\n  const float f0 = nw[row], f1 = nw[row + 8];\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;\n    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];\n    const int i0 = first + n * 8 + c2 * 2;\n    if (i0 < end) {\n      const int q = list[i0];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[0]; o[row + 8] = c[2];\n      ns[n][0] += p0;\n    }\n    if (i0 + 1 < end) {\n      const int q = list[i0 + 1];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[1]; o[row + 8] = c[3];\n      ns[n][1] += p1;\n    }\n  }\n}\ntemplate <int S, int NTM, bool SMALL, bool ONE>\n__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,\n                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {\n  if constexpr (ONE) { n = 8; M = 1; }\n  const int th = threadIdx.x, u = th >> 5, tl = th & 31;\n  __shared__ int epS;\n  int* const gctl = (int*)sb;\n  int ev[8]; int nfast = 0;\n  const bool st0 = SMALL || (NTM == 1 && n <= 64);\n  if constexpr (NTM == 1) {\n    if (st0 && u == S) {\n      const int e0_ = tl < n ? __ldg(gids + tl) : -1, e1_ = tl + 32 < n ? __ldg(gids + tl + 32) : -1;\n      if (tl == 0) {\n#pragma unroll\n        for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n        mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n        if constexpr (!ONE) tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384);\n      }\n      __syncwarp();\n      unsigned bits_ = 0;\n      if ((unsigned)e0_ < 32u) bits_ |= 1u << e0_;\n      if ((unsigned)e1_ < 32u) bits_ |= 1u << e1_;\n      const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n      const int np_ = __popc(pm_);\n      const int TC_ = 2048 * np_, lo_ = (int)blockIdx.x * TC_ / 128, hi_ = ((int)blockIdx.x + 1) * TC_ / 128;\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      const int pn_ = __popc(pm_ & ((2u << tl) - 1u));\n      const int e0f = __ffs(__ballot_sync(0xffffffffu, pn_ > (Gs >> 9))) - 1, e1f = __ffs(__ballot_sync(0xffffffffu, pn_ > ((Gs + 1) >> 9))) - 1;\n      if (tl == 0) {\n        if (nfast > 0) tma(su32(&fullb[0]), su32(ring), W13 + (long)(ONE ? __ffs(pm_)-1 : e0f) * eb13 + (long)(ONE ? (int)blockIdx.x*4 : (Gs & 511)) * 36864, 36864);\n        if (nfast > 1) tma(su32(&fullb[1]), su32(ring + 36864), W13 + (long)e1f * eb13 + (long)((Gs + 1) & 511) * 36864, 36864);\n      }\n      if constexpr (ONE) {\n        if (tl < 8) ids[tl] = e0_;\n        if ((unsigned)e0_ < 32u) {\n          const int rk = __popc(pm_ & ((1u << e0_) - 1));\n          int* pp = tab+1;\n          pp[3*rk]=e0_; pp[3*rk+1]=rk; pp[3*rk+2]=1;\n          tab[97+rk]=tl; gsp[2*rk]=gs.v[e0_]; gsp[2*rk+1]=gs.v[32+e0_];\n        }\n        if (tl == 0) {\n          tab[0]=np_; dl[0]=np_*4;\n#pragma unroll\n          for (int f=0;f<2;++f) {\n            const int lo=(int)((long)blockIdx.x*((long)(np_*4)<<(9-f))/128);\n            int p=lo/(4<<(9-f));\n            if (p>np_-1) p=np_-1;\n            if (p<0) p=0;\n            dl[2*f+1]=p; dl[2*f+2]=p*(4<<(9-f));\n          }\n        }\n      }\n    }\n  }\n  int ep_ = 0;\n  if (th == 0) ep_ = *(volatile int*)gctl;\n  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n#pragma unroll\n      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;\n    }\n  }\n  if (th == 0 && !st0) {\n#pragma unroll\n    for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n  }\n  __syncthreads();\n  if (th == S * 32 && !st0) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n      int pn_, np_;\n      if (n <= 64) {\n        unsigned bits_ = 0;\n#pragma unroll\n        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];\n        const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n        pn_ = __popc(pm_ & ((2u << tl) - 1u)); np_ = __popc(pm_);\n      } else {\n        fcnt[tl] = 0;\n        __syncwarp();\n#pragma unroll\n        for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);\n        __syncwarp();\n        const int c_ = fcnt[tl], npc_ = (c_ + 7) >> 3;\n        pn_ = npc_;\n#pragma unroll\n        for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, pn_, d); if (tl >= d) pn_ += b_; }\n        np_ = __shfl_sync(0xffffffffu, pn_, 31);\n      }\n      const long TC_ = 2048L * np_;\n      const int lo_ = (int)((long)blockIdx.x * TC_ / 128), hi_ = (int)((long)(blockIdx.x + 1) * TC_ / 128);\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      for (int u2 = 0; u2 < nfast; ++u2) {\n        const int G = Gs + u2, p_ = G >> 9, b_ = G & 511;\n        const unsigned m_ = __ballot_sync(0xffffffffu, pn_ > p_);\n        const int e_ = __ffs(m_) - 1;\n        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 36864), W13 + (long)e_ * eb13 + (long)b_ * 36864, 36864);\n      }\n    }\n  }\n  if constexpr (!ONE) mbar_wait(su32(tabb), 0);\n  if (th == 0) epS = ep_;\n  int* pass = tab + 1;\n  int* list = tab + (SMALL ? 97 : 901);\n  if constexpr (ONE) __syncthreads();\n  if constexpr (!ONE) {\n{\n  const int MW = SMALL ? 1 : ((n / 8 + 31) >> 5);\n  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    bool l = (unsigned)e < 32u;\n    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }\n  }\n  __syncthreads();\n  if (th < 32) {\n    int p = 0;\n    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }\n    cnt[th] = p;\n  }\n  __syncthreads();\n  if (th < 32) {\n    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);\n    const int wf = NTM == 1 ? 4 : 5;\n    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 4 : 5) : 0;\n    int ps = c, pn = npc, cs = own;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) {\n      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);\n      if (th >= d) { ps += a_; pn += b_; cs += e_; }\n    }\n    const int cs_in = cs;\n    ps -= c; pn -= npc; cs -= own;\n    off[th] = ps;\n    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {\n      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;\n      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];\n    }\n    if (th == 31) tab[0] = pn + npc;\n    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);\n    if (th == 0) dl[0] = T_;\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const int lo_ = (int)((long)blockIdx.x * ((long)T_ << (9 - f)) / 128);\n      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);\n      const int e = m ? __ffs(m) - 1 : 31;\n      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);\n      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;\n      if (ql > n_e - 1) ql = n_e - 1;\n      if (ql < 0) ql = 0;\n      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }\n    }\n  }\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    if ((unsigned)e < 32u) {\n      int t = i >> 3, w = e * MW + (t >> 5);\n      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;\n    }\n  }\n  __syncthreads();\n  }\n  }\n  const int np = tab[0], G = gridDim.x;\n  const int P = epS & 1;\n  ssg += P * 256;\n  {\n    float* sso = ssg + (1 - 2 * P) * 256;\n    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;\n  }\n  int j = 0;\n  for (int ph = 0; ph < 2; ++ph) {\n    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;\n    const char* W = ph ? W2 : W13;\n    const long eb = ph ? eb2 : eb13;\n    const char* in = ph ? a : x;\n    char* out = ph ? y : (char*)a;\n    const int div = ph ? 0 : 3;\n    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];\n    const int c = blockIdx.x, lo = (int)((long)c * TC / 128), hi = (int)((long)(c + 1) * TC / 128);\n    if (u < S) {\n      int C = C0;\n      const bool merged_a = ONE && !ph;\n      for (int p = ONE ? 0 : p0; p < (merged_a ? (np>0 ? 1 : 0) : np) && (ONE || C < hi); ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { if (cnt_ <= 8) pass_c<1, S>(merged_a ? b+np*(bend-b) : bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }\n      }\n    } else if (u == S) {\n      if (tl == 0) {\n        int C = C0;\n        for (int p = ONE ? 0 : p0; p < np && (ONE || C < hi); ++p) {\n          int e = pass[3 * p];\n          const char* we = W + (long)e * eb;\n          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 3; if (j >= 3) mbar_wait(su32(&helpb[s]), ((j - 3) / 3) & 1); tma(su32(&fullb[s]), su32(ring + s * 36864), we + (long)b * 36864, 36864); } } } (C) = C1; }\n        }\n      }\n    } else {\n      int C = C0;\n      if (ph) mbar_wait(su32(nwb), 0);\n      for (int p = ONE ? 0 : p0; p < np && (ONE || C < hi); ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        int nt = (cnt_ + 7) >> 3;\n        const float gsf = gsp[2 * p + ph];\n       \n#pragma unroll\n#pragma unroll\n { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { float ns[2][2] = {}; for (; b < bend; ++b, ++j) { int s = j % 3; mbar_wait(su32(&doneb[s]), (j / 3) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf); __syncwarp(); if (tl == 0) mbar_arrive(su32(&helpb[s])); } if (ph) { for (int nn = 0; nn < 2; ++nn) { if (nn >= nt) break; float p0 = ns[nn][0], p1 = ns[nn][1]; for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); } const int i0 = first + nn * 8 + (tl & 3) * 2; if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + list[i0], p0); if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + list[i0 + 1], p1); } } } } (C) = C1; }\n      }\n    }\n  }\n  if (u == S + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }\n  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {\n    float ssv[8]; float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (lv[s]) {\n        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);\n        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;\n  };\n  const bool fin_ok = th < 256;\n  int it = blockIdx.x;\n  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;\n  bool lv[8]; float wv[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n  if (th == 0) {\n    int v_;\n    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);\n  }\n  __syncthreads();\n  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }\n  if (th >= 256 && np > 0) {\n    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];\n    uint4* ao = (uint4*)a;\n    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);\n  for (it += G; fin_ok && it < M * 4; it += G) {\n    tk = it >> 2; col = (it & 3) * 1024 + th * 4;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n    fin(tk, col, lv, wv);\n  }\n}\ntemplate <int NTM, bool SMALL = false, bool ONE = false>\n__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {\n  __shared__ __align__(64) char ring[3 * 36864];\n  __shared__ __align__(16) float red[3 * 8 * 8 * 32];\n  __shared__ uint64_t fullb[3], doneb[3], helpb[3], tabb[1], gateb[1], nwb[1];\n  __shared__ int fcnt[32];\n  __shared__ __align__(128) float nw[4096];\n  __shared__ __align__(16) int tab[SMALL ? 161 : (901 + 4096)];\n  __shared__ __align__(16) int ids[SMALL ? 64 : 4096];\n  __shared__ float gsp[SMALL ? 64 : 2 * 300];\n  __shared__ __align__(16) int cnt[32];\n  __shared__ __align__(16) int off[32];\n  __shared__ uint32_t mask[SMALL ? 32 : 32 * 16];\n  __shared__ int pre[SMALL ? 32 : 32 * 16];\n  __shared__ int dl[5];\n  all_body<8, NTM, SMALL, ONE>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);\n}\nvoid run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {\n  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));\n  const int M = (int)out.size(0);\n  if (M == 1) w4all<1, true, true><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n  else w4all<1><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n}\n', (True, False): '\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <ATen/cuda/CUDAContext.h>\n__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n"\n               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));\n}\n\n__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }\n\n__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }\n__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\n\n__device__ __forceinline__ void decode2(uint32_t w, uint32_t T, uint32_t* a) {\n  const uint32_t M = 0x81C081C0;\n  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;\n  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);\n  const nv_bfloat162 t2 = as2(T), sa = __low2bfloat162(t2), sb = __high2bfloat162(t2);\n  a[0] = as32(__hmul2(as2(r0), sa));\n  a[1] = as32(__hmul2(as2(r1), sb));\n  a[2] = as32(__hmul2(as2(r2), sa));\n  a[3] = as32(__hmul2(as2(r3), sb));\n}\n\n__device__ __forceinline__ void ldx(uint4& v, const void* p) {\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n}\nstruct GS { float v[64]; };\n__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }\n__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {\n  asm volatile("{\\n.reg .pred P1;\\nBARRIER_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra BARRIER_WAIT;\\nDONE:\\n}\\n" ::"r"(b), "r"(par) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }\n__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");\n  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");\n}\ntemplate <int NT, int S>\n__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,\n                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;\n  int end = first + cnt;\n  const int WW = 64 / S, w0 = u * WW;\n  uint4 xv[NT][2 * WW];\n  for (;;) {\n    uint32_t bad_ = 0;\n#pragma unroll\n    for (int n = 0; n < NT; ++n) {\n      int idx = first + n * 8 + r;\n      if (idx < end) {\n        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;\n        if (div == 0) {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }\n#pragma unroll\n          for (int i = 0; i < 2 * WW; ++i) {\n            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};\n#pragma unroll\n            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }\n        }\n      } else {\n#pragma unroll\n        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;\n    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;\n    __nanosleep(100);\n  }\n  for (; b < bend; ++b, ++j) {\n    int s = j % 3;\n    mbar_wait(su32(&fullb[s]), (j / 3) & 1);\n    static_assert(S == 8, "the paired 5-bit scale layout is for 8 consumer warps");\n    const char* ub = ring + s * 35968;\n    const char* wg = ub + u * 4480 + t * 16;\n    const char* wl = wg;\n    const uint32_t* sp = (const uint32_t*)(ub + u * 4480 + 4096) + 3 * t;\n    const uint32_t sq[3] = {sp[0], sp[1], sp[2]};\n    const uint32_t Kc = *(const uint32_t*)(ub + 35840 + u * 4);\n    float acc[NT][4];\n#pragma unroll\n    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n    float ch_[2][4] = {};\n#pragma unroll\n    for (int wi = 0; wi < WW; ++wi) {\n      uint4 q = *(const uint4*)(wl + wi * 512);\n      const uint32_t T = (((wi % 3) ? (sq[wi / 3] >> (5 * (wi % 3))) : sq[wi / 3]) & 0x001F001Fu) * 16u + Kc;\n      uint32_t wd[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        uint32_t a[4];\n        decode2(wd[k], T, a);\n#pragma unroll\n        for (int n = 0; n < NT; ++n) {\n          const uint4& v = xv[n][2 * wi + (k >> 1)];\n          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;\n          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);\n        }\n      }\n    }\n    if (NT == 1) {\n#pragma unroll\n      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];\n    }\n    float4* rs = (float4*)(red + s * (S * 8 * 32));\n#pragma unroll\n    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);\n    __syncwarp();\n    if (t == 0) mbar_arrive(su32(&doneb[s]));\n  }\n}\n__device__ __forceinline__ float silu_(float s) {\n  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));\n  return s * r;\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  const int end = first + cnt, ra = b * 8 + r;\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    const int i0 = first + n * 8 + c2 * 2;\n    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;\n    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n  }\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, float (&ns)[2][2]) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  int end = first + cnt;\n  const int row = b * 16 + r;\n  const float f0 = nw[row], f1 = nw[row + 8];\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;\n    }\n    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;\n    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];\n    const int i0 = first + n * 8 + c2 * 2;\n    if (i0 < end) {\n      const int q = list[i0];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[0]; o[row + 8] = c[2];\n      ns[n][0] += p0;\n    }\n    if (i0 + 1 < end) {\n      const int q = list[i0 + 1];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[1]; o[row + 8] = c[3];\n      ns[n][1] += p1;\n    }\n  }\n}\ntemplate <int S, int NTM, bool SMALL, bool ONE>\n__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,\n                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {\n  if constexpr (ONE) { n = 8; M = 1; }\n  const int th = threadIdx.x, u = th >> 5, tl = th & 31;\n  __shared__ int epS;\n  int* const gctl = (int*)sb;\n  int ev[8]; int nfast = 0;\n  const bool st0 = SMALL || (NTM == 1 && n <= 64);\n  if constexpr (NTM == 1) {\n    if (st0 && u == S) {\n      const int e0_ = tl < n ? __ldg(gids + tl) : -1, e1_ = tl + 32 < n ? __ldg(gids + tl + 32) : -1;\n      if (tl == 0) {\n#pragma unroll\n        for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n        mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n        if constexpr (!ONE) tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384);\n      }\n      __syncwarp();\n      unsigned bits_ = 0;\n      if ((unsigned)e0_ < 32u) bits_ |= 1u << e0_;\n      if ((unsigned)e1_ < 32u) bits_ |= 1u << e1_;\n      const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n      const int np_ = __popc(pm_);\n      const int TC_ = 2048 * np_, lo_ = (int)blockIdx.x * TC_ / 128, hi_ = ((int)blockIdx.x + 1) * TC_ / 128;\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      const int pn_ = __popc(pm_ & ((2u << tl) - 1u));\n      const int e0f = __ffs(__ballot_sync(0xffffffffu, pn_ > (Gs >> 9))) - 1, e1f = __ffs(__ballot_sync(0xffffffffu, pn_ > ((Gs + 1) >> 9))) - 1;\n      if (tl == 0) {\n        if (nfast > 0) tma(su32(&fullb[0]), su32(ring), W13 + (long)(ONE ? __ffs(pm_)-1 : e0f) * eb13 + (long)(ONE ? (int)blockIdx.x*4 : (Gs & 511)) * 35968, 35968);\n        if (nfast > 1) tma(su32(&fullb[1]), su32(ring + 35968), W13 + (long)e1f * eb13 + (long)((Gs + 1) & 511) * 35968, 35968);\n      }\n      if constexpr (ONE) {\n        if (tl < 8) ids[tl] = e0_;\n        if ((unsigned)e0_ < 32u) {\n          const int rk = __popc(pm_ & ((1u << e0_) - 1));\n          int* pp = tab+1;\n          pp[3*rk]=e0_; pp[3*rk+1]=rk; pp[3*rk+2]=1;\n          tab[97+rk]=tl; gsp[2*rk]=gs.v[e0_]; gsp[2*rk+1]=gs.v[32+e0_];\n        }\n        if (tl == 0) {\n          tab[0]=np_; dl[0]=np_*4;\n#pragma unroll\n          for (int f=0;f<2;++f) {\n            const int lo=(int)((long)blockIdx.x*((long)(np_*4)<<(9-f))/128);\n            int p=lo/(4<<(9-f));\n            if (p>np_-1) p=np_-1;\n            if (p<0) p=0;\n            dl[2*f+1]=p; dl[2*f+2]=p*(4<<(9-f));\n          }\n        }\n      }\n    }\n  }\n  int ep_ = 0;\n  if (th == 0) ep_ = *(volatile int*)gctl;\n  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n#pragma unroll\n      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;\n    }\n  }\n  if (th == 0 && !st0) {\n#pragma unroll\n    for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n  }\n  __syncthreads();\n  if (th == S * 32 && !st0) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }\n  if constexpr (NTM == 1) {\n    if (u == S && !st0) {\n      int pn_, np_;\n      if (n <= 64) {\n        unsigned bits_ = 0;\n#pragma unroll\n        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];\n        const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);\n        pn_ = __popc(pm_ & ((2u << tl) - 1u)); np_ = __popc(pm_);\n      } else {\n        fcnt[tl] = 0;\n        __syncwarp();\n#pragma unroll\n        for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);\n        __syncwarp();\n        const int c_ = fcnt[tl], npc_ = (c_ + 7) >> 3;\n        pn_ = npc_;\n#pragma unroll\n        for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, pn_, d); if (tl >= d) pn_ += b_; }\n        np_ = __shfl_sync(0xffffffffu, pn_, 31);\n      }\n      const long TC_ = 2048L * np_;\n      const int lo_ = (int)((long)blockIdx.x * TC_ / 128), hi_ = (int)((long)(blockIdx.x + 1) * TC_ / 128);\n      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;\n      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;\n      for (int u2 = 0; u2 < nfast; ++u2) {\n        const int G = Gs + u2, p_ = G >> 9, b_ = G & 511;\n        const unsigned m_ = __ballot_sync(0xffffffffu, pn_ > p_);\n        const int e_ = __ffs(m_) - 1;\n        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 35968), W13 + (long)e_ * eb13 + (long)b_ * 35968, 35968);\n      }\n    }\n  }\n  if constexpr (!ONE) mbar_wait(su32(tabb), 0);\n  if (th == 0) epS = ep_;\n  int* pass = tab + 1;\n  int* list = tab + (SMALL ? 97 : 901);\n  if constexpr (ONE) __syncthreads();\n  if constexpr (!ONE) {\n{\n  const int MW = SMALL ? 1 : ((n / 8 + 31) >> 5);\n  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    bool l = (unsigned)e < 32u;\n    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }\n  }\n  __syncthreads();\n  if (th < 32) {\n    int p = 0;\n    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }\n    cnt[th] = p;\n  }\n  __syncthreads();\n  if (th < 32) {\n    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);\n    const int wf = NTM == 1 ? 4 : 5;\n    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 4 : 5) : 0;\n    int ps = c, pn = npc, cs = own;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) {\n      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);\n      if (th >= d) { ps += a_; pn += b_; cs += e_; }\n    }\n    const int cs_in = cs;\n    ps -= c; pn -= npc; cs -= own;\n    off[th] = ps;\n    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {\n      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;\n      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];\n    }\n    if (th == 31) tab[0] = pn + npc;\n    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);\n    if (th == 0) dl[0] = T_;\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const int lo_ = (int)((long)blockIdx.x * ((long)T_ << (9 - f)) / 128);\n      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);\n      const int e = m ? __ffs(m) - 1 : 31;\n      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);\n      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;\n      if (ql > n_e - 1) ql = n_e - 1;\n      if (ql < 0) ql = 0;\n      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }\n    }\n  }\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    if ((unsigned)e < 32u) {\n      int t = i >> 3, w = e * MW + (t >> 5);\n      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;\n    }\n  }\n  __syncthreads();\n  }\n  }\n  const int np = tab[0], G = gridDim.x;\n  const int P = epS & 1;\n  ssg += P * 256;\n  {\n    float* sso = ssg + (1 - 2 * P) * 256;\n    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;\n  }\n  int j = 0;\n  for (int ph = 0; ph < 2; ++ph) {\n    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;\n    const char* W = ph ? W2 : W13;\n    const long eb = ph ? eb2 : eb13;\n    const char* in = ph ? a : x;\n    char* out = ph ? y : (char*)a;\n    const int div = ph ? 0 : 3;\n    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];\n    const int c = blockIdx.x, lo = (int)((long)c * TC / 128), hi = (int)((long)(c + 1) * TC / 128);\n    if (u < S) {\n      int C = C0;\n      const bool merged_a = ONE && !ph;\n      for (int p = ONE ? 0 : p0; p < (merged_a ? (np>0 ? 1 : 0) : np) && (ONE || C < hi); ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { if (cnt_ <= 8) pass_c<1, S>(merged_a ? b+np*(bend-b) : bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }\n      }\n    } else if (u == S) {\n      if (tl == 0) {\n        int C = C0;\n        for (int p = ONE ? 0 : p0; p < np && (ONE || C < hi); ++p) {\n          int e = pass[3 * p];\n          const char* we = W + (long)e * eb;\n          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 3; if (j >= 3) mbar_wait(su32(&helpb[s]), ((j - 3) / 3) & 1); tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968); } } } (C) = C1; }\n        }\n      }\n    } else {\n      int C = C0;\n      if (ph) mbar_wait(su32(nwb), 0);\n      for (int p = ONE ? 0 : p0; p < np && (ONE || C < hi); ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        int nt = (cnt_ + 7) >> 3;\n        const float gsf = gsp[2 * p + ph];\n       \n#pragma unroll\n#pragma unroll\n { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); if constexpr (ONE) { b = ((int)blockIdx.x << lgrb) / 128; bend = (((int)blockIdx.x+1) << lgrb) / 128; } if (ONE || a_ < z_) { { float ns[2][2] = {}; for (; b < bend; ++b, ++j) { int s = j % 3; mbar_wait(su32(&doneb[s]), (j / 3) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf); __syncwarp(); if (tl == 0) mbar_arrive(su32(&helpb[s])); } if (ph) { for (int nn = 0; nn < 2; ++nn) { if (nn >= nt) break; float p0 = ns[nn][0], p1 = ns[nn][1]; for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); } const int i0 = first + nn * 8 + (tl & 3) * 2; if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + list[i0], p0); if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + list[i0 + 1], p1); } } } } (C) = C1; }\n      }\n    }\n  }\n  if (u == S + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }\n  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {\n    float ssv[8]; float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (lv[s]) {\n        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);\n        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;\n  };\n  const bool fin_ok = th < 256;\n  int it = blockIdx.x;\n  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;\n  bool lv[8]; float wv[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n  if (th == 0) {\n    int v_;\n    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);\n  }\n  __syncthreads();\n  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }\n  if (th >= 256 && np > 0) {\n    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];\n    uint4* ao = (uint4*)a;\n    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);\n  for (it += G; fin_ok && it < M * 4; it += G) {\n    tk = it >> 2; col = (it & 3) * 1024 + th * 4;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n    fin(tk, col, lv, wv);\n  }\n}\ntemplate <int NTM, bool SMALL = false, bool ONE = false>\n__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {\n  __shared__ __align__(64) char ring[3 * 35968];\n  __shared__ __align__(16) float red[3 * 8 * 8 * 32];\n  __shared__ uint64_t fullb[3], doneb[3], helpb[3], tabb[1], gateb[1], nwb[1];\n  __shared__ int fcnt[32];\n  __shared__ __align__(128) float nw[4096];\n  __shared__ __align__(16) int tab[SMALL ? 161 : (901 + 4096)];\n  __shared__ __align__(16) int ids[SMALL ? 64 : 4096];\n  __shared__ float gsp[SMALL ? 64 : 2 * 300];\n  __shared__ __align__(16) int cnt[32];\n  __shared__ __align__(16) int off[32];\n  __shared__ uint32_t mask[SMALL ? 32 : 32 * 16];\n  __shared__ int pre[SMALL ? 32 : 32 * 16];\n  __shared__ int dl[5];\n  all_body<8, NTM, SMALL, ONE>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);\n}\nvoid run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {\n  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));\n  const int M = (int)out.size(0);\n  if (M == 1) w4all<1, true, true><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n  else w4all<1><<<128, (8 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n}\n', (False, True): '\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <ATen/cuda/CUDAContext.h>\n__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n"\n               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));\n}\n\n__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }\ntemplate <int SEL>\n__device__ __forceinline__ uint32_t prmt(uint32_t a) {\n  uint32_t r; asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r;\n}\n__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }\n__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\n__device__ __forceinline__ void decode(uint32_t w, uint32_t sa, uint32_t sb, uint32_t* a) {\n  const uint32_t M = 0x81C081C0;\n  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;\n  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);\n  a[0] = as32(__hmul2(as2(r0), as2(sa)));\n  a[1] = as32(__hmul2(as2(r1), as2(sb)));\n  a[2] = as32(__hmul2(as2(r2), as2(sa)));\n  a[3] = as32(__hmul2(as2(r3), as2(sb)));\n}\n\n__device__ __forceinline__ uint32_t scale2(uint32_t b) {\n  return b * 0x10u + 0x5C005C00u;\n}\n__device__ __forceinline__ void ldx(uint4& v, const void* p) {\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n}\nstruct GS { float v[64]; };\n__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }\n__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {\n  asm volatile("{\\n.reg .pred P1;\\nBARRIER_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra BARRIER_WAIT;\\nDONE:\\n}\\n" ::"r"(b), "r"(par) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }\n__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");\n  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");\n}\ntemplate <int NT, int S>\n__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,\n                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = (threadIdx.x >> 5) % S, g = (threadIdx.x >> 5) / S;\n  int end = first + cnt;\n  const int WW = 64 / S, w0 = u * WW;\n  uint4 xv[NT][2 * WW];\n  for (;;) {\n    uint32_t bad_ = 0;\n#pragma unroll\n    for (int n = 0; n < NT; ++n) {\n      int idx = first + n * 8 + r;\n      if (idx < end) {\n        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;\n        if (div == 0) {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }\n#pragma unroll\n          for (int i = 0; i < 2 * WW; ++i) {\n            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};\n#pragma unroll\n            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }\n        }\n      } else {\n#pragma unroll\n        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);\n      }\n    }\n    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;\n    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;\n    __nanosleep(100);\n  }\n  for (; b < bend; ++b, ++j) {\n    if (1 > 1 && (j % 1) != g) continue;\n    int s = j % 3;\n    mbar_wait(su32(&fullb[s]), (j / 3) & 1);\n    const char* wg = ring + s * 36864 + (w0 >> 3) * 4608 + t * 16;\n    const char* wl = wg + (w0 & 7) * 512;\n    uint4 qs = *(const uint4*)(wg + 4096);\n    uint32_t sw[4] = {qs.x, qs.y, qs.z, qs.w};\n    if (S == 16 && (u & 1)) { sw[0] = qs.z; sw[1] = qs.w; }\n    float acc[NT][4];\n#pragma unroll\n    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n    for (int wi = 0; wi < WW; ++wi) {\n      uint4 q = *(const uint4*)(wl + wi * 512);\n      uint32_t sv = sw[wi >> 1];\n      uint32_t sa = scale2((wi & 1) ? prmt<0x4242>(sv) : prmt<0x4040>(sv));\n      uint32_t sb = scale2((wi & 1) ? prmt<0x4343>(sv) : prmt<0x4141>(sv));\n      uint32_t wd[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        uint32_t a[4];\n        decode(wd[k], sa, sb, a);\n#pragma unroll\n        for (int n = 0; n < NT; ++n) {\n          const uint4& v = xv[n][2 * wi + (k >> 1)];\n          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;\n          mma(a, b0, b1, acc[n]);\n        }\n      }\n    }\n    float4* rs = (float4*)(red + s * (S * 8 * 32));\n#pragma unroll\n    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);\n    __syncwarp();\n    if (t == 0) mbar_arrive(su32(&doneb[s]));\n  }\n}\n__device__ __forceinline__ float silu_(float s) {\n  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));\n  return s * r;\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf, uint32_t release_bar) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  const int end = first + cnt, ra = b * 8 + r;\n  float all_c[2][4] = {};\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      all_c[n][0] += q.x; all_c[n][1] += q.y; all_c[n][2] += q.z; all_c[n][3] += q.w;\n    }\n  }\n  __syncwarp();\n  if (t == 0) mbar_arrive(release_bar);\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {all_c[n][0], all_c[n][1], all_c[n][2], all_c[n][3]};\n    const int i0 = first + n * 8 + c2 * 2;\n    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;\n    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }\n  }\n}\ntemplate <int S>\n__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, uint32_t release_bar) {\n  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;\n  int end = first + cnt;\n  const int row = b * 16 + r;\n  const float f0 = nw[row], f1 = nw[row + 8];\n  float all_c[2][4] = {};\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n#pragma unroll\n    for (int v = 0; v < S; ++v) {\n      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];\n      all_c[n][0] += q.x; all_c[n][1] += q.y; all_c[n][2] += q.z; all_c[n][3] += q.w;\n    }\n  }\n  __syncwarp();\n  if (t == 0) mbar_arrive(release_bar);\n#pragma unroll\n  for (int n = 0; n < 2; ++n) {\n    if (n >= NT) break;\n    float c[4] = {all_c[n][0], all_c[n][1], all_c[n][2], all_c[n][3]};\n    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;\n    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];\n#pragma unroll\n    for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); }\n    const int i0 = first + n * 8 + c2 * 2;\n    if (i0 < end) {\n      const int q = list[i0];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[0]; o[row + 8] = c[2];\n      if (r == 0) atomicAdd(ssg + q, p0);\n    }\n    if (i0 + 1 < end) {\n      const int q = list[i0 + 1];\n      float* o = y32 + (long)q * 4096;\n      o[row] = c[1]; o[row + 8] = c[3];\n      if (r == 0) atomicAdd(ssg + q, p1);\n    }\n  }\n}\ntemplate <int S, int NTM>\n__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,\n                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {\n  const int th = threadIdx.x, u = th >> 5, tl = th & 31;\n  __shared__ int epS;\n  int* const gctl = (int*)sb;\n  int ep_ = 0;\n  if (th == 0) ep_ = *(volatile int*)gctl;\n  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));\n  int ev[8]; int nfast = 0;\n  if (u == S * 1) {\n#pragma unroll\n    for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;\n  }\n  if (th == 0) {\n#pragma unroll\n    for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }\n    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);\n  }\n  __syncthreads();\n  if (th == S * 1 * 32) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }\n  if (u == S * 1) {\n    fcnt[tl] = 0;\n    __syncwarp();\n#pragma unroll\n    for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);\n    __syncwarp();\n    const int c_ = fcnt[tl], cap_ = 8 * NTM, npc_ = (c_ + cap_ - 1) / cap_;\n    const int own_ = npc_ > 0 ? (npc_ - 1) * (NTM == 1 ? 4 : 5) + ((c_ - (npc_ - 1) * cap_) <= 8 ? 4 : 5) : 0;\n    int cs_ = own_;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, cs_, d); if (tl >= d) cs_ += b_; }\n    const int T_ = __shfl_sync(0xffffffffu, cs_, 31);\n    const int lo_ = (int)((long)blockIdx.x * ((long)T_ << 9) / 132), hi_ = (int)((long)(blockIdx.x + 1) * ((long)T_ << 9) / 132);\n    const unsigned m_ = __ballot_sync(0xffffffffu, (cs_ << 9) > lo_);\n    if (m_ && hi_ > lo_) {\n      const int e_ = __ffs(m_) - 1;\n      const int ce_ = __shfl_sync(0xffffffffu, c_, e_), ne_ = __shfl_sync(0xffffffffu, npc_, e_);\n      const int se_ = __shfl_sync(0xffffffffu, (cs_ - own_) << 9, e_);\n      const int wf_ = NTM == 1 ? 4 : 5;\n      int q_ = (lo_ - se_) / (wf_ << 9);\n      if (q_ > ne_ - 1) q_ = ne_ - 1;\n      const int C_ = se_ + ((q_ * wf_) << 9);\n      const int rest_ = ce_ - q_ * cap_;\n      const int w_ = (rest_ < cap_ ? rest_ : cap_) <= 8 ? 4 : 5;\n      const int C1_ = C_ + (w_ << 9);\n      const int z_ = C1_ < hi_ ? C1_ : hi_;\n      const int b0_ = ((w_) == 4 ? (lo_ - C_ + w_ - 1) >> 2 : (int)(((unsigned)(lo_ - C_ + w_ - 1) * 52429u) >> 18)), be_ = ((w_) == 4 ? (z_ - C_ + w_ - 1) >> 2 : (int)(((unsigned)(z_ - C_ + w_ - 1) * 52429u) >> 18));\n      nfast = be_ - b0_; if (nfast > 2) nfast = 2; if (nfast < 0) nfast = 0;\n      for (int u2 = 0; u2 < nfast; ++u2)\n        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 36864), W13 + (long)e_ * eb13 + (long)(b0_ + u2) * 36864, 36864);\n    }\n  }\n  mbar_wait(su32(tabb), 0);\n  if (th == 0) epS = ep_;\n  const int MW = (n / 8 + 31) >> 5;\n  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    bool l = (unsigned)e < 32u;\n    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }\n  }\n  __syncthreads();\n  if (th < 32) {\n    int p = 0;\n    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }\n    cnt[th] = p;\n  }\n  __syncthreads();\n  int* pass = tab + 1;\n  int* list = tab + 193;\n  if (th < 32) {\n    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);\n    const int wf = NTM == 1 ? 4 : 5;\n    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 4 : 5) : 0;\n    int ps = c, pn = npc, cs = own;\n#pragma unroll\n    for (int d = 1; d < 32; d *= 2) {\n      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);\n      if (th >= d) { ps += a_; pn += b_; cs += e_; }\n    }\n    const int cs_in = cs;\n    ps -= c; pn -= npc; cs -= own;\n    off[th] = ps;\n    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {\n      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;\n      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];\n    }\n    if (th == 31) tab[0] = pn + npc;\n    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);\n    if (th == 0) dl[0] = T_;\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const int owner_ = f ? (((int)blockIdx.x + 67) % 132) : (int)blockIdx.x;\n      const int lo_ = (int)((long)owner_ * ((long)T_ << (9 - f)) / 132);\n      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);\n      const int e = m ? __ffs(m) - 1 : 31;\n      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);\n      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;\n      if (ql > n_e - 1) ql = n_e - 1;\n      if (ql < 0) ql = 0;\n      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }\n    }\n  }\n  __syncthreads();\n  for (int i = th; i < n; i += blockDim.x) {\n    int e = ids[i];\n    if ((unsigned)e < 32u) {\n      int t = i >> 3, w = e * MW + (t >> 5);\n      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;\n    }\n  }\n  __syncthreads();\n  const int np = tab[0], G = gridDim.x;\n  const int P = epS & 1;\n  ssg += P * 256;\n  {\n    float* sso = ssg + (1 - 2 * P) * 256;\n    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;\n  }\n  int j = 0;\n  for (int ph = 0; ph < 2; ++ph) {\n    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;\n    const char* W = ph ? W2 : W13;\n    const long eb = ph ? eb2 : eb13;\n    const char* in = ph ? a : x;\n    char* out = ph ? y : (char*)a;\n    const int div = ph ? 0 : 3;\n    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];\n    const int c = ph ? (((int)blockIdx.x + 67) % 132) : (int)blockIdx.x, lo = (int)((long)c * TC / 132), hi = (int)((long)(c + 1) * TC / 132);\n    if (u < S * 1) {\n      int C = C0;\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }\n      }\n    } else if (u == S * 1) {\n      if (tl == 0) {\n        int C = C0;\n        for (int p = p0; p < np && C < hi; ++p) {\n          int e = pass[3 * p];\n          const char* we = W + (long)e * eb;\n          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 3; if (j >= 3) mbar_wait(su32(&helpb[s]), ((j - 3) / 3) & 1); tma(su32(&fullb[s]), su32(ring + s * 36864), we + (long)b * 36864, 36864); } } } (C) = C1; }\n        }\n      }\n    } else {\n      int C = C0;\n      if (ph) mbar_wait(su32(nwb), 0);\n      for (int p = p0; p < np && C < hi; ++p) {\n        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];\n        int nt = (cnt_ + 7) >> 3;\n        const float gsf = gsp[2 * p + ph];\n        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { for (; b < bend; ++b, ++j) { int s = j % 3; mbar_wait(su32(&doneb[s]), (j / 3) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, su32(&helpb[s])); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf, su32(&helpb[s])); __syncwarp(); } } } (C) = C1; }\n      }\n    }\n  }\n  if (u == S * 1 + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }\n  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {\n    float ssv[8]; float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (lv[s]) {\n        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);\n        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;\n  };\n  const bool fin_ok = th < 256;\n  int it = blockIdx.x;\n  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;\n  bool lv[8]; float wv[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n  if (th == 0) {\n    int v_;\n    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);\n  }\n  __syncthreads();\n  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }\n  if (th >= 256 && np > 0) {\n    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];\n    uint4* ao = (uint4*)a;\n    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);\n  for (it += G; fin_ok && it < M * 4; it += G) {\n    tk = it >> 2; col = (it & 3) * 1024 + th * 4;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }\n    fin(tk, col, lv, wv);\n  }\n}\ntemplate <int NTM>\n__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,\n                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {\n  __shared__ __align__(64) char ring[3 * 36864];\n  __shared__ __align__(16) float red[3 * 8 * 8 * 32];\n  __shared__ uint64_t fullb[3], doneb[3], helpb[3], tabb[1], gateb[1], nwb[1];\n  __shared__ int fcnt[32];\n  __shared__ __align__(128) float nw[4096];\n  __shared__ __align__(16) int tab[193 + 256];\n  __shared__ __align__(16) int ids[256];\n  __shared__ float gsp[2 * 64];\n  __shared__ __align__(16) int cnt[32];\n  __shared__ __align__(16) int off[32];\n  __shared__ uint32_t mask[32];\n  __shared__ int pre[32];\n  __shared__ int dl[5];\n  all_body<8, NTM>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);\n}\nvoid run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {\n  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));\n  const int M = (int)out.size(0);\n  w4all<2><<<132, (8 * 1 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());\n}\n', (True, True): r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }

__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }

__device__ __forceinline__ void decode2(uint32_t w, uint32_t T, uint32_t* a) {
  const uint32_t M = 0x81C081C0;
  uint32_t r0 = w & M, r1 = rotl(w, 10) & M, r2 = rotl(w, 13) & M;
  uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;
  const nv_bfloat162 t2 = as2(T), sa = __low2bfloat162(t2), sb = __high2bfloat162(t2);
  a[0] = as32(__hmul2(as2(r0), sa));
  a[1] = as32(__hmul2(as2(r1), sb));
  a[2] = as32(__hmul2(as2(r2), sa));
  a[3] = as32(__hmul2(as2(r3), sb));
}

__device__ __forceinline__ void ldx(uint4& v, const void* p) {
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
struct GS { float v[64]; };
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred P1;\nBARRIER_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra BARRIER_WAIT;\nDONE:\n}\n" ::"r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void tma(uint32_t bar, uint32_t d, const void* s, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(s), "r"(n), "r"(bar), "l"(0x12F0000000000000ull) : "memory");
}
template <int NT, int S>
__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,
                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = (threadIdx.x >> 5) % S, g = (threadIdx.x >> 5) / S;
  int end = first + cnt;
  const int WW = 64 / S, w0 = u * WW;
  uint4 xv[NT][2 * WW];
  for (;;) {
    uint32_t bad_ = 0;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      int idx = first + n * 8 + r;
      if (idx < end) {
        const char* xp = x + (long)(list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;
        if (div == 0) {
#pragma unroll
          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }
#pragma unroll
          for (int i = 0; i < 2 * WW; ++i) {
            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};
#pragma unroll
            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));
          }
        } else {
#pragma unroll
          for (int i = 0; i < WW; ++i) { ldx(xv[n][2 * i], xp + i * 128); ldx(xv[n][2 * i + 1], xp + i * 128 + 16); }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2 * WW; ++i) xv[n][i] = make_uint4(0, 0, 0, 0);
      }
    }
    bad_ = (bad_ & 0xFFFFu) == 0xFFFFu || (bad_ >> 16) == 0xFFFFu;
    if (div != 0 || !__any_sync(0xffffffffu, bad_ != 0)) break;
    __nanosleep(100);
  }
  for (; b < bend; ++b, ++j) {
    if (1 > 1 && (j % 1) != g) continue;
    int s = j % 3;
    mbar_wait(su32(&fullb[s]), (j / 3) & 1);
    static_assert(S == 8, "the paired 5-bit scale layout is for 8 consumer warps");
    const char* ub = ring + s * 35968;
    const char* wg = ub + u * 4480 + t * 16;
    const char* wl = wg;
    const uint32_t* sp = (const uint32_t*)(ub + u * 4480 + 4096) + 3 * t;
    const uint32_t sq[3] = {sp[0], sp[1], sp[2]};
    const uint32_t Kc = *(const uint32_t*)(ub + 35840 + u * 4);
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int wi = 0; wi < WW; ++wi) {
      uint4 q = *(const uint4*)(wl + wi * 512);
      const uint32_t T = (((wi % 3) ? (sq[wi / 3] >> (5 * (wi % 3))) : sq[wi / 3]) & 0x001F001Fu) * 16u + Kc;
      uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t a[4];
        decode2(wd[k], T, a);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint4& v = xv[n][2 * wi + (k >> 1)];
          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;
          mma(a, b0, b1, acc[n]);
        }
      }
    }
    float4* rs = (float4*)(red + s * (S * 8 * 32));
#pragma unroll
    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    __syncwarp();
    if (t == 0) mbar_arrive(su32(&doneb[s]));
  }
}
__device__ __forceinline__ float silu_(float s) {
  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-s)));
  return s * r;
}
template <int S>
__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf, uint32_t release_bar) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  const int end = first + cnt, ra = b * 8 + r;
  float all_c[2][4] = {};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      all_c[n][0] += q.x; all_c[n][1] += q.y; all_c[n][2] += q.z; all_c[n][3] += q.w;
    }
  }
  __syncwarp();
  if (t == 0) mbar_arrive(release_bar);
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {all_c[n][0], all_c[n][1], all_c[n][2], all_c[n][3]};
    const int i0 = first + n * 8 + c2 * 2;
    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;
    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
  }
}
template <int S>
__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, uint32_t release_bar) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  int end = first + cnt;
  const int row = b * 16 + r;
  const float f0 = nw[row], f1 = nw[row + 8];
  float all_c[2][4] = {};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      all_c[n][0] += q.x; all_c[n][1] += q.y; all_c[n][2] += q.z; all_c[n][3] += q.w;
    }
  }
  __syncwarp();
  if (t == 0) mbar_arrive(release_bar);
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {all_c[n][0], all_c[n][1], all_c[n][2], all_c[n][3]};
    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;
    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); }
    const int i0 = first + n * 8 + c2 * 2;
    if (i0 < end) {
      const int q = list[i0];
      float* o = y32 + (long)q * 4096;
      o[row] = c[0]; o[row + 8] = c[2];
      if (r == 0) atomicAdd(ssg + q, p0);
    }
    if (i0 + 1 < end) {
      const int q = list[i0 + 1];
      float* o = y32 + (long)q * 4096;
      o[row] = c[1]; o[row + 8] = c[3];
      if (r == 0) atomicAdd(ssg + q, p1);
    }
  }
}
template <int S, int NTM>
__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,
                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {
  const int th = threadIdx.x, u = th >> 5, tl = th & 31;
  __shared__ int epS;
  int* const gctl = (int*)sb;
  int ep_ = 0;
  if (th == 0) ep_ = *(volatile int*)gctl;
  for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));
  int ev[8]; int nfast = 0;
  if (u == S * 1) {
#pragma unroll
    for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldg(gids + tl + 32 * k) : -1;
  }
  if (th == 0) {
#pragma unroll
    for (int s = 0; s < 3; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }
    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);
  }
  __syncthreads();
  if (th == S * 1 * 32) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }
  if (u == S * 1) {
    fcnt[tl] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);
    __syncwarp();
    const int c_ = fcnt[tl], cap_ = 8 * NTM, npc_ = (c_ + cap_ - 1) / cap_;
    const int own_ = npc_ > 0 ? (npc_ - 1) * (NTM == 1 ? 3 : 4) + ((c_ - (npc_ - 1) * cap_) <= 8 ? 3 : 4) : 0;
    int cs_ = own_;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, cs_, d); if (tl >= d) cs_ += b_; }
    const int T_ = __shfl_sync(0xffffffffu, cs_, 31);
    const int lo_ = (int)((long)blockIdx.x * ((long)T_ << 9) / 132), hi_ = (int)((long)(blockIdx.x + 1) * ((long)T_ << 9) / 132);
    const unsigned m_ = __ballot_sync(0xffffffffu, (cs_ << 9) > lo_);
    if (m_ && hi_ > lo_) {
      const int e_ = __ffs(m_) - 1;
      const int ce_ = __shfl_sync(0xffffffffu, c_, e_), ne_ = __shfl_sync(0xffffffffu, npc_, e_);
      const int se_ = __shfl_sync(0xffffffffu, (cs_ - own_) << 9, e_);
      const int wf_ = NTM == 1 ? 3 : 4;
      int q_ = (lo_ - se_) / (wf_ << 9);
      if (q_ > ne_ - 1) q_ = ne_ - 1;
      const int C_ = se_ + ((q_ * wf_) << 9);
      const int rest_ = ce_ - q_ * cap_;
      const int w_ = (rest_ < cap_ ? rest_ : cap_) <= 8 ? 3 : 4;
      const int C1_ = C_ + (w_ << 9);
      const int z_ = C1_ < hi_ ? C1_ : hi_;
      const int b0_ = ((w_) == 3 ? (lo_ - C_ + 2) / 3 : (lo_ - C_ + 3) >> 2), be_ = ((w_) == 3 ? (z_ - C_ + 2) / 3 : (z_ - C_ + 3) >> 2);
      nfast = be_ - b0_; if (nfast > 2) nfast = 2; if (nfast < 0) nfast = 0;
      for (int u2 = 0; u2 < nfast; ++u2)
        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 35968), W13 + (long)e_ * eb13 + (long)(b0_ + u2) * 35968, 35968);
    }
  }
  mbar_wait(su32(tabb), 0);
  if (th == 0) epS = ep_;
  const int MW = (n / 8 + 31) >> 5;
  for (int i = th; i < 32 * MW; i += blockDim.x) mask[i] = 0;
  __syncthreads();
  for (int i = th; i < n; i += blockDim.x) {
    int e = ids[i];
    bool l = (unsigned)e < 32u;
    if (l) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }
  }
  __syncthreads();
  if (th < 32) {
    int p = 0;
    for (int w = 0; w < MW; ++w) { pre[th * MW + w] = p; p += __popc(mask[th * MW + w]); }
    cnt[th] = p;
  }
  __syncthreads();
  int* pass = tab + 1;
  int* list = tab + 193;
  if (th < 32) {
    const int c = cnt[th], npc = (c + 8 * NTM - 1) >> (2 + NTM);
    const int wf = NTM == 1 ? 3 : 4;
    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * NTM) <= 8 ? 3 : 4) : 0;
    int ps = c, pn = npc, cs = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);
      if (th >= d) { ps += a_; pn += b_; cs += e_; }
    }
    const int cs_in = cs;
    ps -= c; pn -= npc; cs -= own;
    off[th] = ps;
    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * NTM) {
      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * NTM; pass[3 * (pn + q) + 2] = rest < 8 * NTM ? rest : 8 * NTM;
      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];
    }
    if (th == 31) tab[0] = pn + npc;
    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);
    if (th == 0) dl[0] = T_;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      const int owner_ = f ? (((int)blockIdx.x + 67) % 132) : (int)blockIdx.x;
      const int lo_ = (int)((long)owner_ * ((long)T_ << (9 - f)) / 132);
      const unsigned m = __ballot_sync(0xffffffffu, (cs_in << (9 - f)) > lo_);
      const int e = m ? __ffs(m) - 1 : 31;
      const int s_e = __shfl_sync(0xffffffffu, cs << (9 - f), e), p_e = __shfl_sync(0xffffffffu, pn, e), n_e = __shfl_sync(0xffffffffu, npc, e);
      int ql = n_e > 0 ? (lo_ - s_e) / (wf << (9 - f)) : 0;
      if (ql > n_e - 1) ql = n_e - 1;
      if (ql < 0) ql = 0;
      if (th == 0) { dl[2 * f + 1] = p_e + ql; dl[2 * f + 2] = s_e + ((ql * wf) << (9 - f)); }
    }
  }
  __syncthreads();
  for (int i = th; i < n; i += blockDim.x) {
    int e = ids[i];
    if ((unsigned)e < 32u) {
      int t = i >> 3, w = e * MW + (t >> 5);
      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;
    }
  }
  __syncthreads();
  const int np = tab[0], G = gridDim.x;
  const int P = epS & 1;
  ssg += P * 256;
  {
    float* sso = ssg + (1 - 2 * P) * 256;
    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[i] = 0.f;
  }
  int j = 0;
  for (int ph = 0; ph < 2; ++ph) {
    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;
    const char* W = ph ? W2 : W13;
    const long eb = ph ? eb2 : eb13;
    const char* in = ph ? a : x;
    char* out = ph ? y : (char*)a;
    const int div = ph ? 0 : 3;
    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];
    const int c = ph ? (((int)blockIdx.x + 67) % 132) : (int)blockIdx.x, lo = (int)((long)c * TC / 132), hi = (int)((long)(c + 1) * TC / 132);
    if (u < S * 1) {
      int C = C0;
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        { int w_ = pass[3 * (p) + 2] <= 8 ? 3 : 4; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 3 ? (a_ - (C) + 2) / 3 : (a_ - (C) + 3) >> 2), bend = ((w_) == 3 ? (z_ - (C) + 2) / 3 : (z_ - (C) + 3) >> 2); { if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (NTM > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }
      }
    } else if (u == S * 1) {
      if (tl == 0) {
        int C = C0;
        for (int p = p0; p < np && C < hi; ++p) {
          int e = pass[3 * p];
          const char* we = W + (long)e * eb;
          { int w_ = pass[3 * (p) + 2] <= 8 ? 3 : 4; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 3 ? (a_ - (C) + 2) / 3 : (a_ - (C) + 3) >> 2), bend = ((w_) == 3 ? (z_ - (C) + 2) / 3 : (z_ - (C) + 3) >> 2); { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 3; if (j >= 3) mbar_wait(su32(&helpb[s]), ((j - 3) / 3) & 1); tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968); } } } (C) = C1; }
        }
      }
    } else {
      int C = C0;
      if (ph) mbar_wait(su32(nwb), 0);
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        int nt = (cnt_ + 7) >> 3;
        const float gsf = gsp[2 * p + ph];
        { int w_ = pass[3 * (p) + 2] <= 8 ? 3 : 4; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 3 ? (a_ - (C) + 2) / 3 : (a_ - (C) + 3) >> 2), bend = ((w_) == 3 ? (z_ - (C) + 2) / 3 : (z_ - (C) + 3) >> 2); { for (; b < bend; ++b, ++j) { int s = j % 3; mbar_wait(su32(&doneb[s]), (j / 3) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, su32(&helpb[s])); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf, su32(&helpb[s])); __syncwarp(); } } } (C) = C1; }
      }
    }
  }
  if (u == S * 1 + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }
  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {
    float ssv[8]; float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * 8 + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (lv[s]) {
        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);
        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;
  };
  const bool fin_ok = th < 256;
  int it = blockIdx.x;
  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;
  bool lv[8]; float wv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }
  if (th == 0) {
    int v_;
    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);
  }
  __syncthreads();
  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; } }
  if (th >= 256 && np > 0) {
    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];
    uint4* ao = (uint4*)a;
    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);
  for (it += G; fin_ok && it < M * 4; it += G) {
    tk = it >> 2; col = (it & 3) * 1024 + th * 4;
#pragma unroll
    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }
    fin(tk, col, lv, wv);
  }
}
template <int NTM>
__global__ __maxnreg__(168) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {
  __shared__ __align__(64) char ring[3 * 35968];
  __shared__ __align__(16) float red[3 * 8 * 8 * 32];
  __shared__ uint64_t fullb[3], doneb[3], helpb[3], tabb[1], gateb[1], nwb[1];
  __shared__ int fcnt[32];
  __shared__ __align__(128) float nw[4096];
  __shared__ __align__(16) int tab[193 + 256];
  __shared__ __align__(16) int ids[256];
  __shared__ float gsp[2 * 64];
  __shared__ __align__(16) int cnt[32];
  __shared__ __align__(16) int off[32];
  __shared__ uint32_t mask[32];
  __shared__ int pre[32];
  __shared__ int dl[5];
  all_body<8, NTM>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);
}
void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,
             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {
  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));
  const int M = (int)out.size(0);
  w4all<2><<<132, (8 * 1 + 2) * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());
}
'''}

def kmod(sc5, mid=False):
    key = (bool(sc5), int(mid))
    if key not in _mods:
        src = _RING_SOURCES[key[0]] if key[1] == 2 else _SMALL_SOURCES[key]
        cpp = CPP
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
        name = "moe_w4a16_k_" + hashlib.sha1((src + cpp + repr(flags)).encode()).hexdigest()[:8]
        _mods[key] = load_inline(name, cpp_sources=cpp, cuda_sources=src, functions=["run_all"], extra_cuda_cflags=flags, verbose=False)
    return _mods[key]


def repack(w, sf, nexp, sc5):
    E, R, Kb = w.shape
    assert R % 16 == 0 and Kb == 2048
    sv = sf.float()
    assert ((sv == 0) | (sv >= 2.0 ** -6)).all()          
    dev = w.device
    out = torch.zeros((nexp, R // 16, RB5 if sc5 else RB8), dtype=torch.uint8, device=dev)
    tg = [6, 7, 8, 15, 22, 23, 24, 31]
    src = [[p % 32 for p in tg], [(p + 28) % 32 for p in tg], [(p + 22) % 32 for p in tg],
           [(p + (18 if p in (8, 24) else 26)) % 32 for p in tg]]
    assert sorted(x for r in src for x in r) == list(range(32))
    nb = R // 16
    for e in range(nexp):
        lo, hi = w[e] & 15, w[e] >> 4
        c = torch.stack((lo, hi), -1).flatten(-2).long().view(nb, 16, 256, 16)   
        sc = sf[e].view(nb, 16, 256).view(torch.uint8)                            
        cod = torch.zeros((nb, 64, 32, 4), dtype=torch.int64, device=dev)         
        scs = torch.zeros((nb, 64, 32, 2), dtype=torch.uint8, device=dev)
        for t in range(32):
            r, c2 = t >> 2, t & 3
            cc = c[:, :, c2::4]            
            for s in range(4):
                el = [(r, 4 * s), (r, 4 * s + 1), (r + 8, 4 * s), (r + 8, 4 * s + 1),
                      (r, 4 * s + 2), (r, 4 * s + 3), (r + 8, 4 * s + 2), (r + 8, 4 * s + 3)]
                wd = torch.zeros((nb, 64), dtype=torch.int64, device=dev)
                for i, (rr, kk) in enumerate(el):
                    reg, half = i >> 1, i & 1
                    code = cc[:, rr, :, kk]
                    for bit in range(4):
                        wd |= ((code >> bit) & 1) << src[reg][half * 4 + bit]
                cod[:, :, t, s] = wd
            scs[:, :, t, 0] = sc[:, r, c2::4]
            scs[:, :, t, 1] = sc[:, r + 8, c2::4]
        by = torch.stack([(cod >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8)  
        by = by.reshape(nb, 64, 512)
        if not sc5:
            for g in range(8):
                base = g * 4608
                out[e, :, base: base + 4096] = by[:, 8 * g: 8 * g + 8].reshape(nb, 4096)

                out[e, :, base + 4096: base + 4608] = scs[:, 8 * g: 8 * g + 8].permute(0, 2, 1, 3).reshape(nb, 512)
            continue
        hdr = torch.zeros((nb, 8), dtype=torch.int64, device=dev)
        for g in range(8):
            base = g * 4480
            out[e, :, base: base + 4096] = by[:, 8 * g: 8 * g + 8].reshape(nb, 4096)
            blk = scs[:, 8 * g: 8 * g + 8].long()                                   
            bmin = blk.amin((1, 2, 3))
            if int((blk.amax((1, 2, 3)) - bmin).max()) > 31:
                raise ValueError("a group of scales spans more than 32 e4m3 codes")
            F = blk - bmin.view(-1, 1, 1, 1)                                         
            words = []
            for k in range(3):
                wv = torch.zeros((nb, 32), dtype=torch.int64, device=dev)
                for q in range(3):
                    wi = 3 * k + q
                    if wi < 8:
                        wv |= (F[:, wi, :, 0] << (5 * q)) | (F[:, wi, :, 1] << (16 + 5 * q))
                words.append(wv)
            wd3 = torch.stack(words, -1)                                             
            out[e, :, base + 4096: base + 4480] = torch.stack([(wd3 >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8).reshape(nb, 384)
            hdr[:, g] = bmin * 0x00100010 + 0x5C005C00
        out[e, :, 35840: 35872] = torch.stack([(hdr >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8).reshape(nb, 32)
    return out


def rows_perm(dev):
    gq = torch.arange(4096).view(512, 8)
    return torch.cat([gq, gq + 4096], 1).flatten().to(dev)


def _dq3_copy(w):
    # Lossless bit permutation of every 32-bit code word: original placement -> DQ3 placement (ZhimaoL/sglang c6a515ee36f4, Apache-2.0).
    tg = [6, 7, 8, 15, 22, 23, 24, 31]
    old = [[p % 32 for p in tg], [(p + 28) % 32 for p in tg], [(p + 22) % 32 for p in tg], [(p + (18 if p in (8, 24) else 26)) % 32 for p in tg]]
    new = [[6, 7, 8, 15, 22, 23, 24, 31], [28, 29, 30, 5, 12, 13, 14, 21], [25, 26, 27, 2, 9, 10, 11, 18], [4, 0, 1, 3, 20, 16, 17, 19]]
    pairs = [(o, n) for ro, rn in zip(old, new) for o, n in zip(ro, rn)]
    assert sorted(o for o, _ in pairs) == list(range(32)) and sorted(n for _, n in pairs) == list(range(32))
    out = w.clone()
    E, NB, RB = w.shape
    for e in range(E):
        for g in range(8):
            v = w[e, :, g * 4480: g * 4480 + 4096].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            r = torch.zeros_like(v)
            for o, n in pairs:
                r |= ((v >> o) & 1) << n
            r = torch.where(r >= 2 ** 31, r - 2 ** 32, r).to(torch.int32)
            out[e, :, g * 4480: g * 4480 + 4096] = r.view(torch.uint8).view(NB, 4096)
    return out


def prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    dev = w13.device
    E = w13.shape[0]
    try:
        sc5 = True
        w = repack(w13[:, rows_perm(dev)], w13_sf[:, rows_perm(dev)], E, True)
        w2p = repack(w2, w2_sf, E, True).contiguous()
    except ValueError:      
        sc5 = False
        w = repack(w13[:, rows_perm(dev)], w13_sf[:, rows_perm(dev)], E, False)
        w2p = repack(w2, w2_sf, E, False).contiguous()
    gq = torch.arange(4096).view(512, 8)
    rows = torch.cat([gq, gq + 4096], 1).flatten().to(dev)      
    gs = torch.zeros(64, dtype=torch.float32)
    gs[:E] = w13_gs.float().cpu() * GS_SHIFT
    gs[32:32 + E] = w2_gs.float().cpu() * GS_SHIFT
    st = {"w13": w, "w2": w2p, "sc5": sc5, "gs": gs, "zero": torch.zeros(8192, dtype=torch.uint8, device=dev),
          "gc": torch.zeros(4, dtype=torch.int32, device=dev), "normf": (post_norm_w.float() + 1.0).contiguous(), "ss": torch.zeros(MAX_M * 8, dtype=torch.float32, device=dev)}
    if sc5:
        st["w13d"], st["w2d"] = _dq3_copy(w), _dq3_copy(w2p)
    del w
    kmod(sc5)
    kmod(sc5, True)
    kmod(sc5, 2)
    return st


def experts(x, topk_weights, ids, state):
    x = x.contiguous()
    M = x.shape[0]
    if M > MAX_M:      
        return torch.cat([experts(x[i:i + MAX_M], topk_weights[i:i + MAX_M], ids[i:i + MAX_M], state) for i in range(0, M, MAX_M)])
    dev = x.device
    n = M * 8
    assert n <= TAB_PAIRS
    ids = ids.to(torch.int32).contiguous()
    scores = topk_weights.to(torch.float32).contiguous()
    m = kmod(state["sc5"], 2 if 8 <= M <= 16 else int(16 < M <= 32))
    rb = RB5 if state["sc5"] else RB8
    a = state["a2"]
    y = torch.empty((n, HIDDEN), dtype=torch.float32, device=dev)
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=dev)
    _mid = 16 < M <= 32 and "w13d" in state
    m.run_all(state["w13d" if _mid else "w13"], state["w2d" if _mid else "w2"], state["w13"].shape[1] * rb, state["w2"].shape[1] * rb, ids.view(-1), x, a, y,
              state["zero"], state["gs"], state["normf"], state["ready_ss"], scores, out, state["gc"], state["gctl"])
    return out


import torch
from torch.utils.cpp_extension import load_inline


HIDDEN = 4096            
TOP_K = 8                
N_EXPERTS_TOTAL = 256    
LOCAL_START = 0          
LOCAL_EXPERTS = 32       
SHARDING = "ep8"


CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K          
JMAX = 32 + EMAX // 64 + 8           


WGS_SLOTS = 160                      
WGS_FIXW = 4096                      
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


MAIN_DEFINES = ("-DFUSED_NW=16", "-DFUSED_FAST1=0", "-DFUSED_EPI4=0", "-DFUSED_WGS=1", '-DFUSED_OPF=1')


TINY_DEFINES = ("-DFUSED_NW=8", "-DFUSED_TINY=1", "-DFUSED_EPI4=0", "-DFUSED_FAST1=2",
                "-DFUSED_L2H=0", "-DFUSED_NACC=4", "-DFUSED_UWARP=0", "-DFUSED_WS=1",
                "-DFUSED_WSB=1", "-DFUSED_WSBL=2", "-DFUSED_WSBLK=2", "-DFUSED_FINPF=1")






MAIN_NS = 3


MAIN_FALLBACK_DEFINES = ("-DFUSED_CPF=0", "-DFUSED_CPFF=0", "-DFUSED_DYNK=7",
                         "-DFUSED_EARLYN=2", "-DFUSED_EPI4=0", "-DFUSED_FCOSTB=35",
                         "-DFUSED_FCOSTBB=36", "-DFUSED_FINCOL=0")




PRMT_SCALES = True


DQ7 = True


SC6_WGS = True      
SC6_SKINNY = False   




_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]




CPP_SRC = r'''
#include <torch/extension.h>
void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
'''


_EXTS = {}


_STREAM_SOURCES = {
'wgs6': r'''

#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
namespace fused {
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int NTL = NT + (1 ? 64 : 0 ? 32 : 0);
constexpr int NRB = 0 ? 4 : 2;
constexpr int NCH = 64 / NW;
constexpr int SK_T = 8;
constexpr int RED_W = 8 > 8 ? 8 : 4;
static_assert(!0 || 8 == 8, "FUSED_WS assumes single-tile skinny jobs");
constexpr int FT_T = 64;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;

static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(3 <= 7 && 3 <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  int* mfl;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
};
struct Smem {
  uint32_t lut[256];
  float red[1][1][1][RED_W];
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  int wgr[4];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}

__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}





extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}

__device__ __forceinline__ int wgs_cost(int pb,int cnt);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
    const int last=nfj?tot-(nfj-1)*FT_T:0;
    const int pad=nfj?(nfj-1)*FT_T+((last+7)&~7):0;
    const int ca64=(16*wgs_cost(0,FT_T)+80)<<5,cb64=(16*wgs_cost(1,FT_T)+70)<<4;
    const int ca1=(16*wgs_cost(0,1)+80)<<5,cb1=(16*wgs_cost(1,1)+70)<<4;
    const int ca=nfj?(nfj-1)*ca64+((16*wgs_cost(0,last)+80)<<5):0;
    const int cb=nfj?(nfj-1)*cb64+((16*wgs_cost(1,last)+70)<<4):0;
    int pi=pad,ai=ca,bi=cb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      const int vp=__shfl_up_sync(0xffffffffu,pi,d),va=__shfl_up_sync(0xffffffffu,ai,d),vb=__shfl_up_sync(0xffffffffu,bi,d);
      if (lane >= d) { fi += v1; si += v2; pi+=vp;ai+=va;bi+=vb; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    const int ptot=__shfl_sync(0xffffffffu,pi,31),atot=__shfl_sync(0xffffffffu,ai,31),btot=__shfl_sync(0xffffffffu,bi,31);
    const int pbase=pi-pad,abase=ai-ca,bbase=bi-cb;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
      S.jrow[fj+q]=pbase+q*FT_T;S.wcp[fj+q]=abase+q*ca64;S.wcpB[fj+q]=bbase+q*cb64;
    }
    if (nsj) {
      S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
      const int k=sj-nfTot;S.jrow[sj]=ptot+k*8;S.wcp[sj]=atot+k*ca1;S.wcpB[sj]=btot+k*cb1;
    }
    if (lane == 0) {
      S.njF = nfTot; S.njS = nsTot;
      const int nj=nfTot+nsTot;
      S.jrow[nj]=ptot+nsTot*8;S.wcp[nj]=atot+nsTot*ca1;S.wcpB[nj]=btot+nsTot*cb1;
      S.wtot=(unsigned)(atot+nsTot*ca1);S.wtotB=(unsigned)(btot+nsTot*cb1);
    }
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");

  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
}




constexpr int UNIT_CODES = 32768, UNIT_SC = 1 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}



constexpr int X1P = 512 + 8;


constexpr int NSF = 3;


__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }















constexpr int WGS_NS = 3;
constexpr int WGS_NX = 3;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 1 ? 8960 : 9216;
constexpr int WGS_STG = 1 ? 35840 : 36864;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + ((1 && (47 & 2)) ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + ((1 && (47 & 1)) ? mf_gen(S) * (JMAX * 16) : 0); }
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (1 && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_ranges_par(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" ".L2::cache_hint" " [%0], [%1], %2, [%3]" ", %4" ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) , "l"(0x12F0000000000000ull) : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges_par(p, S);
  __syncwarp();
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(0 & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }
      }
      if (pb && !(0 & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = __ldg(p.gsA + e) * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float hg=0.5f*gt;float tv;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tv) : "f"(hg));
        const float v=fmaf(hg,tv,hg)*up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16((v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = __ldg(p.gsB + e) * TWO62;
    const float w0 = 1.f + __bfloat162float(__ldg(p.normw + n0)), w1 = 1.f + __bfloat162float(__ldg(p.normw + n0 + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(__fmul_rn(d4[h], gsc) * w0));
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(__fmul_rn(d4[2 + h], gsc) * w1));
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if (pd.kind == (PB ? 4 : 1)) {
    if constexpr (!PB) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
    if (tid == 0) {
      if constexpr (PB) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + ((15 & 8) ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))), "r"(4) : "memory");
      else asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(4) : "memory");
    }
    pd.kind = 0;
    return;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  
  
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (2 >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  __nv_bfloat16* fb = reinterpret_cast<__nv_bfloat16*>(wgs_fix(p, PB)) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        const uint2 q=__ldcg(reinterpret_cast<const uint2*>(fb+(nt0+k)*512));
        const float2 q0=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
        const float2 q1=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
        v[k]=make_float4(q0.x,q0.y,q1.x,q1.y);
      }
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<uint2*>(fb+(nt0+k)*512)=make_uint2(0,0);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
  }
  if (!PB) {
     asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
__device__ __forceinline__ void ms_ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ms_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int MSN = 1;
template <bool PB, int NTT, bool MSE = false>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (1 ? 4u : 16u) + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  float d2[WGS_NT][4];
  float d3[WGS_NT][4];
  float d4c[WGS_NT][4];
  if constexpr (MSE && NTT <= MSN) {
#pragma unroll
    for (int nt = 0; nt < WGS_NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) { d[nt][i] = 0.f; d2[nt][i] = 0.f; d3[nt][i] = 0.f; d4c[nt][i] = 0.f; }
  }
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    const uint32_t xb = xring_s + (uint32_t)(xs * WGS_XS);
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
      if constexpr (MSE && NTT <= MSN) {
        // Two ldmatrix.x4 per 8-token group cover this lane group's four K-steps (8 core matrices).
        uint32_t bx[NTT][2][4];
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          ms_ldsm4(bx[nt][0], xb + (uint32_t)((nt * 32 + lg * 8) * 128 + lane * 16));
          ms_ldsm4(bx[nt][1], xb + (uint32_t)((nt * 32 + lg * 8 + 4) * 128 + lane * 16));
        }
#pragma unroll
        for (int js = 0; js < 4; ++js) {
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = sgs[js];
          const uint32_t a0 = bmul2l(r0, sgp), a1 = bmul2h(r1, sgp), a2 = bmul2l(r2, sgp), a3 = bmul2h(r3, sgp);
#pragma unroll
          for (int nt = 0; nt < NTT; ++nt)
            ms_mma(js == 0 ? d[nt] : js == 1 ? d2[nt] : js == 2 ? d3[nt] : d4c[nt], a0, a1, a2, a3, bx[nt][js >> 1][(js & 1) * 2], bx[nt][js >> 1][(js & 1) * 2 + 1]);
        }
        if (FIRST && lg == 2 && pd.kind) wgs_flush<PB>(p, S, pd);
      } else {
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = sgs[js];
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == 4 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
      }
    }
    if constexpr (MSE && NTT <= MSN) {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
    } else {
      wg_wait<0>();
      if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
      prev = -1;
    }
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  if constexpr (MSE && NTT <= MSN) {
#pragma unroll
    for (int nt = 0; nt < WGS_NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[nt][i] += d2[nt][i] + (d3[nt][i] + d4c[nt][i]);
  } else {
  wg_wait<0>();
  if (lane == 0 && prev >= 0) mbar_arrive1(S.bars + BX_E + prev);
  }
  
  if (slot >= 0) {
    __nv_bfloat16* fb = reinterpret_cast<__nv_bfloat16*>(wgs_fix(p, PB)) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      const __nv_bfloat162 q0=__floats2bfloat162_rn(d[nt][0],d[nt][1]);
      const __nv_bfloat162 q1=__floats2bfloat162_rn(d[nt][2],d[nt][3]);
      const uint32_t r0=*reinterpret_cast<const uint32_t*>(&q0),r1=*reinterpret_cast<const uint32_t*>(&q1);
      asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1,%2};\n"
                   ::"l"(fb+nt*512),"r"(r0),"r"(r1):"memory");
    }
    pd = WgsPend{(((2 >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
  else pd = WgsPend{4, u, (15 & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: if (p.M > 128) wgs_seg<PB, 1, true>(p, S, ring, u, s0, s1, slot, seq, pd); else wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? 70 : 80; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + 80) << 5;
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + 70) << 4;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges_par(const Params& p, Smem& S) {
  const int lane=threadIdx.x&31,nj=S.njF+S.njS;
  if (lane < 4) {
    const int pb = lane >> 1, end = lane & 1;
    int g = 0;
    if (nj != 0) {
      const uint32_t tot = pb ? S.wtotB : S.wtot;
      const int c = blockIdx.x, G = gridDim.x;
      if (!end) g = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
      else g = (c == G - 1) ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
    }
    S.wgr[2 * pb + end] = g;
  }
  __syncwarp();
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}

__device__ __forceinline__ float* ss_cur() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
}
__global__ void __launch_bounds__(NTL, 1) moe_fused
(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  ;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));

  if (tid == 0) {
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
  ;
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
  wgs_gather(p, S);
  ;
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  ;
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    ;
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    ;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
      const int tkB = tk0 + gridDim.x;
      const bool hasB = tkB < p.M;
      if (tid < 16 && (tid < 8 || hasB)) {
        const int tkx = tid < 8 ? tk0 : tkB;
        const int sx = tid & 7;
        if (S.pos[tkx * 8 + sx] >= 0) {
          const int e = S.eid[tkx * 8 + sx], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) {  }
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
      if (tk0 == blockIdx.x) ;
      uint4 yA[8], yB[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int qa = S.pos[tk0 * 8 + sl];
        const int qb = hasB ? S.pos[tkB * 8 + sl] : -1;
        if (qa >= 0) yA[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qa * HD) + tid);
        if (qb >= 0) yB[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qb * HD) + tid);
      }
      float ps[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        ps[k] = 0.f;
        const bool ok = k < 8 ? (S.pos[tk0 * 8 + k] >= 0) : (hasB && S.pos[tkB * 8 + (k - 8)] >= 0);
        if (ok) {
          const uint4 yr = k < 8 ? yA[k] : yB[k - 8];
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
          ps[k] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) red[warp * 16 + k] = ps[k];
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
      if (tid < 16) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 16 + tid];
        red[NW * 16 + tid] = tsum;
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = h == 0 ? tk0 : tkB;
        if (h == 0 || hasB) {
          float acc[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl)
            if (S.pos[tk * 8 + sl] >= 0) {
              const float rw = p.topk_w[tk * 8 + sl], r = rsqrtf(red[NW * 16 + h * 8 + sl] * (1.f / HD) + 1e-8f);
              const uint4 yr = h == 0 ? yA[sl] : yB[sl];
              const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
              const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
              const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
              acc[0] += __fmul_rn(r, a.x) * rw; acc[1] += __fmul_rn(r, a.y) * rw; acc[2] += __fmul_rn(r, a.z) * rw; acc[3] += __fmul_rn(r, a.w) * rw;
              acc[4] += __fmul_rn(r, b.x) * rw; acc[5] += __fmul_rn(r, b.y) * rw; acc[6] += __fmul_rn(r, b.z) * rw; acc[7] += __fmul_rn(r, b.w) * rw;
            }
          uint4 o;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
            ow[i] = *reinterpret_cast<uint32_t*>(&v);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
    }
  }
  ;
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t fused_smem_bytes() {
  size_t base = ((sizeof(fused::Smem) + 127) / 128) * 128;
  return base + (size_t)fused::WGS_NS * fused::UNIT_BYTES + (size_t)fused::WGS_NX * fused::WGS_XS;

}
void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  fused::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
  TORCH_CHECK(w.size() > 13, "FUSED_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)fused::EMAX + (size_t)fused::EMAX * fused::HD + fused::WGS_FIXF,
              "FUSED_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + fused::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.mfl = ib + 8 + 1024 + fused::EMAX;
  p.ybuf = p.ss + fused::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)fused::EMAX + 2 * (size_t)fused::WGS_XROWS) * fused::HD,
              "FUSED_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)fused::EMAX * fused::HD;
  p.xB = p.xA + (size_t)fused::WGS_XROWS * fused::HD;
  p.xready = p.mfl + fused::MF_XR;
  p.doneAs = p.mfl + fused::MF_DA;
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + fused::EMAX + fused::MF_INTS), "MFIN needs the flag region in scratch[0]");
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = fused_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(fused::moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  
  fused::moe_fused<<<(int)grid, fused::NTL, sm, st>>>(p);
}
''',
'wgs8': r'''

#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
namespace fused {
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int NTL = NT + (1 ? 64 : 0 ? 32 : 0);
constexpr int NRB = 0 ? 4 : 2;
constexpr int NCH = 64 / NW;
constexpr int SK_T = 8;
constexpr int RED_W = 8 > 8 ? 8 : 4;
static_assert(!0 || 8 == 8, "FUSED_WS assumes single-tile skinny jobs");
constexpr int FT_T = 64;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;

static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(3 <= 7 && 3 <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  int* mfl;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
};
struct Smem {
  uint32_t lut[256];
  float red[1][1][1][RED_W];
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  int wgr[4];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}

__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}





extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}

__device__ __forceinline__ int wgs_cost(int pb,int cnt);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
    const int last=nfj?tot-(nfj-1)*FT_T:0;
    const int pad=nfj?(nfj-1)*FT_T+((last+7)&~7):0;
    const int ca64=(16*wgs_cost(0,FT_T)+80)<<5,cb64=(16*wgs_cost(1,FT_T)+70)<<4;
    const int ca1=(16*wgs_cost(0,1)+80)<<5,cb1=(16*wgs_cost(1,1)+70)<<4;
    const int ca=nfj?(nfj-1)*ca64+((16*wgs_cost(0,last)+80)<<5):0;
    const int cb=nfj?(nfj-1)*cb64+((16*wgs_cost(1,last)+70)<<4):0;
    int pi=pad,ai=ca,bi=cb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      const int vp=__shfl_up_sync(0xffffffffu,pi,d),va=__shfl_up_sync(0xffffffffu,ai,d),vb=__shfl_up_sync(0xffffffffu,bi,d);
      if (lane >= d) { fi += v1; si += v2; pi+=vp;ai+=va;bi+=vb; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    const int ptot=__shfl_sync(0xffffffffu,pi,31),atot=__shfl_sync(0xffffffffu,ai,31),btot=__shfl_sync(0xffffffffu,bi,31);
    const int pbase=pi-pad,abase=ai-ca,bbase=bi-cb;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
      S.jrow[fj+q]=pbase+q*FT_T;S.wcp[fj+q]=abase+q*ca64;S.wcpB[fj+q]=bbase+q*cb64;
    }
    if (nsj) {
      S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
      const int k=sj-nfTot;S.jrow[sj]=ptot+k*8;S.wcp[sj]=atot+k*ca1;S.wcpB[sj]=btot+k*cb1;
    }
    if (lane == 0) {
      S.njF = nfTot; S.njS = nsTot;
      const int nj=nfTot+nsTot;
      S.jrow[nj]=ptot+nsTot*8;S.wcp[nj]=atot+nsTot*ca1;S.wcpB[nj]=btot+nsTot*cb1;
      S.wtot=(unsigned)(atot+nsTot*ca1);S.wtotB=(unsigned)(btot+nsTot*cb1);
    }
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");

  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
}




constexpr int UNIT_CODES = 32768, UNIT_SC = 0 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}



constexpr int X1P = 512 + 8;


constexpr int NSF = 3;


__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }















constexpr int WGS_NS = 3;
constexpr int WGS_NX = 3;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 0 ? 8960 : 9216;
constexpr int WGS_STG = 0 ? 35840 : 36864;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + ((1 && (47 & 2)) ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + ((1 && (47 & 1)) ? mf_gen(S) * (JMAX * 16) : 0); }
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (1 && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_ranges_par(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" ".L2::cache_hint" " [%0], [%1], %2, [%3]" ", %4" ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) , "l"(0x12F0000000000000ull) : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges_par(p, S);
  __syncwarp();
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(0 & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }
      }
      if (pb && !(0 & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = __ldg(p.gsA + e) * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float hg=0.5f*gt;float tv;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tv) : "f"(hg));
        const float v=fmaf(hg,tv,hg)*up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16((v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = __ldg(p.gsB + e) * TWO62;
    const float w0 = 1.f + __bfloat162float(__ldg(p.normw + n0)), w1 = 1.f + __bfloat162float(__ldg(p.normw + n0 + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(__fmul_rn(d4[h], gsc) * w0));
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(__fmul_rn(d4[2 + h], gsc) * w1));
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if (pd.kind == (PB ? 4 : 1)) {
    if constexpr (!PB) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
    if (tid == 0) {
      if constexpr (PB) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + ((15 & 8) ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))), "r"(4) : "memory");
      else asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(4) : "memory");
    }
    pd.kind = 0;
    return;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  
  
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (2 >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  __nv_bfloat16* fb = reinterpret_cast<__nv_bfloat16*>(wgs_fix(p, PB)) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        const uint2 q=__ldcg(reinterpret_cast<const uint2*>(fb+(nt0+k)*512));
        const float2 q0=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
        const float2 q1=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
        v[k]=make_float4(q0.x,q0.y,q1.x,q1.y);
      }
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<uint2*>(fb+(nt0+k)*512)=make_uint2(0,0);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
  }
  if (!PB) {
     asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
__device__ __forceinline__ void ms_ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ms_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int MSN = 1;
template <bool PB, int NTT, bool MSE = false>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (0 ? 4u : 16u) + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  float d2[WGS_NT][4];
  float d3[WGS_NT][4];
  float d4c[WGS_NT][4];
  if constexpr (MSE && NTT <= MSN) {
#pragma unroll
    for (int nt = 0; nt < WGS_NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) { d[nt][i] = 0.f; d2[nt][i] = 0.f; d3[nt][i] = 0.f; d4c[nt][i] = 0.f; }
  }
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    const uint32_t xb = xring_s + (uint32_t)(xs * WGS_XS);
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
      if constexpr (MSE && NTT <= MSN) {
        // Two ldmatrix.x4 per 8-token group cover this lane group's four K-steps (8 core matrices).
        uint32_t bx[NTT][2][4];
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          ms_ldsm4(bx[nt][0], xb + (uint32_t)((nt * 32 + lg * 8) * 128 + lane * 16));
          ms_ldsm4(bx[nt][1], xb + (uint32_t)((nt * 32 + lg * 8 + 4) * 128 + lane * 16));
        }
#pragma unroll
        for (int js = 0; js < 4; ++js) {
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
            const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          const uint32_t a0 = bmul2l(r0, sgp), a1 = bmul2h(r1, sgp), a2 = bmul2l(r2, sgp), a3 = bmul2h(r3, sgp);
#pragma unroll
          for (int nt = 0; nt < NTT; ++nt)
            ms_mma(js == 0 ? d[nt] : js == 1 ? d2[nt] : js == 2 ? d3[nt] : d4c[nt], a0, a1, a2, a3, bx[nt][js >> 1][(js & 1) * 2], bx[nt][js >> 1][(js & 1) * 2 + 1]);
        }
        if (FIRST && lg == 2 && pd.kind) wgs_flush<PB>(p, S, pd);
      } else {
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == 4 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
      }
    }
    if constexpr (MSE && NTT <= MSN) {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
    } else {
      wg_wait<0>();
      if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
      prev = -1;
    }
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  if constexpr (MSE && NTT <= MSN) {
#pragma unroll
    for (int nt = 0; nt < WGS_NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[nt][i] += d2[nt][i] + (d3[nt][i] + d4c[nt][i]);
  } else {
  wg_wait<0>();
  if (lane == 0 && prev >= 0) mbar_arrive1(S.bars + BX_E + prev);
  }
  
  if (slot >= 0) {
    __nv_bfloat16* fb = reinterpret_cast<__nv_bfloat16*>(wgs_fix(p, PB)) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      const __nv_bfloat162 q0=__floats2bfloat162_rn(d[nt][0],d[nt][1]);
      const __nv_bfloat162 q1=__floats2bfloat162_rn(d[nt][2],d[nt][3]);
      const uint32_t r0=*reinterpret_cast<const uint32_t*>(&q0),r1=*reinterpret_cast<const uint32_t*>(&q1);
      asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1,%2};\n"
                   ::"l"(fb+nt*512),"r"(r0),"r"(r1):"memory");
    }
    pd = WgsPend{(((2 >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
  else pd = WgsPend{4, u, (15 & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: if (p.M > 128) wgs_seg<PB, 1, true>(p, S, ring, u, s0, s1, slot, seq, pd); else wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? 70 : 80; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + 80) << 5;
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + 70) << 4;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges_par(const Params& p, Smem& S) {
  const int lane=threadIdx.x&31,nj=S.njF+S.njS;
  if (lane < 4) {
    const int pb = lane >> 1, end = lane & 1;
    int g = 0;
    if (nj != 0) {
      const uint32_t tot = pb ? S.wtotB : S.wtot;
      const int c = blockIdx.x, G = gridDim.x;
      if (!end) g = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
      else g = (c == G - 1) ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
    }
    S.wgr[2 * pb + end] = g;
  }
  __syncwarp();
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}

__device__ __forceinline__ float* ss_cur() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
}
__global__ void __launch_bounds__(NTL, 1) moe_fused
(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  ;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));

  if (tid == 0) {
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
  ;
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
  wgs_gather(p, S);
  ;
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  ;
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    ;
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    ;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
      const int tkB = tk0 + gridDim.x;
      const bool hasB = tkB < p.M;
      if (tid < 16 && (tid < 8 || hasB)) {
        const int tkx = tid < 8 ? tk0 : tkB;
        const int sx = tid & 7;
        if (S.pos[tkx * 8 + sx] >= 0) {
          const int e = S.eid[tkx * 8 + sx], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) {  }
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
      if (tk0 == blockIdx.x) ;
      uint4 yA[8], yB[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int qa = S.pos[tk0 * 8 + sl];
        const int qb = hasB ? S.pos[tkB * 8 + sl] : -1;
        if (qa >= 0) yA[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qa * HD) + tid);
        if (qb >= 0) yB[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qb * HD) + tid);
      }
      float ps[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        ps[k] = 0.f;
        const bool ok = k < 8 ? (S.pos[tk0 * 8 + k] >= 0) : (hasB && S.pos[tkB * 8 + (k - 8)] >= 0);
        if (ok) {
          const uint4 yr = k < 8 ? yA[k] : yB[k - 8];
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
          ps[k] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) red[warp * 16 + k] = ps[k];
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
      if (tid < 16) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 16 + tid];
        red[NW * 16 + tid] = tsum;
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = h == 0 ? tk0 : tkB;
        if (h == 0 || hasB) {
          float acc[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl)
            if (S.pos[tk * 8 + sl] >= 0) {
              const float rw = p.topk_w[tk * 8 + sl], r = rsqrtf(red[NW * 16 + h * 8 + sl] * (1.f / HD) + 1e-8f);
              const uint4 yr = h == 0 ? yA[sl] : yB[sl];
              const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
              const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
              const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
              acc[0] += __fmul_rn(r, a.x) * rw; acc[1] += __fmul_rn(r, a.y) * rw; acc[2] += __fmul_rn(r, a.z) * rw; acc[3] += __fmul_rn(r, a.w) * rw;
              acc[4] += __fmul_rn(r, b.x) * rw; acc[5] += __fmul_rn(r, b.y) * rw; acc[6] += __fmul_rn(r, b.z) * rw; acc[7] += __fmul_rn(r, b.w) * rw;
            }
          uint4 o;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
            ow[i] = *reinterpret_cast<uint32_t*>(&v);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
    }
  }
  ;
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t fused_smem_bytes() {
  size_t base = ((sizeof(fused::Smem) + 127) / 128) * 128;
  return base + (size_t)fused::WGS_NS * fused::UNIT_BYTES + (size_t)fused::WGS_NX * fused::WGS_XS;

}
void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  fused::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
  TORCH_CHECK(w.size() > 13, "FUSED_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)fused::EMAX + (size_t)fused::EMAX * fused::HD + fused::WGS_FIXF,
              "FUSED_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + fused::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.mfl = ib + 8 + 1024 + fused::EMAX;
  p.ybuf = p.ss + fused::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)fused::EMAX + 2 * (size_t)fused::WGS_XROWS) * fused::HD,
              "FUSED_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)fused::EMAX * fused::HD;
  p.xB = p.xA + (size_t)fused::WGS_XROWS * fused::HD;
  p.xready = p.mfl + fused::MF_XR;
  p.doneAs = p.mfl + fused::MF_DA;
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + fused::EMAX + fused::MF_INTS), "MFIN needs the flag region in scratch[0]");
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = fused_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(fused::moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  
  fused::moe_fused<<<(int)grid, fused::NTL, sm, st>>>(p);
}
''',
'fallback': r'''

#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
namespace fused {
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 8, NT = NW * 32;
constexpr int NTL = NT + (0 ? 64 : 0 ? 32 : 0);
constexpr int NRB = 0 ? 4 : 2;
constexpr int NCH = 64 / NW;
constexpr int SK_T = 8;
constexpr int RED_W = 8 > 8 ? 8 : 4;
static_assert(!0 || 8 == 8, "FUSED_WS assumes single-tile skinny jobs");
constexpr int FT_T = 64;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * 7; return (1 && (!0 || 0) && 1 && 1 && 8 == 8 && !0 && !0) ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(3 <= 7 && 3 <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  int* mfl;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
};
struct Smem {
  uint32_t lut[256];
  float red[NRB][NW][32][RED_W];
  uint64_t bars[12];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}


__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
  __syncthreads();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  __syncthreads();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
  }
  __syncthreads();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  __syncthreads();
}

__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = __fdividef((gt), (1.f + __expf(-gt))) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16((v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 0 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint4 sc_load(const unsigned char* slot, int warp, int lane) {
  return *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" ".L2::cache_hint" " [%0], [%1], %2, [%3]" ", %4" ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) , "l"(0x12F0000000000000ull) : "memory");
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const uint32_t k16 = ((0 ? 4u : 16u)) + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = 0 && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < 3; ++i) {
      const int sl = (seq0 + i) % 3;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < 3) __syncthreads();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % 3] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % 3];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % 3];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (8 > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % 3;
    const uint32_t par = (uint32_t)(((seq0 + i) / 3) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = sc_load(slot, warp, lane);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, bmul2((r0), sg), bmul2((r1), sg8), bmul2((r2), sg), bmul2((r3), sg8), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = bmul2((r0), sg), a1 = bmul2((r1), sg8), a2 = bmul2((r2), sg), a3 = bmul2((r3), sg8);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (tid == 0) {
      if (i + 3 < nU) { ring_issue<PB>(p, S, v + 3, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16((__fdividef((gt), (1.f + __expf(-gt))) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  __syncthreads();
}
constexpr int NSF = 3;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" ".L2::cache_hint" " [%0], [%1], %2, [%3]" ", %4" ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) , "l"(0x12F0000000000000ull) : "memory");
  }
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t K92 = 0x6D806D80u;
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = bmul2((r0), sg0); A[sb][2 * st][1] = bmul2((r1), sg80);
      A[sb][2 * st][2] = bmul2((r2), sg0); A[sb][2 * st][3] = bmul2((r3), sg80);
      A[sb][2 * st + 1][0] = bmul2((q0), sg1); A[sb][2 * st + 1][1] = bmul2((q1), sg81);
      A[sb][2 * st + 1][2] = bmul2((q2), sg1); A[sb][2 * st + 1][3] = bmul2((q3), sg81);
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, (tid) >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      __syncthreads();
    }
  };
  auto is_nat = [&](int j) { return BIG && 9 <= 8 && ((S.jC[j] + 7) >> 3) >= 9; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
   { prep_x(j); stage_xp(0, 0); }
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
       {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      __syncthreads();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
        }
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  __syncthreads();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
  if (S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(2, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? 36 : 35) : (PB ? 40 : 40);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = 0 || njF == 0;
    }
  }
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + 3 * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
}
__device__ __forceinline__ float* ss_cur() {
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused
(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  ;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (0 ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  route(p, S);
  ;
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  run_phase<false, BIG>(p, S, xbuf);
  ;
  run_phase<true, BIG>(p, S, xbuf);
  ;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  __syncthreads();
  ;
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float rw = p.topk_w[tk * 8 + s], r = rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += __fmul_rn(r, v.x) * rw; acc[4 * i + 1] += __fmul_rn(r, v.y) * rw; acc[4 * i + 2] += __fmul_rn(r, v.z) * rw; acc[4 * i + 3] += __fmul_rn(r, v.w) * rw;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
  ;
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t fused_smem_bytes() {
  size_t base = ((sizeof(fused::Smem) + 127) / 128) * 128;
  size_t xa = (size_t)3 * fused::UNIT_BYTES + (8 > 8 ? (size_t)fused::NW * 8 * fused::X1P * 2 : 0);
  size_t xb = (size_t)fused::NSF * fused::UNIT_BYTES + 2 * (size_t)fused::FT_T * fused::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  fused::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
  p.wAs = nullptr; p.wBs = nullptr;
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + fused::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.mfl = nullptr;
  p.ybuf = p.ss + fused::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = fused_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(fused::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(fused::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e1;
    (void)e0;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  
  if (p.M >= 64) fused::moe_fused<true><<<(int)grid, fused::NTL, sm, st>>>(p);
  else
  fused::moe_fused<false><<<(int)grid, fused::NTL, sm, st>>>(p);
}
''',
'tiny': r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
namespace fused {
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 8, NT = NW * 32;
constexpr int NTL = NT + (0 ? 64 : 1 ? 32 : 0);
constexpr int NRB = 1 ? 4 : 2;
constexpr int NCH = 64 / NW;
constexpr int SK_T = 8;
constexpr int RED_W = 8 > 8 ? 8 : 4;
static_assert(!1 || 8 == 8, "FUSED_WS assumes single-tile skinny jobs");
constexpr int FT_T = 64;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * 4; return (1 && (!1 || 0) && 1 && 1 && 8 == 8 && !0 && !0) ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(3 <= 7 && 3 <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int XP_SK = HD + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr int NST = 3;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
};
struct Smem {
  uint32_t lut[256];
  float red[NRB][NW][32][RED_W];
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[4];
  uint64_t bars[12];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}



__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}





extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}

__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = ((tid) >> 5);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
}






__device__ __forceinline__ int fat_cost(int cnt) {
  int nt = (cnt + 7) >> 3;
  int c = 22 + 8 * nt;
  return c < 32 ? 32 : c;
}
struct UnitIter {
  int j, nj, njF, ubs, rbs, ul, uh;
  long long Jc, lo, hi;
  __device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
  __device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
  __device__ bool seek(const Smem& S) {
    while (j < nj && Jc < hi) {
      int c = cost(S, j), n = count(j);
      long long a = lo - Jc, b = hi - Jc;
      int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
      int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
      if (l < h) { ul = l; uh = h; return true; }
      Jc += (long long)c * n;
      ++j;
    }
    j = nj;
    return false;
  }
  __device__ bool next(const Smem& S, int u, int& jn, int& un) {
    if (u + 1 < uh) { jn = j; un = u + 1; return true; }
    Jc += (long long)cost(S, j) * count(j);
    ++j;
    if (seek(S)) { jn = j; un = ul; return true; }
    return false;
  }
};
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" "" " [%0], [%1], %2, [%3]" "" ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) : "memory");
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
constexpr int X1P = 512 + 8;


constexpr int NSF = 3;







template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};




__device__ void early_issue(const Params& p, Smem& S) {
  return;
  if (S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(1, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}
static_assert(!1 || !2 || 2 <= 4, "FUSED_WSBLK must not exceed FUSED_WSNR");
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = ((tid) >> 5);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < 2 && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % 3;
    mbar_wait(bars + sl, (uint32_t)((q / 3) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + 3 < N) ws_issue(p, S, q + 3, nA, S.wsr[0], S.wsr[2], ring);
      if (!(2 && PB && i >= nU - 2)) mbar_arrive1(S.wsrf + bb);
    }
  }
  if (PB && warp < 2 && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % 3;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < 3 && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (1 && 2) ? N - min(2, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!0 && !1 && lane == 0 && q + 3 < N) {
      mbar_wait(S.wse + q % 3, (uint32_t)((q / 3) & 1));
      ws_issue(p, S, q + 3, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16((__fdividef((gt), (1.f + __expf(-gt))) * up)));
        }
      }
      if (q == nA - 1) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
}
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? 40 : 40) : (PB ? 40 : 40);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  if (nF > 0) __trap();
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = 1 || njF == 0;
    }
  }
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
}
__device__ __forceinline__ float* ss_cur() {
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  do {} while (0);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < 3; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, 1 ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
    if (ln == 0) {
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(2, v1 - v0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" "" " [%0], [%1], %2, [%3]" "" ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (0 ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  route(p, S);
  do {} while (0);
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  run_phase<false, BIG>(p, S, xbuf);
  do {} while (0);
  run_phase<true, BIG>(p, S, xbuf);
  do {} while (0);
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  do {} while (0);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float rw = wvp[s], r = rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float rw = p.topk_w[tk * 8 + s], r = rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += __fmul_rn(r, v.x) * rw; acc.y += __fmul_rn(r, v.y) * rw; acc.z += __fmul_rn(r, v.z) * rw; acc.w += __fmul_rn(r, v.w) * rw;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
  do {} while (0);
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t fused_smem_bytes() {
  size_t base = ((sizeof(fused::Smem) + 127) / 128) * 128;
  size_t xa = (size_t)3 * fused::UNIT_BYTES + (8 > 8 ? (size_t)fused::NW * 8 * fused::X1P * 2 : 0);
  size_t xb = (size_t)fused::NSF * fused::UNIT_BYTES + 2 * (size_t)fused::FT_T * fused::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  fused::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
  p.wAs = nullptr; p.wBs = nullptr;
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + fused::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + fused::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = fused_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(fused::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  
  fused::moe_fused<false><<<(int)grid, fused::NTL, sm, st>>>(p);
}
''',
}

def _ext(defines=None):
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DFUSED_DQ7=1" not in defines:
        defines = defines + ("-DFUSED_DQ7=1",)
    if defines not in _EXTS:
        src = _STREAM_SOURCES["tiny" if "@tiny" in defines else "wgs6" if "-DFUSED_WGS=1" in defines and "-DFUSED_SC6W=1" in defines else "wgs8" if "-DFUSED_WGS=1" in defines else "fallback"]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _EXTS[defines] = load_inline(
            name="fused_experts_" + hashlib.sha1((src + CPP_SRC + repr(defines)).encode()).hexdigest()[:16],
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["fused_run"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],

            verbose=False,
        )
    return _EXTS[defines]


def _scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  
            for b, o in outb.items():
                if DQ7:

                    
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28   
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_DQ3_SRC = [[6, 7, 8, 15, 22, 23, 24, 31], [28, 29, 30, 5, 12, 13, 14, 21], [25, 26, 27, 2, 9, 10, 11, 18], [4, 0, 1, 3, 20, 16, 17, 19]]


def _stored_pos_dq3():
    # Bit b of the code in half `up` of register R is stored at this word bit; dq4 decodes this placement.
    pos = {(R, up, b): _DQ3_SRC[R][4 * up + b] for R in range(4) for up in range(2) for b in range(4)}
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos_dq3()


def _split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf, rows):
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  
    s = s.permute(0, 3, 2, 5, 4, 1)  
    return s.contiguous().view(-1)


def _sc6_ok(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_unit(s):
    nblk = s.shape[0]
    v = s.view(nblk, 8, 32, 16).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    planes = [torch.stack([(v[..., 4 * w + n] << 2) | ((v[..., 12 + n] >> (2 * w)) & 3) for n in range(4)], -1).to(torch.uint8) for w in range(3)]
    return torch.stack(planes, 1).reshape(nblk, 3072).contiguous()


def _sc6_wgs(s):
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _fat_order(codes, scales):
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _unit_order(codes, scales, sc6=False):
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    if sc6:
        s = _sc6_unit(s)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows, sc6=False):
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _main_defines(sfx):
    if not sfx and "-DFUSED_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES


def _wgs_on():
    return any("-DFUSED_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES))


def stream_prepare(weights, prepare_tiny=True):
    import time as _time
    _t0 = _time.time()
    dev = weights["w13"].device
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    I = weights["w13"].shape[1] // 2   
    H = weights["w2"].shape[1]         
    assert I == HIDDEN and H == HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16  
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  

    
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sc6 = bool(prmt) and _sc6_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sc6w, sc6s = sc6 and SC6_WGS and _wgs_on(), sc6 and SC6_SKINNY
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))

    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {

        

        

        
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b, sc6s) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b, sc6s) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _wgs_on():  
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA), sc6w) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, sc6w) for e in range(lo, lo + cnt)]))
    state["sfx"] = ("-DFUSED_PRMTSC=1",) if prmt else ()
    state["sfxm"] = state["sfx"] + (("-DFUSED_SC6W=1",) if sc6w else ())
    state["sfxs"] = state["sfx"] + (("-DFUSED_SC6S=1",) if sc6s else ())
    mods = [tuple(_main_defines(state["sfx"])) + state["sfxm"]]
    if prepare_tiny:
        mods.append(tuple(TINY_DEFINES) + state["sfxs"])
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_ext, mods))
    torch.cuda.synchronize()
    return state


def _make_scratch(dev):
    return [torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]


def stream_kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    sfx = state.get("sfx", ())
    sfxm, sfxs = state.get("sfxm", sfx), state.get("sfxs", sfx)
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfxs)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfxm)
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.fused_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


import ctypes as _C
import threading as _ContextThreading

_CONTEXT_TLS = _ContextThreading.local()
_CONTEXT_API = None


def _context_api():
    global _CONTEXT_API
    if _CONTEXT_API is None:
        api = _C.CDLL("libcuda.so.1")
        for name, args in (
            ("cuCtxGetCurrent", [_C.POINTER(_C.c_void_p)]),
            ("cuCtxGetDevice", [_C.POINTER(_C.c_int)]),
            ("cuDeviceGet", [_C.POINTER(_C.c_int), _C.c_int]),
            ("cuDevicePrimaryCtxRetain", [_C.POINTER(_C.c_void_p), _C.c_int]),
            ("cuCtxSetCurrent", [_C.c_void_p]),
        ):
            function = getattr(api, name)
            function.argtypes, function.restype = args, _C.c_int
        _CONTEXT_API = api
    return _CONTEXT_API


def _context_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA driver status {status}")


def _bind_context(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CONTEXT_TLS, "device", None) == index:
        return
    api = _context_api()
    context = _C.c_void_p()
    _context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")
    current_device = _C.c_int(-1)
    if context.value:
        _context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")
    if not context.value or current_device.value != index:
        device, primary = _C.c_int(), _C.c_void_p()
        _context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")
        _context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")
        _context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")
    _CONTEXT_TLS.device = index


TINY_DEFINES = tuple(TINY_DEFINES) + ('@tiny',)
TINY_MAX_M = 3

def prepare(weights):
    n = 32
    args = (weights["w13"][:n], weights["w13_sf"][:n], weights["w13_gs"][:n],
            weights["w2"][:n], weights["w2_sf"][:n], weights["w2_gs"][:n], weights["post_norm_w"])
    # Both layouts are lossless NVFP4 permutations. No input-dependent state is prepared.
    # The small path decodes a block scale byte b as b * 16 + 0x5C00, exact for 0x08..0x7E only (the test of vjeux's PRMT scales). For any other byte (zero, subnormal, NaN, negative)
    # it is off and every token count takes the stream path, whose table decode is exact for all 256 bytes.
    small = prepare_experts(*args) if _scales_prmt_exact(args[1], args[4]) else None
    stream = stream_prepare(weights, prepare_tiny=small is None)
    if small is not None:
        dev = weights["w13"].device
        # Scratch readiness is reset by the kernel after every invocation.
        small["ready_ss"] = torch.zeros(512, dtype=torch.float32, device=dev)
        small["a2"] = torch.full((256, HIDDEN), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
        small["gctl"] = torch.zeros(2, dtype=torch.int32, device=dev)
    return {"small": small, "stream": stream}


def kernel_fn(data, state):
    _bind_context(data["hidden_states"])
    M = data["hidden_states"].shape[0]
    # Range dispatch also covers token counts between the benchmark shapes.
    if 1 <= M <= 32 and state["small"] is not None:
        return experts(data["hidden_states"], data["topk_weights"], data["topk_ids"], state["small"])
    return stream_kernel_fn(data, state["stream"])
