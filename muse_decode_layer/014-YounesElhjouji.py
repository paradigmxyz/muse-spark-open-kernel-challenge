# okc: problem=muse_decode_layer
# SPDX-License-Identifier: Apache-2.0
# Portions Copyright vjeux, licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions Copyright 2026 alygg77.
# Portions Copyright 2026 team keell0renz (Bohdan Agarkov).
# Portions derived from keell0renz/muse-open-kernel-challenge, licensed under Apache 2.0.
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com. This attribution is retained under the Apache License 2.0.
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy at www.apache.org/licenses/LICENSE-2.0 .
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.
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
# Source text shared by several of the CUDA sources below: each run of lines is stored once and joined back
# into every source that contains it, so each source string is exactly what it was.

from __future__ import annotations

# Text that several native sources share, stored once; each source below is a concatenation that
# evaluates to its full text.
_SHARED_SOURCE_0 = r'''__device__ __forceinline__ void wgmma_qk(float (&s)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]), "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]), "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]), "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd), "r"(acc));
}
__device__ __forceinline__ void wgmma_pv(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
__device__ __forceinline__ void wgmma_qk0(float (&s)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 0, 1, 1;\n"
    : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]), "=f"(s[6]), "=f"(s[7]), "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]), "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15]), "=f"(s[16]), "=f"(s[17]), "=f"(s[18]), "=f"(s[19]), "=f"(s[20]), "=f"(s[21]), "=f"(s[22]), "=f"(s[23]), "=f"(s[24]), "=f"(s[25]), "=f"(s[26]), "=f"(s[27]), "=f"(s[28]), "=f"(s[29]), "=f"(s[30]), "=f"(s[31]), "=f"(s[32]), "=f"(s[33]), "=f"(s[34]), "=f"(s[35]), "=f"(s[36]), "=f"(s[37]), "=f"(s[38]), "=f"(s[39]), "=f"(s[40]), "=f"(s[41]), "=f"(s[42]), "=f"(s[43]), "=f"(s[44]), "=f"(s[45]), "=f"(s[46]), "=f"(s[47]), "=f"(s[48]), "=f"(s[49]), "=f"(s[50]), "=f"(s[51]), "=f"(s[52]), "=f"(s[53]), "=f"(s[54]), "=f"(s[55]), "=f"(s[56]), "=f"(s[57]), "=f"(s[58]), "=f"(s[59]), "=f"(s[60]), "=f"(s[61]), "=f"(s[62]), "=f"(s[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
__device__ __forceinline__ void wgmma_pvb(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
__device__ __forceinline__ void wgmma_pv8(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
__device__ __forceinline__ void wgmma_qk64_0(float (&s)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1;\n"
    : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]), "=f"(s[6]), "=f"(s[7]), "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]), "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15]), "=f"(s[16]), "=f"(s[17]), "=f"(s[18]), "=f"(s[19]), "=f"(s[20]), "=f"(s[21]), "=f"(s[22]), "=f"(s[23]), "=f"(s[24]), "=f"(s[25]), "=f"(s[26]), "=f"(s[27]), "=f"(s[28]), "=f"(s[29]), "=f"(s[30]), "=f"(s[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
__device__ __forceinline__ void wgmma_qk64_1(float (&s)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
    : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}
template <int N> __device__ __forceinline__ void fence_f(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_r(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i]) :: "memory");
}
'''
_SHARED_SOURCE_1 = r'''  };
  auto mid = [&](const int i) {
    wait_data(i + 1);
    wait_v16(i);
    turn();
    issue_qk(i + 1);
    issue_pv(i);
    wg_commit();
    pass();
    settle();
    release(i + 1);
    release16(i);
  };
  for (int sg = 0; sg < nseg; sg++) {
    const int b = segt[2 + sg * 8], rank = segt[6 + sg * 8], nc = segt[7 + sg * 8];
    const int q0 = segt[8 + sg * 8], q1 = segt[9 + sg * 8], t = tid - 256;
    for (int pr = q0 + (t >> 3); pr < q1; pr += 32) {
      const int tok0 = b * 8 + ((pr & 63) >> 3), head0 = (pr >> 6) * 8 + (pr & 7);
      const __nv_bfloat16 *ga = g_qkv + (size_t)tok0 * (size_t)g_sqkv + 20 * 64 + head0 * 64 + (t & 7) * 8;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(ga));
    }
  }
  for (int sg = 0; sg < nseg; sg++) {
    const int b = segt[2 + sg * 8], tb = segt[3 + sg * 8], ntiles = segt[4 + sg * 8], n = segt[5 + sg * 8];
    const int rank = segt[6 + sg * 8];
    const bool final_seg = sg == nseg - 1;
    const int seq = n - 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int ks = i >> 2, ii = i & 3;
      const int row = rA + (ii & 1) * 8, col = ks * 32 + (ln & 3) * 4 + (ii >> 1) * 16;
      qa[i] = *(const uint32_t *)(q8 + ((size_t)(b * 8 + (row >> 3)) * 16 + h * 8 + (row & 7)) * 64 + col);
    }
    {
      const __nv_bfloat16 *qkv = g_qkv;
      float v[8][4];
      float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int ks = i >> 2, ii = i & 3;
        const int row = rA + (ii & 1) * 8, col = ks * 32 + (ln & 3) * 4 + (ii >> 1) * 16;
        const uint2 w = *(const uint2 *)(qkv + (size_t)(b * 8 + (row >> 3)) * (size_t)g_sqkv + (h * 8 + (row & 7)) * 64 + col);
        v[i][0] = __uint_as_float(w.x << 16); v[i][1] = __uint_as_float(w.x & 0xFFFF0000u);
        v[i][2] = __uint_as_float(w.y << 16); v[i][3] = __uint_as_float(w.y & 0xFFFF0000u);
        const float s2 = v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2] + v[i][3] * v[i][3];
        if (ii & 1) ss1 += s2; else ss0 += s2;
      }
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1); ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
      const float i0 = rsqrtf(ss0 / 64.f + 1e-5f), i1 = rsqrtf(ss1 / 64.f + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float m = (i & 1) ? i1 : i0;
        uint16_t lo2, hi2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo2) : "f"((v[i][1] * m) * c), "f"((v[i][0] * m) * c));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi2) : "f"((v[i][3] * m) * c), "f"((v[i][2] * m) * c));
        qa[i] = (uint32_t)lo2 | ((uint32_t)hi2 << 16);
      }
    }
#pragma unroll
'''
_SHARED_SOURCE_2 = r'''    if ((int)blockIdx.x < 2 * batch) {
      const int bq = blockIdx.x >> 1, tk = bq * 8 + (blockIdx.x & 1) * 4 + warp;
      const int gh = ln >> 4, d = (ln & 15) * 4;
      const __nv_bfloat16 *base = g_qkv + (size_t)tk * (size_t)g_sqkv;
      const uint2 kw = *(const uint2 *)(base + 16 * 64 + gh * 64 + d);
      const uint2 vw = *(const uint2 *)(base + 18 * 64 + gh * 64 + d);
      const int row = g_loc[tk];
      const float k0 = __uint_as_float(kw.x << 16), k1 = __uint_as_float(kw.x & 0xFFFF0000u);
      const float k2 = __uint_as_float(kw.y << 16), k3 = __uint_as_float(kw.y & 0xFFFF0000u);
      float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float inv = rsqrtf(ss / 64.f + 1e-5f);
      uint16_t a01, a23, b01, b23;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a01) : "f"(round_bf(k1 * inv)), "f"(round_bf(k0 * inv)));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a23) : "f"(round_bf(k3 * inv)), "f"(round_bf(k2 * inv)));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b01) : "f"(__uint_as_float(vw.x & 0xFFFF0000u)), "f"(__uint_as_float(vw.x << 16)));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b23) : "f"(__uint_as_float(vw.y & 0xFFFF0000u)), "f"(__uint_as_float(vw.y << 16)));
      *(uint32_t *)(kc + (size_t)row * 128 + gh * 64 + d) = (uint32_t)a01 | ((uint32_t)a23 << 16);
      *(uint32_t *)(vc + (size_t)row * 128 + gh * 64 + d) = (uint32_t)b01 | ((uint32_t)b23 << 16);
      __threadfence();
      bar_sync(5, 128);
'''
_SHARED_SOURCE_3 = r'''__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void cpa16h(uint32_t d, const void *s, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(d), "l"(s), "l"(pol) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void *s, uint32_t n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(d), "l"(s), "r"(n) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
'''
_SHARED_SOURCE_4 = r'''#define SST 32
#define SSN (32 * SST)
#define SSI(q) ((((q) >> 3) * SST) + ((q) & 7))

__device__ __forceinline__ void ld16(uint4& v, const void* p) {
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
template <int SEL>
__device__ __forceinline__ uint32_t prmt(uint32_t a) {
  uint32_t r; asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r;
}
__device__ __forceinline__ void decode(uint32_t w, uint32_t sa, uint32_t sb, uint32_t* a) {
  const uint32_t M = 0x81C081C0;
  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;
  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);
  a[0] = as32(__hmul2(as2(r0), as2(sa)));
  a[1] = as32(__hmul2(as2(r1), as2(sb)));
  a[2] = as32(__hmul2(as2(r2), as2(sa)));
  a[3] = as32(__hmul2(as2(r3), as2(sb)));
}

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
__device__ __forceinline__ uint32_t scale2(uint32_t b) {
  return b * 0x10u + 0x5C005C00u;
}
'''
_SHARED_SOURCE_5 = r'''    float4* rs = (float4*)(red + s * (S * 8 * 32));
#pragma unroll
    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    __syncwarp();
    if (t == 0) mbar_arrive(su32(&doneb[s]));
  }
}
template <int S>
__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  const int end = first + cnt, ra = b * 8 + r;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;
    }
    const int i0 = first + n * 8 + c2 * 2;
    const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;
    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
  }
}
template <int S>
'''
_SHARED_SOURCE_6 = r'''  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "l"(da), "l"(db), "r"(scd));
}
'''
_SHARED_SOURCE_7 = r'''}
template <int S>
__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf, float (&ns)[2][2]) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  int end = first + cnt;
  const int row = b * 16 + r;
  const float f0 = nw[row], f1 = nw[row + 8];
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;
    }
    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;
    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];
    const int i0 = first + n * 8 + c2 * 2;
    if (i0 < end) {
      const int q = list[i0];
      float* o = y32 + (long)q * 4096;
      o[row] = c[0]; o[row + 8] = c[2];
      ns[n][0] += p0;
    }
    if (i0 + 1 < end) {
      const int q = list[i0 + 1];
      float* o = y32 + (long)q * 4096;
      o[row] = c[1]; o[row + 8] = c[3];
      ns[n][1] += p1;
    }
  }
}
'''
_SHARED_SOURCE_8 = r'''  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {
    float ssv[8]; float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * SST + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }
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
'''
_SHARED_SOURCE_9 = r'''#ifndef ROUTE_IDS_PUBLISHED
#define ROUTE_IDS_PUBLISHED
__device__ __forceinline__ bool route_ids_published(const int* g, int T) {
  int e = 0, f = -1;
  if (T >= 1 && T <= 32) {
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(e) : "l"(g + 2 + 2 * T) : "memory");
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(g + 3 + 2 * T) : "memory");
  }
  const int e0 = __shfl_sync(0xffffffffu, e, 0);
  return __all_sync(0xffffffffu, f == e && e == e0);
}
#endif
template <int S, int TokenTiles>
__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                       const char* zero, const GS& gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,
                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl) {
  const int th = threadIdx.x, u = th >> 5, tl = th & 31;
  __shared__ int epS;
'''
_SHARED_SOURCE_10 = r'''}
__device__ __forceinline__
uint4 epi_math(float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7, float inv, uint4 gv, unsigned gmask) {
  float a8[8] = {c0 * inv, c1 * inv, c2 * inv, c3 * inv, c4 * inv, c5 * inv, c6 * inv, c7 * inv};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += a8[i] * a8[i];
  ss += __shfl_xor_sync(gmask, ss, 1);
  ss += __shfl_xor_sync(gmask, ss, 2);
  ss += __shfl_xor_sync(gmask, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162 *g2 = (const __nv_bfloat162 *)&gv;
  __nv_bfloat162 y[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float g0 = __bfloat162float(g2[i].x), g1 = __bfloat162float(g2[i].y);
    float y0_ = (a8[2 * i] * rs) * SIGF(g0), y1_ = (a8[2 * i + 1] * rs) * SIGF(g1);
    y0_ = (y0_ != y0_) ? 0.f : y0_; y1_ = (y1_ != y1_) ? 0.f : y1_;
    y[i] = __floats2bfloat162_rn(y0_, y1_);
  }
  uint4 u;
  u.x = *(uint32_t *)&y[0];
  u.y = *(uint32_t *)&y[1];
  u.z = *(uint32_t *)&y[2];
  u.w = *(uint32_t *)&y[3];
  return u;
}
'''
_SHARED_SOURCE_11 = r'''  if (th < 32) {
    const int c = cnt[th], npc = (c + 8 * TokenTiles - 1) >> (2 + TokenTiles);
    const int wf = TokenTiles == 1 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST;
    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * TokenTiles) <= 8 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST) : 0;
    int ps = c, pn = npc, cs = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);
      if (th >= d) { ps += a_; pn += b_; cs += e_; }
    }
    const int cs_in = cs;
    ps -= c; pn -= npc; cs -= own;
    off[th] = ps;
    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * TokenTiles) {
      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * TokenTiles; pass[3 * (pn + q) + 2] = rest < 8 * TokenTiles ? rest : 8 * TokenTiles;
'''
_SHARED_SOURCE_12 = r'''  };
  auto issue_qk = [&](const int nx) {
    const uint32_t kt = ring + ((gb + nx) % 4) * 16384;
    wgmma_qk0(s, qa[0], qa[1], qa[2], qa[3], mkdesc(kt + h * 64, 16, 1024));
    wgmma_qk(s, qa[4], qa[5], qa[6], qa[7], mkdesc(kt + h * 64 + 32, 16, 1024), 1);
  };
  auto wait_data = [&](const int nx) {
    mbar_wait(bar_full + 8 * ((gb + nx) % 4), ((gb + nx) / 4) & 1);
    fence_async_smem();
  };
  auto wait_v16 = [&](const int i) {
    mbar_wait(bar_full16 + 8 * ((gb + i) % NV), ((gb + i) / NV) & 1);
    fence_async_smem();
  };
  auto release16 = [&](const int i) {
    __syncwarp();
    if (ln == 0) mbar_arrive(bar_empty16 + 8 * ((gb + i) % NV));
  };
  auto release = [&](const int nx) {
    __syncwarp();
    if (ln == 0) mbar_arrive(bar_empty + 8 * ((gb + nx) % 4));
  };
  auto turn = [&]() {
    bar_sync(bar_me, 256);
    fence_f(o);
'''
_SHARED_SOURCE_13 = r'''    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
'''
_SHARED_SOURCE_14 = r'''    int s = j % EXPERT_RING_STAGES;
    mbar_wait(su32(&fullb[s]), (j / EXPERT_RING_STAGES) & 1);
#if EXPERT_COMPRESSED_SCALES
    static_assert(S == 8, "the paired 5-bit scale layout is for 8 consumer warps");
    const char* ub = ring + s * EXPERT_WEIGHT_TILE_BYTES;
    const char* wg = ub + u * 4480 + t * 16;
    const char* wl = wg;
    const uint32_t* sp = (const uint32_t*)(ub + u * 4480 + 4096) + 3 * t;
    const uint32_t sq[3] = {sp[0], sp[1], sp[2]};
    const uint32_t Kc = *(const uint32_t*)(ub + 35840 + u * 4);
#else
    const char* wg = ring + s * EXPERT_WEIGHT_TILE_BYTES + (w0 >> 3) * 4608 + t * 16;
    const char* wl = wg + (w0 & 7) * 512;
    uint4 qs = *(const uint4*)(wg + 4096);
    uint32_t sw[4] = {qs.x, qs.y, qs.z, qs.w};
    if (S == 16 && (u & 1)) { sw[0] = qs.z; sw[1] = qs.w; }
#endif
'''
_SHARED_SOURCE_15 = r'''    }
    if (th == 31) tab[0] = pn + npc;
    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);
    if (th == 0) dl[0] = T_;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      const int lo_ = (int)((long)blockIdx.x * ((long)T_ << (9 - f)) / 132);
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
'''
_SHARED_SOURCE_16 = r'''  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; if (M >= 1 && M <= 32) atomicAdd(gctl + 2 + 2 * M, 1); } }
  if (th >= 256 && np > 0) {
    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];
    uint4* ao = (uint4*)a;
    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);
  for (it += G; fin_ok && it < M * 4; it += G) {
    tk = it >> 2; col = (it & 3) * 1024 + th * 4;
#pragma unroll
'''
_SHARED_SOURCE_17 = r'''#if EXPERT_COMPRESSED_SCALES
      const uint32_t T = (((wi % 3) ? (sq[wi / 3] >> (5 * (wi % 3))) : sq[wi / 3]) & 0x001F001Fu) * 16u + Kc;
#else
      uint32_t sv = sw[wi >> 1];
      uint32_t sa = scale2((wi & 1) ? prmt<0x4242>(sv) : prmt<0x4040>(sv));
      uint32_t sb = scale2((wi & 1) ? prmt<0x4343>(sv) : prmt<0x4141>(sv));
#endif
      uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t a[4];
#if EXPERT_COMPRESSED_SCALES
        decode2(wd[k], T, a);
#else
        decode(wd[k], sa, sb, a);
#endif
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint4& v = xv[n][2 * wi + (k >> 1)];
          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;
'''
_SHARED_SOURCE_18 = r'''  const uint32_t sraw = su32(smem_raw);
  const uint32_t sbase = (sraw + 1023) & ~1023u;
  uint8_t *sptr = smem_raw + (sbase - sraw);
  const uint32_t ring = sbase, vring = sbase + 4 * 16384, v16 = sbase + V16_OFF, ones = sbase + ONES_OFF, sidx = sbase + IDX_OFF;
  const uint32_t bar_full = sbase + BAR_OFF, bar_empty = bar_full + 8 * 4, bar_fullv = bar_empty + 8 * 4,
                 bar_emptyv = bar_fullv + 8 * 4, bar_idx = bar_emptyv + 8 * 4;
  const uint32_t bar_full16 = bar_idx + 8 * NIDX, bar_empty16 = bar_full16 + 8 * NV;
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, ln = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  volatile int *segt = (volatile int *)(sptr + SEG_OFF);
'''
_SHARED_SOURCE_19 = r'''        pn_ = __popc(pm_ & ((2u << tl) - 1u)); np_ = __popc(pm_);
      } else {
        fcnt[tl] = 0;
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);
        __syncwarp();
        const int c_ = fcnt[tl], npc_ = (c_ + 7) >> 3;
        pn_ = npc_;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, pn_, d); if (tl >= d) pn_ += b_; }
        np_ = __shfl_sync(0xffffffffu, pn_, 31);
      }
      const long TC_ = 2048L * np_;
      const int lo_ = (int)((long)blockIdx.x * TC_ / 132), hi_ = (int)((long)(blockIdx.x + 1) * TC_ / 132);
'''
_SHARED_SOURCE_20 = r'''template <bool MASK>
__device__ __forceinline__ void softmax_tile(const float (&s)[64], uint32_t (&p2)[32], float c, int cut0, int cut1) {
#pragma unroll
  for (int jj = 0; jj < 16; jj++) {
    const int col = 8 * jj;
    const float v0 = (!MASK || col <= cut0) ? s[4 * jj] : -INFINITY;
    const float v1 = (!MASK || col + 1 <= cut0) ? s[4 * jj + 1] : -INFINITY;
    const float v2 = (!MASK || col <= cut1) ? s[4 * jj + 2] : -INFINITY;
    const float v3 = (!MASK || col + 1 <= cut1) ? s[4 * jj + 3] : -INFINITY;
    p2[2 * jj] = bt_pack((v0), (v1), c);
    p2[2 * jj + 1] = bt_pack((v2), (v3), c);
  }
'''
_SHARED_SOURCE_21 = r'''    uint32_t bad_ = 0;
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
'''
_SHARED_SOURCE_22 = r'''__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(b),
      "r"(par)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory");
}
'''
_SHARED_SOURCE_23 = r'''constexpr int IDX_OFF = ONES_OFF + 2048;
constexpr int BAR_OFF = IDX_OFF + NIDX * 512;
constexpr int SEG_OFF = (BAR_OFF + 8 * (2 * 4 + 2 * 4 + NIDX + 2 * NV) + 16 + 15) & ~15;
constexpr int SMEM_USED = SEG_OFF + 4 * (2 + 8 * MAXSEG) + 16;
constexpr int SMEM_ALLOC = SMEM_USED + 1024;
__device__ __forceinline__ uint32_t su32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n));
}
'''
_SHARED_SOURCE_24 = r'''              uint8_t *kc, uint8_t *vc,
              const int *__restrict__ pt, int max_pages, const int *__restrict__ seqlens,
              __nv_bfloat16 *__restrict__ out, float *__restrict__ wso, float *__restrict__ wsl,
              float *__restrict__ wsm, int *__restrict__ cnt, int batch, int nsplit, int nslot, float c, float vscale
              , const __nv_bfloat16 *__restrict__ g_qkv, long long g_sqkv
              , const long long *__restrict__ g_loc
              ) {
  extern __shared__ uint8_t smem_raw[];
'''
_SHARED_SOURCE_25 = r'''#ifndef ROUTE_IDS_PUBLISHED
#define ROUTE_IDS_PUBLISHED
__device__ __forceinline__ bool route_ids_published(const int* g, int T) {
  int e = 0, f = -1;
  if (T >= 1 && T <= 32) {
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(e) : "l"(g + 2 + 2 * T) : "memory");
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(g + 3 + 2 * T) : "memory");
  }
  const int e0 = __shfl_sync(0xffffffffu, e, 0);
  return __all_sync(0xffffffffu, f == e && e == e0);
}
#endif
'''
_SHARED_SOURCE_26 = r'''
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
'''
_SHARED_SOURCE_27 = r'''      (const uint8_t *)qkv.data_ptr(), (uint8_t *)kc.data_ptr(), (uint8_t *)vc.data_ptr(),
      (const int *)pt.data_ptr(), (int)pt.size(1), (const int *)seqlens.data_ptr(),
      (__nv_bfloat16 *)out.data_ptr(), (float *)wso.data_ptr(), (float *)wsl.data_ptr(), (float *)wsm.data_ptr(),
      (int *)cnt.data_ptr(), (int)batch, (int)nsplit, (int)nslot, (float)c, (float)vscale,
      (const __nv_bfloat16 *)qkv.data_ptr(), (long long)sqkv, (const long long *)loc.data_ptr());
}
'''
_SHARED_SOURCE_28 = r'''  if (nseg == 2) {
    const int t = tid - 256;
    const int bb0 = segt[2], bb1 = segt[10], nc0 = segt[7], nc1 = segt[15];
    const int qa0 = segt[8], qa1 = segt[16], n0 = segt[9] - qa0, nn = n0 + segt[17] - qa1;
    uint4 gv0 = make_uint4(0u, 0u, 0u, 0u);
    if ((t >> 3) < nn) {
      const int s1 = (t >> 3) >= n0, bq_ = s1 ? bb1 : bb0, pr = (s1 ? qa1 : qa0) + (t >> 3) - (s1 ? n0 : 0);
      const int tok0 = bq_ * 8 + ((pr & 63) >> 3), head0 = (pr >> 6) * 8 + (pr & 7);
'''
_SHARED_SOURCE_29 = r'''  for (int ph = 0; ph < 2; ++ph) {
    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;
    const char* W = ph ? W2 : W13;
    const long eb = ph ? eb2 : eb13;
    const char* in = ph ? a : x;
    char* out = ph ? y : (char*)a;
    const int div = ph ? 0 : 3;
    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];
    const int c = blockIdx.x, lo = (int)((long)c * TC / 132), hi = (int)((long)(c + 1) * TC / 132);
'''
_SHARED_SOURCE_30 = r'''  a.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = page_table.data_ptr<int>();
  a.cache_loc = (const long long*)cache_loc.data_ptr<int64_t>();
  a.kc = (const uint8_t*)k_cache.data_ptr(); a.vc = (const uint8_t*)v_cache.data_ptr();
  a.kcw = (uint8_t*)k_cache.data_ptr(); a.vcw = (uint8_t*)v_cache.data_ptr();
  a.inv_freq = inv_freq.data_ptr<float>();
  a.out = (__nv_bfloat16*)out.data_ptr();
'''
_SHARED_SOURCE_31 = r'''          }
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
'''
_SHARED_SOURCE_32 = r'''    }
    if (tid == 256 && nn > 0) {
      const bool w0 = n0 > 0, w1 = nn > n0;
      int p0 = nc0, p1 = nc1;
      do {
        if (w0) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(p0) : "l"(cnt + bb0 * 1) : "memory");
        if (w1) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(p1) : "l"(cnt + bb1 * 1) : "memory");
      } while (p0 < nc0 || p1 < nc1);
    }
    bar_sync(3, 256);
'''
_SHARED_SOURCE_33 = r'''__device__ __forceinline__ void e4m3x4_to_bf16s(uint32_t w, uint32_t &a, uint32_t &b) {
  uint32_t xa, xb, ta, tb;
  asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(xa) : "r"(w));
  asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(xb) : "r"(w));
  asm("mad.lo.u32 %0, %1, 16, 0;" : "=r"(ta) : "r"(xa));
  asm("mad.lo.u32 %0, %1, 16, 0;" : "=r"(tb) : "r"(xb));
  a = ta & 0x87F087F0u;
  b = tb & 0x87F087F0u;
'''
_SHARED_SOURCE_34 = r'''    int ptk0 = 0, ptk1 = 0;
    if (tid == 256) {
      ptk0 = atomicAdd(cnt + (batch + bb0) * 1, 1);
      ptk1 = atomicAdd(cnt + (batch + bb1) * 1, 1);
    }
    for (int j = t >> 3; j < nn; j += 32) {
      const bool valid = true;
      const int s1 = j >= n0;
      const int b = s1 ? bb1 : bb0, nc = s1 ? nc1 : nc0, pair = (s1 ? qa1 : qa0) + j - (s1 ? n0 : 0);
'''
_SHARED_SOURCE_35 = r'''    int ptk2 = 0;
    if (tid == 256) ptk2 = atomicAdd(cnt + (batch + b) * 1, 1);
    for (int pair = q0 + (t >> 3); pair < q1; pair += 32) {
      const bool valid = true;
      const int kv = pair >> 6, row = pair & 63, d0 = (t & 7) * 8;
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = 0.f;
'''
_SHARED_SOURCE_36 = r'''      if (tl == 0) {
        int C = C0;
        for (int p = p0; p < np && C < hi; ++p) {
          int e = pass[3 * p];
          const char* we = W + (long)e * eb;
          RANGE(p, C, {
            for (; b < bend; ++b, ++j) {
              if (j < nfast) continue;
              int s = j % EXPERT_RING_STAGES;
'''
_SHARED_SOURCE_37 = r'''#define RANGE(p, C, ...) { int w_ = pass[3 * (p) + 2] <= 8 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; \
    if (a_ < z_) { int b = DIVW(a_ - (C) + w_ - 1, w_), bend = DIVW(z_ - (C) + w_ - 1, w_); __VA_ARGS__ } (C) = C1; }
'''
_SHARED_SOURCE_38 = r'''__device__ __forceinline__ unsigned cvt_f16x2(unsigned v16) {
  unsigned r; asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(v16)); return r;
}
__device__ __forceinline__ unsigned pack_f16(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *(unsigned*)&h; }
'''
_SHARED_SOURCE_39 = r'''      nfast = Ge - Gs; if (nfast > (n == 8 ? 1 : 2)) nfast = (n == 8 ? 1 : 2); if (nfast < 0) nfast = 0;
      for (int u2 = 0; u2 < nfast; ++u2) {
        const int G = Gs + u2, p_ = G >> 9, b_ = G & 511;
        const unsigned m_ = __ballot_sync(0xffffffffu, pn_ > p_);
        const int e_ = __ffs(m_) - 1;
'''
_SHARED_SOURCE_40 = r'''    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(208));
  const int h = wg - 2;
  const float phase_bias = 65663.f + (float)((ln >> 2) & 7) * 0.125f;
  const int rA = 16 * warp + (ln >> 2), rB = rA + 8;
  const int jr0 = 2 * warp, jr1 = 2 * warp + 1;
  uint32_t qa[8];
'''
_SHARED_SOURCE_41 = r'''__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo & 0x3FFFF) >> 4) << 16;
  d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
'''
_SHARED_SOURCE_42 = r'''        }
      }
    } else {
      int C = C0;
      if (ph) mbar_wait(su32(nwb), 0);
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        int nt = (cnt_ + 7) >> 3;
        const float gsf = gsp[2 * p + ph];
'''
_SHARED_SOURCE_43 = r'''        acc.x += __fmul_rn(r, yv[s].x) * rw; acc.y += __fmul_rn(r, yv[s].y) * rw; acc.z += __fmul_rn(r, yv[s].z) * rw; acc.w += __fmul_rn(r, yv[s].w) * rw;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
'''
_SHARED_SOURCE_44 = r'''    const int q0 = segt[8 + sg * 8], q1 = segt[9 + sg * 8];
    const int t = tid - 256;
    uint4 gv0 = make_uint4(0u, 0u, 0u, 0u);
    if (q0 + (t >> 3) < q1) {
      const int pr = q0 + (t >> 3), tok0 = b * 8 + ((pr & 63) >> 3), head0 = (pr >> 6) * 8 + (pr & 7);
'''
_SHARED_SOURCE_45 = r'''}
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* f) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
'''
_SHARED_SOURCE_46 = r'''__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void mma16816(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
'''
_SHARED_SOURCE_47 = r'''    wait_data(0);
    turn();
    issue_qk(0);
    wg_commit();
    pass();
    settle();
    release(0);
    const int nplain = max(0, min(ntiles, (seq + 1) / 128 - tb));
    const int na = min(nplain, ntiles - 1);
    for (int i = 0; i < na; i++) {
'''
_SHARED_SOURCE_48 = r'''    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float ch_[2][4] = {};
#pragma unroll
    for (int wi = 0; wi < WW; ++wi) {
      uint4 q = *(const uint4*)(wl + wi * 512);
'''
_SHARED_SOURCE_49 = r'''            torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c,
            double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc) {
  static bool init = false;
  if (!init) {
'''
_SHARED_SOURCE_50 = r'''  for (int i = th; i < n; i += blockDim.x) {
    int e = ids[i];
    if ((unsigned)e < 32u) {
      int t = i >> 3, w = e * MW + (t >> 5);
      list[off[e] + pre[w] + __popc(mask[w] & ((1u << (t & 31)) - 1))] = i;
    }
  }
  __syncthreads();
'''
_SHARED_SOURCE_51 = r'''__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
'''
_SHARED_SOURCE_52 = r'''  const int np = tab[0], G = gridDim.x;
  const int P = epS & 1;
  ssg += P * SSN;
  {
    float* sso = ssg + (1 - 2 * P) * SSN;
    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[SSI(i)] = 0.f;
'''
_SHARED_SOURCE_53 = r'''struct Args {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int* pt;
  const long long* cache_loc;
  const uint8_t* kc;
  const uint8_t* vc;
  uint8_t* kcw;
  uint8_t* vcw;
  const float* inv_freq;
  __nv_bfloat16* out;
'''
_SHARED_SOURCE_54 = r'''          const float4 *src = (const float4 *)(wso + bs * 4096 + row * 64 + d0);
          va[u] = ok ? __ldcg(src) : make_float4(0.f, 0.f, 0.f, 0.f);
          vb[u] = ok ? __ldcg(src + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
'''
_SHARED_SOURCE_55 = r'''    }
    if (tid == 256) {
      int seen;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(seen) : "l"(cnt + b * 1) : "memory");
      } while (seen < nc);
    }
    bar_sync(3, 256);
'''
_SHARED_SOURCE_56 = r'''__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
'''
_SHARED_SOURCE_57 = r'''  __shared__ float gsp[2 * 300];
  __shared__ __align__(16) int cnt[32];
  __shared__ __align__(16) int off[32];
  __shared__ uint32_t mask[32 * 16];
  __shared__ int pre[32 * 16];
  __shared__ int dl[5];
'''
_SHARED_SOURCE_58 = r'''    }
    bar_sync(3, 256);
    if (tid == 256) {
      const int prev0 = ptk0;
      const int prev1 = ptk1;
      if (prev0 == nc0 - 1) {
        cnt[bb0 * 1] = 0;
        cnt[(batch + bb0) * 1] = 0;
'''
_SHARED_SOURCE_59 = r'''  const int* seq_lens;
  const int* pt;
  const long long* cache_loc;
  const uint8_t* kc;
  const uint8_t* vc;
  uint8_t* kcw;
  uint8_t* vcw;
  __nv_bfloat16* out;
  float* acc;
  unsigned* counter;
'''

# SPDX-License-Identifier: Apache-2.0
# Portions Copyright vjeux and 2026 alygg77, licensed under Apache-2.0.
# Portions Copyright 2026 team keell0renz (Bohdan Agarkov).
# Portions derived from ZhimaoL/sglang and Madhavan113/ParadigmKernelChallenge,
# licensed under the Apache License, Version 2.0.
"""Decode and verify attention, with fused and short-context variants.

All native variants compile into one extension in the attention namespace.
The shape guards retain the generic FP8 FlashAttention fallback.
"""
import hashlib
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline as _attention_load_inline
from sgl_kernel.flash_attn import flash_attn_with_kvcache

FP8 = torch.float8_e4m3fn
_INV_FREQ = {}


_ATTENTION_CPP = r'''

#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/Exceptions.h>
namespace torch { using namespace at; }

namespace attention {
namespace decode_sliding_wide {
void decode_sliding_wide(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor); void init_decode_sliding_wide();
}
namespace decode_full_batch {
void decode_full_batch(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor out, torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor dbg, double qlog, int64_t fused, int64_t pdl, int64_t early);
}
namespace verify_full {
void verify_full_wide(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c, double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc);
}
namespace decode_sliding_narrow {
void decode_sliding_narrow(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor); void init_decode_sliding_narrow();
}
namespace verify_full {
void verify_full_narrow(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c, double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc);
}
namespace verify_full_single {
int64_t verify_full_single(torch::Tensor qkv, torch::Tensor seq, torch::Tensor pt, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor out, torch::Tensor acc, torch::Tensor counter, double qk_scale);
}
namespace decode_sliding_single {
void decode_sliding_single(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor); void init_decode_sliding_single();
}
namespace verify_sliding_single {
void verify_sliding_single(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor); void init_verify_sliding_single();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_sliding_wide", &attention::decode_sliding_wide::decode_sliding_wide);
  m.def("init_decode_sliding_wide", &attention::decode_sliding_wide::init_decode_sliding_wide);
  m.def("decode_full_batch", &attention::decode_full_batch::decode_full_batch);
  m.def("verify_full_wide", &attention::verify_full::verify_full_wide);
  m.def("decode_sliding_narrow", &attention::decode_sliding_narrow::decode_sliding_narrow);
  m.def("init_decode_sliding_narrow", &attention::decode_sliding_narrow::init_decode_sliding_narrow);
  m.def("verify_full_narrow", &attention::verify_full::verify_full_narrow);
  m.def("verify_full_single", &attention::verify_full_single::verify_full_single);
  m.def("decode_sliding_single", &attention::decode_sliding_single::decode_sliding_single);
  m.def("init_decode_sliding_single", &attention::decode_sliding_single::init_decode_sliding_single);
  m.def("verify_sliding_single", &attention::verify_sliding_single::verify_sliding_single);
  m.def("init_verify_sliding_single", &attention::verify_sliding_single::init_verify_sliding_single);
}
'''


_ATTENTION_CUDA = (r'''


#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <type_traits>
#include <ATen/core/Tensor.h>
namespace torch { using namespace at; }

namespace attention {
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float SIGF(float g) { return __fdividef(1.f, 1.f + __expf(-g)); }

__device__ __forceinline__ void wgmma_qk(float (&s)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]), "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]), "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]), "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd), "r"(acc));
}

__device__ __forceinline__ void wgmma_qk0(float (&s)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 0, 1, 1;\n"
    : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]), "=f"(s[6]), "=f"(s[7]), "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]), "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15]), "=f"(s[16]), "=f"(s[17]), "=f"(s[18]), "=f"(s[19]), "=f"(s[20]), "=f"(s[21]), "=f"(s[22]), "=f"(s[23]), "=f"(s[24]), "=f"(s[25]), "=f"(s[26]), "=f"(s[27]), "=f"(s[28]), "=f"(s[29]), "=f"(s[30]), "=f"(s[31]), "=f"(s[32]), "=f"(s[33]), "=f"(s[34]), "=f"(s[35]), "=f"(s[36]), "=f"(s[37]), "=f"(s[38]), "=f"(s[39]), "=f"(s[40]), "=f"(s[41]), "=f"(s[42]), "=f"(s[43]), "=f"(s[44]), "=f"(s[45]), "=f"(s[46]), "=f"(s[47]), "=f"(s[48]), "=f"(s[49]), "=f"(s[50]), "=f"(s[51]), "=f"(s[52]), "=f"(s[53]), "=f"(s[54]), "=f"(s[55]), "=f"(s[56]), "=f"(s[57]), "=f"(s[58]), "=f"(s[59]), "=f"(s[60]), "=f"(s[61]), "=f"(s[62]), "=f"(s[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}

__device__ __forceinline__ void wgmma_pvb(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}

template <int N> __device__ __forceinline__ void fence_f(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i]) :: "memory");
}

template <int N> __device__ __forceinline__ void fence_r(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i]) :: "memory");
}

__device__ __forceinline__ uint4 ldw4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }

__device__ __forceinline__ unsigned ldw1(const void* p) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }

namespace decode_sliding_wide {
namespace cg = cooperative_groups;
namespace s1 {
constexpr int D = 64, QKV_STRIDE = 2304, NTHR = 6 * 32, NC = 7, NTMAX = (128 + 7 - 1) / 7, NTL = 127 - NTMAX * (7 - 1), TPW = (NTMAX + 6 - 1) / 6, TILE_B = 4096;
constexpr int SM_TILES = NTMAX * TILE_B, RX_F = NC * 512 + NC * 16, SMEM = SM_TILES + RX_F * 4 + 6 * 16 * 4 + 16;
constexpr float OFFSET2 = 9.5f;
constexpr unsigned FULL = 0xffffffffu;
struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* cache_loc;
  uint8_t* kc; uint8_t* vc; const float* inv_freq; __nv_bfloat16* out; int ptw; float qscale;
};
__device__ __forceinline__ void cvt2(unsigned r, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(r));
}
__device__ __forceinline__ unsigned pack_f16(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *(unsigned*)&h; }
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) { return __nv_cvt_float2_to_fp8x2(make_float2(round_bf(lo), round_bf(hi)), __NV_SATFINITE, __NV_E4M3); }
'''
    + _SHARED_SOURCE_46
    + r'''  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned i2h(unsigned w) { return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u); }
__device__ __forceinline__ unsigned movtrans(unsigned x) { unsigned r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* f) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__device__ __forceinline__ void rope_sc(float x, float* sn, float* co) {
  const float k = rintf(x * 0.15915494309189535f);
  float r = fmaf(-k, 6.28318548202514648f, x);
  r = fmaf(-k, -1.7484555314695172e-7f, r);
  __sincosf(r, sn, co);
}
__device__ __forceinline__ unsigned wsel(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void waitn(int n) {
  switch (n) { case 0: waitg<0>(); break; case 1: waitg<1>(); break; case 2: waitg<2>(); break; case 3: waitg<3>(); break;
               case 4: waitg<4>(); break; case 5: waitg<5>(); break; case 6: waitg<6>(); break; case 7: waitg<7>(); break;
               case 8: waitg<8>(); break; case 9: waitg<9>(); break; case 10: waitg<10>(); break; default: waitg<11>(); break; }
}
__device__ __forceinline__ void st_async2(const float* p, int dst, float x, float y, uint32_t mb) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
__device__ __forceinline__ void st_async1(const float* p, int dst, float x, uint32_t mb) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}
__device__ __forceinline__ unsigned pk_bf16(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *(unsigned*)&v; }
__device__ __forceinline__ float bf_lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ int fK(int r) { return ((r & 1) << 2) | ((r >> 1) & 3); }
__device__ __forceinline__ int fV(int r) { return r & 7; }
template <int LGP> __device__ __forceinline__ int slot_of(const int* row, int p) {
  if constexpr (LGP == 0) return __ldg(row + p); else return (__ldg(row + (p >> LGP)) << LGP) | (p & ((1 << LGP) - 1));
}

template <int LGP = 0>
__global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(NTHR, 1) step(const Args a) {
  extern __shared__ __align__(128) unsigned char sm[];
  float* Rx = (float*)(sm + SM_TILES);
  float* Rl = Rx + NC * 512;
  float* Lw = Rl + NC * 16;
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(Lw + 6 * 16);
  cg::cluster_group cluster = cg::this_cluster();
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int rank = (int)cluster.block_rank(), b = blockIdx.x / NC;
  ;
  const int nt = min(NTMAX, 128 - NTMAX * rank), T0 = NTMAX * rank;
  const __nv_bfloat16* tok = a.qkv + (size_t)b * QKV_STRIDE;
  const uint32_t smb = (uint32_t)__cvta_generic_to_shared(sm);
  if (t == 0) {
    const int nown0 = (16 - rank + NC - 1) / NC;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mbar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mbar), "r"((NC - 1) * nown0 * 132) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int seq = __ldg(a.seq_lens + b);
  uint4 qa[2][2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    qa[h][0] = __ldg((const uint4*)(tok + (8 * h + gi) * D + 16 * tg));
    qa[h][1] = __ldg((const uint4*)(tok + (8 * h + gi) * D + 16 * tg + 8));
  }
  const float4 if0 = __ldg((const float4*)a.inv_freq + 2 * tg), if1 = __ldg((const float4*)a.inv_freq + 2 * tg + 1);
  const int nown = (16 - rank + NC - 1) / NC, hd = rank + NC * w;
  unsigned graw = 0;
  if (w < nown) graw = __ldg((const unsigned*)(tok + 1280 + hd * D + 2 * lane));
  const int smin = 2047 - seq;
  int ptv[TPW];
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 6 * j, s = (T0 + lt) * 16 + (lane & 15);
    ptv[j] = 0;
    if constexpr (LGP == 0) {
      if (lt < nt && s < 2047 && s >= smin) ptv[j] = __ldg(a.pt + (size_t)b * a.ptw + (seq - 2047 + s));
    } else {
      if (lt < nt && s < 2047 && s >= smin) ptv[j] = slot_of<LGP>(a.pt + (size_t)b * a.ptw, seq - 2047 + s);
    }
  }
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 6 * j;
    if (lt < nt) {
      const uint32_t kt = smb + lt * TILE_B, vt = kt + 2048;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = (lane >> 3) + 4 * i, part = lane & 7, s = (T0 + lt) * 16 + r;
        const int prow = __shfl_sync(FULL, ptv[j], r);
        const int sz = (s < 2047 && s >= smin) ? 16 : 0;
        if (s != 2047 && 0 != 4) {
          cp16(kt + r * 128 + ((part ^ fK(r)) << 4), a.kc + (size_t)prow * 128 + part * 16, sz);
          if (!1) cp16(vt + r * 128 + ((part ^ fV(r)) << 4), a.vc + (size_t)prow * 128 + part * 16, sz);
        }
      }
    }
    commit();
  }
  ;
  float sn[8], co[8];
  {
    const float iv[8] = {if0.x, if0.y, if0.z, if0.w, if1.x, if1.y, if1.z, if1.w};
    const float seqf = (float)seq;
#pragma unroll
    for (int j = 0; j < 8; j++) rope_sc(seqf * iv[j], &sn[j], &co[j]);
  }
  unsigned qb[2][4][2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float f[16];
    unpack_bf16x8(qa[h][0], f); unpack_bf16x8(qa[h][1], f + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += f[i] * f[i];
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float o[16];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float xe = (f[2 * j] * sc), xo = (f[2 * j + 1] * sc);
      o[2 * j] = xe * co[j] - xo * sn[j]; o[2 * j + 1] = xe * sn[j] + xo * co[j];
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qb[h][ks][0] = pack_f16((o[4 * ks]) * a.qscale, (o[4 * ks + 1]) * a.qscale); qb[h][ks][1] = pack_f16((o[4 * ks + 2]) * a.qscale, (o[4 * ks + 3]) * a.qscale);
    }
  }
  if (rank == NC - 1 && w == NTL % 6) {
    const int hh = lane >> 4, d0 = 4 * (lane & 15);
    const uint2 kr = __ldg((const uint2*)(tok + 1024 + hh * D + d0)), vr = __ldg((const uint2*)(tok + 1152 + hh * D + d0));
    const long long loc = __ldg(a.cache_loc + b);
    float f[4] = {__uint_as_float(kr.x << 16), __uint_as_float(kr.x & 0xffff0000u), __uint_as_float(kr.y << 16), __uint_as_float(kr.y & 0xffff0000u)};
    float ss = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(FULL, ss, x);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float o[4];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      float s_, c_;
      rope_sc((float)seq * __ldg(a.inv_freq + (d0 >> 1) + u), &s_, &c_);
      const float xe = (f[2 * u] * sc), xo = (f[2 * u + 1] * sc);
      o[2 * u] = xe * c_ - xo * s_; o[2 * u + 1] = xe * s_ + xo * c_;
    }
    const unsigned kw = (unsigned)f8x2(o[0], o[1]) | ((unsigned)f8x2(o[2], o[3]) << 16);
    const float g[4] = {__uint_as_float(vr.x << 16), __uint_as_float(vr.x & 0xffff0000u), __uint_as_float(vr.y << 16), __uint_as_float(vr.y & 0xffff0000u)};
    const unsigned vw = (unsigned)f8x2(g[0], g[1]) | ((unsigned)f8x2(g[2], g[3]) << 16);
    *(unsigned*)(a.kc + (size_t)loc * 128 + hh * D + d0) = kw;
    *(unsigned*)(a.vc + (size_t)loc * 128 + hh * D + d0) = vw;
    const int ch = (hh * D + d0) >> 4, off = (hh * D + d0) & 15;
    unsigned char* kt = sm + NTL * TILE_B;
    *(unsigned*)(kt + 15 * 128 + ((ch ^ fK(15)) << 4) + off) = kw;
    *(unsigned*)(kt + 2048 + 15 * 128 + ((ch ^ fV(15)) << 4) + off) = vw;
  }
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 6 * j;
    if (lt < nt) {
      const uint32_t vt = smb + lt * TILE_B + 2048;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = (lane >> 3) + 4 * i, part = lane & 7, s = (T0 + lt) * 16 + r;
        const int prow = __shfl_sync(FULL, ptv[j], r);
        const int sz = (s < 2047 && s >= smin) ? 16 : 0;
        if (s != 2047 && 0 != 4) cp16(vt + r * 128 + ((part ^ fV(r)) << 4), a.vc + (size_t)prow * 128 + part * 16, sz);
      }
    }
    commit();
  }
  float o[2][4][4];
  float le[2] = {0.f, 0.f}, lo[2] = {0.f, 0.f}, me[2] = {-INFINITY, -INFINITY}, mo[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
  {
    constexpr int NG = 1 ? 2 * TPW : TPW;
    float sc[TPW][2][4];
#pragma unroll
    for (int j = 0; j < TPW; j++) {
      const int lt = w + 6 * j;
      if (lt >= nt) break;
      waitn(NG - 1 - j);
      __syncwarp();
      const unsigned char* kt = sm + lt * TILE_B;
      const int sb = (T0 + lt) * 16;
      const bool ok0 = sb + gi >= smin, ok1 = sb + gi + 8 >= smin;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const uint4 k0 = *(const uint4*)(kt + gi * 128 + (((4 * h + tg) ^ fK(gi)) << 4));
        const uint4 k1 = *(const uint4*)(kt + (gi + 8) * 128 + (((4 * h + tg) ^ fK(gi + 8)) << 4));
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          unsigned a0, a1, a2, a3;
          cvt2(wsel(k0, ks), a0, a2);
          cvt2(wsel(k1, ks), a1, a3);
          mma16816(c, a0, a1, a2, a3, qb[h][ks][0], qb[h][ks][1]);
        }
        sc[j][h][0] = ok0 ? c[0] : -INFINITY; sc[j][h][1] = ok0 ? c[1] : -INFINITY;
        sc[j][h][2] = ok1 ? c[2] : -INFINITY; sc[j][h][3] = ok1 ? c[3] : -INFINITY;
        me[h] = fmaxf(me[h], fmaxf(sc[j][h][0], sc[j][h][2])); mo[h] = fmaxf(mo[h], fmaxf(sc[j][h][1], sc[j][h][3]));
      }
    }
    ;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) { me[h] = fmaxf(me[h], __shfl_xor_sync(FULL, me[h], x)); mo[h] = fmaxf(mo[h], __shfl_xor_sync(FULL, mo[h], x)); }
#pragma unroll
    for (int j = 0; j < TPW; j++) {
      const int lt = w + 6 * j;
      if (lt >= nt) break;
      if (1) { waitn(TPW - 1 - j); __syncwarp(); }
      if (lt + 6 >= nt) ;
      const unsigned char* vt = sm + lt * TILE_B + 2048;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float mue = (me[h] == -INFINITY) ? 0.f : me[h], muo = (mo[h] == -INFINITY) ? 0.f : mo[h];
        const float p0 = ex2(sc[j][h][0] - mue), p1 = ex2(sc[j][h][1] - muo), p2 = ex2(sc[j][h][2] - mue), p3 = ex2(sc[j][h][3] - muo);
        le[h] += p0 + p2; lo[h] += p1 + p3;
        const unsigned b0 = movtrans(pack_f16(p0, p1)), b1 = movtrans(pack_f16(p2, p3));
        uint2 vr[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int r = 2 * tg + (u & 1) + 8 * (u >> 1);
          vr[u] = *(const uint2*)(vt + r * 128 + (((4 * h + (gi >> 1)) ^ fV(r)) << 4) + 8 * (gi & 1));
        }
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          const unsigned sel = (mt & 1) ? 0x7362u : 0x5140u;
          const unsigned x0 = (mt < 2) ? vr[0].x : vr[0].y, y0 = (mt < 2) ? vr[1].x : vr[1].y;
          const unsigned x1 = (mt < 2) ? vr[2].x : vr[2].y, y1 = (mt < 2) ? vr[3].x : vr[3].y;
          unsigned a0, a1, a2, a3;
          cvt2(__byte_perm(x0, y0, sel), a0, a1);
          cvt2(__byte_perm(x1, y1, sel), a2, a3);
          mma16816(o[h][mt], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  }
  {
    float* Ow = (float*)(sm + w * TILE_B);
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) { le[h] += __shfl_xor_sync(FULL, le[h], x); lo[h] += __shfl_xor_sync(FULL, lo[h], x); }
      const float we = (me[h] == -INFINITY) ? 0.f : ex2(fminf(me[h] - OFFSET2, 100.f)), wo = (mo[h] == -INFINITY) ? 0.f : ex2(fminf(mo[h] - OFFSET2, 100.f));
      const float ve = we * (0 ? 256.f : 1.f), vo = wo * (0 ? 256.f : 1.f);
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
        *(float4*)(Ow + ((h * 4 + mt) * 32 + lane) * 4) = (2 == 3) ? make_float4(o[h][mt][0] * ve, o[h][mt][2] * ve, o[h][mt][1] * vo, o[h][mt][3] * vo)
                                                                      : make_float4(o[h][mt][0] * ve, o[h][mt][1] * vo, o[h][mt][2] * ve, o[h][mt][3] * vo);
      if (false) {
      float* pe = Ow + (8 * h + 2 * tg) * 64 + 8 * gi;
      float* po = pe + 64;
      *(float4*)pe = make_float4(o[h][0][0] * ve, o[h][0][2] * ve, o[h][1][0] * ve, o[h][1][2] * ve);
      *(float4*)(pe + 4) = make_float4(o[h][2][0] * ve, o[h][2][2] * ve, o[h][3][0] * ve, o[h][3][2] * ve);
      *(float4*)po = make_float4(o[h][0][1] * vo, o[h][0][3] * vo, o[h][1][1] * vo, o[h][1][3] * vo);
      *(float4*)(po + 4) = make_float4(o[h][2][1] * vo, o[h][2][3] * vo, o[h][3][1] * vo, o[h][3][3] * vo);
      }
      if (gi == 0) { Lw[w * 16 + 8 * h + 2 * tg] = le[h] * we; Lw[w * 16 + 8 * h + 2 * tg + 1] = lo[h] * wo; }
    }
  }
  ;
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  ;
  {
    constexpr int EPT = 1024 / NTHR;
    float v[EPT];
#pragma unroll
    for (int e = 0; e < EPT; e++) v[e] = 0.f;
#pragma unroll
    for (int x = 0; x < (2 >= 2 ? 0 : 6); x++) {
      const float* src = (const float*)(sm + x * TILE_B) + EPT * t;
#pragma unroll
      for (int e = 0; e < EPT; e++) v[e] += src[e];
    }
    for(int tr=t;tr<256;tr+=NTHR) {
      float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int x = 0; x < 6; x++) {
        const float4 q = *(const float4*)((const float*)(sm + x * TILE_B) + 4 * tr);
        u.x += q.x; u.y += q.y; u.z += q.z; u.w += q.w;
      }
      const int k4 = tr >> 5, ln = tr & 31;
      const int head = 8 * (k4 >> 2) + 2 * (ln & 3), dim = 8 * (ln >> 2) + 2 * (k4 & 3);
      float* d0=Rx+rank*512+head*32+(dim>>1);
      float* d1=d0+32;
      const unsigned w0=pk_bf16(u.x,u.z),w1=pk_bf16(u.y,u.w);
      if(head%NC!=rank)st_async1(d0,head%NC,__uint_as_float(w0),mbar);else *(unsigned*)d0=w0;
      if((head+1)%NC!=rank)st_async1(d1,(head+1)%NC,__uint_as_float(w1),mbar);else *(unsigned*)d1=w1;
    }
    if (false) {
    const int head = (EPT * t) >> 6, own = head % NC;
    float* dst = Rx + rank * 1024 + EPT * t;
    if (own != rank) dst = cluster.map_shared_rank(dst, own);
    if (EPT == 4) *(float4*)dst = make_float4(v[0], v[1], v[2], v[3]);
    else if (EPT == 2) *(float2*)dst = make_float2(v[0], v[1]);
    else { for (int e = 0; e < EPT; e++) dst[e] = v[e]; }
    }
    if (t < 16) {
      float l = 0.f;
#pragma unroll
      for (int x = 0; x < 6; x++) l += Lw[x * 16 + t];
      float* dl = Rl + rank * 16 + t;
      if (t % NC != rank) st_async1(dl, t % NC, l, mbar); else *dl = l;
    }
  }
  float sg0 = 0.f, sg1 = 0.f;
  if (1) { sg0 = 1.f / (1.f + __expf(-__uint_as_float(graw << 16))); sg1 = 1.f / (1.f + __expf(-__uint_as_float(graw & 0xffff0000u))); }
  __syncthreads();
  if (w < nown) asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" :: "r"(mbar) : "memory");
  ;
  if (0 == 3) return;
  if (w < nown) {
    float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
    for (int x = 0; x < NC; x++) {
      const unsigned rw=*(const unsigned*)(Rx+x*512+hd*32+lane);
      n0+=bf_lo(rw);n1+=bf_hi(rw);den+=Rl[x*16+hd];
    }
    const float inv = 1.f / fmaxf(den, 0x1p-120f), v0 = (n0 * inv), v1 = (n1 * inv);
    float sq = v0 * v0 + v1 * v1;
#pragma unroll
    for (int x = 16; x; x >>= 1) sq += __shfl_xor_sync(FULL, sq, x);
    const float rn = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
    const float y0 = v0 * rn * (1 ? sg0 : (1.f / (1.f + __expf(-g0)))), y1 = v1 * rn * (1 ? sg1 : (1.f / (1.f + __expf(-g1))));
    *(__nv_bfloat162*)(a.out + (size_t)b * 1024 + hd * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
  ;
}
}
void init_decode_sliding_wide() {
  cudaFuncSetAttribute(s1::step<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
  cudaFuncSetAttribute(s1::step<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
  cudaFuncSetAttribute(s1::step<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
}
void decode_sliding_wide(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor) {
  s1::Args a;
  a.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = page_table.data_ptr<int>();
  a.cache_loc = (const long long*)cache_loc.data_ptr<int64_t>();
  a.kc = (uint8_t*)k_cache.data_ptr(); a.vc = (uint8_t*)v_cache.data_ptr();
  a.inv_freq = inv_freq.data_ptr<float>();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.ptw = (int)page_table.size(1);
  a.qscale = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  const int B = (int)seq_lens.size(0);
  const int pgs = (int)k_cache.size(1);
  if (pgs == 16) s1::step<4><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
  else if (pgs == 64) s1::step<6><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
  else s1::step<0><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
}

}

namespace decode_full_batch {
namespace {
constexpr int THREADS = 16 * 32;
constexpr int SLOT_BYTES = 4096;
constexpr int WARP_RING = 3 * SLOT_BYTES;
constexpr int RING_BYTES = 16 * WARP_RING;
constexpr int EPT = (1024 + THREADS - 1) / THREADS;
static_assert(THREADS == 512, "two adjacent elements per thread: a head is one warp");
constexpr int MAXB = 128;
constexpr int NPW = 2;
constexpr int RS = 68;
constexpr int PART_F = 16 * RS + 16;
constexpr int OUT_F = 1040;
constexpr float OFFSET = 16.f;

constexpr int EXTRA_BYTES = PART_F * 4;
constexpr int TAB_INTS = 5 * MAXB + 88;
constexpr int IDX_BYTES = 0;
constexpr int SORT_BYTES = 0;
constexpr int QS_BYTES = NPW * 1024;
constexpr int FS_BYTES = 64;
constexpr int FB_OFF = RING_BYTES + EXTRA_BYTES + TAB_INTS * 4 + IDX_BYTES + SORT_BYTES + QS_BYTES + FS_BYTES;
constexpr int FB_N = 256;
constexpr int GPR = 4;
constexpr int NREG = 8;
static_assert(48 + 32 * GPR <= FB_N, "ring must hold the slack plus one refill");
constexpr int SMEM_BYTES = FB_OFF + 16 * FB_N * 4;
__device__ __align__(128) float g_ws[(MAXB + 160) * OUT_F];
__device__ int g_cnt[MAXB + 8];
__device__ int g_flag[MAXB + 160];
struct Params {
  const uint8_t* q8; const uint8_t* kc; const uint8_t* vc; const int* pt; const int* lens;
  const float* ksc; const float* vsc; __nv_bfloat16* out; float* ws; int* cnt; int* flag; unsigned long long* dbg;
  const uint16_t* qkv; const long long* cache_loc; int qstride; int fused;
  int B; int maxp; float qlog;
  unsigned mul; int dosort; unsigned rmul; int nreg;
};
__device__ __forceinline__ uint32_t sm32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory"); return r;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a) : "memory"); return r;
}
__device__ __forceinline__ void cvt_pair(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <uint32_t SEL> __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

__device__ __forceinline__ uint32_t pack_e4m3x4(float e0, float e1, float e2, float e3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(e1), "f"(e0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(e3), "f"(e2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int find_req(const int* cs, int B, int s) {
  int lo = 0, hi = B - 1;
  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cs[mid] <= s) lo = mid; else hi = mid - 1; }
  return lo;
}
__device__ __forceinline__ void issue_stage(uint32_t sb, uint32_t idx, const uint8_t* kc, const uint8_t* vc, int lane, uint64_t pol) {
  const int cr = lane >> 3, ch = lane & 7;
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int r = 4 * jj + cr;
    const uint32_t row = __shfl_sync(0xffffffffu, idx, r);
    cp16h(sb + r * 128 + ((ch ^ ((r & 1) << 2)) << 4), kc + (size_t)row * 128 + ch * 16, pol);
    cp16h(sb + 2048 + r * 128 + ((ch ^ (((r >> 1) & 3) << 1)) << 4), vc + (size_t)row * 128 + ch * 16, pol);
  }
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t a) { uint32_t r; asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
template <bool MASKED>
__device__ __forceinline__ void stage16t(uint32_t sb, const uint32_t (&qa)[2][4][2], float (&O)[2][4][4], float (&lq)[2][2],
                                         float (&mq)[2][2], int g, int j, float cL, int nvalid) {
  float st[2][4], x[2][4];
#pragma unroll
  for (int kvh = 0; kvh < 2; ++kvh) {
#pragma unroll
    for (int e = 0; e < 4; ++e) st[kvh][e] = 0.f;
    const uint4 k0 = lds128(sb + g * 128 + ((((kvh << 2) + j) ^ ((g & 1) << 2)) << 4));
    const uint4 k1 = lds128(sb + (8 + g) * 128 + ((((kvh << 2) + j) ^ ((g & 1) << 2)) << 4));
    const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};

#pragma unroll
    for (int c = 0; c < 2; ++c) mma_e4m3(st[kvh], w0[2 * c], w1[2 * c], w0[2 * c + 1], w1[2 * c + 1], qa[kvh][2 * c][0], qa[kvh][2 * c + 1][0]);

#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[kvh][e] = fmaf(st[kvh][e], cL, -mq[kvh][e & 1]);
      if (MASKED && !(g + 8 * (e >> 1) < nvalid)) x[kvh][e] = -INFINITY;
    }
  }
  {
    const float r = fmaxf(fmaxf(fmaxf(x[0][0], x[0][1]), fmaxf(x[0][2], x[0][3])), fmaxf(fmaxf(x[1][0], x[1][1]), fmaxf(x[1][2], x[1][3])));
    if (__any_sync(0xffffffffu, r > 8.f)) {
#pragma unroll
      for (int kvh = 0; kvh < 2; ++kvh) {
        float q[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) q[e] = (MASKED && !(g + 8 * (e >> 1) < nvalid)) ? -INFINITY : st[kvh][e] * cL;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float a = fmaxf(q[h], q[2 + h]);
          a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
          a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
          a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
          const float n = fmaxf(mq[kvh][h], a), f = ex2(mq[kvh][h] - n);
          mq[kvh][h] = n; lq[kvh][h] *= f;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { O[kvh][mt][h] *= f; O[kvh][mt][2 + h] *= f; }
          x[kvh][h] = q[h] - n; x[kvh][2 + h] = q[2 + h] - n;
        }
      }
    }
  }
  uint32_t pb[2][2];
#pragma unroll
  for (int kvh = 0; kvh < 2; ++kvh) {
    float p[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) p[e] = ex2(x[kvh][e]);
    lq[kvh][0] += p[0] + p[2];
    lq[kvh][1] += p[1] + p[3];
    pb[kvh][0] = movt(pack_f16x2(p[0], p[1]));
    pb[kvh][1] = movt(pack_f16x2(p[2], p[3]));
  }
  const uint32_t vb = sb + 2048;
#pragma unroll
  for (int kvh = 0; kvh < 2; ++kvh) {
    uint2 w[4];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
      const int t = 2 * j + (tt & 1) + 8 * (tt >> 1);
      w[tt] = lds64(vb + t * 128 + ((((kvh << 2) + (g >> 1)) ^ (2 * j)) << 4) + ((g & 1) << 3));
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const uint32_t x0 = (mt >> 1) ? w[0].y : w[0].x, x1 = (mt >> 1) ? w[1].y : w[1].x;
      const uint32_t x2 = (mt >> 1) ? w[2].y : w[2].x, x3 = (mt >> 1) ? w[3].y : w[3].x;
      uint32_t a0, a1, a2, a3;
      if ((mt & 1) == 0) { cvt_pair(prmt<0x5140u>(x0, x1), a0, a1); cvt_pair(prmt<0x5140u>(x2, x3), a2, a3); }
      else { cvt_pair(prmt<0x7362u>(x0, x1), a0, a1); cvt_pair(prmt<0x7362u>(x2, x3), a2, a3); }
      mma_f16(O[kvh][mt], a0, a1, a2, a3, pb[kvh][0], pb[kvh][1]);
    }
  }
}
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
struct TailP { float* ws; int* cnt; int* flag; __nv_bfloat16* out; unsigned long long* dbg; const uint16_t* qkv; float vsc; int qstride; int fused; int pad; };
__device__ __forceinline__ int ld_relaxed(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }

__device__ __forceinline__
void cta_tail(const TailP* tp, char* smem) {
  const TailP a = *tp;
  const int tid = threadIdx.x, warp = tid >> 5;

  float* extra = (float*)(smem + RING_BYTES);
  int* tab = (int*)(smem + RING_BYTES + EXTRA_BYTES);
  const int* s_pb = tab + 3 * MAXB + 1; const int* s_fc = tab + 4 * MAXB + 2;
  int* s_misc = tab + 5 * MAXB + 8;
  const int b0r = s_misc[36], npcr = s_misc[37];
  const float vsc = a.vsc;
  for (int pass = 0; pass < 2; ++pass)
  for (int pc = 0; pc < npcr; ++pc) {
    {
      const int bq = b0r + pc;
      const int nbq = s_pb[bq + 1] - s_pb[bq], mq = (int)blockIdx.x - s_fc[bq];
      if ((mq == nbq - 1) != (pass == 1)) continue;
    }

    const int b = b0r + pc;
    const int nb = s_pb[b + 1] - s_pb[b];
    const int myk = (int)blockIdx.x - s_fc[b];
    const int base = s_pb[b];
    uint32_t gw = 0;
    if (a.fused) gw = __ldg((const uint32_t*)(a.qkv + (size_t)b * a.qstride + 1280 + 2 * tid));

    const uint32_t wm = (uint32_t)s_misc[41 + pc];
    const bool has_extra = (s_misc[33] == pc);
    const int r = warp, d = (2 * tid) & 63;
    float2 acc = make_float2(0.f, 0.f);
    float lrow = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
      if ((wm >> w) & 1u) {
        const float* slot = (const float*)(smem + w * WARP_RING);
        const float2 x = *(const float2*)(slot + r * RS + d);
        acc.x += x.x; acc.y += x.y;
        lrow += slot[16 * RS + r];
      }
    }
    if (has_extra) {
      const float2 x = *(const float2*)(extra + r * RS + d);
      acc.x += x.x; acc.y += x.y;
      lrow += extra[16 * RS + r];
    }
    ; ;
    __syncthreads();

    const bool last = (myk == nb - 1);
    if (!last) {
      float* dst = a.ws + (size_t)(base + myk) * OUT_F;
      *(float2*)(dst + 2 * tid) = acc;
      if ((tid & 31) == 0) dst[1024 + warp] = lrow;
      __syncthreads();
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(a.cnt + b) : "memory");
    } else {
      {
        if (tid == 0) { while (ld_acquire(a.cnt + b) < nb - 1) {} }
        __syncthreads();
      }
      float2 v = make_float2(0.f, 0.f);
      float lv = 0.f;
      for (int k0 = 0; k0 < nb; k0 += 4) {
        float2 x[4]; float xl[4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int k = k0 + kk;
          x[kk] = make_float2(0.f, 0.f); xl[kk] = 0.f;
          if (k < nb && k != myk) {
            const float* src = a.ws + (size_t)(base + k) * OUT_F;
            x[kk] = __ldcg((const float2*)(src + 2 * tid));
            xl[kk] = __ldcg(src + 1024 + warp);
          }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (k0 + kk == myk) { v.x += acc.x; v.y += acc.y; lv += lrow; }
          else { v.x += x[kk].x; v.y += x[kk].y; lv += xl[kk]; }
        }
      }
      __nv_bfloat16* o = a.out + (size_t)b * 1024;
      const float sc = vsc / lv;
      const float x0 = (v.x * sc), x1 = (v.y * sc);
      if (a.fused) {
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
        *(__nv_bfloat162*)(o + 2 * tid) = __floats2bfloat162_rn(x0 * inv * SIGF(g0), x1 * inv * SIGF(g1));
      } else {
        *(__nv_bfloat162*)(o + 2 * tid) = __floats2bfloat162_rn(x0, x1);
      }
      if (tid == 0) a.cnt[b] = 0;

    }
    __syncthreads();
  }
}
__device__ __forceinline__ void ws_prep(const uint16_t* qkv, int qstride, const uint8_t* kc, const uint8_t* vc, const long long* cache_loc, float ksv,
                                     float vsv, uint8_t* qs, const int* s_cs, const int* s_nst, int B, int SH, int cta, int b0, int npc, bool first,
                                     int warp, int lane, uint32_t qr0, uint32_t qr1, int ob, uint32_t wk0, uint32_t wk1, uint32_t wv0, uint32_t wv1, long long oloc,
                                     int s0, int nw) {
  {
    const float x0 = __uint_as_float(qr0 << 16), x1 = __uint_as_float(qr0 & 0xffff0000u);
    float ss = x0 * x0 + x1 * x1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *(uint16_t*)(qs + (b0 & 1) * 1024 + warp * 64 + 2 * lane) = (uint16_t)(pack_e4m3x4(x0 * inv, x1 * inv, 0.f, 0.f) & 0xffffu);
    if (npc > 1) {
      const float y0 = __uint_as_float(qr1 << 16), y1 = __uint_as_float(qr1 & 0xffff0000u);
      float sy = y0 * y0 + y1 * y1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sy += __shfl_xor_sync(0xffffffffu, sy, o);
      const float iny = rsqrtf(sy * (1.f / 64.f) + 1e-5f);
      *(uint16_t*)(qs + ((b0 + 1) & 1) * 1024 + warp * 64 + 2 * lane) = (uint16_t)(pack_e4m3x4(y0 * iny, y1 * iny, 0.f, 0.f) & 0xffffu);
    }
  }
  if (first && ob >= 0) {
    const float kinv = 1.f / ksv, vinv = 1.f / vsv;
    const int h = lane >> 4, d = 4 * (lane & 15);
    for (int bb = ob;;) {
      if (bb != ob) {
        const uint16_t* row = qkv + (size_t)bb * qstride;
        oloc = __ldg(cache_loc + bb);
        const uint2 wk = *(const uint2*)(row + 1024 + h * 64 + d), wv = *(const uint2*)(row + 1152 + 4 * lane);
        wk0 = wk.x; wk1 = wk.y; wv0 = wv.x; wv1 = wv.y;
      }
      const float k0 = __uint_as_float(wk0 << 16), k1 = __uint_as_float(wk0 & 0xffff0000u);
      const float k2 = __uint_as_float(wk1 << 16), k3 = __uint_as_float(wk1 & 0xffff0000u);
      float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * kinv;
      uint8_t* kdst = (uint8_t*)kc + (size_t)oloc * 128 + h * 64 + d; uint8_t* vdst = (uint8_t*)vc + (size_t)oloc * 128 + 4 * lane;
      *(uint32_t*)kdst = pack_e4m3x4(round_bf(k0 * inv), round_bf(k1 * inv), round_bf(k2 * inv), round_bf(k3 * inv));
      *(uint32_t*)vdst =
          pack_e4m3x4(__uint_as_float(wv0 << 16) * vinv, __uint_as_float(wv0 & 0xffff0000u) * vinv,
                      __uint_as_float(wv1 << 16) * vinv, __uint_as_float(wv1 & 0xffff0000u) * vinv);
      do { bb += 16; } while (bb < B && !(s_nst[bb] > 0 && (s_cs[bb + 1] - 1) / SH == cta));
      if (bb >= B) break;
    }
    {
      bool need = false;
      for (int w = 0; w < 16; ++w) {
        const int wl = s0 + (int)(((long long)nw * w) / 16), sl = s_cs[ob + 1] - 1;
        need = need || (wl <= sl && sl < wl + (3 - 1));
      }
      if (need) __threadfence();
    }
  }
}
template<bool EARLY>
__global__ void __launch_bounds__(THREADS, 1) decode_full_true_values(Params P) {
  extern __shared__ __align__(128) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, j = lane & 3;
  float* extra = (float*)(smem + RING_BYTES);
  int* tab = (int*)(smem + RING_BYTES + EXTRA_BYTES);
  int* s_len = tab; int* s_nst = tab + MAXB; int* s_cs = tab + 2 * MAXB; int* s_pb = tab + 3 * MAXB + 1;
  int* s_fc = tab + 4 * MAXB + 2;
  int* s_misc = tab + 5 * MAXB + 8;
  TailP* tailp = (TailP*)(s_misc + 48);
  const int B = P.B;
  int Lreg = 0;
  if (tid < B) Lreg = __ldcg(P.lens + tid);
  const float ksc0 = __ldg(P.ksc), vsc0 = __ldg(P.vsc);
  {
    const long long lines = ((long long)B * P.maxp * 4 + 127) / 128, per = (lines + (int)gridDim.x - 1) / (int)gridDim.x, l0 = (long long)blockIdx.x * per, l1 = min(lines, l0 + per);
    for (long long l = l0 + tid; l < l1; l += THREADS) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)P.pt + l * 128));
  }

  if (tid < B) { s_len[tid] = Lreg; s_nst[tid] = (Lreg + 15) >> 4; }
  __syncthreads();
  int* fs = (int*)(smem + RING_BYTES + EXTRA_BYTES + TAB_INTS * 4 + IDX_BYTES + SORT_BYTES + QS_BYTES);
  {
    bool issued = false;
    if (B <= 32) {
      const int L_ = (lane < B) ? s_len[lane] : 0;
      const int nst_ = (L_ + 15) >> 4;
      int inc_ = nst_;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc_, o); if (lane >= o) inc_ += t; }
      const int NS_ = __shfl_sync(0xffffffffu, inc_, B - 1);
      const int SH_ = (NS_ + (int)gridDim.x - 1) / (int)gridDim.x;
      const int ex_ = inc_ - nst_;
      const int s_ = (int)blockIdx.x * SH_, hi_ = min(NS_, s_ + SH_);
      if (s_ < hi_) {
        const int b0_ = 31 - __clz(__ballot_sync(0xffffffffu, lane < B && ex_ <= s_));
        int e_ = hi_;
        if (b0_ + NPW <= B) e_ = min(e_, (b0_ + NPW == B) ? NS_ : __shfl_sync(0xffffffffu, ex_, b0_ + NPW));
        const int nw_ = e_ - s_;
        const int wlo_ = s_ + (int)(((long long)nw_ * warp) / 16), whi_ = s_ + (int)(((long long)nw_ * (warp + 1)) / 16);
        const int n_ = whi_ - wlo_;
        if (n_ > 0) {
          const int cb_ = 31 - __clz(__ballot_sync(0xffffffffu, lane < B && ex_ <= wlo_));
          int xb_ = cb_, xi_ = wlo_ - __shfl_sync(0xffffffffu, ex_, cb_), xn_ = __shfl_sync(0xffffffffu, nst_, cb_);
          bool dep_ = false;
          uint32_t p_[3 - 1];
#pragma unroll
          for (int q = 0; q < 3 + 2; ++q) {
            dep_ = dep_ || (xi_ == xn_ - 1);
            uint32_t r = 0;
            if (xb_ < B) {
              const int t = (xi_ << 4) + (lane & 15);
              if (q < 3 - 1 && t < __shfl_sync(0xffffffffu, L_, xb_)) r = (uint32_t)__ldg(P.pt + (size_t)xb_ * P.maxp + t);
              if (++xi_ == xn_) { ++xb_; xi_ = 0; xn_ = (xb_ < B) ? __shfl_sync(0xffffffffu, nst_, xb_) : 0x7fffffff; }
            }
            if (q < 3 - 1) p_[q] = r;
          }
          bool wr_ = false, need_ = false;
          for (int bb = warp; bb < B; bb += 16) {
            const int nb_ = __shfl_sync(0xffffffffu, nst_, bb), cs_ = __shfl_sync(0xffffffffu, inc_, bb);
            if (nb_ > 0 && (cs_ - 1) / SH_ == (int)blockIdx.x) {
              wr_ = true;
              break;
            }
          }
          if (!dep_ && !wr_) {
            const uint64_t pol_f = evict_first_policy();
            const uint32_t wring_f = sm32(smem) + warp * WARP_RING;
#pragma unroll
            for (int q = 0; q < 3 - 1; ++q) {
              if (q < n_) issue_stage(wring_f + q * SLOT_BYTES, p_[q], P.kc, P.vc, lane, pol_f);
              cp_commit();
            }
            issued = true;
          }
        }
      }
    }
    if (lane == 0) fs[warp] = issued ? 1 : 0;
  }
  if (warp == 0) {
    int run = 0;
    for (int k = 0; k < B; k += 32) {
      const int b = k + lane;
      int inc = (b < B) ? s_nst[b] : 0;
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
      if (b < B) s_cs[b + 1] = run + inc;
      run += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) s_cs[0] = 0;
  }
  __syncthreads();
  const int NS = s_cs[B];
  const int SH = (NS + (int)gridDim.x - 1) / (int)gridDim.x;
  if (warp == 0) {
    int run = 0;
    for (int k = 0; k < B; k += 32) {
      const int b = k + lane;
      int inc = 0;
      if (b < B && s_nst[b] > 0) inc = (s_cs[b + 1] - 1) / SH - s_cs[b] / SH + 1;
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
      if (b < B) { s_pb[b + 1] = run + inc; s_fc[b] = s_cs[b] / SH; }
      run += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) s_pb[0] = 0;
  }
  __syncthreads();
  uint64_t pol = 0;
  pol = evict_first_policy();
  const float cL = P.qlog * ksc0;
  const uint32_t ring = sm32(smem);
  if (tid == 0) { s_misc[38] = blockIdx.x * SH; s_misc[39] = SH; *tailp = TailP{P.ws, P.cnt, P.flag, P.out, P.dbg, P.qkv, vsc0, P.qstride, P.fused, 0}; }

  __syncthreads();
  while (true) {
    const int SHw = s_misc[39], cta_lo = (int)blockIdx.x * SHw, cta_hi = min(s_cs[B], cta_lo + SHw);
    int s = s_misc[38];
    if (s >= cta_hi) break;
    const int b0 = find_req(s_cs, B, s);
    int e = cta_hi;
    if (b0 + NPW <= B) e = min(e, s_cs[b0 + NPW]);
    const int nw = e - s;
    const int npc = find_req(s_cs, B, e - 1) - b0 + 1;
    if (tid < 34) s_misc[tid] = -1;
    if (tid == 41 || tid == 42) s_misc[tid] = 0;
    if (tid == 36) s_misc[36] = b0;
    if (tid == 37) s_misc[37] = npc;
    if (tid == 40) s_misc[34] = e;
    uint8_t* qs = (uint8_t*)(smem + RING_BYTES + EXTRA_BYTES + TAB_INTS * 4 + IDX_BYTES + SORT_BYTES);
    uint32_t qr0, qr1, wk0 = 0, wk1 = 0, wv0 = 0, wv1 = 0;
    int ob = -1; long long oloc = 0;
    const float ksv = ksc0, vsv = vsc0;
    {
      const uint16_t* qk0 = P.qkv + (size_t)b0 * P.qstride + warp * 64 + 2 * lane;
      qr0 = __ldg((const uint32_t*)qk0);
      qr1 = (npc > 1) ? __ldg((const uint32_t*)(qk0 + P.qstride)) : 0u;
      if (s == (int)blockIdx.x * SHw) {
        for (int bb = warp; bb < B; bb += 16) if (s_nst[bb] > 0 && (s_cs[bb + 1] - 1) / SHw == (int)blockIdx.x) { ob = bb; break; }
        if (ob >= 0) {
          const uint16_t* row = P.qkv + (size_t)ob * P.qstride;
          oloc = __ldg(P.cache_loc + ob);
          const uint2 wk = *(const uint2*)(row + 1024 + (lane >> 4) * 64 + 4 * (lane & 15)), wv = *(const uint2*)(row + 1152 + 4 * lane);
          wk0 = wk.x; wk1 = wk.y; wv0 = wv.x; wv1 = wv.y;
        }
      }
    }
    __syncthreads();
    const int wlo = s + (int)(((long long)nw * warp) / 16), whi = s + (int)(((long long)nw * (warp + 1)) / 16);
    const int n = whi - wlo;

    int cb = 0, ci = 0, cn = 0, xb = 0, xi = 0, xn = 0;
    uint4 qraw[2];
    uint32_t pre[3 - 1], ix[3];
    bool defer = false;
    const uint32_t wring = ring + warp * WARP_RING;
    auto load_q = [&](int bq) __attribute__((always_inline)) {
      const uint32_t qa_ = sm32(smem) + (RING_BYTES + EXTRA_BYTES + TAB_INTS * 4 + IDX_BYTES + SORT_BYTES) + (bq & 1) * 1024;
      const uint4 q0_ = lds128(qa_ + g * 64 + 16 * j), q1_ = lds128(qa_ + (8 + g) * 64 + 16 * j);
      qraw[0] = q0_; qraw[1] = q1_;
      (void)0;
    };
    auto next_idx = [&]() -> uint32_t {
      uint32_t r = 0;
      if (xb < B) {
        const int t = (xi << 4) + (lane & 15);
        if (t < s_len[xb]) r = (uint32_t)__ldg(P.pt + (size_t)xb * P.maxp + t);
        if (++xi == xn) { ++xb; xi = 0; xn = (xb < B) ? s_nst[xb] : 0x7fffffff; }
      }
      return r;
    };
    if (n > 0) {
      cb = find_req(s_cs, B, wlo); ci = wlo - s_cs[cb]; cn = s_nst[cb];
      xb = cb; xi = ci; xn = cn;
      bool dep = false;
#pragma unroll
      for (int q = 0; q < 3 - 1; ++q) {
        dep = dep || (xi == xn - 1);
        pre[q] = next_idx();
      }
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        dep = dep || (xi == xn - 1);
        ix[q] = next_idx();
      }
      if (dep) pdl_wait();
      defer = dep && (s == (int)blockIdx.x * SHw);
    }
    const bool fast_issued = (s == (int)blockIdx.x * SHw) && fs[warp] != 0;
    const bool early_issue = false;
    ws_prep(P.qkv, P.qstride, P.kc, P.vc, P.cache_loc, ksv, vsv, qs, s_cs, s_nst, B, SHw, (int)blockIdx.x, b0, npc, s == (int)blockIdx.x * SHw, warp, lane,
            qr0, qr1, ob, wk0, wk1, wv0, wv1, oloc, s, nw);
    if (n > 0 && !defer && !early_issue && !fast_issued) {
#pragma unroll
      for (int q = 0; q < 3 - 1; ++q) {
        if (q < n) issue_stage(wring + q * SLOT_BYTES, pre[q], P.kc, P.vc, lane, pol);
        cp_commit();
      }
    }
    __syncthreads();
    if (defer) {
#pragma unroll
      for (int q = 0; q < 3 - 1; ++q) {
        if (q < n) issue_stage(wring + q * SLOT_BYTES, pre[q], P.kc, P.vc, lane, pol);
        cp_commit();
      }
    }
    if (n > 0) {
      load_q(cb);
      int cslot = 0, islot = 3 - 1, c = 0;
      const bool filt = (P.nreg > 1) && (n >= 3) && (ci + n < cn);
      int* fb = (int*)(smem + FB_OFF) + warp * FB_N;
      const int* prow = P.pt + (size_t)cb * P.maxp + 16 * (ci + 2);
      const int ntf = 16 * (n - 2), ngr = (ntf + 31) >> 5, nreg = P.nreg;
      const unsigned rmul = P.rmul, ltm = (1u << lane) - 1u;
      int wp = 0, pr = 0, gi = 0;
      auto refill = [&]() __attribute__((always_inline)) {
        uint32_t v[GPR]; int gp[GPR];
#pragma unroll
        for (int u = 0; u < GPR; ++u) {
          const int t = (gi << 5) + lane;
          gp[u] = (pr < nreg && t < ntf) ? pr : -1;
          v[u] = (gp[u] >= 0) ? (uint32_t)__ldg(prow + t) : 0u;

          if (pr < nreg && ++gi == ngr) { gi = 0; ++pr; }
        }
#pragma unroll
        for (int u = 0; u < GPR; ++u) {
          const bool mt = gp[u] >= 0 && (int)__umulhi(v[u], rmul) == gp[u];
          const unsigned m = __ballot_sync(0xffffffffu, mt);
          if (mt) fb[(wp + __popc(m & ltm)) & (FB_N - 1)] = (int)v[u];
          wp += __popc(m);
        }
      };
      if (filt) { while (wp < 32 && pr < nreg) refill(); __syncwarp(); }
      bool first_seg = true;
      while (c < n) {
        const int bseg = cb;
        const int segn = min(n - c, cn - ci);
        if (!first_seg) {
          load_q(bseg);
        }
        first_seg = false;
        uint32_t qa[2][4][2];
#pragma unroll
          for (int kvh = 0; kvh < 2; ++kvh) {
            const uint32_t ww[4] = {qraw[kvh].x, qraw[kvh].y, qraw[kvh].z, qraw[kvh].w};
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) { qa[kvh][cc][0] = ww[cc]; qa[kvh][cc][1] = 0u; }
          }
        float O[2][4][4];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int d = 0; d < 4; ++d) O[a][b][d] = 0.f;
        float lq[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, mq[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
        const int Lb = s_len[bseg];
        for (int k = 0; k < segn; ++k, ++c) {
          cp_wait<3 - 2>();
          __syncwarp();
          if (c + 3 - 1 < n) issue_stage(wring + islot * SLOT_BYTES, filt ? (uint32_t)fb[((c << 4) + (lane & 15)) & (FB_N - 1)] : ix[0], P.kc, P.vc, lane, pol);
          cp_commit();
          if (!filt) { ix[0] = ix[1]; ix[1] = ix[2]; ix[2] = next_idx(); }

          const uint32_t sb = wring + cslot * SLOT_BYTES;
          const int nvalid = Lb - ((ci + k) << 4);
          if (nvalid >= 16) stage16t<false>(sb, qa, O, lq, mq, g, j, cL, 16);
          else stage16t<true>(sb, qa, O, lq, mq, g, j, cL, nvalid);
          if (filt) { const int tg = min(ntf, (c + 4) << 4); while (wp < tg && pr < nreg) refill(); }
          cslot = (cslot == 3 - 1) ? 0 : cslot + 1;
          islot = (islot == 3 - 1) ? 0 : islot + 1;
        }
        ci += segn;
        if (ci == cn) { ++cb; ci = 0; cn = (cb < B) ? s_nst[cb] : 0x7fffffff; }
        const bool last = (c == n);
        if (last) { cp_wait<0>(); __syncwarp(); }

        float* slot = last ? (float*)(smem + warp * WARP_RING) : extra;
        {
#pragma unroll
          for (int kvh = 0; kvh < 2; ++kvh)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float f = ex2(fminf(mq[kvh][h], 80.f));
              float l = lq[kvh][h] * f;
              l += __shfl_xor_sync(0xffffffffu, l, 4); l += __shfl_xor_sync(0xffffffffu, l, 8); l += __shfl_xor_sync(0xffffffffu, l, 16);
              lq[kvh][h] = l;
#pragma unroll
              for (int mt = 0; mt < 4; ++mt) { O[kvh][mt][h] *= f; O[kvh][mt][2 + h] *= f; }
            }
        }
#pragma unroll
        for (int kvh = 0; kvh < 2; ++kvh)
#pragma unroll
          for (int ee = 0; ee < 2; ++ee) {
            float4 v0 = make_float4(O[kvh][0][ee], O[kvh][0][2 + ee], O[kvh][1][ee], O[kvh][1][2 + ee]);
            float4 v1 = make_float4(O[kvh][2][ee], O[kvh][2][2 + ee], O[kvh][3][ee], O[kvh][3][2 + ee]);
            float* dst = slot + (kvh * 8 + 2 * j + ee) * RS + 8 * g;
            *(float4*)dst = v0; *(float4*)(dst + 4) = v1;
          }
        if (g == 0) { slot[16 * RS + 2 * j] = lq[0][0]; slot[16 * RS + 2 * j + 1] = lq[0][1]; slot[16 * RS + 8 + 2 * j] = lq[1][0]; slot[16 * RS + 9 + 2 * j] = lq[1][1]; }
        if (lane == 0) { if (last) atomicOr(&s_misc[41 + (bseg - b0)], 1 << warp); else s_misc[33] = bseg - b0; }
      }
    }
    __syncthreads();

    if constexpr (EARLY) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    cta_tail(tailp, smem);

    if (tid == 0) s_misc[38] = s_misc[34];
    __syncthreads();
  }
}
}
void decode_full_batch(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor ksc,
                 torch::Tensor vsc, torch::Tensor out, torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor dbg, double qlog, int64_t fused, int64_t pdl, int64_t early) {
  const int B = (int)lens.size(0);
  TORCH_CHECK(B <= MAXB, "batch too large");
  float* ws; int* cnt; int* flag;
  cudaGetSymbolAddress((void**)&ws, g_ws); cudaGetSymbolAddress((void**)&cnt, g_cnt); cudaGetSymbolAddress((void**)&flag, g_flag);
  Params P{(const uint8_t*)q8.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), pt.data_ptr<int>(),
           lens.data_ptr<int>(), ksc.data_ptr<float>(), vsc.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), ws,
           cnt, flag, dbg.numel() ? (unsigned long long*)dbg.data_ptr() : nullptr, (const uint16_t*)qkv.data_ptr(), (const long long*)cache_loc.data_ptr(),
           (int)qkv.stride(0), (int)fused, B, (int)pt.stride(0), (float)qlog, 0u, 0, 0u, 1};
  {
    const long long rows = kc.numel() / 128;
    if (NREG > 1 && rows >= 4096 && B >= 0) { P.nreg = NREG; P.rmul = (unsigned)((((unsigned long long)NREG) << 32) / (unsigned long long)rows); }
  }
  TORCH_CHECK(!early || B == 16, "early trigger requires batch 16");
  auto kernel = early ? decode_full_true_values<true> : decode_full_true_values<false>;
  static bool attr[2] = {false, false};
  if (!attr[!!early]) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES); attr[!!early] = true; }
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int active_blocks = 0;
  cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks, kernel, THREADS, SMEM_BYTES);
  TORCH_CHECK(err == cudaSuccess && active_blocks >= 1, "cooperative grid does not fit");
  void* args[] = {&P};
  err = cudaLaunchCooperativeKernel((const void*)kernel,
      dim3(nsm), dim3(THREADS), args, SMEM_BYTES, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "cooperative launch failed: ", cudaGetErrorString(err));
}

}

namespace verify_full {

namespace {
constexpr int NST = 4;
constexpr int NV = 2;
constexpr int AHEAD = 3;
constexpr int MAXSEG = 32;
constexpr int NIDX = 8;
constexpr int V16_OFF = (4 + 4) * 16384;
constexpr int ONES_OFF = V16_OFF + NV * 32768;
'''
    + _SHARED_SOURCE_23
    + r'''
'''
    + _SHARED_SOURCE_22
    + r'''
'''
    + _SHARED_SOURCE_3
    + r'''
__device__ __forceinline__ uint32_t bt_pack(float lo, float hi, float bias) {
  uint32_t p = __byte_perm(__float_as_uint(lo + bias), __float_as_uint(hi + bias), 0x5410);
  return p;
}

'''
    + _SHARED_SOURCE_33
    + r'''
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(0x7B807B80u));
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b) : "r"(b), "r"(0x7B807B80u));
}

'''
    + _SHARED_SOURCE_41
    + r'''
'''
    + _SHARED_SOURCE_20
    + r'''}
__device__ __forceinline__ int gate_dim(int group) {
  return 16*(group>>1)+4*(group&1);
}
__device__ __forceinline__ uint4 gate_load(const __nv_bfloat16 *row,int group) {
  const int d=gate_dim(group);
  const uint2 a=*(const uint2*)(row+d),b=*(const uint2*)(row+d+8);
  return make_uint4(a.x,a.y,b.x,b.y);
'''
    + _SHARED_SOURCE_10
    + r'''template <bool ReverseSegments> __device__ int g_kvflag[64];
template <bool ReverseSegments>
__global__ void __launch_bounds__(512, 1)
    verify_full_ring4(const uint8_t *__restrict__ q8,
'''
    + _SHARED_SOURCE_24
    + r'''
'''
    + _SHARED_SOURCE_18
    + r'''  if (wg == 1) {
'''
    + _SHARED_SOURCE_2
    + r'''      if (wtid == 0) { atomicAdd(g_kvflag<ReverseSegments> + bq, 1);
      }
    }
  }
  if (tid < 32) {
    const int G = nsplit;
    const int nb = tid < batch ? seqlens[tid] : 0;
    const int Tb = (nb + 127) >> 7;
    const unsigned live = __ballot_sync(0xffffffffu, tid < batch && Tb > 0);
    int incl = Tb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    const int Pb = incl - Tb;
    const int Ttot = __shfl_sync(0xffffffffu, incl, 31);
    const int Ge = min(G, Ttot);
    const int rho = (Ttot >= 8 * Ge) ? 5 : 0;
    const int U = Ttot + rho * (batch - 1);
    auto first_tile = [&](int c) -> int {
      if (c >= Ge) return Ttot;
      const int tau = (int)(((long long)c * U + Ge - 1) / Ge);
      int cand = Ttot;
      if (tid < batch && Tb > 0) {
        const int umin = Pb + rho * tid, umax = Pb + Tb - 1 + rho * tid;
        cand = tau <= umin ? Pb : (tau <= umax ? tau - rho * tid : Ttot);
      }
      return __reduce_min_sync(0xffffffffu, cand);
    };
    const long long lo = first_tile((int)blockIdx.x), hi = first_tile((int)blockIdx.x + 1);
    const unsigned m = __ballot_sync(0xffffffffu, tid < batch && (long long)incl > lo);
    int ns = 0, tot = 0;
    for (int bq = (m ? __ffs(m) - 1 : batch); bq < batch && ns < MAXSEG; bq++) {
      const int Pq = __shfl_sync(0xffffffffu, Pb, bq), Tq = __shfl_sync(0xffffffffu, Tb, bq);
      const int nq = __shfl_sync(0xffffffffu, nb, bq);
      if ((long long)Pq >= hi) break;
      const int tb = (int)max(lo, (long long)Pq) - Pq, te = (int)min(hi, (long long)Pq + Tq) - Pq;
      if (te <= tb) continue;
      const int cf = (int)(((long long)(Pq + rho * bq) * Ge) / U);
      const int cl = (int)(((long long)(Pq + Tq - 1 + rho * bq) * Ge) / U);
      int bm_q0 = 0, bm_q1 = 128;
      {
        const int ncq = cl - cf + 1, rk = (int)blockIdx.x - cf;
        const unsigned before = live & ((1u << bq) - 1u);
        const unsigned after = live & (0xfffffffeu << bq);
        const int prev = 31 - __clz(before), next = __ffs(after) - 1;
        const bool bf = before && (long long)cf * U <= (long long)(Pq - 1 + rho * prev) * Ge;
        const bool bl = after && (long long)(cl + 1) * U > (long long)(Pq + Tq + rho * next) * Ge;
        const int bwu = batch <= 20 ? 0 : 2;
        int W = 0, cw = 0, wr = 4;
        for (int r = 0; r < ncq; r++) {
          const int w = ((r == 0 && bf) || (r == ncq - 1 && bl)) ? bwu : 4;
          if (r == rk) { cw = W; wr = w; }
          W += w;
        }
        if (W == 0) {
          W = ncq; cw = rk; wr = 1;
        }
        bm_q0 = 128 * cw / W;
        bm_q1 = 128 * (cw + wr) / W;
      }
      if (tid == 0) {
        int *e = (int *)segt + 2 + ns * 8;
        e[0] = bq; e[1] = tb; e[2] = te - tb; e[3] = nq; e[4] = (int)blockIdx.x - cf; e[5] = cl - cf + 1;
        e[6] = bm_q0; e[7] = bm_q1;
      }
      ns++;
      tot += te - tb;
    }
    if (tid == 0) {
      segt[0] = ns;
      if constexpr (ReverseSegments) {
        if (batch <= 20)
          for (int i = 0, j = ns - 1; i < j; i++, j--) {
            int *ei = (int *)segt + 2 + i * 8, *ej = (int *)segt + 2 + j * 8;
            for (int k = 0; k < 8; k++) { const int x = ei[k]; ei[k] = ej[k]; ej[k] = x; }
          }
      }
      segt[1] = tot;
      segt[2 + 8 * MAXSEG] = 0;
    }
  }
  if (tid == 32) {
    for (int i = 0; i < 4; i++) {
      mbar_init(bar_full + 8 * i, 128);
      mbar_init(bar_empty + 8 * i, 8);
    }
    for (int i = 0; i < 4; i++) {
      mbar_init(bar_fullv + 8 * i, 128);
      mbar_init(bar_emptyv + 8 * i, 4);
    }
    for (int i = 0; i < NIDX; i++) mbar_init(bar_idx + 8 * i, 128);
    for (int i = 0; i < NV; i++) {
      mbar_init(bar_full16 + 8 * i, 4);
      mbar_init(bar_empty16 + 8 * i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 2048 / 16; i += 512) sts128(ones + 16 * i, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
  fence_async_smem();
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(40));
    const int c16 = wtid & 7, g = wtid >> 3;
    const int nseg = segt[0];
    int gb = 0;
    const uint64_t pol = policy_evict_first();
    for (int sg = 0; sg < nseg; sg++) {
      const int b = segt[2 + sg * 8], tb = segt[3 + sg * 8], cnt = segt[4 + sg * 8], n = segt[5 + sg * 8];
      const int *ptb = pt + (size_t)b * max_pages;
      bool kvw = false;
      for (int k = 0; k < AHEAD && k < cnt; k++) {
        const int slot = (gb + k) % NIDX, p0 = (tb + k) * 128 + wtid;
        const bool ok = p0 < n;
        cpa4(sidx + slot * 512 + wtid * 4, ptb + (ok ? p0 : 0), ok ? 4 : 0);
        cpa_arrive(bar_idx + 8 * slot);
      }
      for (int it = 0; it < cnt; it++) {
        const int gt = gb + it;
        const int st = gt % 4, slot = gt % NIDX, sv = gt % 4;
        const uint32_t ph = (gt / 4) & 1, iph = (gt / NIDX) & 1, phv = (gt / 4) & 1;
        mbar_wait(bar_idx + 8 * slot, iph);
        const uint4 ia = lds128(sidx + slot * 512 + g * 32), ib = lds128(sidx + slot * 512 + g * 32 + 16);
        const uint32_t idx[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
        mbar_wait(bar_empty + 8 * st, ph ^ 1);
        if (!kvw && (tb + it) * 128 + 127 >= n - 8) {
          kvw = true;
          if (wtid == 0) {
            int seen;
            do {
              asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(seen) : "l"(g_kvflag<ReverseSegments> + b) : "memory");
            } while (seen < 2);
          }
          bar_sync(4, 128);
        }
        const uint32_t kd = ring + st * 16384 + g * 1024, vd = vring + sv * 16384 + g * 1024;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t off = i * 128 + ((c16 ^ i) << 4);
          const size_t src = (size_t)idx[i] * 128 + c16 * 16;
          cpa16h(kd + off, kc + src, pol);
        }
        cpa_arrive(bar_full + 8 * st);
        mbar_wait(bar_emptyv + 8 * sv, phv ^ 1);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t off = i * 128 + ((c16 ^ i) << 4);
          const size_t src = (size_t)idx[i] * 128 + c16 * 16;
          cpa16h(vd + off, vc + src, pol);
        }
        cpa_arrive(bar_fullv + 8 * sv);
        if (it + AHEAD < cnt) {
          const int k = it + AHEAD, slot2 = (gb + k) % NIDX, p0 = (tb + k) * 128 + wtid;
          const bool ok = p0 < n;
          cpa4(sidx + slot2 * 512 + wtid * 4, ptb + (ok ? p0 : 0), ok ? 4 : 0);
          cpa_arrive(bar_idx + 8 * slot2);
        }
      }
      gb += cnt;
    }
    return;
  }
  if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(56));

    const int r = wtid;
    const int ntot = segt[1];
    for (int cv = 0; cv < ntot; cv++) {
      const int st = cv % 4, vs = cv % NV;
      mbar_wait(bar_fullv + 8 * st, (cv / 4) & 1);
      const uint32_t vt = vring + st * 16384 + r * 128, vb = v16 + vs * 32768 + r * 128;
      {
        uint4 wv[8];
#pragma unroll
        for (int cc = 0; cc < 8; cc++) wv[cc] = lds128(vt + ((cc ^ (r & 7)) << 4));
        __syncwarp();
        if ((threadIdx.x & 31) == 0) mbar_arrive(bar_emptyv + 8 * st);
        mbar_wait(bar_empty16 + 8 * vs, ((cv / NV) & 1) ^ 1);
#pragma unroll
        for (int cc = 0; cc < 8; cc++) {
          uint32_t f[8];
          e4m3x4_to_bf16s(wv[cc].x, f[0], f[1]);
          e4m3x4_to_bf16s(wv[cc].y, f[2], f[3]);
          e4m3x4_to_bf16s(wv[cc].z, f[4], f[5]);
          e4m3x4_to_bf16s(wv[cc].w, f[6], f[7]);
          const uint32_t hb = vb + (cc >> 2) * 16384;
          const int j0 = 2 * (cc & 3);
          sts128(hb + ((j0 ^ (r & 7)) << 4), f[0], f[1], f[2], f[3]);
          sts128(hb + (((j0 + 1) ^ (r & 7)) << 4), f[4], f[5], f[6], f[7]);
        }
      }
      fence_async_smem();
      __syncwarp();
      if (ln == 0) {
        mbar_arrive(bar_full16 + 8 * vs);
      }
'''
    + _SHARED_SOURCE_40
    + r'''  float o[36];
  uint32_t p2[32];
#pragma unroll
  for (int i = 0; i < 32; i++) p2[i] = 0u;
  float s[64];

  const int bar_me = 1 + h, bar_other = 2 - h;
  if (h == 1) asm volatile("bar.arrive 1, 256;" ::: "memory");
  const int nseg = segt[0];
  int gb = 0;
  auto issue_pv = [&](const int i) {
    const uint32_t vb = v16 + ((gb + i) % NV) * 32768 + h * 16384;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const uint32_t vs = vb + kk * 2048;
      wgmma_pvb(o, p2[4 * kk], p2[4 * kk + 1], p2[4 * kk + 2], p2[4 * kk + 3], mkdesc(vs, ones - vs, 1024));
    }
'''
    + _SHARED_SOURCE_12
    + r'''    fence_r(p2);
    wg_fence();
  };
  auto pass = [&]() { asm volatile("bar.arrive %0, 256;" ::"r"(bar_other) : "memory"); };
  auto settle = [&]() {
    wg_wait<0>();
    fence_f(s);
    fence_f(o);
    fence_r(p2);
'''
    + _SHARED_SOURCE_1
    + r'''    for (int i = 0; i < 36; i++) o[i] = 0.f;
'''
    + _SHARED_SOURCE_47
    + r'''      softmax_tile<false>(s, p2, phase_bias, 0, 0);
      mid(i);
      if (final_seg) { if (i == ntiles - 8) ; if (i == ntiles - 4) ; }
    }
    for (int i = na; i < ntiles - 1; i++) {
      const int pos0 = (tb + i) * 128;
      softmax_tile<true>(s, p2, phase_bias, jr0 + seq - pos0 - 2 * (ln & 3), jr1 + seq - pos0 - 2 * (ln & 3));
      mid(i);
      if (final_seg) { if (i == ntiles - 8) ; if (i == ntiles - 4) ; }
    }
    {
      const int i = ntiles - 1, pos0 = (tb + i) * 128;
      softmax_tile<true>(s, p2, phase_bias, jr0 + seq - pos0 - 2 * (ln & 3), jr1 + seq - pos0 - 2 * (ln & 3));
      wait_v16(i);
      turn();
      issue_pv(i);
      wg_commit();
      if (!(h == 1 && final_seg)) pass();
      settle();
      release16(i);
    }
    gb += ntiles;

    const size_t pb = (size_t)(b * nslot + rank) * 2 + h;
    float *po = wso + pb * 4096;
#pragma unroll
    for (int jj=0;jj<4;jj++) {
      const int col=16*jj+4*(ln&3);
      *(float4*)(po+rA*64+col)=make_float4(o[8*jj],o[8*jj+1],o[8*jj+4],o[8*jj+5]);
      *(float4*)(po+rB*64+col)=make_float4(o[8*jj+2],o[8*jj+3],o[8*jj+6],o[8*jj+7]);
    }
    if ((ln & 3) == 0) {
      wsl[pb * 64 + rA] = o[32];
      wsl[pb * 64 + rB] = o[34];
    }

    bar_sync(3, 256);

    if (tid == 256) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(cnt + b * 1) : "memory");
  }

'''
    + _SHARED_SOURCE_28
    + r'''      gv0 = gate_load(g_qkv + (size_t)tok0 * (size_t)g_sqkv + 20 * 64 + head0 * 64, t & 7);
'''
    + _SHARED_SOURCE_32
    + r'''
'''
    + _SHARED_SOURCE_34
    + r'''      const int kv = pair >> 6, row = pair & 63, d0 = (t & 7) * 8;
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = 0.f;
      float l = 0.f;
      for (int sp0 = 0; sp0 < nc; sp0 += 10) {
        float lv[10];
        float4 va[10], vb[10];
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const bool ok = valid && sp0 + u < nc;
          const size_t bs = (size_t)(b * nslot + (ok ? sp0 + u : 0)) * 2 + kv;
          lv[u] = ok ? __ldcg(wsl + bs * 64 + row) : 0.f;
'''
    + _SHARED_SOURCE_54
    + r'''        }
#pragma unroll
        for (int u = 0; u < 10; u++) {
          l += lv[u];
          acc[0] += va[u].x; acc[1] += va[u].y; acc[2] += va[u].z; acc[3] += va[u].w;
          acc[4] += vb[u].x; acc[5] += vb[u].y; acc[6] += vb[u].z; acc[7] += vb[u].w;
        }
      }
      const float inv = __fdividef(vscale * 1.f, l);
      __nv_bfloat16 *dst = out + ((size_t)(b * 8 + (row >> 3)) * 16 + kv * 8 + (row & 7)) * 64 + gate_dim(t & 7);
      uint4 u;
      {
        const int tok = b * 8 + (row >> 3), head = kv * 8 + (row & 7);
        const uint4 gv = (j == (t >> 3)) ? gv0 : gate_load(g_qkv + (size_t)tok * (size_t)g_sqkv + 20 * 64 + head * 64, t & 7);
        u = epi_math(acc[0], acc[1], acc[4], acc[5], acc[2], acc[3], acc[6], acc[7], inv, gv, 0xFFu << (ln & ~7));
      }
      *(uint2*)dst=make_uint2(u.x,u.y);
      *(uint2*)(dst+8)=make_uint2(u.z,u.w);
'''
    + _SHARED_SOURCE_58
    + r'''        g_kvflag<ReverseSegments>[bb0] = 0;
      }
      if (prev1 == nc1 - 1) {
        cnt[bb1 * 1] = 0;
        cnt[(batch + bb1) * 1] = 0;
        g_kvflag<ReverseSegments>[bb1] = 0;
      }
    }

    return;
  }
  for (int sg = 0; sg < nseg; sg++) {
    const int b = segt[2 + sg * 8], rank = segt[6 + sg * 8], nc = segt[7 + sg * 8];
'''
    + _SHARED_SOURCE_44
    + r'''      gv0 = gate_load(g_qkv + (size_t)tok0 * (size_t)g_sqkv + 20 * 64 + head0 * 64, t & 7);
'''
    + _SHARED_SOURCE_55
    + r'''
'''
    + _SHARED_SOURCE_35
    + r'''      float l = 0.f;
      for (int sp0 = 0; sp0 < nc; sp0 += 10) {
        float lv[10];
        float4 va[10], vb[10];
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const bool ok = valid && sp0 + u < nc;
          const size_t bs = (size_t)(b * nslot + (ok ? sp0 + u : 0)) * 2 + kv;
          lv[u] = ok ? __ldcg(wsl + bs * 64 + row) : 0.f;
'''
    + _SHARED_SOURCE_54
    + r'''        }
#pragma unroll
        for (int u = 0; u < 10; u++) {
          l += lv[u];
          acc[0] += va[u].x;
          acc[1] += va[u].y;
          acc[2] += va[u].z;
          acc[3] += va[u].w;
          acc[4] += vb[u].x;
          acc[5] += vb[u].y;
          acc[6] += vb[u].z;
          acc[7] += vb[u].w;
        }
      }
      const float inv = __fdividef(vscale * 1.f, l);
      __nv_bfloat16 *dst = out + ((size_t)(b * 8 + (row >> 3)) * 16 + kv * 8 + (row & 7)) * 64 + gate_dim(t & 7);
      uint4 u;
      {
        const int tok = b * 8 + (row >> 3), head = kv * 8 + (row & 7);
        const uint4 gv = (pair == q0 + (t >> 3)) ? gv0 : gate_load(g_qkv + (size_t)tok * (size_t)g_sqkv + 20 * 64 + head * 64, t & 7);
        u = epi_math(acc[0], acc[1], acc[4], acc[5], acc[2], acc[3], acc[6], acc[7], inv, gv, 0xFFu << (ln & ~7));
      }
      *(uint2*)dst=make_uint2(u.x,u.y);
      *(uint2*)(dst+8)=make_uint2(u.z,u.w);
    }
    bar_sync(3, 256);
    if (tid == 256) {
      const int prev = ptk2;
      if (prev == nc - 1) {
        cnt[b * 1] = 0;
        cnt[(batch + b) * 1] = 0;
        g_kvflag<ReverseSegments>[b] = 0;
      }
    }
  }

}
}

template <bool ReverseSegments>
void run(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso,
'''
    + _SHARED_SOURCE_49
    + r'''    cudaFuncSetAttribute(verify_full_ring4<ReverseSegments>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC);
    init = true;
  }
  dim3 grid((unsigned)nsplit);
  verify_full_ring4<ReverseSegments><<<grid, 512, SMEM_ALLOC, at::cuda::getCurrentCUDAStream()>>>(
'''
    + _SHARED_SOURCE_27
    + r'''
void verify_full_wide(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso,
            torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c,
            double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc) {
  run<false>(kc, vc, pt, seqlens, out, wso, wsl, wsm, cnt, batch, nsplit, nslot, c, vscale, qkv, sqkv, loc);
}

void verify_full_narrow(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso,
            torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c,
            double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc) {
  run<true>(kc, vc, pt, seqlens, out, wso, wsl, wsm, cnt, batch, nsplit, nslot, c, vscale, qkv, sqkv, loc);
}

}

namespace decode_sliding_narrow {
namespace cg = cooperative_groups;
namespace s1 {
constexpr int D = 64, QKV_STRIDE = 2304, NTHR = 11 * 32, NC = 6, NTMAX = (128 + 6 - 1) / 6, NTL = 127 - NTMAX * (6 - 1), TPW = (NTMAX + 11 - 1) / 11, TILE_B = 4096;
constexpr int SM_TILES = NTMAX * TILE_B, RX_F = NC * 512 + NC * 16, SMEM = SM_TILES + RX_F * 4 + 11 * 16 * 4 + 16;
constexpr float OFFSET2 = 9.5f;
constexpr unsigned FULL = 0xffffffffu;
struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* cache_loc;
  uint8_t* kc; uint8_t* vc; const float* inv_freq; __nv_bfloat16* out; int ptw; float qscale;
};
__device__ __forceinline__ void cvt2(unsigned r, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(r));
}
__device__ __forceinline__ unsigned pack_f16(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *(unsigned*)&h; }
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) { return __nv_cvt_float2_to_fp8x2(make_float2(round_bf(lo), round_bf(hi)), __NV_SATFINITE, __NV_E4M3); }
'''
    + _SHARED_SOURCE_46
    + r'''  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned i2h(unsigned w) { return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u); }
__device__ __forceinline__ unsigned movtrans(unsigned x) { unsigned r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* f) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__device__ __forceinline__ void rope_sc(float x, float* sn, float* co) {
  const float k = rintf(x * 0.15915494309189535f);
  float r = fmaf(-k, 6.28318548202514648f, x);
  r = fmaf(-k, -1.7484555314695172e-7f, r);
  __sincosf(r, sn, co);
}
__device__ __forceinline__ unsigned wsel(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void waitn(int n) {
  switch (n) { case 0: waitg<0>(); break; case 1: waitg<1>(); break; case 2: waitg<2>(); break; case 3: waitg<3>(); break;
               case 4: waitg<4>(); break; case 5: waitg<5>(); break; case 6: waitg<6>(); break; case 7: waitg<7>(); break;
               case 8: waitg<8>(); break; case 9: waitg<9>(); break; case 10: waitg<10>(); break; default: waitg<11>(); break; }
}
__device__ __forceinline__ void st_async2(const float* p, int dst, float x, float y, uint32_t mb) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
__device__ __forceinline__ void st_async1(const float* p, int dst, float x, uint32_t mb) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}
__device__ __forceinline__ unsigned pk_bf16(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *(unsigned*)&v; }
__device__ __forceinline__ float bf_lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ int fK(int r) { return ((r & 1) << 2) | ((r >> 1) & 3); }
__device__ __forceinline__ int fV(int r) { return r & 7; }
template <int LGP> __device__ __forceinline__ int slot_of(const int* row, int p) {
  if constexpr (LGP == 0) return __ldg(row + p); else return (__ldg(row + (p >> LGP)) << LGP) | (p & ((1 << LGP) - 1));
}

template <int LGP = 0>
__global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(NTHR, 1) step(const Args a) {
  extern __shared__ __align__(128) unsigned char sm[];
  float* Rx = (float*)(sm + SM_TILES);
  float* Rl = Rx + NC * 512;
  float* Lw = Rl + NC * 16;
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(Lw + 11 * 16);
  cg::cluster_group cluster = cg::this_cluster();
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int rank = (int)cluster.block_rank(), b = blockIdx.x / NC;
  ;
  const int nt = min(NTMAX, 128 - NTMAX * rank), T0 = NTMAX * rank;
  const __nv_bfloat16* tok = a.qkv + (size_t)b * QKV_STRIDE;
  const uint32_t smb = (uint32_t)__cvta_generic_to_shared(sm);
  if (t == 0) {
    const int nown0 = (16 - rank + NC - 1) / NC;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mbar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mbar), "r"((NC - 1) * nown0 * 132) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int seq = __ldg(a.seq_lens + b);
  uint4 qa[2][2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    qa[h][0] = __ldg((const uint4*)(tok + (8 * h + gi) * D + 16 * tg));
    qa[h][1] = __ldg((const uint4*)(tok + (8 * h + gi) * D + 16 * tg + 8));
  }
  const float4 if0 = __ldg((const float4*)a.inv_freq + 2 * tg), if1 = __ldg((const float4*)a.inv_freq + 2 * tg + 1);
  const int nown = (16 - rank + NC - 1) / NC, hd = rank + NC * w;
  unsigned graw = 0;
  if (w < nown) graw = __ldg((const unsigned*)(tok + 1280 + hd * D + 2 * lane));
  const int smin = 2047 - seq;
  int ptv[TPW];
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 11 * j, s = (T0 + lt) * 16 + (lane & 15);
    ptv[j] = 0;
    if constexpr (LGP == 0) {
      if (lt < nt && s < 2047 && s >= smin) ptv[j] = __ldg(a.pt + (size_t)b * a.ptw + (seq - 2047 + s));
    } else {
      if (lt < nt && s < 2047 && s >= smin) ptv[j] = slot_of<LGP>(a.pt + (size_t)b * a.ptw, seq - 2047 + s);
    }
  }
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 11 * j;
    if (lt < nt) {
      const uint32_t kt = smb + lt * TILE_B, vt = kt + 2048;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = (lane >> 3) + 4 * i, part = lane & 7, s = (T0 + lt) * 16 + r;
        const int prow = __shfl_sync(FULL, ptv[j], r);
        const int sz = (s < 2047 && s >= smin) ? 16 : 0;
        if (s != 2047 && 0 != 4) {
          cp16(kt + r * 128 + ((part ^ fK(r)) << 4), a.kc + (size_t)prow * 128 + part * 16, sz);
          if (!1) cp16(vt + r * 128 + ((part ^ fV(r)) << 4), a.vc + (size_t)prow * 128 + part * 16, sz);
        }
      }
    }
    commit();
  }
  ;
  float sn[8], co[8];
  {
    const float iv[8] = {if0.x, if0.y, if0.z, if0.w, if1.x, if1.y, if1.z, if1.w};
    const float seqf = (float)seq;
#pragma unroll
    for (int j = 0; j < 8; j++) rope_sc(seqf * iv[j], &sn[j], &co[j]);
  }
  unsigned qb[2][4][2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float f[16];
    unpack_bf16x8(qa[h][0], f); unpack_bf16x8(qa[h][1], f + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += f[i] * f[i];
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float o[16];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float xe = (f[2 * j] * sc), xo = (f[2 * j + 1] * sc);
      o[2 * j] = xe * co[j] - xo * sn[j]; o[2 * j + 1] = xe * sn[j] + xo * co[j];
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qb[h][ks][0] = pack_f16((o[4 * ks]) * a.qscale, (o[4 * ks + 1]) * a.qscale); qb[h][ks][1] = pack_f16((o[4 * ks + 2]) * a.qscale, (o[4 * ks + 3]) * a.qscale);
    }
  }
  if (rank == NC - 1 && w == NTL % 11) {
    const int hh = lane >> 4, d0 = 4 * (lane & 15);
    const uint2 kr = __ldg((const uint2*)(tok + 1024 + hh * D + d0)), vr = __ldg((const uint2*)(tok + 1152 + hh * D + d0));
    const long long loc = __ldg(a.cache_loc + b);
    float f[4] = {__uint_as_float(kr.x << 16), __uint_as_float(kr.x & 0xffff0000u), __uint_as_float(kr.y << 16), __uint_as_float(kr.y & 0xffff0000u)};
    float ss = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(FULL, ss, x);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float o[4];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      float s_, c_;
      rope_sc((float)seq * __ldg(a.inv_freq + (d0 >> 1) + u), &s_, &c_);
      const float xe = (f[2 * u] * sc), xo = (f[2 * u + 1] * sc);
      o[2 * u] = xe * c_ - xo * s_; o[2 * u + 1] = xe * s_ + xo * c_;
    }
    const unsigned kw = (unsigned)f8x2(o[0], o[1]) | ((unsigned)f8x2(o[2], o[3]) << 16);
    const float g[4] = {__uint_as_float(vr.x << 16), __uint_as_float(vr.x & 0xffff0000u), __uint_as_float(vr.y << 16), __uint_as_float(vr.y & 0xffff0000u)};
    const unsigned vw = (unsigned)f8x2(g[0], g[1]) | ((unsigned)f8x2(g[2], g[3]) << 16);
    *(unsigned*)(a.kc + (size_t)loc * 128 + hh * D + d0) = kw;
    *(unsigned*)(a.vc + (size_t)loc * 128 + hh * D + d0) = vw;
    const int ch = (hh * D + d0) >> 4, off = (hh * D + d0) & 15;
    unsigned char* kt = sm + NTL * TILE_B;
    *(unsigned*)(kt + 15 * 128 + ((ch ^ fK(15)) << 4) + off) = kw;
    *(unsigned*)(kt + 2048 + 15 * 128 + ((ch ^ fV(15)) << 4) + off) = vw;
  }
#pragma unroll
  for (int j = 0; j < TPW; j++) {
    const int lt = w + 11 * j;
    if (lt < nt) {
      const uint32_t vt = smb + lt * TILE_B + 2048;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = (lane >> 3) + 4 * i, part = lane & 7, s = (T0 + lt) * 16 + r;
        const int prow = __shfl_sync(FULL, ptv[j], r);
        const int sz = (s < 2047 && s >= smin) ? 16 : 0;
        if (s != 2047 && 0 != 4) cp16(vt + r * 128 + ((part ^ fV(r)) << 4), a.vc + (size_t)prow * 128 + part * 16, sz);
      }
    }
    commit();
  }
  float o[2][4][4];
  float le[2] = {0.f, 0.f}, lo[2] = {0.f, 0.f}, me[2] = {-INFINITY, -INFINITY}, mo[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
  {
    constexpr int NG = 1 ? 2 * TPW : TPW;
    float sc[TPW][2][4];
#pragma unroll
    for (int j = 0; j < TPW; j++) {
      const int lt = w + 11 * j;
      if (lt >= nt) break;
      waitn(NG - 1 - j);
      __syncwarp();
      const unsigned char* kt = sm + lt * TILE_B;
      const int sb = (T0 + lt) * 16;
      const bool ok0 = sb + gi >= smin, ok1 = sb + gi + 8 >= smin;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const uint4 k0 = *(const uint4*)(kt + gi * 128 + (((4 * h + tg) ^ fK(gi)) << 4));
        const uint4 k1 = *(const uint4*)(kt + (gi + 8) * 128 + (((4 * h + tg) ^ fK(gi + 8)) << 4));
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          unsigned a0, a1, a2, a3;
          cvt2(wsel(k0, ks), a0, a2);
          cvt2(wsel(k1, ks), a1, a3);
          mma16816(c, a0, a1, a2, a3, qb[h][ks][0], qb[h][ks][1]);
        }
        sc[j][h][0] = ok0 ? c[0] : -INFINITY; sc[j][h][1] = ok0 ? c[1] : -INFINITY;
        sc[j][h][2] = ok1 ? c[2] : -INFINITY; sc[j][h][3] = ok1 ? c[3] : -INFINITY;
        me[h] = fmaxf(me[h], fmaxf(sc[j][h][0], sc[j][h][2])); mo[h] = fmaxf(mo[h], fmaxf(sc[j][h][1], sc[j][h][3]));
      }
    }
    ;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) { me[h] = fmaxf(me[h], __shfl_xor_sync(FULL, me[h], x)); mo[h] = fmaxf(mo[h], __shfl_xor_sync(FULL, mo[h], x)); }
#pragma unroll
    for (int j = 0; j < TPW; j++) {
      const int lt = w + 11 * j;
      if (lt >= nt) break;
      if (1) { waitn(TPW - 1 - j); __syncwarp(); }
      if (lt + 11 >= nt) ;
      const unsigned char* vt = sm + lt * TILE_B + 2048;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float mue = (me[h] == -INFINITY) ? 0.f : me[h], muo = (mo[h] == -INFINITY) ? 0.f : mo[h];
        const float p0 = ex2(sc[j][h][0] - mue), p1 = ex2(sc[j][h][1] - muo), p2 = ex2(sc[j][h][2] - mue), p3 = ex2(sc[j][h][3] - muo);
        le[h] += p0 + p2; lo[h] += p1 + p3;
        const unsigned b0 = movtrans(pack_f16(p0, p1)), b1 = movtrans(pack_f16(p2, p3));
        uint2 vr[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int r = 2 * tg + (u & 1) + 8 * (u >> 1);
          vr[u] = *(const uint2*)(vt + r * 128 + (((4 * h + (gi >> 1)) ^ fV(r)) << 4) + 8 * (gi & 1));
        }
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          const unsigned sel = (mt & 1) ? 0x7362u : 0x5140u;
          const unsigned x0 = (mt < 2) ? vr[0].x : vr[0].y, y0 = (mt < 2) ? vr[1].x : vr[1].y;
          const unsigned x1 = (mt < 2) ? vr[2].x : vr[2].y, y1 = (mt < 2) ? vr[3].x : vr[3].y;
          unsigned a0, a1, a2, a3;
          cvt2(__byte_perm(x0, y0, sel), a0, a1);
          cvt2(__byte_perm(x1, y1, sel), a2, a3);
          mma16816(o[h][mt], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  }
  {
    float* Ow = (float*)(sm + w * TILE_B);
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) { le[h] += __shfl_xor_sync(FULL, le[h], x); lo[h] += __shfl_xor_sync(FULL, lo[h], x); }
      const float we = (me[h] == -INFINITY) ? 0.f : ex2(fminf(me[h] - OFFSET2, 100.f)), wo = (mo[h] == -INFINITY) ? 0.f : ex2(fminf(mo[h] - OFFSET2, 100.f));
      const float ve = we * (0 ? 256.f : 1.f), vo = wo * (0 ? 256.f : 1.f);
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
        *(uint2*)((unsigned*)Ow+((h*4+mt)*32+lane)*2)=make_uint2(
          pk_bf16(o[h][mt][0]*ve,o[h][mt][1]*vo),pk_bf16(o[h][mt][2]*ve,o[h][mt][3]*vo));
      if (false) {
      float* pe = Ow + (8 * h + 2 * tg) * 64 + 8 * gi;
      float* po = pe + 64;
      *(float4*)pe = make_float4(o[h][0][0] * ve, o[h][0][2] * ve, o[h][1][0] * ve, o[h][1][2] * ve);
      *(float4*)(pe + 4) = make_float4(o[h][2][0] * ve, o[h][2][2] * ve, o[h][3][0] * ve, o[h][3][2] * ve);
      *(float4*)po = make_float4(o[h][0][1] * vo, o[h][0][3] * vo, o[h][1][1] * vo, o[h][1][3] * vo);
      *(float4*)(po + 4) = make_float4(o[h][2][1] * vo, o[h][2][3] * vo, o[h][3][1] * vo, o[h][3][3] * vo);
      }
      if (gi == 0) { Lw[w * 16 + 8 * h + 2 * tg] = le[h] * we; Lw[w * 16 + 8 * h + 2 * tg + 1] = lo[h] * wo; }
    }
  }
  ;
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  ;
  {
    constexpr int EPT = 1024 / NTHR;
    float v[EPT];
#pragma unroll
    for (int e = 0; e < EPT; e++) v[e] = 0.f;
#pragma unroll
    for (int x = 0; x < (2 >= 2 ? 0 : 11); x++) {
      const float* src = (const float*)(sm + x * TILE_B) + EPT * t;
#pragma unroll
      for (int e = 0; e < EPT; e++) v[e] += src[e];
    }
    if (t < 256) {
      float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int x = 0; x < 11; x++) {
        const uint2 q=*(const uint2*)((const unsigned*)(sm+x*TILE_B)+2*t);
        u.x+=bf_lo(q.x);u.y+=bf_hi(q.x);u.z+=bf_lo(q.y);u.w+=bf_hi(q.y);
      }
      const int k4 = t >> 5, ln = t & 31;
      const int head = 8 * (k4 >> 2) + 2 * (ln & 3), dim = 8 * (ln >> 2) + 2 * (k4 & 3);
      float* d0=Rx+rank*512+head*32+(dim>>1);
      float* d1=d0+32;
      const unsigned w0=pk_bf16(u.x,u.z),w1=pk_bf16(u.y,u.w);
      if(head%NC!=rank)st_async1(d0,head%NC,__uint_as_float(w0),mbar);else *(unsigned*)d0=w0;
      if((head+1)%NC!=rank)st_async1(d1,(head+1)%NC,__uint_as_float(w1),mbar);else *(unsigned*)d1=w1;
    }
    if (false) {
    const int head = (EPT * t) >> 6, own = head % NC;
    float* dst = Rx + rank * 1024 + EPT * t;
    if (own != rank) dst = cluster.map_shared_rank(dst, own);
    if (EPT == 4) *(float4*)dst = make_float4(v[0], v[1], v[2], v[3]);
    else if (EPT == 2) *(float2*)dst = make_float2(v[0], v[1]);
    else { for (int e = 0; e < EPT; e++) dst[e] = v[e]; }
    }
    if (t < 16) {
      float l = 0.f;
#pragma unroll
      for (int x = 0; x < 11; x++) l += Lw[x * 16 + t];
      float* dl = Rl + rank * 16 + t;
      if (t % NC != rank) st_async1(dl, t % NC, l, mbar); else *dl = l;
    }
  }
  float sg0 = 0.f, sg1 = 0.f;
  if (1) { sg0 = 1.f / (1.f + __expf(-__uint_as_float(graw << 16))); sg1 = 1.f / (1.f + __expf(-__uint_as_float(graw & 0xffff0000u))); }
  __syncthreads();
  if (w < nown) asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" :: "r"(mbar) : "memory");
  ;
  if (0 == 3) return;
  if (w < nown) {
    float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
    for (int x = 0; x < NC; x++) {
      const unsigned rw=*(const unsigned*)(Rx+x*512+hd*32+lane);
      n0+=bf_lo(rw);n1+=bf_hi(rw);den+=Rl[x*16+hd];
    }
    const float inv = 1.f / fmaxf(den, 0x1p-120f), v0 = (n0 * inv), v1 = (n1 * inv);
    float sq = v0 * v0 + v1 * v1;
#pragma unroll
    for (int x = 16; x; x >>= 1) sq += __shfl_xor_sync(FULL, sq, x);
    const float rn = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
    const float y0 = v0 * rn * (1 ? sg0 : (1.f / (1.f + __expf(-g0)))), y1 = v1 * rn * (1 ? sg1 : (1.f / (1.f + __expf(-g1))));
    *(__nv_bfloat162*)(a.out + (size_t)b * 1024 + hd * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
  ;
}
}
void init_decode_sliding_narrow() {
  cudaFuncSetAttribute(s1::step<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
  cudaFuncSetAttribute(s1::step<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
  cudaFuncSetAttribute(s1::step<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1::SMEM);
}
void decode_sliding_narrow(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor) {
  s1::Args a;
  a.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = page_table.data_ptr<int>();
  a.cache_loc = (const long long*)cache_loc.data_ptr<int64_t>();
  a.kc = (uint8_t*)k_cache.data_ptr(); a.vc = (uint8_t*)v_cache.data_ptr();
  a.inv_freq = inv_freq.data_ptr<float>();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.ptw = (int)page_table.size(1);
  a.qscale = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  const int B = (int)seq_lens.size(0);
  const int pgs = (int)k_cache.size(1);
  if (pgs == 16) s1::step<4><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
  else if (pgs == 64) s1::step<6><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
  else s1::step<0><<<B * s1::NC, s1::NTHR, s1::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
}

}

namespace verify_full_single {
namespace v8 {

constexpr int D = 64;
constexpr int NROW = 64;
constexpr int NWG = 4;
constexpr int NT = NWG * 128;
constexpr int NCH = 64;
constexpr int TILE = 64;
constexpr int NTILE = 20;
constexpr int NI = NTILE / NWG;
constexpr int CHUNK = TILE * NTILE;
constexpr int QPR = 32;
constexpr int OWS = 72;

constexpr int SQ = 4096, SK = 4096, SVR = 4096, SV = 8192;
constexpr int WGB = 4 * (SK + SVR) + 2 * SV;
constexpr int OFF_Q = 0, OFF_W = SQ;
constexpr int SONES = 2048;
constexpr int OFF_ONES = SQ + NWG * WGB;
constexpr int SMEM = OFF_ONES + SONES;
static_assert(NROW * OWS * 4 + NROW * 4 <= WGB, "a warpgroup's partial fits in its own ring area");

static_assert(3 >= 2 && 3 <= 4, "the prologue cannot exceed the ring");
#define CP_WAIT_TILE(i) { if ((i) == 0) cp_wait<younger(0)>(); else if ((i) == 1) cp_wait<younger(1)>(); else if ((i) == 2) cp_wait<younger(2)>(); \
                          else if ((i) == 3) cp_wait<younger(3)>(); else cp_wait<younger(4)>(); }
static_assert(NI == 5, "CP_WAIT_TILE lists the five tiles of a warpgroup");
__host__ __device__ constexpr int younger(int j) {
  int n = 0;
  for (int k = j + 1; k < NI; k++) { const int at = (k < 3) ? -1 : (k - 3 + 1); if (at < j) n++; }
  return n;
}

struct Args {
  const __nv_bfloat16* qkv;
  int qs;
'''
    + _SHARED_SOURCE_59
    + r'''  int ptw;
  float qk_scale;
  float sc2;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
'''
    + _SHARED_SOURCE_51
    + _SHARED_SOURCE_56
    + r'''template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N> __device__ __forceinline__ void reg_fence(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i])::"memory");
}

__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint64_t swz) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo & 0x3FFFF) >> 4) << 16;
  d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32;
  d |= swz << 62;
  return d;
}

#define R32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), "+f"(x[8]), "+f"(x[9]), \
  "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), \
  "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), \
  "+f"(x[30]), "+f"(x[31])
#define D32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

__device__ __forceinline__ uint64_t uniform_desc(uint64_t d) {
  const unsigned lo=__shfl_sync(0xffffffffu,(unsigned)d,0);
  return (d&0xffffffff00000000ull)|lo;
}

__device__ __forceinline__ void wgmma_qk(float (&s)[32], uint64_t ad, uint64_t bd, int accumulate) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " D32 ", %32, %33, p, 1, 1;\n}\n"
               : R32(s) : "l"(ad), "l"(bd), "r"(accumulate));
}

#define R36(x) R32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
#define D36 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}"

__device__ __forceinline__ void wgmma_pv72(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd, int accumulate) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 " D36 ", {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
               : R36(o) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd), "r"(accumulate));
}
template <int N> __device__ __forceinline__ void reg_fence36(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i])::"memory");
}
__device__ __forceinline__ void st_rec(float2* p,float a,float b,unsigned tag) {
 asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(p),"f"(a),"f"(b):"memory");
}
__device__ __forceinline__ uint4 ld_rec(const float2* p) {
 uint4 v;asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.z):"l"(p):"memory");v.y=v.w=0;return v;
}
__device__ __forceinline__ void st_den(float* p,float x,unsigned tag){*p=x;}

__device__ __forceinline__ unsigned bt_pack(float lo, float hi,float bias) {
  unsigned p = __byte_perm(__float_as_uint(lo + bias), __float_as_uint(hi + bias), 0x5410);
  asm("min.u16x2 %0, %1, %2;" : "=r"(p) : "r"(p), "r"(0x6f806f80u));
  return p;
}

__device__ __forceinline__ void e4m3x4_to_bf16(unsigned w, unsigned& a, unsigned& b) {
  unsigned x0,x1;
  asm("prmt.b32 %0,%1,%2,0x9180;":"=r"(x0):"r"(w),"r"(0u));
  asm("prmt.b32 %0,%1,%2,0xb3a2;":"=r"(x1):"r"(w),"r"(0u));
  a=(x0<<4)&0x87f087f0u;
  b=(x1<<4)&0x87f087f0u;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(0x7B807B80u));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b) : "r"(b), "r"(0x7B807B80u));
}

__device__ __forceinline__ unsigned short f8x2(float lo, float hi) { return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* f) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}

__device__ __noinline__ void store_new(Args a, int tp, int seq, int h, uint32_t kb, uint32_t vr) {
  const int t = threadIdx.x, w = (t >> 5) & 3, gi = (t & 31) >> 2, tg = t & 3;
    {
      bool isnew[2];
      bool anynew = false;
#pragma unroll
      for (int tl = 0; tl < 2; tl++) { const int d0 = tp + 16 * w + 8 * tl + gi - seq; isnew[tl] = (d0 >= 0 && d0 < 8); anynew |= isnew[tl]; }
      if (__any_sync(0xffffffffu, anynew)) {
#pragma unroll
        for (int tl = 0; tl < 2; tl++) {
          const int jn = isnew[tl] ? (tp + 16 * w + 8 * tl + gi - seq) : 0;
          const __nv_bfloat16* srck = a.qkv + (size_t)jn * a.qs + 1024 + h * D + 16 * tg;
          float x[16];
          unpack_bf16x8(*(const uint4*)srck, x); unpack_bf16x8(*(const uint4*)(srck + 8), x + 8);
          float ss = 0.f;
#pragma unroll
          for (int e = 0; e < 16; e++) ss += x[e] * x[e];
          ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          unsigned wd[4];
#pragma unroll
          for (int e = 0; e < 4; e++) wd[e] = (unsigned)f8x2(bf16r(x[4 * e] * sc), bf16r(x[4 * e + 1] * sc)) | ((unsigned)f8x2(bf16r(x[4 * e + 2] * sc), bf16r(x[4 * e + 3] * sc)) << 16);
          float y[16];
          const __nv_bfloat16* srcv = a.qkv + (size_t)jn * a.qs + 1152 + h * D + 16 * tg;
          unpack_bf16x8(*(const uint4*)srcv, y); unpack_bf16x8(*(const uint4*)(srcv + 8), y + 8);
          unsigned wv[4];
#pragma unroll
          for (int e = 0; e < 4; e++) wv[e] = (unsigned)f8x2(y[4 * e], y[4 * e + 1]) | ((unsigned)f8x2(y[4 * e + 2], y[4 * e + 3]) << 16);
          if (isnew[tl]) {
            const uint4 kn = make_uint4(wd[0], wd[1], wd[2], wd[3]), vn = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            {
              const int r = 16 * w + 8 * tl + gi;
              sts128(kb + r * 64 + ((tg ^ ((r >> 1) & 3)) << 4), kn);
              sts128(vr + r * 64 + tg * 16, vn);
            }
            const long long loc = __ldg(a.cache_loc + jn);
            *(uint4*)(a.kcw + ((size_t)loc * 2 + h) * D + 16 * tg) = kn;
            *(uint4*)(a.vcw + ((size_t)loc * 2 + h) * D + 16 * tg) = vn;
          }
        }
      }
    }
}

template <int LGP, bool FULL> __device__ __forceinline__ void body(const Args a) {
  if (threadIdx.x == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.cache_loc));
  extern __shared__ __align__(1024) uint8_t smem[];
  const int t = threadIdx.x, wgi = t >> 7, w = (t >> 5) & 3, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int h = blockIdx.x / NCH, c = blockIdx.x % NCH;
  const uint32_t sb = smem_u32(smem);
  const uint32_t qsm = sb + OFF_Q;
  uint2 qu0[4], qu1[4];
  if (wgi == 0) {
    const int qh0 = h * 8 + gi;
    const __nv_bfloat16* q0 = a.qkv + (size_t)(2 * w) * a.qs + qh0 * D + 4 * tg;
    const __nv_bfloat16* q1 = a.qkv + (size_t)(2 * w + 1) * a.qs + qh0 * D + 4 * tg;
#pragma unroll
    for (int k = 0; k < 4; k++) { qu0[k] = __ldg((const uint2*)(q0 + 16 * k)); qu1[k] = __ldg((const uint2*)(q1 + 16 * k)); }
  }
  const uint32_t wb = sb + OFF_W + wgi * WGB;
  const uint32_t kring = wb, vraw = wb + 4 * SK, vf16 = wb + 4 * (SK + SVR);
  const uint64_t qd0=uniform_desc(mkdesc(qsm,16,512,2));
  const uint64_t kd0=uniform_desc(mkdesc(kring,16,512,2));
  const uint64_t vd0=uniform_desc(mkdesc(vf16,sb+OFF_ONES-vf16,1024,1));

  auto tpos = [&](int i) { return c * CHUNK + TILE * (wgi + NWG * i); };

  int row[NI][2];
#pragma unroll
  for (int i = 0; i < NI; i++)
#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
      const int s = tpos(i) + 16 * w + 8 * tl + gi;
      row[i][tl] = (FULL || s < (a.ptw << LGP)) ? ((__ldg(a.pt + (s >> LGP)) << LGP) | (s & ((1 << LGP) - 1))) : 0;
    }
  const int seq = __ldg(a.seq_lens);
  const unsigned tag = 0;
  const int endp = seq + 8;
  int nv = NI;
  if constexpr (!FULL) {
    nv = 0;
#pragma unroll
    for (int i = 0; i < NI; i++) nv += (tpos(i) < endp) ? 1 : 0;
  }

  auto issue_tile = [&](int i) {
    if (i < nv) {
      const uint32_t kd = kring + (i % 4) * SK, vd = vraw + (i % 4) * SVR;
#pragma unroll
      for (int tl = 0; tl < 2; tl++) {
        const int sidx = tpos(i) + 16 * w + 8 * tl + gi, r = 16 * w + 8 * tl + gi;
        const bool ok = FULL || sidx < seq;
        const size_t off = ok ? ((size_t)row[i][tl] * 2 + h) * D + 16 * tg : 0;
        cp16(kd + r * 64 + ((tg ^ ((r >> 1) & 3)) << 4), a.kc + off, ok ? 16 : 0);
        cp16(vd + r * 64 + tg * 16, a.vc + off, ok ? 16 : 0);
      }
    }
    cp_commit();
  };
  issue_tile(0);

  const float sc2 = a.sc2 * a.qk_scale;

  if (wgi == 0) {
    float f0[16], f1[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint2 u0 = qu0[k], u1 = qu1[k];
      f0[4 * k] = __uint_as_float(u0.x << 16); f0[4 * k + 1] = __uint_as_float(u0.x & 0xffff0000u);
      f0[4 * k + 2] = __uint_as_float(u0.y << 16); f0[4 * k + 3] = __uint_as_float(u0.y & 0xffff0000u);
      f1[4 * k] = __uint_as_float(u1.x << 16); f1[4 * k + 1] = __uint_as_float(u1.x & 0xffff0000u);
      f1[4 * k + 2] = __uint_as_float(u1.y << 16); f1[4 * k + 3] = __uint_as_float(u1.y & 0xffff0000u);
    }
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) { s0 = fmaf(f0[k], f0[k], s0); s1 = fmaf(f1[k], f1[k], s1); }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    const float i0 = rsqrtf(s0 * (1.f / 64.f) + 1e-5f) * sc2, i1 = rsqrtf(s1 * (1.f / 64.f) + 1e-5f) * sc2;
    const int r0 = 16 * w + gi, r1 = r0 + 8;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const unsigned p0 = (unsigned)f8x2(f0[4 * k] * i0, f0[4 * k + 1] * i0) | ((unsigned)f8x2(f0[4 * k + 2] * i0, f0[4 * k + 3] * i0) << 16);
      const unsigned p1 = (unsigned)f8x2(f1[4 * k] * i1, f1[4 * k + 1] * i1) | ((unsigned)f8x2(f1[4 * k + 2] * i1, f1[4 * k + 3] * i1) << 16);
      const int b = 16 * k + 4 * tg;
      sts32(qsm + r0 * 64 + ((((b >> 4) ^ ((r0 >> 1) & 3))) << 4) + (b & 15), p0);
      sts32(qsm + r1 * 64 + ((((b >> 4) ^ ((r1 >> 1) & 3))) << 4) + (b & 15), p1);
    }
    for (int e = t; e < SONES / 4; e += 128) sts32(sb + OFF_ONES + 4 * e, 0x3F803F80u);
    fence_async_smem();
    asm volatile("bar.arrive 5, %0;" :: "n"(NT) : "memory");
  }
#pragma unroll
  for (int i = 1; i < 3 && i < NI; i++) issue_tile(i);

  const float bias0=65663.f+.125f*(float)gi;
  const float bias1=bias0;
  constexpr int NO = 36;
  float o[NO], s[32];
  uint32_t pc[16];
  const int cutbase = seq + 2 * w + 1;

  if (nv == 0 && wgi != 0) bar_sync(5, NT);
#pragma unroll
  for (int i = 0; i < NI; i++) {
    if (i >= nv) break;

    CP_WAIT_TILE(i);
    const uint32_t kb = kring + (i % 4) * SK, vr = vraw + (i % 4) * SVR, vb = vf16 + (i & 1) * SV;
    const int tp = tpos(i);

    if constexpr (!FULL) if (tp + TILE > seq && tp < seq + 8) store_new(a, tp, seq, h, kb, vr);

#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
      const int r = 16 * w + 8 * tl + gi;
      const uint4 raw = lds128(vr + r * 64 + tg * 16);
      uint4 x, y;
      e4m3x4_to_bf16(raw.x, x.x, x.y); e4m3x4_to_bf16(raw.y, x.z, x.w);
      e4m3x4_to_bf16(raw.z, y.x, y.y); e4m3x4_to_bf16(raw.w, y.z, y.w);
      sts128(vb + r * 128 + (((2 * tg) ^ (r & 7)) << 4), x);
      sts128(vb + r * 128 + (((2 * tg + 1) ^ (r & 7)) << 4), y);
    }

    fence_async_smem();
    bar_sync(1 + wgi, 128);
    if (i == 0 && wgi != 0) bar_sync(5, NT);
    if (i >= 1 && i - 1 + 3 < NI) issue_tile(i - 1 + 3);

    wg_fence();
    {
      wgmma_qk(s, qd0, (kd0+(i%4)*(SK/16)), 0);
      wgmma_qk(s, (qd0+2), (kd0+(i%4)*(SK/16)+2), 1);
    }
    wg_commit();
    wg_wait<0>();
    reg_fence(s);

    const int cut0 = cutbase - tp;

    if (!FULL && tp + TILE > seq + 2 * w + 1) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int col = 8 * j + 2 * tg;
        if (col >= cut0) s[4 * j] = -INFINITY;
        if (col + 1 >= cut0) s[4 * j + 1] = -INFINITY;
        if (col >= cut0 + 1) s[4 * j + 2] = -INFINITY;
        if (col + 1 >= cut0 + 1) s[4 * j + 3] = -INFINITY;
      }
    }

#pragma unroll
    for (int j = 0; j < 8; j++) {
      pc[2 * j] = bt_pack(s[4 * j], s[4 * j + 1],bias0);
      pc[2 * j + 1] = bt_pack(s[4 * j + 2], s[4 * j + 3],bias1);
    }

    reg_fence(pc);
    wg_fence();
    {
    wgmma_pv72(o, pc[0], pc[1], pc[2], pc[3], (vd0+(uint64_t)((i&1)*(SV/16))*(1ull-65536ull)), i);
#pragma unroll
    for (int kk4 = 1; kk4 < 4; kk4++)
      wgmma_pv72(o, pc[4 * kk4], pc[4 * kk4 + 1], pc[4 * kk4 + 2], pc[4 * kk4 + 3], (vd0+(uint64_t)((i&1)*(SV/16)+kk4*128)*(1ull-65536ull)), 1);
    }
    wg_commit();
    wg_wait<0>();
    reg_fence36(o);

  }
  if (nv == 0) {
#pragma unroll
    for (int e = 0; e < NO; e++) o[e] = 0.f;
  }

  float l0s, l1s;
  {
    const float l0 = o[32], l1 = o[34];
    l0s = l0; l1s = l1;
    if (wgi != 0) {
      bar_sync(1 + wgi, 128);
      float* ex = (float*)(smem + OFF_W + wgi * WGB);
      float* p0 = ex + (16 * w + gi) * OWS;
      float* p1 = p0 + 8 * OWS;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        *(float2*)(p0 + 8 * j + 2 * tg) = make_float2(o[4 * j], o[4 * j + 1]);
        *(float2*)(p1 + 8 * j + 2 * tg) = make_float2(o[4 * j + 2], o[4 * j + 3]);
      }
      if (tg == 0) { float* lr = ex + NROW * OWS; lr[16 * w + gi] = l0s; lr[16 * w + gi + 8] = l1s; }
    }
  }
  __syncthreads();

  float2* rec = (float2*)a.acc;
  float* den_rec = (float*)(rec + (size_t)2 * NCH * NROW * QPR);
  if (wgi == 0) {
    const int r0 = 16 * w + gi, r1 = r0 + 8;
    float2* q0 = rec + ((size_t)(h * NCH + c) * NROW + r0) * QPR + tg;
    float2* q1 = q0 + 8 * QPR;
    float sa[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      sa[j][0] = o[4 * j]; sa[j][1] = o[4 * j + 1]; sa[j][2] = o[4 * j + 2]; sa[j][3] = o[4 * j + 3];
#pragma unroll
      for (int g = 1; g < NWG; g++) {
        const float* ex = (const float*)(smem + OFF_W + g * WGB);
        const float2 u = *(const float2*)(ex + r0 * OWS + 8 * j + 2 * tg), v = *(const float2*)(ex + r1 * OWS + 8 * j + 2 * tg);
        sa[j][0] += u.x; sa[j][1] += u.y; sa[j][2] += v.x; sa[j][3] += v.y;
      }
    }

#pragma unroll
    for (int j = 0; j < 8; j++) {
      st_rec(q0 + 4 * j, sa[j][0], sa[j][1], tag);
      st_rec(q1 + 4 * j, sa[j][2], sa[j][3], tag);
    }
    if (tg == 0) {
      float ls0 = l0s, ls1 = l1s;
#pragma unroll
      for (int g = 1; g < NWG; g++) { const float* lr = (const float*)(smem + OFF_W + g * WGB) + NROW * OWS; ls0 += lr[r0]; ls1 += lr[r1]; }
      st_den(den_rec + (h * NCH + c) * NROW + r0, ls0, tag);
      st_den(den_rec + (h * NCH + c) * NROW + r1, ls1, tag);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;":::"memory");
}
template <int LGP = 0>
__global__ void __launch_bounds__(NT, 1) step(const Args a) {
  const int c = blockIdx.x % NCH, seq = __ldg(a.seq_lens);
  if ((c + 1) * CHUNK <= seq && (c + 1) * CHUNK <= (a.ptw << LGP)) body<LGP, true>(a); else body<LGP, false>(a);
}
__global__ void merge(Args a) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 extern __shared__ float fin[];
 const int t=threadIdx.x,lane=t&31,h=blockIdx.x/NROW,c=blockIdx.x%NROW;
 const float2* rec=(const float2*)a.acc;
 const float* den_rec=(const float*)(rec+(size_t)2*NCH*NROW*QPR);
  {
    const int jt = c >> 3, hq = h * 8 + (c & 7);
    float gate0 = 0.f, gate1 = 0.f;
    if ((t >> 5) == 0) { gate0 = __bfloat162float(a.qkv[(size_t)jt * a.qs + 1280 + hq * D + lane]); gate1 = __bfloat162float(a.qkv[(size_t)jt * a.qs + 1280 + hq * D + lane + 32]); }
    if((t>>5)==0) {gate0=1.f/(1.f+__expf(-gate0));gate1=1.f/(1.f+__expf(-gate1));}
  asm volatile("griddepcontrol.wait;"::"f"(gate0),"f"(gate1):"memory");
    const int q0=t&15;
    float f[5]={};
#pragma unroll
    for(int z=0;z<NCH/32;z++) {
      const int part=(t>>4)+z*32;
      const float2* src=rec+((size_t)(h*NCH+part)*NROW+c)*QPR+q0;
      uint4 v0=ld_rec(src),v1=ld_rec(src+16);
      f[0]+=__uint_as_float(v0.x);f[1]+=__uint_as_float(v0.z);
      f[2]+=__uint_as_float(v1.x);f[3]+=__uint_as_float(v1.z);
      if(q0==0)f[4]+=den_rec[(h*NCH+part)*NROW+c];
    }
#pragma unroll
    for(int j=0;j<5;j++)f[j]+=__shfl_xor_sync(0xffffffffu,f[j],16);
    if(lane<16) {
      fin[(t>>5)*66+2*q0]=f[0];fin[(t>>5)*66+2*q0+1]=f[1];
      fin[(t>>5)*66+2*q0+32]=f[2];fin[(t>>5)*66+2*q0+33]=f[3];
      if(q0==0)fin[(t>>5)*66+64]=f[4];
    }
    __syncthreads();
    if ((t >> 5) == 0) {
      float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
      for (int x = 0; x < 16; x++) { n0 += fin[x * 66 + lane]; n1 += fin[x * 66 + lane + 32]; den += fin[x * 66 + 64]; }
      const float inv = __frcp_rn(fmaxf(den, 0x1p-120f)), v0 = n0 * inv, v1 = n1 * inv;
      float ss = v0 * v0 + v1 * v1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat16 y0 = __float2bfloat16(v0 * r * gate0), y1 = __float2bfloat16(v1 * r * gate1);
      a.out[(size_t)jt * 1024 + hq * D + lane] = y0; a.out[(size_t)jt * 1024 + hq * D + lane + 32] = y1;

    }

  }
}

}

extern "C" int v8_launch(const void* qkv, int qs, const void* seq_lens, const void* pt, int ptw, const void* cache_loc, void* kc, void* vc, void* out, void* acc,
                         void* counter, float qk_scale_factor, void* stream, int lgp = 0) {
  static bool init = false;
#define V8A(L) { cudaFuncSetAttribute(v8::step<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, v8::SMEM); cudaFuncSetAttribute(v8::step<L>,cudaFuncAttributePreferredSharedMemoryCarveout,100); }
  if (!init) { V8A(0) V8A(4) V8A(6) init = true; }
  v8::Args a;
  a.qkv = (const __nv_bfloat16*)qkv; a.qs = qs; a.seq_lens = (const int*)seq_lens; a.pt = (const int*)pt; a.cache_loc = (const long long*)cache_loc;
  a.kc = (const uint8_t*)kc; a.vc = (const uint8_t*)vc; a.kcw = (uint8_t*)kc; a.vcw = (uint8_t*)vc;
  a.out = (__nv_bfloat16*)out; a.acc = (float*)acc; a.counter = (unsigned*)counter; a.ptw = ptw;
  a.qk_scale = qk_scale_factor;
  a.sc2 = (float)(0.125 * 1.4426950408889634);

  if (lgp == 4) v8::step<4><<<2*v8::NCH,v8::NT,v8::SMEM,(cudaStream_t)stream>>>(a);
  else if (lgp == 6) v8::step<6><<<2*v8::NCH,v8::NT,v8::SMEM,(cudaStream_t)stream>>>(a);
  else v8::step<0><<<2*v8::NCH,v8::NT,v8::SMEM,(cudaStream_t)stream>>>(a);
  cudaError_t rc=cudaGetLastError();
  if(rc!=cudaSuccess)return (int)rc;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t config={};config.gridDim=dim3(2*v8::NROW);config.blockDim=dim3(512);
  config.dynamicSmemBytes=16*66*sizeof(float);config.stream=(cudaStream_t)stream;config.attrs=attr;config.numAttrs=1;
  rc=cudaLaunchKernelEx(&config,v8::merge,a);
  if(rc!=cudaSuccess)return (int)rc;
  return (int)cudaGetLastError();
}

int64_t verify_full_single(torch::Tensor qkv, torch::Tensor seq, torch::Tensor pt, torch::Tensor loc,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor out, torch::Tensor acc,
                torch::Tensor counter, double qk_scale) {
  return v8_launch(qkv.data_ptr(), qkv.stride(0), seq.data_ptr(), pt.data_ptr(), pt.size(1), loc.data_ptr(),
                   kc.data_ptr(), vc.data_ptr(), out.data_ptr(), acc.data_ptr(), counter.data_ptr(),
                   (float)qk_scale, at::cuda::getCurrentCUDAStream(), kc.size(1) == 16 ? 4 : kc.size(1) == 64 ? 6 : 0);
}

}

namespace decode_sliding_single {
namespace cg = cooperative_groups;

namespace d1t {

constexpr int D = 64, G = 8, QKV_STRIDE = 2304;
constexpr int NOWN_MAX = 4;
constexpr int LDFD = 68;
constexpr float OFFSET2 = 9.5f;

'''
    + _SHARED_SOURCE_53
    + r'''  int ptw;
  float qscale;
  int hc;
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, unsigned cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_wait(unsigned long long* b, unsigned parity) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect_arrive(unsigned long long* b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
'''
    + _SHARED_SOURCE_38
    + r'''__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) {
  return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float rcp_fast(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
'''
    + _SHARED_SOURCE_46
    + r'''  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
'''
    + _SHARED_SOURCE_45
    + r'''
template <int LGP> __device__ __forceinline__ int slot_of(const int* pt, int p) {
  if constexpr (LGP == 0) return __ldg(pt + p); else return (__ldg(pt + (p >> LGP)) << LGP) | (p & ((1 << LGP) - 1));
}

template <int CS, int NT, int NWARP, int LGP = 0>
__global__ void __launch_bounds__(NWARP * 32, 1) step(const Args a) {
  constexpr int NTHR = NWARP * 32;
  static_assert(CS * NT * NWARP == 256, "slots: CS * NT * NWARP must be 256 for a 2,048-slot window");
  constexpr int NOWN = CS < NOWN_MAX ? CS : NOWN_MAX;
  constexpr int KPW = 8 * NT, C = NWARP * KPW;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  cg::cluster_group cl = cg::this_cluster();
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int r = (CS > 1) ? (int)cl.block_rank() : 0;
  const int pr = (blockIdx.x - a.hc * CS) / CS, b = pr >> 1, h = pr & 1;

  __shared__ __align__(16) float Of[NWARP][G][LDFD];
  __shared__ float lw[NWARP][G];
  __shared__ __align__(16) float recv2[CS][68];
  __shared__ float2 cs[32];
  __shared__ __align__(8) unsigned Qs[G][34];
  __shared__ unsigned long long mbar;

  if (blockIdx.x < a.hc * CS) {
    const int j = blockIdx.x, L = t * (a.hc * CS) + j;
    if (j == 0 && t < 40 && t >= 36) {
      const char* ln = t < 36 ? (const char*)a.qkv + 128 * t : t == 36 ? (const char*)a.seq_lens : t == 37 ? (const char*)a.cache_loc : t == 38 ? (const char*)a.inv_freq : (const char*)(a.pt + (a.ptw >= (2048 >> LGP) ? a.ptw - (2048 >> LGP) : 0));
      asm volatile("prefetch.global.L2 [%0];" :: "l"(ln) : "memory");
    }
    if (L < 4096) {
      const int s = L >> 1, P = (a.ptw << LGP) - 1 - 2047 + s;
      if (s < 2047 && P >= 0) {
        const int rw = slot_of<LGP>(a.pt, P);
        if (rw < 0) return;
        const uint8_t* ln = ((L & 1) ? a.vc : a.kc) + (size_t)rw * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(ln) : "memory");
      }
    }
    return;
  }
  const int seq_g = (a.ptw << LGP) - 1;
  const int* ptb = a.pt + (size_t)b * a.ptw;
  const int rr = (r + 0) % CS;
  const int s0w = rr * C + w * KPW;
  int row[NT];
  {
    const int p0 = seq_g - 2047 + s0w + gi;
    const unsigned plim = (unsigned)max(seq_g, 0);
    const int* ptq = ptb + p0;
#pragma unroll
    if constexpr (LGP == 0) {
#pragma unroll
      for (int q = 0; q < NT; q++) row[q] = ((unsigned)(p0 + 8 * q) < plim) ? __ldg(ptq + 8 * q) : 0;
    } else {
#pragma unroll
      for (int q = 0; q < NT; q++) row[q] = ((unsigned)(p0 + 8 * q) < plim) ? slot_of<LGP>(ptb, p0 + 8 * q) : 0;
    }
  }
  const int seq = __ldg(a.seq_lens + b);
  const __nv_bfloat16* tok = a.qkv + (size_t)b * QKV_STRIDE;
  uint4 qrow = make_uint4(0, 0, 0, 0);
  const bool has_new = !0 && !0 && (rr == CS - 1) && (w == NWARP - 1);
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv = nk0;
  long long loc = 0;
  if (has_new) {
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(loc) : "l"(a.cache_loc + b));
  }
  const bool owner = r < NOWN;
  const int hs = t >> 6, gh = hs * NOWN + r;
  float gate = 0.f;
  float invf = 0.f;
  if (w == 0) invf = __ldg(a.inv_freq + lane);
  if (CS > 1) {
    if (t == 0) { mbar_init(&mbar, 1); mbar_expect_arrive(&mbar, CS * 260); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (seq != seq_g) {
#pragma unroll
    for (int q = 0; q < NT; q++) {
      const int s = s0w + 8 * q + gi, P = seq - 2047 + s;
      row[q] = (s < 2047 && P >= 0) ? slot_of<LGP>(ptb, P) : 0;
    }
  }

  const int smin = 2047 - seq;
  const unsigned klim = (unsigned)(2047 - smin);
  const int kk0 = s0w + gi - smin, vk0 = s0w + 2 * tg - smin;
  const unsigned long long kb = (unsigned long long)a.kc + (unsigned)(h * D + 16 * tg), vb = (unsigned long long)a.vc + (unsigned)(h * D + 8 * gi);
  uint4 kr[NT];
#pragma unroll
  for (int q = 0; q < NT; q++) {
    kr[q] = make_uint4(0, 0, 0, 0);
    if ((unsigned)(kk0 + 8 * q) < klim) kr[q] = __ldcg((const uint4*)(kb + (unsigned long long)(unsigned)row[q] * 128ull));
  }
  uint2 vr[NT][2];
#pragma unroll
  for (int q = 0; q < NT; q++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const unsigned rw = (unsigned)__shfl_sync(0xffffffffu, row[q], 4 * (2 * tg + e));
      vr[q][e] = make_uint2(0, 0);
      if ((unsigned)(vk0 + 8 * q + e) < klim) vr[q][e] = __ldcg((const uint2*)(vb + (unsigned long long)rw * 128ull));
    }
  }
  unsigned graw = 0;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (w < 2) qrow = ldw4((const uint4*)(tok + (h * G + 4 * w + (lane >> 3)) * D + 8 * (lane & 7)));
  if (has_new) {
      if (gi == 7) {
        const uint4* kp = (const uint4*)(tok + 1024 + h * D + 16 * tg);
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nk0.x), "=r"(nk0.y), "=r"(nk0.z), "=r"(nk0.w) : "l"(kp));
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nk1.x), "=r"(nk1.y), "=r"(nk1.z), "=r"(nk1.w) : "l"(kp + 1));
      }
      if (tg == 3) {
        const uint4* vp = (const uint4*)(tok + 1152 + h * D + 8 * gi);
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nv.x), "=r"(nv.y), "=r"(nv.z), "=r"(nv.w) : "l"(vp));
      }
  }
  if (r < G && w == 0) graw = ldw1((const unsigned*)(tok + 1280 + (h * G + r) * D + 2 * lane));
  if (CS > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (w == 0) {
    float sn, co; sincosf((float)seq * invf, &sn, &co);
    cs[lane] = make_float2(co, sn);
  }
  __syncthreads();
  if (w < 2) {
    float f[8];
    unpack_bf16x8(qrow, f);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += f[i] * f[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * a.qscale;
    const int rr = 4 * w + (lane >> 3), c = lane & 7;
    unsigned wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 cc = cs[4 * c + j];
      const float xe = f[2 * j] * sc, xo = f[2 * j + 1] * sc;
      wq[j] = pack_f16(xe * cc.x - xo * cc.y, xe * cc.y + xo * cc.x);
    }
    *(uint2*)(&Qs[rr][4 * c]) = make_uint2(wq[0], wq[1]);
    *(uint2*)(&Qs[rr][4 * c + 2]) = make_uint2(wq[2], wq[3]);
  }
  __syncthreads();
  uint4 nkr = make_uint4(0, 0, 0, 0); uint2 nvr = make_uint2(0, 0);
  if (has_new) {
    if (gi == 7) {
      float f[16];
      unpack_bf16x8(nk0, f); unpack_bf16x8(nk1, f + 8);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += f[i] * f[i];
      ss += __shfl_xor_sync(0xf0000000u, ss, 1); ss += __shfl_xor_sync(0xf0000000u, ss, 2);
      const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      unsigned wd[4];
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        float o[4];
#pragma unroll
        for (int u = 0; u < 2; u++) {
          const float2 cc = cs[8 * tg + j + u];
          const float xe = f[2 * (j + u)] * sc, xo = f[2 * (j + u) + 1] * sc;
          o[2 * u] = xe * cc.x - xo * cc.y; o[2 * u + 1] = xe * cc.y + xo * cc.x;
        }
        wd[j / 2] = (unsigned)f8x2(bf16r(o[0]), bf16r(o[1])) | ((unsigned)f8x2(bf16r(o[2]), bf16r(o[3])) << 16);
      }
      nkr = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      *(uint4*)(a.kcw + ((size_t)loc * 2 + h) * D + 16 * tg) = nkr;
    }
    if (tg == 3) {
      float f[8];
      unpack_bf16x8(nv, f);
      uint2 v;
      v.x = (unsigned)f8x2(f[0], f[1]) | ((unsigned)f8x2(f[2], f[3]) << 16);
      v.y = (unsigned)f8x2(f[4], f[5]) | ((unsigned)f8x2(f[6], f[7]) << 16);
      nvr = v;
      *(uint2*)(a.vcw + ((size_t)loc * 2 + h) * D + 8 * gi) = v;
    }
  }
  unsigned qa0[4], qa2[4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) { const uint2 pq = *(const uint2*)(&Qs[gi][8 * tg + 2 * ks]); qa0[ks] = pq.x; qa2[ks] = pq.y; }
  float sc[NT][4];
  float m = -INFINITY;
#pragma unroll
  for (int q = 0; q < NT; q++) {
    sc[q][0] = sc[q][1] = sc[q][2] = sc[q][3] = 0.f;
    float sc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      const uint4 kq = (q == NT - 1 && has_new && gi == 7) ? nkr : kr[q];
      const unsigned wk = ks == 0 ? kq.x : ks == 1 ? kq.y : ks == 2 ? kq.z : kq.w;
      if (ks & 1) mma16816(sc2, qa0[ks], 0u, qa2[ks], 0u, cvt_f16x2(wk & 0xffffu), cvt_f16x2(wk >> 16));
      else
      mma16816(sc[q], qa0[ks], 0u, qa2[ks], 0u, cvt_f16x2(wk & 0xffffu), cvt_f16x2(wk >> 16));
    }
    sc[q][0] += sc2[0]; sc[q][1] += sc2[1]; sc[q][2] += sc2[2]; sc[q][3] += sc2[3];
    const int sb = s0w + 8 * q + 2 * tg;
    if (sb < smin) sc[q][0] = -INFINITY;
    if (sb + 1 < smin) sc[q][1] = -INFINITY;
    m = fmaxf(m, fmaxf(sc[q][0], sc[q][1]));
  }
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const float mu = (m == -INFINITY) ? 0.f : m;
  float l = 0.f, p[NT][2];
#pragma unroll
  for (int q = 0; q < NT; q++) { p[q][0] = ex2(sc[q][0] - mu); p[q][1] = ex2(sc[q][1] - mu); l += p[q][0] + p[q][1]; }
  l += __shfl_xor_sync(0xffffffffu, l, 1); l += __shfl_xor_sync(0xffffffffu, l, 2);
  float o[8][4];
#pragma unroll
  for (int nd = 0; nd < 8; nd++) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.f;
#pragma unroll
  for (int q = 0; q < NT; q += 2) {
    const bool two = (q + 1 < NT);
    const unsigned pa0 = pack_f16(p[q][0], p[q][1]), pa2 = two ? pack_f16(p[q + 1][0], p[q + 1][1]) : 0u;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const unsigned wA = (u >> 1) ? 1u : 0u;
      const unsigned sel = (u & 1) ? 0x7362u : 0x5140u;
      const uint2 v1q = (q == NT - 1 && has_new && tg == 3) ? nvr : vr[q][1];
      const unsigned xa = wA ? vr[q][0].y : vr[q][0].x, ya = wA ? v1q.y : v1q.x;
      const unsigned ra = __byte_perm(xa, ya, sel);
      unsigned rb = 0u;
      if (two) { const uint2 v1b = (q + 1 == NT - 1 && has_new && tg == 3) ? nvr : vr[q + 1][1];
                 const unsigned xb = wA ? vr[q + 1][0].y : vr[q + 1][0].x, yb = wA ? v1b.y : v1b.x; rb = __byte_perm(xb, yb, sel); }
      mma16816(o[2 * u], pa0, 0u, pa2, 0u, cvt_f16x2(ra & 0xffffu), two ? cvt_f16x2(rb & 0xffffu) : 0u);
      mma16816(o[2 * u + 1], pa0, 0u, pa2, 0u, cvt_f16x2(ra >> 16), two ? cvt_f16x2(rb >> 16) : 0u);
    }
  }
  {
    const float wm = (m == -INFINITY) ? 0.f : ex2(m - OFFSET2);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      *(float4*)(&Of[w][gi][8 * (2 * tg + e)]) = make_float4(o[0][e] * wm, o[1][e] * wm, o[2][e] * wm, o[3][e] * wm);
      *(float4*)(&Of[w][gi][8 * (2 * tg + e) + 4]) = make_float4(o[4][e] * wm, o[5][e] * wm, o[6][e] * wm, o[7][e] * wm);
    }
    if (tg == 0) lw[w][gi] = l * wm;
  }
  __syncthreads();

  static_assert(NWARP == G && CS >= G, "TAIL2: one warp per head, one owner rank per head");
  {
    float v0 = 0.f, v1 = 0.f, ls = 0.f;
#pragma unroll
    for (int x = 0; x < NWARP; x++) {
      const float2 pv = *(const float2*)(&Of[x][w][2 * lane]);
      v0 += pv.x; v1 += pv.y;
      ls += lw[x][w];
    }
    unsigned ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(&recv2[r][2 * lane])), "r"(w));
    unsigned rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&mbar)), "r"(w));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(ra), "r"(__float_as_uint(v0)), "r"(__float_as_uint(v1)), "r"(rb) : "memory");
    if (lane == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra + 4 * D), "r"(__float_as_uint(ls)), "r"(rb) : "memory");
  }
  if (r >= G || w != 0) {
    return;
  }
  {
    const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
    const float sg0 = rcp_fast(1.f + __expf(-g0)), sg1 = rcp_fast(1.f + __expf(-g1));
    mbar_wait(&mbar, 0);

    float n0[4] = {0.f, 0.f, 0.f, 0.f}, n1[4] = {0.f, 0.f, 0.f, 0.f}, ll[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int x = 0; x < CS; x++) {
      const float2 v = *(const float2*)(&recv2[x][2 * lane]);
      n0[x & 3] += v.x; n1[x & 3] += v.y; ll[x & 3] += recv2[x][D];
    }
    const float Lt = (ll[0] + ll[1]) + (ll[2] + ll[3]);
    const float N0t = (n0[0] + n0[1]) + (n0[2] + n0[3]), N1t = (n1[0] + n1[1]) + (n1[2] + n1[3]);
    const float inv = rcp_fast(Lt);
    const float y0 = N0t * inv, y1 = N1t * inv;
    float ss = y0 * y0 + y1 * y1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float sc2 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *(__nv_bfloat162*)(&a.out[(size_t)b * 1024 + (h * G + r) * D + 2 * lane]) = __floats2bfloat162_rn(y0 * sc2 * sg0, y1 * sc2 * sg1);
  }
}

}

void init_decode_sliding_single() {
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 3>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 5>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 6>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(d1t::step<16, 2, 8, 7>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

void decode_sliding_single(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor) {
  d1t::Args t;
  t.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  t.seq_lens = seq_lens.data_ptr<int>();
  t.pt = page_table.data_ptr<int>();
  t.cache_loc = (const long long*)cache_loc.data_ptr<int64_t>();
  t.kc = (const uint8_t*)k_cache.data_ptr(); t.vc = (const uint8_t*)v_cache.data_ptr();
  t.kcw = (uint8_t*)k_cache.data_ptr(); t.vcw = (uint8_t*)v_cache.data_ptr();
  t.inv_freq = inv_freq.data_ptr<float>();
  t.out = (__nv_bfloat16*)out.data_ptr();
  t.ptw = (int)page_table.size(1);
  t.qscale = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  const int B = (int)seq_lens.size(0);
  t.hc = (B <= 2) ? 2 : 0;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((B * 2 + t.hc) * 16); cfg.blockDim = dim3(256); cfg.stream = s; cfg.attrs = at; cfg.numAttrs = 2;
  const int pgs = (int)k_cache.size(1);
  if (pgs == 2) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 1>, t);
  else if (pgs == 4) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 2>, t);
  else if (pgs == 8) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 3>, t);
  else if (pgs == 16) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 4>, t);
  else if (pgs == 32) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 5>, t);
  else if (pgs == 64) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 6>, t);
  else if (pgs == 128) cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8, 7>, t);
  else cudaLaunchKernelEx(&cfg, d1t::step<16, 2, 8>, t);
}

}

namespace verify_sliding_single {
namespace cg = cooperative_groups;

namespace v1s {

constexpr int CSZ = 8;
constexpr int TG = 4;
constexpr int NTKV = 4;
constexpr int EXR = 7;
constexpr int NW = 8;
constexpr int EXW = NW - 1;
constexpr int D = 64, G = 8, NWARP = NW, NTHR = 32 * NW, QKV_STRIDE = 2304;
constexpr float OFFSET2 = 9.5f;
constexpr int LDFP = 72;
constexpr int OFF_LW = 36864, OFF_STAGE = 37888, OFF_RECV = 46592, OFF_QS = 55296, OFF_MBAR = 59648;
constexpr int SMEM_BYTES = OFF_MBAR + 64;

'''
    + _SHARED_SOURCE_53
    + r'''  int ptw;
  float qscale;
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, unsigned cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_expect_arrive(unsigned long long* b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, unsigned parity) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ unsigned mapa_u32(const void* p, unsigned rank) {
  unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(p)), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_v2(unsigned raddr, float a0, float a1, unsigned rbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(raddr), "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async_b32(unsigned raddr, float v, unsigned rbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(raddr), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cvt_pair(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ unsigned pack_f16(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *(unsigned*)&h; }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) {
  return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
'''
    + _SHARED_SOURCE_46
    + r'''  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int ldv_s32(const int* p, bool pred) {
  int v = 0;
  asm volatile("{ .reg .pred q; setp.ne.u32 q, %2, 0; @q ld.global.nc.s32 %0, [%1]; }" : "+r"(v) : "l"(p), "r"((int)pred) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ldv_v2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ldv_v4(const void* p, bool pred) {
  uint4 v = make_uint4(0, 0, 0, 0);
  asm volatile("{ .reg .pred q; setp.ne.u32 q, %5, 0; @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4]; }" : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((int)pred) : "memory");
  return v;
'''
    + _SHARED_SOURCE_45
    + r'''__device__ __forceinline__ void rope_sincos(float ang, float& sn, float& co) {
  const float nn = rintf(ang * 0.15915494309189535f);
  float rr = fmaf(-nn, 6.28318548202514648f, ang);
  rr = fmaf(nn, 1.7484555314695172e-7f, rr);
  __sincosf(rr, &sn, &co);
}
__device__ __forceinline__ void qprep_fn(const Args& a, unsigned* Qs, int sq, int tokq, int qrho, int lane, const uint4& qr, const float4& ivv) {
    float f[8];
    unpack_bf16x8(qr, f);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += f[i] * f[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * a.qscale;
    const float posf = (float)(sq + tokq);
    const float ivs[4] = {ivv.x, ivv.y, ivv.z, ivv.w};
    unsigned wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float sn, co; rope_sincos(posf * ivs[j], sn, co);
      const float xe = f[2 * j] * sc, xo = f[2 * j + 1] * sc;
      wq[j] = pack_f16(xe * co - xo * sn, xe * sn + xo * co);
    }
    {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int W = 4 * (lane & 7) + i, ks = (W & 7) >> 1, p = W & 1, tgq = W >> 3, slot = (qrho >> 3) + 2 * p;
        Qs[(((ks * 8 + (qrho & 7)) * 4 + tgq) << 2) + slot] = wq[i];
      }
    }
  }


template <int LGP> __device__ __forceinline__ int slot_of(const int* pt, int p) {
  if constexpr (LGP == 0) return __ldg(pt + p); else return (__ldg(pt + (p >> LGP)) << LGP) | (p & ((1 << LGP) - 1));
}

template <int CS, int LGP = 0>
__global__ void __launch_bounds__(NTHR, 1) stepv3(const Args a) {

  constexpr int TPG = 8 / TG, ROWS = TPG * 8, MT = TPG / 2;
  constexpr int NTK = NTKV, KPW = 8 * NTK, C = NWARP * KPW;
  static_assert(CS * C >= 2047, "slots");
  constexpr int NOWN = CS;
  constexpr int RPO = ROWS / NOWN;
  constexpr int NTT = NTK + 1;
  cg::cluster_group cl = cg::this_cluster();
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int r = (int)cl.block_rank();
  const int pr = blockIdx.x / CS, b = pr / (2 * TG), h = (pr / TG) & 1, grp = pr % TG;
  const bool is_extra = (r == EXR) && (w == EXW);

  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* Ow = (float*)smem_raw;
  float* lw = (float*)(smem_raw + OFF_LW);
  float* recv = (float*)(smem_raw + OFF_RECV);
  unsigned* Qs = (unsigned*)(smem_raw + OFF_QS);
  unsigned long long* mbar = (unsigned long long*)(smem_raw + OFF_MBAR);

  const int seq_g = (a.ptw << LGP) - 8;
  const int* ptb = a.pt + (size_t)b * a.ptw;
  const int s0w = r * C + w * KPW;
  int row[NTK];
  {
    const int p0 = seq_g - 2047 + s0w + gi;
    const unsigned plim = (unsigned)max(seq_g, 0);
    const int* ptq = ptb + p0;
#pragma unroll
    if constexpr (LGP == 0) {
#pragma unroll
      for (int q = 0; q < NTK; q++) row[q] = ldv_s32(ptq + 8 * q, (unsigned)(p0 + 8 * q) < plim);
    } else {
#pragma unroll
      for (int q = 0; q < NTK; q++) row[q] = ((unsigned)(p0 + 8 * q) < plim) ? slot_of<LGP>(ptb, p0 + 8 * q) : 0;
    }
  }
  const int seq = ldv_s32(a.seq_lens + b, true);
  const int qrho = 4 * w + (lane >> 3);
  const int tokq = TPG * grp + (qrho >> 3);
  const uint4 qrow = ldv_v4(a.qkv + (size_t)(b * 8 + tokq) * QKV_STRIDE + (h * G + (qrho & 7)) * D + 8 * (lane & 7), qrho < ROWS);
  const float4 iv = __ldg((const float4*)(a.inv_freq + 4 * (lane & 7)));
  unsigned gate2 = 0;
  if (w < RPO) {
    const int rho = r * RPO + w, j = TPG * grp + (rho >> 3), g = rho & 7;
    gate2 = __ldg((const unsigned*)(a.qkv + (size_t)(b * 8 + j) * QKV_STRIDE + 1280 + (h * G + g) * D + 2 * lane));
  }
  const bool is_nb = (r == EXR) && (w >= 4) && (w < 8);
  const int ntk = 2 * (w - 4) + (lane >> 4), nsl = lane & 15;
  uint2 nkk = make_uint2(0, 0), nvv = make_uint2(0, 0);
  float2 nif = make_float2(0.f, 0.f);
  long long nloc = 0;
  if (is_nb) {
    const __nv_bfloat16* tn = a.qkv + (size_t)(b * 8 + ntk) * QKV_STRIDE;
    nkk = __ldg((const uint2*)(tn + 1024 + h * D + 4 * nsl));
    nvv = __ldg((const uint2*)(tn + 1152 + h * D + 4 * nsl));
    nif = __ldg((const float2*)(a.inv_freq + 2 * nsl));
    if (grp == 0) nloc = __ldg(a.cache_loc + b * 8 + ntk);
  }
  if (t == 0) { mbar_init(mbar, 1); mbar_expect_arrive(mbar, CS * RPO * 260); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const bool slow = (seq != seq_g);
  if (slow) {
#pragma unroll
    for (int q = 0; q < NTK; q++) {
      const int s = s0w + 8 * q + gi, P = seq - 2047 + s;
      row[q] = (s < 2047 && P >= 0) ? slot_of<LGP>(ptb, P) : 0;
    }
  }
  const int smin = 2047 - seq;
  const unsigned klim = (unsigned)(2047 - smin);
  const int kk0 = s0w + gi - smin, vk0 = s0w + 2 * tg - smin;
  const unsigned long long kb = (unsigned long long)a.kc + (unsigned)(h * D + 16 * tg), vb = (unsigned long long)a.vc + (unsigned)(h * D + 8 * gi);
  uint4 kr[NTT];
  uint2 vr[NTT][2];
#pragma unroll
  for (int q = 0; q < NTK; q++) {
    kr[q] = make_uint4(0, 0, 0, 0);
    if ((unsigned)(kk0 + 8 * q) < klim) kr[q] = __ldg((const uint4*)(kb + (unsigned long long)(unsigned)row[q] * 128ull));
  }
#pragma unroll
  for (int q = 0; q < NTK; q++) { vr[q][0] = make_uint2(0, 0); vr[q][1] = make_uint2(0, 0); }
  kr[NTK] = make_uint4(0, 0, 0, 0); vr[NTK][0] = make_uint2(0, 0); vr[NTK][1] = make_uint2(0, 0);
  {
    unsigned char* nks = (unsigned char*)(smem_raw + OFF_STAGE);
    unsigned char* nvs = nks + 512;
    if (is_nb) {
      const float x0 = __uint_as_float(nkk.x << 16), x1 = __uint_as_float(nkk.x & 0xffff0000u);
      const float x2 = __uint_as_float(nkk.y << 16), x3 = __uint_as_float(nkk.y & 0xffff0000u);
      float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4); ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float scn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float posf = (float)(seq + ntk);
      float s0, c0, s1, c1; rope_sincos(posf * nif.x, s0, c0); rope_sincos(posf * nif.y, s1, c1);
      const float e0 = x0 * scn, o0 = x1 * scn, e1 = x2 * scn, o1 = x3 * scn;
      const unsigned kw = (unsigned)f8x2(bf16r(e0 * c0 - o0 * s0), bf16r(e0 * s0 + o0 * c0)) | ((unsigned)f8x2(bf16r(e1 * c1 - o1 * s1), bf16r(e1 * s1 + o1 * c1)) << 16);
      const unsigned vw = (unsigned)f8x2(__uint_as_float(nvv.x << 16), __uint_as_float(nvv.x & 0xffff0000u))
                        | ((unsigned)f8x2(__uint_as_float(nvv.y << 16), __uint_as_float(nvv.y & 0xffff0000u)) << 16);
      *(unsigned*)(nks + ntk * 64 + 4 * nsl) = kw;
      *(unsigned*)(nvs + ntk * 64 + 4 * nsl) = vw;
      if (grp == 0) {
        *(unsigned*)(a.kcw + ((size_t)nloc * 2 + h) * D + 4 * nsl) = kw;
        *(unsigned*)(a.vcw + ((size_t)nloc * 2 + h) * D + 4 * nsl) = vw;
      }
      asm volatile("bar.sync 2, 128;" ::: "memory");
      if (is_extra) {
        kr[NTK] = *(const uint4*)(nks + gi * 64 + 16 * tg);
        vr[NTK][0] = *(const uint2*)(nvs + (2 * tg) * 64 + 8 * gi);
        vr[NTK][1] = *(const uint2*)(nvs + (2 * tg + 1) * 64 + 8 * gi);
      }
    }
  }
  auto qprep = [&](int sq, const uint4& qr, const float4& ivv) __attribute__((always_inline)) { qprep_fn(a, Qs, sq, tokq, qrho, lane, qr, ivv); };
  static_assert(MT == 1, "one m-tile per warp");
  uint4 qv[4];
  auto qfrags = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int ks = 0; ks < 4; ks++) qv[ks] = *(const uint4*)(Qs + (((ks * 8 + gi) * 4 + tg) << 2));
  };
  if (w < ROWS / 4) qprep(seq_g, qrow, iv);
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  qfrags();
  if (slow) {
    __syncthreads();
    uint4 qr2 = make_uint4(0, 0, 0, 0); if (qrho < ROWS) qr2 = __ldg((const uint4*)(a.qkv + (size_t)(b * 8 + tokq) * QKV_STRIDE + (h * G + (qrho & 7)) * D + 8 * (lane & 7)));
    if (w < ROWS / 4) qprep(seq, qr2, iv);
    __syncthreads();
    qfrags();
  }
  asm volatile("" ::: "memory");
#pragma unroll
  for (int q = 0; q < NTK; q++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const unsigned rw = (unsigned)__shfl_sync(0xffffffffu, row[q], 4 * (2 * tg + e));
      if ((unsigned)(vk0 + 8 * q + e) < klim) vr[q][e] = ldv_v2((const void*)(vb + (unsigned long long)rw * 128ull));
    }
  }
  float sc[2][NTT][4];
  float mA[2], mB[2];
#pragma unroll
  for (int mm = 0; mm < MT; mm++) { mA[mm] = -INFINITY; mB[mm] = -INFINITY; }
#pragma unroll
  for (int q = 0; q < NTT; q++) {
#pragma unroll
    for (int mm = 0; mm < MT; mm++) sc[mm][q][0] = sc[mm][q][1] = sc[mm][q][2] = sc[mm][q][3] = -INFINITY;
    if (q < NTK || is_extra) {
      float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float c2[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        const unsigned wk = ks == 0 ? kr[q].x : ks == 1 ? kr[q].y : ks == 2 ? kr[q].z : kr[q].w;
        unsigned b0, b1; cvt_pair(wk, b0, b1);
#pragma unroll
        for (int mm = 0; mm < MT; mm++) {
          if (ks & 1) mma16816(c2[mm], qv[ks].x, qv[ks].y, qv[ks].z, qv[ks].w, b0, b1);
          else mma16816(c[mm], qv[ks].x, qv[ks].y, qv[ks].z, qv[ks].w, b0, b1);
        }
      }
#pragma unroll
      for (int mm = 0; mm < MT; mm++) { c[mm][0] += c2[mm][0]; c[mm][1] += c2[mm][1]; c[mm][2] += c2[mm][2]; c[mm][3] += c2[mm][3]; }
      const int ts0 = s0w + 8 * q;
      const bool interior = (q < NTK) && (ts0 >= 8) && (ts0 + 7 < 2047) && (ts0 >= smin);
#pragma unroll
      for (int mm = 0; mm < MT; mm++) {
        const int jA = TPG * grp + 2 * mm, jB = jA + 1;
        if (interior) {
          sc[mm][q][0] = c[mm][0]; sc[mm][q][1] = c[mm][1]; sc[mm][q][2] = c[mm][2]; sc[mm][q][3] = c[mm][3];
          mA[mm] = fmaxf(mA[mm], fmaxf(c[mm][0], c[mm][1])); mB[mm] = fmaxf(mB[mm], fmaxf(c[mm][2], c[mm][3]));
          continue;
        }
#pragma unroll
        for (int e = 0; e < 2; e++) {
          bool vA, vB;
          if (q < NTK) {
            const int s = s0w + 8 * q + 2 * tg + e;
            const bool base = (s >= smin) && (s < 2047);
            vA = base && (s >= jA); vB = base && (s >= jB);
          } else {
            const int n = 2 * tg + e;
            vA = (n <= jA); vB = (n <= jB);
          }
          sc[mm][q][e] = vA ? c[mm][e] : -INFINITY;
          sc[mm][q][2 + e] = vB ? c[mm][2 + e] : -INFINITY;
        }
        mA[mm] = fmaxf(mA[mm], fmaxf(sc[mm][q][0], sc[mm][q][1]));
        mB[mm] = fmaxf(mB[mm], fmaxf(sc[mm][q][2], sc[mm][q][3]));
      }
    }
  }
  float lA[2], lB[2];
#pragma unroll
  for (int mm = 0; mm < MT; mm++) {
    mA[mm] = fmaxf(mA[mm], __shfl_xor_sync(0xffffffffu, mA[mm], 1)); mA[mm] = fmaxf(mA[mm], __shfl_xor_sync(0xffffffffu, mA[mm], 2));
    mB[mm] = fmaxf(mB[mm], __shfl_xor_sync(0xffffffffu, mB[mm], 1)); mB[mm] = fmaxf(mB[mm], __shfl_xor_sync(0xffffffffu, mB[mm], 2));
    const float muA = (mA[mm] == -INFINITY) ? 0.f : mA[mm], muB = (mB[mm] == -INFINITY) ? 0.f : mB[mm];
    float la = 0.f, lb = 0.f;
#pragma unroll
    for (int q = 0; q < NTT; q++) {
      if (q < NTK || is_extra)
      {
      sc[mm][q][0] = ex2(sc[mm][q][0] - muA); sc[mm][q][1] = ex2(sc[mm][q][1] - muA);
      sc[mm][q][2] = ex2(sc[mm][q][2] - muB); sc[mm][q][3] = ex2(sc[mm][q][3] - muB);
      la += sc[mm][q][0] + sc[mm][q][1]; lb += sc[mm][q][2] + sc[mm][q][3];
      }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1); la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1); lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    lA[mm] = la; lB[mm] = lb;
  }
  float o[2][8][4];
#pragma unroll
  for (int mm = 0; mm < MT; mm++)
#pragma unroll
    for (int nd = 0; nd < 8; nd++) o[mm][nd][0] = o[mm][nd][1] = o[mm][nd][2] = o[mm][nd][3] = 0.f;
#pragma unroll
  for (int q = 0; q < NTT; q += 2) {
    const bool two = (q + 1 < NTT);
    if (q + 1 >= NTT && !is_extra) break;
    unsigned pa0[2], pa1[2], pa2[2], pa3[2];
#pragma unroll
    for (int mm = 0; mm < MT; mm++) {
      pa0[mm] = pack_f16(sc[mm][q][0], sc[mm][q][1]); pa1[mm] = pack_f16(sc[mm][q][2], sc[mm][q][3]);
      pa2[mm] = two ? pack_f16(sc[mm][q + 1][0], sc[mm][q + 1][1]) : 0u; pa3[mm] = two ? pack_f16(sc[mm][q + 1][2], sc[mm][q + 1][3]) : 0u;
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const unsigned wA = (u >> 1) ? 1u : 0u;
      const unsigned sel = (u & 1) ? 0x7362u : 0x5140u;
      const unsigned xa = wA ? vr[q][0].y : vr[q][0].x, ya = wA ? vr[q][1].y : vr[q][1].x;
      const unsigned ra = __byte_perm(xa, ya, sel);
      unsigned rb = 0u;
      if (two) { const unsigned xb = wA ? vr[q + 1][0].y : vr[q + 1][0].x, yb = wA ? vr[q + 1][1].y : vr[q + 1][1].x; rb = __byte_perm(xb, yb, sel); }
      unsigned b0l, b0h, b1l = 0u, b1h = 0u;
      cvt_pair(ra, b0l, b0h);
      if (two) cvt_pair(rb, b1l, b1h);
#pragma unroll
      for (int mm = 0; mm < MT; mm++) {
        mma16816(o[mm][2 * u], pa0[mm], pa1[mm], pa2[mm], pa3[mm], b0l, b1l);
        mma16816(o[mm][2 * u + 1], pa0[mm], pa1[mm], pa2[mm], pa3[mm], b0h, b1h);
      }
    }
  }
#pragma unroll
  for (int mm = 0; mm < MT; mm++) {
    const float wA = (mA[mm] == -INFINITY) ? 0.f : ex2(mA[mm] - OFFSET2), wB = (mB[mm] == -INFINITY) ? 0.f : ex2(mB[mm] - OFFSET2);
#pragma unroll
    for (int e = 0; e < 2; e++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if ((u & 1) == 0) {
          const int col = 2 * (8 * tg + 4 * e + u) + 4 * (tg >> 1);
          *(float4*)(Ow + (w * ROWS + mm * 16 + gi) * LDFP + col) = make_float4(o[mm][2 * u][e] * wA, o[mm][2 * u + 1][e] * wA, o[mm][2 * u + 2][e] * wA, o[mm][2 * u + 3][e] * wA);
          *(float4*)(Ow + (w * ROWS + mm * 16 + 8 + gi) * LDFP + col) = make_float4(o[mm][2 * u][2 + e] * wB, o[mm][2 * u + 1][2 + e] * wB, o[mm][2 * u + 2][2 + e] * wB, o[mm][2 * u + 3][2 + e] * wB);
        }
      }
    }
    if (tg == 0) { lw[w * ROWS + mm * 16 + gi] = lA[mm] * wA; lw[w * ROWS + mm * 16 + 8 + gi] = lB[mm] * wB; }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < ROWS * 32 / NTHR; i++) {
    const int idx = t + NTHR * i, rho = idx >> 5, wd = idx & 31, o = rho / RPO, rl = rho % RPO;
    float a0, a1;
    {
      float2 pp[NWARP];
#pragma unroll
      for (int k = 0; k < NWARP; k++) pp[k] = *(const float2*)(Ow + (k * ROWS + rho) * LDFP + 2 * wd + 4 * (wd >> 4));
#pragma unroll
      for (int sx = NWARP / 2; sx; sx >>= 1)
#pragma unroll
        for (int k = 0; k < sx; k++) { pp[k].x += pp[k + sx].x; pp[k].y += pp[k + sx].y; }
      a0 = pp[0].x; a1 = pp[0].y;
    }
    st_async_v2(mapa_u32(recv + (size_t)(r * RPO + rl) * 68 + 2 * wd, o), a0, a1, mapa_u32(mbar, o));
  }
  if (t < ROWS) {
    float ls = 0.f;
#pragma unroll
    for (int k = 0; k < NWARP; k++) ls += lw[k * ROWS + t];
    st_async_b32(mapa_u32(recv + (size_t)(r * RPO + (t % RPO)) * 68 + D, t / RPO), ls, mapa_u32(mbar, t / RPO));
  }
  mbar_wait(mbar, 0);
  if (w < RPO) {
    const int rho = r * RPO + w, j = TPG * grp + (rho >> 3), g = rho & 7, d = 2 * lane;
    float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
    for (int x = 0; x < CS; x++) {
      const float2 v = *(const float2*)(recv + (x * RPO + w) * 68 + d);
      n0 += v.x; n1 += v.y; den += recv[(x * RPO + w) * 68 + D];
    }
    const float rcp = __fdividef(1.f, den);
    const float v0 = n0 * rcp, v1 = n1 * rcp;
    float ss = v0 * v0 + v1 * v1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float g0 = __uint_as_float(gate2 << 16), g1 = __uint_as_float(gate2 & 0xffff0000u);
    const float y0 = v0 * inv * __fdividef(1.f, 1.f + __expf(-g0)), y1 = v1 * inv * __fdividef(1.f, 1.f + __expf(-g1));
    *(__nv_bfloat162*)(a.out + (size_t)(b * 8 + j) * 1024 + (h * G + g) * D + d) = __floats2bfloat162_rn(y0, y1);
  }
}

}

void init_verify_sliding_single() {
#define V1SA(L) { cudaFuncSetAttribute(v1s::stepv3<v1s::CSZ, L>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(v1s::stepv3<v1s::CSZ, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, v1s::SMEM_BYTES); }
  V1SA(0) V1SA(4) V1SA(6)
}

void verify_sliding_single(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double qk_scale_factor) {
  v1s::Args a;
'''
    + _SHARED_SOURCE_30
    + r'''  a.ptw = (int)page_table.size(1);
  a.qscale = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  const int B = (int)seq_lens.size(0);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = v1s::CSZ; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 2 * v1s::TG * v1s::CSZ); cfg.blockDim = dim3(v1s::NTHR); cfg.dynamicSmemBytes = v1s::SMEM_BYTES; cfg.stream = s; cfg.attrs = at; cfg.numAttrs = 1;
  const int pgs = (int)k_cache.size(1);
  if (pgs == 16) cudaLaunchKernelEx(&cfg, v1s::stepv3<v1s::CSZ, 4>, a);
  else if (pgs == 64) cudaLaunchKernelEx(&cfg, v1s::stepv3<v1s::CSZ, 6>, a);
  else cudaLaunchKernelEx(&cfg, v1s::stepv3<v1s::CSZ>, a);
}

}
}
''')


_ATTENTION_MODULE = None

def _attention_module():
  global _ATTENTION_MODULE
  if _ATTENTION_MODULE is None:
    digest = hashlib.sha256((_ATTENTION_CPP + _ATTENTION_CUDA).encode()).hexdigest()[:12]
    _ATTENTION_MODULE = _attention_load_inline(
        name='attention_' + digest,
        cpp_sources=_ATTENTION_CPP,
        cuda_sources=_ATTENTION_CUDA,
        extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
        no_implicit_headers=True,
        verbose=False,
    )
  return _ATTENTION_MODULE

def prepare_attention():
  """Compile all attention variants before graph capture."""
  module = _attention_module()
  for variant in (_SD, _D32, _DC, _SV):
    variant.warm()
  _VFA.module()
  _VFB.module()
  return module


@triton.jit
def _prologue(qkv, pos, inv_freq, loc, kc, vc, ks, vs, q8, sqkv, HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr):
  tl.extra.cuda.gdc_launch_dependents()
  t = tl.program_id(0)
  i = tl.arange(0, 32)
  base = qkv + t * sqkv
  if ROPE:
    ang = (tl.load(pos + t).to(tl.float32) * tl.load(inv_freq + i)).to(tl.float64)
    ang = (ang - (ang * 0.15915494309189535 + 0.5).to(tl.int64).to(tl.float64) * 6.283185307179586).to(tl.float32)
    c = tl.cos(ang)
    s = tl.sin(ang)
  h = tl.arange(0, HQ)
  qe = tl.load(base + h[:, None] * 64 + 2 * i[None, :]).to(tl.float32)
  qo = tl.load(base + h[:, None] * 64 + 2 * i[None, :] + 1).to(tl.float32)
  inv = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / 64 + 1e-05)[:, None]
  qe, qo = (qe * inv, qo * inv)
  if ROPE:
    qe, qo = (qe * c[None, :] - qo * s[None, :], qe * s[None, :] + qo * c[None, :])
  qd = q8 + t * (HQ * 64) + h[:, None] * 64 + 2 * i[None, :]
  tl.store(qd, qe.to(tl.float8e4nv))
  tl.store(qd + 1, qo.to(tl.float8e4nv))
  g = tl.arange(0, HKV)
  kb = base + HQ * 64
  ke = tl.load(kb + g[:, None] * 64 + 2 * i[None, :]).to(tl.float32)
  ko = tl.load(kb + g[:, None] * 64 + 2 * i[None, :] + 1).to(tl.float32)
  inv = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / 64 + 1e-05)[:, None]
  ke, ko = (ke * inv, ko * inv)
  if ROPE:
    ke, ko = (ke * c[None, :] - ko * s[None, :], ke * s[None, :] + ko * c[None, :])
  ke = ke.to(tl.bfloat16).to(tl.float32)
  ko = ko.to(tl.bfloat16).to(tl.float32)
  j = tl.arange(0, HKV * 64)
  v = tl.load(base + (HQ + HKV) * 64 + j).to(tl.float32)
  if SCALED:
    kinv = 1.0 / tl.load(ks)
    ke, ko = (ke * kinv, ko * kinv)
    v = v / tl.load(vs)
  row = tl.load(loc + t)
  kd = kc + row * (HKV * 64) + g[:, None] * 64 + 2 * i[None, :]
  tl.store(kd, ke.to(tl.float8e4nv))
  tl.store(kd + 1, ko.to(tl.float8e4nv))
  tl.store(vc + row * (HKV * 64) + j, v.to(tl.float8e4nv))


@triton.jit
def _epilogue(a, qkv, out, sa, sqkv, HQ: tl.constexpr, HKV: tl.constexpr):
  t = tl.program_id(0)
  h = tl.arange(0, HQ)
  d = tl.arange(0, 64)
  off = h[:, None] * 64 + d[None, :]
  gate = tl.load(qkv + t * sqkv + (HQ + 2 * HKV) * 64 + off).to(tl.float32)
  tl.extra.cuda.gdc_wait()
  x = tl.load(a + t * sa + off).to(tl.float32)
  inv = tl.rsqrt(tl.sum(x * x, 1) / 64 + 1e-05)[:, None]
  y = x * inv * (1.0 / (1.0 + tl.exp(-gate)))
  tl.store(out + t * (HQ * 64) + off, y.to(tl.bfloat16))


def _inv_freq(theta, device):
  f = _INV_FREQ.get((theta, device))
  if f is None:
    f = _INV_FREQ[theta, device] = 1.0 / theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64)
  return f


def _attend_fa3(data, q8, cfg, tokens):
  batch, length, hq, hkv = (cfg['batch'], cfg['q_len'], cfg['num_q_heads'], cfg['num_kv_heads'])
  window = cfg['window']
  descale = {}
  if cfg['kv_scale'] != 1.0:
    descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hkv), v_descale=data['v_scale'].reshape(1, 1).expand(batch, hkv))
  out = flash_attn_with_kvcache(q=q8.view(tokens, hq, 64), k_cache=data['k_cache'], v_cache=data['v_cache'], page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
  if isinstance(out, tuple):
    out = out[0]
  return out.view(tokens, hq * 64)


class _RopeAttention:
  r"""One fused attention extension for 16 query heads, 2 KV heads, page size 1 and an unscaled FP8 cache, built on
  first use. Its entry point takes (qkv, seq_lens, page_table, cache_loc, k_cache, v_cache, inv_freq, out,
  [wso, wsl, cnt, stamps], qk_scale_factor); its init function sets kernel attributes once after the build."""

  def __init__(self, fn, init, q_len, window, batches, sm90=False, scratch=False):
    self.fn, self.init = fn, init
    self.q_len, self.window, self.batches, self.sm90, self.scratch = (q_len, window, batches, sm90, scratch)
    self.mod = None
    self.inv = {}
    self.dummy = {}

  def covers(self, cfg, page_table_width=0):
    lo, hi = self.batches
    return cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and (cfg['head_dim'] == 64) and (cfg['page_size'] == 1) and (cfg['kv_scale'] == 1.0) and (cfg['window'] == self.window) and (cfg['q_len'] == self.q_len) and (lo <= cfg['batch'] <= hi) and (not self.sm90 or torch.cuda.get_device_capability() == (9, 0))

  def build(self):
    if self.mod is None:
      self.mod = _attention_module()
      getattr(self.mod, self.init)()
    return self.mod

  def scratch_args(self, dev):
    if dev not in self.dummy:
      self.dummy[dev] = (torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.int32, device=dev), torch.zeros(8, dtype=torch.int64, device=dev))
    return self.dummy[dev]

  def warm(self):
    self.build()
    if self.scratch:
      self.scratch_args(torch.device('cuda', torch.cuda.current_device()))

  def step(self, data):
    cfg = data['config']
    batch = cfg['batch']
    dev = data['qkv'].device
    mod = self.build()
    key = (cfg['rope_theta'], dev)
    if key not in self.inv:
      self.inv[key] = 1.0 / cfg['rope_theta'] ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64)
    extra = self.scratch_args(dev) if self.scratch else ()
    out = torch.empty((batch, self.q_len, 1024), dtype=torch.bfloat16, device=dev)
    getattr(mod, self.fn)(data['qkv'].view(batch * self.q_len, -1), data['seq_lens'], data['page_table'], data['cache_loc'], data['k_cache'], data['v_cache'], self.inv[key], out, *extra, cfg['qk_scale_factor'])
    return out


_D32 = _RopeAttention('decode_sliding_wide', 'init_decode_sliding_wide', 1, 2048, (23, 128))


_DC = _RopeAttention('decode_sliding_narrow', 'init_decode_sliding_narrow', 1, 2048, (2, 22))


_SD = _RopeAttention('decode_sliding_single', 'init_decode_sliding_single', 1, 2048, (1, 3))


_SV = _RopeAttention('verify_sliding_single', 'init_verify_sliding_single', 8, 2048, (1, 1))


_ATTENTION_FUSED_GATE = 2
_ATTENTION_STREAM_ORDERED = 0
_dfw__DF_EMPTY = {}


def _dfw__df_ext():
  return _attention_module()


def _dfw_covers_dfw(cfg, page_table_width):
  return cfg['q_len'] == 1 and cfg['page_size'] == 1 and (cfg['window'] == 0) and (cfg['num_q_heads'] == 16) and (cfg['num_kv_heads'] == 2) and (cfg['head_dim'] == 64) and (1 <= cfg['batch'] <= 128) and (not cfg['rope_theta']) and (cfg['kv_scale'] == 1.0) and (torch.cuda.get_device_capability() == (9, 0))


def _dfw_step_dfw(data):
  cfg = data['config']
  batch = cfg['batch']
  qkv = data['qkv'].view(batch, -1)
  dev = qkv.device
  out = torch.empty((batch, 1024), dtype=torch.bfloat16, device=dev)
  dbg = _dfw__DF_EMPTY.get(dev)
  if dbg is None:
    dbg = _dfw__DF_EMPTY[dev] = torch.empty(0, dtype=torch.int64, device=dev)
  _dfw__df_ext().decode_full_batch(data['k_cache'].view(torch.uint8), data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['cache_seqlens'], data['k_scale'], data['v_scale'], out, qkv, data['cache_loc'], dbg, cfg['sm_scale'] * cfg['qk_scale_factor'] * 1.4426950408889634, _ATTENTION_FUSED_GATE, _ATTENTION_STREAM_ORDERED, int(batch == 16 and cfg['window'] == 0))
  return out.view(batch, 1, 1024)


class _SplitVerify:
  r"""Split-KV verify attention for q_len 8, full attention, 16 query heads, 2 KV heads, page size 1 and an unscaled
  cache, built on first use. Workspace is kept per (device, batch, SM count)."""

  def __init__(self, fn):
    self.fn = fn
    self.mod = None
    self.ws = {}

  def module(self):
    if self.mod is None:
      self.mod = _attention_module()
    return self.mod

  @staticmethod
  def covers(cfg, page_table_width=None):
    return cfg['q_len'] == 8 and cfg['window'] == 0 and (cfg['page_size'] == 1) and (cfg['num_q_heads'] == 16) and (cfg['num_kv_heads'] == 2) and (2 <= cfg['batch'] <= 32) and (not cfg['rope_theta']) and (cfg['kv_scale'] == 1.0) and (torch.cuda.get_device_capability() == (9, 0))

  def step(self, data):
    cfg = data['config']
    mod = self.module()
    batch, length = (cfg['batch'], cfg['q_len'])
    tokens = batch * length
    qkv = data['qkv'].view(tokens, -1)
    device = qkv.device
    nsplit = torch.cuda.get_device_properties(device).multi_processor_count
    nslot = nsplit
    key = (str(device), batch, nsplit)
    ws = self.ws.get(key)
    if ws is None:
      n = batch * nslot * 2
      ws = self.ws[key] = (torch.empty(n * 4096, dtype=torch.float32, device=device), torch.empty(n * 64, dtype=torch.float32, device=device), torch.empty(n * 64, dtype=torch.float32, device=device), torch.zeros(2 * batch, dtype=torch.int32, device=device))
    out = torch.empty((tokens, cfg['num_q_heads'] * 64), dtype=torch.bfloat16, device=device)
    c = cfg['sm_scale'] * cfg['qk_scale_factor'] * 1.4426950408889634 * cfg['kv_scale']
    getattr(mod, self.fn)(data['k_cache'], data['v_cache'], data['page_table'], data['cache_seqlens'], out, ws[0], ws[1], ws[2], ws[3], batch, nsplit, nslot, c, cfg['kv_scale'], qkv, qkv.stride(0), data['cache_loc'])
    return out.view(batch, length, cfg['num_q_heads'] * 64)


_VFA = _SplitVerify('verify_full_wide')
_VFB = _SplitVerify('verify_full_narrow')


_vfs__WS = {}


def _vfs__mod():
  return _attention_module()


def _vfs_covers(cfg, page_table_width=None):
  return cfg['batch'] == 1 and cfg['q_len'] == 8 and (cfg['window'] == 0) and (cfg['page_size'] == 1) and (cfg['num_q_heads'] == 16) and (cfg['num_kv_heads'] == 2) and (cfg['head_dim'] == 64) and (cfg['kv_scale'] == 1) and (not cfg['rope_theta']) and (cfg['sm_scale'] == 0.125) and (0 < cfg['qk_scale_factor'] <= 6) and (page_table_width is not None) and (8 <= page_table_width <= 81920)


def _vfs_step(data):
  cfg = data['config']
  m = _vfs__mod()
  qkv = data['qkv'].view(8, -1)
  device = qkv.device
  key = str(device)
  w = _vfs__WS.get(key)
  if w is None:
    w = _vfs__WS[key] = (torch.zeros(1 << 21, dtype=torch.float32, device=device), torch.zeros(4096, dtype=torch.int32, device=device))
  acc, cnt = w
  out = torch.empty((8, 1024), dtype=torch.bfloat16, device=device)
  rc = m.verify_full_single(qkv, data['seq_lens'], data['page_table'], data['cache_loc'], data['k_cache'], data['v_cache'], out, acc, cnt, cfg['qk_scale_factor'])
  if rc:
    raise RuntimeError(f'vf_step launch error {rc}')
  return out.view(1, 8, 1024)


ROUTES = {('d', 1, 's'): (_SD.step, lambda cfg, data: _SD.covers(cfg)), ('d', 32, 's'): (_D32.step, lambda cfg, data: _D32.covers(cfg)), ('d', 16, 'f'): (_dfw_step_dfw, lambda cfg, data: _dfw_covers_dfw(cfg, data['page_table'].shape[1])), ('d', 32, 'f'): (_dfw_step_dfw, lambda cfg, data: _dfw_covers_dfw(cfg, data['page_table'].shape[1])), ('v', 32, 'f'): (_VFA.step, lambda cfg, data: _VFA.covers(cfg)), ('d', 16, 's'): (_DC.step, lambda cfg, data: _DC.covers(cfg)), ('v', 1, 's'): (_SV.step, lambda cfg, data: _SV.covers(cfg)), ('v', 1, 'f'): (_vfs_step, lambda cfg, data: _vfs_covers(cfg, data['page_table'].shape[1]))}


from torch.utils.cpp_extension import load_inline as _dn_load_inline
_dnvsb__SRC = (r'''#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

#include <cuda_fp8.h>
'''
    + _SHARED_SOURCE_0
    + r'''namespace vsc {
constexpr int QKV_STRIDE = 2304, NV = 3, STG_STRIDE = 36;
'''
    + _SHARED_SOURCE_53
    + r'''  unsigned long long* st;
  int ptw;
  float c;
};
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void cpa16h(uint32_t d, const void* s, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(d), "l"(s), "l"(pol) : "memory");
}
__device__ __forceinline__ void cpa16s(uint32_t d, const void* s, uint64_t pol, uint32_t n) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(d), "l"(s), "r"(n), "l"(pol) : "memory"); }
__device__ __forceinline__ void cpa4(uint32_t d, const void* s, uint32_t n) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(d), "l"(s), "r"(n) : "memory"); }
'''
    + _SHARED_SOURCE_51
    + r'''__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
'''
    + _SHARED_SOURCE_56
    + r'''template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bulk64(uint32_t d, const void* s, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];" ::"r"(d), "l"(s), "r"(mb) : "memory");
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void stc2(uint32_t a, float x, float y) { asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};" ::"r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ void sta2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void sta1(uint32_t a, float x, uint32_t mb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(a), "f"(x), "r"(mb) : "memory");
}
__device__ __forceinline__ void sta1u(uint32_t a, uint32_t x, uint32_t mb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(a), "r"(x), "r"(mb) : "memory");
}
__device__ __forceinline__ void sta2u(uint32_t a, uint32_t x, uint32_t y, uint32_t mb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(a), "r"(x), "r"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void stc1(uint32_t a, float x) { asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(x) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack_bf16_sat(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void e4m3x4_to_bf16s(uint32_t w, uint32_t& a, uint32_t& b) {
  uint32_t xa, xb;
  asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(xa) : "r"(w));
  asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(xb) : "r"(w));
  uint32_t ta, tb;
  asm("mad.lo.u32 %0, %1, 16, 0;" : "=r"(ta) : "r"(xa));
  asm("mad.lo.u32 %0, %1, 16, 0;" : "=r"(tb) : "r"(xb));
  a = ta & 0x87F087F0u; b = tb & 0x87F087F0u;

asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(0x6C806C80u));
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b) : "r"(b), "r"(0x6C806C80u));
}
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint64_t swz = 1) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo & 0x3FFFF) >> 4) << 16;
  d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32;
  d |= swz << 62;
  return d;
}
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) { return __nv_cvt_float2_to_fp8x2(make_float2((lo), (hi)), __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ unsigned short f8x2_cache(float lo, float hi) { return f8x2(round_bf(lo), round_bf(hi)); }
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__device__ __forceinline__ void unpack_bf16x4(const uint2& u, float* f) {
  f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u); f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2p(float x) { return ex2(x); }

__device__ __forceinline__ uint32_t bounded_exp_pack(float lo, float hi) {
  uint32_t p = __byte_perm(__float_as_uint(lo + (65663.0f - 0.044f)), __float_as_uint(hi + (65663.0f - 0.044f)), 0x5410);
  asm("min.u16x2 %0, %1, %2;" : "=r"(p) : "r"(p), "r"(0x6f806f80u));
  return p;
}
template <bool MASK, bool QS = false>
__device__ __forceinline__ void softmax_tile(const float (&s)[64], uint32_t (&p2)[32], float c, int loA, int loB, int hi, int tg) {
#pragma unroll
  for (int jj = 0; jj < 16; jj++) {
    const int col = 8 * jj + 2 * tg;
    const float v0 = (!MASK || (col >= loA && col <= hi)) ? (QS ? s[4*jj] : s[4*jj]*c) : -INFINITY;
    const float v1 = (!MASK || (col+1 >= loA && col+1 <= hi)) ? (QS ? s[4*jj+1] : s[4*jj+1]*c) : -INFINITY;
    const float v2 = (!MASK || (col >= loB && col <= hi)) ? (QS ? s[4*jj+2] : s[4*jj+2]*c) : -INFINITY;
    const float v3 = (!MASK || (col+1 >= loB && col+1 <= hi)) ? (QS ? s[4*jj+3] : s[4*jj+3]*c) : -INFINITY;
    p2[2*jj] = bounded_exp_pack(v0, v1);
    p2[2*jj+1] = bounded_exp_pack(v2, v3);
  }
}
template <int CLS> __device__ __forceinline__ int own_of(int w) { return CLS == 2 ? (w >> 1) : (CLS == 4 ? w : (w < 2 ? 0 : w - 1)); }
template <int CLS> __device__ __forceinline__ int nrows_of(int r) { return CLS == 2 ? 32 : (CLS == 4 ? 16 : (r == 0 ? 32 : 16)); }
template <int CLS> __device__ __forceinline__ int rbase_of(int r) { return CLS == 2 ? 32 * r : (CLS == 4 ? 16 * r : (r == 0 ? 0 : 16 + 16 * r)); }
template <int CLS> __device__ __forceinline__ int sbase_of(int r) { return CLS == 4 ? (r & 1) * 16 : ((CLS == 3 && r == 2) ? 16 : 0); }
template <int TPC, int CLS>
__global__ void __cluster_dims__(CLS, 1, 1) __launch_bounds__(512, 1) verify_sliding_true_values_narrow(const Args a) {
  static_assert(TPC * CLS >= 16 && TPC * CLS < 16 + CLS, "16 tiles of 128 window slots per (request, head) over CLS CTAs; the rest are masked");
  constexpr bool INTER = (CLS != 2);
  constexpr int NT = TPC / 2;
  constexpr int V16_OFF = TPC * 16384;
  constexpr int ONES_OFF = V16_OFF + NV * 16384;
  constexpr int IDX_OFF = ONES_OFF + 2048;
  constexpr int CS_OFF = IDX_OFF + TPC * 512;
  constexpr int NEWK_OFF = CS_OFF + 2048;
  constexpr int NEWV_OFF = NEWK_OFF + 512;
  constexpr int BAR_OFF = NEWV_OFF + 1024;
  constexpr int STG_OFF = BAR_OFF + 512;
  constexpr int STG_BYTES = 32 * STG_STRIDE * 4;
  constexpr int NSET = CLS, NSEND = 1;
  constexpr int GATE_OFF = STG_OFF + NSET * STG_BYTES;
  constexpr int W0_OFF = GATE_OFF + 4096;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sraw = su32(smem_raw);
  const uint32_t sbase = (sraw + 1023) & ~1023u;
  uint8_t* sptr = smem_raw + (sbase - sraw);
  const uint32_t ring = sbase, v16 = sbase + V16_OFF, ones = sbase + ONES_OFF, sidx = sbase + IDX_OFF;
  const uint32_t bar_idx = sbase + BAR_OFF, bar_full = bar_idx + 8 * TPC, bar_fullV = bar_full + 8 * TPC, bar_full16 = bar_fullV + 8 * TPC, bar_empty16 = bar_full16 + 8 * NV, bar_rx = bar_empty16 + 8 * NV;
  const uint32_t stg = sbase + STG_OFF;
  float2* cs = (float2*)(sptr + CS_OFF);
  uint8_t* newk = sptr + NEWK_OFF;
  uint16_t* newv = (uint16_t*)(sptr + NEWV_OFF);
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  uint32_t crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int cl = blockIdx.x / CLS, b = cl >> 1, h = cl & 1, r = (int)crank;
  const bool owner = (r == CLS - 1);
  const int seq = __ldg(a.seq_lens + b);
  const float invf_e = __ldg(a.inv_freq + lane);
  const int gi = lane >> 2, tg = lane & 3;
  uint2 qraw[8];
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw, gq = kraw;
  long long loc = 0;
  if (wg >= 2) {
    {
      const int t0 = tid - 256, row0 = rbase_of<CLS>(r) + (t0 >> 3), dd0 = (t0 & 7) * 8;
      if ((t0 >> 3) < nrows_of<CLS>(r)) gq = __ldg((const uint4*)(a.qkv + (size_t)(b * 8 + (row0 >> 3)) * QKV_STRIDE + 1280 + (h * 8 + (row0 & 7)) * 64 + dd0));
    }
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const __nv_bfloat16* base = a.qkv + (size_t)(b * 8 + 2 * warp + rr) * QKV_STRIDE + (h * 8 + gi) * 64 + 4 * tg;
#pragma unroll
      for (int m = 0; m < 4; m++) qraw[rr * 4 + m] = __ldg((const uint2*)(base + 16 * m));
    }
  } else if (wg == 1 && owner && wtid < 64) {
    const int j = wtid >> 3, cc = wtid & 7;
    kraw = __ldg((const uint4*)(a.qkv + (size_t)(b * 8 + j) * QKV_STRIDE + 1024 + h * 64 + 8 * cc));
    vraw = __ldg((const uint4*)(a.qkv + (size_t)(b * 8 + j) * QKV_STRIDE + 1152 + h * 64 + 8 * cc));
    loc = __ldg(a.cache_loc + b * 8 + j);
  }
  if (tid == 0) {
    for (int i = 0; i < TPC; i++) { mbar_init(bar_idx + 8 * i, 128); mbar_init(bar_full + 8 * i, 128); mbar_init(bar_fullV + 8 * i, 128); }
    for (int i = 0; i < NV; i++) { mbar_init(bar_full16 + 8 * i, 4); mbar_init(bar_empty16 + 8 * i, 4); }
    mbar_init(bar_rx, 1);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_rx), "r"((CLS - 1) * NSEND * nrows_of<CLS>(r) * ((64 * 2) + 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 128) sts128(ones + 16 * tid, 0x30803080u, 0x30803080u, 0x30803080u, 0x30803080u);
  fence_async_smem();
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (wg == 0) {
    const int* ptb = a.pt + (size_t)b * a.ptw;
#pragma unroll
    for (int k = 0; k < TPC; k++) {
      const int s = (INTER ? k * CLS + r : r * TPC + k) * 128 + wtid, P = seq - 2047 + s;
      const bool ok = (P >= 0) && (s < 2047);
      cpa4(sidx + k * 512 + wtid * 4, ptb + (ok ? P : 0), ok ? 4 : 0);
      cpa_arrive(bar_idx + 8 * k);
    }
  }
  constexpr bool RPO = (CLS == 3);
  if (RPO) {
  if (tid >= 128 && tid < 384) {
    const int tt = tid - 128;
    const float invf = invf_e;
    double dd = (double)((float)(seq + (tt >> 5)) * invf);
    dd -= rint(dd * 0.15915494309189535) * 6.283185307179586;
    float sn, co; sincosf((float)dd, &sn, &co);
    cs[(tt >> 5) * 32 + lane] = make_float2(co, sn);
  }
  if (tid >= 128) bar_sync(5, 384);
  } else {
  if (tid < 256) {
    const float invf = __ldg(a.inv_freq + lane);
    double dd = (double)((float)(seq + (tid >> 5)) * invf);
    dd -= rint(dd * 0.15915494309189535) * 6.283185307179586;
    float sn, co; sincosf((float)dd, &sn, &co);
    cs[(tid >> 5) * 32 + lane] = make_float2(co, sn);
  }
  __syncthreads();
  }
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(40));
    const int c4 = wtid & 3, g = wtid >> 2;
    const uint64_t pol = policy_evict_first();
#pragma unroll
    for (int k = 0; k < TPC; k++) {
      mbar_wait(bar_idx + 8 * k, 0);
      const uint4 ia = lds128(sidx + k * 512 + g * 16);
      const uint32_t idx[4] = {ia.x, ia.y, ia.z, ia.w};
      const uint32_t kd = ring + k * 16384, vd = kd + 8192;
      const uint32_t zn = (INTER && (k * CLS + r) * 128 > 2046) ? 0u : 16u;
      constexpr int VF0 = TPC - 0;
      if (k >= VF0) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int row = g * 4 + i;
          const uint32_t off = row * 64 + ((c4 ^ ((row >> 1) & 3)) << 4);
          cpa16s(vd + off, a.vc + (size_t)idx[i] * 128 + h * 64 + c4 * 16, pol, zn);
        }
        cpa_arrive(bar_fullV + 8 * k);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int row = g * 4 + i;
        const uint32_t off = row * 64 + ((c4 ^ ((row >> 1) & 3)) << 4);
        cpa16s(kd + off, a.kc + (size_t)idx[i] * 128 + h * 64 + c4 * 16, pol, zn);
      }
      cpa_arrive(bar_full + 8 * k);
      if (k < VF0) {
        if (((0 >> k) & 1) && zn) {
          const uint32_t iv = lds32(sidx + k * 512 + wtid * 4);
          mbar_expect(bar_fullV + 8 * k, 64);
          bulk64(vd + wtid * 64, a.vc + (size_t)iv * 128 + h * 64, bar_fullV + 8 * k, pol);
        } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int row = g * 4 + i;
          const uint32_t off = row * 64 + ((c4 ^ ((row >> 1) & 3)) << 4);
          cpa16s(vd + off, a.vc + (size_t)idx[i] * 128 + h * 64 + c4 * 16, pol, zn);
        }
        cpa_arrive(bar_fullV + 8 * k);
        }
      }
    }
    return;
  }
  if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(56));
    if (owner) {
      if (wtid < 64) {
        const int j = wtid >> 3, cc = wtid & 7;
        float f[8];
        unpack_bf16x8(kraw, f);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += f[i] * f[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float2* csr = cs + j * 32 + 4 * cc;
        uint32_t kw[2];
#pragma unroll
        for (int k2 = 0; k2 < 2; k2++) {
          const float2 c0 = csr[2 * k2], c1 = csr[2 * k2 + 1];
          const float xe0 = (f[4 * k2] * sc), xo0 = (f[4 * k2 + 1] * sc), xe1 = (f[4 * k2 + 2] * sc), xo1 = (f[4 * k2 + 3] * sc);
          kw[k2] = (uint32_t)f8x2_cache(xe0 * c0.x - xo0 * c0.y, xe0 * c0.y + xo0 * c0.x) | ((uint32_t)f8x2_cache(xe1 * c1.x - xo1 * c1.y, xe1 * c1.y + xo1 * c1.x) << 16);
        }
        *(uint2*)(newk + j * 64 + 8 * cc) = make_uint2(kw[0], kw[1]);
        *(uint2*)(a.kcw + ((size_t)loc * 2 + h) * 64 + 8 * cc) = make_uint2(kw[0], kw[1]);
        float fv[8];
        unpack_bf16x8(vraw, fv);
        uint2 vb8;
        vb8.x = (uint32_t)f8x2(fv[0], fv[1]) | ((uint32_t)f8x2(fv[2], fv[3]) << 16);
        vb8.y = (uint32_t)f8x2(fv[4], fv[5]) | ((uint32_t)f8x2(fv[6], fv[7]) << 16);
        *(uint2*)(a.vcw + ((size_t)loc * 2 + h) * 64 + 8 * cc) = vb8;
        uint32_t w0, w1, w2, w3;
        e4m3x4_to_bf16s(vb8.x, w0, w1); e4m3x4_to_bf16s(vb8.y, w2, w3);
        *(uint4*)(newv + j * 64 + 8 * cc) = make_uint4(w0, w1, w2, w3);
      }
      bar_arrive(6, 384);
    }
    for (int cv = 0; cv < TPC; cv++) {
      const int vs = cv % NV;
      mbar_wait(bar_fullV + 8 * cv, 0);
      mbar_wait(bar_empty16 + 8 * vs, ((cv / NV) & 1) ^ 1);
      const int rw = wtid;
      const bool vbulk = ((0 >> cv) & 1) && !(INTER && (cv * CLS + r) * 128 > 2046);
      const uint32_t vt = ring + cv * 16384 + 8192 + rw * 64, vb = v16 + vs * 16384 + rw * 128;
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        const uint4 w = lds128(vt + ((cc ^ ((rw >> 1) & 3)) << 4));
        uint32_t f[8];
        e4m3x4_to_bf16s(w.x, f[0], f[1]); e4m3x4_to_bf16s(w.y, f[2], f[3]); e4m3x4_to_bf16s(w.z, f[4], f[5]); e4m3x4_to_bf16s(w.w, f[6], f[7]);
        const int j0 = 2 * (vbulk ? (cc ^ ((rw >> 1) & 3)) : cc);
        sts128(vb + ((j0 ^ (rw & 7)) << 4), f[0], f[1], f[2], f[3]);
        sts128(vb + (((j0 + 1) ^ (rw & 7)) << 4), f[4], f[5], f[6], f[7]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_full16 + 8 * vs);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(208));
  const int wc = wg - 2;
  const int jA = 2 * warp, jB = 2 * warp + 1;
  uint32_t qa[8];
  {
    float ssA = 0.f, ssB = 0.f;
    float fq[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      unpack_bf16x4(qraw[i], fq[i]);
      const float sq = fq[i][0] * fq[i][0] + fq[i][1] * fq[i][1] + fq[i][2] * fq[i][2] + fq[i][3] * fq[i][3];
      if (i < 4) ssA += sq; else ssB += sq;
    }
    ssA += __shfl_xor_sync(0xffffffffu, ssA, 1); ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, 1); ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
    const float scA = rsqrtf(ssA * (1.f / 64.f) + 1e-5f), scB = rsqrtf(ssB * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int rr = i >> 2, m = i & 3;
      const float sc = (rr ? scB : scA) * 1.f;
      const float2 c0 = cs[(2 * warp + rr) * 32 + 8 * m + 2 * tg], c1 = cs[(2 * warp + rr) * 32 + 8 * m + 2 * tg + 1];
      const float xe0 = (fq[i][0] * sc), xo0 = (fq[i][1] * sc), xe1 = (fq[i][2] * sc), xo1 = (fq[i][3] * sc);
      const uint32_t wq = (uint32_t)f8x2(xe0 * c0.x - xo0 * c0.y, xe0 * c0.y + xo0 * c0.x) | ((uint32_t)f8x2(xe1 * c1.x - xo1 * c1.y, xe1 * c1.y + xo1 * c1.x) << 16);
      qa[(m >> 1) * 4 + rr + 2 * (m & 1)] = wq;
    }
  }
  const int smin = seq >= 2047 ? 0 : 2047 - seq;
  const float c = a.c;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  uint32_t p2[32];
#pragma unroll
  for (int i = 0; i < 32; i++) p2[i] = 0u;
  float s[64];
  const int bar_me = 1 + wc, bar_other = 2 - wc;
  if (wc == 1) bar_arrive(1, 256);
  auto issue_pv = [&](const int t) {
    const uint32_t vb = v16 + (t % NV) * 16384;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const uint32_t vs = vb + kk * 2048;
      wgmma_pvb(o, p2[4 * kk], p2[4 * kk + 1], p2[4 * kk + 2], p2[4 * kk + 3], mkdesc(vs, ones - vs, 1024));
    }
  };
  auto issue_qk = [&](const int t) {
    const uint32_t kt = ring + t * 16384;
    wgmma_qk0(s, qa[0], qa[1], qa[2], qa[3], mkdesc(kt, 16, 512, 2));
    wgmma_qk(s, qa[4], qa[5], qa[6], qa[7], mkdesc(kt + 32, 16, 512, 2), 1);
  };
  auto wait_data = [&](const int t) { mbar_wait(bar_full + 8 * t, 0); fence_async_smem(); };
  auto wait_v16 = [&](const int t) { mbar_wait(bar_full16 + 8 * (t % NV), (t / NV) & 1); fence_async_smem(); };
  auto release16 = [&](const int t) { __syncwarp(); if (lane == 0) mbar_arrive(bar_empty16 + 8 * (t % NV)); };
  auto turn = [&]() { bar_sync(bar_me, 256); fence_f(o); fence_r(p2); wg_fence(); };
  auto pass = [&]() { bar_arrive(bar_other, 256); };
  auto settle = [&]() { wg_wait<0>(); fence_f(s); fence_f(o); fence_r(p2); };
  auto sm = [&](const int t) {
    const int s0 = (INTER ? t * CLS + r : r * TPC + t) * 128;
    const int lo = (smin > 8 ? smin : 8);
    if (s0 < lo || s0 + 127 > 2046) softmax_tile<true, false>(s, p2, c, (jA > smin ? jA : smin) - s0, (jB > smin ? jB : smin) - s0, 2046 - s0, tg);
    else softmax_tile<false, false>(s, p2, c, 0, 0, 0, tg);
  };
  if (owner) {
    bar_sync(6, 384);
    if (wc == 0) {
      const uint8_t* nk = newk + gi * 64;
      float cn[4] = {0.f, 0.f, 0.f, 0.f};
      mma_e4m3(cn, qa[0], qa[1], qa[2], qa[3], *(const uint32_t*)(nk + 4 * tg), *(const uint32_t*)(nk + 16 + 4 * tg));
      mma_e4m3(cn, qa[4], qa[5], qa[6], qa[7], *(const uint32_t*)(nk + 32 + 4 * tg), *(const uint32_t*)(nk + 48 + 4 * tg));
      const float cq = c;
      const uint32_t pa0 = bounded_exp_pack(2*tg <= jA ? cn[0]*cq : -INFINITY, 2*tg+1 <= jA ? cn[1]*cq : -INFINITY);
      const uint32_t pa1 = bounded_exp_pack(2*tg <= jB ? cn[2]*cq : -INFINITY, 2*tg+1 <= jB ? cn[3]*cq : -INFINITY);
      float cl4[4] = {0.f, 0.f, 0.f, 0.f};
      mma_bf16(cl4, pa0, pa1, 0u, 0u, 0x30803080u, 0u);
      o[32] = cl4[0]; o[33] = cl4[1]; o[34] = cl4[2]; o[35] = cl4[3];
#pragma unroll
      for (int nd = 0; nd < 8; nd++) {
        float on[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t vb0 = (uint32_t)newv[(2 * tg) * 64 + 8 * nd + gi] | ((uint32_t)newv[(2 * tg + 1) * 64 + 8 * nd + gi] << 16);
        mma_bf16(on, pa0, pa1, 0u, 0u, vb0, 0u);
        o[4 * nd] = on[0]; o[4 * nd + 1] = on[1]; o[4 * nd + 2] = on[2]; o[4 * nd + 3] = on[3];
      }
    }
  }
  wait_data(wc);
  turn(); issue_qk(wc); wg_commit(); pass(); settle();
#pragma unroll
  for (int i = 0; i < NT - 1; i++) {
    sm(2 * i + wc);
    wait_data(2 * i + 2 + wc);
    wait_v16(2 * i + wc);
    turn(); issue_qk(2 * i + 2 + wc); issue_pv(2 * i + wc); wg_commit(); pass(); settle();
    release16(2 * i + wc);
  }
  sm(2 * (NT - 1) + wc);
  wait_v16(2 * (NT - 1) + wc);
  fence_f(o); fence_r(p2); wg_fence(); issue_pv(2 * (NT - 1) + wc); wg_commit(); settle();
  release16(2 * (NT - 1) + wc);
  const int rA = 16 * warp + gi, rB = rA + 8;
  const int ow = own_of<CLS>(warp);
  const bool mine = (ow == r);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o may launch on the free SMs; the last V tile has landed
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    float* w0 = (float*)(sptr + W0_OFF) + warp * 34 * 32 + lane;
    if (wc == 0) {
#pragma unroll
      for (int i = 0; i < 32; i++) w0[i * 32] = o[i];
      w0[32 * 32] = o[32]; w0[33 * 32] = o[34];
      bar_arrive(8 + warp, 64);
    } else {
      bar_sync(8 + warp, 64);
#pragma unroll
      for (int i = 0; i < 32; i++) o[i] += w0[i * 32];
      o[32] += w0[32 * 32]; o[34] += w0[33 * 32];
    }
  }
  const int slot = r;
  if (wc == 0) {
  } else
  if (mine) {
    float* base = (float*)(sptr + STG_OFF + slot * STG_BYTES);
    float* pa = base + (rA & 31) * STG_STRIDE;
    float* pb = base + (rB & 31) * STG_STRIDE;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int col = 8 * jj + 2 * tg;
      *(uint32_t*)((char*)pa+col*2)=pack_bf16(o[4*jj+0],o[4*jj+1]);
      *(uint32_t*)((char*)pb+col*2)=pack_bf16(o[4*jj+2],o[4*jj+3]);
    }
    if (tg == 0) { pa[32] = o[32]; pb[32] = o[34]; }
  } else {
    const uint32_t tgt = mapa(stg + slot * STG_BYTES, (uint32_t)ow), rb = mapa(bar_rx, (uint32_t)ow);
    const uint32_t pa = tgt + ((rA & 31) * STG_STRIDE) * 4, pb = tgt + ((rB & 31) * STG_STRIDE) * 4;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int col = 8 * jj + 2 * tg;
      sta1u(pa+col*2,pack_bf16(o[4*jj+0],o[4*jj+1]),rb);
      sta1u(pb+col*2,pack_bf16(o[4*jj+2],o[4*jj+3]),rb);
    }
    if (tg == 0) { sta1(pa + 32 * 4, o[32], rb); sta1(pb + 32 * 4, o[34], rb); }
  }
  bar_sync(7, 256);
  const int t = tid - 256;
  const bool act = (t >> 3) < nrows_of<CLS>(r);
  const int row32 = sbase_of<CLS>(r) + (act ? (t >> 3) : 0), d0 = (t & 7) * 8, row = rbase_of<CLS>(r) + (t >> 3);
  float gt[8];
  unpack_bf16x8(gq, gt);
  mbar_wait(bar_rx, 0);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
  float l = 0.f;
#pragma unroll
  for (int sp = 0; sp < NSET; sp++) {
    const float* src = (const float*)(sptr + STG_OFF + sp * STG_BYTES) + row32 * STG_STRIDE;
    l += src[32];
    {
      float f8[8];unpack_bf16x8(*(const uint4*)((const char*)src+d0*2),f8);
      #pragma unroll
      for(int k=0;k<8;k++)acc[k]+=f8[k];
    }
  }
  const float inv = __fdividef(1.f, fmaxf(l, 0x1p-120f));
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i] = (acc[i] * inv); ss += acc[i] * acc[i]; }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = acc[i] * rn * __fdividef(1.f, 1.f + __expf(-gt[i]));
  __nv_bfloat16* dst = a.out + ((size_t)(b * 8 + (row >> 3)) * 16 + h * 8 + (row & 7)) * 64 + d0;
  uint4 u;
  u.x = pack_bf16(y[0], y[1]); u.y = pack_bf16(y[2], y[3]); u.z = pack_bf16(y[4], y[5]); u.w = pack_bf16(y[6], y[7]);
  if (act) *(uint4*)dst = u;
}
}
template <int TPC, int CLS>
constexpr int smem_bytes_l() {
  return TPC * 16384 + vsc::NV * 16384 + 2048 + 2048 + TPC * 512 + 512 + 1024 + 512 + CLS * 32 * vsc::STG_STRIDE * 4 + 4096 + 4 * 34 * 128 + 1024;
}
template <int TPC, int CLS>
static int vscl(const vsc::Args& a, int B, cudaStream_t s) {
  constexpr int SM = smem_bytes_l<TPC, CLS>();
  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<TPC, CLS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  vsc::verify_sliding_true_values_narrow<TPC, CLS><<<B * 2 * CLS, 512, SM, s>>>(a);
  return (int)cudaGetLastError();
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void init_attrs_vsc() {
  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<8, 2>());
  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<6, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<6, 3>());
}
void step_vsc(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache,
              torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor cnt,
              torch::Tensor stamps, double qk_scale_factor) {
  vsc::Args a;
'''
    + _SHARED_SOURCE_30
    + r'''  a.st = (unsigned long long*)stamps.data_ptr();
  a.ptw = (int)page_table.size(1);
  a.c = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  const int B = (int)seq_lens.size(0);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int rc = (B <= 19) ? vscl<6, 3>(a, B, s) : vscl<8, 2>(a, B, s);
  TORCH_CHECK(rc == 0, "step_vsc: launch failed");
}
''')

_dnvsb__CPP = 'void step_vsc(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor cnt, torch::Tensor stamps, double qk_scale_factor); void init_attrs_vsc();'

_dnvsb__mod = None

_dnvsb__inv = {}

_dnvsb__dummy = {}

def _dnvsb_covers_vsc(cfg, page_table_width=0):
  return cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and (cfg['head_dim'] == 64) and (cfg['page_size'] == 1) and (cfg['kv_scale'] == 1.0) and (cfg['window'] == 2048) and (cfg['q_len'] == 8) and (2 <= cfg['batch'] <= 22) and (torch.cuda.get_device_capability() == (9, 0))

def _dnvsb_build():
  global _dnvsb__mod
  if _dnvsb__mod is None:
    _dnvsb__mod = _dn_load_inline('attn_ready_26456521b66b', cpp_sources=_dnvsb__CPP, cuda_sources=_dnvsb__SRC, functions=['step_vsc', 'init_attrs_vsc'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
    _dnvsb__mod.init_attrs_vsc()
  return _dnvsb__mod

def _dnvsb__args(dev):
  if dev not in _dnvsb__dummy:
    _dnvsb__dummy[dev] = (torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.int32, device=dev), torch.zeros(8, dtype=torch.int64, device=dev))
  return _dnvsb__dummy[dev]

def _dnvsb_step_vsc(data):
  cfg = data['config']
  batch = cfg['batch']
  dev = data['qkv'].device
  mod = _dnvsb_build()
  key = (cfg['rope_theta'], dev)
  if key not in _dnvsb__inv:
    _dnvsb__inv[key] = 1.0 / cfg['rope_theta'] ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64)
  wso, wsl, cnt, stamps = _dnvsb__args(dev)
  out = torch.empty((batch, 8, 1024), dtype=torch.bfloat16, device=dev)
  mod.step_vsc(data['qkv'].view(batch * 8, -1), data['seq_lens'], data['page_table'], data['cache_loc'], data['k_cache'], data['v_cache'], _dnvsb__inv[key], out, wso, wsl, cnt, stamps, cfg['qk_scale_factor'])
  return out

_dndfone__SRC = (r'''#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

#include <cuda_fp16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ float SIGF(float g) { return __fdividef(1.f, 1.f + __expf(-g)); }
namespace o1 {
constexpr int D = 64, G = 8, NWARP = 16, NTHR = 512, ACC_ROW = 68;
constexpr float OFFSET2 = 9.5f;
constexpr int QPR = 32;
struct Args {
  const __nv_bfloat16* qkv;
'''
    + _SHARED_SOURCE_59
    + r'''  unsigned long long* st;
  int ptw;
  float qscale;
  long long kvbytes;
};
'''
    + _SHARED_SOURCE_38
    + r'''__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) { __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *(unsigned*)&h; }
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) {
  return __nv_cvt_float2_to_fp8x2(make_float2((lo), (hi)), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void st_ll(uint4* p, float v0, float v1, unsigned f) {
  const unsigned long long a = ((unsigned long long)f << 32) | __float_as_uint(v0);
  const unsigned long long b = ((unsigned long long)f << 32) | __float_as_uint(v1);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(a) : "memory");
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"((const char*)p+8), "l"(b) : "memory");
}
__device__ __forceinline__ uint4 ld_ll(const uint4* p) {
  unsigned long long a,b;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(a) : "l"(p) : "memory");
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(b) : "l"((const char*)p+8) : "memory");
  return make_uint4((unsigned)a,(unsigned)(a>>32),(unsigned)b,(unsigned)(b>>32));
}
__device__ __forceinline__ unsigned par_f(float v, unsigned tag) { return (__float_as_uint(v) & ~1u) | (tag & 1u); }
__device__ __forceinline__ void cpa16(void* sm, const void* g, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(sm)), "l"(g), "r"(ok ? 16 : 0) : "memory");
}
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 ld_cg4(const uint4* p) {
  uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
'''
    + _SHARED_SOURCE_46
    + r'''  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned movtrans(unsigned x) {
  unsigned r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r;
'''
    + _SHARED_SOURCE_45
    + r'''__device__ __forceinline__ uint4 ldkv(const uint8_t* p) {
  return __ldcg((const uint4*)p);
}
struct Frag { uint4 k[2]; uint4 v[2]; };
template <int NCH, int NSTEP, int PD, int LGP = 0>
__global__ void
__launch_bounds__(NTHR, 1) step_fastgate(const Args a) {
  constexpr int C = NWARP * NSTEP * 16;
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, gi = lane >> 2, tg = lane & 3;
  const int h = blockIdx.x / NCH, c = blockIdx.x % NCH;
  __shared__ float2 Ow[NWARP][G][33];
  __shared__ float lw[NWARP][G];
  __shared__ float fin[NWARP][66];
  __shared__ int nready, lseen[NCH];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned flag = *(volatile const unsigned*)(a.counter + 8 + h) + 1u;
  const int base_w = c * C + w * NSTEP * 16;
  const int* ptb = a.pt;
  int row[NSTEP][2];
#pragma unroll
  for (int i = 0; i < NSTEP; i++)
#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
      const int s = base_w + i * 16 + tl * 8 + gi;
      row[i][tl] = (s < (a.ptw << LGP)) ? ((__ldg(ptb + (s >> LGP)) << LGP) | (s & ((1 << LGP) - 1))) : 0;
    }
  const int seq = __ldg(a.seq_lens);
  const __nv_bfloat16* tok = a.qkv;
  const uint4* qp = (const uint4*)(tok + (h * G + gi) * D + 16 * tg);
  const uint4 qr0 = __ldg(qp), qr1 = __ldg(qp + 1);
  float gate0 = 0.f, gate1 = 0.f;
  if (c < G && w == 0) { gate0 = __bfloat162float(tok[1280 + (h * G + c) * D + lane]); gate1 = __bfloat162float(tok[1280 + (h * G + c) * D + lane + 32]); }
  const int ns = seq - base_w;
  const bool has_new = (ns >= 0) && (ns < NSTEP * 16);
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long loc = 0;
  const int new_i = ns >> 4, new_t = (ns >> 3) & 1, new_s = ns & 7;
  if (has_new) {
    loc = __ldg(a.cache_loc);
    if (gi == new_s) {
      nk0 = __ldg((const uint4*)(tok + 1024 + h * D + 16 * tg)); nk1 = __ldg((const uint4*)(tok + 1024 + h * D + 16 * tg) + 1);
      nv0 = __ldg((const uint4*)(tok + 1152 + h * D + 16 * tg)); nv1 = __ldg((const uint4*)(tok + 1152 + h * D + 16 * tg) + 1);
    }
  }
  auto issue = [&](Frag& f, int i) {
#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
      const int s = base_w + i * 16 + tl * 8 + gi;
      f.k[tl] = make_uint4(0, 0, 0, 0);
      f.v[tl] = make_uint4(0, 0, 0, 0);
      const bool ok = s < seq;
      if (ok) {
        const size_t off = ((size_t)row[i][tl] * 2 + h) * D + 16 * tg;
        f.k[tl] = ldkv(a.kc + off);
        f.v[tl] = ldkv(a.vc + off);
      }
    }
  };
  Frag fr[PD + 1];
#pragma unroll
  for (int i = 0; i < PD; i++) issue(fr[i], i);
  do {} while (0);
  unsigned qb[4];
  {
    float f[16];
    unpack_bf16x8(qr0, f); unpack_bf16x8(qr1, f + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += f[i] * f[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; j++) qb[j] = (unsigned)f8x2(f[4 * j] * sc, f[4 * j + 1] * sc) | ((unsigned)f8x2(f[4 * j + 2] * sc, f[4 * j + 3] * sc) << 16);
  }
  const float sc2 = a.qscale, rsc2 = 1.f / a.qscale;
  float o[4][4];
#pragma unroll
  for (int m = 0; m < 4; m++) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
  float l0 = 0.f, l1 = 0.f, mr0 = -INFINITY, mr1 = -INFINITY, th0 = 0.f, th1 = 0.f;
  const bool wvalid = base_w <= seq;
  const bool tailw = base_w + NSTEP * 16 - 1 > seq;
  if (wvalid) {
#pragma unroll
    for (int i = 0; i < NSTEP; i++) {
      Frag& f = fr[i % (PD + 1)];
      if (i + PD < NSTEP) issue(fr[(i + PD) % (PD + 1)], i + PD);
      if (has_new && i == new_i) {
        if (gi == new_s) {
          float x[16];
          unpack_bf16x8(nk0, x); unpack_bf16x8(nk1, x + 8);
          float ss = 0.f;
#pragma unroll
          for (int j = 0; j < 16; j++) ss += x[j] * x[j];
          ss += __shfl_xor_sync(0x0u + (0xFu << (4 * new_s)), ss, 1); ss += __shfl_xor_sync(0x0u + (0xFu << (4 * new_s)), ss, 2);
          const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          unsigned wd[4];
#pragma unroll
          for (int j = 0; j < 4; j++) wd[j] = (unsigned)f8x2(round_bf(x[4 * j] * sc), round_bf(x[4 * j + 1] * sc)) | ((unsigned)f8x2(round_bf(x[4 * j + 2] * sc), round_bf(x[4 * j + 3] * sc)) << 16);
          const uint4 kn = make_uint4(wd[0], wd[1], wd[2], wd[3]);
          float y[16];
          unpack_bf16x8(nv0, y); unpack_bf16x8(nv1, y + 8);
          unsigned wv[4];
#pragma unroll
          for (int j = 0; j < 4; j++) wv[j] = (unsigned)f8x2(y[4 * j], y[4 * j + 1]) | ((unsigned)f8x2(y[4 * j + 2], y[4 * j + 3]) << 16);
          const uint4 vn = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          if (new_t == 0) { f.k[0] = kn; f.v[0] = vn; } else { f.k[1] = kn; f.v[1] = vn; }
          *(uint4*)(a.kcw + ((size_t)loc * 2 + h) * D + 16 * tg) = kn;
          *(uint4*)(a.vcw + ((size_t)loc * 2 + h) * D + 16 * tg) = vn;
        }
      }
      float cc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_e4m3(cc, f.k[0].x, f.k[1].x, f.k[0].y, f.k[1].y, qb[0], qb[1]);
      mma_e4m3(cc, f.k[0].z, f.k[1].z, f.k[0].w, f.k[1].w, qb[2], qb[3]);
      if (tailw) {
        const int s0 = base_w + i * 16 + gi;
        if (s0 > seq) { cc[0] = -INFINITY; cc[1] = -INFINITY; }
        if (s0 + 8 > seq) { cc[2] = -INFINITY; cc[3] = -INFINITY; }
      }
      bool upd = (i == 0);
      if (i > 0) {
        const bool need = fmaxf(fmaxf(cc[0], cc[2]) - th0, fmaxf(cc[1], cc[3]) - th1) > 0.f;
        upd = __any_sync(0xffffffffu, need);
      }
      if (upd) {
        float m0 = fmaxf(cc[0], cc[2]) * sc2, m1 = fmaxf(cc[1], cc[3]) * sc2;
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
        const float n0 = fmaxf(mr0, m0), n1 = fmaxf(mr1, m1);
        if (i > 0) {
          const float al0 = ex2(mr0 - n0), al1 = ex2(mr1 - n1);
          l0 *= al0; l1 *= al1;
#pragma unroll
          for (int m = 0; m < 4; m++) { o[m][0] *= al0; o[m][1] *= al1; o[m][2] *= al0; o[m][3] *= al1; }
        }
        mr0 = n0; mr1 = n1;
        th0 = (mr0 + 8.0f) * rsc2; th1 = (mr1 + 8.0f) * rsc2;
      }
      const float p0 = ex2(fmaf(cc[0], sc2, -mr0)), p1 = ex2(fmaf(cc[1], sc2, -mr1)), p2 = ex2(fmaf(cc[2], sc2, -mr0)), p3 = ex2(fmaf(cc[3], sc2, -mr1));
      l0 += p0 + p2; l1 += p1 + p3;
      const unsigned b0 = movtrans(pack_f16(p0, p1)), b1 = movtrans(pack_f16(p2, p3));
#pragma unroll
      for (int m = 0; m < 4; m++) {
        const unsigned w0 = m == 0 ? f.v[0].x : m == 1 ? f.v[0].y : m == 2 ? f.v[0].z : f.v[0].w;
        const unsigned w1 = m == 0 ? f.v[1].x : m == 1 ? f.v[1].y : m == 2 ? f.v[1].z : f.v[1].w;
        const unsigned u0 = __byte_perm(movtrans(w0), 0u, 0x3120u), u1 = __byte_perm(movtrans(w1), 0u, 0x3120u);
        mma16816(o[m], cvt_f16x2(u0 & 0xffffu), cvt_f16x2(u0 >> 16), cvt_f16x2(u1 & 0xffffu), cvt_f16x2(u1 >> 16), b0, b1);
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 4); l1 += __shfl_xor_sync(0xffffffffu, l1, 4);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 8); l1 += __shfl_xor_sync(0xffffffffu, l1, 8);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 16); l1 += __shfl_xor_sync(0xffffffffu, l1, 16);
  {
    const float wm0 = (mr0 == -INFINITY) ? 0.f : ex2(fminf(mr0 - OFFSET2, 80.f));
    const float wm1 = (mr1 == -INFINITY) ? 0.f : ex2(fminf(mr1 - OFFSET2, 80.f));
#pragma unroll
    for (int m = 0; m < 4; m++) {
      Ow[w][2 * tg][8 * (gi >> 1) + (gi & 1) + 2 * m] = make_float2(o[m][0] * wm0, o[m][2] * wm0);
      Ow[w][2 * tg + 1][8 * (gi >> 1) + (gi & 1) + 2 * m] = make_float2(o[m][1] * wm1, o[m][3] * wm1);
    }
    if (gi == 0) { lw[w][2 * tg] = l0 * wm0; lw[w][2 * tg + 1] = l1 * wm1; }
  }
  __syncthreads();
  uint4* LL = (uint4*)a.acc;
  if (t < 256) {
    const int g = t >> 5, wd = t & 31;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int x = 0; x < NWARP; x++) {
      const float2 u = Ow[x][g][wd];
      a0 += u.x; a1 += u.y;
    }
    asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" :: "l"((unsigned*)a.acc + ((size_t)(h * NCH + c) * G + g) * D + 2 * wd), "r"(par_f(a0, flag)), "r"(par_f(a1, flag)) : "memory");
  } else if (t < 264 && !false) {
    const int g = t - 256;
    float ls = 0.f;
#pragma unroll
    for (int x = 0; x < NWARP; x++) ls += lw[x][g];
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"((unsigned*)a.acc + (size_t)2 * NCH * G * D + (h * NCH + c) * G + g), "r"(par_f(ls, flag)) : "memory");
  }
  do {} while (0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr bool dry = false;
  if (c >= G) return;
  const int fc = c;
  {
    const int p = t >> 3, q0 = t & 7;
    float f[10];
    {
      const unsigned* pr = (const unsigned*)a.acc + ((size_t)(h * NCH + p) * G + fc) * D + 8 * q0;
      const unsigned* pl = (const unsigned*)a.acc + (size_t)2 * NCH * G * D + (h * NCH + p) * G + fc;
      const unsigned want = flag & 1u;
      unsigned L = 0;
      uint4 A, B;
      if (q0 == 0) { do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(L) : "l"(pl) : "memory"); } while ((L & 1u) != want); }
      __syncwarp();
      bool done = false;
      while (!done) {
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(A.x), "=r"(A.y), "=r"(A.z), "=r"(A.w) : "l"(pr) : "memory");
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(B.x), "=r"(B.y), "=r"(B.z), "=r"(B.w) : "l"(pr + 4) : "memory");
        done = ((A.x & A.y & A.z & A.w & B.x & B.y & B.z & B.w & 1u) == want && ((A.x | A.y | A.z | A.w | B.x | B.y | B.z | B.w) & 1u) == want);
      }
      f[0] = __uint_as_float(A.x & ~1u); f[1] = __uint_as_float(A.y & ~1u); f[2] = __uint_as_float(A.z & ~1u); f[3] = __uint_as_float(A.w & ~1u);
      f[4] = __uint_as_float(B.x & ~1u); f[5] = __uint_as_float(B.y & ~1u); f[6] = __uint_as_float(B.z & ~1u); f[7] = __uint_as_float(B.w & ~1u);
      f[8] = (q0 == 0) ? __uint_as_float(L & ~1u) : 0.f; f[9] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < 10; j++) { f[j] += __shfl_xor_sync(0xffffffffu, f[j], 8); f[j] += __shfl_xor_sync(0xffffffffu, f[j], 16); }
    if (lane < 8) {
#pragma unroll
      for (int j = 0; j < 8; j++) fin[w][8 * q0 + j] = f[j];
      if (q0 == 0) fin[w][64] = f[8];
    }
  }
  constexpr int NFW = NWARP;
  __syncthreads();
  do {} while (0);
  if (w == 0) {
    float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
    for (int x = 0; x < NFW; x++) { n0 += fin[x][lane]; n1 += fin[x][lane + 32]; den += fin[x][64]; }
    const float inv = __frcp_rn(den), v0 = (n0 * inv), v1 = (n1 * inv);
    float ss = v0 * v0 + v1 * v1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat16 y0 = __float2bfloat16(v0 * r * SIGF(gate0)), y1 = __float2bfloat16(v1 * r * SIGF(gate1));
    if (!dry) { a.out[(h * G + c) * D + lane] = y0; a.out[(h * G + c) * D + lane + 32] = y1; }
    if (!dry && c == 0 && lane == 0) *(volatile unsigned*)(a.counter + 8 + h) = flag;
    do {} while (0);
  }
}
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void step_d1f(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor out, torch::Tensor acc, torch::Tensor counter,
              torch::Tensor stamps, double qk_scale_factor) {
  o1::Args a;
  a.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = page_table.data_ptr<int>();
  a.cache_loc = (const long long*)cache_loc.data_ptr<int64_t>();
  a.kc = (const uint8_t*)k_cache.data_ptr(); a.vc = (const uint8_t*)v_cache.data_ptr();
  a.kcw = (uint8_t*)k_cache.data_ptr(); a.vcw = (uint8_t*)v_cache.data_ptr();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.acc = acc.data_ptr<float>();
  a.counter = (unsigned*)counter.data_ptr<int>();
  a.st = (unsigned long long*)stamps.data_ptr();
  a.ptw = (int)page_table.size(1);
  a.kvbytes = (long long)k_cache.numel();
  a.qscale = (float)(qk_scale_factor * 0.125 * 1.4426950408889634);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(128); cfg.blockDim = dim3(o1::NTHR); cfg.stream = s;
  cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  const int pg = (int)k_cache.size(1), keys = a.ptw * pg;
#define PGL(L) { if (keys > 98304) cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 7, 0, L>, a); else if (keys > 81920) cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 6, 0, L>, a); else cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 5, 0, L>, a); return; }
  if (pg == 16) PGL(4) if (pg == 64) PGL(6)
  if (a.ptw > 114688) cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 8, 0>, a);
  else if (a.ptw > 98304) cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 7, 0>, a);
  else if (a.ptw > 81920) cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 6, 0>, a); else cudaLaunchKernelEx(&cfg, o1::step_fastgate<64, 5, 0>, a);
}
''')

_dndfone__CPP = 'void step_d1f(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor out, torch::Tensor acc, torch::Tensor counter, torch::Tensor stamps, double qk_scale_factor);'

_dndfone__mod = None

_dndfone__work = {}

def _dndfone_covers(cfg, page_table_width=0):
  return cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and (cfg['head_dim'] == 64) and (cfg['page_size'] == 1) and (cfg['kv_scale'] == 1.0) and (cfg['window'] == 0) and (cfg['q_len'] == 1) and (cfg['batch'] == 1) and (0 < page_table_width <= 131072)

def _dndfone_build():
  global _dndfone__mod
  if _dndfone__mod is None:
    _dndfone__mod = _dn_load_inline('attn_ready_eb5390bd5e28', cpp_sources=_dndfone__CPP, cuda_sources=_dndfone__SRC, functions=['step_d1f'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
  return _dndfone__mod

def _dndfone_step(data):
  cfg = data['config']
  dev = data['qkv'].device
  mod = _dndfone_build()
  if dev not in _dndfone__work:
    _dndfone__work[dev] = (torch.zeros((2 * 64 * 8 * 32 + 2 * 64 * 8) * 4, dtype=torch.float32, device=dev), torch.zeros(16, dtype=torch.int32, device=dev), torch.zeros(512, dtype=torch.int64, device=dev))
  acc, cnt, stamps = _dndfone__work[dev]
  out = torch.empty((1, 1, 1024), dtype=torch.bfloat16, device=dev)
  mod.step_d1f(data['qkv'].view(1, -1), data['seq_lens'], data['page_table'], data['cache_loc'], data['k_cache'], data['v_cache'], out, acc, cnt, stamps, cfg['qk_scale_factor'])
  return out
_dnvfb__CUDA_SRC = (r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
#include <stdint.h>
#include <type_traits>
__device__ __forceinline__ float SIGF(float g) { return __fdividef(1.f, 1.f + __expf(-g)); }
'''
    + _SHARED_SOURCE_0
    + r'''namespace {
constexpr int NST = 4;
constexpr int NV = 4;
constexpr int AHEAD = 3;
constexpr int MAXSEG = 32;
constexpr int NIDX = 8;
constexpr int V16_OFF = (4 + 4) * 16384;
constexpr int VT_SLOT = 18432;
constexpr int ONES_OFF = V16_OFF + NV * VT_SLOT;
'''
    + _SHARED_SOURCE_23
    + r'''__device__ __forceinline__ void mbar_wait_h(uint32_t b, uint32_t par, uint32_t ns) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(b),
      "r"(par), "r"(ns)
      : "memory");
}
'''
    + _SHARED_SOURCE_22
    + r'''__device__ __forceinline__ void cpa16(uint32_t d, const void *s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory");
}
'''
    + _SHARED_SOURCE_3
    + r'''__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t bt_pack(float lo, float hi, float bias) {
  uint32_t p = __byte_perm(__float_as_uint(lo + bias), __float_as_uint(hi + bias), 0x5410);
  return p;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
'''
    + _SHARED_SOURCE_33
    + r'''asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(0x7B807B80u));
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b) : "r"(b), "r"(0x7B807B80u));
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void e4m3x4_to_f16(uint32_t w, uint32_t &a, uint32_t &b) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(a), "=r"(b)
      : "r"(w));
}
'''
    + _SHARED_SOURCE_41
    + r'''__device__ __forceinline__ void qsplit4(uint32_t w, float c, uint32_t &hi, uint32_t &lo) {
  uint32_t ha, hb;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n" : "=r"(ha), "=r"(hb) : "r"(w));
  float f[4];
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f[0]), "=f"(f[1]) : "r"(ha));
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f[2]), "=f"(f[3]) : "r"(hb));
#pragma unroll
  for (int k = 0; k < 4; k++) f[k] *= c;
  uint16_t h01, h23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h01) : "f"(f[1]), "f"(f[0]));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h23) : "f"(f[3]), "f"(f[2]));
  hi = (uint32_t)h01 | ((uint32_t)h23 << 16);
  uint32_t ga, gb;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n" : "=r"(ga), "=r"(gb) : "r"(hi));
  float g[4];
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(g[0]), "=f"(g[1]) : "r"(ga));
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(g[2]), "=f"(g[3]) : "r"(gb));
  uint16_t l01, l23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(l01) : "f"(f[1] - g[1]), "f"(f[0] - g[0]));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(l23) : "f"(f[3] - g[3]), "f"(f[2] - g[2]));
  lo = (uint32_t)l01 | ((uint32_t)l23 << 16);
}
__device__ __forceinline__ uint32_t pk4(float a, float b, float c, float d) {
  const uint32_t u = __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040);
  const uint32_t v = __byte_perm(__float_as_uint(c), __float_as_uint(d), 0x0040);
  return __byte_perm(u, v, 0x5410);
}
template <bool MASK>
__device__ __forceinline__ float mval(const float (&s)[64], int e, int cut0, int cut1) {
  const int col = 8 * (e >> 2) + (e & 1);
  return (!MASK || col <= ((e & 2) ? cut1 : cut0)) ? s[e] : -INFINITY;
}
template <bool MASK>
__device__ __forceinline__ void codes8(const float (&s)[64], uint32_t (&p8)[16], float mA, float mB, int cut0, int cut1) {
  const float M = 1048576.f, kA = (M + (7.f + 6.f)) - mA, kB = (M + (7.f + 6.f)) - mB;
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    float z[16];
#pragma unroll
    for (int e = 0; e < 16; e++) z[e] = fmaxf(mval<MASK>(s, 16 * kk + e, cut0, cut1) + ((e & 2) ? kB : kA), M);
    p8[4 * kk + 0] = pk4(z[0], z[1], z[4], z[5]);
    p8[4 * kk + 1] = pk4(z[2], z[3], z[6], z[7]);
    p8[4 * kk + 2] = pk4(z[8], z[9], z[12], z[13]);
    p8[4 * kk + 3] = pk4(z[10], z[11], z[14], z[15]);
  }
}
template <bool MASK>
__device__ __forceinline__ void softmax8(const float (&s)[64], uint32_t (&p8)[16], float &mA, float &mB, float (&o)[36], int cut0, int cut1) {
  __half2 hA[16], hB[16];
#pragma unroll
  for (int jj = 0; jj < 16; jj++) {
    uint32_t ra, rb;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(ra) : "f"(mval<MASK>(s, 4 * jj + 1, cut0, cut1)), "f"(mval<MASK>(s, 4 * jj, cut0, cut1)));
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(rb) : "f"(mval<MASK>(s, 4 * jj + 3, cut0, cut1)), "f"(mval<MASK>(s, 4 * jj + 2, cut0, cut1)));
    hA[jj] = *(__half2 *)&ra; hB[jj] = *(__half2 *)&rb;
  }
  __half2 xa[8], xb[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) { xa[jj] = __hmax2(hA[jj], hA[jj + 8]); xb[jj] = __hmax2(hB[jj], hB[jj + 8]); }
#pragma unroll
  for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
    for (int jj = 0; jj < w; jj++) { xa[jj] = __hmax2(xa[jj], xa[jj + w]); xb[jj] = __hmax2(xb[jj], xb[jj + w]); }
  float tA = fmaxf(__low2float(xa[0]), __high2float(xa[0])), tB = fmaxf(__low2float(xb[0]), __high2float(xb[0]));
  tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 1)); tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 2));
  tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 1)); tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 2));
  const bool nA = tA > mA + (2.5f - 0.875f), nB = tB > mB + (2.5f - 0.875f);
  if (__any_sync(0xffffffffu, nA || nB)) {
    const float uA = tA, uB = tB;
    const float sA = nA ? ex2(mA - uA) : 1.f, sB = nB ? ex2(mB - uB) : 1.f;
#pragma unroll
    for (int jj = 0; jj < 9; jj++) { o[4 * jj] *= sA; o[4 * jj + 1] *= sA; o[4 * jj + 2] *= sB; o[4 * jj + 3] *= sB; }
    if (nA) mA = uA;
    if (nB) mB = uB;
  }
  const float ph = 0.f;
  const __half2 kA = __float2half2_rn((128.f + 7.f + 6.f + ph) - (mA == -INFINITY ? 0.f : mA));
  const __half2 kB = __float2half2_rn((128.f + 7.f + 6.f + ph) - (mB == -INFINITY ? 0.f : mB));
  const __half2 lo = __float2half2_rn(128.f);
#pragma unroll
  for (int jj = 0; jj < 16; jj++) { hA[jj] = __hmax2(__hadd2(hA[jj], kA), lo); hB[jj] = __hmax2(__hadd2(hB[jj], kB), lo); }
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    p8[4 * kk + 0] = __byte_perm(*(uint32_t *)&hA[4 * kk], *(uint32_t *)&hA[4 * kk + 1], 0x6420);
    p8[4 * kk + 1] = __byte_perm(*(uint32_t *)&hB[4 * kk], *(uint32_t *)&hB[4 * kk + 1], 0x6420);
    p8[4 * kk + 2] = __byte_perm(*(uint32_t *)&hA[4 * kk + 2], *(uint32_t *)&hA[4 * kk + 3], 0x6420);
    p8[4 * kk + 3] = __byte_perm(*(uint32_t *)&hB[4 * kk + 2], *(uint32_t *)&hB[4 * kk + 3], 0x6420);
  }
}
__device__ __forceinline__ void mask_s(float (&s)[64], int cut0, int cut1) {
#pragma unroll
  for (int jj = 0; jj < 16; jj++) {
    const int col = 8 * jj;
    if (col > cut0) s[4 * jj] = -INFINITY;
    if (col + 1 > cut0) s[4 * jj + 1] = -INFINITY;
    if (col > cut1) s[4 * jj + 2] = -INFINITY;
    if (col + 1 > cut1) s[4 * jj + 3] = -INFINITY;
  }
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
'''
    + _SHARED_SOURCE_20
    + _SHARED_SOURCE_10
    + r'''__device__ int g_kvflag[64];
template <int LGP> __device__ __forceinline__ void idx_stage(uint32_t d, const int *ptb, int p0, bool ok, uint32_t bar) {
  if constexpr (LGP == 0) {
    cpa4(d, ptb + (ok ? p0 : 0), ok ? 4 : 0);
    cpa_arrive(bar);
  } else {
    const uint32_t v = ok ? (uint32_t)((__ldg(ptb + (p0 >> LGP)) << LGP) | (p0 & ((1 << LGP) - 1))) : 0u;
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(d), "r"(v) : "memory");
    mbar_arrive(bar);
  }
}
template <bool PR, int LGP = 0>
__global__ void __launch_bounds__(512, 1)
    verify_full_fp8pv(const uint8_t *__restrict__ q8,
'''
    + _SHARED_SOURCE_24
    + r'''  ;
'''
    + _SHARED_SOURCE_18
    + r'''  if (tid < 32) {
    const int G = nsplit;
    const int nb = tid < batch ? seqlens[tid] : 0;
    const int Tb = (nb + 127) >> 7;
    int incl = Tb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    const int Pb = incl - Tb;
    const int Ttot = __shfl_sync(0xffffffffu, incl, 31);
    const int Ge = min(G, Ttot);
    const int rho = (Ttot >= 8 * Ge) ? 5 : 0;
    const int U = Ttot + rho * (batch - 1);
    auto first_tile = [&](int c) -> int {
      if (c >= Ge) return Ttot;
      const int tau = Ge == 132 ? (int)(((unsigned)c * (unsigned)U + 131u) / 132u) : (int)(((unsigned)c * (unsigned)U + (unsigned)Ge - 1u) / (unsigned)Ge);
      int cand = Ttot;
      if (tid < batch && Tb > 0) {
        const int umin = Pb + rho * tid, umax = Pb + Tb - 1 + rho * tid;
        cand = tau <= umin ? Pb : (tau <= umax ? tau - rho * tid : Ttot);
      }
      return __reduce_min_sync(0xffffffffu, cand);
    };
    const long long lo = first_tile((int)blockIdx.x), hi = first_tile((int)blockIdx.x + 1);
    const unsigned m = __ballot_sync(0xffffffffu, tid < batch && (long long)incl > lo);
    for (int bq = (m ? __ffs(m) - 1 : batch), k = 0; bq < batch && k < MAXSEG; bq++, k++) {
      const int Pq = __shfl_sync(0xffffffffu, Pb, bq);
      if ((long long)Pq >= hi) break;
      const int tb = (int)max(lo, (long long)Pq) - Pq;
      if (tid < 12) asm volatile("prefetch.global.L2 [%0];" ::"l"(pt + (size_t)bq * max_pages + ((tb * 128) >> LGP) + tid * 32));
    }
    int ns = 0, tot = 0;
    for (int bq = (m ? __ffs(m) - 1 : batch); bq < batch && ns < MAXSEG; bq++) {
      const int Pq = __shfl_sync(0xffffffffu, Pb, bq), Tq = __shfl_sync(0xffffffffu, Tb, bq);
      const int nq = __shfl_sync(0xffffffffu, nb, bq);
      if ((long long)Pq >= hi) break;
      const int tb = (int)max(lo, (long long)Pq) - Pq, te = (int)min(hi, (long long)Pq + Tq) - Pq;
      if (te <= tb) continue;
      const int cf = 0, cl = 0;
      int bm_q0 = 0, bm_q1 = 128;
      if (false) {
        const int ncq = cl - cf + 1, rk = (int)blockIdx.x - cf;
        const int lo_f = first_tile(cf), hi_l = first_tile(cl + 1);
        const bool bf = lo_f < Pq, bl = hi_l > Pq + Tq;
        const int bwu = batch <= 20 ? 0 : 2;
        int W = 0, cw = 0, wr = 4;
        for (int r = 0; r < ncq; r++) {
          const int w = ((r == 0 && bf) || (r == ncq - 1 && bl)) ? bwu : 4;
          if (r == rk) { cw = W; wr = w; }
          W += w;
        }
        if (W == 0) {
          W = ncq; cw = rk; wr = 1;
        }
        bm_q0 = 128 * cw / W;
        bm_q1 = 128 * (cw + wr) / W;
      }
      if (tid == 0) {
        int *e = (int *)segt + 2 + ns * 8;
        e[0] = bq; e[1] = tb; e[2] = te - tb; e[3] = nq; e[4] = (int)blockIdx.x - cf; e[5] = cl - cf + 1;
        e[6] = bm_q0; e[7] = bm_q1;
      }
      ns++;
      tot += te - tb;
    }
    if (tid == 0) {
      segt[0] = ns;
      if (batch <= 20)
        for (int i = 0, j = ns - 1; i < j; i++, j--) {
          int *ei = (int *)segt + 2 + i * 8, *ej = (int *)segt + 2 + j * 8;
          for (int k = 0; k < 8; k++) { const int x = ei[k]; ei[k] = ej[k]; ej[k] = x; }
        }
      segt[1] = tot;
      segt[2 + 8 * MAXSEG] = 0;
    }
  }
  if (tid == 32) {
    for (int i = 0; i < 4; i++) {
      mbar_init(bar_full + 8 * i, 128);
      mbar_init(bar_empty + 8 * i, 8);
    }
    for (int i = 0; i < 4; i++) {
      mbar_init(bar_fullv + 8 * i, 128);
      mbar_init(bar_emptyv + 8 * i, 4);
    }
    for (int i = 0; i < NIDX; i++) mbar_init(bar_idx + 8 * i, 128);
    for (int i = 0; i < NV; i++) {
      mbar_init(bar_full16 + 8 * i, 4);
      mbar_init(bar_empty16 + 8 * i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < NV * 2 * 64; i += 512) sts128(v16 + (i >> 7) * VT_SLOT + ((i >> 6) & 1) * 9216 + 8192 + 16 * (i & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(48));
    const int c16 = wtid & 7, g = wtid >> 3;
    const int nseg = segt[0];
    int gb = 0;
    const uint64_t pol = policy_evict_first();
    for (int sg = 0; sg < nseg; sg++) {
      const int b = segt[2 + sg * 8], tb = segt[3 + sg * 8], cnt = segt[4 + sg * 8], n = segt[5 + sg * 8];
      const int *ptb = pt + (size_t)b * max_pages;
      bool kvw = false;
      for (int k = 0; k < AHEAD && k < cnt; k++) {
        const int slot = (gb + k) % NIDX, p0 = (tb + k) * 128 + wtid;
        const bool ok = p0 < n;
        idx_stage<LGP>(sidx + slot * 512 + wtid * 4, ptb, p0, ok, bar_idx + 8 * slot);
      }
      for (int it = 0; it < cnt; it++) {
        const int gt = gb + it;
        const int st = gt % 4, slot = gt % NIDX, sv = gt % 4;
        const uint32_t ph = (gt / 4) & 1, iph = (gt / NIDX) & 1, phv = (gt / 4) & 1;
        mbar_wait(bar_idx + 8 * slot, iph);
        const uint4 ia = lds128(sidx + slot * 512 + g * 32), ib = lds128(sidx + slot * 512 + g * 32 + 16);
        const uint32_t idx[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
        mbar_wait(bar_empty + 8 * st, ph ^ 1);
        if (!kvw && (tb + it) * 128 + 127 >= n - 8) {
          kvw = true;
          if (wtid == 0) {
            int seen;
            do {
              asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(seen) : "l"(g_kvflag + b) : "memory");
            } while (seen < 2);
          }
          bar_sync(4, 128);
        }
        const uint32_t kd = ring + st * 16384 + g * 1024, vd = vring + sv * 16384 + g * 1024;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t off = i * 128 + ((c16 ^ i) << 4);
          const size_t src = (size_t)idx[i] * 128 + c16 * 16;
          cpa16h(kd + off, kc + src, pol);
        }
        cpa_arrive(bar_full + 8 * st);
        mbar_wait(bar_emptyv + 8 * sv, phv ^ 1);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t off = i * 128 + ((c16 ^ i) << 4);
          const size_t src = (size_t)idx[i] * 128 + c16 * 16;
          cpa16h(vd + off, vc + src, pol);
        }
        cpa_arrive(bar_fullv + 8 * sv);
        if (it + AHEAD < cnt) {
          const int k = it + AHEAD, slot2 = (gb + k) % NIDX, p0 = (tb + k) * 128 + wtid;
          const bool ok = p0 < n;
          idx_stage<LGP>(sidx + slot2 * 512 + wtid * 4, ptb, p0, ok, bar_idx + 8 * slot2);
        }
      }
      gb += cnt;
    }
    return;
  }
  if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(48));
'''
    + _SHARED_SOURCE_2
    + r'''      if (wtid == 0) { atomicAdd(g_kvflag + bq, 1);
      }
    }
    const int ntot = segt[1];
    const int mj = ln >> 3, mi = ln & 7, cp = warp;
    const int ch = 2 * cp + (mj >> 1);
    const uint32_t ld_off = (uint32_t)((8 * (mj & 1) + mi) * 128 + ((ch ^ mi) << 4));
    const int dd = (mj & 1) == 0 ? (mi < 4 ? 2 * mi : 2 * mi + 1) : (mi < 4 ? 2 * mi + 1 : 2 * mi);
    const int nrow = 16 * (ch & 3) + dd;
    const uint32_t st_base = (uint32_t)((ch >> 2) * 9216 + nrow * 128), st_sw = (uint32_t)(nrow & 7);
    const int pgrp = ln >> 2;
    const uint32_t sel0 = pgrp < 4 ? 0x6420u : 0x7531u, sel1 = pgrp < 4 ? 0x7531u : 0x6420u;
    for (int cv = 0; cv < ntot; cv++) {
      const int st = cv % 4, vs = cv % NV;
      mbar_wait(bar_fullv + 8 * st, (cv / 4) & 1);
      const uint32_t vt = vring + st * 16384 + ld_off, vb = v16 + vs * VT_SLOT + st_base;
      mbar_wait(bar_empty16 + 8 * vs, ((cv / NV) & 1) ^ 1);
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        uint32_t m[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++) ldsm4t(vt + (4 * hf + k) * 2048, m[k][0], m[k][1], m[k][2], m[k][3]);
        if (hf == 1) { __syncwarp(); if (ln == 0) mbar_arrive(bar_emptyv + 8 * st); }
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tg = 4 * hf + k;
          const uint32_t r0 = __byte_perm(m[k][0], m[k][1], sel0), r1 = __byte_perm(m[k][0], m[k][1], sel1);
          const uint32_t r2 = __byte_perm(m[k][2], m[k][3], sel0), r3 = __byte_perm(m[k][2], m[k][3], sel1);
          stsm4(vb + ((tg ^ st_sw) << 4), r0, r1, r2, r3);
        }
      }
      fence_async_smem();
      __syncwarp();
      if (ln == 0) mbar_arrive(bar_full16 + 8 * vs);
'''
    + _SHARED_SOURCE_40
    + r'''  float o[36], o2[36];
  uint32_t p8[16];
#pragma unroll
  for (int i = 0; i < 16; i++) p8[i] = 0u;
  float mA = -INFINITY, mB = -INFINITY;
  float s[64];
  ;
  const int bar_me = 1 + h, bar_other = 2 - h;
  if (tid < 288) {
    const int ln_ = tid - 256, G = nsplit;
    const int nb = ln_ < batch ? seqlens[ln_] : 0;
    const int Tb = (nb + 127) >> 7;
    int incl = Tb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (ln_ >= d) incl += v;
    }
    const int Pb = incl - Tb;
    const int Ttot = __shfl_sync(0xffffffffu, incl, 31);
    const int Ge = min(G, Ttot);
    const int rho = (Ttot >= 8 * Ge) ? 5 : 0;
    const int U = Ttot + rho * (batch - 1);
    auto first_tile = [&](int c) -> int {
      if (c >= Ge) return Ttot;
      const int tau = Ge == 132 ? (int)(((unsigned)c * (unsigned)U + 131u) / 132u) : (int)(((unsigned)c * (unsigned)U + (unsigned)Ge - 1u) / (unsigned)Ge);
      int cand = Ttot;
      if (ln_ < batch && Tb > 0) {
        const int umin = Pb + rho * ln_, umax = Pb + Tb - 1 + rho * ln_;
        cand = tau <= umin ? Pb : (tau <= umax ? tau - rho * ln_ : Ttot);
      }
      return __reduce_min_sync(0xffffffffu, cand);
    };
    const int ns_ = segt[0];
    for (int k = 0; k < ns_; k++) {
      const int bq = segt[2 + k * 8];
      const int Pq = __shfl_sync(0xffffffffu, Pb, bq), Tq = __shfl_sync(0xffffffffu, Tb, bq);
      const int cf = (int)(((unsigned)(Pq + rho * bq) * (unsigned)Ge) / (unsigned)U);
      const int cl = (int)(((unsigned)(Pq + Tq - 1 + rho * bq) * (unsigned)Ge) / (unsigned)U);
      const int ncq = cl - cf + 1, rk = (int)blockIdx.x - cf;
      const int lo_f = first_tile(cf), hi_l = first_tile(cl + 1);
      const bool bf = lo_f < Pq, bl = hi_l > Pq + Tq;
      const int bwu = batch <= 20 ? 0 : 2;
      int W = 0, cw = 0, wr = 4;
      for (int r = 0; r < ncq; r++) {
        const int w = ((r == 0 && bf) || (r == ncq - 1 && bl)) ? bwu : 4;
        if (r == rk) { cw = W; wr = w; }
        W += w;
      }
      if (W == 0) { W = ncq; cw = rk; wr = 1; }
      if (ln_ == 0) {
        int *e = (int *)segt + 2 + k * 8;
        e[4] = rk; e[5] = ncq; e[6] = 128 * cw / W; e[7] = 128 * (cw + wr) / W;
      }
    }
    __syncwarp();
  }
  bar_sync(3, 256);
  if (h == 1) asm volatile("bar.arrive 1, 256;" ::: "memory");
  const int nseg = segt[0];
  int gb = 0;
  auto issue_pv = [&](const int i) {
    const uint32_t vb = v16 + ((gb + i) % NV) * VT_SLOT + h * 9216;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv8(PR ? o2 : o, p8[4 * kk], p8[4 * kk + 1], p8[4 * kk + 2], p8[4 * kk + 3], mkdesc(vb + kk * 32, 16, 1024));
'''
    + _SHARED_SOURCE_12
    + r'''    if (PR) fence_f(o2);
    fence_r(p8);
    wg_fence();
  };
  auto pass = [&]() { asm volatile("bar.arrive %0, 256;" ::"r"(bar_other) : "memory"); };
  auto settle = [&]() {
    wg_wait<0>();
    fence_f(s);
    fence_f(o);
    fence_r(p8);
    if (PR) {
      fence_f(o2);
#pragma unroll
      for (int i = 0; i < 36; i++) { o[i] += o2[i]; o2[i] = 0.f; }
    }
'''
    + _SHARED_SOURCE_1
    + r'''    for (int i = 0; i < 36; i++) { o[i] = 0.f; if (PR) o2[i] = 0.f; }
    mA = -INFINITY; mB = -INFINITY;
'''
    + _SHARED_SOURCE_47
    + r'''      softmax8<false>(s, p8, mA, mB, o, 0, 0);
      mid(i);
      if (final_seg) { if (i == ntiles - 8) ; if (i == ntiles - 4) ; }
    }
    for (int i = na; i < ntiles - 1; i++) {
      const int pos0 = (tb + i) * 128;
      mask_s(s, jr0 + seq - pos0 - 2 * (ln & 3), jr1 + seq - pos0 - 2 * (ln & 3)); softmax8<false>(s, p8, mA, mB, o, 0, 0);
      mid(i);
      if (final_seg) { if (i == ntiles - 8) ; if (i == ntiles - 4) ; }
    }
    {
      const int i = ntiles - 1, pos0 = (tb + i) * 128;
      mask_s(s, jr0 + seq - pos0 - 2 * (ln & 3), jr1 + seq - pos0 - 2 * (ln & 3)); softmax8<false>(s, p8, mA, mB, o, 0, 0);
      wait_v16(i);
      turn();
      issue_pv(i);
      wg_commit();
      if (!(h == 1 && final_seg)) pass();
      settle();
      release16(i);
    }
    gb += ntiles;
    ;
    const size_t pb = (size_t)(blockIdx.x + b) * 2 + h;
    float *po = wso + pb * 4096;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int col = 8 * jj + 2 * (ln & 3);
#ifdef BF16P
      *(uint32_t *)((__nv_bfloat16 *)po + rA * 64 + col) = pack_bf16(o[4 * jj], o[4 * jj + 1]);
      *(uint32_t *)((__nv_bfloat16 *)po + rB * 64 + col) = pack_bf16(o[4 * jj + 2], o[4 * jj + 3]);
#else
      *(float2 *)(po + rA * 64 + col) = make_float2(o[4 * jj], o[4 * jj + 1]);
      *(float2 *)(po + rB * 64 + col) = make_float2(o[4 * jj + 2], o[4 * jj + 3]);
#endif
    }
    if ((ln & 3) == 0) {
      wsl[pb * 64 + rA] = o[32];
      wsl[pb * 64 + rB] = o[34];
      wsm[pb * 64 + rA] = mA;
      wsm[pb * 64 + rB] = mB;
    }
    ;
    bar_sync(3, 256);
    ;
    if (tid == 256) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(cnt + b * 1) : "memory");
  }
  ;
'''
    + _SHARED_SOURCE_28
    + r'''      gv0 = *(const uint4 *)(g_qkv + (size_t)tok0 * (size_t)g_sqkv + 20 * 64 + head0 * 64 + (t & 7) * 8);
'''
    + _SHARED_SOURCE_32
    + r'''    ;
'''
    + _SHARED_SOURCE_34
    + r'''      const int cf=(int)blockIdx.x-segt[6+(s1?8:0)];
      const int kv = pair >> 6, row = pair & 63, d0 = (t & 7) * 8;
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = 0.f;
      float l = 0.f, Mx = -INFINITY;
      for (int sp0 = 0; sp0 < nc; sp0 += 10) {
        float lv[10], wv[10];
        float4 va[10], vb[10];
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const bool ok = valid && sp0 + u < nc;
          const size_t bs = (size_t)(cf + b + (ok ? sp0 + u : 0)) * 2 + kv;
          lv[u] = ok ? __ldcg(wsl + bs * 64 + row) : 0.f;
          wv[u] = ok ? __ldcg(wsm + bs * 64 + row) : -INFINITY;
#ifdef BF16P
          const uint4 q_ = ok ? __ldcg((const uint4 *)((const __nv_bfloat16 *)(wso + bs * 4096) + row * 64 + d0)) : make_uint4(0u, 0u, 0u, 0u);
          va[u] = make_float4(__uint_as_float(q_.x << 16), __uint_as_float(q_.x & 0xFFFF0000u), __uint_as_float(q_.y << 16), __uint_as_float(q_.y & 0xFFFF0000u));
          vb[u] = make_float4(__uint_as_float(q_.z << 16), __uint_as_float(q_.z & 0xFFFF0000u), __uint_as_float(q_.w << 16), __uint_as_float(q_.w & 0xFFFF0000u));
#else
'''
    + _SHARED_SOURCE_54
    + r'''#endif
        }
        {
          float M2 = Mx;
#pragma unroll
          for (int u = 0; u < 10; u++) M2 = fmaxf(M2, wv[u]);
          const float sc = (M2 == Mx) ? 1.f : ex2(Mx - M2);
          l *= sc;
#pragma unroll
          for (int i = 0; i < 8; i++) acc[i] *= sc;
          Mx = M2;
#pragma unroll
          for (int u = 0; u < 10; u++) wv[u] = ex2(wv[u] - Mx);
        }
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const float w_ = wv[u];
          l += w_ * lv[u];
          acc[0] += w_ * va[u].x; acc[1] += w_ * va[u].y; acc[2] += w_ * va[u].z; acc[3] += w_ * va[u].w;
          acc[4] += w_ * vb[u].x; acc[5] += w_ * vb[u].y; acc[6] += w_ * vb[u].z; acc[7] += w_ * vb[u].w;
        }
      }
      const float inv = __fdividef(vscale * 1.f, l);
      __nv_bfloat16 *dst = out + ((size_t)(b * 8 + (row >> 3)) * 16 + kv * 8 + (row & 7)) * 64 + d0;
      uint4 u;
      {
        const int tok = b * 8 + (row >> 3), head = kv * 8 + (row & 7);
        const uint4 gv = (j == (t >> 3)) ? gv0 : *(const uint4 *)(g_qkv + (size_t)tok * (size_t)g_sqkv + 20 * 64 + head * 64 + d0);
        u = epi_math(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], inv, gv, 0xFFu << (ln & ~7));
      }
      *(uint4 *)dst = u;
'''
    + _SHARED_SOURCE_58
    + r'''        g_kvflag[bb0] = 0;
      }
      if (prev1 == nc1 - 1) {
        cnt[bb1 * 1] = 0;
        cnt[(batch + bb1) * 1] = 0;
        g_kvflag[bb1] = 0;
      }
    }
    ;
    return;
  }
  for (int sg = 0; sg < nseg; sg++) {
    const int b = segt[2 + sg * 8], rank = segt[6 + sg * 8], nc = segt[7 + sg * 8];
    const int cf=(int)blockIdx.x-rank;
'''
    + _SHARED_SOURCE_44
    + r'''      gv0 = *(const uint4 *)(g_qkv + (size_t)tok0 * (size_t)g_sqkv + 20 * 64 + head0 * 64 + (t & 7) * 8);
'''
    + _SHARED_SOURCE_55
    + r'''    ;
'''
    + _SHARED_SOURCE_35
    + r'''      float l = 0.f, Mx = -INFINITY;
      for (int sp0 = 0; sp0 < nc; sp0 += 10) {
        float lv[10], wv[10];
        float4 va[10], vb[10];
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const bool ok = valid && sp0 + u < nc;
          const size_t bs = (size_t)(cf + b + (ok ? sp0 + u : 0)) * 2 + kv;
          lv[u] = ok ? __ldcg(wsl + bs * 64 + row) : 0.f;
          wv[u] = ok ? __ldcg(wsm + bs * 64 + row) : -INFINITY;
#ifdef BF16P
          const uint4 q_ = ok ? __ldcg((const uint4 *)((const __nv_bfloat16 *)(wso + bs * 4096) + row * 64 + d0)) : make_uint4(0u, 0u, 0u, 0u);
          va[u] = make_float4(__uint_as_float(q_.x << 16), __uint_as_float(q_.x & 0xFFFF0000u), __uint_as_float(q_.y << 16), __uint_as_float(q_.y & 0xFFFF0000u));
          vb[u] = make_float4(__uint_as_float(q_.z << 16), __uint_as_float(q_.z & 0xFFFF0000u), __uint_as_float(q_.w << 16), __uint_as_float(q_.w & 0xFFFF0000u));
#else
'''
    + _SHARED_SOURCE_54
    + r'''#endif
        }
        {
          float M2 = Mx;
#pragma unroll
          for (int u = 0; u < 10; u++) M2 = fmaxf(M2, wv[u]);
          const float sc = (M2 == Mx) ? 1.f : ex2(Mx - M2);
          l *= sc;
#pragma unroll
          for (int i = 0; i < 8; i++) acc[i] *= sc;
          Mx = M2;
#pragma unroll
          for (int u = 0; u < 10; u++) wv[u] = ex2(wv[u] - Mx);
        }
#pragma unroll
        for (int u = 0; u < 10; u++) {
          const float w_ = wv[u];
          l += w_ * lv[u];
          acc[0] += w_ * va[u].x; acc[1] += w_ * va[u].y; acc[2] += w_ * va[u].z; acc[3] += w_ * va[u].w;
          acc[4] += w_ * vb[u].x; acc[5] += w_ * vb[u].y; acc[6] += w_ * vb[u].z; acc[7] += w_ * vb[u].w;
        }
      }
      const float inv = __fdividef(vscale * 1.f, l);
      __nv_bfloat16 *dst = out + ((size_t)(b * 8 + (row >> 3)) * 16 + kv * 8 + (row & 7)) * 64 + d0;
      uint4 u;
      {
        const int tok = b * 8 + (row >> 3), head = kv * 8 + (row & 7);
        const uint4 gv = (pair == q0 + (t >> 3)) ? gv0 : *(const uint4 *)(g_qkv + (size_t)tok * (size_t)g_sqkv + 20 * 64 + head * 64 + d0);
        u = epi_math(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], inv, gv, 0xFFu << (ln & ~7));
      }
      *(uint4 *)dst = u;
    }
    bar_sync(3, 256);
    if (tid == 256) {
      const int prev = ptk2;
      if (prev == nc - 1) {
        cnt[b * 1] = 0;
        cnt[(batch + b) * 1] = 0;
        g_kvflag[b] = 0;
      }
    }
  }
  ;
}
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void vf_run(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso,
'''
    + _SHARED_SOURCE_49
    + r'''#define VFA_ATTR(L) cudaFuncSetAttribute(verify_full_fp8pv<false, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC); \
    cudaFuncSetAttribute(verify_full_fp8pv<true, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC);
    VFA_ATTR(0) VFA_ATTR(4) VFA_ATTR(6)
    init = true;
  }
  dim3 grid((unsigned)nsplit);
  const int pgs = (int)kc.size(1);
  auto kfn = batch > 20 ? (pgs == 16 ? verify_full_fp8pv<true, 4> : pgs == 64 ? verify_full_fp8pv<true, 6> : verify_full_fp8pv<true>)
                        : (pgs == 16 ? verify_full_fp8pv<false, 4> : pgs == 64 ? verify_full_fp8pv<false, 6> : verify_full_fp8pv<false>);
  kfn<<<grid, 512, SMEM_ALLOC, at::cuda::getCurrentCUDAStream()>>>(
'''
    + _SHARED_SOURCE_27)

_dnvfb__CPP_SRC = 'void vf_run(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t batch, int64_t nsplit, int64_t nslot, double c, double vscale, torch::Tensor qkv, int64_t sqkv, torch::Tensor loc);'

_dnvfb__VF_MOD = None

_dnvfb__VF_WS = {}

_dnvfb__LOG2E = 1.4426950408889634

def _dnvfb__vf_module():
  global _dnvfb__VF_MOD
  if _dnvfb__VF_MOD is None:
    from torch.utils.cpp_extension import load_inline
    _dnvfb__VF_MOD = _dn_load_inline('attn_ready_bf50db30ef79', cpp_sources=_dnvfb__CPP_SRC, cuda_sources=_dnvfb__CUDA_SRC, functions=['vf_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
  return _dnvfb__VF_MOD

def _dnvfb_covers_vfa(cfg, page_table_width):
  return cfg['q_len'] == 8 and cfg['window'] == 0 and (cfg['page_size'] == 1) and (cfg['num_q_heads'] == 16) and (cfg['num_kv_heads'] == 2) and (2 <= cfg['batch'] <= 32) and (not cfg['rope_theta']) and (cfg['kv_scale'] == 1.0) and (torch.cuda.get_device_capability() == (9, 0))

def _dnvfb_step_vfa(data):
  cfg = data['config']
  mod = _dnvfb__vf_module()
  batch, length = (cfg['batch'], cfg['q_len'])
  tokens = batch * length
  qkv = data['qkv'].view(tokens, -1)
  device = qkv.device
  nsplit = torch.cuda.get_device_properties(device).multi_processor_count
  nslot = nsplit
  key = (str(device), batch, nsplit)
  ws = _dnvfb__VF_WS.get(key)
  if ws is None:
    n = (nsplit + batch) * 2
    ws = _dnvfb__VF_WS[key] = (torch.empty(n * 4096, dtype=torch.float32, device=device), torch.empty(n * 64, dtype=torch.float32, device=device), torch.empty(n * 64, dtype=torch.float32, device=device), torch.zeros(2 * batch, dtype=torch.int32, device=device))
  out = torch.empty((tokens, cfg['num_q_heads'] * 64), dtype=torch.bfloat16, device=device)
  c = cfg['sm_scale'] * cfg['qk_scale_factor'] * _dnvfb__LOG2E * cfg['kv_scale']
  mod.vf_run(data['k_cache'], data['v_cache'], data['page_table'], data['cache_seqlens'], out, ws[0], ws[1], ws[2], ws[3], batch, nsplit, nslot, c, cfg['kv_scale'], qkv, qkv.stride(0), data['cache_loc'])
  return out.view(batch, length, cfg['num_q_heads'] * 64)

ROUTES[('v', 16, 's')] = (_dnvsb_step_vsc, lambda cfg, data: _dnvsb_covers_vsc(cfg, data['page_table'].shape[1]))
ROUTES[('d', 1, 'f')] = (_dndfone_step, lambda cfg, data: _dndfone_covers(cfg, data['page_table'].shape[1]))
ROUTES[('v', 16, 'f')] = (_dnvfb_step_vfa, lambda cfg, data: _dnvfb_covers_vfa(cfg, data['page_table'].shape[1]))
ROUTES[('v', 32, 'f')] = (_dnvfb_step_vfa, lambda cfg, data: _dnvfb_covers_vfa(cfg, data['page_table'].shape[1]))


_dnvsc__EDITS = (
  (r'''constexpr int QKV_STRIDE = 2304, NV = 3, STG_STRIDE = 36;
''',
   r'''constexpr int QKV_STRIDE = 2304, NV = 2, STG_STRIDE = 36;
'''),
  (r'''__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bulk64(uint32_t d, const void* s, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];" ::"r"(d), "l"(s), "r"(mb) : "memory");
}
''',
   r''''''),
  (r'''}
__device__ __forceinline__ void sta2u(uint32_t a, uint32_t x, uint32_t y, uint32_t mb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(a), "r"(x), "r"(y), "r"(mb) : "memory");
''',
   r''''''),
  (r'''__device__ __forceinline__ float ex2p(float x) { return ex2(x); }
''',
   r''''''),
  (r'''__global__ void __cluster_dims__(CLS, 1, 1) __launch_bounds__(512, 1) verify_sliding_true_values_narrow(const Args a) {
''',
   r'''__global__ void __cluster_dims__(CLS, 1, 1) __launch_bounds__(512, 1) verify_sliding_true_values_wide(const Args a) {
'''),
  (r'''  const float invf_e = __ldg(a.inv_freq + lane);
''',
   r''''''),
  (r'''  constexpr bool RPO = (CLS == 3);
  if (RPO) {
  if (tid >= 128 && tid < 384) {
    const int tt = tid - 128;
    const float invf = invf_e;
    double dd = (double)((float)(seq + (tt >> 5)) * invf);
    dd -= rint(dd * 0.15915494309189535) * 6.283185307179586;
    float sn, co; sincosf((float)dd, &sn, &co);
    cs[(tt >> 5) * 32 + lane] = make_float2(co, sn);
  }
  if (tid >= 128) bar_sync(5, 384);
  } else {
''',
   r''''''),
  (r'''  __syncthreads();
  }
''',
   r'''  __syncthreads();
'''),
  (r'''        if (((0 >> k) & 1) && zn) {
          const uint32_t iv = lds32(sidx + k * 512 + wtid * 4);
          mbar_expect(bar_fullV + 8 * k, 64);
          bulk64(vd + wtid * 64, a.vc + (size_t)iv * 128 + h * 64, bar_fullV + 8 * k, pol);
        } else {
''',
   r''''''),
  (r'''        cpa_arrive(bar_fullV + 8 * k);
        }
''',
   r'''        cpa_arrive(bar_fullV + 8 * k);
'''),
  (r'''      const bool vbulk = ((0 >> cv) & 1) && !(INTER && (cv * CLS + r) * 128 > 2046);
''',
   r''''''),
  (r'''        const int j0 = 2 * (vbulk ? (cc ^ ((rw >> 1) & 3)) : cc);
''',
   r'''        const int j0 = 2 * cc;
'''),
  (r'''      const float sc = (rr ? scB : scA) * 1.f;
''',
   r'''      const float sc = rr ? scB : scA;
'''),
  (r'''    if (s0 < lo || s0 + 127 > 2046) softmax_tile<true, false>(s, p2, c, (jA > smin ? jA : smin) - s0, (jB > smin ? jB : smin) - s0, 2046 - s0, tg);
    else softmax_tile<false, false>(s, p2, c, 0, 0, 0, tg);
''',
   r'''    if (s0 < lo || s0 + 127 > 2046) softmax_tile<true>(s, p2, c, (jA > smin ? jA : smin) - s0, (jB > smin ? jB : smin) - s0, 2046 - s0, tg);
    else softmax_tile<false>(s, p2, c, 0, 0, 0, tg);
'''),
  (r'''      const float cq = c;
      const uint32_t pa0 = bounded_exp_pack(2*tg <= jA ? cn[0]*cq : -INFINITY, 2*tg+1 <= jA ? cn[1]*cq : -INFINITY);
      const uint32_t pa1 = bounded_exp_pack(2*tg <= jB ? cn[2]*cq : -INFINITY, 2*tg+1 <= jB ? cn[3]*cq : -INFINITY);
''',
   r'''      const uint32_t pa0 = bounded_exp_pack(2*tg <= jA ? cn[0]*c : -INFINITY, 2*tg+1 <= jA ? cn[1]*c : -INFINITY);
      const uint32_t pa1 = bounded_exp_pack(2*tg <= jB ? cn[2]*c : -INFINITY, 2*tg+1 <= jB ? cn[3]*c : -INFINITY);
'''),
  (r'''  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<TPC, CLS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  vsc::verify_sliding_true_values_narrow<TPC, CLS><<<B * 2 * CLS, 512, SM, s>>>(a);
''',
   r'''  cudaFuncSetAttribute(vsc::verify_sliding_true_values_wide<TPC, CLS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  vsc::verify_sliding_true_values_wide<TPC, CLS><<<B * 2 * CLS, 512, SM, s>>>(a);
'''),
  (r'''  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<8, 2>());
  cudaFuncSetAttribute(vsc::verify_sliding_true_values_narrow<6, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<6, 3>());
''',
   r'''  cudaFuncSetAttribute(vsc::verify_sliding_true_values_wide<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<8, 2>());
  cudaFuncSetAttribute(vsc::verify_sliding_true_values_wide<6, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_l<6, 3>());
'''),
)


def _dnvsc__source():
  s = _dnvsb__SRC
  for old, new in _dnvsc__EDITS:
    assert s.count(old) == 1
    s = s.replace(old, new)
  return s


_dnvsc__SRC = _dnvsc__source()

_dnvsc__CPP = _dnvsb__CPP

_dnvsc__mod = None

_dnvsc__inv = {}

_dnvsc__dummy = {}

def _dnvsc_covers_vsc(cfg, page_table_width=0):
  return cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and (cfg['head_dim'] == 64) and (cfg['page_size'] == 1) and (cfg['kv_scale'] == 1.0) and (cfg['window'] == 2048) and (cfg['q_len'] == 8) and (23 <= cfg['batch'] <= 128) and (torch.cuda.get_device_capability() == (9, 0))

def _dnvsc_build():
  global _dnvsc__mod
  if _dnvsc__mod is None:
    _dnvsc__mod = _dn_load_inline('attn_ready_67fc2e276176', cpp_sources=_dnvsc__CPP, cuda_sources=_dnvsc__SRC, functions=['step_vsc', 'init_attrs_vsc'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
    _dnvsc__mod.init_attrs_vsc()
  return _dnvsc__mod

def _dnvsc__args(dev):
  if dev not in _dnvsc__dummy:
    _dnvsc__dummy[dev] = (torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.float32, device=dev), torch.zeros(8, dtype=torch.int32, device=dev), torch.zeros(8, dtype=torch.int64, device=dev))
  return _dnvsc__dummy[dev]

def _dnvsc_step_vsc(data):
  cfg = data['config']
  batch = cfg['batch']
  dev = data['qkv'].device
  mod = _dnvsc_build()
  key = (cfg['rope_theta'], dev)
  if key not in _dnvsc__inv:
    _dnvsc__inv[key] = 1.0 / cfg['rope_theta'] ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64)
  wso, wsl, cnt, stamps = _dnvsc__args(dev)
  out = torch.empty((batch, 8, 1024), dtype=torch.bfloat16, device=dev)
  mod.step_vsc(data['qkv'].view(batch * 8, -1), data['seq_lens'], data['page_table'], data['cache_loc'], data['k_cache'], data['v_cache'], _dnvsc__inv[key], out, wso, wsl, cnt, stamps, cfg['qk_scale_factor'])
  return out


ROUTES[('v', 32, 's')] = (_dnvsc_step_vsc, lambda cfg, data: _dnvsc_covers_vsc(cfg, data['page_table'].shape[1]))


def _route(cfg, data):
  """The fused attention step for this shape, or None for the generic path (prologue, FA3, epilogue)."""
  if cfg['page_size'] in (16, 64) and _dndfone_covers(dict(cfg, page_size=1), data['page_table'].shape[1] * cfg['page_size']):
    return _dndfone_step
  if cfg['page_size'] in (16, 64) and data['page_table'].shape[1] * cfg['page_size'] <= 81920 and _vfs_covers(dict(cfg, page_size=1), data['page_table'].shape[1] * cfg['page_size']):
    return _vfs_step
  if cfg['page_size'] in (16, 64) and _SV.covers(dict(cfg, page_size=1)):
    return _SV.step
  if cfg['page_size'] in (2, 4, 8, 16, 32, 64, 128) and _SD.covers(dict(cfg, page_size=1)):
    return _SD.step
  if cfg['page_size'] in (16, 64) and _dnvfb_covers_vfa(dict(cfg, page_size=1), data['page_table'].shape[1]):
    return _dnvfb_step_vfa
  if cfg['page_size'] in (16, 64):
    for m in (_DC, _D32):
      if m.covers(dict(cfg, page_size=1)):
        return m.step
  if cfg['page_size'] != 1 or cfg['num_q_heads'] != 16 or cfg['num_kv_heads'] != 2 or (cfg['kv_scale'] != 1.0):
    return None
  b = cfg['batch']
  if cfg['q_len'] == 1 and 128 < b <= 512:
    probe = dict(cfg, batch=-(-b // ((b + 127) // 128)))
    if (_D32.covers(probe) if cfg['window'] else _dfw_covers_dfw(probe, data['page_table'].shape[1])):
      return _decode_chunked
  key = ('v' if cfg['q_len'] == 8 else 'd' if cfg['q_len'] == 1 else None, b if b == 1 else 16 if b <= 22 else 32, 's' if cfg['window'] else 'f')
  if key == ('v', 32, 'f') and 32 < b <= 64:
    return _vfa_two
  if key == ('d', 16, 's') and b <= 3:
    return ROUTES['d', 1, 's'][0]
  entry = ROUTES.get(key)
  if entry is None:
    return None
  step, covers = entry
  if covers(cfg, data):
    return step
  if key == ('d', 1, 'f') and _dfw_covers_dfw(cfg, data['page_table'].shape[1]):
    return _dfw_step_dfw
  if key == ('v', 1, 'f') and _VFB.covers(dict(cfg, batch=2)):
    return _VFB.step
  return None


def _decode_chunked(data):
  cfg = data['config']
  b = cfg['batch']
  chunks = (b + 127) // 128
  out = []
  for i in range(chunks):
    lo, hi = (i * b // chunks, (i + 1) * b // chunks)
    part = dict(data, config=dict(cfg, batch=hi - lo, tokens=hi - lo))
    for name in ('page_table', 'cache_seqlens', 'seq_lens', 'positions', 'cache_loc'):
      part[name] = data[name][lo:hi]
    part['qkv'] = data['qkv'].view(b, -1)[lo:hi]
    step = _route(part['config'], part)
    assert step is not None and step is not _decode_chunked
    out.append(step(part))
  return torch.cat(out, 0)


def _vfa_two(data):
  cfg = data['config']
  b, q = (cfg['batch'], cfg['q_len'])
  out = []
  chunks = (b + 31) // 32
  for i in range(chunks):
    lo, hi = (i * b // chunks, (i + 1) * b // chunks)
    part = dict(data, config=dict(cfg, batch=hi - lo), page_table=data['page_table'][lo:hi], cache_seqlens=data['cache_seqlens'][lo:hi], qkv=data['qkv'].view(b * q, -1)[lo * q:hi * q], cache_loc=data['cache_loc'][lo * q:hi * q])
    out.append(_VFB.step(part))
  return torch.cat(out, 0)


def _long_kernel_fn(data):
  cfg = data['config']
  step = _route(cfg, data)
  if step is not None:
    return step(data)
  batch, length = (cfg['batch'], cfg['q_len'])
  hq, hkv = (cfg['num_q_heads'], cfg['num_kv_heads'])
  tokens = batch * length
  qkv = data['qkv'].view(tokens, -1)
  device = qkv.device
  rope = bool(cfg['rope_theta'])
  inv_freq = _inv_freq(cfg['rope_theta'], device) if rope else qkv
  q8 = torch.empty((tokens, hq * 64), dtype=FP8, device=device)
  _prologue[tokens,](qkv, data['positions'], inv_freq, data['cache_loc'], data['k_cache'].view(-1), data['v_cache'].view(-1), data['k_scale'], data['v_scale'], q8, qkv.stride(0), HQ=hq, HKV=hkv, ROPE=rope, SCALED=cfg['kv_scale'] != 1.0, num_warps=4 if hq > 16 else 2)
  a = _attend_fa3(data, q8, cfg, tokens)
  out = torch.empty((tokens, hq * 64), dtype=torch.bfloat16, device=device)
  _epilogue[tokens,](a, qkv, out, a.stride(0), qkv.stride(0), HQ=hq, HKV=hkv, num_warps=4 if hq > 16 else 2, launch_pdl=True)
  return out.view(batch, length, hq * 64)


@triton.jit
def _short_attention(q8, kc, vc, pt, seqs, qkv, out, PTW: tl.constexpr, SQKV: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, QLEN: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, SCALE: tl.constexpr, KV_SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
  group = tl.program_id(1)
  batch = group // HKV
  kh = group % HKV
  G: tl.constexpr = HQ // HKV
  r = tl.program_id(0) * BM + tl.arange(0, BM)
  j = r // G
  h = kh * G + r % G
  valid = j < QLEN
  d = tl.arange(0, 64)
  q = tl.load(q8 + ((batch * QLEN + j[:, None]) * HQ + h[:, None]) * 64 + d[None, :], valid[:, None], 0.0).to(tl.float16)
  end = tl.load(seqs + batch)
  pos = end - QLEN + j
  lo = tl.maximum(0, end - QLEN - WINDOW + 1) if WINDOW else 0
  lo = lo // BN * BN
  m = tl.full((BM,), -float('inf'), tl.float32)
  l = tl.zeros((BM,), tl.float32)
  acc = tl.zeros((BM, 64), tl.float32)
  for start in range(lo, end, BN):
    n = start + tl.arange(0, BN)
    page = tl.load(pt + batch * PTW + n // PAGE, n < end, 0)
    rows = page * PAGE + n % PAGE
    k = tl.load(kc + (rows[None, :] * HKV + kh) * 64 + d[:, None], n[None, :] < end, 0.0).to(tl.float16)
    v = tl.load(vc + (rows[:, None] * HKV + kh) * 64 + d[None, :], n[:, None] < end, 0.0).to(tl.float16)
    scores = tl.dot(q, k) * (SCALE * KV_SCALE * 1.4426950408889634)
    mask = valid[:, None] & (n[None, :] < end) & (n[None, :] <= pos[:, None])
    if WINDOW:
      mask = mask & (n[None, :] > pos[:, None] - WINDOW)
    scores = tl.where(mask, scores, -float('inf'))
    new_m = tl.maximum(m, tl.max(scores, 1))
    new_m = tl.where(valid, new_m, 0.0)
    alpha = tl.exp2(m - new_m)
    prob = tl.exp2(scores - new_m[:, None])
    l = l * alpha + tl.sum(prob, 1)
    acc = acc * alpha[:, None] + tl.dot(prob.to(tl.float16), v)
    m = new_m
  x = acc * (KV_SCALE / l)[:, None]
  inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 64.0) + 1e-05)
  gate = tl.load(qkv + (batch * QLEN + j[:, None]) * SQKV + (HQ + 2 * HKV) * 64 + h[:, None] * 64 + d[None, :], valid[:, None], 0).to(tl.float32)
  y = x * inv[:, None] / (1.0 + tl.exp(-gate))
  tl.store(out + ((batch * QLEN + j[:, None]) * HQ + h[:, None]) * 64 + d[None, :], y, valid[:, None])


def _short_covers(data):
  cfg = data['config']
  q, b = (cfg['q_len'], cfg['batch'])
  if not (1 <= q <= 16 and cfg['head_dim'] == 64 and (cfg['num_q_heads'] // cfg['num_kv_heads'] == 8) and (cfg['page_size'] in (1, 64)) and (cfg['kv_scale'] > 0)):
    return False
  capacity = data['page_table'].shape[1] * cfg['page_size']
  short = capacity <= 1024
  route = _route(cfg, data)
  if route is None:
    return short
  return short and (not cfg['window'] and (q == 8 and (b == 1 or capacity <= 128)) or (cfg['window'] and q == 8 and (b >= 8)))


def _short_step(data):
  cfg = data['config']
  b, q, hq, hkv = (cfg['batch'], cfg['q_len'], cfg['num_q_heads'], cfg['num_kv_heads'])
  tokens = b * q
  qkv = data['qkv'].view(tokens, -1)
  inv = _inv_freq(cfg['rope_theta'], qkv.device) if cfg['rope_theta'] else qkv
  q8 = torch.empty((tokens, hq * 64), dtype=FP8, device=qkv.device)
  _prologue[tokens,](qkv, data['positions'], inv, data['cache_loc'], data['k_cache'].view(-1), data['v_cache'].view(-1), data['k_scale'], data['v_scale'], q8, qkv.stride(0), HQ=hq, HKV=hkv, ROPE=bool(cfg['rope_theta']), SCALED=cfg['kv_scale'] != 1.0, num_warps=4 if hq > 16 else 2)
  out = torch.empty((b, q, hq * 64), dtype=torch.bfloat16, device=qkv.device)
  bm = 16 if q <= 2 else 32
  _short_attention[triton.cdiv(q * (hq // hkv), bm), b * hkv](q8, data['k_cache'], data['v_cache'], data['page_table'], data['cache_seqlens'], qkv, out, data['page_table'].shape[1], qkv.stride(0), hq, hkv, q, cfg['page_size'], cfg['window'], cfg['sm_scale'] * cfg['qk_scale_factor'], cfg['kv_scale'], bm, 64 if data['page_table'].shape[1] * cfg['page_size'] <= 128 else 256, num_warps=4)
  return out


def attn_kernel_fn(data):
  if _short_covers(data):
    return _short_step(data)
  return _long_kernel_fn(data)


# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions Copyright vjeux, chenwainuo, alygg77, Nathen Fernandes, and Matsvei.
# The assembled layer retains their full attribution and license notices.
"""Dense projections with lossless weight packs and one native extension."""
import ctypes as C
import ctypes as _CtxC
import threading
import threading as _CtxThreading
import time
import math
import statistics
import torch.nn.functional as F
from functools import lru_cache
from torch.utils.cpp_extension import load_inline as _projection_load_inline

_PROJECTION_CPP = r'''#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/Exceptions.h>
namespace torch { using namespace at; }
namespace projectionspdl { namespace rq {
int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);
void rqtab(torch::Tensor);

} }
namespace projectionspdl { namespace sk2 {

void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);

} }
namespace projectionspdl { namespace gemv {
void run(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void cg_call(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);
void cg_comb(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);

} }
namespace projectionspdl { namespace pooler8 {

int cps32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);

} }
namespace projectionspdl { namespace dense_stream {

int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);

} }
namespace projectionspdl { namespace output128 {
int p0_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);

} }
namespace projectionspdl { namespace output256 {
int rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);

} }

namespace projectionspdl { void set_window_prefetch(at::Tensor seq, at::Tensor pt, at::Tensor kc, at::Tensor vc); void clear_window_prefetch(); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("set_window_prefetch", &projectionspdl::set_window_prefetch);
  m.def("clear_window_prefetch", &projectionspdl::clear_window_prefetch);
  m.def("rqrun", &projectionspdl::rq::rqrun);
  m.def("rqtab", &projectionspdl::rq::rqtab);
  m.def("sk2", &projectionspdl::sk2::sk2);
  m.def("run", &projectionspdl::gemv::run);
  m.def("cg_call", &projectionspdl::gemv::cg_call);
  m.def("cg_comb", &projectionspdl::gemv::cg_comb);
  m.def("cps32_launch", &projectionspdl::pooler8::cps32_launch);
  m.def("dd_cap2_b_cpssm_launch", &projectionspdl::dense_stream::dd_cap2_b_cpssm_launch);
  m.def("p0_ol_launch", &projectionspdl::output128::p0_ol_launch);
  m.def("rl_launch", &projectionspdl::output256::rl_launch);
}
'''
_PROJECTION_CUDA = (r'''#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace torch { using namespace at; constexpr auto kInt32=at::kInt; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
#include <cstring>
#include <cuda_runtime.h>
#include <algorithm>
#include <cooperative_groups.h>
#include <pybind11/pybind11.h>
namespace projectionspdl { namespace rq {
struct QkvPlanes { static constexpr bool zero_output=false, partial_planes=true, early_loads=true, merged_barriers=true, relaxed_barriers=false, prefetch_escape=false, stamp=false; };
struct WideProjection { static constexpr bool zero_output=true, partial_planes=false, early_loads=false, merged_barriers=false, relaxed_barriers=true, prefetch_escape=true, stamp=false; };
struct QkvPlanesStamped : QkvPlanes { static constexpr bool stamp=true; };
enum class RqVariant { Qkv128, Qkv32, Wide128, Qkv128Stamped, Qkv32Stamped, Cursor128=3000 };
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;
  const uint32_t* esc;
  const uint32_t* esc2;
  int ecap;
  __nv_bfloat16* out;
  int* cnt;
  unsigned long long* prof;
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
  int usetb;
  uint8_t tb0[264], tb1[264];
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);
  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);
  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);
  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);
  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);
  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);
  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);
  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);
}
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int it = 0; it < 2; it++) {
    if (nxs == (uint32_t)seq) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
      const bool me = lane == (int)((nx >> 12) & 31);
#pragma unroll
      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;
      ++ei;
      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
      nx = __shfl_sync(0xffffffffu, ec, ei & 31);
      nxs = nx >> 17;
    }
  }
}
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }
    nx = nxn;
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
      "setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
      "setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
      "setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
      "setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
      "setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
      "setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
      "setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
      "setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
      "setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
      "setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
      "setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
      "setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
      "setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
      "setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
      "setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(r), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
template <> __device__ __forceinline__ void rq_wgmma<16>(float (&D)[8], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<32>(float (&D)[16], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<128>(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
'''
    + _SHARED_SOURCE_13
    + r'''    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<64>(float (&D)[32], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<160>(float (&D)[80], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\nwgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71]), "+f"(D[72]), "+f"(D[73]), "+f"(D[74]), "+f"(D[75]), "+f"(D[76]), "+f"(D[77]), "+f"(D[78]), "+f"(D[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<256>(float (&D)[128], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71]), "+f"(D[72]), "+f"(D[73]), "+f"(D[74]), "+f"(D[75]), "+f"(D[76]), "+f"(D[77]), "+f"(D[78]), "+f"(D[79]), "+f"(D[80]), "+f"(D[81]), "+f"(D[82]), "+f"(D[83]), "+f"(D[84]), "+f"(D[85]), "+f"(D[86]), "+f"(D[87]), "+f"(D[88]), "+f"(D[89]), "+f"(D[90]), "+f"(D[91]), "+f"(D[92]), "+f"(D[93]), "+f"(D[94]), "+f"(D[95]), "+f"(D[96]), "+f"(D[97]), "+f"(D[98]), "+f"(D[99]), "+f"(D[100]), "+f"(D[101]), "+f"(D[102]), "+f"(D[103]), "+f"(D[104]), "+f"(D[105]), "+f"(D[106]), "+f"(D[107]), "+f"(D[108]), "+f"(D[109]), "+f"(D[110]), "+f"(D[111]), "+f"(D[112]), "+f"(D[113]), "+f"(D[114]), "+f"(D[115]), "+f"(D[116]), "+f"(D[117]), "+f"(D[118]), "+f"(D[119]), "+f"(D[120]), "+f"(D[121]), "+f"(D[122]), "+f"(D[123]), "+f"(D[124]), "+f"(D[125]), "+f"(D[126]), "+f"(D[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgss<128>(float (&D)[64], uint64_t da, uint64_t db, int scd) {
'''
    + _SHARED_SOURCE_6
    + r'''template <> __device__ __forceinline__ void rq_wgss<256>(float (&D)[128], uint64_t da, uint64_t db, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71]), "+f"(D[72]), "+f"(D[73]), "+f"(D[74]), "+f"(D[75]), "+f"(D[76]), "+f"(D[77]), "+f"(D[78]), "+f"(D[79]), "+f"(D[80]), "+f"(D[81]), "+f"(D[82]), "+f"(D[83]), "+f"(D[84]), "+f"(D[85]), "+f"(D[86]), "+f"(D[87]), "+f"(D[88]), "+f"(D[89]), "+f"(D[90]), "+f"(D[91]), "+f"(D[92]), "+f"(D[93]), "+f"(D[94]), "+f"(D[95]), "+f"(D[96]), "+f"(D[97]), "+f"(D[98]), "+f"(D[99]), "+f"(D[100]), "+f"(D[101]), "+f"(D[102]), "+f"(D[103]), "+f"(D[104]), "+f"(D[105]), "+f"(D[106]), "+f"(D[107]), "+f"(D[108]), "+f"(D[109]), "+f"(D[110]), "+f"(D[111]), "+f"(D[112]), "+f"(D[113]), "+f"(D[114]), "+f"(D[115]), "+f"(D[116]), "+f"(D[117]), "+f"(D[118]), "+f"(D[119]), "+f"(D[120]), "+f"(D[121]), "+f"(D[122]), "+f"(D[123]), "+f"(D[124]), "+f"(D[125]), "+f"(D[126]), "+f"(D[127])
    : "l"(da), "l"(db), "r"(scd));
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, typename Options, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (false) ? 6144 : 12288, ND = NT / 2;
  static constexpr int XBS = MS * XB, WBS = MS * WB;
  static constexpr int PTW = 68;
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((false) ? ST * 8 * PTW * 4 : 0);
};
template <int NT, int ST, int GS, int PRB, int WM, int INS, typename Options, int MS>
__global__ void __launch_bounds__((false) ? 256 : 384, false ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  if constexpr (Options::partial_planes) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using C = RqC<NT, ST, GS, PRB, WM, INS, Options, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = (true), ZI = (Options::zero_output) && PRB == 0;
  constexpr bool MRG = (Options::merged_barriers) != 0;
  constexpr bool RLAX = (Options::relaxed_barriers) != 0;
  constexpr bool NOE = (false) != 0;
  constexpr bool FX2 = (false) != 0;
  constexpr bool WK = (false) != 0;
  constexpr bool DILP = (false) != 0;
  constexpr bool WPF = (Options::prefetch_escape) != 0;
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");
  constexpr bool RES = PRB == 8 || PRB == 10;
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
  constexpr bool WON = PRB != 7 && !RES;
  constexpr bool SELF = PRB == 5 || PRB == 6;
  constexpr bool HALF = (false) != 0;
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  constexpr bool H2 = (false) != 0, F2 = (false) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);
  constexpr bool EARLY = (Options::early_loads) != 0 && PRB == 0;
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;
  const int s0 = p.usetb ? (int)p.tb0[blockIdx.y * gridDim.x + blockIdx.x] : (int)((long long)ks * p.KC / KS), KCS = p.usetb ? (int)p.tb1[blockIdx.y * gridDim.x + blockIdx.x] : (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gtb0 = (Options::stamp) ? rq_gt() : 0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (true) != 0, NOESC = (false) != 0, VOTE = (false) != 0,
                 VASM = (true) != 0;
  constexpr bool CURP = (true) != 0;
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  constexpr bool ESPLIT = (false) != 0, EFENCE = (false) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW)
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (ESPLIT && EARLY) {
    if (warp == PW && lane == 0) {
      for (int i = 0; i < ST; i++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
      }
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\n" ::: "memory");
    if (warp == PW && lane == 0) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
      }
    }
    if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t px = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  } else if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < MS * ST && s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
        rq_expect(full + 8 * slot, n * WB);
        rq_expect(full + 8 * slot, n * XB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
      }
    }
  }
  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t ec0 = 0xffffffffu;
  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);
  auto walk = [&]() {
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {
        uint32_t q0 = tb[1], q1 = tb[2];
        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }
        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }
        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;
      }
      while (lane < 8 && (ec >> 17) == (uint32_t)s) {
        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;
        ++ei;
        ec = __ldg(myel + ei);
      }
      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }
      __syncwarp();
      if (lane == 0) rq_arrive(full + 8 * slot);
      if (++slot == ST) { slot = 0; r++; }
    }
  };
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * WB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= PW + 2) {
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
  auto ldr = [&](int G) {
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : (s / MS) % ST;
        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WBS + (s % MS) * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES && !MRG) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
          if (RLAX) rq_arrive_r(b); else rq_arrive(b);
        }
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          if constexpr (CURP) {
            uint32_t H[8];
            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
            rq_fixp8(H, GS * G + j, E4, hs);
            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
          } else {
          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;
          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;
          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          if (WK) {
            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }
          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);
          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          }
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (false) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    constexpr bool EH = (false) != 0, EP = false;
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (Options::partial_planes) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(false)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (Options::partial_planes) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(ks * p.m), "r"(slab) : "memory");
      else if (!(false)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if constexpr ((Options::stamp) != 0) { if (g == 0 && w == 0 && lane == 0) { p.prof[cta * 32 + 11] = gtb0; p.prof[cta * 32 + 14] = rq_gt(); } }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}
__device__ __forceinline__ void rq_arrive_p(uint32_t c, uint32_t b) { asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %0, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%1];\n}\n" :: "r"(c), "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_rp(uint32_t c, uint32_t b) { asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %0, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%1];\n}\n" :: "r"(c), "r"(b) : "memory"); }
template <int NT, int ST, int EN, int XStages, bool ReleaseW, bool ReleaseX, int INS, bool PDLW = false>
__global__ void __launch_bounds__(384, 1) ry(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int XB = NT * 128, WB = 12288, ND = NT / 2, NW = 8, PW = 8, CW = 128;
  constexpr bool EARLY = EN > 0;
  constexpr bool DYN = false != 0;
  constexpr int STW = ST, STX = XStages;
  constexpr int NXA = false ? NW / 4 : NW, NWA = false ? NW / 4 : NW;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, bars = wring + STW * WB;
  const uint32_t full = bars, wempty = bars + 8 * STX, xempty = wempty + 8 * STW, x0full = xempty + 8 * STX, zflag = x0full + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < NW) E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  const uint8_t* const wsrc = p.W + ((size_t)nb * p.KC + s0) * 12288;
  const int rot = false ? (int)((long long)nb * KCS / p.NB) : false ? (nb & 1) * KCS / 2 : 0;
  auto vs = [&](int s) { const int v = s + rot; return v >= KCS ? v - KCS : v; };
  if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < STX; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NXA));
    }
    for (int i = 0; i < STW; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NWA));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(x0full), "r"(1));
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (EARLY) {
      uint64_t pw = 0, px = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      if constexpr (PDLW) {
        for (int s = 0; s < EN && s < KCS; s++) {
          rq_expect(full + 8 * s, WB);
          rq_bulkh(wring + s * WB, wsrc + (size_t)vs(s) * 12288, WB, full + 8 * s, pw);
          if (!DYN && s == STX - 1) break;
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
      for (int s = 0; s < EN && s < KCS; s++) {
        if (!PDLW) {
          rq_expect(full + 8 * s, WB);
          rq_bulkh(wring + s * WB, wsrc + (size_t)vs(s) * 12288, WB, full + 8 * s, pw);
        }
        if (!DYN && s == STX - 1) break;
        const uint32_t bx = DYN ? full + 8 * s : s == 0 ? x0full : full + 8 * ((s + 1) % STX);
        if (DYN) rq_expect(bx, XB);
        else if (s == 0) { rq_expect(x0full, XB); rq_expect(full + 8, 0); rq_expect(full, 0); }
        else rq_expect(bx, XB);
        rq_tileh(xring + s * XB, &tx, (s0 + vs(s)) * 64, 0, bx, px);
      }
    }
  }
  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0) {
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      for (int s = EN; s < KCS; s++) {
        const int slot = s % STW; const uint32_t bw_ = full + 8 * (s % STX);
        if (s >= STW) rq_wait(wempty + 8 * slot, ((s / STW) & 1) ^ 1);
        const bool sk_ = false && s >= STW;
        rq_expect(bw_, sk_ ? 0 : WB);
        if (!sk_) rq_bulkh(wring + slot * WB, wsrc + (size_t)vs(s) * 12288, WB, bw_, pol);
      }
      if constexpr (!DYN) { const int slot = KCS % STW; if (KCS >= STW) rq_wait(wempty + 8 * slot, ((KCS / STW) & 1) ^ 1); rq_expect(full + 8 * (KCS % STX), 0); }
      if (INS) p.prof[cta * 32 + 15] = rq_gt();
    } else if (warp == PW + 1 && lane == 0) {
      if constexpr (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      for (int s = DYN ? EN : (EN < STX - 1 ? EN : STX - 1); s < KCS; s++) {
        const int slot = s % STX;
        if (s >= STX) rq_wait(xempty + 8 * slot, ((s / STX) & 1) ^ 1);
        if (!DYN && s == STX - 1) rq_wait(full, 0);
        const bool sk_ = false && s >= STX;
        const uint32_t bx = DYN ? full + 8 * slot : s == 0 ? x0full : full + 8 * ((s + 1) % STX);
        if (DYN) rq_expect(bx, sk_ ? 0 : XB);
        else if (s == 0) { rq_expect(x0full, XB); rq_expect(full + 8, 0); rq_expect(full, 0); }
        else rq_expect(bx, sk_ ? 0 : XB);
        if (!sk_) rq_tileh(xring + slot * XB, &tx, (s0 + vs(s)) * 64, 0, bx, pol);
      }
    } else if (warp >= PW + 2) {
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q0 = make_uint4(0, 0, 0, 0), Q1 = Q0, Q2 = Q0;
  const unsigned long long gtl0 = INS ? rq_gt() : 0, tq0 = INS ? clock64() : 0;
  unsigned long long gtw0 = 0;
  const uint32_t arq = (lane == 0) ? 1u : 0u, arw = (lane == 0 && (!false || w == 0)) ? 1u : 0u, arx = (lane == 0 && (!false || w == 0)) ? 1u : 0u;
  auto wrel = [&](int s) {
    if constexpr (true != 0) rq_arrive_p(arw, wempty + 8 * (s % STW));
    else { __syncwarp(); if (lane == 0) rq_arrive(wempty + 8 * (s % STW)); }
  };
  auto ldr = [&](int s) {
    rq_wait(full + 8 * (s % STX), (s / STX) & 1);
    if (s < KCS) {
      const uint32_t a = wl + (s % STW) * WB;
      Q0 = rq_lds(a); Q1 = rq_lds(a + 512); Q2 = rq_lds(a + 1024);
      if constexpr (false == 0) wrel(s);
    }
  };
  auto dec = [&](int s, uint32_t (&A)[16]) {
    uint32_t H[8];
    rq_hi8(Q0, Q1, Q2, Tb, H);
    if constexpr (false == 0) rq_fixp8(H, s, E4, hs);
    rq_prmtA(Q0, Q1, H, A);
  };
  auto mma = [&](int s, uint32_t (&A)[16]) {
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)(((s % STX) * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && s == 0) gtw0 = rq_gt();
  };
  auto xrel = [&](int s) {
    if constexpr (true != 0) rq_arrive_rp(arx, xempty + 8 * (s % STX));
    else { __syncwarp(); if (lane == 0) rq_arrive_r(xempty + 8 * (s % STX)); }
  };
  auto lds = [&](int s) { const uint32_t a = wl + (s % STW) * WB; Q0 = rq_lds(a); Q1 = rq_lds(a + 512); Q2 = rq_lds(a + 1024); };
  auto round = [&](int s, uint32_t (&A)[16], uint32_t (&Ap)[16]) {
    dec(s, A);
    if constexpr (DYN) {
      uint32_t got = 1;
      if (s + 1 < KCS) {
        if constexpr (false != 0) got = 0; else
        asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(got) : "r"(full + 8 * ((s + 1) % STX)), "r"(((s + 1) / STX) & 1) : "memory");
        if (got) lds(s + 1);
      }
      mma(s, A);
      if (s + 1 < KCS) {
        if (!got) { rq_wait(full + 8 * ((s + 1) % STX), ((s + 1) / STX) & 1); lds(s + 1); }
        __syncwarp();
        if (lane == 0) rq_arrive(wempty + 8 * ((s + 1) % STW));
      }
    } else {
    ldr(s + 1);
    mma(s, A);
    }
    if constexpr (!DYN && false != 0) { if (s + 1 < KCS) wrel(s + 1); }
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    rq_fa(Ap);
    if (s > 0) xrel(s - 1);
  };
  if constexpr (false != 0) {
    uint32_t A2[16];
#pragma unroll
    for (int i = 0; i < 16; i++) A2[i] = 0u;
    ldr(0);
    dec(0, A0);
    rq_wait(x0full, 0);
    mma(0, A0);
    ldr(1);
    dec(1, A1);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    auto r3 = [&](int s, uint32_t (&Ac)[16], uint32_t (&An)[16], uint32_t (&Ap)[16]) {
      ldr(s + 1);
      mma(s, Ac);
      if (s + 1 < KCS) dec(s + 1, An);
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      rq_fa(Ap);
      xrel(s - 1);
    };
    int s = 1;
#pragma unroll 1
    for (; s + 2 < KCS; s += 3) { r3(s, A1, A2, A0); r3(s + 1, A2, A0, A1); r3(s + 2, A0, A1, A2); }
    if (s < KCS) { r3(s, A1, A2, A0); s++; }
    if (s < KCS) { r3(s, A2, A0, A1); s++; }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_fa(A2);
  } else {
  ldr(0);
  dec(0, A0);
  if constexpr (!DYN) rq_wait(x0full, 0);
  mma(0, A0);
  ldr(1);
  if constexpr (false != 0) { if (KCS > 1) wrel(1); if constexpr (true) { rq_arrive_p(arw, wempty); } }
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
  rq_fa(A1);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { round(s, A1, A0); round(s + 1, A0, A1); }
  if (s < KCS) { round(s, A1, A0); s++; }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc<ND>(D);
  rq_fa(A0); rq_fa(A1);
  xrel(KCS - 1);
  const unsigned long long gtl1 = INS ? rq_gt() : 0, tq1 = INS ? clock64() : 0;
  {
  asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
  const uint32_t slab = xring + g * XB;
  const int j = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int pp = 0; pp < NT / 16; pp++) {
    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (w == 0 && lane == 0) {
    uint32_t f = 0;
    for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
    if (!f) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
  }
  if (INS && g == 0 && w == 0 && lane == 0) {
    p.prof[cta * 32 + 0] = tq1 - tq0;
    p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0;
  }
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
static int rq_map_qkv(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_64B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, typename Options, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, Options, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, Options, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (false) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if (p.ncnt < 2 * p.NB * ((false) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = (p.N == 2304 ? rq_map_qkv : rq_map)(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = (p.N == 2304 ? rq_map_qkv : rq_map)(&to, out.data_ptr(), p.N, (Options::partial_planes) ? out.size(0) : p.m, (false) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((false) ? 2 : 1), KS), dim3((false) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
template <int NT, int ST, int EN, int XStages, bool ReleaseW, bool ReleaseX, int INS, bool PDLW = false>
static int ry_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  constexpr int STX = XStages; constexpr int SMEM = 1024 + STX * NT * 128 + ST * 12288 + 16 * STX + 8 * ST + 24;
  auto k = ry<NT, ST, EN, XStages, ReleaseW, ReleaseX, INS, PDLW>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 384, SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || KS > 64 || !p.esc2 || p.ncnt < 2 * p.NB || p.walias) return -4;
  RqTmap tx, to;
  int r = (p.N == 2304 ? rq_map_qkv : rq_map)(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = (p.N == 2304 ? rq_map_qkv : rq_map)(&to, out.data_ptr(), p.N, p.m, NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  if constexpr (PDLW) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.NB, KS); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, p, tx, to);
  } else {
    k<<<dim3(p.NB, KS), dim3(384), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
static thread_local torch::Tensor g_rqtb;
void rqtab(torch::Tensor t) { g_rqtb = t; }
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || (x.size(0) != out.size(0) && out.size(0) != x.size(0) * KS)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    if (esc2.numel() && esc2.numel() < nl * 128) return -14;
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
    if (g_rqtb.defined() && g_rqtb.numel() == 528) { const uint8_t* t_ = (const uint8_t*)g_rqtb.data_ptr(); memcpy(p.tb0, t_, 264); memcpy(p.tb1, t_ + 264, 264); p.usetb = 1; }
    g_rqtb = torch::Tensor();
  }
  switch (v) {
    case 3000: return ry_go<128, 5, 3, 5, false, true, 0>(p, x, out, (int)KS, (int)info);
    case 3001: return ry_go<128, 5, 3, 5, false, true, 0, true>(p, x, out, (int)KS, (int)info);
    case 3002: return ry_go<160, 5, 3, 5, false, true, 0>(p, x, out, (int)KS, (int)info);
    case 3003: return ry_go<160, 5, 3, 5, false, true, 0, true>(p, x, out, (int)KS, (int)info);
    case 3004: return ry_go<64, 5, 3, 5, false, true, 0>(p, x, out, (int)KS, (int)info);
    case 3005: return ry_go<64, 5, 3, 5, false, true, 0, true>(p, x, out, (int)KS, (int)info);
    case 0: return rq_go<128, 6, 1, 0, 0, 0, QkvPlanes, 1>(p, x, out, (int)KS, (int)info);
    case 1: return rq_go<32, 6, 1, 0, 0, 0, QkvPlanes, 1>(p, x, out, (int)KS, (int)info);
    case 2: return rq_go<128, 5, 1, 0, 0, 0, WideProjection, 1>(p, x, out, (int)KS, (int)info);
    case 3: return rq_go<128, 6, 1, 0, 0, 0, QkvPlanesStamped, 1>(p, x, out, (int)KS, (int)info);
    case 4: return rq_go<32, 6, 1, 0, 0, 0, QkvPlanesStamped, 1>(p, x, out, (int)KS, (int)info);
  }
  return -2;
}

} }
#undef RQ_T0
#undef RQ_T1

namespace projectionspdl {
struct WinPf { const int* pt; const int* seq; const uint8_t* kc; const uint8_t* vc; int ptw; int base; };
static WinPf g_winpf = {nullptr, nullptr, nullptr, nullptr, 0, 0x7fffffff};
static bool g_winpf_on = false;
__device__ __forceinline__ void win_prefetch(const WinPf& pf, int k, int tid, int nthr) {
  const int i = k * nthr + tid;
  if (i >= 2048) return;
  const int P = __ldg(pf.seq) - 2048 + i;
  if (P < 0 || P >= pf.ptw) return;
  const int rw = __ldg(pf.pt + P);
  if (rw < 0) return;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(pf.kc + (size_t)rw * 128));
  asm volatile("prefetch.global.L2 [%0];" :: "l"(pf.vc + (size_t)rw * 128));
}
inline WinPf win_pf_job(bool on, int base) { WinPf p = g_winpf; p.base = on ? base : 0x7fffffff; return p; }
inline int win_pf_extra(bool on, int nthr) { return on ? (2048 + nthr - 1) / nthr : 0; }
void set_window_prefetch(at::Tensor seq, at::Tensor pt, at::Tensor kc, at::Tensor vc) {
  g_winpf = {pt.data_ptr<int>(), seq.data_ptr<int>(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), (int)pt.size(1), 0x7fffffff};
  g_winpf_on = true;
}
void clear_window_prefetch() { g_winpf_on = false; }
}
namespace projectionspdl { namespace sk2 {
enum SelectedVariant { SelectedOutput32=100, SelectedOutput8=101 };
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
'''
    + _SHARED_SOURCE_56
    + r'''template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 8>::type
    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
      asm volatile("{\n"
          ".reg .pred p;\n"
          "setp.ne.b32 p, %9, 0;\n"
          "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n"
          "}\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
    }
    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 16>::type
    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
      asm volatile("{\n"
          ".reg .pred p;\n"
          "setp.ne.b32 p, %13, 0;\n"
          "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
          "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n"
          "}\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
    }
    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 32>::type
    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
      asm volatile("{\n"
          ".reg .pred p;\n"
          "setp.ne.b32 p, %21, 0;\n"
          "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
          "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n"
          "}\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
    }
    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 64>::type
    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
      asm volatile("{\n"
          ".reg .pred p;\n"
          "setp.ne.b32 p, %37, 0;\n"
          "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
          "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n"
          "}\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
    }
    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 128>::type
    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
      asm volatile("{\n"
          ".reg .pred p;\n"
          "setp.ne.b32 p, %69, 0;\n"
          "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
          "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n"
          "}\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
    }
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}
static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
__device__ __forceinline__ uint32_t sk2_rol4(uint32_t v) { uint32_t r; asm("shf.l.wrap.b32 %0, %1, %2, 4;" : "=r"(r) : "r"(v), "r"(v)); return r; }
__device__ __forceinline__ void decode7(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t bR, uint32_t* r) {
  const uint32_t ha = (nw & 0x87878787u) | bR, hb = (sk2_rol4(nw) & 0x87878787u) | bR;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool LAST, bool D7, bool MRG, bool PDL>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = COMP ? RP : R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  if constexpr (MT == 2 && TOKR == 32 && NT == 2 && NWR == 2 && WSK == 2 && UPW == 2 && NSTAGE == 5)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const uint32_t xlb = zrow + 128, wlb = zrow + 136;
  static_assert(!COMP || CL == 1, "sk2: row-owned escapes are written for one CTA per row block");
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = MRG ? reinterpret_cast<float*>(gbase + ((((reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128 + 8 * (NW + 1)) - gbase) + 15) & ~15)) : reinterpret_cast<float*>(gbase);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
  const int P = PDL && CL == 1 ? min(2, min(NSTAGE, max(1, nst - (LAST ? 1 : 0)))) : 1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (PDL && CL == 1) for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if constexpr (!PDL || CL > 1) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { if (i >= P) mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if constexpr (LAST) { mbar_init(xlb, 1); for (int i = 0; i < NW; ++i) mbar_init(wlb + 8 * i, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  if constexpr (COMP) { if (warp == NW + 1) { for (int i = lane; i < TOKS * CP; i += 32) corr[i] = 0.f; } }
  __syncthreads();
  if constexpr (PDL && CL == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid == 0) for (int st = 0; st < P; ++st)
      tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
  }
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        if constexpr (LAST) {
          if (st == nst - 1) {
            mbar_expect_tx(xlb, XBYr);
            tma_load_3d(s0, &xmap, xlb, 0, 0, (gs0 + st) * UPS);
            for (int w_ = 0; w_ < NW; ++w_) {
              mbar_expect_tx(wlb + 8 * w_, WBY / NW);
              bulk_g2s(s0 + XBY + w_ * (WBY / NW), wsrc + (size_t)(gs0 + st) * wstride + w_ * (WBY / NW), WBY / NW, wlb + 8 * w_);
            }
            continue;
          }
        }
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
      if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      mbar_wait_sleep(pbar, 0);
      const uint32_t bq = base4 & 0xFFu;
      const int2 h_ = ptab_s[0];
      int pe = (ew < 2 ? (h_.x >> (16 * ew)) : (h_.y >> (16 * (ew - 2)))) & 0xFFFF;
      constexpr int KST = UPS * 64;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = st * KST, kend = kbeg + KST, slot = st % NSTAGE;
        if constexpr (LAST) { if (st == nst - 1) SK2_WAIT(xlb, 0); else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1); }
        else SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        const unsigned char* xs = gbase + slot * SST;
        for (;;) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            corr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int wr = warp / WSK, wk = warp % WSK;
  const uint32_t bR_ = ((base4 >> 8) & 0xFFu) * 0x01010101u;
  const float wsc_ = D7 ? __uint_as_float((uint32_t)(127 - 2 * ((int)((base4 >> 8) & 0xFFu) - (int)(base4 & 0xFFu))) << 23) : 1.f;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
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
  for (int st = 0; st < (LAST ? nst - 1 : nst); ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if constexpr (D7) {
            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);
            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);
          } else {
            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }
  if constexpr (LAST) {
    const int st = nst - 1, slot = st % NSTAGE;
    mbar_wait(xlb, 0);
    mbar_wait(wlb + 8 * warp, 0);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      if (false) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if constexpr (D7) {
            decode7(lw[nt].x, lw[nt].y, cw[nt].x, bR_, &b[nt][0]);
            decode7(lw[nt].z, lw[nt].w, cw[nt].y, bR_, &b[nt][4]);
          } else {
            decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
            decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    return;
  }
  if constexpr (MRG) {
    if (wk > 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;
          float v[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            v[e] = acc[0][mt][nt][e];
#pragma unroll
            for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
          }
          float* r0 = red + ((wk - 1) * TOKS + tok) * RP + row;
          *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
          *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
        }
    }
    named_bar(1, NC);
    if (wk > 0) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
#pragma unroll
        for (int w_ = 1; w_ < WSK; ++w_) {
          const float2 a0 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok) * RP + row), a1 = *reinterpret_cast<const float2*>(red + ((w_ - 1) * TOKS + tok + 8) * RP + row);
          v[0] += a0.x; v[1] += a0.y; v[2] += a1.x; v[3] += a1.y;
        }
        const float2 c0 = *reinterpret_cast<const float2*>(corr + tok * CP + row), c1 = *reinterpret_cast<const float2*>(corr + (tok + 8) * CP + row);
        const __nv_bfloat162 lo_ = __floats2bfloat162_rn(v[0] * wsc_ + c0.x, v[1] * wsc_ + c0.y), hi_ = __floats2bfloat162_rn(v[2] * wsc_ + c1.x, v[3] * wsc_ + c1.y);
        if (tok < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + cta * R + row) = lo_;
        if (tok + 8 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok + 8) * N + cta * R + row) = hi_;
      }
    return;
  }
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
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
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) v = *reinterpret_cast<const float4*>(corr + tt * CP + row);
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x * wsc_; v.y += p.y * wsc_; v.z += p.z * wsc_; v.w += p.w * wsc_;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (COMP && ptab_s[1].x != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[1].x)[row];
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT, bool LAST, bool D7, bool MRG>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = COMP ? RP : R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128 + 8 * (NW + 1) + (MRG ? (size_t)WSK * TOKS * RP * 4 + 16 : 0);
  auto go = [&](auto pkc, auto pdlc) {
    constexpr bool PK = decltype(pkc)::value;
    constexpr bool PDL = decltype(pdlc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, LAST, D7, MRG, PDL>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else if constexpr (PDL) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute attr = {};
      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr.val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = &attr; lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  const bool pdl = CL == 1 && ((K == 1024 && N == 8192) || (K == 4096 && (N == 1024 || N == 8192)));
  if (pdl) {
    if (TOKR == 8 || M < TOKR) go(std::true_type{}, std::true_type{}); else go(std::false_type{}, std::true_type{});
  } else {
    if (TOKR == 8 || M < TOKR) go(std::true_type{}, std::false_type{}); else go(std::false_type{}, std::false_type{});
  }
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  if (cfg == 0 && tokr == 32) { launch_sk2<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false, true, true>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 1 && tokr == 8) { launch_sk2<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16, false, false, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 2 && tokr == 32) { launch_sk2<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, false, true, true>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 3 && tokr == 8) { launch_sk2<1, 8, 1, 2, 2, 4, 3, true, false, 1, 1, __nv_bfloat16, true, true, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 4 && tokr == 32) { launch_sk2<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, false, true, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 6 && tokr == 8) { launch_sk2<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, __nv_bfloat16, false, false, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 7 && tokr == 32) { launch_sk2<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true, true, true>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 8 && tokr == 16) { launch_sk2<1, 16, 2, 2, 2, 4, 4, true, false, 1, 1, __nv_bfloat16, false, true, true>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 9 && tokr == 16) { launch_sk2<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false, false, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 10 && tokr == 8) { launch_sk2<1, 8, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, false, true, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 11 && tokr == 16) { launch_sk2<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, false, true, false>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 12 && tokr == 16) { launch_sk2<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16, false, true, true>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
if(cfg==SelectedOutput32) { launch_sk2<2,32,4,2,2,2,3,true,false,1,1,__nv_bfloat16,true,true,true>(Ws,x,out,ptab,pmax,base4,M,N,K,dg,dbg); return; }
if(cfg==SelectedOutput8) { launch_sk2<1,8,2,2,2,2,3,true,false,1,1,__nv_bfloat16,false,true,false>(Ws,x,out,ptab,pmax,base4,M,N,K,dg,dbg); return; }
  TORCH_CHECK(false, "sk2: no config");
}

} }
#undef SK2_WAIT

namespace projectionspdl { namespace gemv {
#define IN __device__ __forceinline__
IN uint4 load_w(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
IN uint4 load_x(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
IN uint32_t bytes_of(uint32_t a, uint32_t b, uint32_t pick) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(pick)); return d; }
IN void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
IN void step(uint32_t lg, uint32_t lh, uint32_t c, uint32_t t0, uint32_t t1, uint32_t* a) {
  const uint32_t pick = c & 0x77777777u;
  const uint32_t hg = bytes_of(t0, t1, pick) | (c & 0x80808080u);
  const uint32_t hh = bytes_of(t0, t1, pick >> 16) | ((c << 4) & 0x80808080u);
  a[0] = bytes_of(lg, hg, 0x5140u); a[2] = bytes_of(lg, hg, 0x7362u);
  a[1] = bytes_of(lh, hh, 0x5140u); a[3] = bytes_of(lh, hh, 0x7362u);
}
#define FENCE(val, ptr) do { uint32_t _g; asm volatile("mov.b32 %0, %1;" : "=r"(_g) : "r"(val)); \
    if (__builtin_expect(_g == 0x12345u, 0)) { _Pragma("unroll 1") for (uint32_t _q = 0; _q < _g; ++_q) { volatile uint32_t* _z = reinterpret_cast<volatile uint32_t*>(ptr) + _q; *_z = _q; } } } while (0)
IN float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu;
  return __uint_as_float(t << 16) - __uint_as_float((((hi & 0x80u) | bq) << 8 | (t & 0xFFu)) << 16);
}
IN uint32_t ld32(const void* p) { uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
IN uint32_t ldx16(const void* p) { uint32_t v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
template <int KS, int D, int EscapeRows, bool EarlyDependents>
__global__ void __launch_bounds__(KS * 32 + 32) gm(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t t0, uint32_t t1, uint32_t bq, int sa, int sb, int sc, const projectionspdl::WinPf pf) {
  constexpr int ER = EscapeRows;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
  if constexpr (EarlyDependents) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (cta >= pf.base) { projectionspdl::win_prefetch(pf, cta - pf.base, tid, KS * 32 + 32); return; }
  __shared__ float red[2][KS + 1];
  if constexpr (true && ER > 0) { if (warp == KS) {
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(etab) + (size_t)cta * (ER * 32) + lane;
    uint32_t e[ER];
    #pragma unroll
    for (int r = 0; r < ER; ++r) e[r] = ld32(tb + r * 32);
    FENCE(t0, out);
    uint32_t xb[ER];
    #pragma unroll
    for (int r = 0; r < ER; ++r) xb[r] = ldx16(x + ((e[r] >> 16) & 0x1FFFu));
    FENCE(t0, out);
    float ec[2] = {0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < ER; ++r) {
      const float c = __uint_as_float(xb[r] << 16) * esc_delta(e[r], bq);
      const bool ok = e[r] != 0xFFFFFFFFu;
      const float cv = ok ? c : 0.f;
      if (e[r] >> 31) ec[1] += cv; else ec[0] += cv;
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      float v = ec[r];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][KS] = v;
    }
    __syncthreads();
    return;
  } }
  const int g = lane >> 2, j = lane & 3;
  const uint4* wp = wq + (size_t)cta * sa + (size_t)warp * sb + lane;
  const __nv_bfloat16* xb = x + (warp * D * 4 + (j >> 1)) * 128 + g * 16 + 8 * (j & 1);
  uint4 w[D][3], xv[D][2];
  #pragma unroll
  for (int u = 0; u < D; ++u) {
    w[u][0] = load_w(wp + (size_t)u * sc); w[u][1] = load_w(wp + (size_t)u * sc + 32);
    w[u][2] = load_w(wp + (size_t)u * sc + 64);
    if constexpr (true) { xv[u][0] = load_x(xb + u * 4 * 128); xv[u][1] = load_x(xb + (u * 4 + 2) * 128); }
  }
  if constexpr (true) FENCE(t0, out);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int u = 0; u < D; ++u) {
    uint32_t a[4][4];
    step(w[u][0].x, w[u][0].z, w[u][2].x, t0, t1, a[0]);
    mma(acc, a[0][0], a[0][1], a[0][2], a[0][3], xv[u][0].x, xv[u][0].y);
    step(w[u][0].y, w[u][0].w, w[u][2].y, t0, t1, a[1]);
    mma(acc, a[1][0], a[1][1], a[1][2], a[1][3], xv[u][0].z, xv[u][0].w);
    step(w[u][1].x, w[u][1].z, w[u][2].z, t0, t1, a[2]);
    mma(acc, a[2][0], a[2][1], a[2][2], a[2][3], xv[u][1].x, xv[u][1].y);
    step(w[u][1].y, w[u][1].w, w[u][2].w, t0, t1, a[3]);
    mma(acc, a[3][0], a[3][1], a[3][2], a[3][3], xv[u][1].z, xv[u][1].w);
  }
  const bool diag = j == (g >> 1);
  const float v0 = diag ? acc[g & 1] : 0.f, v1 = diag ? acc[2 + (g & 1)] : 0.f;
  const float vs[2] = {v0, v1};
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    float v = vs[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < 2) {
    float v = 0.f;
    #pragma unroll
    for (int q = 0; q < KS + 1; ++q) v += red[tid][q];
    out[cta * 2 + tid] = __float2bfloat16_rn(v);
  }
}
template <int KS, int D, int EscapeRows, bool EarlyDependents> static void lau(torch::Tensor wq, torch::Tensor x, torch::Tensor t, int64_t pmax, torch::Tensor out, int64_t t0, int64_t t1, int64_t bq, int64_t sa, int64_t sb, int64_t sc) {
  const bool pfon = true && projectionspdl::g_winpf_on;
  const int nb = (int)(out.size(1) / 2);
  gm<KS, D, EscapeRows, EarlyDependents><<<nb + projectionspdl::win_pf_extra(pfon, KS * 32 + 32), KS * 32 + 32, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)wq.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (const int2*)t.data_ptr(), (int)pmax, (__nv_bfloat16*)out.data_ptr(), (uint32_t)t0, (uint32_t)t1, (uint32_t)bq, (int)sa, (int)sb, (int)sc, projectionspdl::win_pf_job(pfon, nb));
}
void run(torch::Tensor wq, torch::Tensor x, torch::Tensor t, int64_t pmax, torch::Tensor out, int64_t t0, int64_t t1, int64_t bq, int64_t sa, int64_t sb, int64_t sc, int64_t ks, int64_t d, int64_t f) {
  switch (f) {
case 0: lau<8, 2, 1, false>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 1: lau<8, 2, 2, false>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 2: lau<16, 1, 1, false>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 3: lau<16, 1, 2, false>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 4: lau<8, 2, 1, true>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 5: lau<8, 2, 2, true>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 6: lau<16, 1, 1, true>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
case 7: lau<16, 1, 2, true>(wq,x,t,pmax,out,t0,t1,bq,sa,sb,sc); break;
  default: TORCH_CHECK(false,"gm variant");
  }
}
#undef FENCE
#undef IN
namespace cgsmall {
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K, int NACC>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS][NACC];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) for(int a=0;a<NACC;++a) acc[r][a] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v[NACC]; for(int a=0;a<NACC;++a) v[a]=acc[r][a];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v[0%NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0%NACC]); v[1%NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1%NACC]);
        v[2%NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2%NACC]); v[3%NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3%NACC]);
        v[4%NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4%NACC]); v[5%NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5%NACC]);
        v[6%NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6%NACC]); v[7%NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7%NACC]);
      }
      for(int a=0;a<NACC;++a) acc[r][a]=v[a];
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v=0.f; for(int a=0;a<NACC;++a) v+=acc[r][a];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
void invoke(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,at::Tensor out,int64_t pmax,int64_t b4,int64_t cfg){
 auto st=at::cuda::getCurrentCUDAStream();int N=out.size(1);
 auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();auto xp=(const __nv_bfloat16*)x.data_ptr();auto tp=(const int2*)tab.data_ptr<int>();auto op=(__nv_bfloat16*)out.data_ptr();
 cgemv_kernel<1,128,4096,1><<<N/1,128+32,0,st>>>(lp,cp,xp,tp,pmax,op,b4);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}

'''
    + _SHARED_SOURCE_25
    + r'''template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(ROWS * NTH) cgemv_comb_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const int2* __restrict__ etab, int pmax, uint32_t base4, const float* __restrict__ y, const float* __restrict__ ss,
    const int* __restrict__ gctl, const float* __restrict__ tw, const int* __restrict__ lid, uint4* __restrict__ arow,
    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1 && ROWS * NTH * 4 == K, "cgemv_comb: one 4-column group per thread");
  const int th = threadIdx.x, g = th / NTH, tid = th % NTH, lane = th & 31, warp = tid >> 5;
  const int row = blockIdx.x * ROWS + g;
  __shared__ float red[ROWS][NWARP + 1];
  __shared__ __align__(16) __nv_bfloat16 xs[K];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint4 lw[PER]; uint2 cw[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const size_t e0 = (size_t)row * K + (size_t)j * 16 * NTH + 16 * tid;
    lw[j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
    cw[j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
  }
  const int2* tb = etab + (size_t)row * pmax;
  int2 mine = make_int2(0, 0);
  if (warp == NWARP - 1 && lane < pmax) mine = __ldg(&tb[lane]);
  __shared__ uint32_t s_lm;
  __shared__ float s_w[8], s_r[8];
  __shared__ int s_ok;
  if (th < 32) {
    const bool ok = route_ids_published(gctl, 1);
    if (th == 0) s_ok = ok;
    if (ok) {
      const int e = th < 8 ? __ldcg(lid + th) : -1;
      const bool lo = th < 8 && (unsigned)e < 32u;
      const unsigned b = __ballot_sync(0xffffffffu, lo);
      if (th < 8) s_w[th] = lo ? __ldcg(tw + th) : 0.f;
      if (th == 0) s_lm = b;
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!s_ok) {
    if (th < 32) {
      const int e = th < 8 ? __ldcg(lid + th) : -1;
      const bool lo = th < 8 && (unsigned)e < 32u;
      const unsigned b = __ballot_sync(0xffffffffu, lo);
      if (th < 8) s_w[th] = lo ? __ldcg(tw + th) : 0.f;
      if (th == 0) s_lm = b;
    }
    __syncthreads();
  }
  const uint32_t lm = s_lm;
  if (blockIdx.x == 0 && th == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(gctl + 4) : "memory");
  if (th < 32) {
    const int w = blockIdx.x * 32 + th;
    if (w < 8 * 512) arow[w] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  {
    const int col = 4 * th;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    uint32_t m = lm;
    bool first = true;
    do {
      int sl[4]; int n = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) { sl[k] = m != 0u ? __ffs(m) - 1 : 0; if (m != 0u) { m &= m - 1u; ++n; } }
      float4 yv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) yv[k] = k < n ? __ldcg(reinterpret_cast<const float4*>(y + (long)sl[k] * 4096 + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
      if (first) {
        first = false;
        if (th < 32) {
          const float a = th < 8 ? __ldcg(ss + th) : 0.f, b = th < 8 ? __ldcg(ss + 1024 + th) : 0.f;
          const int ep = __shfl_sync(0xffffffffu, th == 0 ? *(volatile const int*)gctl : 0, 0);
          const bool odd = ((ep - 1) & 1) != 0;
          if (th < 8) s_r[th] = rsqrtf((odd ? b : a) * (1.f / 4096.f) + 1e-8f);
        }
        __syncthreads();
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < n) {
          const float rw = s_w[sl[k]], r = s_r[sl[k]];
          acc.x += __fmul_rn(r, yv[k].x) * rw; acc.y += __fmul_rn(r, yv[k].y) * rw; acc.z += __fmul_rn(r, yv[k].z) * rw; acc.w += __fmul_rn(r, yv[k].w) * rw;
        }
      }
    } while (m != 0u);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(xs + col) = o;
  }
  __syncthreads();
  uint4 xv[PER][2];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = xs + j * 16 * NTH + 16 * tid;
    xv[j][0] = *reinterpret_cast<const uint4*>(xp);
    xv[j][1] = *reinterpret_cast<const uint4*>(xp + 8);
  }
  float v = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
    const uint32_t lws[4] = {lw[j].x, lw[j].y, lw[j].z, lw[j].w};
    const uint32_t cws[2] = {cw[j].x, cw[j].y};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t ha = cg_hib(cws[q] & 0x0F0F0F0Fu, base4);
      const uint32_t hb = cg_hib((cws[q] >> 4) & 0x0F0F0F0Fu, base4);
      const uint32_t la = lws[2 * q], lb = lws[2 * q + 1];
      const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
      const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
      const float* xg = xf + 8 * q;
      v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
      v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
      v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
      v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
    }
  }
  {
    float t = 0.f; t += v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) red[g][warp] = t;
  }
  if (warp == NWARP - 1) {
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(xs[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
        ec += (rl == 0) ? c : 0.f;
      }
    }
    float t = ec;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) red[g][NWARP] = t;
  }
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) t += red[g][q];
    out[row] = __float2bfloat16_rn(t);
  }
}
void comb(at::Tensor L, at::Tensor C, at::Tensor tab, int64_t pmax, int64_t b4, at::Tensor y, at::Tensor ss, at::Tensor gctl,
          at::Tensor tw, at::Tensor lid, at::Tensor arow, at::Tensor out) {
  const int N = out.size(1);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(N / 8); cfg.blockDim = dim3(8 * 128); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cgemv_comb_kernel<8, 128, 4096>, (const uint8_t*)L.data_ptr(), (const uint8_t*)C.data_ptr(),
                     (const int2*)tab.data_ptr(), (int)pmax, (uint32_t)b4, (const float*)y.data_ptr(), (const float*)ss.data_ptr(),
                     (const int*)gctl.data_ptr(), (const float*)tw.data_ptr(), (const int*)lid.data_ptr(), (uint4*)arow.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
void cg_call(torch::Tensor L,torch::Tensor C,torch::Tensor x,torch::Tensor E,torch::Tensor out,int64_t pmax,int64_t base4,int64_t variant) {
  cgsmall::invoke(L,C,x,E,out,pmax,base4,variant);
}
void cg_comb(torch::Tensor L,torch::Tensor C,torch::Tensor E,int64_t pmax,int64_t base4,torch::Tensor y,torch::Tensor ss,torch::Tensor gctl,torch::Tensor tw,torch::Tensor lid,torch::Tensor arow,torch::Tensor out) {
  cgsmall::comb(L,C,E,pmax,base4,y,ss,gctl,tw,lid,arow,out);
}

} }
#undef IN
#undef FENCE

namespace projectionspdl { namespace pooler8 {
#define M32D __device__ __forceinline__
M32D int4 cps32_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
M32D uint4 cps32_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
M32D uint32_t cps32_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
M32D uint32_t cps32_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
M32D void cps32_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
M32D void cps32_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = cps32_prmt(T0, T1, cm);
  const uint32_t hhi = cps32_prmt(T0, T1, cm >> 16);
  a[0] = cps32_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = cps32_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = cps32_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = cps32_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
__device__ __noinline__ void cps32_never(void* p) { asm volatile("trap;"); }
M32D void cps32_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) cps32_never(p);
}
M32D uint32_t cps32_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M32D uint32_t cps32_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
M32D uint32_t cps32_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
M32D void cps32_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
M32D void cps32_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
M32D void cps32_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void cps32_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void cps32_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
M32D void cps32_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
M32D bool cps32_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
M32D uint64_t cps32_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
M32D void cps32_wait_bar(uint32_t bar) {
  if (cps32_mbar_try(bar)) return;
  const uint64_t t0 = cps32_gtime();
  while (!cps32_mbar_try(bar))
    if (cps32_gtime() - t0 > 20000000ull) __trap();
}
M32D void cps32_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
M32D float4 cps32_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
M32D void cps32_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void cps32_store(float* p, float v) { *p = v; }
template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
M32D void cps32_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      cps32_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      cps32_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      cps32_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      cps32_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
M32D void cps32_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
M32D void cps32_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) cps32_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX) cps32_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
    if constexpr (CM == 8) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = cps32_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = cps32_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        cps32_mbar_init(bar, 1);
        cps32_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        cps32_fence_init();
      }
      cps32_cl_arrive();
    }
    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = cps32_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = cps32_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = cps32_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);
    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=cps32_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) if (XM != 4 || tg == 0) w[slot][j][l] = cps32_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = cps32_ldx(xp);
          xv[slot][n][1] = cps32_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    cps32_order_point(m, outp);
    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          cps32_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=cps32_ldx(xp), z1=cps32_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            cps32_order_point(m, outp);
          }
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=cps32_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) cps32_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          cps32_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) cps32_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                  cps32_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = cps32_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  cps32_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) cps32_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
                  z0 = cps32_ldx(xp); z1 = cps32_ldx(xp + (XM >= 9 ? 32 : 8));
                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
                } else {
                  cps32_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) cps32_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }
    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          cps32_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) cps32_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }
      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                cps32_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) cps32_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) cps32_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          const int NI = WR * RT * MTT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            cps32_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            cps32_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) cps32_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          if constexpr (RED == 2 || RED == 4) {
            cps32_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = cps32_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = (tg * MT + n) * 4 + t;
                  if (RED == 4 || tn < TV) {
                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else cps32_st_async4(cps32_mapa(cps32_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            cps32_wait_bar(bar);
            if constexpr (RED == 4) cps32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else cps32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (RED == 4 || t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if ((tg * MT + n) * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            cps32_cl_wait();
            const uint32_t rbar = cps32_mapa(bar, 0);
            cps32_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else cps32_st_async4(cps32_mapa(cps32_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            cps32_wait_bar(bar);
            cps32_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int cps32_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int cps32_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = cps32_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;
  sm += (size_t)CP * NW * RT * M32Fmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = cps32_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int cps32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return cps32_launch_t<1, 1, 1, 4, 0, 0, 512, 8, 4096, 8192, 1, 8, 16, 1, 0, 1, 2>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return cps32_launch_t<1, 1, 1, 4, 0, 0, 512, 8, 4096, 8192, 1, 8, 16, 1, 0, 1, 3>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}

} }
#undef M32D

namespace projectionspdl { namespace dense_stream {
#define CPSSD __device__ __forceinline__
CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CPSSD uint4 dd_cap2_b_cpssm_ldxc(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}
__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }
CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);
}
CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {
  if (dd_cap2_b_cpssm_mbar_try(bar)) return;
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!dd_cap2_b_cpssm_mbar_try(bar))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
}
CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }
template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP, int PDLW = 0>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    if constexpr (CM == 16 && CN == 4096 && CK == 8192) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    if constexpr (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          if constexpr (PDLW) {
            xv[slot][n][0] = dd_cap2_b_cpssm_ldxc(xp);
            xv[slot][n][1] = dd_cap2_b_cpssm_ldxc(xp + 8);
          } else {
            xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
            xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
          }
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
      if constexpr (CN == 8192 && CK == 4096) { if (i == 6) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   }
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }
    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }
      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP, int PDLW = 0>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP, PDLW>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  if constexpr (PDLW) sm = std::max<size_t>(sm, 0);
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  } else if constexpr (PDLW) {
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return dd_cap2_b_cpssm_launch_t<1, 1, 1, 4, 0, 0, 512, 1, 8192, 1024, 2, 4, 4, 1, 2>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return dd_cap2_b_cpssm_launch_t<1, 2, 1, 2, 0, 0, 512, 16, 4096, 8192, 1, 8, 16, 1, 2>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 2: return dd_cap2_b_cpssm_launch_t<1, 2, 2, 1, 0, 0, 512, 16, 8192, 4096, 1, 8, 8, 1, 1, 1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}

} }
#undef CPSSD

namespace projectionspdl { namespace output128 {
#define OD __device__ __forceinline__
OD uint32_t p0_ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void p0_ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void p0_ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t p0_ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void p0_ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
OD void p0_ol_mma128(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
        }
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int GW=0>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void p0_ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=p0_ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) p0_ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else p0_ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    p0_ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto load_w=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) p0_ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else p0_ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
  };
  auto load_x=[&](int i) {
    int s=i%ST;
    p0_ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr(GW) {
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_w(i);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_x(i);
    } else {
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load(i);
    }
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {p0_ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      p0_ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=p0_ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=p0_ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==128) p0_ol_mma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) p0_ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int p0_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int GW>
int p0_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=p0_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW,GW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=p0_ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=p0_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  if constexpr(GW) {
  cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at_={};at_.id=cudaLaunchAttributeProgrammaticStreamSerialization;at_.val.programmaticStreamSerializationAllowed=1;lc.attrs=&at_;lc.numAttrs=1;
  cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  } else fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int p0_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {case 0: return p0_ol_launch_t<128,128,4,3,1,1,1,0>(x,w,out,m,stream,query); case 1: return p0_ol_launch_t<128,128,4,3,1,1,1,1>(x,w,out,m,stream,query); default:return -99;}
}

} }
#undef OD

namespace projectionspdl { namespace output256 {
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
OD void rl_mma256(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]),"+f"(a[112]),"+f"(a[113]),"+f"(a[114]),"+f"(a[115]),"+f"(a[116]),"+f"(a[117]),"+f"(a[118]),"+f"(a[119]),"+f"(a[120]),"+f"(a[121]),"+f"(a[122]),"+f"(a[123]),"+f"(a[124]),"+f"(a[125]),"+f"(a[126]),"+f"(a[127]) : "l"(w),"l"(x));
        }
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int GW=0>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto load_w=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
  };
  auto load_x=[&](int i) {
    int s=i%ST;
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    if constexpr(GW) {
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_w(i);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_x(i);
    } else {
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load(i);
    }
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==256) rl_mma256(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int GW>
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW,GW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  if constexpr(GW) {
  cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at_={};at_.id=cudaLaunchAttributeProgrammaticStreamSerialization;at_.val.programmaticStreamSerializationAllowed=1;lc.attrs=&at_;lc.numAttrs=1;
  cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  } else fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {case 0: return rl_launch_t<256,64,5,3,1,1,1,0>(x,w,out,m,stream,query); case 1: return rl_launch_t<256,64,5,3,1,1,1,1>(x,w,out,m,stream,query); default:return -99;}
}

} }
#undef OD
''')

@lru_cache(None)
def _projection_module():
  digest = hashlib.sha256(_PROJECTION_CUDA.encode()).hexdigest()[:12]
  return _projection_load_inline('dense_projections_' + digest, cpp_sources=_PROJECTION_CPP,
      cuda_sources=_PROJECTION_CUDA, functions=None, no_implicit_headers=True,
      extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '-std=c++20',
      '-gencode=arch=compute_90a,code=sm_90a', '--expt-relaxed-constexpr', '-DNDEBUG'], verbose=False)

def _proj__structured_zeros(w):
  zero = w == 0
  if int(zero.sum()) > 32:
    return True
  rows = zero.sum(dim=1) * 100 > w.shape[1]
  cols = zero.sum(dim=0) * 100 > w.shape[0]
  return bool(rows.any() | cols.any())

def _proj__linear(x, w, layer):
  """The torch path every backend falls back to: the router's FP32 weights take an FP32 input, the rest stay BF16."""
  return torch.nn.functional.linear(x.float(), w) if layer == 'router' else torch.nn.functional.linear(x, w)

def _proj__correction_plan_safe(bits, escaped):
  zero = bits & 32767 == 0
  if int(zero.sum()) > 32:
    return False
  unsafe = zero | escaped
  rows = unsafe.sum(dim=1) * 100 > bits.shape[1]
  cols = unsafe.sum(dim=0) * 100 > bits.shape[0]
  return not bool(rows.any() | cols.any())

@triton.jit
def _qkv_plane_sum(P, Y, N: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
  i = tl.program_id(0) * B + tl.arange(0, B)
  v = tl.full((B,), 0, tl.float32)
  tl.extra.cuda.gdc_wait()
  for k in tl.static_range(S):
    v += tl.load(P + k * N + i, i < N, other=0).to(tl.float32)
  tl.store(Y + i, v, i < N)

def _proj__sk2_d7_exact(w, base, shift):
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

def _proj__sk2_tileunits(w):
  n, k = w.shape
  t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
  return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def _proj__sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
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

def _proj__sk2_table(comp, n_cfg, R):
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

def _proj__sk2_recode(packed):
  T, U = (packed.shape[0], packed.shape[1])
  code = packed[..., 512:].reshape(T, U, 32, 8).long()
  out = torch.zeros_like(code)
  for w_ in range(2):
    c_ = code[..., w_ * 4:w_ * 4 + 4]
    sa, oa = (c_ >> 3 & 1, c_ & 7)
    sb, ob = (c_ >> 7 & 1, c_ >> 4 & 7)
    out[..., w_ * 4:w_ * 4 + 4] = sa << 7 | oa | sb << 3 | torch.roll(ob, -1, dims=-1) << 4
  return torch.cat([packed[..., :512], out.reshape(T, U, 256).to(torch.uint8)], dim=-1).contiguous()

def _proj__sk2_table_rows(tab, pmax, nesc):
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

def _proj__sk2_compress(w, plan_check=False):
  n, k = w.shape
  tu = _proj__sk2_tileunits(w)
  bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi = bits >> 8
  low = bits & 255
  e71 = hi & 127
  sign = hi >> 7
  base, o = _proj__p0__exponent_window(e71)
  code = sign << 3 | o
  esc = _proj__p0__escapes(e71, base)
  if plan_check:
    original_bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    original_exp = original_bits >> 8 & 127
    if not _proj__correction_plan_safe(original_bits, _proj__p0__escapes(original_exp, base)):
      return None
  if int(esc.sum()) > n * k // _proj__p0_MAX_ESCAPE_DENOMINATOR:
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
  return {'packed': packed, 'base4': base * _proj__p0_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

_proj__p0_EXPONENT_WINDOW = 8

_proj__p0_EXPONENT_VALUES = 128

_proj__p0_MAX_ESCAPE_DENOMINATOR = 200

_proj__p0_BASE4_REPLICATE = 16843009

def _proj__p0__exponent_window(e71):
  hist = torch.bincount(e71.flatten(), minlength=_proj__p0_EXPONENT_VALUES)
  win = torch.stack([hist[b:b + _proj__p0_EXPONENT_WINDOW].sum() for b in range(_proj__p0_EXPONENT_VALUES - _proj__p0_EXPONENT_WINDOW + 1)])
  base = int(win.argmax())
  return (base, (e71 - base).clamp(0, _proj__p0_EXPONENT_WINDOW - 1))

def _proj__p0__escapes(e71, base):
  return (e71 < base) | (e71 > base + _proj__p0_EXPONENT_WINDOW - 1)

def _projection_slice_pack(w, rows_per_cta):
  n, k = w.shape
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi, low = (bits >> 8, bits & 255)
  e71, sign = (hi & 127, hi >> 7)
  base, o = _proj__p0__exponent_window(e71)
  code = (sign << 3 | o).to(torch.uint8)
  esc = _proj__p0__escapes(e71, base)
  if int(esc.sum()) > n * k // _proj__p0_MAX_ESCAPE_DENOMINATOR:
    _PROJECTION_PACK_REPORT['_projection_slice_pack'] = 'if int(esc.sum()) > n * k // _proj__p0_MAX_ESCAPE_DENOMINATOR:'
    return None
  g = code.view(n, k // 8, 8)
  C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
  L = low.to(torch.uint8).contiguous()
  if not _proj__correction_plan_safe(bits, esc):
    _PROJECTION_PACK_REPORT['_projection_slice_pack'] = 'if not _proj__correction_plan_safe(bits, esc):'
    return None
  rows, cols = esc.nonzero(as_tuple=True)
  dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
  wtrue = w[rows, cols].float()
  delta = (wtrue - dec).contiguous()
  if not bool((dec + delta == wtrue).all()):
    _PROJECTION_PACK_REPORT['_projection_slice_pack'] = 'if not bool((dec + delta == wtrue).all()):'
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
  return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * _proj__p0_BASE4_REPLICATE}

def _projection_slice_prepare(weights):
  ext = _projection_module()
  return dict(weights=weights, ext=ext, packed=None if _proj__structured_zeros(weights['unpooler']) else _projection_slice_pack(weights['unpooler'][:1024].contiguous(), 1))

def _projection_slice_run(data, state):
  x, c = (data['x'], data['config'])
  if c['layer'] == 'unpooler' and x.shape[0] == 1 and (c['n'] == 1024) and (state['packed'] is not None):
    p = state['packed']
    out = torch.empty((1, 1024), device=x.device, dtype=torch.bfloat16)
    state['ext'].cg_call(p['L'], p['C'], x.contiguous(), p['tab'], out, p['pmax'], p['base4'], 0)
    return out
  w = state['weights'][c['layer']][:c['n']]
  return _proj__linear(x, w, c['layer'])

def _proj__p1__p0__oc_pack_olayer(weight) -> torch.Tensor:
  columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
  tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
  return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()

def _proj__p1__p0__oc_rl_pack(w: torch.Tensor, rows: int) -> torch.Tensor:
  n, k = w.shape
  col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
  return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()


_proj__c12_ESC_CAP = 32

def _proj__c12_units(w):
  n, k = w.shape
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
  return v.reshape(n // 16, k // 64, 32, 32)

def _proj__to_i16(v):
  return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _proj__to_i32(v):
  return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _proj__c12_bf16_bytes(v):
  r, c = v.shape[:2]
  words = _proj__to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
  return words.view(torch.uint8).view(r, c, 2048)

def _proj__c12_bytes(v, fam):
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
  nib = torch.tensor(fam['nib'], device=dev).long()
  pos = torch.tensor(fam['pos'], device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = _proj__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  er, ec, el, ev = (~inwin).nonzero().unbind(1)
  xor7 = eh[er, ec, el, ev] ^ base
  return (data, base, (er, ec, el, ev, xor7))

def _proj__c12_unpack(data, base, esc, fam):
  r, c = data.shape[:2]
  dev = data.device
  p = data.view(r, c, 3, 32, 16)
  lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
  code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
  nib = torch.tensor(fam['nib'], device=dev).long()
  pos = torch.tensor(fam['pos'], device=dev).long()
  d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
  sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
  val = (sg << 15 | base + d << 8).to(torch.int32) | lo
  er, ec, el, ev, xor7 = esc
  val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
  return val

def _proj__c12_table8(base):
  """The eight exponents base..base+7, one per byte of a signed 64-bit word."""
  t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
  t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
  v = t0 | t1 << 32
  return v - 2 ** 64 if v >= 2 ** 63 else v

_proj__c12_DD = dict(nib=(0, 8, 16, 24, 4, 12, 20, 28), pos=(7, 15, 23, 31, 11, 19, 27, 3), table=lambda base: base * 16843009, key='_proj__p1__p0__NDD_dd_cap2_b_cpssm_')

_proj__c12_32 = dict(nib=(0, 4, 8, 12, 16, 20, 24, 28), pos=(3, 19, 7, 23, 11, 27, 15, 31), table=_proj__c12_table8, key='_proj__p1_cps32_')

def _proj__c12_pack(w, fmt, fam):
  """fmt 0: BF16 bytes; 1: 12-bit codes; 2 / 3: the same for an FP32 matrix split into BF16 hi and lo planes."""
  if fmt in (2, 3):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    mats = [_proj__c12_units(hi), _proj__c12_units(lo)]
  else:
    mats = [_proj__c12_units(w)]
  if fmt in (0, 2):
    data = torch.cat([_proj__c12_bf16_bytes(v) for v in mats], dim=-1).contiguous()
    return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
  parts, tabs, escs = ([], [], [])
  for h, v in enumerate(mats):
    data, base, esc = _proj__c12_bytes(v, fam)
    if not torch.equal(_proj__c12_unpack(data, base, esc, fam), v):
      _PROJECTION_PACK_REPORT[fam['key'] + 'pack_format'] = 'if not torch.equal(_proj__c12_unpack(data, base, esc, fam), v):'
      return None
    parts.append(data)
    tabs.append(fam['table'](base))
    escs.append(esc + (torch.full_like(esc[0], h),))
  esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
  return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _proj__c12_geometry(R, C, rt, wr, wk, ku, s):
  if R % (wr * rt) or C != s * wk * ku:
    return None
  gx = R // (wr * rt)
  return (gx, wr * wk, gx * s * wr * wk)

def _proj__c12_stream(pk, rt, wr, wk, ku, s, fam):
  data = pk['data']
  R, C, B = data.shape
  geo = _proj__c12_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    _PROJECTION_PACK_REPORT[fam['key'] + 'stream'] = 'if geo is None:'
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
  esc = torch.full((G, _proj__c12_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      _PROJECTION_PACK_REPORT[fam['key'] + 'stream'] = 'if int(seq.max()) >= (1 << 14) - 1:'
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _proj__c12_ESC_CAP:
      _PROJECTION_PACK_REPORT[fam['key'] + 'stream'] = 'if int(counts.max()) > _proj__c12_ESC_CAP:'
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _proj__to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _proj__c12_launch(fn, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  return fn(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

_proj__p1__SETTING = (1, 1, 1, 4, 0, 0, 512, 8, 4096, 8192, 1, 8, 16, 1)

_proj__p1__GEOMETRY = (1, 8, 16, 1)

def _proj__p1__stream_prepare(weights):
  state = {'weights': weights, 'plan': None}
  ext = _projection_module()
  packed = _proj__c12_pack(weights['pooler'].contiguous(), _proj__p1__SETTING[0], _proj__c12_32)
  if packed is not None:
    state['plan'] = _proj__c12_stream(packed, _proj__p1__SETTING[2], *_proj__p1__GEOMETRY, _proj__c12_32)
  state['ext'] = ext
  return state

def _proj__p1__stream_kernel_fn(data, state):
  x, c = (data['x'], data['config'])
  w = state['weights'][c['layer']][:c['n']]
  if c['layer'] == 'pooler' and x.shape[0] == 8 and (state['plan'] is not None):
    out = torch.empty((x.shape[0], c['n']), device=x.device, dtype=torch.float32 if c['layer'] == 'router' else torch.bfloat16)
    rc = _proj__c12_launch(state['ext'].cps32_launch, 1 if _POOL_SLIDING[0] else 0, state['plan'], x.contiguous(), out, c['n'], _proj__p1__GEOMETRY)
    if rc:
      raise RuntimeError('stream launch failed: ' + str(rc))
    return out
  return _proj__linear(x, w, c['layer'])

_proj__p1_STREAM_SETTINGS = {'unpooler:16': {'inst': [1, 2, 2, 1, 0, 0, 512, 16, 8192, 4096, 1, 8, 8, 1], 'cfg': [1, 8, 8, 1], 'depth': 1}, 'pooler:16': {'inst': [1, 2, 1, 2, 0, 0, 512, 16, 4096, 8192, 1, 8, 16, 1], 'cfg': [1, 8, 16, 1], 'depth': 2}, 'o:1': {'inst': [1, 1, 1, 4, 0, 0, 512, 1, 8192, 1024, 2, 4, 4, 1], 'cfg': [2, 4, 4, 1], 'depth': 2}}

def _projection_dense_prepare(weights):
  state = dict(weights=weights, p8=_proj__p1__stream_prepare(weights), streams={})
  items = sorted(_proj__p1_STREAM_SETTINGS.items())
  ext = _projection_module()
  for index, (cell, row) in enumerate(items):
    layer = cell.split(':')[0]
    packed = _proj__c12_pack(weights[layer].contiguous(), row['inst'][0], _proj__c12_DD)
    plan = None if packed is None else _proj__c12_stream(packed, row['inst'][2], *row['cfg'], _proj__c12_DD)
    if plan is not None:
      state['streams'][cell] = (index, ext, plan, row['cfg'])
  state['o128'] = (_projection_module(), _proj__p1__p0__oc_pack_olayer(weights['o']))
  state['o256'] = (_projection_module(), _proj__p1__p0__oc_rl_pack(weights['o'], 64))
  return state

_O_EDGE_SLIDING = None
_O_EDGE_CASES = ('128s', '256s')


def _projection_dense_run(data, state):
  x, c = (data['x'], data['config'])
  layer, m, n = (c['layer'], x.shape[0], c['n'])
  plan = state['streams'].get(layer + ':' + str(m))
  if plan is not None:
    index, ext, stream, cfg = plan
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _proj__c12_launch(ext.dd_cap2_b_cpssm_launch, index, stream, x.contiguous(), out, n, cfg)
    if rc:
      raise RuntimeError('coded projection launch failed: ' + str(rc))
    return out
  if layer == 'pooler' and m == 8:
    return _proj__p1__stream_kernel_fn(data, state['p8'])
  if layer == 'o' and 32 < m <= 256:
    ext, w = state['o128' if m <= 128 else 'o256']
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    fn = ext.p0_ol_launch if m <= 128 else ext.rl_launch
    sl = _O_EDGE_SLIDING
    lid = 0 if sl is None else int((('128' if m <= 128 else '256') + ('s' if sl else 'f')) in _O_EDGE_CASES)
    rc = fn(lid, x.contiguous().data_ptr(), w.data_ptr(), out.data_ptr(), m, torch.cuda.current_stream().cuda_stream, 0)
    if rc:
      raise RuntimeError('projection launch failed: ' + str(rc))
    return out
  w = state['weights'][layer][:n]
  return _proj__linear(x, w, layer)

_GM_VARIANTS = [(8, 2, 1, False), (8, 2, 2, False), (16, 1, 1, False), (16, 1, 2, False), (8, 2, 1, True), (8, 2, 2, True), (16, 1, 1, True), (16, 1, 2, True)]

_proj__p2_PLAN = {'qkv_gate': (8, 2), 'pooler': (8, 2)}

def _proj__p2_prep(w):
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
  er, ec = outside.nonzero().unbind(1)
  flip = high7[er, ec] ^ base
  t0 = sum((base + i << 8 * i for i in range(4)))
  t1 = sum((base + 4 + i << 8 * i for i in range(4)))
  return dict(wq=wq, base=base, t0=t0, t1=t1, N=N, K=K, er=er, ec=ec, flip=flip, escapes=int(er.numel()), bytes=T * U * 1536)

def _proj__p2_layout(p, ks):
  """Packed weights in k-split sweep order, with the kernel's three strides."""
  T, U = (p['N'] // 16, p['K'] // 64)
  units = U // ks
  w = p['wq'].view(T, ks, units, 1536).permute(2, 0, 1, 3).reshape(-1)
  return (w.contiguous(), ks * 96, 96, T * ks * 96)

def _proj__p2_pseudo(w):
  N, K = w.shape
  dev = w.device
  c, Rb, kp = (torch.arange(N // 2, device=dev), torch.arange(16, device=dev), torch.arange(K // 8, device=dev))
  rr = 2 * c.view(-1, 1, 1) + (Rb // 8).view(1, -1, 1)
  kk = (kp // 16).view(1, 1, -1) * 128 + (Rb % 8).view(1, -1, 1) * 16 + (kp % 16).view(1, 1, -1)
  rr, kk = torch.broadcast_tensors(rr, kk)
  return w[rr.reshape(-1), kk.reshape(-1)].reshape(N // 2 * 16, K // 8).contiguous()

def _proj__p2_table_flat(w, base, width, R):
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

def _proj__p2_exact_escapes(w, base):
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi = bits >> 8 & 127
  if not _proj__correction_plan_safe(bits, (hi < base) | (hi > base + 7)):
    return False
  escaped = bits[(hi < base) | (hi > base + 7)]
  actual = (escaped << 16).contiguous().view(torch.float32)
  proxy = ((escaped & 33023 | base << 8) << 16).contiguous().view(torch.float32)
  restored = proxy + (actual - proxy)
  return bool(torch.isfinite(actual).all()) and torch.equal(restored.view(torch.int32), actual.view(torch.int32))

def _projection_gemv_prepare(weights):
  st = {'w': weights, 'cells': {}, 'report': {}}
  _projection_module()
  for layer, (ks, dd) in _proj__p2_PLAN.items():
    w = weights[layer].contiguous()
    if _proj__structured_zeros(w):
      st['report'][layer] = 'structured zeros'
      continue
    if w.shape[1] != 8192 or w.shape[0] % 2 or w.shape[0] % 16:
      st['report'][layer] = 'shape guard'
      continue
    p = _proj__p2_prep(_proj__p2_pseudo(w))
    if not _proj__p2_exact_escapes(w, p['base']):
      st['report'][layer] = 'inexact escape correction'
      continue
    torch.cuda.synchronize()
    for R in (1, 2):
      tab, esc, mx, over = _proj__p2_table_flat(w, p['base'], 8, R)
      if not over:
        break
    if over:
      st['report'][layer] = 'escape table overflow for R=1 and R=2'
      continue
    wq, sa, sb, sc = _proj__p2_layout(p, ks)
    st['cells'][layer] = dict(wq=wq, tab=tab, t0=p['t0'], t1=p['t1'], base=p['base'], sa=sa, sb=sb, sc=sc, ks=ks, d=dd, escape_rows=R)
  return st

def _projection_gemv_run(data, state):
  x, cfg = (data['x'], data['config'])
  layer, m, n = (cfg['layer'], cfg['m'], cfg['n'])
  c = state['cells'].get(layer)
  if m == 1 and c is not None and (n == state['w'][layer].shape[0]):
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _projection_module().run(c['wq'], x.contiguous(), c['tab'], 0, out, c['t0'], c['t1'], c['base'], c['sa'], c['sb'], c['sc'], c['ks'], c['d'], _GM_VARIANTS.index((c['ks'], c['d'], c['escape_rows'], layer in ('pooler', 'qkv_gate'))))
    return out
  W = state['w'][layer][:n]
  if layer == 'router':
    return x.float() @ W.T
  return torch.mm(x, W.T)

_SELECTED_SK2_FIRST_VARIANT = 100
_proj__p5__SETTINGS = {'o:32': {'config': [64, 4, 2, 2, 2, 1, 1, 3, True, True, True], 'tile': 32}, 'o:8': {'config': [32, 2, 2, 2, 2, 1, 1, 3, False, True, False], 'tile': 8}}

def _projection_selected_sk2_prepare(weights):
  import hashlib
  ext = _projection_module()
  plans, packs = ({}, {})
  report = {}
  for index, (cell, row) in enumerate(_proj__p5__SETTINGS.items()):
    layer, m = cell.split(':')
    if _proj__structured_zeros(weights[layer]):
      report[cell] = 'structured zeros'
      continue
    rows, nt, nwr, wsk, upw, acc, cl, st, last, d7, mrg = row['config']
    n = 1024 if layer == 'unpooler' and int(m) <= 8 else weights[layer].shape[0]
    if (layer, n) not in packs:
      packs[layer, n] = _proj__sk2_compress(weights[layer][:n].contiguous(), plan_check=True)
    comp = packs[layer, n]
    if comp is None:
      report[cell] = 'compression rejected: escape density or correction safety/exactness'
      continue
    tub = _proj__sk2_recode(comp['packed']) if d7 else comp['packed']
    stream = _proj__sk2_stream(tub, n, rows, nt, nwr, wsk, upw)
    tab, pmax = _proj__sk2_table(comp, n, rows)
    tab, pmax = _proj__sk2_table_rows(tab, pmax, 4 if st >= 4 else st)
    b4 = comp['base4']
    if d7:
      bq = int(b4) & 255
      delta = -(bq % 8)
      if bq + delta < 8:
        delta += 8
      if bq + delta + 7 > 127:
        delta -= 8
      if not _proj__sk2_d7_exact(weights[layer][:n], bq, delta):
        report[cell] = 'D7 exact exponent restoration rejected'
        continue
      b4 = bq | bq + delta << 8
    plans[cell] = (index, stream, tab, pmax, b4, row['tile'])
  return dict(weights=weights, ext=ext, plans=plans, report=report, dummy=torch.zeros(1, dtype=torch.int64, device='cuda'))

def _projection_selected_sk2_run(data, state):
  x, c = (data['x'], data['config'])
  cell = c['layer'] + ':' + str(x.shape[0])
  if cell in state['plans']:
    index, stream, tab, pmax, b4, tile = state['plans'][cell]
    out = torch.empty((x.shape[0], c['n']), device=x.device, dtype=torch.bfloat16)
    state['ext'].sk2(stream, x.contiguous(), out, tab, pmax, b4, x.shape[0], c['n'], x.shape[1], index + _SELECTED_SK2_FIRST_VARIANT, tile, 0, state['dummy'])
    return out
  w = state['weights'][c['layer']][:c['n']]
  return _proj__linear(x, w, c['layer'])

def _proj__backend_fn(x, cfg, state):
  """Run the table's backend for one token tile (x has exactly a tile's rows)."""
  _proj__ctx_bind(x)
  layer, m, n = (cfg['layer'], x.shape[0], cfg['n'])
  name = _projection_backend(layer, m)
  weight = state['weights'][layer][:n]
  expected_k = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
  expected_n = {'qkv_gate': 2304, 'o': 8192, 'pooler': 4096, 'unpooler': 1024 if m <= 8 else 8192, 'router': 256}
  if name is None or state.get(name) is None or x.shape[1] != expected_k.get(layer) or (n != expected_n.get(layer)):
    return torch.nn.functional.linear(x.float(), weight) if layer == 'router' else torch.nn.functional.linear(x, weight)
  if name == 'ag' and (not _proj__K['ag']['has'](state['ag'], (layer, m))):
    return torch.nn.functional.linear(x, weight)
  return _proj__K[name]['kernel_fn'](dict(x=x, config=cfg), state[name])



_proj__CTX_TLS = _CtxThreading.local()

_proj__CTX_API = None

def _proj__ctx_api():
  global _proj__CTX_API
  if _proj__CTX_API is None:
    api = _CtxC.CDLL('libcuda.so.1')
    for name, args in (('cuCtxGetCurrent', [_CtxC.POINTER(_CtxC.c_void_p)]), ('cuCtxGetDevice', [_CtxC.POINTER(_CtxC.c_int)]), ('cuDeviceGet', [_CtxC.POINTER(_CtxC.c_int), _CtxC.c_int]), ('cuDevicePrimaryCtxRetain', [_CtxC.POINTER(_CtxC.c_void_p), _CtxC.c_int]), ('cuCtxSetCurrent', [_CtxC.c_void_p])):
      f = getattr(api, name)
      f.argtypes, f.restype = (args, _CtxC.c_int)
    _proj__CTX_API = api
  return _proj__CTX_API

def _proj__ctx_check(status, op):
  if status:
    raise RuntimeError(f'{op} failed with CUDA driver status {status}')

def _proj__ctx_bind(x):
  index = x.device.index if x.device.index is not None else 0
  if getattr(_proj__CTX_TLS, 'device', None) == index:
    return
  api = _proj__ctx_api()
  ctx = _CtxC.c_void_p()
  _proj__ctx_check(api.cuCtxGetCurrent(_CtxC.byref(ctx)), 'cuCtxGetCurrent')
  cur = _CtxC.c_int(-1)
  if ctx.value:
    _proj__ctx_check(api.cuCtxGetDevice(_CtxC.byref(cur)), 'cuCtxGetDevice')
  if not ctx.value or cur.value != index:
    dev, primary = (_CtxC.c_int(), _CtxC.c_void_p())
    _proj__ctx_check(api.cuDeviceGet(_CtxC.byref(dev), index), 'cuDeviceGet')
    _proj__ctx_check(api.cuDevicePrimaryCtxRetain(_CtxC.byref(primary), dev), 'cuDevicePrimaryCtxRetain')
    _proj__ctx_check(api.cuCtxSetCurrent(primary), 'cuCtxSetCurrent')
  _proj__CTX_TLS.device = index

import ctypes as C, hashlib, threading


from torch.utils.cpp_extension import load_inline

def _project(x, state, role, n):
  if role == 'router':
    return _projection_router_call(x, n, state)
  return _proj_kernel_fn(dict(x=x, config=dict(layer=role, m=x.shape[0], n=n, k=x.shape[1])), state['projections'])


def _projection_reference(x, role, n, state):
  w = state['weights'][role][:n]
  if role != 'router':
    return torch.nn.functional.linear(x, w)
  if x.shape[0] <= 8:
    return torch.nn.functional.linear(x.float(), w)
  hi, lo = state['nb_router_t']
  out = torch.mm(x, hi[:, :n], out_dtype=torch.float32)
  out += torch.mm(x, lo[:, :n], out_dtype=torch.float32)
  return out

def _tile_rows(m):
  """The token tile a row count runs at: its dispatch row's size, or m itself above the last row."""
  return layer_plan(m).max_tokens if m <= DISPATCH[-1].max_tokens else m

def _rows_alloc(rows, width, dtype, device):
  """[rows, width] whose storage holds the tile's rows, so a padded consumer reads it in place."""
  return torch.empty((_tile_rows(rows), width), dtype=dtype, device=device)[:rows]

def _tile_view(x, tile):
  """x as [tile, K] over its own storage when that storage holds tile rows from x's offset, else None."""
  if not x.is_contiguous() or x.untyped_storage().nbytes() < (x.storage_offset() + tile * x.shape[1]) * x.element_size():
    return None
  return x.as_strided((tile, x.shape[1]), (x.shape[1], 1))

def _projection_tile(x, cfg, state):
  m = x.shape[0]
  tile = layer_plan(m).max_tokens
  if tile == 160 and cfg['layer'] == 'qkv_gate':
    tile = 256
  if tile == 64 and cfg['layer'] == 'qkv_gate':
    tile = 128
  n = cfg['n']
  if m == tile:
    return _proj__backend_fn(x, dict(cfg, m=m), state)
  backend = _projection_backend(cfg['layer'], m)
  if backend == 'vjeux' or (backend == 'ext_dense8' and cfg['layer'] == 'o' and 32 < m) or (backend == 'chenwainuo' and tile in (64, 160) and cfg['layer'] != 'qkv_gate'):
    return _proj__backend_fn(x, dict(cfg, m=m), state)
  view = _tile_view(x, tile)
  if view is not None:
    padded = view
  elif tile == 256:
    padded = _padded_rows((cfg['layer'], tile), x, tile)
  else:
    padded = torch.empty((tile, x.shape[1]), dtype=x.dtype, device=x.device)
    padded[:m].copy_(x)
    padded[m:].zero_()
  out = _proj__backend_fn(padded, dict(cfg, m=tile), state)
  return out[:m]

def _proj_kernel_fn(data, state):
  x, cfg = (data['x'], data['config'])
  role, n, m = (cfg['layer'], cfg['n'], x.shape[0])
  expected_k = dict(qkv_gate=8192, o=1024, pooler=8192, unpooler=4096, router=8192)
  expected_n = dict(qkv_gate=2304, o=8192, pooler=4096, unpooler=1024 if m <= 8 else 8192, router=256)
  if m < 1 or x.shape[1] != expected_k.get(role) or n != expected_n.get(role):
    return _projection_reference(x, role, n, state)
  if role == 'router' and state['router_subnormal_weights']:
    return _projection_reference(x, role, n, state)
  if m <= 256:
    return _projection_tile(x, cfg, state)
  if role != 'router':
    return torch.nn.functional.linear(x, state['weights'][role][:n])
  return torch.cat([_projection_tile(x[i:i + 256], cfg, state) for i in range(0, m, 256)], dim=0)

def _st_wcat(weights):
  r"""[pooler | router hi | router lo] as one BF16 [4608, 8192] matrix: the router's FP32 rows split exactly into two
  BF16 planes (hi = round(w), lo = round(w - hi)), so one GEMM gives the pooler and both router products."""
  r = weights['router'].float()
  hi = r.to(torch.bfloat16)
  lo = (r - hi.float()).to(torch.bfloat16)
  return torch.cat([weights['pooler'].to(torch.bfloat16), hi, lo], 0).contiguous()

class _StLt:
  r"""One cuBLASLt plan for the stacked GEMM, FP32 out, pinned by (mode, tile, custom option, cluster shape); plans are
  made per token count on first use (host-side only). Mode 'tn' reads W as stored; 'rownn' reads W transposed."""

  def __init__(self, w, pin):
    import ctypes as C
    self.C, (self.mode, self.tile, self.custom, self.cluster) = (C, pin)
    for name in ('libcublasLt.so.13', 'libcublasLt.so.12', 'libcublasLt.so'):
      try:
        self.lib = C.CDLL(name)
        break
      except OSError:
        pass
    P, I, SZ = (C.c_void_p, C.c_int, C.c_size_t)
    for k, v in {'cublasLtCreate': [C.POINTER(P)], 'cublasLtMatmulDescCreate': [C.POINTER(P), I, I], 'cublasLtMatmulDescSetAttribute': [P, I, P, SZ], 'cublasLtMatrixLayoutCreate': [C.POINTER(P), I, C.c_uint64, C.c_uint64, C.c_int64], 'cublasLtMatrixLayoutSetAttribute': [P, I, P, SZ], 'cublasLtMatmul': [P] * 12 + [P, P, SZ, P], 'cublasLtMatmulAlgoInit': [P, I, I, I, I, I, I, I, P], 'cublasLtMatmulAlgoConfigSetAttribute': [P, I, P, SZ], 'cublasLtMatmulAlgoCheck': [P, P, P, P, P, P, P, P]}.items():
      f = getattr(self.lib, k)
      f.argtypes, f.restype = (v, I)
    self.h, self.d = (P(), P())
    self.ok(self.lib.cublasLtCreate(C.byref(self.h)))
    self.ok(self.lib.cublasLtMatmulDescCreate(C.byref(self.d), 68, 0))
    op = I(1 if self.mode == 'tn' else 0)
    self.ok(self.lib.cublasLtMatmulDescSetAttribute(self.d, 3, C.byref(op), C.sizeof(op)))
    self.w = w if self.mode == 'tn' else w.t().contiguous()
    self.n, self.k = w.shape
    self.plans, self.ab = ({}, (C.c_float(1), C.c_float(0)))
    self.ws = torch.empty(64 << 20, dtype=torch.uint8, device=w.device)

  def ok(self, s):
    if s:
      raise RuntimeError(f'stacked cuBLASLt status {s}')

  def plan(self, m):
    C, n, k = (self.C, self.n, self.k)
    specs = ((k, n, k, 14), (k, m, k, 14), (n, m, n, 0)) if self.mode == 'tn' else ((m, k, k, 14), (k, n, n, 14), (m, n, n, 0))
    lay = []
    for rows, cols, ld, t in specs:
      d = C.c_void_p()
      self.ok(self.lib.cublasLtMatrixLayoutCreate(C.byref(d), t, rows, cols, ld))
      if self.mode != 'tn':
        o = C.c_int(1)
        self.ok(self.lib.cublasLtMatrixLayoutSetAttribute(d, 1, C.byref(o), C.sizeof(o)))
      lay.append(d)
    algo = (C.c_uint64 * 8)()
    self.ok(self.lib.cublasLtMatmulAlgoInit(self.h, 68, 0, 14, 14, 0, 0, 66, C.byref(algo)))
    for attr, ct, v in ((1, C.c_uint32, self.tile), (2, C.c_int32, 1), (3, C.c_uint32, 0), (4, C.c_uint32, 0), (5, C.c_uint32, self.custom), (6, C.c_uint32, 35), (8, C.c_uint16, self.cluster)):
      val = ct(v)
      self.ok(self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(val), C.sizeof(val)))
    heur = (C.c_uint64 * 16)()
    self.ok(self.lib.cublasLtMatmulAlgoCheck(self.h, self.d, lay[0], lay[1], lay[2], lay[2], C.byref(algo), C.byref(heur)))
    return (lay, algo)

  def __call__(self, x):
    C, m = (self.C, x.shape[0])
    if m not in self.plans:
      self.plans[m] = self.plan(m)
    (a, b, c), algo = self.plans[m]
    out = torch.empty((m, self.n), dtype=torch.float32, device=x.device)
    pa, pb = (self.w.data_ptr(), x.data_ptr()) if self.mode == 'tn' else (x.data_ptr(), self.w.data_ptr())
    P = C.c_void_p
    self.ok(self.lib.cublasLtMatmul(self.h, self.d, C.byref(self.ab[0]), P(pa), a, P(pb), b, C.byref(self.ab[1]), P(out.data_ptr()), c, P(out.data_ptr()), c, C.byref(algo), P(self.ws.data_ptr()), self.ws.numel(), P(torch.cuda.current_stream().cuda_stream)))
    return out

_PROJECTION_STACK_PIN = ('tn', 183, 4, 2)

def _st_lt_make(w):
  """The pinned plan, self-tested at 256 tokens in prepare; None (the default cuBLAS pick) if it fails."""
  global _PROJECTION_STACK_PIN_REASON
  _PROJECTION_STACK_PIN_REASON = 'no stacked pin selected'
  if _PROJECTION_STACK_PIN is None:
    return None
  try:
    lt = _StLt(w, _PROJECTION_STACK_PIN)
    g = torch.Generator(device=w.device).manual_seed(4608)
    x = torch.randn((256, w.shape[1]), generator=g, device=w.device).to(torch.bfloat16)
    ref = x.float() @ w.float().T
    if not float((lt(x) - ref).norm()) <= 0.0001 * float(ref.norm()):
      raise RuntimeError('self-test')
    _PROJECTION_STACK_PIN_REASON = 'explicit stacked pin; self-test passed'
    return lt
  except Exception as error:
    _PROJECTION_STACK_PIN_REASON = type(error).__name__ + ': ' + str(error)[:240]
    print(f'stacked pin unavailable: {str(error)[:200]}', flush=True)
    return None

_PADDED = {}


def _padded_rows(key, x, tile):
  """x in the first rows of a persistent zero-padded (tile, width) buffer, one per role and tile."""
  m = x.shape[0]
  key = key + (x.shape[1], x.dtype, x.device)
  entry = _PADDED.get(key)
  if entry is None:
    entry = _PADDED[key] = [torch.zeros((tile, x.shape[1]), dtype=x.dtype, device=x.device), 0]
  buf, used = entry
  buf[:m].copy_(x)
  if used > m:
    buf[m:used].zero_()
  entry[1] = m
  return buf



_KJST_CU = (r'''#define DBG 0
// Forms of wgmma and stmatrix follow chenwainuo's rq kernel (Apache-2.0, via keell0renz/muse-open-kernel-challenge); the block design was read from cuBLAS's kernels.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct alignas(64) Tm { unsigned long long v[16]; };
struct P { unsigned long long* prof; const uint8_t* Wp; uint32_t* flag; int KC, NBX, MT, pat, ms; float* o32; int ldo; };
__device__ __forceinline__ uint64_t dsc(uint32_t a) { return (uint64_t)((a & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ uint64_t dsct(uint32_t a) { return (uint64_t)((a & 0x3FFFFu) >> 4) | ((uint64_t)0x200 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ uint32_t pk(float lo, float hi) { uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ void stm(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) { asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory"); }
__device__ __forceinline__ void poll(uint32_t b, uint32_t ph) { asm volatile("{\n.reg .pred q;\nKJ_P_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra.uni KJ_P_%=;\n}\n" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void polls(uint32_t b, uint32_t ph) { asm volatile("{\n.reg .pred q;\nKJ_S_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1, 50000;\n@!q bra.uni KJ_S_%=;\n}\n" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void tile(int lane, uint32_t d, unsigned long long t, int c0, int c1, uint32_t b) {
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %5, 0;\n@q cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n}\n" :: "r"(d), "l"(t), "r"(c0), "r"(c1), "r"(b), "r"(lane) : "memory");
}
__device__ __forceinline__ void bulk(int lane, uint32_t d, unsigned long long s, uint32_t n, uint32_t b) {
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n}\n" :: "r"(d), "l"(s), "r"(n), "r"(b), "r"(lane) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q)); return q; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(q)); return q; }
__device__ __forceinline__ void tileh(int lane, uint32_t d, unsigned long long t, int c0, int c1, uint32_t b, uint64_t pol) {
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %5, 0;\n@q cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %6;\n}\n" :: "r"(d), "l"(t), "r"(c0), "r"(c1), "r"(b), "r"(lane), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulkh(int lane, uint32_t d, unsigned long long s, uint32_t n, uint32_t b, uint64_t pol) {
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %5;\n}\n" :: "r"(d), "l"(s), "r"(n), "r"(b), "r"(lane), "l"(pol) : "memory");
}
#define HB(l, d, s, n, b) do { if constexpr ((FL & 1073741824) != 0) bulkh(l, d, s, n, b, pol_first()); else bulk(l, d, s, n, b); } while (0)
#define HX(l, d, t, c0, c1, b) do { if constexpr ((FL & 1073741824) != 0) tileh(l, d, t, c0, c1, b, pol_last()); else tile(l, d, t, c0, c1, b); } while (0)
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t opq(uint32_t v) { uint32_t o; asm volatile("mov.u32 %0, %1;\n" : "=r"(o) : "r"(v)); return o; }
#ifndef DBG
#define DBG 0
#endif
template <int ROLE> __device__ __forceinline__ void dly_stage() { if constexpr (DBG / 10 == 1 && DBG % 10 == ROLE) { const unsigned long long t_ = clock64(); while (clock64() - t_ < 400) {} } }
template <int ROLE> __device__ __forceinline__ void dly_start() { if constexpr (DBG / 10 == 2 && DBG % 10 == ROLE) { const unsigned long long t_ = clock64(); while (clock64() - t_ < 60000) {} } }
template <int V> __device__ __forceinline__ uint32_t opc() { uint32_t o; asm volatile("mov.u32 %0, %1;\n" : "=r"(o) : "n"(V)); return o; }
__device__ __forceinline__ unsigned long long opl(unsigned long long v) { unsigned long long o; asm volatile("mov.u64 %0, %1;\n" : "=l"(o) : "l"(v)); return o; }
template <int NT> __device__ __forceinline__ void wgsb(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
template <int NT> __device__ __forceinline__ void wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
template <> __device__ __forceinline__ void wgsb<144>(float (&D)[72], uint64_t da, uint64_t db, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\nwgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 1;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71])
    : "l"(da), "l"(db), "r"(scd));
}
template <> __device__ __forceinline__ void wgss<144>(float (&D)[72], uint64_t da, uint64_t db, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\nwgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]), "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71])
    : "l"(da), "l"(db), "r"(scd));
}

template <> __device__ __forceinline__ void wgsb<128>(float (&D)[64], uint64_t da, uint64_t db, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 1;\n}\n"
'''
    + _SHARED_SOURCE_13
    + r'''    : "l"(da), "l"(db), "r"(scd));
}
template <> __device__ __forceinline__ void wgss<128>(float (&D)[64], uint64_t da, uint64_t db, int scd) {
'''
    + _SHARED_SOURCE_6
    + r'''template <int NT, int ST, int FL, int G>
__device__ __forceinline__ void consumer(const P& p, const Tm& tx, const Tm& to, const Tm& tw, const Tm& t8, const Tm& tz, const Tm& tr, uint32_t sb0, uint32_t kc0, uint32_t nb0, uint32_t mb0, uint32_t tid0, unsigned long long to0, unsigned long long t80, unsigned long long tz0c, unsigned long long t60c, unsigned long long st1, unsigned long long cc0, unsigned long long pr0, unsigned long long o320, unsigned long long ld0) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NW = (FL & 524288) ? 2 : 1, GAP = (FL & 4194304) ? 1 : (FL & 8388608) ? 2 : (FL & 16777216) ? 3 : 0;
  constexpr int WB = NT * 128, XB = 8192 * NW, SB = WB + XB, NH = NT / 64; constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0; constexpr bool KS2 = (FL & 131072) != 0; (void)KM;
  {
    const uint32_t sb2 = opq(sb0); const int tidc = (int)opq(tid0), nbc = (int)opq(nb0), mbc = (int)opq(mb0); const unsigned long long toc = opl(to0), t8c = opl(t80);
    const uint32_t full = sb2, empty = sb2 + 8 * ST, ring = sb2 + 1024, slab = NW == 2 ? ring + ST * SB : ring;
    float D[NT / 2];
    const int RN = (int)opq(kc0);
    const uint64_t da0 = dsc(ring + WB + G * 8192), db0 = KM ? dsc(ring) : dsct(ring);
    const int KCc = RN;
    int slot = (int)opc<0>(), prev = (int)opc<ST - 1>(); uint32_t ph = opc<0>();
    dly_start<0>();
#pragma unroll 1
    for (int s_ = (int)opc<0>(); s_ < KCc; s_++) {
      dly_stage<0>();
      if constexpr (FL & 512) polls(full + 8 * slot, ph); else poll(full + 8 * slot, ph);
      if constexpr (G == 1 && GAP > 0) {
        if (s_ + GAP < KCc) { const int sg = slot + GAP; poll(full + 8 * (sg >= ST ? sg - ST : sg), sg >= ST ? (ph ^ 1) : ph); }
      }
#pragma unroll
      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");
      if constexpr (!(FL & 64)) {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint64_t da = da0 + (uint32_t)(slot * (SB >> 4)), db = db0 + (uint32_t)(slot * (SB >> 4));
      if constexpr (KM) {
        wgss<NT>(D, da, db, s_);
        wgss<NT>(D, da + 2, db + 2, 1);
        wgss<NT>(D, da + 4, db + 4, 1);
        wgss<NT>(D, da + 6, db + 6, 1);
      } else {
        wgsb<NT>(D, da, db, s_);
        wgsb<NT>(D, da + 2, db + 0x80, 1);
        wgsb<NT>(D, da + 4, db + 0x100, 1);
        wgsb<NT>(D, da + 6, db + 0x180, 1);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      }
      if (s_) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, %2;\n@q mbarrier.arrive.shared::cta.b64 _, [%1];\n}\n" :: "r"(tidc), "r"(empty + 8 * prev), "n"(G * 128) : "memory");
      prev = slot;
      if (slot == ST - 1) { slot = 0; ph ^= 1; } else slot++;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(D[i]) :: "memory");
    unsigned long long t2 = 0, c2 = 0;
    if constexpr (FL & (16 | 268435456)) { t2 = gt(); c2 = clock64(); }
    if constexpr (KS2 && (FL & 64)) asm volatile("ret;\n");
    if constexpr (KS2) poll(sb2 + 8 * 2 * ST, 0);
    if constexpr ((FL & 65536) != 0) {
      const int lane = tidc & 31, w = (tidc >> 5) & 3;
      const int r0 = mbc * 64 * NW + G * 64 + w * 16 + (lane >> 2), c0 = nbc * NT + 2 * (lane & 3);
      const int ldo = (int)opl(ld0); float* o0 = (float*)opl(o320) + (size_t)r0 * ldo + c0; float* o1 = o0 + (size_t)8 * ldo;
#pragma unroll
      for (int j = 0; j < NT / 8; j++) {
        if constexpr (KS2) {
          asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(o0 + 8 * j), "f"(D[4 * j]), "f"(D[4 * j + 1]) : "memory");
          asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(o1 + 8 * j), "f"(D[4 * j + 2]), "f"(D[4 * j + 3]) : "memory");
        } else {
          *reinterpret_cast<float2*>(o0 + 8 * j) = make_float2(D[4 * j], D[4 * j + 1]);
          *reinterpret_cast<float2*>(o1 + 8 * j) = make_float2(D[4 * j + 2], D[4 * j + 3]);
        }
      }
    } else if constexpr (FL & 1048576) {
      const int lane = tidc & 31, w = (tidc >> 5) & 3, j = lane >> 3, rr = lane & 7;
      const uint32_t aL = (((rr * 9) ^ j) << 4), aH = (((rr * 9) ^ (j + 4)) << 4);
      const uint32_t sl = slab + G * 0x8000;
      const int m0 = mbc * 64 * NW + G * 64;
#pragma unroll
      for (int h = 0; h < NH; h++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
          const uint32_t b_ = sl + h * 0x2000 + (w * 16 + a * 8) * 128; const int o = h * 32 + 2 * a;
          stm(b_ + aL, pk(D[o], D[o + 1]), pk(D[o + 4], D[o + 5]), pk(D[o + 8], D[o + 9]), pk(D[o + 12], D[o + 13]));
          stm(b_ + aH, pk(D[o + 16], D[o + 17]), pk(D[o + 20], D[o + 21]), pk(D[o + 24], D[o + 25]), pk(D[o + 28], D[o + 29]));
        }
      }
      if constexpr ((NT % 64) != 0) {
#pragma unroll
        for (int g = 0; g < (NT % 64) / 8; g++) {
#pragma unroll
          for (int a = 0; a < 2; a++) {
            const uint32_t b_ = sl + (NH + g) * 0x2000 + (w * 16 + a * 8) * 128; const int o = NH * 32 + 2 * a + 4 * g;
            asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};\n" :: "r"(b_ + aL), "r"(pk(D[o], D[o + 1])) : "memory");
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, %1;\n" :: "r"(2 + G), "n"(128) : "memory");
      const unsigned long long tzc = opl(tz0c);
      const int issue = (tidc & 127);
#pragma unroll
      for (int h = 0; h < NH; h++) {
        if constexpr (KS2 && !(FL & 262144)) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(tzc), "r"(nbc * NT + h * 64), "r"(m0), "r"(sl + h * 0x2000), "r"(issue) : "memory");
        else asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(tzc), "r"(nbc * NT + h * 64), "r"(m0), "r"(sl + h * 0x2000), "r"(issue) : "memory");
      }
      if constexpr ((NT % 64) != 0) {
        const unsigned long long t6c = opl(t60c);
#pragma unroll
        for (int g = 0; g < (NT % 64) / 8; g++) {
          if constexpr (KS2 && !(FL & 262144)) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(t6c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0), "r"(sl + (NH + g) * 0x2000), "r"(issue) : "memory");
          else asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(t6c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0), "r"(sl + (NH + g) * 0x2000), "r"(issue) : "memory");
        }
      }
    } else {
    const int lane = tidc & 31, w = (tidc >> 5) & 3, j = lane >> 3, rr = lane & 7;
    const uint32_t base = slab + G * 0x4000 + w * 0x400, aL = (((rr * 9) ^ j) << 4), aH = (((rr * 9) ^ (j + 4)) << 4);
    const int m0 = mbc * 64 * NW;
#pragma unroll
    for (int h = 0; h < NH; h++) {
      const int dh = h * 32, c0 = nbc * NT + h * 64;
#pragma unroll
      for (int a = 0; a < 2; a++) {
        const uint32_t b_ = base + a * 0x1000 + h * 0x2000; const int o = dh + 2 * a;
        stm(b_ + aL, pk(D[o], D[o + 1]), pk(D[o + 4], D[o + 5]), pk(D[o + 8], D[o + 9]), pk(D[o + 12], D[o + 13]));
        stm(b_ + aH, pk(D[o + 16], D[o + 17]), pk(D[o + 20], D[o + 21]), pk(D[o + 24], D[o + 25]), pk(D[o + 28], D[o + 29]));
        if constexpr (FL & 1024) asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); else asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if constexpr (KS2 && !(FL & 262144)) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(toc), "r"(c0), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");
        else if constexpr (!(FL & 33554432)) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(toc), "r"(c0), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");
      }
    }
    if constexpr ((NT % 64) != 0) {
#pragma unroll
      for (int g = 0; g < (NT % 64) / 8; g++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
          const uint32_t b_ = base + a * 0x1000 + (NH + g) * 0x2000; const int o = NH * 32 + 2 * a + 4 * g;
          asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};\n" :: "r"(b_ + aL), "r"(pk(D[o], D[o + 1])) : "memory");
          if constexpr (FL & 1024) asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); else asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          if constexpr (KS2 && !(FL & 262144)) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(t8c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");
          else asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(t8c), "r"(nbc * NT + NH * 64 + g * 8), "r"(m0 + G * 64 + w * 16 + a * 8), "r"(b_), "r"(lane) : "memory");
        }
      }
    }
    }
    if constexpr (FL & (16 | 268435456)) {
      if (tidc == 0) { const unsigned long long t3 = gt(); unsigned long long* o = (unsigned long long*)pr0 + opq(blockIdx.x) * 32; o[0] = st1; o[1] = t2; o[2] = c2; o[3] = t3; unsigned sm_; asm("mov.u32 %0, %%smid;" : "=r"(sm_)); o[4] = sm_; o[5] = cc0; }
    }
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("ret;\n");
  }
#endif
}
template <int NT, int ST, int FL>
__global__ void __launch_bounds__((FL & 524288) ? 384 : 256, 1) kj(const P p, const __grid_constant__ Tm tx, const __grid_constant__ Tm to, const __grid_constant__ Tm tw, const __grid_constant__ Tm t8, const __grid_constant__ Tm tz, const __grid_constant__ Tm tr, const __grid_constant__ Tm t6) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NW = (FL & 524288) ? 2 : 1, T0 = 128 * NW;
  constexpr int WB = NT * 128, XB = 8192 * NW, SB = WB + XB, NH = NT / 64; constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0; (void)KM;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int tid = threadIdx.x, cta = blockIdx.x;
  const int mb = cta & (p.MT - 1), nb0_ = cta >> p.ms;
  constexpr bool KS2 = (FL & 131072) != 0;
  const int ks = KS2 ? (nb0_ & 1) : 0, nb = KS2 ? (nb0_ >> 1) : nb0_;
  if constexpr (FL & 2) {
    if (tid == T0) {
      const int kh = KS2 ? ks * (p.KC / 2) : 0;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;\n" :: "r"(sb) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(sb), "r"(WB + XB) : "memory");
      HB(0, sb + 1024, (unsigned long long)p.Wp + (unsigned long long)nb * WB + (unsigned long long)kh * p.NBX * WB, WB, sb);
      HX(0, sb + 1024 + WB, (unsigned long long)&tx, kh * 64, mb * 64 * NW, sb);
#pragma unroll 1
      for (int i = 1; i < 2 * ST + 1; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sb + 8 * i), "r"((i >= ST && i < 2 * ST) ? NW : 1) : "memory");
    }
  } else {
#pragma unroll 1
  for (int i = 0; i < 2 * ST + 1; i++) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, %3;\n@q mbarrier.init.shared::cta.b64 [%1], %2;\n}\n" :: "r"(tid), "r"(sb + 8 * i), "r"((i >= ST && i < 2 * ST) ? NW : 1), "n"(T0) : "memory");
  }
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, %1;\n@q fence.mbarrier_init.release.cluster;\n}\n" :: "r"(tid), "n"(T0) : "memory");
  unsigned long long st0 = 0, cc00 = 0;
  if constexpr (FL & (16 | 134217728)) { st0 = gt(); cc00 = clock64(); }
  if constexpr (FL & 4096) {
    if (tid == T0) {
      constexpr int EN = (FL & 16384) ? ST : 1;
      const int kh = KS2 ? ks * (p.KC / 2) : 0;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll
      for (int e = ((FL & 2) ? 1 : 0); e < EN; e++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(sb + 8 * e), "r"(WB + XB) : "memory");
        HB(0, sb + 1024 + e * SB, (unsigned long long)p.Wp + (unsigned long long)nb * WB + (unsigned long long)(kh + e) * p.NBX * WB, WB, sb + 8 * e);
        HX(0, sb + 1024 + e * SB + WB, (unsigned long long)&tx, (kh + e) * 64, mb * 64 * NW, sb + 8 * e);
      }
    }
  }
  __syncthreads();
  const uint32_t sb0 = opq(sb), kc0 = opq(KS2 ? p.KC / 2 : p.KC), ko0 = opq(ks * (p.KC / 2) * 64), nb0 = opq(nb), mb0 = opq(mb), tid0 = opq(tid);
  const unsigned long long tw0 = opl((unsigned long long)&tw), tx0 = opl((unsigned long long)&tx), wp0 = opl((unsigned long long)p.Wp), nx0 = opl((unsigned long long)p.NBX), to0 = opl((unsigned long long)&to), t80 = opl((unsigned long long)&t8), t60 = opl((unsigned long long)&t6), tz0 = opl((unsigned long long)&tz), tr0 = opl((unsigned long long)&tr), fl0 = opl((unsigned long long)(p.flag + (nb * p.MT + mb) * 16)), ks0 = opl(ks), st1 = opl(st0), cc0 = opl(cc00), pr0 = opl((unsigned long long)p.prof), o320 = opl((unsigned long long)p.o32), ld0 = opl((unsigned long long)p.ldo);
  asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %0, %1;\n@q bra.uni KJ_LOAD;\n}\n" :: "r"(tid0), "n"(T0) : "memory");
  if constexpr (NW == 2) asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %0, 128;\n@q bra.uni KJ_C1;\n}\n" :: "r"(tid0) : "memory");
  consumer<NT, ST, FL, 0>(p, tx, to, tw, t8, tz, tr, sb0, kc0, nb0, mb0, tid0, to0, t80, tz0, t60, st1, cc0, pr0, o320, ld0);
  if constexpr (NW == 2) {
    asm volatile("KJ_C1:\n");
    consumer<NT, ST, FL, 1>(p, tx, to, tw, t8, tz, tr, sb0, kc0, nb0, mb0, tid0, to0, t80, tz0, t60, st1, cc0, pr0, o320, ld0);
  }
  asm volatile("KJ_LOAD:\n{\n.reg .pred q;\nsetp.ge.s32 q, %0, %1;\n@q bra.uni KJ_LX;\nsetp.ge.s32 q, %0, %2;\n@q bra.uni KJ_LW;\nsetp.ge.s32 q, %0, %3;\n@q bra.uni KJ_LV;\n}\n" :: "r"(tid0), "n"(T0 + 96), "n"(T0 + 64), "n"(T0 + 32) : "memory");
  {
    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0);
    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;
    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();
    dly_start<1>();
#pragma unroll 1
    for (int s_ = (int)opc<0>(); s_ < ((FL & 2097152) ? 0 : RN); s_++) {
      dly_stage<1>();
      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }
      const bool wr = !(FL & 8) || fr, xr = !(FL & 4) || fr; const uint32_t wbv = opc<WB>(), xbv = opc<XB>();
      if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1)))
      asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, %3;\n@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %2;\n}\n" :: "r"(tidl), "r"(full + 8 * slot), "r"((wr ? wbv : 0u) + (xr ? xbv : 0u)), "n"(T0) : "memory");
      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;
    }
    asm volatile("ret;\n");
  }
  asm volatile("KJ_LV:\n");
  {
    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), n0 = (int)opq(nb0) * NT; const unsigned long long twl = opl(tw0), wps = opl(nx0) * WB; unsigned long long wpa = opl(wp0) + (unsigned long long)opq(nb0) * WB + (unsigned long long)(opq(ko0) / 64) * wps;
    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;
    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();
    dly_start<2>();
#pragma unroll 1
    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {
      dly_stage<2>();
      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }
      if constexpr (FL & 2097152) { const uint32_t tb_ = opc<SB>(); asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, 0;\n@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %2;\n}\n" :: "r"(ll), "r"(full + 8 * slot), "r"(tb_) : "memory"); }
      if (!(FL & 8) || fr) {
        if constexpr ((FL & 32768) != 0) { if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) HB(ll, ring + slot * SB, wpa, WB, full + 8 * slot); wpa += wps; }
        else if (!((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) { if constexpr (KM) tile(ll, ring + slot * SB, twl, ko + s_ * 64, n0, full + 8 * slot); else tile(ll, ring + slot * SB, twl, n0, ko + s_ * 64, full + 8 * slot); }
      }
      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;
    }
    asm volatile("ret;\n");
  }
  asm volatile("KJ_LW:\n");
  if constexpr (KS2) {
    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31; const uint32_t ring = sb1 + 1024, zs = ring + ST * SB;
    uint32_t* fl = (uint32_t*)opl(fl0); const uint32_t z0 = opc<0>(), o1 = opc<1>();
    dly_start<3>();
#if DBG != 3
    if (opl(ks0) == 0) {
      if constexpr ((FL & 65536) != 0) {
        const int n0z = (int)opq(nb0) * NT, m0z = (int)opq(mb0) * 64 * NW, zl = (int)opl(ld0); float* const zo = (float*)opl(o320);
#pragma unroll 4
        for (int i = ll; i < 64 * NW * (NT / 4); i += 32) {
          const int r = i / (NT / 4), c = (i % (NT / 4)) * 4;
          *reinterpret_cast<float4*>(zo + (size_t)(m0z + r) * zl + n0z + c) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      } else {
#if DBG != 4
#pragma unroll
      for (int it = 0; it < 16; it++) asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(zs + it * 512 + ll * 16), "r"(z0) : "memory");
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if DBG != 1 && DBG != 4
      const unsigned long long tzl = opl(tz0), trl = opl(tr0); const int n0 = (int)opq(nb0) * NT, m0 = (int)opq(mb0) * 64 * NW;
#pragma unroll
      for (int g = 0; g < NW; g++)
#pragma unroll
      for (int h = 0; h < NH; h++) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(tzl), "r"(n0 + h * 64), "r"(m0 + g * 64), "r"(zs), "r"(ll) : "memory");
#if DBG != 2
      if constexpr ((NT % 64) != 0) asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %4, 0;\n@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n@q cp.async.bulk.commit_group;\n}\n" :: "l"(trl), "r"(n0 + NH * 64), "r"(m0), "r"(zs), "r"(ll) : "memory");
#endif
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
      }
      if (ll == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(fl), "r"(o1) : "memory");
    } else {
      if (ll == 0) {
        uint32_t f = 0;
        for (;;) { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(f) : "l"(fl) : "memory"); if (f) break; __nanosleep(128); }
        asm volatile("st.global.u32 [%0], %1;\n" :: "l"(fl), "r"(z0) : "memory");
      }
    }
#endif
    asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %0, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%1];\n}\n" :: "r"(ll), "r"(sb1 + 8 * 2 * ST) : "memory");
    asm volatile("ret;\n");
  }
  {
    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), n0 = (int)opq(nb0) * NT + 64; const unsigned long long twl = opl(tw0);
    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;
    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();
    dly_start<2>();
#pragma unroll 1
    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {
      dly_stage<2>();
      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }
      if constexpr (!KM && !(FL & 32768) && NT >= 128) { if (!(FL & 8) || fr) tile(ll, ring + slot * SB + 8192, twl, n0, ko + s_ * 64, full + 8 * slot); }
      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;
    }
    asm volatile("ret;\n");
  }
  asm volatile("KJ_LX:\n");
  {
    const uint32_t sb1 = opq(sb0); const int tidl = (int)opq(tid0), ll = tidl & 31, RN = (int)opq(kc0), ko = (int)opq(ko0), m0 = (int)opq(mb0) * 64 * NW; const unsigned long long txl = opl(tx0);
    const uint32_t full = sb1, empty = sb1 + 8 * ST, ring = sb1 + 1024; (void)ring; (void)ll;
    int slot = (int)opc<0>(); uint32_t pe = opc<1>(); int fr = (int)opc<1>();
    dly_start<4>();
#pragma unroll 1
    for (int s_ = (int)opc<0>(); s_ < RN; s_++) {
      dly_stage<4>();
      if (!fr) { if constexpr (FL & 256) polls(empty + 8 * slot, pe); else poll(empty + 8 * slot, pe); }
      if ((!(FL & 4) || fr) && !((FL & 4096) && s_ < ((FL & 16384) ? ST : 1))) HX(ll, ring + slot * SB + WB, txl, ko + s_ * 64, m0, full + 8 * slot);
      if (slot == ST - 1) { slot = 0; pe ^= 1; fr = 0; } else slot++;
    }
  }
#endif
}
typedef CUresult (*EncF)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncF enc = nullptr;
static int mkmap(Tm& t, void* ptr, long inner, long outer, int box0, int box1, int l2p) {
  if (!enc) {
    void* fn = nullptr; cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (EncF)fn;
  }
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer}, strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {(cuuint32_t)box0, (cuuint32_t)box1}, estr[2] = {1, 1};
  return enc((CUtensorMap*)&t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, (CUtensorMapL2promotion)l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int FL>
static int go(torch::Tensor Fl, torch::Tensor Wp, torch::Tensor Wn, torch::Tensor Wt, torch::Tensor x, torch::Tensor out, torch::Tensor prof, int l2p, int grid, int pat) {
  auto k = kj<NT, ST, FL>;
  P p; p.prof = (unsigned long long*)prof.data_ptr(); p.Wp = (const uint8_t*)Wp.data_ptr(); p.flag = (uint32_t*)Fl.data_ptr();
  p.o32 = nullptr; p.ldo = 0;
  if constexpr ((FL & 65536) != 0) { if (out.scalar_type() != at::kFloat || out.stride(1) != 1) return -7; p.o32 = (float*)out.data_ptr(); p.ldo = (int)out.stride(0); }
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  constexpr int NW = (FL & 524288) ? 2 : 1;
  p.KC = K / 64; p.MT = M / (64 * NW); p.ms = 31 - __builtin_clz(p.MT); p.NBX = N / NT; p.pat = pat;
  Tm tx, to, tw;
  int r = mkmap(tx, x.data_ptr(), K, M, 64, 64 * NW, l2p); if (r) return r;
  constexpr bool KM = (FL & 8192) != 0 || (NT % 64) != 0 || (FL & 32768) != 0;
  if constexpr (KM) r = mkmap(tw, Wn.data_ptr(), K, N, 64, NT, l2p); else r = mkmap(tw, Wt.data_ptr(), N, K, 64, 64, l2p);
  if (r) return r;
  r = mkmap(to, out.data_ptr(), N, M, 64, 8, (FL & 2048) ? 0 : l2p); if (r) return r;
  const int RC = (NT % 64) ? (NT % 64) : 8;
  Tm t8; r = mkmap(t8, out.data_ptr(), N, M, 8, 8, (FL & 2048) ? 0 : l2p); if (r) return r;
  Tm tz, tr, t6; r = mkmap(tz, out.data_ptr(), N, M, 64, 64, 0); if (r) return r;
  r = mkmap(t6, out.data_ptr(), N, M, 8, 64, 0); if (r) return r;
  r = mkmap(tr, out.data_ptr(), N, M, RC, 64, 0); if (r) return r;
  const int SM = 1024 + ST * (NT * 128 + 8192 * NW) + ((FL & 131072) ? 8192 : 0) + (NW == 2 ? 32768 : 0);
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3((FL & 524288) ? 384 : 256, 1, 1); cfg.dynamicSmemBytes = SM; cfg.stream = at::cuda::getCurrentCUDAStream();
  if (cudaLaunchKernelEx(&cfg, k, p, tx, to, tw, t8, tz, tr, t6) != cudaSuccess) return (int)cudaGetLastError();
  return 0;
}
int64_t run(int64_t v, torch::Tensor Fl, torch::Tensor Wp, torch::Tensor Wn, torch::Tensor Wt, torch::Tensor x, torch::Tensor out, torch::Tensor prof, int64_t l2p, int64_t grid, int64_t pat) {
  switch (v) {
    case 5: return go<144, 8, (184320 & ~131072) | 65536>(Fl, Wp, Wn, Wt, x, out, prof, (int)l2p, (int)grid, (int)pat);
    case 1: return go<128, 5, 577538>(Fl, Wp, Wn, Wt, x, out, prof, (int)l2p, (int)grid, (int)pat);
  }
  return -1;
}
''')
_KJST_NAME = 'kjst_'


def _kjst_pack(w, nt):
  """W [n, k] in the kernel's swizzled 64-column chunks: [k / 64, n / nt, nt * 64]."""
  n, k = w.shape
  nb, kc = (n // nt, k // 64)
  r = torch.arange(nt, device=w.device)[:, None].expand(nt, 64)
  c = torch.arange(64, device=w.device)[None, :].expand(nt, 64)
  pos = (r * 64 + (c // 8 ^ r & 7) * 8 + c % 8).reshape(-1)
  t = w.view(nb, nt, kc, 64).permute(2, 0, 1, 3).reshape(kc, nb, nt * 64)
  o = torch.empty_like(t)
  o[:, :, pos] = t
  return o.contiguous()


def _kjst_run(K, x):
  out = torch.empty((256, K['n']), dtype=torch.float32, device=x.device)
  r = K['mod'].run(5, K['flag'], K['p'], K['w'], K['w'], x, out, K['prof'], 3, 4 * (K['n'] // 144), 0)
  if r != 0:
    raise RuntimeError('stacked dense256 launch %d' % r)
  return out


def _kjst_make(w, lt):
  """The kernel and its packed weights, self-tested at 256 rows against the cuBLASLt plan: router columns bitwise,
    pooler columns close. None (the cuBLASLt plan stays) if anything fails."""
  try:
    if lt is None or w.shape[0] != 4608 or w.shape[1] % 64:
      return None
    cu = _KJST_CU or _KJ256_CU
    name = _KJST_NAME + hashlib.sha256(cu.encode()).hexdigest()[:12]
    mod = _projection_load_inline(name, cpp_sources='int64_t run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);',
                                  cuda_sources=cu, functions=['run'], verbose=False,
                                  extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr'])
    K = dict(mod=mod, w=w, n=w.shape[0], p=_kjst_pack(w, 144), flag=torch.zeros(16 * 400, dtype=torch.int32, device=w.device),
             prof=torch.zeros(1, dtype=torch.int64, device=w.device))
    g = torch.Generator(device=w.device).manual_seed(4609)
    for _ in range(2):
      x = (torch.randn((256, w.shape[1]), generator=g, device=w.device) * 0.5).to(torch.bfloat16)
      a, b = _kjst_run(K, x), lt(x)
      if not torch.equal(a[:, 4096:], b[:, 4096:]):
        raise RuntimeError('router columns differ from the cuBLASLt plan')
      if not float((a[:, :4096] - b[:, :4096]).norm()) <= 1e-5 * float(b[:, :4096].norm()):
        raise RuntimeError('pooler columns off')
    return K
  except Exception as error:
    print(f'stacked dense256 unavailable: {str(error)[:200]}', flush=True)
    return None

def _st_gemm(h, G):
  kj = G.get('st_kj')
  rows = h.shape[0]
  if kj is not None and 128 < rows <= 256:
    if rows == 256:
      return _kjst_run(kj, h.contiguous())
    padded = torch.empty((256, h.shape[1]), dtype=h.dtype, device=h.device)
    padded[:rows].copy_(h)
    padded[rows:].zero_()
    return _kjst_run(kj, padded)[:rows]
  lt = G.get('st_lt')
  if lt is not None and 128 < rows < 256:
    return lt(_padded_rows(('stacked', 256), h, 256))[:rows]
  if lt is not None and rows <= 256:
    return lt(h)
  return torch.mm(h, G['wcat'].t(), out_dtype=torch.float32)

def _projection_split_k_backend():
  _T0 = 0.0
  from typing import TypedDict
  import math
  import statistics
  import time
  import torch
  _T0 = time.time()
  from torch.utils.cpp_extension import load_inline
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

  def prepare(weights):
    nonlocal _T0
    _T0 = time.time()
    dev = weights['qkv_gate'].device
    st = {'raw': weights, 'rq': {}, 'report': {}, 'rq_pk': {}, 'rq_e': torch.empty(0, dtype=torch.int64, device=dev), 'rq_sink': torch.zeros(4, dtype=torch.int32, device=dev)}
    ext = _rqext()
    gen = torch.Generator(device=dev).manual_seed(12828)
    for layer, m, name, ks in (('qkv_gate', 128, 'qkv128_planes', 7), ('qkv_gate', 32, 'qkv32_planes', 6), ('pooler', 128, 'wide128', 4), ('unpooler', 128, 'wide128', 2), ('pooler', 160, 'wide128', 4), ('unpooler', 160, 'wide128', 2), ('pooler', 64, 'wide128', 4), ('unpooler', 64, 'wide128', 2)):
      cell = (layer, m)
      st['report'][cell] = 'not admitted'
      w = weights[layer]
      pk = st['rq_pk'].get(layer)
      if pk is None:
        pk = _rqpack(w)
        if pk is None or not torch.equal(_rqunpack(*pk, *w.shape), w.view(torch.int16).int() & 65535):
          st['report'][cell] = 'pack unavailable or lossless roundtrip mismatch'
          continue
        st['rq_pk'][layer] = pk
      lay, tab, esc6 = pk
      original_ks = ks
      esc, _ = _rqesc(esc6, lay.shape[0], lay.shape[1], ks, dev)
      needs_cursor = True or (layer != 'qkv_gate' and m == 128)
      empty = st['rq_e']

      def occupancy(index):
        return ext.rqrun(index, lay, empty, empty, empty, empty, empty, ks, tab, 0, empty, st['rq_sink'], 4)
      slots = occupancy(RQPROD.index(name))
      if layer != 'qkv_gate' and m in (128, 160, 64):
        slots = min(slots, occupancy({128: 3000, 160: 3002, 64: 3004}[m]))
      slots *= torch.cuda.get_device_properties(dev).multi_processor_count
      blocks_per_split = lay.shape[0]
      split_limit = min(64, lay.shape[1], slots // blocks_per_split)
      if ks > split_limit:
        st['report'][cell] = 'split-K grid exceeds resident CTA capacity: %d > %d' % (ks * blocks_per_split, slots)
        continue
      cap_attempts = []
      for trial_ks in range(ks, split_limit + 1) if needs_cursor else (ks,):
        esc2, escape_max = _rqesc2(esc6, lay.shape[0], lay.shape[1], trial_ks, dev)
        cap_attempts.append((trial_ks, escape_max))
        if not needs_cursor:
          esc2 = torch.empty(0, dtype=torch.int32, device=dev)
        if esc2 is not None:
          ks = trial_ks
          break
      if esc2 is None:
        st['report'][cell] = 'no valid escape partition within resident CTA capacity (%d CTAs, %d splits): ' % (slots, split_limit) + str(cap_attempts)
        continue
      if ks != original_ks:
        esc, _ = _rqesc(esc6, lay.shape[0], lay.shape[1], ks, dev)
      p = dict(i=RQPROD.index(name) if m not in (160, 64) else 3002 if m == 160 else 3004, lay=lay, tab=tab, esc=esc, esc2=esc2, cnt=torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev), KS=ks, n=w.shape[0], tol=RQTOL[original_ks])
      fn = lambda x, out, p=p: _rqcall(st, p, x, out)
      ok, msg = _rqval(fn, w, m, w.shape[0], gen, RQTOL[original_ks])
      torch.cuda.synchronize()
      st['report'][cell] = 'escape format=%s attempts=%s; ' % ('cursor4' if needs_cursor else 'warp-list', cap_attempts) + 'rq validation: ' + msg
      count = int(p['cnt'].abs().sum()) if ok else None
      if ok and count:
        st['report'][cell] += '; counters not reset: %d' % count
      if ok and (not count):
        if layer != 'qkv_gate':
          p['i'] = (3001 if layer == 'unpooler' else 3000) + {128: 0, 160: 2, 64: 4}[m]
          ok, msg = _rqval(fn, w, m, w.shape[0], gen, RQTOL[original_ks])
          torch.cuda.synchronize()
        st['report'][cell] += '; final validation: ' + msg
        count = int(p['cnt'].abs().sum()) if ok else None
        if ok and count:
          st['report'][cell] += '; counters not reset: %d' % count
        if ok and (not count):
          st['rq'][layer, m] = p
    for cell in RQBAL:
      st['report'][cell] += '; fixed-even: balance disabled'
    st.pop('rq_pk', None)
    return st
  PREPARE_BUDGET_S = 240.0
  _EYE = {}

  def kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    p = state['rq'].get((c['layer'], 160 if 128 < x.shape[0] <= 160 else 64 if 32 < x.shape[0] <= 64 and c['layer'] != 'qkv_gate' else x.shape[0]))
    if p is not None and p['n'] == c['n']:
      out = torch.empty((x.shape[0], c['n']), dtype=torch.bfloat16, device=x.device)
      if _rqcall(state, p, x.contiguous(), out) == 0:
        return out
    return torch.nn.functional.linear(x, state['raw'][c['layer']][:c['n']])
  RQTOL = {1: 0.004, 2: 0.005, 3: 0.006, 4: 0.006, 5: 0.007, 6: 0.007, 7: 0.008, 8: 0.008, 9: 0.008}
  _rqmod = [None, None]

  def _rqext(vs=None, verbose=False, slot=None):
    _rqmod[0] = _projection_module()
    return _rqmod[0]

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
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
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
      return (torch.full((G * 32 * CAPT,), -1, dtype=torch.int32, device=dev), 0)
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

  def _rqcall(st, p, x, out):
    target = out
    if p['n'] == 2304:
      target = torch.empty((p['KS'] * x.shape[0], p['n']), dtype=out.dtype, device=out.device)
    e2 = p.get('esc2')
    if e2 is None:
      e2 = st.get('rq_e2e')
      if e2 is None:
        e2 = st['rq_e2e'] = torch.empty(0, dtype=torch.int32, device=x.device)
    m_ = p.get('mod', _rqmod[0])
    if p.get('tb') is not None:
      m_.rqtab(p['tb'])
    result = m_.rqrun(p['i'], p['lay'], x, target, p['esc'], e2, p['cnt'], p['KS'], p['tab'], 0, p.get('prof', st['rq_e']), st['rq_sink'], 0)
    if p['n'] == 2304 and result == 0:
      _qkv_plane_sum[triton.cdiv(out.numel(), 256),](target, out, out.numel(), p['KS'], 256, launch_pdl=True)
    return result
  RQBAL = [('qkv_gate', 128), ('qkv_gate', 32)]

  def _rqbal(st, weights):
    pks = st.get('rq_pk', {})
    for layer, m in RQBAL:
      if time.time() - _T0 > PREPARE_BUDGET_S - 15:
        print('BAL skipped-budget %.0fs' % (time.time() - _T0), flush=True)
        return
      p, pk = (st['rq'].get((layer, m)), pks.get(layer))
      if p is None or pk is None or p.get('esc2') is None:
        print('BAL %s m=%d no entry' % (layer, m), flush=True)
        continue
      t00 = time.time()
      vi = RQPROD.index('qkv128_stamped') if m == 128 else RQPROD2.index('qkv32_stamped')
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
        ok, msg = _rqval(fn, w, m, n, gen, p.get('tol', RQTOL.get(KS, RQTOL[9])))
        torch.cuda.synchronize()
        if int(p['cnt'].abs().sum()):
          p['cnt'].zero_()
          ok, msg = (False, 'counters not reset')
      st['report'][layer, m] += '; balance %s: %s' % ('taken' if ok else 'retained even', msg)
      print('BAL %s m=%d even %.2f balanced %.2f %s %s in %.1fs' % (layer, m, me, mb, 'taken' if ok else 'not taken', msg, time.time() - t00), flush=True)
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
      rc = fn(x.contiguous(), out)
      if rc != 0:
        return (False, 'launch error rc=%d at column %d' % (rc, start))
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
  RQPROD = ['qkv128_planes', 'qkv32_planes', 'wide128', 'qkv128_stamped', 'qkv32_stamped']
  RQPROD2 = RQPROD
  return {'prepare': prepare, 'kernel_fn': kernel_fn, 'rqcall': _rqcall}

def _projection_sk2_backend():
  import importlib.util
  import os
  import sys
  import threading
  from typing import TypedDict
  import torch
  import torch.nn.functional as F
  from torch.utils.cpp_extension import load_inline
  SK2_MIN_STAGES = 2
  SK2_MAX_STAGES = 16
  SK2_DEFAULT_RING_CAP_KB = 200
  SK2_RING_SMEM_BUDGET_BYTES = 232448
  UNPOOLER_SLICE_ROWS = 1024

  def _get_ext():
    return _projection_module()
  SK2_CONFIGS = [('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1), ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1), ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3), ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1), ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1), ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1), ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1)]
  SK2_PICK = {('o', 8): 'o8h_r88', ('o', 16): 'o16t_r68', ('o', 32): 'o32h_r100', ('pooler', 8): 'pooler8h_r72', ('pooler', 16): 'pooler16t_r192', ('pooler', 32): 'pooler32_r144', ('qkv_gate', 8): 'qkv8t_r144', ('qkv_gate', 16): 'qkv16t_r200', ('qkv_gate', 32): 'qkv32_r208', ('router', 8): 'router', ('router', 16): 'router', ('router', 32): 'router', ('unpooler', 8): 'slice8_r192', ('unpooler', 16): 'unpooler16t_r72', ('unpooler', 32): 'unpooler32_r144'}
  SK2_K = {'pooler': 8192, 'unpooler': 4096, 'o': 1024, 'qkv_gate': 8192, 'router': 8192}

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
  sk2_tileunits, sk2_stream, sk2_table, sk2_recode, sk2_table_rows = (_proj__sk2_tileunits, _proj__sk2_stream, _proj__sk2_table, _proj__sk2_recode, _proj__sk2_table_rows)
  sk2_compress = _proj__sk2_compress
  SK2_BALANCE = True
  SK2_BALANCE_LAYERS = {'qkv_gate'}

  def sk2_balance_perm(w, n_rows, R):
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
    e71 = bits >> 8 & 127
    base, _ = _proj__p0__exponent_window(e71)
    cnt = _proj__p0__escapes(e71, base).sum(1)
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

  def sk2_prepare(weights, state):
    state['vjeux'] = {}
    state['report'] = {}
    dev = weights['o'].device
    shared = {}
    for ci, cfg in enumerate(SK2_CONFIGS):
      name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
      w = weights[layer]
      if layer == 'router':
        continue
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
          state['report'][name] = 'compression rejected: escape density or exact correction'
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
          if not _proj__sk2_d7_exact(w[:n_rows], bq_, dl_):
            state['report'][name] = 'D7 exact exponent restoration rejected'
            continue
          b4 = bq_ | bq_ + dl_ << 8
      state['vjeux'][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop('sk2_comp', None)
    state.pop('sk2_bal', None)

  def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = _sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state['vjeux'][name]
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
    return out

  def prepare(weights):
    _get_ext()
    dev = weights['router'].device
    hi = weights['router'].to(torch.bfloat16)
    lo = (weights['router'] - hi.float()).to(torch.bfloat16)
    state = dict(raw=weights, dummy=torch.zeros(2, dtype=torch.int32, device=dev), router_cat=torch.cat([hi, lo], dim=1).contiguous(), rk_zc=torch.zeros(8, dtype=torch.int32, device=dev), nsm=torch.cuda.get_device_properties(dev).multi_processor_count)
    sk2_prepare(weights, state)
    return state

  def kernel_fn(data, state):
    x, c = (data['x'], data['config'])
    layer, m, n, k = (c['layer'], x.shape[0], c['n'], x.shape[1])
    if m <= 32 and layer != 'router' and (_sk2_name(layer, m) in state['vjeux']):
      return _run_sk2(x, layer, m, n, k, state)
    w = state['raw'][layer][:n]
    return _proj__linear(x, w, layer)
  return {'prepare': prepare, 'kernel_fn': kernel_fn, 'warm': _get_ext, 'report_names': {(l, m): _sk2_name(l, m) for l in ('qkv_gate', 'o', 'pooler', 'unpooler') for m in (1, 8, 16, 32)}}

def _projection_cublaslt_backend():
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
    st = {'lt': lt, 'plans': {}, 'report': {}, 'w': {}}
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
          st['report'][key] = 'cuBLASLt pin self-test failed (nonfinite or relL2 >= .01)'
          print(f'AG pin {key} failed the self-test', flush=True)
      except Exception as error:
        st['report'][key] = type(error).__name__ + ': ' + str(error)[:240]
        print(f'AG pin {key} unavailable: {str(error)[:120]}', flush=True)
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


_proj__K = {name: factory() for name, factory in {
    'chenwainuo': _projection_split_k_backend,
    'vjeux': _projection_sk2_backend,
    'ag': _projection_cublaslt_backend}.items()}
_proj__K.update({
    'ext_cg1':dict(prepare=_projection_slice_prepare,kernel_fn=_projection_slice_run),
    'ext_dense8':dict(prepare=_projection_dense_prepare,kernel_fn=_projection_dense_run),
    'ext_gm12':dict(prepare=_projection_gemv_prepare,kernel_fn=_projection_gemv_run),
    'ext_sk2t4':dict(prepare=_projection_selected_sk2_prepare,kernel_fn=_projection_selected_sk2_run)})


_KJO_CU = None
_KJO_NAME = 'kjst_'



def _kjo_pack(w, nt):
  """W [n, k] in the kernel's swizzled 64-column chunks: [k / 64, n / nt, nt * 64]."""
  n, k = w.shape
  nb, kc = (n // nt, k // 64)
  r = torch.arange(nt, device=w.device)[:, None].expand(nt, 64)
  c = torch.arange(64, device=w.device)[None, :].expand(nt, 64)
  pos = (r * 64 + (c // 8 ^ r & 7) * 8 + c % 8).reshape(-1)
  t = w.view(nb, nt, kc, 64).permute(2, 0, 1, 3).reshape(kc, nb, nt * 64)
  o = torch.empty_like(t)
  o[:, :, pos] = t
  return o.contiguous()


def _kjo_prepare(weights):
  cu = _KJO_CU or _KJST_CU
  name = _KJO_NAME + hashlib.sha256(cu.encode()).hexdigest()[:12]
  mod = _projection_load_inline(name, cpp_sources='int64_t run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);',
                                cuda_sources=cu, functions=['run'], verbose=False,
                                extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr'])
  w = weights['o'].contiguous()
  if w.shape != (8192, 1024):
    raise RuntimeError('dense256 o: unexpected weight shape')
  dev = w.device
  return {'mod': mod, 'w': w, 'p': _kjo_pack(w, 128), 'flag': torch.zeros(16 * 400, dtype=torch.int32, device=dev),
          'prof': torch.zeros(1, dtype=torch.int64, device=dev)}


def _kjo_kernel_fn(data, state):
  x, layer, n = (data['x'], data['config']['layer'], data['config']['n'])
  if x.shape[0] != 256 or layer != 'o' or n != 8192:
    raise RuntimeError('dense256 o: no route for %s with %d rows' % (layer, x.shape[0]))
  out = torch.empty((256, 8192), dtype=torch.bfloat16, device=x.device)
  w = state['w']
  r = state['mod'].run(1, state['flag'], state['p'], w, w, x.contiguous(), out, state['prof'], 3, 2 * 64, 0)
  if r != 0:
    raise RuntimeError('dense256 o launch %d' % r)
  return out
_proj__K['kj256o'] = dict(prepare=_kjo_prepare, kernel_fn=_kjo_kernel_fn)
_PROJECTION_PACK_REPORT = {}
_PROJECTION_STACK_PIN_REASON = 'not prepared'

def _proj_prepare(weights):
  _projection_module()
  state = dict(weights=dict(weights),report_errors={})
  for name, backend in _proj__K.items():
    try:
      state[name] = backend['prepare'](weights)
    except Exception as error:
      state[name] = None
      state['report_errors'][name] = type(error).__name__ + ': ' + str(error)[:300]
  hi = weights['router'].to(torch.bfloat16)
  lo = (weights['router'] - hi.float()).to(torch.bfloat16)
  state['nb_router_t'] = (hi.t().contiguous(),lo.t().contiguous())
  hb = hi.view(torch.int16).to(torch.int32) & 32767
  lb = lo.view(torch.int16).to(torch.int32) & 32767
  state['router_subnormal_weights'] = bool((((hb>0)&(hb<128))|((lb>0)&(lb<128))).any())
  return state

def _g_proj(x,state,name,n):
  return _project(x,state,name,n)


def _st_route_experts(tokens, state, glue, hidden, data, weights, ids, local_ids, normalized):
  stacked = _st_gemm(hidden, glue)
  _g().routing_st(stacked, glue['bias'], glue['pre_exp'], RMS_EPS,
                  data['local_start'], weights, ids, local_ids, normalized)
  return _experts(normalized, weights, local_ids, state)


_DENSE_BACKENDS = {
    'gemv_split_k': 'ext_gm12',
    'sk2_qkv_8': 'vjeux', 'sk2_qkv_16': 'vjeux',
    'sk2_output_8': 'vjeux', 'sk2_output_16': 'vjeux',
    'sk2_pooler_32': 'vjeux', 'sk2_unpooler_32': 'vjeux',
    'sk2_slice_8': 'vjeux', 'sk2_output_32': 'ext_sk2t4',
    'fixed_order_qkv': 'chenwainuo', 'split_k_pooler': 'chenwainuo',
    'split_k_unpooler': 'chenwainuo',
    'cps32': 'ext_dense8', 'dense_cap2': 'ext_dense8',
    'output_128': 'ext_dense8', 'output_256': 'ext_dense8',
    'slice_gemv': 'ext_cg1', 'cublaslt_qkv': 'ag', 'dense256_o': 'kj256o',
    'stacked_pooler': 'ag', 'cublaslt_unpooler': 'ag',
}


def _projection_backend(role, tokens):
  column = {'qkv_gate': 'qkv', 'o': 'output', 'pooler': 'pooler', 'unpooler': 'unpooler'}.get(role)
  return _DENSE_BACKENDS[getattr(layer_plan(tokens), column)] if column else None


# SPDX-License-Identifier: Apache-2.0
# Portions Copyright vjeux, alygg77, and 2026 team keell0renz (Bohdan Agarkov).
# CUDA context binding follows Matsvei (kernarc user matvey), licensed Apache-2.0.
"""Routed NVFP4 experts. One extension contains all stream and fused variants."""
import ctypes as _C
import threading as _ContextThreading
from enum import Enum
from types import SimpleNamespace
import re
from torch.utils.cpp_extension import load_inline as _experts_native_inline

def _experts_inline(name, cpp_sources, cuda_sources=None, **kw):
  import re
  pieces = [cuda_sources] if isinstance(cuda_sources, str) else cuda_sources or []
  if kw.get('no_implicit_headers') and (not any((re.search('#include\\s*[<"]torch/(?:extension|types)\\.h[>"]', s) for s in pieces))):
    return _experts_native_inline(name, cpp_sources=cpp_sources, cuda_sources=cuda_sources, **kw)
  tensor = '#include <ATen/core/Tensor.h>\nnamespace torch { using namespace at; }\n'
  binding = tensor + '#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n'
  cuda = tensor + '#include <cuda.h>\n#include <cuda_runtime.h>\n'
  pattern = '^[ \\t]*#include[ \\t]*[<"]torch/(?:extension|types)\\.h[>"][ \\t]*$'

  def source(parts, header):
    if parts is None:
      return None
    if isinstance(parts, str):
      parts = [parts]
    if any(('torch::kInt32' in s for s in parts)):
      header += 'namespace torch { constexpr auto kInt32 = at::kInt; }\n'
    return [header] + [re.sub(pattern, '', s, flags=re.MULTILINE) for s in parts]
  kw['no_implicit_headers'] = True
  return _experts_native_inline(name + '_thin', cpp_sources=source(cpp_sources, binding), cuda_sources=source(cuda_sources, cuda), **kw)


class ExpertVariant(Enum):
  SMALL = "small"
  MIDDLE = "middle"
  RING4 = "ring4"
  WIDE = "wide"
  WIDEREG = "widereg"
  TINY = "tiny"

_EXPERT_STREAM_COMMON = r"""__device__ __forceinline__ nv_bfloat162 as2(uint32_t v) { return *reinterpret_cast<nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t as32(nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }

__device__ __forceinline__ void ldx(uint4& v, const void* p) {
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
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
__device__ __forceinline__ float silu_(float s) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * s));
  return s * fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ void mma(const uint32_t* a, uint32_t b0, uint32_t b1, float* c) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return (w << s) | (w >> (32 - s)); }
"""

_EXPERT_SMALL_CUDA = (r'''
__shared__ void* emgb_p;
__shared__ uint4* emx_p;
'''
    + _SHARED_SOURCE_4
    + r'''__device__ __forceinline__ uint32_t gsq(uint32_t w, float g0, float g1, float& s) {
  const float2 f = __bfloat1622float2(as2(w));
  s = fmaf(f.x, f.x, fmaf(f.y, f.y, s));
  return as32(__floats2bfloat162_rn(f.x * g0, f.y * g1));
}
#define EXPERT_RING_STAGES 3
struct GSC { float v[64]; };
#define EXPERT_SINGLE_TILE_COST 4
#define EXPERT_DOUBLE_TILE_COST 5
template <int NT, int S, bool ONE = false>
__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,
                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb, const float* gpre, int bs = 1, bool again = false) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;
  int end = first + cnt;
  const int WW = 64 / S, w0 = u * WW;
  uint4 xv[NT][2 * WW];
  float ssq[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) ssq[n] = 0.f;
  const bool one_ = ONE && NT == 1 && div != 0 && gpre != nullptr;
  if (one_) {
    uint4* xsm = emx_p + u * 64;
    float* slm = (float*)(emx_p + 512);
    float sl = 0.f;
    if (!again) {
    const char* xs = x + (long)(list[first] >> div) * xrow + (long)w0 * 128;
    uint4 v2[2];
    ldx(v2[0], xs + t * 16); ldx(v2[1], xs + 512 + t * 16);
    mbar_wait(su32(emgb_p), 0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* gp = gpre + w0 * 64 + (t + 32 * h) * 8;
      const float4 ga = *(const float4*)gp, gb = *(const float4*)(gp + 4);
      uint4& v = v2[h];
      v.x = gsq(v.x, ga.x, ga.y, sl); v.y = gsq(v.y, ga.z, ga.w, sl);
      v.z = gsq(v.z, gb.x, gb.y, sl); v.w = gsq(v.w, gb.z, gb.w, sl);
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) sl += __shfl_xor_sync(0xffffffffu, sl, d);
    __syncwarp();
    xsm[t] = v2[0]; xsm[t + 32] = v2[1];
    if (t == 0) slm[u] = sl;
    __syncwarp();
    } else sl = slm[u];
    if (r == 0) {
#pragma unroll
      for (int i = 0; i < 2 * WW; ++i) xv[0][i] = xsm[8 * (i >> 1) + 2 * c2 + (i & 1)];
      ssq[0] = sl;
    } else {
#pragma unroll
      for (int i = 0; i < 2 * WW; ++i) xv[0][i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (!one_) for (;;) {
'''
    + _SHARED_SOURCE_21
    + r'''            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));

'''
    + _SHARED_SOURCE_31
    + r'''  }
  const bool fold = gpre != nullptr && div != 0;
  if (fold && !one_) mbar_wait(su32(emgb_p), 0);
  if (fold && !one_) {
#pragma unroll
    for (int i = 0; i < 2 * WW; ++i) {
      const float* gp = gpre + c2 * 16 + (w0 + (i >> 1)) * 64 + (i & 1) * 8;
      const float4 ga = *(const float4*)gp, gb = *(const float4*)(gp + 4);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        uint4& v = xv[n][i];
        v.x = gsq(v.x, ga.x, ga.y, ssq[n]); v.y = gsq(v.y, ga.z, ga.w, ssq[n]);
        v.z = gsq(v.z, gb.x, gb.y, ssq[n]); v.w = gsq(v.w, gb.z, gb.w, ssq[n]);
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) { ssq[n] += __shfl_xor_sync(0xffffffffu, ssq[n], 1); ssq[n] += __shfl_xor_sync(0xffffffffu, ssq[n], 2); }
  }
  for (; b < bend; b += bs, ++j) {
'''
    + _SHARED_SOURCE_14
    + _SHARED_SOURCE_48
    + _SHARED_SOURCE_17
    + r'''          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);
        }
      }
    }
    if (NT == 1) {
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];
    }
    float4* rs = (float4*)(red + s * (S * 8 * 32));
#pragma unroll
    for (int n = 0; n < NT; ++n) rs[(u * 2 + n) * 32 + t] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    if (fold && c2 == 0) {
      float* sq = red + EXPERT_RING_STAGES * (S * 8 * 32) + s * (S * 16) + u * 16;
#pragma unroll
      for (int n = 0; n < NT; ++n) sq[n * 8 + r] = ssq[n];
    }
    __syncwarp();
    if (t == 0) mbar_arrive(su32(&doneb[s]));
  }
}
template <int S>
__device__ __forceinline__ void norm_scales(const float* sq, float* rk) {
  const int c2 = threadIdx.x & 3;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    float z0 = 0.f, z1 = 0.f;
#pragma unroll
    for (int v = 0; v < S; ++v) { const float2 q2 = *(const float2*)(sq + v * 16 + n * 8 + c2 * 2); z0 += q2.x; z1 += q2.y; }
    rk[2 * n] = rsqrtf(z0 * (1.f / 4096.f) + 1e-5f); rk[2 * n + 1] = rsqrtf(z1 * (1.f / 4096.f) + 1e-5f);
  }
}
template <int S>
__device__ __forceinline__ void helper_rb(int NT, const float* rs, const int* list, int first, int cnt, char* out, long outrow, int b, float gsf, const float* rk) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  const int end = first + cnt, ra = b * 8 + r;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;
    }
    const int i0 = first + n * 8 + c2 * 2;
    const float k0 = gsf * rk[2 * n], k1 = gsf * rk[2 * n + 1];
    const float g0 = c[0] * k0, g1 = c[1] * k1, u0 = c[2] * k0, u1 = c[3] * k1;
    if (i0 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)list[i0] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
    if (i0 + 1 < end) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)list[i0 + 1] * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
  }
'''
    + _SHARED_SOURCE_7
    + r'''#define DIVW(x, w) ((w) == 4 ? (x) >> 2 : (int)(((unsigned)(x) * 52429u) >> 18))
'''
    + _SHARED_SOURCE_37
    + _SHARED_SOURCE_25
    + r'''template <int S, int TokenTiles, bool OneToken, bool NoComb = false>
__device__ __forceinline__ void all_body(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                       const char* zero, const GSC& gsc, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb,
                       uint64_t* tabb, uint64_t* gateb, uint64_t* nwb, float* nw, int* fcnt, int* tab, int* ids, int* cnt, int* off, float* gsp, uint32_t* mask, int* pre, int* dl, const float* gpre) {
  if constexpr (OneToken) { n = 8; M = 1; }
  const int th = threadIdx.x, u = th >> 5, tl = th & 31;
  if constexpr (!OneToken) asm volatile("griddepcontrol.wait;" ::: "memory");
  __shared__ int epS;
  int* const gctl = (int*)sb;
  int ep_ = 0;
  if (th == 0) ep_ = *(volatile int*)gctl;
  if constexpr (!OneToken) for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));
  int ev[8]; int nfast = 0;
  bool idsok_ = false;
  if constexpr (TokenTiles == 1) {
    if (u == S) {
      if constexpr (OneToken) idsok_ = route_ids_published(gctl, M);
#pragma unroll
      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldcg(gids + tl + 32 * k) : -1;
    }
  }
  if (th == 0) {
#pragma unroll
    for (int s = 0; s < EXPERT_RING_STAGES; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }
    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);
    emgb_p = gateb; emx_p = (uint4*)(ids + 1024);
  }
  __syncthreads();
  if (th == S * 32) { if (n != 8) tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); if (gpre != nullptr) tma(su32(gateb), su32(nw + 4096), gpre, 16384); }
  if constexpr (TokenTiles == 1) {
    if (u == S) {
      if (OneToken && !idsok_) {
        unsigned sb_ = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) sb_ |= 1u << ev[k];
        const unsigned sm_ = __reduce_or_sync(0xffffffffu, sb_);
        if (tl == 0 && sm_ != 0u && blockIdx.x < 512)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(W13 + (long)(__ffs(sm_) - 1) * eb13 + (long)blockIdx.x * EXPERT_WEIGHT_TILE_BYTES), "r"((unsigned)EXPERT_WEIGHT_TILE_BYTES) : "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
        for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldcg(gids + tl + 32 * k) : -1;
      }
      int pn_, np_; unsigned pm_ = 0;
      if (n <= 64) {
        unsigned bits_ = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];
        pm_ = __reduce_or_sync(0xffffffffu, bits_);
'''
    + _SHARED_SOURCE_19
    + r'''      const int Gs = (OneToken && NoComb) ? (int)blockIdx.x : (lo_ + 3) >> 2, Ge = (OneToken && NoComb) ? (np_ > 0 ? Gs + 1 : Gs) : (hi_ + 3) >> 2;
'''
    + _SHARED_SOURCE_39
    + r'''        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * EXPERT_WEIGHT_TILE_BYTES), W13 + (long)e_ * eb13 + (long)b_ * EXPERT_WEIGHT_TILE_BYTES, EXPERT_WEIGHT_TILE_BYTES);
      }

        if (n == 8) {
          if (tl < 8) ids[tl] = ev[0];
          if ((unsigned)ev[0] < 32u) {
            const int e = ev[0], rk = __popc(pm_ & ((1u << e) - 1u));
            int* pp = tab + 1;
            pp[3 * rk] = e; pp[3 * rk + 1] = rk; pp[3 * rk + 2] = 1;
            tab[901 + rk] = tl;
            gsp[2 * rk] = gsc.v[e]; gsp[2 * rk + 1] = gsc.v[32 + e];
          }
          if (tl == 0) {
            tab[0] = np_; dl[0] = np_ * EXPERT_SINGLE_TILE_COST;
#pragma unroll
            for (int f = 0; f < 2; ++f) {
              const int lo = (int)((long)blockIdx.x * ((long)(np_ * EXPERT_SINGLE_TILE_COST) << (9 - f)) / 132);
              int p = lo / (EXPERT_SINGLE_TILE_COST << (9 - f));
              if (p > np_ - 1) p = np_ - 1;
              if (p < 0) p = 0;
              dl[2 * f + 1] = p; dl[2 * f + 2] = p * (EXPERT_SINGLE_TILE_COST << (9 - f));
            }
          }
        }
    }
  }

  if constexpr (OneToken) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int li = blockIdx.x * blockDim.x + th; li < M * 64; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + (long)li * 128));
  }
  if (n != 8) mbar_wait(su32(tabb), 0);
  if (th == 0) epS = ep_;
  int* pass = tab + 1;
  int* list = tab + 901;
  if (n == 8) {
    __syncthreads();
  } else {
'''
    + _SHARED_SOURCE_26
    + _SHARED_SOURCE_11
    + r'''      gsp[2 * (pn + q)] = gsc.v[th]; gsp[2 * (pn + q) + 1] = gsc.v[32 + th];
'''
    + _SHARED_SOURCE_15
    + r'''
'''
    + _SHARED_SOURCE_50
    + r'''  }
  const int np = tab[0], G = gridDim.x;
  const int P = epS & 1;
  ssg += P * SSN;
  if constexpr (NoComb) {
    if (u == S + 1 && tl == 0 && atomicAdd(gc + 1, 1) == (int)gridDim.x - 1) { gc[1] = 0; *(volatile int*)gctl = epS + 1; }
  }
  {
    float* sso = ssg + (1 - 2 * P) * SSN;
    for (int i = blockIdx.x * blockDim.x + th; i < 256; i += gridDim.x * blockDim.x) sso[SSI(i)] = 0.f;

  }
  const float* gpw = gpre != nullptr ? nw + 4096 : nullptr;
  int j = 0;
'''
    + _SHARED_SOURCE_29
    + r'''    if constexpr (OneToken && NoComb) {
      const int base = ph ? np * 512 : 0;
      if (u < S) {
        for (int p = 0; p < np; ++p) {
          const int b0 = (((c - base - p * RB) % G) + G) % G;
          pass_c<1, S, OneToken>(RB, b0, list, pass[3 * p + 1], pass[3 * p + 2], in, 8192, zero, div, ring, red, fullb, doneb, j, sb, gpw, G, ph == 0 && p > 0);
        }
      } else if (u == S) {
        if (tl == 0) {
          for (int p = 0; p < np; ++p) {
            const char* we = W + (long)pass[3 * p] * eb;
            for (int b = (((c - base - p * RB) % G) + G) % G; b < RB; b += G, ++j) {
              if (j < nfast) continue;
              int s = j % EXPERT_RING_STAGES;
              if (j >= EXPERT_RING_STAGES) mbar_wait(su32(&helpb[s]), ((j - EXPERT_RING_STAGES) / EXPERT_RING_STAGES) & 1);
              tma(su32(&fullb[s]), su32(ring + s * EXPERT_WEIGHT_TILE_BYTES), we + (long)b * EXPERT_WEIGHT_TILE_BYTES, EXPERT_WEIGHT_TILE_BYTES);
            }
          }
        }
      } else {
        if (ph) mbar_wait(su32(nwb), 0);
        float rk[4] = {1.f, 1.f, 1.f, 1.f};
        bool want = gpw != nullptr && !ph;
        for (int p = 0; p < np; ++p) {
          const int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2], nt = (cnt_ + 7) >> 3;
          const float gsf = gsp[2 * p + ph];
          float ns[2][2] = {};
          for (int b = (((c - base - p * RB) % G) + G) % G; b < RB; b += G, ++j) {
            int s = j % EXPERT_RING_STAGES;
            mbar_wait(su32(&doneb[s]), (j / EXPERT_RING_STAGES) & 1);
            if (want) { want = false; norm_scales<S>(red + EXPERT_RING_STAGES * (S * 8 * 32) + s * (S * 16), rk); }
            if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns);
            else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf, rk);
            __syncwarp();
            if (tl == 0) mbar_arrive(su32(&helpb[s]));
          }
          if (ph) {
            float q0 = ns[0][0];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o);
            if (tl == 0) atomicAdd(ssg + SSI(list[first]), q0);
          }
        }
      }
    } else
    if (u < S) {
      int C = C0;
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        RANGE(p, C, {
          if (cnt_ <= 8) pass_c<1, S, OneToken>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb, gpw);
          else if constexpr (TokenTiles > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb, gpw);
        })
      }
    } else if (u == S) {
'''
    + _SHARED_SOURCE_36
    + r'''              if (j >= EXPERT_RING_STAGES) mbar_wait(su32(&helpb[s]), ((j - EXPERT_RING_STAGES) / EXPERT_RING_STAGES) & 1);
              tma(su32(&fullb[s]), su32(ring + s * EXPERT_WEIGHT_TILE_BYTES), we + (long)b * EXPERT_WEIGHT_TILE_BYTES, EXPERT_WEIGHT_TILE_BYTES);
            }
          })
'''
    + _SHARED_SOURCE_42
    + r'''        RANGE(p, C, {
          float ns[2][2] = {};
          float rk[4] = {1.f, 1.f, 1.f, 1.f};
          bool want = gpw != nullptr && !ph;
          for (; b < bend; ++b, ++j) {
            int s = j % EXPERT_RING_STAGES;
            mbar_wait(su32(&doneb[s]), (j / EXPERT_RING_STAGES) & 1);
            if (want) { want = false; norm_scales<S>(red + EXPERT_RING_STAGES * (S * 8 * 32) + s * (S * 16), rk); }
            if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns);
            else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf, rk);
            __syncwarp();
            if (tl == 0) mbar_arrive(su32(&helpb[s]));
          }
          if (ph) {
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
              if (nn >= nt) break;
              float p0 = ns[nn][0], p1 = ns[nn][1];
#pragma unroll
              for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); }
              const int i0 = first + nn * 8 + (tl & 3) * 2;
              if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + SSI(list[i0]), p0);
              if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + SSI(list[i0 + 1]), p1);
            }
          }
        })
      }
    }
  }

  if constexpr (!NoComb) __threadfence();
  if constexpr (NoComb) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
'''
    + _SHARED_SOURCE_8
    + r'''  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldcg(tw + tk * 8 + s) : 0.f; }
  __syncthreads();
  if (th == 0) {
    atomicAdd(gc, 1);
    while (*(volatile int*)gc < G) {}
'''
    + _SHARED_SOURCE_16
    + r'''    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldcg(tw + tk * 8 + s) : 0.f; }
    fin(tk, col, lv, wv);
  }
}
#define SW 8
template <int TokenTiles, bool FoldPreExpertNorm, bool OneToken = false, bool NoComb = false>
__global__ __maxnreg__(168) void w4all_poll0(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                      const char* zero, GSC gsc, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb, const float* gpre) {
  __shared__ __align__(64) char ring[EXPERT_RING_STAGES * EXPERT_WEIGHT_TILE_BYTES];
  __shared__ __align__(16) float red[EXPERT_RING_STAGES * SW * 8 * 32 + (FoldPreExpertNorm ? EXPERT_RING_STAGES * SW * 16 : 0)];
  __shared__ uint64_t fullb[EXPERT_RING_STAGES], doneb[EXPERT_RING_STAGES], helpb[EXPERT_RING_STAGES], tabb[1], gateb[1], nwb[1];
  __shared__ int fcnt[32];
  __shared__ __align__(128) float nw[FoldPreExpertNorm ? 8192 : 4096];
  __shared__ __align__(16) int tab[901 + 4096];
  __shared__ __align__(16) int ids[4096];
'''
    + _SHARED_SOURCE_57
    + r'''  all_body<SW, TokenTiles, OneToken, NoComb>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gsc, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl, FoldPreExpertNorm ? gpre : nullptr);
}
void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,
             torch::Tensor zero, torch::Tensor gsc, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl, torch::Tensor gpre, int64_t fold) {
  GSC g; memcpy(g.v, gsc.data_ptr(), sizeof(g.v));
  const int M = (int)out.size(0);
  const float* gp = fold ? (const float*)gpre.data_ptr() : nullptr;
#define ARGS_ (const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), \
      (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr(), gp
  if (gp != nullptr && ids.numel() == 8) { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(132); cfg.blockDim = dim3((SW + 2) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; if (fold == 2) cudaLaunchKernelEx(&cfg, w4all_poll0<1, true, true, true>, ARGS_); else cudaLaunchKernelEx(&cfg, w4all_poll0<1, true, true>, ARGS_); }
  else if (gp != nullptr && ids.numel() <= 16 * 8) { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(132); cfg.blockDim = dim3((SW + 2) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all_poll0<1, true>, ARGS_); }
  else if (ids.numel() == 8) { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(132); cfg.blockDim = dim3((SW + 2) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all_poll0<1, false, true>, ARGS_); }
  else if (ids.numel() <= 16 * 8) { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(132); cfg.blockDim = dim3((SW + 2) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all_poll0<1, false>, ARGS_); }
  else { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(132); cfg.blockDim = dim3((SW + 2) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all_poll0<2, false>, ARGS_); }
}
''')

_EXPERT_MIDDLE_CUDA = (r'''
'''
    + _SHARED_SOURCE_4
    + r'''#ifndef EXPERT_RING_STAGES
#define EXPERT_RING_STAGES 3
#endif
#ifndef EXPERT_CONSUMER_GROUPS
#define EXPERT_CONSUMER_GROUPS 1
#endif
#ifndef EXPERT_CTA_COUNT
#define EXPERT_CTA_COUNT 132
#endif
static_assert(EXPERT_CTA_COUNT == 132, "the gate-up shares assume 132 CTAs");
__device__ __forceinline__ int gu_b(int c, long TC) { const int a = min(c, 128); return (int)((TC * ((long)a * 7959 + (long)(c - a) * 7456)) >> 20); }
#ifndef EXPERT_MAX_REGISTERS
#define EXPERT_MAX_REGISTERS 168
#endif
#define EXPERT_ROUTING_CAPACITY 256

struct GS { float v[64]; };
#define EXPERT_SINGLE_TILE_COST 3
#define EXPERT_DOUBLE_TILE_COST 4
template <int NT, int S>
__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,
                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, uint64_t* helpb, int& j, uint64_t* sb) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = (threadIdx.x >> 5) % S, g = (threadIdx.x >> 5) / S;
  int end = first + cnt;
  const int WW = 64 / S, w0 = u * WW;
  uint4 xv[NT][2 * WW];
  for (;;) {
'''
    + _SHARED_SOURCE_21
    + r'''#if 1
            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));
#else
            for (int k_ = 0; k_ < 4; ++k_) bad_ |= ((w4[k_] & 0x7FFF7FFFu) + 0x00010001u) & w4[k_] & 0x80008000u;
#endif
'''
    + _SHARED_SOURCE_31
    + r'''    __nanosleep(100);
  }
  for (; b < bend; ++b, ++j) {
    if (EXPERT_CONSUMER_GROUPS > 1 && (j % EXPERT_CONSUMER_GROUPS) != g) continue;
'''
    + _SHARED_SOURCE_14
    + r'''    float acc[NT][4], acc2_[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = acc2_[n][0] = acc2_[n][1] = acc2_[n][2] = acc2_[n][3] = 0.f;
    uint4 qa_[WW];
#pragma unroll
    for (int wi = 0; wi < WW; ++wi) qa_[wi] = *(const uint4*)(wl + wi * 512);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (t == 0) mbar_arrive(su32(&fullb[EXPERT_RING_STAGES + s]));
#pragma unroll
    for (int wi = 0; wi < WW; ++wi) {
      const uint4 q = qa_[wi];
'''
    + _SHARED_SOURCE_17
    + r'''          mma(a, b0, b1, (wi & 1) ? acc2_[n] : acc[n]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) { acc[n][0] += acc2_[n][0]; acc[n][1] += acc2_[n][1]; acc[n][2] += acc2_[n][2]; acc[n][3] += acc2_[n][3]; }
    if (j >= EXPERT_RING_STAGES) mbar_wait(su32(&helpb[s]), ((j - EXPERT_RING_STAGES) / EXPERT_RING_STAGES) & 1);
'''
    + _SHARED_SOURCE_5
    + r'''__device__ __forceinline__ void helper_b(int NT, const float* rs, const int* list, int first, int cnt, float* y32, float* ssg, const float* nw, int b, float gsf) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3;
  int end = first + cnt;
  const int row = b * 16 + r;
  const float f0 = nw[row], f1 = nw[row + 8];
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    if (n >= NT) break;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int v = 0; v < S; ++v) {
      const float4 q = ((const float4*)rs)[(v * 2 + n) * 32 + t];
      c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;
    }
    c[0] = __fmul_rn(c[0], gsf) * f0; c[1] = __fmul_rn(c[1], gsf) * f0; c[2] = __fmul_rn(c[2], gsf) * f1; c[3] = __fmul_rn(c[3], gsf) * f1;
    float p0 = c[0] * c[0] + c[2] * c[2], p1 = c[1] * c[1] + c[3] * c[3];
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); }
    const int i0 = first + n * 8 + c2 * 2;
    if (i0 < end) {
      const int q = list[i0];
      float* o = y32 + (long)q * 4096;
      o[row] = c[0]; o[row + 8] = c[2];
      if (r == 0) atomicAdd(ssg + SSI(q), p0);
    }
    if (i0 + 1 < end) {
      const int q = list[i0 + 1];
      float* o = y32 + (long)q * 4096;
      o[row] = c[1]; o[row + 8] = c[3];
      if (r == 0) atomicAdd(ssg + SSI(q), p1);
    }
  }
}
#define DIVW(x, w) ((int)((unsigned)(x) / (unsigned)(w)))
'''
    + _SHARED_SOURCE_37
    + r'''template <int R> struct role_c { static constexpr int value = R; };
'''
    + _SHARED_SOURCE_9
    + r'''  int* const gctl = (int*)sb;
  int ep_ = 0;
  if (th == 0) ep_ = *(volatile int*)gctl;
  int ev[8]; int nfast = 0;
  if (u == S * EXPERT_CONSUMER_GROUPS) {
    if (!route_ids_published(gctl, M)) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldcg(gids + tl + 32 * k) : -1;
  }
  if (th == 0) {
#pragma unroll
    for (int s = 0; s < EXPERT_RING_STAGES; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&fullb[EXPERT_RING_STAGES + s]), S); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }
    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);
  }
  __syncthreads();
  if (th == S * EXPERT_CONSUMER_GROUPS * 32) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }
  if (u == S * EXPERT_CONSUMER_GROUPS) {
    fcnt[tl] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 8; ++k) if ((unsigned)ev[k] < 32u) atomicAdd(&fcnt[ev[k]], 1);
    __syncwarp();

    const int c_ = fcnt[tl], cap_ = 8 * TokenTiles, npc_ = (c_ + cap_ - 1) / cap_;
    const int own_ = npc_ > 0 ? (npc_ - 1) * (TokenTiles == 1 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST) + ((c_ - (npc_ - 1) * cap_) <= 8 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST) : 0;
    int cs_ = own_;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) { const int b_ = __shfl_up_sync(0xffffffffu, cs_, d); if (tl >= d) cs_ += b_; }
    const int T_ = __shfl_sync(0xffffffffu, cs_, 31);
    const int lo_ = gu_b(blockIdx.x, (long)T_ << 9), hi_ = gu_b(blockIdx.x + 1, (long)T_ << 9);
    const unsigned m_ = __ballot_sync(0xffffffffu, (cs_ << 9) > lo_);
    if (m_ && hi_ > lo_) {
      const int e_ = __ffs(m_) - 1;
      const int ce_ = __shfl_sync(0xffffffffu, c_, e_), ne_ = __shfl_sync(0xffffffffu, npc_, e_);
      const int se_ = __shfl_sync(0xffffffffu, (cs_ - own_) << 9, e_);
      const int wf_ = TokenTiles == 1 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST;
      int q_ = (lo_ - se_) / (wf_ << 9);
      if (q_ > ne_ - 1) q_ = ne_ - 1;
      const int C_ = se_ + ((q_ * wf_) << 9);
      const int rest_ = ce_ - q_ * cap_;
      const int w_ = (rest_ < cap_ ? rest_ : cap_) <= 8 ? EXPERT_SINGLE_TILE_COST : EXPERT_DOUBLE_TILE_COST;
      const int C1_ = C_ + (w_ << 9);
      const int z_ = C1_ < hi_ ? C1_ : hi_;
      const int b0_ = DIVW(lo_ - C_ + w_ - 1, w_), be_ = DIVW(z_ - C_ + w_ - 1, w_);
      nfast = be_ - b0_; if (nfast > 2) nfast = 2; if (nfast < 0) nfast = 0;
      for (int u2 = 0; u2 < nfast; ++u2)
        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * EXPERT_WEIGHT_TILE_BYTES), W13 + (long)e_ * eb13 + (long)(b0_ + u2) * EXPERT_WEIGHT_TILE_BYTES, EXPERT_WEIGHT_TILE_BYTES);
    }
  }

  mbar_wait(su32(tabb), 0);
  if (th == 0) epS = ep_;
'''
    + _SHARED_SOURCE_26
    + r'''  int* pass = tab + 1;
  int* list = tab + 901;
'''
    + _SHARED_SOURCE_11
    + r'''      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];
    }
    if (th == 31) tab[0] = pn + npc;
    const int T_ = __shfl_sync(0xffffffffu, cs_in, 31);
    if (th == 0) dl[0] = T_;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      const int lo_ = f == 0 ? gu_b(blockIdx.x, (long)T_ << 9) : (int)((long)blockIdx.x * ((long)T_ << 8) / EXPERT_CTA_COUNT);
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

'''
    + _SHARED_SOURCE_50
    + _SHARED_SOURCE_52
    + r'''
  }
  auto tail_ = [&](auto rc_) {
    constexpr int Role = decltype(rc_)::value;
  if (Role == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  int j = 0;
  for (int ph = 0; ph < 2; ++ph) {
    const int lgrb = ph ? 8 : 9, pair = !ph, RB = 1 << lgrb;
    const char* W = ph ? W2 : W13;
    const long eb = ph ? eb2 : eb13;
    const char* in = ph ? a : x;
    char* out = ph ? y : (char*)a;
    const int div = ph ? 0 : 3;
    const int TC = dl[0] << lgrb, p0 = dl[2 * ph + 1], C0 = dl[2 * ph + 2];
    const int c = blockIdx.x, lo = ph ? (int)((long)c * TC / EXPERT_CTA_COUNT) : gu_b(c, TC), hi = ph ? (int)((long)(c + 1) * TC / EXPERT_CTA_COUNT) : gu_b(c + 1, TC);
    if constexpr (Role == 0) {
      int C = C0;
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        RANGE(p, C, {
          if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, helpb, j, sb);
          else if constexpr (TokenTiles > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, helpb, j, sb);
        })
      }
    } else if (u == S * EXPERT_CONSUMER_GROUPS) {
'''
    + _SHARED_SOURCE_36
    + r'''              if (j >= EXPERT_RING_STAGES) mbar_wait(su32(&fullb[EXPERT_RING_STAGES + s]), ((j - EXPERT_RING_STAGES) / EXPERT_RING_STAGES) & 1);
              tma(su32(&fullb[s]), su32(ring + s * EXPERT_WEIGHT_TILE_BYTES), we + (long)b * EXPERT_WEIGHT_TILE_BYTES, EXPERT_WEIGHT_TILE_BYTES);
            }
          })
        }
      }
    } else if (u == S * EXPERT_CONSUMER_GROUPS + 1) {
      int C = C0;
      if (ph) mbar_wait(su32(nwb), 0);
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        int nt = (cnt_ + 7) >> 3;
        const float gsf = gsp[2 * p + ph];
        RANGE(p, C, {
          for (; b < bend; ++b, ++j) {
            int s = j % EXPERT_RING_STAGES;
            mbar_wait(su32(&doneb[s]), (j / EXPERT_RING_STAGES) & 1);
            if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf);
            else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf);
            __syncwarp();
            if (tl == 0) mbar_arrive(su32(&helpb[s]));
          }
        })
      }
    }
  }

  __threadfence();
  auto fin = [&](const int tk, const int col, const bool (&lv)[8], const float (&wv)[8]) {
    float ssv[8]; float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = 0.f; yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lv[s]) { ssv[s] = __ldcg(ssg + tk * SST + s); yv[s] = __ldcg((const float4*)((const float*)y + (long)(tk * 8 + s) * 4096 + col)); }
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (lv[s]) {
        const float rw = wv[s], r = rsqrtf(ssv[s] * (1.f / 4096.f) + 1e-8f);
'''
    + _SHARED_SOURCE_43
    + r'''    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(outp + ((long)tk * 4096 + col) * 2) = o;
  };
  const bool fin_ok = Role == 0 && th < 256;
  int it = blockIdx.x;
  int tk = it >> 2, col = (it & 3) * 1024 + th * 4;
  bool lv[8]; float wv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldcg(tw + tk * 8 + s) : 0.f; }
  __syncthreads();
  if (th == 0) {
    atomicAdd(gc, 1);
    while (*(volatile int*)gc < G) {}
  }
  __syncthreads();
  if (M == 32 || M == 16) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (Role == 1 && th == 288) { if (atomicAdd(gc, 1) == 2 * G - 1) { *gc = 0; *(volatile int*)gctl = epS + 1; if (M >= 1 && M <= 32) atomicAdd(gctl + 2 + 2 * M, 1); } }
  if (Role == 1 && th >= 256 && th < 320 && np > 0) {
    const int nl = pass[3 * (np - 1) + 1] + pass[3 * (np - 1) + 2];
    uint4* ao = (uint4*)a;
    for (int w = (int)blockIdx.x * 64 + th - 256; w < nl * (8192 / 16); w += (int)gridDim.x * 64) ao[(long)list[w / (8192 / 16)] * (8192 / 16) + (w % (8192 / 16))] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  if (fin_ok && it < M * 4) fin(tk, col, lv, wv);
  for (it += G; fin_ok && it < M * 4; it += G) {
    tk = it >> 2; col = (it & 3) * 1024 + th * 4;
#pragma unroll
    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldcg(tw + tk * 8 + s) : 0.f; }
    fin(tk, col, lv, wv);
  }
  };
  static_assert(256 * 224 + 128 * 56 <= 384 * 168, "setmaxnreg budget: two consumer warpgroups and one producer/helper warpgroup");
  if (u >= S * EXPERT_CONSUMER_GROUPS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    tail_(role_c<1>{});
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
  tail_(role_c<0>{});
}
#define SW 8
template <int TokenTiles>
__global__ __launch_bounds__(384, 1) void w4all(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {
  __shared__ __align__(64) char ring[EXPERT_RING_STAGES * EXPERT_WEIGHT_TILE_BYTES];
  __shared__ __align__(16) float red[EXPERT_RING_STAGES * SW * 8 * 32];
  __shared__ uint64_t fullb[2 * EXPERT_RING_STAGES], doneb[EXPERT_RING_STAGES], helpb[EXPERT_RING_STAGES], tabb[1], gateb[1], nwb[1];
  __shared__ int fcnt[32];
  __shared__ __align__(128) float nw[4096];
  __shared__ __align__(16) int tab[901 + EXPERT_ROUTING_CAPACITY];
  __shared__ __align__(16) int ids[EXPERT_ROUTING_CAPACITY];
'''
    + _SHARED_SOURCE_57
    + r'''  all_body<SW, TokenTiles>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);
}
void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,
             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl, torch::Tensor gpre, int64_t fold) {
  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));
  const int M = (int)out.size(0);
#define ARGS_ (const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), \
      (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr()
  if (ids.numel() <= 8 * 8) { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(EXPERT_CTA_COUNT); cfg.blockDim = dim3((SW * EXPERT_CONSUMER_GROUPS + 4) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all<1>, ARGS_); }
  else { cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(EXPERT_CTA_COUNT); cfg.blockDim = dim3((SW * EXPERT_CONSUMER_GROUPS + 4) * 32); cfg.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr = {}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1; cfg.attrs = &attr; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, w4all<2>, ARGS_); }
}
''')

_EXPERT_RING4_CUDA = (r'''
#define SST 32
#define SSN (32 * SST)
#define SSI(q) ((((q) >> 3) * SST) + ((q) & 7))

__device__ __forceinline__ void decode2(uint32_t w, uint32_t T, uint32_t* a) {
  const uint32_t M = 0x81C081C0;
  uint32_t r0 = w & M, r1 = (w * 16u) & M, r2 = rotl(w, 10) & M;
  uint32_t r3 = ((w * 64u) & 0x80C080C0u) | (rotl(w, 14) & 0x01000100u);
  const nv_bfloat162 t2 = as2(T), sa = __low2bfloat162(t2), sb = __high2bfloat162(t2);
  a[0] = as32(__hmul2(as2(r0), sa));
  a[1] = as32(__hmul2(as2(r1), sb));
  a[2] = as32(__hmul2(as2(r2), sa));
  a[3] = as32(__hmul2(as2(r3), sb));
}

struct GS { float v[64]; };
template <int NT, int S>
__device__ __forceinline__ void pass_c(int bend, int b, const int* list, int first, int cnt, const char* x, long xrow, const char* zero,
                                       int div, const char* ring, float* red, uint64_t* fullb, uint64_t* doneb, int& j, uint64_t* sb, int allm = 0) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, u = threadIdx.x >> 5;
  int end = first + cnt;
  const int WW = 64 / S, w0 = u * WW;
  uint4 xv[NT][2 * WW];
  bool retried = false;
  for (;;) {
    if (div == 0 && retried) {
      uint32_t probe_bad = 0;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int idx = first + n * 8 + r;
        if (allm ? r < allm : idx < end) {
          const char* xp = x + (long)(allm ? r : list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;
          const uint4 pv = __ldcg((const uint4*)(xp + (WW - 1) * 128 + 16));
          const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
          for (int k = 0; k < 4; ++k)
            asm("max.u16x2 %0, %1, %2;" : "=r"(probe_bad) : "r"(probe_bad), "r"(words[k]));
        }
      }
      probe_bad = (probe_bad & 0xFFFFu) == 0xFFFFu || (probe_bad >> 16) == 0xFFFFu;
      if (__any_sync(0xffffffffu, probe_bad != 0)) { continue; }
    }
    uint32_t bad_ = 0;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      int idx = first + n * 8 + r;
      if (allm ? r < allm : idx < end) {
        const char* xp = x + (long)(allm ? r : list[idx] >> div) * xrow + c2 * 32 + (long)w0 * 128;
        if (div == 0) {
#pragma unroll
          for (int i = 0; i < WW; ++i) { xv[n][2 * i] = __ldcg((const uint4*)(xp + i * 128)); xv[n][2 * i + 1] = __ldcg((const uint4*)(xp + i * 128 + 16)); }
#pragma unroll
          for (int i = 0; i < 2 * WW; ++i) {
            const uint32_t w4[4] = {xv[n][i].x, xv[n][i].y, xv[n][i].z, xv[n][i].w};
#pragma unroll
            for (int k_ = 0; k_ < 4; ++k_) asm("max.u16x2 %0, %1, %2;" : "=r"(bad_) : "r"(bad_), "r"(w4[k_]));
'''
    + _SHARED_SOURCE_31
    + r'''    retried = true;
  }
  for (; b < bend; ++b, ++j) {
    int s = j % 4;
    mbar_wait(su32(&fullb[s]), (j / 4) & 1);
    static_assert(S == 8, "the paired 5-bit scale layout is for 8 consumer warps");
    const char* ub = ring + s * 35968;
    const char* wg = ub + u * 4480 + t * 16;
    const char* wl = wg;
    const uint32_t* sp = (const uint32_t*)(ub + u * 4480 + 4096) + 3 * t;
    const uint32_t sq[3] = {sp[0], sp[1], sp[2]};
    const uint32_t Kc = *(const uint32_t*)(ub + 35840 + u * 4);
'''
    + _SHARED_SOURCE_48
    + r'''      const uint32_t T = (((wi % 3) ? (sq[wi / 3] >> (5 * (wi % 3))) : sq[wi / 3]) & 0x001F001Fu) * 16u + Kc;
      uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t a[4];
        decode2(wd[k], T, a);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint4& v = xv[n][2 * wi + (k >> 1)];
          uint32_t b0 = (k & 1) ? v.z : v.x, b1 = (k & 1) ? v.w : v.y;
          if (NT == 1) mma(a, b0, b1, ch_[k & 1]); else mma(a, b0, b1, acc[n]);
        }
      }
    }
    if (NT == 1) {
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[0][q] = ch_[0][q] + ch_[1][q];
    }
'''
    + _SHARED_SOURCE_5
    + r'''__device__ __forceinline__ void helper_rt(const float* rs, const int* tp, char* out, long outrow, int b, float gsf) {
  const int t = threadIdx.x & 31, r = t >> 2, c2 = t & 3, ra = b * 8 + r;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int v = 0; v < S; ++v) {
    const float4 q = ((const float4*)rs)[(v * 2) * 32 + t];
    c[0] += q.x; c[1] += q.y; c[2] += q.z; c[3] += q.w;
  }
  const float g0 = c[0] * gsf, g1 = c[1] * gsf, u0 = c[2] * gsf, u1 = c[3] * gsf;
  const int q0 = tp[2 * c2], q1 = tp[2 * c2 + 1];
  if (q0 >= 0) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g0) * u0)); ((unsigned short*)(out + (long)q0 * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
  if (q1 >= 0) { const unsigned short h_ = __bfloat16_as_ushort(__float2bfloat16_rn(silu_(g1) * u1)); ((unsigned short*)(out + (long)q1 * outrow))[ra] = h_ == 0xFFFFu ? 0x7FFFu : h_; }
'''
    + _SHARED_SOURCE_7
    + _SHARED_SOURCE_9
    + r'''  __shared__ int t2p_[256];
  int* const gctl = (int*)sb;
  int ev[8]; int nfast = 0;
  const bool st0 = TokenTiles == 1 && n <= 64;
  if constexpr (TokenTiles == 1) {
    if (st0 && u == S) {
      if (!route_ids_published(gctl, M)) asm volatile("griddepcontrol.wait;" ::: "memory");
      const int e0_ = tl < n ? __ldcg(gids + tl) : -1, e1_ = tl + 32 < n ? __ldcg(gids + tl + 32) : -1;
      if (tl == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }
        mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384);
      }
      __syncwarp();
      unsigned bits_ = 0;
      if ((unsigned)e0_ < 32u) bits_ |= 1u << e0_;
      if ((unsigned)e1_ < 32u) bits_ |= 1u << e1_;
      const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);
      const int np_ = __popc(pm_);
      nfast = np_ > 0 ? 2 : 0;
      const int e0f = __ffs(pm_) - 1, b0f = (int)blockIdx.x, b1f = (int)(blockIdx.x + gridDim.x);
      if (tl == 0) {
        if (nfast > 0) tma(su32(&fullb[0]), su32(ring), W13 + (long)e0f * eb13 + (long)b0f * 35968, 35968);
        if (nfast > 1) tma(su32(&fullb[1]), su32(ring + 35968), W13 + (long)e0f * eb13 + (long)b1f * 35968, 35968);
      }
    }
  }
  int ep_ = 0;
  if (th == 0) ep_ = *(volatile int*)gctl;
  if constexpr (TokenTiles == 1) {
    if (u == S && !st0) {
      if (!route_ids_published(gctl, M)) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
      for (int k = 0; k < 8; ++k) ev[k] = (tl + 32 * k < n) ? __ldcg(gids + tl + 32 * k) : -1;
    }
  }
  if (th == 0 && !st0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) { mbar_init(su32(&fullb[s]), 1); mbar_init(su32(&doneb[s]), S); mbar_init(su32(&helpb[s]), 1); }
    mbar_init(su32(tabb), 1); mbar_init(su32(gateb), 1); mbar_init(su32(nwb), 1);
  }
  __syncthreads();
  if (th == S * 32 && !st0) { tma(su32(tabb), su32(ids), gids, (4 * n + 15) & ~15); tma(su32(nwb), su32(nw), normw_g, 16384); }
  if constexpr (TokenTiles == 1) {
    if (u == S && !st0) {
      int pn_, np_;
      if (n <= 64) {
        unsigned bits_ = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) if ((unsigned)ev[k] < 32u) bits_ |= 1u << ev[k];
        const unsigned pm_ = __reduce_or_sync(0xffffffffu, bits_);
'''
    + _SHARED_SOURCE_19
    + r'''      const int Gs = (lo_ + 3) >> 2, Ge = (hi_ + 3) >> 2;
'''
    + _SHARED_SOURCE_39
    + r'''        if (tl == 0) tma(su32(&fullb[u2]), su32(ring + u2 * 35968), W13 + (long)e_ * eb13 + (long)b_ * 35968, 35968);
      }
    }
  }
  mbar_wait(su32(tabb), 0);
  if (th == 0) epS = ep_;
  int* pass = tab + 1;
  int* list = tab + 193;
{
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
  if (th < 32) {
    const int c = cnt[th], npc = (c + 8 * TokenTiles - 1) >> (2 + TokenTiles);
    const int wf = TokenTiles == 1 ? 4 : 5;
    const int own = npc > 0 ? (npc - 1) * wf + ((c - (npc - 1) * 8 * TokenTiles) <= 8 ? 4 : 5) : 0;
    int ps = c, pn = npc, cs = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int a_ = __shfl_up_sync(0xffffffffu, ps, d), b_ = __shfl_up_sync(0xffffffffu, pn, d), e_ = __shfl_up_sync(0xffffffffu, cs, d);
      if (th >= d) { ps += a_; pn += b_; cs += e_; }
    }
    const int cs_in = cs;
    ps -= c; pn -= npc; cs -= own;
    off[th] = ps;
    for (int q = 0, rest = c; q < npc; ++q, rest -= 8 * TokenTiles) {
      pass[3 * (pn + q)] = th; pass[3 * (pn + q) + 1] = ps + q * 8 * TokenTiles; pass[3 * (pn + q) + 2] = rest < 8 * TokenTiles ? rest : 8 * TokenTiles;
      gsp[2 * (pn + q)] = gs.v[th]; gsp[2 * (pn + q) + 1] = gs.v[32 + th];
'''
    + _SHARED_SOURCE_15
    + _SHARED_SOURCE_50
    + r'''  if constexpr (TokenTiles == 1) {
    int* t2p = t2p_;
    for (int i = th; i < 8 * 32; i += blockDim.x) t2p[i] = -1;
    __syncthreads();
    for (int i = th; i < tab[0] * 8; i += blockDim.x) {
      const int p = i >> 3, k = i & 7;
      if (k < pass[3 * p + 2]) { const int q = list[pass[3 * p + 1] + k]; t2p[p * 8 + (q >> 3)] = q; }
    }
    __syncthreads();
  }
  }
'''
    + _SHARED_SOURCE_52
    + r'''  }
  if (u < S) asm volatile("griddepcontrol.wait;" ::: "memory");
  int j = 0;
  if constexpr (TokenTiles == 1) {
    const int c = blockIdx.x;
    const int* t2p = t2p_;
    const int U = np * 256, D = np > 1 ? 0 : 0;
    int K = (U + G - 1) / G, g = 0;
#pragma unroll 1
    for (int it = 0; it < 3; ++it) { g = D ? (256 + K - D - 1) / (K - D) : 0; if (g > G - 1) g = G - 1; K = (U + D * g + G - 1) / G; }
    const int m_ = G - g;
    const int blo = c < m_ ? c * K : m_ * K + (c - m_) * (K - D);
    const int bhi = blo + (c < m_ ? K : K - D) < U ? blo + (c < m_ ? K : K - D) : U;
    if (u < S) {
      int nA = 0;
      for (int p = 0; p < np; ++p) nA += (511 - c) / G + 1;
      pass_c<1, S>(nA, 0, list, 0, 0, x, 8192, zero, 3, ring, red, fullb, doneb, j, sb, M);
      for (int p = blo >> 8; p < np && (p << 8) < bhi; ++p) {
        const int b0 = blo > (p << 8) ? blo - (p << 8) : 0, b1 = bhi < ((p + 1) << 8) ? bhi - (p << 8) : 256;
        if (b0 < b1) pass_c<1, S>(b1, b0, list, pass[3 * p + 1], pass[3 * p + 2], a, 8192, zero, 0, ring, red, fullb, doneb, j, sb);
      }
    } else if (u == S) {
      if (tl == 0) {
        for (int p = 0; p < np; ++p) {
          const char* we = W13 + (long)pass[3 * p] * eb13;
          for (int b = c; b < 512; b += G, ++j) {
            if (j < nfast) continue;
            int s = j % 4; if (j >= 4) mbar_wait(su32(&helpb[s]), ((j - 4) / 4) & 1);
            tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968);
          }
        }
        for (int p = blo >> 8; p < np && (p << 8) < bhi; ++p) {
          const int b0 = blo > (p << 8) ? blo - (p << 8) : 0, b1 = bhi < ((p + 1) << 8) ? bhi - (p << 8) : 256;
          const char* we = W2 + (long)pass[3 * p] * eb2;
          for (int b = b0; b < b1; ++b, ++j) {
            if (j < nfast) continue;
            int s = j % 4; if (j >= 4) mbar_wait(su32(&helpb[s]), ((j - 4) / 4) & 1);
            tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968);
          }
        }
      }
    } else {
      for (int p = 0; p < np; ++p) {
        const float gsf = gsp[2 * p];
        for (int b = c; b < 512; b += G, ++j) {
          int s = j % 4; mbar_wait(su32(&doneb[s]), (j / 4) & 1);
          helper_rt<S>(red + s * (S * 8 * 32), t2p + p * 8, (char*)a, 8192, b, gsf);
          __syncwarp();
          if (tl == 0) mbar_arrive(su32(&helpb[s]));
        }
      }
      mbar_wait(su32(nwb), 0);
      for (int p = blo >> 8; p < np && (p << 8) < bhi; ++p) {
        const int b0 = blo > (p << 8) ? blo - (p << 8) : 0, b1 = bhi < ((p + 1) << 8) ? bhi - (p << 8) : 256;
        const int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        const float gsf = gsp[2 * p + 1];
        float ns[2][2] = {};
        for (int b = b0; b < b1; ++b, ++j) {
          int s = j % 4; mbar_wait(su32(&doneb[s]), (j / 4) & 1);
          helper_b<S>(1, red + s * (S * 8 * 32), list, first, cnt_, (float*)y, ssg, nw, b, gsf, ns);
          __syncwarp();
          if (tl == 0) mbar_arrive(su32(&helpb[s]));
        }
        float q0 = ns[0][0], q1 = ns[0][1];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xffffffffu, q0, o); q1 += __shfl_xor_sync(0xffffffffu, q1, o); }
        const int i0 = first + (tl & 3) * 2;
        if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + SSI(list[i0]), q0);
        if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + SSI(list[i0 + 1]), q1);
      }
    }
  } else
'''
    + _SHARED_SOURCE_29
    + r'''    if (u < S) {
      int C = C0;
      for (int p = p0; p < np && C < hi; ++p) {
        int first = pass[3 * p + 1], cnt_ = pass[3 * p + 2];
        { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { if (cnt_ <= 8) pass_c<1, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); else if constexpr (TokenTiles > 1) pass_c<2, S>(bend, b, list, first, cnt_, in, 8192, zero, div, ring, red, fullb, doneb, j, sb); } } (C) = C1; }
      }
    } else if (u == S) {
      if (tl == 0) {
        int C = C0;
        for (int p = p0; p < np && C < hi; ++p) {
          int e = pass[3 * p];
          const char* we = W + (long)e * eb;
          { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { for (; b < bend; ++b, ++j) { if (j < nfast) continue; int s = j % 4; if (j >= 4) mbar_wait(su32(&helpb[s]), ((j - 4) / 4) & 1); tma(su32(&fullb[s]), su32(ring + s * 35968), we + (long)b * 35968, 35968); } } } (C) = C1; }
'''
    + _SHARED_SOURCE_42
    + r'''
#pragma unroll
#pragma unroll
 { int w_ = pass[3 * (p) + 2] <= 8 ? 4 : 5; int C1 = (C) + (w_ << lgrb); int a_ = (C) > lo ? (C) : lo, z_ = C1 < hi ? C1 : hi; if (a_ < z_) { int b = ((w_) == 4 ? (a_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(a_ - (C) + w_ - 1) * 52429u) >> 18)), bend = ((w_) == 4 ? (z_ - (C) + w_ - 1) >> 2 : (int)(((unsigned)(z_ - (C) + w_ - 1) * 52429u) >> 18)); { float ns[2][2] = {}; for (; b < bend; ++b, ++j) { int s = j % 4; mbar_wait(su32(&doneb[s]), (j / 4) & 1); if (ph) helper_b<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, (float*)out, ssg, nw, b, gsf, ns); else helper_rb<S>(nt, red + s * (S * 8 * 32), list, first, cnt_, out, 8192, b, gsf); __syncwarp(); if (tl == 0) mbar_arrive(su32(&helpb[s])); } if (ph) { for (int nn = 0; nn < 2; ++nn) { if (nn >= nt) break; float p0 = ns[nn][0], p1 = ns[nn][1]; for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); } const int i0 = first + nn * 8 + (tl & 3) * 2; if (tl < 4 && i0 < first + cnt_) atomicAdd(ssg + SSI(list[i0]), p0); if (tl < 4 && i0 + 1 < first + cnt_) atomicAdd(ssg + SSI(list[i0 + 1]), p1); } } } } (C) = C1; }
      }
    }
  }
  if (u == S + 1) { __threadfence(); __syncwarp(); if (tl == 0) atomicAdd(gc, 1); }
'''
    + _SHARED_SOURCE_8
    + r'''  for (int s = 0; s < 8; ++s) { lv[s] = fin_ok && it < M * 4 && (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }
  if (th == 0) {
    int v_;
    do { asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v_) : "l"(gc) : "memory"); } while (v_ < G);
'''
    + _SHARED_SOURCE_16
    + r'''    for (int s = 0; s < 8; ++s) { lv[s] = (unsigned)ids[tk * 8 + s] < 32u; wv[s] = lv[s] ? __ldg(tw + tk * 8 + s) : 0.f; }
    fin(tk, col, lv, wv);
  }
}
template <int TokenTiles>
__global__ __maxnreg__(168) void ring4_all_retryprobe(const char* W13, const char* W2, long eb13, long eb2, const int* gids, int n, const char* x, const char* a, char* y,
                      const char* zero, GS gs, const float* normw_g, float* ssg, const float* tw, char* outp, int M, int* gc, uint64_t* sb) {
  __shared__ __align__(64) char ring[4 * 35968];
  __shared__ __align__(16) float red[4 * 8 * 8 * 32];
  __shared__ uint64_t fullb[4], doneb[4], helpb[4], tabb[1], gateb[1], nwb[1];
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
  all_body<8, TokenTiles>(W13, W2, eb13, eb2, gids, n, x, a, y, zero, gs, normw_g, ssg, tw, outp, M, gc, sb, ring, red, fullb, doneb, helpb, tabb, gateb, nwb, nw, fcnt, tab, ids, cnt, off, gsp, mask, pre, dl);
}
void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,
             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl) {
  GS g; memcpy(g.v, gs.data_ptr(), sizeof(g.v));
  const int M = (int)out.size(0);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim=dim3(132); cfg.blockDim=dim3(320);
  cfg.stream=at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute attr={};
  attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed=1; cfg.attrs=&attr; cfg.numAttrs=1;
  cudaLaunchKernelEx(&cfg, ring4_all_retryprobe<1>, (const char*)W13.data_ptr(), (const char*)W2.data_ptr(), eb13, eb2, (const int*)ids.data_ptr(), (int)ids.numel(), (const char*)x.data_ptr(), (const char*)a.data_ptr(), (char*)y.data_ptr(), (const char*)zero.data_ptr(), g, (const float*)normw.data_ptr(), (float*)ss.data_ptr(), (const float*)tw.data_ptr(), (char*)out.data_ptr(), M, (int*)gc.data_ptr(), (uint64_t*)gctl.data_ptr());
}
''')

_EXPERT_FUSED_CUDA = (r'''#ifndef FUSED_ROUTE_GATHER
#define FUSED_ROUTE_GATHER 0
#endif
#if !defined(EXPERT_TINY_KERNEL)
#define EXPERT_TINY_KERNEL 0
#endif

#if EXPERT_TINY_KERNEL
#define EXPERT_WARPGROUP_KERNEL 0
#define FUSED_NOLOAD 0
#endif
#if !EXPERT_TINY_KERNEL
#endif
#define FUSED_USE_TMA 1
#if EXPERT_TINY_KERNEL
#else
#endif
#define FUSED_RLOAD 1
#if EXPERT_TINY_KERNEL
#endif
#define FUSED_WGSFINSS 1
#if EXPERT_TINY_KERNEL
#define FUSED_FINCOL 1
#else
#if !defined(EXPERT_FENCE_OUTPUTS)
#define EXPERT_FENCE_OUTPUTS 0
#endif
#define FUSED_MFIN 1
#define FUSED_B4L 0
#define FUSED_MFS 0
#if !EXPERT_WARPGROUP_KERNEL
#undef FUSED_MFIN
#define FUSED_MFIN 0
#undef FUSED_B4L
#define FUSED_B4L 0
#endif
#if !defined(FUSED_FINCOL)
#define FUSED_FINCOL 1
#endif
#endif
#define FUSED_WGMIN 9
#if EXPERT_TINY_KERNEL
#endif
#define FUSED_XPRE 1
#define FAST1_ARCH 1
#if !EXPERT_TINY_KERNEL
#if !defined(FUSED_FAST1)
#define FUSED_FAST1 3
#endif
#endif
#define FAST1_ON (FUSED_FAST1 > 0 && FUSED_TINY && FAST1_ARCH && FUSED_USE_TMA)
#if EXPERT_TINY_KERNEL
#define FUSED_CPFF 1
#define FUSED_FCOSTBB FUSED_FCOSTB
#else
#if !defined(FUSED_CPFF)
#define FUSED_CPFF 1
#endif
#if !defined(FUSED_FCOSTBB)
#define FUSED_FCOSTBB FUSED_FCOSTB
#endif
#endif
#define FUSED_FCOSTSB FUSED_FCOST
#define FUSED_DYN 1
#if EXPERT_TINY_KERNEL
#define FUSED_DYNK 4
#else
#if !defined(FUSED_DYNK)
#define FUSED_DYNK 4
#endif
#endif
#define FUSED_TDYN 0
#define SKDYN (FUSED_DYN && (!FUSED_TINY || FUSED_TDYN) && FAST1_ARCH && FUSED_USE_TMA && FUSED_SKT == 8 && !FUSED_XPF && !FUSED_NOLOAD)
#define FUSED_FT_T 64
#if EXPERT_TINY_KERNEL
#define FUSED_EARLYN 1
#else
#define FUSED_TINY 0
#if !defined(EXPERT_CONSUMER_WARPS)
#define EXPERT_CONSUMER_WARPS 8
#endif
#if !defined(FUSED_EARLYN)
#define FUSED_EARLYN 1
#endif
#endif
#define FUSED_BIGM 64
#if EXPERT_TINY_KERNEL
#endif
#define FUSED_XPF 0
#if EXPERT_TINY_KERNEL
#define FUSED_CPF 1
#else
#if !defined(FUSED_CPF)
#define FUSED_CPF 1
#endif
#endif
#define FUSED_FATSTATIC 1
#define FUSED_FCOST 40
#if EXPERT_TINY_KERNEL
#define FUSED_FCOSTB 40
#else
#if !defined(FUSED_FCOSTB)
#define FUSED_FCOSTB 40
#endif
#define EXPERT_WARP_SPECIALIZED 0
#if !defined(EXPERT_WARPGROUP_KERNEL)
#define EXPERT_WARPGROUP_KERNEL 0
#endif
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#if EXPERT_TINY_KERNEL
#define WARP_IDX(t) ((t) >> 5)
#else
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#endif
#if !defined(EXPERT_DIRECT_SCALE_DECODE)
#define EXPERT_DIRECT_SCALE_DECODE 0
#endif
#if !EXPERT_TINY_KERNEL
#endif
#define FUSED_WSNR 4
#if !EXPERT_TINY_KERNEL
#define FUSED_NOLOAD 0
#endif
namespace fused {
#if EXPERT_TINY_KERNEL
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#else
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#endif
constexpr int HD = 4096, ID = 4096;
constexpr int NW = EXPERT_CONSUMER_WARPS, NT = NW * 32;
#ifndef FUSED_SETMAXNREG
#define FUSED_SETMAXNREG 0
#endif
constexpr int NTL = NT + (EXPERT_WARPGROUP_KERNEL ? (FUSED_SETMAXNREG ? 128 : 64) : EXPERT_WARP_SPECIALIZED ? 32 : 0);
constexpr int NTJ = NT + (EXPERT_WARPGROUP_KERNEL ? 64 : EXPERT_WARP_SPECIALIZED ? 32 : 0);
constexpr int NRB = EXPERT_WARP_SPECIALIZED ? FUSED_WSNR : 2;
#if EXPERT_TINY_KERNEL
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTJ) : "memory")
#else
#if EXPERT_WARP_SPECIALIZED || EXPERT_WARPGROUP_KERNEL
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTJ) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
#endif
constexpr int NCH = 64 / NW;
#define FUSED_SKT 8
constexpr int SK_T = FUSED_SKT;
constexpr int RED_W = FUSED_SKT > 8 ? 8 : 4;
static_assert(!EXPERT_WARP_SPECIALIZED || FUSED_SKT == 8, "EXPERT_WARP_SPECIALIZED assumes single-tile skinny jobs");
constexpr int FT_T = FUSED_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * FUSED_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(FUSED_NSF <= 7 && FUSED_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
#if EXPERT_TINY_KERNEL
constexpr int XP_SK = HD + 8;
#endif
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
#if EXPERT_TINY_KERNEL
constexpr int NST = 3;
#endif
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
#if !EXPERT_TINY_KERNEL
  int* mfl;
#endif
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
#if EXPERT_TINY_KERNEL
  float red[NRB][NW][32][RED_W];
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[4];
  uint64_t bars[12];
#else
#if !EXPERT_WARPGROUP_KERNEL
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if EXPERT_WARPGROUP_KERNEL
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];
#endif
#if EXPERT_WARPGROUP_KERNEL
  int wgr[4];
#endif
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
#if EXPERT_TINY_KERNEL
  int njF, njS, unit;
#else
  int njF, njS;
#endif
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
#if EXPERT_TINY_KERNEL
  int unit_next, unit_next2;
#endif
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
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
#if EXPERT_TINY_KERNEL
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }
#endif
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#if EXPERT_TINY_KERNEL
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#endif
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

#if EXPERT_TINY_KERNEL
#else
#endif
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
#if EXPERT_TINY_KERNEL
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
}
#endif
__device__ void early_issue(const Params& p, Smem& S);

#if EXPERT_WARPGROUP_KERNEL && FUSED_ROUTE_GATHER
__device__ __forceinline__ void copy_route_row(const Params& p, int token, int base, int r, int cnt) {
  const int lane = threadIdx.x & 31, ntt = (cnt + 7) >> 3;
  const int sw = 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
#pragma unroll 1
  for (int cb0 = 0; cb0 < 16; cb0 += 8) {
    uint4 v[8];
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int cb = cb0 + z;
      const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)token * HD + cb * 256) + sw;
      v[z] = make_uint4(__ldg(xs), __ldg(xs + 32), __ldg(xs + 64), __ldg(xs + 96));
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int cb = cb0 + z;
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)base * HD) + (((cb * ntt + (r >> 3)) * 32 + lane) * 8 + (r & 7));
      *dst = v[z];
    }
  }
}
#endif
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if EXPERT_TINY_KERNEL
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldcg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#else
#if FUSED_RLOAD && EXPERT_WARPGROUP_KERNEL
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldcg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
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
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldcg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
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
#if EXPERT_WARPGROUP_KERNEL
    const int padr = nfj ? (nfj - 1) * FT_T + (((tot - (nfj - 1) * FT_T) + 7) & ~7) : 0;
    int pr = padr;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, pr, d); if (lane >= d) pr += v; }
    const int ptot = __shfl_sync(0xffffffffu, pr, 31), pbase = pr - padr;
#if FUSED_ROUTE_GATHER
    S.forder[lane] = (nfj ? pbase : ptot + (si - nsj) * 8) - off;
#endif
#endif
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
#if EXPERT_WARPGROUP_KERNEL
      S.jrow[fj + q] = pbase + q * FT_T;
#endif
    }
    if (nsj) {
      S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
#if EXPERT_WARPGROUP_KERNEL
      S.jrow[sj] = ptot + (sj - nfTot) * 8;
#endif
    }
    if (lane == 0) {
      S.njF = nfTot; S.njS = nsTot;
#if EXPERT_WARPGROUP_KERNEL
      S.jrow[nfTot + nsTot] = ptot + nsTot * 8;
#endif
    }
    __syncwarp();
#if EXPERT_TINY_KERNEL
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
#else
#if !EXPERT_WARPGROUP_KERNEL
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
#endif
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
#if EXPERT_WARPGROUP_KERNEL && FUSED_ROUTE_GATHER
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int routeR = S.jrow[S.njF + S.njS];
  const float routeInvG = __fdividef(1.f, (float)gridDim.x);
  const int routeQ0 = muldiv_g(routeR, blockIdx.x, gridDim.x, routeInvG);
  const int routeQ1 = muldiv_g(routeR, blockIdx.x + 1, gridDim.x, routeInvG);
#endif
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
#if EXPERT_WARPGROUP_KERNEL && FUSED_ROUTE_GATHER
    int qi = -1, padq = -1;
    if (e >= 0) {
      qi = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[qi] = (short)i;
      S.pos[i] = (short)qi;
      padq = qi + S.forder[e];
    } else if (i < i1) S.pos[i] = -1;
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
    unsigned todo = __ballot_sync(0xffffffffu, padq >= routeQ0 && padq < routeQ1);
    while (todo) {
      const int who = __ffs(todo) - 1;
      const int row_i = __shfl_sync(0xffffffffu, i, who), row_q = __shfl_sync(0xffffffffu, qi, who);
      const int row_e = __shfl_sync(0xffffffffu, e, who), row_pad = __shfl_sync(0xffffffffu, padq, who);
      const int rank = row_q - S.off[row_e], tot = S.cnt[row_e];
      const int jstart = tot > SK_T ? (rank / FT_T) * FT_T : 0;
      const int r = rank - jstart, cnt = min(FT_T, tot - jstart);
      copy_route_row(p, row_i >> 3, row_pad - r, r, cnt);
      todo &= todo - 1;
    }
#else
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
#endif
  }
#if EXPERT_WARPGROUP_KERNEL && FUSED_ROUTE_GATHER
  if (EXPERT_FENCE_OUTPUTS) asm volatile("fence.proxy.async.global;\n" ::: "memory");
#endif
  CTA_SYNC();
#if EXPERT_TINY_KERNEL
}
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
  const int rbs = PB ? RB_B : RB_A;
  const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
  const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
  for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
  s = ldg_stream(sb);
}
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = threadIdx.x;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
#endif
}

__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(v));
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
#if EXPERT_TINY_KERNEL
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
#else
#define FUSED_SC6S 0
#if !defined(EXPERT_SIX_BIT_SCALES)
#define EXPERT_SIX_BIT_SCALES 0
#endif
constexpr int UNIT_CODES = 32768, UNIT_SC = FUSED_SC6S ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if EXPERT_DIRECT_SCALE_DECODE
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
#if !EXPERT_TINY_KERNEL
#define SCK ((FUSED_SC6S ? 4u : 16u))
__device__ __forceinline__ uint4 sc_load(const unsigned char* slot, int warp, int lane) {
  return *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
}
#endif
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
#if EXPERT_TINY_KERNEL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && FUSED_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
#else
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if EXPERT_TINY_KERNEL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && FUSED_USE_TMA
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
#else
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#endif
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
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldcg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldcg(src + c * 8 + 1);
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
      v = PB ? __ldcg(src) : __ldcg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
#if EXPERT_TINY_KERNEL
  const uint32_t k16 = 16u + p.zero;
#else
  const uint32_t k16 = SCK + p.zero;
#endif
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
#if EXPERT_TINY_KERNEL
  if (nU <= 0) return;
#else
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
#endif
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = FUSED_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
#if EXPERT_TINY_KERNEL
  for (int i = pre; i < FUSED_NS; ++i) {
    const int sl = (seq0 + i) % FUSED_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
#else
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
    for (int i = pre; i < FUSED_NS; ++i) {
      const int sl = (seq0 + i) % FUSED_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < FUSED_NS) CTA_SYNC();
#endif
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
#if EXPERT_TINY_KERNEL
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
#else
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % FUSED_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % FUSED_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
#endif
    float nwn0 = 0.f, nwn1 = 0.f;
#if EXPERT_TINY_KERNEL
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
#else
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % FUSED_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
#endif
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (FUSED_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % FUSED_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / FUSED_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if EXPERT_TINY_KERNEL
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#else
#if EXPERT_CONSUMER_WARPS == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = sc_load(slot, warp, lane);
#endif
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if EXPERT_TINY_KERNEL
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if EXPERT_DIRECT_SCALE_DECODE
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if EXPERT_TINY_KERNEL
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
#if EXPERT_TINY_KERNEL
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#else
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
#if EXPERT_TINY_KERNEL
    if (i + FUSED_NS < nU) ring_issue_all<PB>(p, S, v + FUSED_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + FUSED_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + FUSED_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
#else
    if (tid == 0) {
      if (i + FUSED_NS < nU) { ring_issue<PB>(p, S, v + FUSED_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
#endif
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
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16((SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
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
#if !EXPERT_TINY_KERNEL
    ++nproc;
#endif
  }
#if EXPERT_TINY_KERNEL
  seq = seq0 + nU;
#else
  seq = seq0 + nproc;
#endif
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
#if EXPERT_TINY_KERNEL
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
#else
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
#endif
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
constexpr int NSF = FUSED_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if EXPERT_TINY_KERNEL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && FUSED_USE_TMA
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
#else
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#endif
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
#if EXPERT_TINY_KERNEL
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
#endif
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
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
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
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
#if EXPERT_TINY_KERNEL
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#else
#if EXPERT_CONSUMER_WARPS == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if EXPERT_TINY_KERNEL
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#else
#if EXPERT_CONSUMER_WARPS == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#endif
#if EXPERT_DIRECT_SCALE_DECODE
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if EXPERT_TINY_KERNEL
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#else
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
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
#if EXPERT_TINY_KERNEL
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#else
#if EXPERT_CONSUMER_WARPS == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if EXPERT_TINY_KERNEL
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#else
#if EXPERT_CONSUMER_WARPS == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if EXPERT_TINY_KERNEL
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#else
#if EXPERT_CONSUMER_WARPS == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
#endif
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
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
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && FUSED_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= FUSED_WGMIN; };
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
  if (FUSED_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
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
      if (FUSED_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      CTA_SYNC();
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
      CTA_SYNC();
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
#if EXPERT_TINY_KERNEL
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#else
#if EXPERT_CONSUMER_WARPS == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if EXPERT_TINY_KERNEL
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
#if EXPERT_CONSUMER_WARPS == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
#endif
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
  CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if EXPERT_TINY_KERNEL
  return;
#else
#if FAST1_ON || EXPERT_WARPGROUP_KERNEL
  return;
#endif
#endif
  if (FUSED_FATSTATIC && S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if EXPERT_TINY_KERNEL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && FUSED_USE_TMA
  const int n = min(FUSED_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(FUSED_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
}
static_assert(!EXPERT_WARP_SPECIALIZED || !FUSED_WSBL || FUSED_WSBLK <= FUSED_WSNR, "FUSED_WSBLK must not exceed FUSED_WSNR");
#define FUSED_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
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
    if (PB && warp < FUSED_WSBLK && i == nU - 1 - warp) {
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
    const int sl = q % FUSED_NS;
    mbar_wait(bars + sl, (uint32_t)((q / FUSED_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if EXPERT_DIRECT_SCALE_DECODE
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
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
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + FUSED_NS < N) ws_issue(p, S, q + FUSED_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(FUSED_WSBL && PB && i >= nU - FUSED_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
  }
  if (PB && warp < FUSED_WSBLK && warp < nU) {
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
  const int sl = q % FUSED_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < FUSED_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (FUSED_WSB && FUSED_WSBL) ? N - min(FUSED_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!FUSED_WSRF && !FUSED_WSB && lane == 0 && q + FUSED_NS < N) {
      mbar_wait(S.wse + q % FUSED_NS, (uint32_t)((q / FUSED_NS) & 1));
      ws_issue(p, S, q + FUSED_NS, nA, a0, b0, ring);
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
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16((SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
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
  WS_JOIN();
#else
  const int n = min(FUSED_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#endif
}
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? FUSED_FCOSTBB : FUSED_FCOSTB) : (PB ? FUSED_FCOSTSB : FUSED_FCOST);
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
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL
#define FUSED_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = FUSED_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = EXPERT_SIX_BIT_SCALES ? 8960 : 9216;
constexpr int WGS_STG = EXPERT_SIX_BIT_SCALES ? 35840 : 36864;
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
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + ((FUSED_MFIN && EXPERT_ALTERNATE_INPUT_FLAGS) ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + ((FUSED_MFIN && EXPERT_ALTERNATE_WEIGHT_FLAGS) ? mf_gen(S) * (JMAX * 16) : 0); }
#define FUSED_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define FUSED_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {FUSED_WGSA};
constexpr int WGS_CB[8] = {FUSED_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef FUSED_WGSREORD
#define FUSED_WGSREORD 1
#endif
#define FUSED_GATHB 8
#define FUSED_WGSPR 1
#define EXPERT_DIRECT_GATE_UP false
#define EXPERT_DIRECT_DOWN true
#define FUSED_WGSFCI 4
#define FUSED_WGSGS 2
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
  return (FUSED_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_ranges_par(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 8, 64;\n" ::: "memory");
  asm volatile("bar.arrive 2, %0;\n" ::"n"(NTJ) : "memory");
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
      if (n == 1) mbar_wait(S.bars + BX_E + WGS_NX, 0u);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
#ifndef FUSED_WGSU
#define FUSED_WGSU 80
#define FUSED_WGSUB 70
#endif
__device__ __forceinline__ void wgs_ranges_fast(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  if (nj > 32) { wgs_ranges_par(p, S); return; }
  const int lane = threadIdx.x & 31;
  uint32_t a = 0, b = 0;
  if (lane < nj) {
    const int cnt = S.jC[lane];
    a = ((uint32_t)wgs_cost(0, cnt) * 16u + FUSED_WGSU) << 5;
    b = ((uint32_t)wgs_cost(1, cnt) * 16u + FUSED_WGSUB) << 4;
  }
  uint32_t sa = a, sb = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t ta = __shfl_up_sync(0xffffffffu, sa, d), tb = __shfl_up_sync(0xffffffffu, sb, d);
    if (lane >= d) { sa += ta; sb += tb; }
  }
  const uint32_t ea = sa - a, eb = sb - b;
  const uint32_t totA = __shfl_sync(0xffffffffu, sa, 31), totB = __shfl_sync(0xffffffffu, sb, 31);
  if (lane < nj) { S.wcp[lane] = (int)ea; S.wcpB[lane] = (int)eb; }
  if (lane == 0) { S.wcp[nj] = (int)totA; S.wcpB[nj] = (int)totB; S.wtot = totA; S.wtotB = totB; }
  const int c = blockIdx.x, G = gridDim.x;
  const int pbq = (lane >> 1) & 1, endq = lane & 1;
  const uint32_t totq = pbq ? totB : totA;
  const bool lastq = endq && (c == G - 1);
  const uint32_t xq = totq * (uint32_t)(endq ? c + 1 : c) / (uint32_t)G;
  int jj = 0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t x = __shfl_sync(0xffffffffu, xq, q);
    const uint32_t e = (q >> 1) ? eb : ea;
    const unsigned bal = __ballot_sync(0xffffffffu, lane < nj && e <= x);
    if (lane == q) jj = __popc(bal) - 1;
  }
  const int jc = jj < 0 ? 0 : jj;
  const uint32_t preA = __shfl_sync(0xffffffffu, ea, jc), preB = __shfl_sync(0xffffffffu, eb, jc);
  const uint32_t preq = pbq ? preB : preA;
  const uint32_t cs = (uint32_t)wgs_cost(pbq, S.jC[jc]), U = pbq ? FUSED_WGSUB : FUSED_WGSU, cu = 16u * cs + U;
  const uint32_t r = xq - preq, un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
  int g = (jc << (9 - pbq)) + (int)(un * 16u + st);
  if (lastq) g = nj << (9 - pbq);
  if (nj == 0) g = 0;
  if (lane < 4) S.wgr[lane] = g;
  __syncwarp();
}
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if FUSED_MFIN && EXPERT_RETAIN_TOKEN_ROWS
  if ((threadIdx.x & 31) == 0) {
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  __syncwarp();
  __threadfence_block();
  asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges_fast(p, S);
  __syncwarp();
  asm volatile("bar.sync 8, 64;\n" ::: "memory");
  WS_JOIN();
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
        if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }
      }
      if (pb) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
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
  { int lo = 0, hi = nj; while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.jrow[mid] <= q0) lo = mid; else hi = mid; } j = lo; }
  const int j0 = j;
#if !FUSED_ROUTE_GATHER
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = FUSED_GATHB;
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
            v[k] = make_uint4(__ldcg(xs32), __ldcg(xs32 + 32), __ldcg(xs32 + 64), __ldcg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  if (EXPERT_FENCE_OUTPUTS) asm volatile("fence.proxy.async.global;\n" ::: "memory");
  CTA_SYNC();
#endif
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      if (jj < j0) jj = j0;
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
    mbar_arrive1(S.bars + BX_E + WGS_NX);
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
#if FUSED_SETMAXNREG
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float hg=0.5f*gt;float tv;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tv) : "f"(hg));
        const float v = fmaf(hg, tv, hg) * up;
#else
      {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float hg=0.5f*gt;float tv;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tv) : "f"(hg));
        const float v = tk < cnt ? fmaf(hg, tv, hg) * up : 0.f;
#endif
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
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
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if (pd.kind == 1 || pd.kind == 4) {
    if (EXPERT_FENCE_OUTPUTS && pd.kind == 1) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    CTA_SYNC();
    if (tid == 0 && pd.kind != 4) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(4) : "memory");
    pd.kind = 0;
    return;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 4) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + (EXPERT_COMPLETION_PER_SLOT ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (PB ? EXPERT_DIRECT_DOWN : EXPERT_DIRECT_GATE_UP);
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
  if (!PB) {
    if (EXPERT_FENCE_OUTPUTS) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (EXPERT_SIX_BIT_SCALES ? 4u : 16u) + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = FUSED_WGSGS;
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
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if EXPERT_SIX_BIT_SCALES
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
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !EXPERT_SIX_BIT_SCALES
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
#if EXPERT_SIX_BIT_SCALES
          const uint32_t sgp = sgs[js];
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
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
        if (FIRST && ci == FUSED_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    wg_wait<0>();
    if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
    prev = -1;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0 && prev >= 0) mbar_arrive1(S.bars + BX_E + prev);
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
    pd = WgsPend{((PB ? EXPERT_DIRECT_DOWN : EXPERT_DIRECT_GATE_UP) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
  else pd = WgsPend{4, u, EXPERT_COMPLETION_PER_SLOT ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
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
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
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
#define FUSED_WGSU 80
#define FUSED_WGSUB 70
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? FUSED_WGSUB : FUSED_WGSU; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + FUSED_WGSU) << 5;
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + FUSED_WGSUB) << 4;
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
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  uint32_t carryA = 0, carryB = 0;
  for (int base = 0; base < nj; base += 32) {
    const int j = base + lane;
    uint32_t a = 0, b = 0;
    if (j < nj) {
      const int cnt = S.jC[j];
      a = ((uint32_t)wgs_cost(0, cnt) * 16u + FUSED_WGSU) << 5;
      b = ((uint32_t)wgs_cost(1, cnt) * 16u + FUSED_WGSUB) << 4;
    }
    uint32_t sa = a, sb = b;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t ta = __shfl_up_sync(0xffffffffu, sa, d), tb = __shfl_up_sync(0xffffffffu, sb, d);
      if (lane >= d) { sa += ta; sb += tb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carryA + sa - a); S.wcpB[j] = (int)(carryB + sb - b); }
    carryA += __shfl_sync(0xffffffffu, sa, 31);
    carryB += __shfl_sync(0xffffffffu, sb, 31);
  }
  if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }
  __syncwarp();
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
#endif
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if EXPERT_TINY_KERNEL
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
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
      cpf = FUSED_CPFF || njF == 0;
    }
  }
#if EXPERT_TINY_KERNEL
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + FUSED_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}
__device__ __forceinline__ float* ss_cur() {
#if EXPERT_TINY_KERNEL
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#else
#if EXPERT_WARPGROUP_KERNEL
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;

#if EXPERT_WARPGROUP_KERNEL && !FUSED_SETMAXNREG
  if (p.M > 128) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#if EXPERT_TINY_KERNEL
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldcg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldcg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < FUSED_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, FUSED_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldcg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
    if (ln == 0) {
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(FUSED_FAST1, v1 - v0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#else
#if EXPERT_WARPGROUP_KERNEL
  if (tid >= NT) {
#if FUSED_SETMAXNREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= NT + 64) return;
#endif
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#if FUSED_SETMAXNREG
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
#endif
#endif
#endif
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (EXPERT_DIRECT_SCALE_DECODE ? 0 : 256); i += NT) {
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
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    mbar_init(S.bars + BX_E + WGS_NX, 1);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if EXPERT_TINY_KERNEL || !(FUSED_MFIN && EXPERT_RETAIN_TOKEN_ROWS)
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
#if !EXPERT_TINY_KERNEL
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL && FUSED_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
#endif

#if EXPERT_TINY_KERNEL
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
  WS_JOIN();
  run_phase<false, BIG>(p, S, xbuf);

  run_phase<true, BIG>(p, S, xbuf);

  WS_JOIN();
#else
#if FUSED_MFIN && EXPERT_WARPGROUP_KERNEL && EXPERT_RETAIN_TOKEN_ROWS
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 32) : "memory");
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
#else
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if EXPERT_WARPGROUP_KERNEL
#if !FUSED_SETMAXNREG
  if (p.M <= 128) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  CTA_SYNC();
  wgs_gather(p, S);

  WS_JOIN();

  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);

    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);

  }
#else
  run_phase<false, BIG>(p, S, xbuf);

  run_phase<true, BIG>(p, S, xbuf);

#endif
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if EXPERT_TINY_KERNEL
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldcg(p.topk_w + tkp * 8 + s) : 0.f;
  }
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();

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
'''
    + _SHARED_SOURCE_43
    + r'''    uint2 o;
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
#else
#if !(FUSED_MFIN && EXPERT_WARPGROUP_KERNEL && EXPERT_SKIP_GLOBAL_BARRIER)
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();

  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
#endif
#if EXPERT_WARPGROUP_KERNEL && FUSED_WGSFINSS
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
      const int tkB = tk0 + gridDim.x;
      const bool hasB = tkB < p.M;
      CTA_SYNC();
      unsigned okmask;
      {
        int v = 0;
        if (lane < 8) v = S.pos[tk0 * 8 + lane] >= 0;
        else if (lane < 16 && hasB) v = S.pos[tkB * 8 + (lane - 8)] >= 0;
        okmask = __ballot_sync(0xffffffffu, v);
      }
      if (tid < 16 && (tid < 8 || hasB)) {
        const int tkx = tid < 8 ? tk0 : tkB;
        const int sx = tid & 7;
        red[NW * 16 + 16 + tid] = S.pos[tkx * 8 + sx] >= 0 ? p.topk_w[tkx * 8 + sx] : 0.f;
      }
      uint4* rows = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(xbuf) + 4096);
      {
        unsigned pend = okmask;
        for (int n = 0;; ++n) {
          unsigned m = pend;
#pragma unroll 1
          while (m) {
            const int k = __ffs((int)m) - 1;
            m &= m - 1;
            const int q = S.pos[(k < 8 ? tk0 : tkB) * 8 + (k & 7)];
            const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)q * HD) + tid;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(rows + __popc(okmask & ((1u << k) - 1)) * NT + tid)), "l"(src) : "memory");
          }
          asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
          m = pend;
#pragma unroll 1
          while (m) {
            const int k = __ffs((int)m) - 1;
            m &= m - 1;
            const uint4 c = rows[__popc(okmask & ((1u << k) - 1)) * NT + tid];
            const unsigned w[4] = {c.x, c.y, c.z, c.w};
            bool bad = false;
#pragma unroll
            for (int i = 0; i < 4; ++i) bad |= ((w[i] & 0xffffu) == 0xffffu) | ((w[i] >> 16) == 0xffffu);
            if (!bad) pend &= ~(1u << k);
          }
          if (!pend || n >= 4000000) break;
          if (FUSED_MFS) __nanosleep(FUSED_MFS);
        }
        unsigned m = okmask;
#pragma unroll 1
        while (m) {
          const int k = __ffs((int)m) - 1;
          m &= m - 1;
          const int q = S.pos[(k < 8 ? tk0 : tkB) * 8 + (k & 7)];
          *(reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)q * HD) + tid) = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        }
      }
      {
        unsigned m = okmask;
        int rank = 0;
#pragma unroll 1
        while (m) {
          const int k = __ffs((int)m) - 1;
          m &= m - 1;
          const uint4 yr = rows[rank * NT + tid];
          ++rank;
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
          float v = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0) red[warp * 16 + k] = v;
        }
      }
      CTA_SYNC();
      if (tid < 16) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 16 + tid];
        red[NW * 16 + tid] = tsum;
      }
      CTA_SYNC();
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        const int tk = h == 0 ? tk0 : tkB;
        if (h == 0 || hasB) {
          float acc[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = 0.f;
          unsigned m = (okmask >> (8 * h)) & 0xffu;
          int rank = h == 0 ? 0 : __popc(okmask & 0xffu);
#pragma unroll 1
          while (m) {
            const int sl = __ffs((int)m) - 1;
            m &= m - 1;
            const float rw = red[NW * 16 + 16 + h * 8 + sl], r = rsqrtf(red[NW * 16 + h * 8 + sl] * (1.f / HD) + 1e-8f);
            const uint4 yr = rows[rank * NT + tid];
            ++rank;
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
      CTA_SYNC();
    }
  }
#else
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
#endif
#endif

}
}
static size_t fused_smem_bytes() {
  size_t base = ((sizeof(fused::Smem) + 127) / 128) * 128;
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL
  return base + (size_t)fused::WGS_NS * fused::UNIT_BYTES + (size_t)fused::WGS_NX * fused::WGS_XS;
#endif
#endif
  size_t xa = (size_t)FUSED_NS * fused::UNIT_BYTES + (FUSED_SKT > 8 ? (size_t)fused::NW * 8 * fused::X1P * 2 : 0);
  size_t xb = (size_t)fused::NSF * fused::UNIT_BYTES + 2 * (size_t)fused::FT_T * fused::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

#if !EXPERT_TINY_KERNEL
#endif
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
#if EXPERT_TINY_KERNEL
  p.wAs = nullptr; p.wBs = nullptr;
#else
#if EXPERT_WARPGROUP_KERNEL
  TORCH_CHECK(w.size() > 13, "EXPERT_WARPGROUP_KERNEL needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)fused::EMAX + (size_t)fused::EMAX * fused::HD + fused::WGS_FIXF,
              "EXPERT_WARPGROUP_KERNEL needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL && FUSED_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + fused::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
#if !EXPERT_TINY_KERNEL
#if EXPERT_WARPGROUP_KERNEL
  p.mfl = ib + 8 + 1024 + fused::EMAX;
#else
  p.mfl = nullptr;
#endif
#endif
  p.ybuf = p.ss + fused::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if EXPERT_TINY_KERNEL
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#else
#if EXPERT_WARPGROUP_KERNEL
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)fused::EMAX + 2 * (size_t)fused::WGS_XROWS) * fused::HD,
              "EXPERT_WARPGROUP_KERNEL needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)fused::EMAX * fused::HD;
  p.xB = p.xA + (size_t)fused::WGS_XROWS * fused::HD;
  p.xready = ib + 8 + 512;
  p.xready = p.mfl + fused::MF_XR;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)fused::EMAX * fused::HD + (size_t)2 * fused::WGS_SLOTS * 4 * fused::WGS_FIXW) + 2 * fused::WGS_SLOTS * 4;
  p.doneAs = p.mfl + fused::MF_DA;
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + fused::EMAX + fused::MF_INTS), "MFIN needs the flag region in scratch[0]");
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = fused_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(fused::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(fused::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(fused::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= FUSED_BIGM) cudaLaunchKernelEx(&cfg, fused::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, fused::moe_fused<false>, p);
    return;
  }
}
''')

_EXPERT_CUDA_INCLUDES = '#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#include <torch/extension.h>\n#include <type_traits>'
_EXPERT_STREAM_DECL = 'void run_all(torch::Tensor W13, torch::Tensor W2, int64_t eb13, int64_t eb2, torch::Tensor ids, torch::Tensor x, torch::Tensor a, torch::Tensor y,\n             torch::Tensor zero, torch::Tensor gs, torch::Tensor normw, torch::Tensor ss, torch::Tensor tw, torch::Tensor out, torch::Tensor gc, torch::Tensor gctl, torch::Tensor gpre, int64_t fold);'
_EXPERT_FUSED_DECL = 'void fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);'

_EXPERT_COMPLETION_OPTIONS = {
    'EXPERT_SIGNAL_EXPERT_COMPLETION': 1,
    'EXPERT_RELEASE_OUTPUTS': 1,
    'EXPERT_WAIT_EXPERT_COMPLETION': 1,
    'EXPERT_COMPLETION_PER_SLOT': 1,
    'EXPERT_ALTERNATE_WEIGHT_FLAGS': 1,
    'EXPERT_ALTERNATE_INPUT_FLAGS': 1,
    'EXPERT_SKIP_GLOBAL_BARRIER': 1,
    'EXPERT_RETAIN_TOKEN_ROWS': 1,
    'EXPERT_RELEASE_BARRIER': 1,
 }

def _expert_source_namespace(name, source, options):
  defines = ''.join(f'#define {key} {value}\n' for key, value in options.items())
  macros = set(re.findall(r'^#define\s+(\w+)', source, flags=re.M)) | set(options)
  cleanup = ''.join(f'#undef {key}\n' for key in sorted(macros))
  return defines + f'namespace experts {{ namespace {name} {{\n' + source + '\n}}\n' + cleanup

@lru_cache(None)
def _experts_module(compressed_scales=True, direct_scales=True, six_bit_scales=True):
  chunks = [_EXPERT_CUDA_INCLUDES, 'namespace experts { namespace stream_common {\n' + _EXPERT_STREAM_COMMON + '\n}}']
  declarations, functions = [], []
  for variant in (ExpertVariant.SMALL, ExpertVariant.MIDDLE, ExpertVariant.RING4):
    name = variant.value
    if variant is ExpertVariant.RING4 and not compressed_scales:
      continue
    options = dict(EXPERT_SMALL_BATCH=int(variant is ExpertVariant.SMALL),
                   EXPERT_RING4=int(variant is ExpertVariant.RING4),
                   EXPERT_COMPRESSED_SCALES=int(compressed_scales),
                   EXPERT_WEIGHT_TILE_BYTES=35968 if compressed_scales else 36864)
    entry = name + '_run'
    template = {ExpertVariant.SMALL: _EXPERT_SMALL_CUDA,
                ExpertVariant.MIDDLE: _EXPERT_MIDDLE_CUDA,
                ExpertVariant.RING4: _EXPERT_RING4_CUDA}[variant]
    source = 'using namespace experts::stream_common;\n' + re.sub(r'\brun_all\b', entry, template)
    declaration = re.sub(r'\brun_all\b', entry, _EXPERT_STREAM_DECL)
    if variant is ExpertVariant.RING4:
      declaration = declaration.replace(', torch::Tensor gpre, int64_t fold', '')
    chunks.append(_expert_source_namespace(name, source, options))
    declarations.append(f'namespace experts {{ namespace {name} {{ {declaration} }} }} using experts::{name}::{entry};')
    functions.append(entry)
  for variant in (ExpertVariant.WIDE, ExpertVariant.WIDEREG, ExpertVariant.TINY):
    name = variant.value
    options = dict(_EXPERT_COMPLETION_OPTIONS, FUSED_NS=3, FUSED_NSF=3, FUSED_DQ7=1)
    if variant is ExpertVariant.TINY:
      options.update(EXPERT_CONSUMER_WARPS=8, FUSED_TINY=1, FUSED_EPI4=0, FUSED_FAST1=2,
                     FUSED_L2H=0, FUSED_NACC=4, FUSED_UWARP=0, EXPERT_WARP_SPECIALIZED=1,
                     FUSED_WSB=1, FUSED_WSBL=2, FUSED_WSBLK=2,
                     FUSED_FINPF=1, EXPERT_TINY_KERNEL=1)
    elif direct_scales:
      options.update(EXPERT_CONSUMER_WARPS=16, FUSED_FAST1=0, FUSED_EPI4=0, EXPERT_WARPGROUP_KERNEL=1, EXPERT_FENCE_OUTPUTS=1)
      options['EXPERT_SIX_BIT_SCALES'] = int(six_bit_scales)
    else:
      options.update(FUSED_CPF=0, FUSED_CPFF=0, FUSED_DYNK=7, FUSED_EARLYN=2,
                     FUSED_EPI4=0, FUSED_FCOSTB=35, FUSED_FCOSTBB=36, FUSED_FINCOL=0)
    options['EXPERT_DIRECT_SCALE_DECODE'] = int(direct_scales)
    if variant is ExpertVariant.WIDEREG:
      options['FUSED_SETMAXNREG'] = 1
    if variant is ExpertVariant.WIDE:
      options['FUSED_WGSREORD'] = 0
    options['FUSED_ROUTE_GATHER'] = int(variant is ExpertVariant.WIDEREG)
    entry = name + '_run'
    source = re.sub(r'\bfused_run\b', entry, _EXPERT_FUSED_CUDA)
    declaration = re.sub(r'\bfused_run\b', entry, _EXPERT_FUSED_DECL)
    chunks.append(_expert_source_namespace(name, source, options))
    declarations.append(f'namespace experts {{ namespace {name} {{ {declaration} }} }} using experts::{name}::{entry};')
    functions.append(entry)
  cuda_source, cpp_source = '\n'.join(chunks), '\n'.join(declarations)
  digest = hashlib.sha256((cuda_source + cpp_source).encode()).hexdigest()[:16]
  return _experts_inline('experts_' + digest, cpp_sources=cpp_source, cuda_sources=cuda_source,
                        functions=functions, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])

_stream_HIDDEN = 4096


_stream_RB8 = 36864


_stream_RB5 = 35968


_stream_TAB_PAIRS = 4096


_stream_GS_SHIFT = 2.0 ** 62


_stream_MAX_M = _stream_TAB_PAIRS // 8


def _stream_repack(w, sf, nexp, sc5):
  E, R, Kb = w.shape
  assert R % 16 == 0 and Kb == 2048
  sv = sf.float()
  assert ((sv == 0) | (sv >= 2.0 ** (-6))).all()
  dev = w.device
  out = torch.zeros((nexp, R // 16, _stream_RB5 if sc5 else _stream_RB8), dtype=torch.uint8, device=dev)
  tg = [6, 7, 8, 15, 22, 23, 24, 31]
  src = [[p % 32 for p in tg], [(p + 28) % 32 for p in tg], [(p + 22) % 32 for p in tg], [(p + (18 if p in (8, 24) else 26)) % 32 for p in tg]]
  assert sorted((x for r in src for x in r)) == list(range(32))
  nb = R // 16
  for e in range(nexp):
    lo, hi = (w[e] & 15, w[e] >> 4)
    c = torch.stack((lo, hi), -1).flatten(-2).long().view(nb, 16, 256, 16)
    sc = sf[e].view(nb, 16, 256).view(torch.uint8)
    cod = torch.zeros((nb, 64, 32, 4), dtype=torch.int64, device=dev)
    scs = torch.zeros((nb, 64, 32, 2), dtype=torch.uint8, device=dev)
    for t in range(32):
      r, c2 = (t >> 2, t & 3)
      cc = c[:, :, c2::4]
      for s in range(4):
        el = [(r, 4 * s), (r, 4 * s + 1), (r + 8, 4 * s), (r + 8, 4 * s + 1), (r, 4 * s + 2), (r, 4 * s + 3), (r + 8, 4 * s + 2), (r + 8, 4 * s + 3)]
        wd = torch.zeros((nb, 64), dtype=torch.int64, device=dev)
        for i, (rr, kk) in enumerate(el):
          reg, half = (i >> 1, i & 1)
          code = cc[:, rr, :, kk]
          for bit in range(4):
            wd |= (code >> bit & 1) << src[reg][half * 4 + bit]
        cod[:, :, t, s] = wd
      scs[:, :, t, 0] = sc[:, r, c2::4]
      scs[:, :, t, 1] = sc[:, r + 8, c2::4]
    by = torch.stack([cod >> 8 * i & 255 for i in range(4)], -1).to(torch.uint8)
    by = by.reshape(nb, 64, 512)
    if not sc5:
      for g in range(8):
        base = g * 4608
        out[e, :, base:base + 4096] = by[:, 8 * g:8 * g + 8].reshape(nb, 4096)
        out[e, :, base + 4096:base + 4608] = scs[:, 8 * g:8 * g + 8].permute(0, 2, 1, 3).reshape(nb, 512)
      continue
    hdr = torch.zeros((nb, 8), dtype=torch.int64, device=dev)
    for g in range(8):
      base = g * 4480
      out[e, :, base:base + 4096] = by[:, 8 * g:8 * g + 8].reshape(nb, 4096)
      blk = scs[:, 8 * g:8 * g + 8].long()
      bmin = blk.amin((1, 2, 3))
      if int((blk.amax((1, 2, 3)) - bmin).max()) > 31:
        raise ValueError('a group of scales spans more than 32 e4m3 codes')
      F = blk - bmin.view(-1, 1, 1, 1)
      words = []
      for k in range(3):
        wv = torch.zeros((nb, 32), dtype=torch.int64, device=dev)
        for q in range(3):
          wi = 3 * k + q
          if wi < 8:
            wv |= F[:, wi, :, 0] << 5 * q | F[:, wi, :, 1] << 16 + 5 * q
        words.append(wv)
      wd3 = torch.stack(words, -1)
      out[e, :, base + 4096:base + 4480] = torch.stack([wd3 >> 8 * i & 255 for i in range(4)], -1).to(torch.uint8).reshape(nb, 384)
      hdr[:, g] = bmin * 1048592 + 1543527424
    out[e, :, 35840:35872] = torch.stack([hdr >> 8 * i & 255 for i in range(4)], -1).to(torch.uint8).reshape(nb, 32)
  return out


def _stream_rows_perm(dev):
  gq = torch.arange(4096).view(512, 8)
  return torch.cat([gq, gq + 4096], 1).flatten().to(dev)


def _stream__dq3_copy(w):
  """Copy of 5-bit-scale units with every code word moved from the stream kernel's old bit placement to DQ3 (lossless)."""
  pairs = [(o, n) for ro, rn in zip(_stream__CODE_BITS, _stream__DQ3_BITS) for o, n in zip(ro, rn)]
  out = w.clone()
  E, NB, RB = w.shape
  for e in range(E):
    for g in range(8):
      v = w[e, :, g * 4480:g * 4480 + 4096].contiguous().view(torch.int32).to(torch.int64) & 4294967295
      r = torch.zeros_like(v)
      for o, n in pairs:
        r |= (v >> o & 1) << n
      r = torch.where(r >= 2 ** 31, r - 2 ** 32, r).to(torch.int32)
      out[e, :, g * 4480:g * 4480 + 4096] = r.view(torch.uint8).view(NB, 4096)
  return out


_stream_TOP_K = 8


_stream_LOCAL_START = 0


_stream_LOCAL_EXPERTS = 32


_stream_CHUNK_TOKENS = 384


_stream_EMAX = _stream_CHUNK_TOKENS * _stream_TOP_K


_stream_WGS_SLOTS = 160


_stream_WGS_FIXW = 4096


_stream_WGS_FIXF = 2 * _stream_WGS_SLOTS * 4 * _stream_WGS_FIXW + 2 * _stream_WGS_SLOTS * 4 + 136 * 16


_stream_WGS_XROWS = _stream_EMAX + 8 * (32 + _stream_EMAX // 32 + 8)


_stream_TINY_MAX_M = 3


_stream__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _stream__scales_prmt_exact(*sfs):
  for sf in sfs:
    b = sf.contiguous().view(torch.uint8)
    if bool(((b < 8) | (b > 126)).any()):
      return False
  return True


_stream__DQ3_BITS = [[6, 7, 8, 15, 22, 23, 24, 31], [28, 29, 30, 5, 12, 13, 14, 21], [25, 26, 27, 2, 9, 10, 11, 18], [4, 0, 1, 3, 20, 16, 17, 19]]


_stream__TG = [6, 7, 8, 15, 22, 23, 24, 31]


_stream__CODE_BITS = [[p % 32 for p in _stream__TG], [(p + 28) % 32 for p in _stream__TG], [(p + 22) % 32 for p in _stream__TG], [(p + (18 if p in (8, 24) else 26)) % 32 for p in _stream__TG]]


def _stream__stored_pos():
  pos = {(R, up, b): _stream__DQ3_BITS[R][4 * up + b] for R in range(4) for up in range(2) for b in range(4)}
  assert sorted(pos.values()) == list(range(32))
  return pos


_stream__POS = _stream__stored_pos()


def _stream__split_nibbles(codes, rows):
  c = codes.index_select(0, rows)
  nib = torch.stack((c & 15, c >> 4), -1).reshape(c.shape[0], -1)
  return (nib, c.shape[0])


def _stream__scatter_code_bits(word, code, reg, up):
  for b in range(4):
    word |= (code >> b & 1) << _stream__POS[reg, up, b]
  return word


def _stream__pack_codes(codes, rows):
  nib, R = _stream__split_nibbles(codes, rows)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
  n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
  word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
  for Rg, (h, j0) in enumerate(_stream__REG_HJ):
    for up in range(2):
      code = n[..., h, j0 + up]
      word = _stream__scatter_code_bits(word, code, Rg, up)
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)


def _stream__pack_scales(sf, rows):
  s = sf.view(torch.uint8).index_select(0, rows)
  R = s.shape[0]
  nb = R // 16
  s = s.view(nb, 2, 8, 8, 8, 4)
  s = s.permute(0, 3, 2, 5, 4, 1)
  return s.contiguous().view(-1)


def _stream__sc6_ok(*sfs):
  for sf in sfs:
    b = sf.contiguous().view(torch.uint8)
    if bool(((b < 64) | (b > 127)).any()):
      return False
  return True


def _stream__sc6_wgs(s):
  lead = s.shape[:-1]
  v = s.view(*lead, 128, 8).to(torch.int32) - 64
  assert int(v.min()) >= 0 and int(v.max()) <= 63
  v6, v7 = (v[..., 6], v[..., 7])
  piece = [v6 >> 0 & 3, v6 >> 2 & 3, v6 >> 4 & 3, v7 & 3, v7 >> 2 & 3, v7 >> 4 & 3]
  wb = torch.stack([v[..., n] << 2 | piece[n] for n in range(4)], -1).to(torch.uint8)
  hb = torch.stack([v[..., 4 + n] << 2 | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
  return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _stream__fat_order(codes, scales):
  nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
  c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
  c = c.view(torch.uint8).view(nub, 16, 32768)
  s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
  return torch.cat([c, s], dim=2).contiguous().view(-1)


def _stream__unit_order(codes, scales):
  nblk = codes.numel() // (8 * 8 * 32 * 4)
  c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
  s = scales.contiguous().view(nblk, 4096)
  return torch.cat([c, s], dim=1).contiguous().view(-1)


def _stream__pack_codes_nat(codes, rows):
  nib, R = _stream__split_nibbles(codes, rows)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
  n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
  word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
  for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    for up in range(2):
      code = n[..., h, q, up]
      word = _stream__scatter_code_bits(word, code, Rg, up)
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)


def _stream__kperm_src():
  p = torch.arange(256)
  s, c = (p >> 4, p & 15)
  lg, j, t, i = (s >> 2, s & 3, c >> 1 & 3, c & 1 | c >> 3 << 1)
  k = 16 * (4 * t + j) + 4 * lg + i
  assert sorted(k.tolist()) == list(range(256))
  return k


def _stream__kperm_codes(codes):
  R, K = (codes.shape[0], codes.shape[1] * 2)
  nib = torch.stack((codes & 15, codes >> 4), -1).reshape(R, K // 256, 256)
  nib = nib.index_select(2, _stream__kperm_src().to(codes.device)).reshape(R, K // 2, 2)
  return (nib[..., 0] | nib[..., 1] << 4).contiguous()


def _stream__kperm_rows(rowsA):
  r = rowsA.view(-1, 2, 8)
  gate, up = (r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1))
  P = torch.arange(gate.numel(), device=rowsA.device)
  cm = (P >> 8) * 256 + _stream__kperm_src().to(rowsA.device)[P & 255]
  return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _stream__wgs_copy(codes, sf, rows, sc6=False):
  wn = _stream__pack_codes_nat(_stream__kperm_codes(codes), rows)
  R = rows.numel()
  nb, nub = (R // 16, R // 256)
  w = wn.view(nb, 8, 8, 8, 4, 4)
  w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
  w = w.view(nub, 4, 4, 16, 4, 4, 32)
  w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
  cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
  s = sf.view(torch.uint8).index_select(0, rows)
  s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
  s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
  if sc6:
    s = _stream__sc6_wgs(s)
  return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _stream__make_scratch(dev):
  s1 = torch.zeros(_stream_EMAX + _stream_EMAX * _stream_HIDDEN + _stream_WGS_FIXF, dtype=torch.float32, device=dev)
  s1[_stream_EMAX:_stream_EMAX + _stream_EMAX * _stream_HIDDEN // 2].view(torch.int32).fill_(-1)
  return [torch.zeros(8 + 1024 + _stream_EMAX + 4096, dtype=torch.int32, device=dev), s1, torch.zeros((_stream_EMAX + 2 * _stream_WGS_XROWS) * _stream_HIDDEN, dtype=torch.bfloat16, device=dev)]


_stream__CONTEXT_TLS = _ContextThreading.local()


_stream__CONTEXT_API = None


def _stream__context_api():
  global _stream__CONTEXT_API
  if _stream__CONTEXT_API is None:
    api = _C.CDLL('libcuda.so.1')
    for name, args in (('cuCtxGetCurrent', [_C.POINTER(_C.c_void_p)]), ('cuCtxGetDevice', [_C.POINTER(_C.c_int)]), ('cuDeviceGet', [_C.POINTER(_C.c_int), _C.c_int]), ('cuDevicePrimaryCtxRetain', [_C.POINTER(_C.c_void_p), _C.c_int]), ('cuCtxSetCurrent', [_C.c_void_p])):
      function = getattr(api, name)
      function.argtypes, function.restype = (args, _C.c_int)
    _stream__CONTEXT_API = api
  return _stream__CONTEXT_API


def _stream__context_check(status, operation):
  if status:
    raise RuntimeError(f'{operation} failed with CUDA driver status {status}')


def _stream__bind_context(x):
  index = x.device.index if x.device.index is not None else 0
  if getattr(_stream__CONTEXT_TLS, 'device', None) == index:
    return
  api = _stream__context_api()
  context = _C.c_void_p()
  _stream__context_check(api.cuCtxGetCurrent(_C.byref(context)), 'cuCtxGetCurrent')
  current_device = _C.c_int(-1)
  if context.value:
    _stream__context_check(api.cuCtxGetDevice(_C.byref(current_device)), 'cuCtxGetDevice')
  if not context.value or current_device.value != index:
    device, primary = (_C.c_int(), _C.c_void_p())
    _stream__context_check(api.cuDeviceGet(_C.byref(device), index), 'cuDeviceGet')
    _stream__context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), 'cuDevicePrimaryCtxRetain')
    _stream__context_check(api.cuCtxSetCurrent(primary), 'cuCtxSetCurrent')
  _stream__CONTEXT_TLS.device = index


def _stream_prepare(weights):
  n = 32
  args = (weights['w13'][:n], weights['w13_sf'][:n], weights['w13_gs'][:n], weights['w2'][:n], weights['w2_sf'][:n], weights['w2_gs'][:n], weights['post_norm_w'])
  small = _stream_prepare_experts(*args) if _stream__scales_prmt_exact(args[1], args[4]) else None
  stream = _stream_stream_prepare(weights)
  module = _experts_module(small['sc5'] if small is not None else True, stream['direct_scales'], stream['six_bit_scales'])
  stream['module'] = module
  _EXPERT_ACTIVE_MODULE[:] = [module]
  if small is not None:
    small['module'] = module
    dev = weights['w13'].device
    small['ready_ss'] = torch.zeros(2048, dtype=torch.float32, device=dev)
    small['a2'] = torch.full((256, _stream_HIDDEN), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    small['gctl'] = torch.zeros(128, dtype=torch.int32, device=dev)
    small['gctl'][3:68:2] = -1
  return {'small': small, 'stream': stream}


def _stream_kernel_fn(data, state):
  _stream__bind_context(data['hidden_states'])
  M = data['hidden_states'].shape[0]
  if 1 <= M <= 31 and state['small'] is not None:
    return _stream_experts(data['hidden_states'], data['topk_weights'], data['topk_ids'], state['small'])
  return _stream_stream_kernel_fn(data, state['stream'])


def _stream_prepare_layer(weights):
  w = dict(weights)
  w['post_norm_w'] = weights['post_expert_norm']
  return _stream_prepare(w)


def _stream_experts_layer(x, topk_weights, ids, state):
  data = dict(hidden_states=x.contiguous(), topk_weights=topk_weights, topk_ids=ids, config=dict(local_start=0, local_count=32))
  return _stream_kernel_fn(data, state)


def _stream_prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
  dev = w13.device
  E = w13.shape[0]
  rows = _stream_rows_perm(dev)
  try:
    sc5 = True
    w = _stream_repack(w13[:, rows], w13_sf[:, rows], E, True)
    w2p = _stream_repack(w2, w2_sf, E, True)
  except ValueError:
    sc5 = False
    w = _stream_repack(w13[:, rows], w13_sf[:, rows], E, False)
    w2p = _stream_repack(w2, w2_sf, E, False)
  gs = torch.zeros(64, dtype=torch.float32)
  gs[:E] = w13_gs.float().cpu() * _stream_GS_SHIFT
  gs[32:32 + E] = w2_gs.float().cpu() * _stream_GS_SHIFT
  st = {'w13': w, 'w2': w2p, 'sc5': sc5, 'gs': gs, 'zero': torch.zeros(8192, dtype=torch.uint8, device=dev), 'gc': torch.zeros(4, dtype=torch.int32, device=dev), 'normf': (post_norm_w.float() + 1.0).contiguous(), 'ss': torch.zeros(_stream_MAX_M * 8, dtype=torch.float32, device=dev)}
  if sc5:
    st['w13d'], st['w2d'] = (_stream__dq3_copy(w), _stream__dq3_copy(w2p))
  return st


def _stream_stream_prepare(weights):
  dev = weights['w13'].device
  lo, cnt = (_stream_LOCAL_START, _stream_LOCAL_EXPERTS)
  I = weights['w13'].shape[1] // 2
  H = weights['w2'].shape[1]
  assert I == _stream_HIDDEN and H == _stream_HIDDEN
  assert weights['post_norm_w'].dtype == torch.bfloat16
  assert weights['w13_gs'].dtype == torch.float32 and weights['w2_gs'].dtype == torch.float32
  rowsA = _stream_rows_perm(dev)
  rowsB = torch.arange(H, device=dev)
  prmt = _stream__scales_prmt_exact(weights['w13_sf'][lo:lo + cnt], weights['w2_sf'][lo:lo + cnt])
  sc6 = prmt and _stream__sc6_ok(weights['w13_sf'][lo:lo + cnt], weights['w2_sf'][lo:lo + cnt])
  wA, sA, wB, sB = ([], [], [], [])
  for e in range(lo, lo + cnt):
    wA.append(_stream__pack_codes(weights['w13'][e], rowsA))
    sA.append(_stream__pack_scales(weights['w13_sf'][e], rowsA))
    wB.append(_stream__pack_codes(weights['w2'][e], rowsB))
    sB.append(_stream__pack_scales(weights['w2_sf'][e], rowsB))
  lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0 ** 64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 65535
  lut = (lut | lut << 16).to(torch.int32)
  state = {'w': [torch.cat(wA), torch.cat(sA), weights['w13_gs'][lo:lo + cnt].contiguous(), torch.cat(wB), torch.cat(sB), weights['w2_gs'][lo:lo + cnt].contiguous(), lut.contiguous(), weights['post_norm_w'].contiguous(), torch.cat([_stream__fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_stream__fat_order(a, b) for a, b in zip(wB, sB)]), torch.cat([_stream__unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_stream__unit_order(a, b) for a, b in zip(wB, sB)])], 'lo': lo, 'cnt': cnt, 'scratch': _stream__make_scratch(dev), 'grid': torch.cuda.get_device_properties(dev).multi_processor_count}
  state['w'].append(torch.cat([_stream__wgs_copy(weights['w13'][e], weights['w13_sf'][e], _stream__kperm_rows(rowsA), sc6) for e in range(lo, lo + cnt)]))
  state['w'].append(torch.cat([_stream__wgs_copy(weights['w2'][e], weights['w2_sf'][e], rowsB, sc6) for e in range(lo, lo + cnt)]))
  state['direct_scales'], state['six_bit_scales'] = prmt, sc6
  torch.cuda.synchronize()
  return state


def _stream_experts_split(x, topk_weights, ids, state, gpre):
  """Decode 1: the experts kernel without its end barrier and combine. Returns the per-slot rows and the routing inputs
    the unpooler combines from (kept referenced until the unpooler is launched)."""
  x = x.contiguous()
  ids = ids.to(torch.int32).contiguous()
  scores = topk_weights.to(torch.float32).contiguous()
  tile_bytes = _stream_RB5 if state['sc5'] else _stream_RB8
  y = torch.empty((8, _stream_HIDDEN), dtype=torch.float32, device=x.device)
  unused = torch.empty((1, _stream_HIDDEN), dtype=torch.bfloat16, device=x.device)
  dq3 = 'w13d' in state
  state['module'].small_run(state['w13d' if dq3 else 'w13'], state['w2d' if dq3 else 'w2'], state['w13'].shape[1] * tile_bytes, state['w2'].shape[1] * tile_bytes,
                            ids.view(-1), x, state['a2'], y, state['zero'], state['gs'], state['normf'],
                            state['ready_ss'], scores, unused, state['gc'], state['gctl'], gpre, 2)
  return y, ids.view(-1), scores.view(-1), unused


def _stream_experts(x, topk_weights, ids, state, gpre=None):
  x = x.contiguous()
  tokens = x.shape[0]
  if tokens > _stream_MAX_M:
    return torch.cat([_stream_experts(x[start:start + _stream_MAX_M],
                      topk_weights[start:start + _stream_MAX_M], ids[start:start + _stream_MAX_M], state, gpre)
                      for start in range(0, tokens, _stream_MAX_M)])
  ids = ids.to(torch.int32).contiguous()
  scores = topk_weights.to(torch.float32).contiguous()
  tile_bytes = _stream_RB5 if state['sc5'] else _stream_RB8
  use_middle = 8 < tokens <= 32
  use_ring4 = 2 <= tokens <= 8 and state['sc5'] and gpre is None
  use_reordered_codes = not use_ring4 and 'w13d' in state
  y = torch.empty((tokens * 8, _stream_HIDDEN), dtype=torch.float32, device=x.device)
  out = _rows_alloc(tokens, _stream_HIDDEN, torch.bfloat16, x.device)
  args = (state['w13d' if use_reordered_codes else 'w13'], state['w2d' if use_reordered_codes else 'w2'],
          state['w13'].shape[1] * tile_bytes, state['w2'].shape[1] * tile_bytes,
          ids.view(-1), x, state['a2'], y, state['zero'], state['gs'], state['normf'],
          state['ready_ss'], scores, out, state['gc'], state['gctl'])
  module = state['module']
  if use_ring4:
    module.ring4_run(*args)
  else:
    launch = module.middle_run if use_middle else module.small_run
    launch(*args, state['normf'] if gpre is None else gpre, int(gpre is not None))
  return out

def _stream_stream_kernel_fn(data, state):
  x = data['hidden_states'].contiguous()
  cfg = data['config']
  assert cfg['local_start'] == state['lo'] and cfg['local_count'] == state['cnt']
  ids = data['topk_ids'].to(torch.int32).contiguous()
  if ids.data_ptr() & 15:
    ids = ids.clone()
  scores = data['topk_weights'].to(torch.float32).contiguous()
  tokens = x.shape[0]
  out = _rows_alloc(tokens, _stream_HIDDEN, torch.bfloat16, x.device)
  launch = state['module'].tiny_run if tokens <= _stream_TINY_MAX_M else state['module'].widereg_run if tokens > 128 else state['module'].wide_run
  for start in range(0, tokens, _stream_CHUNK_TOKENS):
    stop = min(tokens, start + _stream_CHUNK_TOKENS)
    launch(state['w'], state['scratch'], x[start:stop], ids[start:stop], scores[start:stop],
           out[start:stop], state['lo'], state['cnt'], state['grid'])
  return out

def _experts(x, topk_weights, local_ids, state):
  return _stream_experts_layer(x, topk_weights, local_ids, state['stream'])


_EXPERT_ACTIVE_MODULE = []

def _ring4_module():
  module = _EXPERT_ACTIVE_MODULE[0] if _EXPERT_ACTIVE_MODULE else _experts_module()
  return SimpleNamespace(run_all=module.ring4_run)


# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions Copyright vjeux, licensed under the Apache License 2.0.
# Copyright (c) 2026 Nathen Fernandes.
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Router projections, expert selection, local IDs, and pre-expert RMS normalization."""

import hashlib as _routing_hashlib
from enum import IntEnum as _RoutingIntEnum

from torch.utils.cpp_extension import load_inline as _routing_load_inline


class RouteMode(_RoutingIntEnum):
  ROUTE = 1
  NORM = 2
  ROUTE_AND_NORM = 3

_ROUTING_CPP = r"""#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/Exceptions.h>
namespace torch { using namespace at; }
namespace decode_routing {
void xnorm(torch::Tensor, torch::Tensor, double, torch::Tensor);
int64_t rtx_run(torch::Tensor, torch::Tensor, torch::Tensor);
int64_t rtx_run1(torch::Tensor, torch::Tensor, torch::Tensor);
void rtx_run6(torch::Tensor, torch::Tensor, torch::Tensor);
int64_t rtx_occ(int64_t, int64_t);
void rk(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool, int64_t);
void routing(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor);
void routing_st(torch::Tensor, torch::Tensor, torch::Tensor, double, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
}
using decode_routing::xnorm;
using decode_routing::rtx_run;
using decode_routing::rtx_run1;
using decode_routing::rtx_run6;
using decode_routing::rtx_occ;
using decode_routing::rk;
using decode_routing::routing;
using decode_routing::routing_st;
"""

_ROUTING_CUDA = r'''#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace torch { using namespace at; }
namespace decode_routing {
constexpr int NE = 256, TOPK = 8, DX = 4096, RT = 256;
using PFN_cuTensorMapEncodeTiled_v12000 = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
__device__ __forceinline__ uint4 ldco(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ldnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
constexpr float ROUTER_FIXED_SCALE = 4294967296.f;
__device__ __forceinline__ void redq(long long* d, float v) {
  asm volatile("red.global.add.u64 [%0], %1;\n" :: "l"(d), "l"(__float2ll_rn(v * ROUTER_FIXED_SCALE)) : "memory");
}
__device__ __forceinline__ void redq4(long long* d, const float4& v) { redq(d, v.x); redq(d + 1, v.y); redq(d + 2, v.z); redq(d + 3, v.w); }
template <int TokenBlocks, int Warps, int LoadStages, int MinBlocks, bool WaitAfterLoads, bool Trigger = false>
__global__ void __launch_bounds__(Warps * 32, MinBlocks) cluster_eight(const uint8_t* A, const uint8_t* x, long long* out, int M) {
  constexpr int TW = TokenBlocks * 8, PartsPerUnit = 2 / LoadStages * 2, CH = 16 / Warps;
  __shared__ float red[Warps * TW * 16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, cluster_eight = lane >> 2, t = lane & 3;
  const int ks = blockIdx.x, mt = blockIdx.y;
  const bool zw = ks == 0 && w == 0;
  if constexpr (Trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[TokenBlocks][4];
#pragma unroll
  for (int n = 0; n < TokenBlocks; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int ch = 0; ch < CH; ch++) {
   const int c = (ks * Warps + w) * CH + ch;
   const uint8_t* ap = A + ((size_t)mt * 128 + c) * 4096 + lane * 16;
#pragma unroll
   for (int s = 0; s < LoadStages; s++) {
    uint4 a[PartsPerUnit], h[PartsPerUnit], b[TokenBlocks][PartsPerUnit / 2];
#pragma unroll
    for (int j = 0; j < PartsPerUnit; j++) { a[j] = ldnc(ap + (s * PartsPerUnit + j) * 512); h[j] = ldnc(ap + 2048 + (s * PartsPerUnit + j) * 512); }
    if (ch == 0 && s == 0) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (zw && lane < M && lane < TW) { uint4* z = (uint4*)(out + (size_t)lane * 256 + mt * 16); const uint4 zz = make_uint4(0, 0, 0, 0); for (int i = 0; i < 8; i++) z[i] = zz; } if (zw) asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
#pragma unroll
    for (int n = 0; n < TokenBlocks; n++) {
      const int q = n * 8 + cluster_eight;
      const uint8_t* xr = x + (size_t)(q < M ? q : M - 1) * 16384 + c * 128 + t * 32;
#pragma unroll
      for (int i = 0; i < PartsPerUnit / 2; i++) {
        if (q < M) b[n][i] = ldco((const uint4*)xr + s * (PartsPerUnit / 2) + i); else b[n][i] = make_uint4(0, 0, 0, 0);
      }
    }
    if (ch == 0 && s == 0) { if (!zw) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); if (WaitAfterLoads) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
#pragma unroll
    for (int j = 0; j < PartsPerUnit; j++)
#pragma unroll
      for (int n = 0; n < TokenBlocks; n++) {
        const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];
        mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
        mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
      }
   }
  }
  if constexpr (!WaitAfterLoads) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
#pragma unroll
  for (int n = 0; n < TokenBlocks; n++) {
    float* r = red + w * TW * 16 + (n * 8 + 2 * t) * 16 + cluster_eight;
    r[0] = acc[n][0]; r[16] = acc[n][1]; r[8] = acc[n][2]; r[24] = acc[n][3];
  }
  __syncthreads();
  const int tok = tid >> 2, r0 = (tid & 3) * 4;
  if (tok < M && tok < TW) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int ww = 0; ww < Warps; ww++) {
      const float4 v = *(const float4*)(red + ww * TW * 16 + tok * 16 + r0);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    redq4(out + (size_t)tok * 256 + mt * 16 + r0, s);
  }
}

template <int TokenBlocks, int Splits, int Warps, int PartsPerUnit, int UnitsPerWarp>
__global__ void __launch_bounds__(Warps * 32, 1) cluster_six(const uint8_t* A, const uint8_t* x, long long* out, int M) {
  constexpr int TW = TokenBlocks * 8, NSPL = 4 / PartsPerUnit, TU = 128 * NSPL;
  __shared__ float red[Warps * TW * 16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, cluster_eight = lane >> 2, t = lane & 3;
  const int ks = blockIdx.x, mt = blockIdx.y;
  const bool zw = ks == 0 && w == 0;
  const int b0 = ks * TU / Splits, nn = (ks + 1) * TU / Splits - b0, ub = b0 + nn * w / Warps, ue = b0 + nn * (w + 1) / Warps;
  for (int u = 0; u < UnitsPerWarp; u++) { const int uq = ub + u, uu = uq < ue ? uq : (ue > b0 ? ue - 1 : b0), c = uu / NSPL, s = uu % NSPL; asm volatile("prefetch.global.L2 [%0];" :: "l"(A + ((size_t)mt * 128 + c) * 4096 + s * PartsPerUnit * 512 + (lane & 15) * 128 + (lane >> 4) * 2048)); }
  float acc[TokenBlocks][4];
#pragma unroll
  for (int n = 0; n < TokenBlocks; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int u = 0; u < UnitsPerWarp; u++) {
    const int uq = ub + u, uu = uq < ue ? uq : (ue > b0 ? ue - 1 : b0), c = uu / NSPL, s = uu % NSPL;
    const uint8_t* ap = A + ((size_t)mt * 128 + c) * 4096 + lane * 16;
    uint4 a[PartsPerUnit], h[PartsPerUnit], b[TokenBlocks][PartsPerUnit / 2];
#pragma unroll
    for (int j = 0; j < PartsPerUnit; j++) { a[j] = ldnc(ap + (s * PartsPerUnit + j) * 512); h[j] = ldnc(ap + 2048 + (s * PartsPerUnit + j) * 512); }
    if (u == 0) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (zw && lane < M && lane < TW) { uint4* z = (uint4*)(out + (size_t)lane * 256 + mt * 16); const uint4 zz = make_uint4(0, 0, 0, 0); for (int i = 0; i < 8; i++) z[i] = zz; } if (zw) asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
#pragma unroll
    for (int n = 0; n < TokenBlocks; n++) {
      const int q = n * 8 + cluster_eight;
      const uint8_t* xr = x + (size_t)(q < M ? q : M - 1) * 16384 + c * 128 + t * 32;
#pragma unroll
      for (int i = 0; i < PartsPerUnit / 2; i++) {
        if (q < M) b[n][i] = ldco((const uint4*)xr + s * (PartsPerUnit / 2) + i); else b[n][i] = make_uint4(0, 0, 0, 0);
      }
    }
    if (u == 0) { if (!zw) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
    if (uq < ue) {
#pragma unroll
      for (int j = 0; j < PartsPerUnit; j++)
#pragma unroll
        for (int n = 0; n < TokenBlocks; n++) {
          const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];
          mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
          mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
        }
    }
  }
#pragma unroll
  for (int n = 0; n < TokenBlocks; n++) {
    float* r = red + w * TW * 16 + (n * 8 + 2 * t) * 16 + cluster_eight;
    r[0] = acc[n][0]; r[16] = acc[n][1]; r[8] = acc[n][2]; r[24] = acc[n][3];
  }
  __syncthreads();
  const int tok = tid >> 2, r0 = (tid & 3) * 4;
  if (tok < M && tok < TW) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int ww = 0; ww < Warps; ww++) {
      const float4 v = *(const float4*)(red + ww * TW * 16 + tok * 16 + r0);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    redq4(out + (size_t)tok * 256 + mt * 16 + r0, s);
  }
}

template <int N> __device__ __forceinline__ void rk_wg(float* d, uint64_t a, uint64_t b);
template <> __device__ __forceinline__ void rk_wg<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));
}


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

template <int TokensPerTile, int PipelineStages, bool EarlyTma>
__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt) {
  constexpr int BM = 64, NJ = TokensPerTile / 16;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + TokensPerTile * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + PipelineStages * ST, emptyb = fullb + 8 * PipelineStages;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if constexpr (EarlyTma) {
    if (tid == 128) {
      for (int i = 0; i < PipelineStages; ++i) rk_mbar_init(fullb + 8 * i, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      rk_mbar_expect(fullb, ST);
      rk_tma2d(sbase, &mapW, fullb, kb0 * 64, rt * BM);
      rk_tma2d(sbase + BM * 128, &mapW, fullb, 8192 + kb0 * 64, rt * BM);
      rk_tma2d(sbase + W_BYTES, &mapX, fullb, kb0 * 64, tt * TokensPerTile);
    }
    if (tid == 0) {
      for (int i = 0; i < PipelineStages; ++i) rk_mbar_init(emptyb + 8 * i, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  } else if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < PipelineStages; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) return;
  if (warp == 4) {
    if (lane == 0) {
      for (int i = EarlyTma ? 1 : 0; i < nk; ++i) {
        const int s = i % PipelineStages;
        if (i >= PipelineStages) rk_mbar_wait(emptyb + 8 * s, ((i / PipelineStages) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * TokensPerTile);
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
    const int s = i % PipelineStages;
    rk_mbar_wait(fullb + 8 * s, (i / PipelineStages) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wg<TokensPerTile>(&d[0][0], rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wg<TokensPerTile>(&d[0][0], rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % PipelineStages));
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
  for (int idx = tid; idx < TokensPerTile * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * TokensPerTile + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      *reinterpret_cast<float4*>(out + ((size_t)sp * M + c) * 256 + rt * BM + qd * 4) = v;
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);

    TORCH_CHECK(p != nullptr, "router: tensor map encoder missing");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols, int bx) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)bx}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "router: tensor map encoding failed");
  return m;
}


template <typename Kernel>
cudaLaunchConfig_t cluster_config(Kernel, int splits, int threads, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(splits, 16);
  cfg.blockDim = dim3(threads);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr->id = cudaLaunchAttributeClusterDimension;
  attr->val.clusterDim = {static_cast<unsigned int>(splits), 1, 1};
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <typename Kernel>
int cluster_occupancy(Kernel kernel, int splits, int threads) {
  cudaLaunchAttribute attr;
  auto cfg = cluster_config(kernel, splits, threads, &attr);
  int count = 0;
  if (cudaOccupancyMaxActiveClusters(&count, kernel, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  return count;
}

int64_t rtx_occ(int64_t tokens, int64_t splits) {
  if (splits != 0) {
    return tokens == 16 ? cluster_occupancy(cluster_six<2, 6, 11, 4, 2>, splits, 352)
                        : cluster_occupancy(cluster_six<4, 6, 11, 4, 2>, splits, 352);
  }
  int count = 0;
  auto status = tokens == 16
      ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count, cluster_six<2, 6, 11, 4, 2>, 352, 0)
      : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count, cluster_six<4, 6, 11, 4, 2>, 352, 0);
  if (status != cudaSuccess) { cudaGetLastError(); return -1; }
  return count;
}

template <int TokenBlocks, int Warps, int LoadStages, int MinBlocks = 2, bool Trigger = false>
int launch_cluster8(torch::Tensor A, torch::Tensor x, torch::Tensor out) {
  auto kernel = cluster_eight<TokenBlocks, Warps, LoadStages, MinBlocks, true, Trigger>;
  cudaLaunchAttribute attr[2];
  auto cfg = cluster_config(kernel, 8, Warps * 32, attr);
  int active = 0;
  cudaOccupancyMaxActiveClusters(&active, kernel, &cfg);
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed = 1; cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, kernel, (const uint8_t*)A.data_ptr(),
                   (const uint8_t*)x.data_ptr(), (long long*)out.data_ptr<int64_t>(), (int)x.size(0));
  return active;
}

int64_t rtx_run(torch::Tensor A, torch::Tensor x, torch::Tensor out) {
  const int tokens = x.size(0);
  if (tokens <= 8) return launch_cluster8<1, 16, 2>(A, x, out);
  if (tokens <= 16) return launch_cluster8<2, 16, 2>(A, x, out);
  return launch_cluster8<4, 8, 1>(A, x, out);
}

int64_t rtx_run1(torch::Tensor A, torch::Tensor x, torch::Tensor out) { return launch_cluster8<1, 8, 2, 2, true>(A, x, out); }

void rtx_run6(torch::Tensor A, torch::Tensor x, torch::Tensor out) {
  cudaLaunchAttribute attr[2];
  auto cfg = cluster_config(cluster_six<4, 6, 11, 4, 2>, 6, 352, attr);
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed = 1; cfg.numAttrs = x.size(0) > 16 ? 2 : 1;
  const auto* a = (const uint8_t*)A.data_ptr();
  const auto* input = (const uint8_t*)x.data_ptr();
  long long* output = (long long*)out.data_ptr<int64_t>();
  const int tokens = x.size(0);
  if (tokens <= 16) cudaLaunchKernelEx(&cfg, cluster_six<2, 6, 11, 4, 2>, a, input, output, tokens);
  else cudaLaunchKernelEx(&cfg, cluster_six<4, 6, 11, 4, 2>, a, input, output, tokens);
}

template <int PipelineStages, bool EarlyTma>
void launch_rk(const CUtensorMap& weights, const CUtensorMap& inputs, float* output,
               int tokens, int splits, int token_tiles) {
  constexpr int bytes = 1024 + PipelineStages * 24576 + 8 * (2 * PipelineStages + 1) + 64;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel<64, PipelineStages, EarlyTma>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    configured = true;
  }
  rk_kernel<64, PipelineStages, EarlyTma><<<4 * token_tiles * splits, 192, bytes, at::cuda::getCurrentCUDAStream()>>>(
      weights, inputs, output, tokens, splits, token_tiles);
}

void rk(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t splits, bool early_tma, int64_t pipeline_stages) {
  const int tokens = x.size(0), tiles = (tokens + 63) / 64;
  TORCH_CHECK(out.dim() == 3 && out.size(0) == splits && out.size(1) == tokens && out.size(2) == 256, "router: split slots");
  const CUtensorMap weights = rk_map(W.data_ptr(), 256, 16384, 64);
  const CUtensorMap inputs = rk_map(x.data_ptr(), tokens, 8192, 64);
  if (!early_tma) launch_rk<6, false>(weights, inputs, out.data_ptr<float>(), tokens, splits, tiles);
  else if (pipeline_stages == 8) launch_rk<8, true>(weights, inputs, out.data_ptr<float>(), tokens, splits, tiles);
  else launch_rk<6, true>(weights, inputs, out.data_ptr<float>(), tokens, splits, tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }

__device__ __forceinline__ void ldf(const float* p, float* v) { float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }

__device__ __forceinline__ void ldf_cg(const float* p, float* v) { float4 a = __ldcg((const float4*)p), b = __ldcg((const float4*)(p + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }

__device__ __forceinline__ void ldq_cg(const long long* p, float* v) {
  for (int i = 0; i < 4; i++) { const longlong2 a = __ldcg((const longlong2*)p + i);
    v[2 * i] = (float)(__ll2double_rn(a.x) * 2.3283064365386962890625e-10); v[2 * i + 1] = (float)(__ll2double_rn(a.y) * 2.3283064365386962890625e-10); } }

__device__ __forceinline__ void ldh_cg(const __nv_bfloat16* p, float* v) { uint4 u = __ldcg((const uint4*)p); const __nv_bfloat162* h = (const __nv_bfloat162*)&u;
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; } }

__device__ __forceinline__ void sth(__nv_bfloat16* p, const float* v) { uint4 u; __nv_bfloat162* h = (__nv_bfloat162*)&u;
  for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); *(uint4*)p = u; }


__device__ __forceinline__ uint32_t sf_key(float f) { const uint32_t b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ void select_fast(const float* lg, const float* bs, int lane, int t, int l0, float* tw, int* ids, int* lids) {
  constexpr float mult = 0.1767766952966369f, div_eps = 1e-15f;
  float sc[8]; uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { sc[i] = 1.f / (1.f + expf(-lg[i] * mult)); key[i] = sf_key(sc[i] + bs[i]); }
  unsigned taken = 0; float picked = 0.f, sum = 0.f; int my = -1;
  uint32_t lb = 0; int li = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) if (key[i] > lb) { lb = key[i]; li = i; }
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const uint32_t gmax = __reduce_max_sync(~0u, lb);
    const int own = __ffs(__ballot_sync(~0u, lb == gmax)) - 1;
    const int pick = __shfl_sync(~0u, lane * 8 + li, own);
    float s_ = 0.f;
    if (lane == own) {
#pragma unroll
      for (int i = 0; i < 8; i++) if (i == li) s_ = sc[i];
      taken |= 1u << li;
      lb = 0; int nl = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) if (!(taken >> i & 1) && key[i] > lb) { lb = key[i]; nl = i; }
      li = nl;
    }
    s_ = __shfl_sync(~0u, s_, own);
    sum += s_;
    if (lane == k) { picked = s_; my = pick; }
  }
  if (lane < TOPK) {
    tw[t * TOPK + lane] = picked / (sum + div_eps);
    ids[t * TOPK + lane] = my;
    const int l = (my - l0 + NE) % NE;
    lids[t * TOPK + lane] = l < 32 ? l : -1;
  }
}


enum class RouteMode : int64_t { Route = 1, Norm = 2, RouteAndNorm = 3 };

template <bool Stacked, int Splits, bool Fixed = false>
__global__ void __launch_bounds__(RT) route(const float* logits, int logits_stride, int split_stride,
    const float* __restrict__ bias, const __nv_bfloat16* pooler, int pooler_stride,
    const float* __restrict__ wexp, float eps, const int* __restrict__ local_start,
    float* tw, int* ids, int* lids, __nv_bfloat16* xn, bool do_route, bool do_norm, int* rflag) {
  __shared__ float ws[RT / 32];
  const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = threadIdx.x * 16;
  float g[16], bs[8], v[16], lg[8];
  ldf(wexp + c, g); ldf(wexp + c + 8, g + 8);
  if (warp == 0) ldf(bias + lane * 8, bs);
  const int l0 = local_start[0];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (do_norm) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const float* row = logits + (size_t)t * logits_stride;
  if (do_route && warp == 0) {
    if constexpr (Stacked) {
      float lo[8];
      ldf_cg(row + DX + lane * 8, lg); ldf_cg(row + DX + NE + lane * 8, lo);
      for (int i = 0; i < 8; i++) lg[i] += lo[i];
    } else if constexpr (Fixed) {
      ldq_cg(reinterpret_cast<const long long*>(logits) + (size_t)t * logits_stride + lane * 8, lg);
    } else {
      float part[Splits][8];
#pragma unroll
      for (int q = 0; q < Splits; q++) ldf_cg(row + (size_t)q * split_stride + lane * 8, part[q]);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = part[0][i];
#pragma unroll
        for (int q = 1; q < Splits; q++) v += part[q][i];
        lg[i] = v;
      }
    }
  }
  float z = 0.f;
  if (do_norm) {
    if constexpr (Stacked) {
      ldf_cg(row + c, v); ldf_cg(row + c + 8, v + 8);
      for (int i = 0; i < 16; i++) { v[i] = __bfloat162float(__float2bfloat16_rn(v[i])); z += v[i] * v[i]; }
    } else {
      ldh_cg(pooler + (size_t)t * pooler_stride + c, v);
      ldh_cg(pooler + (size_t)t * pooler_stride + c + 8, v + 8);
      for (int i = 0; i < 16; i++) z += v[i] * v[i];
    }
  }
  z = wsum(z);
  if (lane == 0) ws[warp] = z;
  if (do_route && warp == 0) select_fast(lg, bs, lane, t, l0, tw, ids, lids);
  if (do_route && warp == 0 && rflag != nullptr && gridDim.x <= 32) {
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      const int T = (int)gridDim.x;
      bool last = true;
      if (T > 1) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(rflag + 68 + T) : "memory");
        last = old == T - 1;
        if (last) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(rflag + 68 + T) : "memory");
      }
      if (last) {
        int e;
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(e) : "l"(rflag + 2 + 2 * T) : "memory");
        asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(rflag + 3 + 2 * T), "r"(e) : "memory");
      }
    }
  }
  if (!do_norm) return;
  __syncthreads();
  float total = 0.f;
  for (int i = 0; i < RT / 32; i++) total += ws[i];
  const float inverse_rms = rsqrtf(total / DX + eps);
  for (int i = 0; i < 16; i++) v[i] *= inverse_rms * g[i];
  sth(xn + (size_t)t * DX + c, v); sth(xn + (size_t)t * DX + c + 8, v + 8);
}


__global__ void __launch_bounds__(RT) xnorm_kernel(const __nv_bfloat16* pooler, int pooler_stride,
    const float* __restrict__ wexp, float eps, __nv_bfloat16* xn, int early) {
  __shared__ float ws[RT / 32];
  const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = threadIdx.x * 16;
  float g[16], v[16];
  ldf(wexp + c, g); ldf(wexp + c + 8, g + 8);
  if (early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float z = 0.f;
  ldh_cg(pooler + (size_t)t * pooler_stride + c, v);
  ldh_cg(pooler + (size_t)t * pooler_stride + c + 8, v + 8);
  for (int i = 0; i < 16; i++) z += v[i] * v[i];
  z = wsum(z);
  if (lane == 0) ws[warp] = z;
  __syncthreads();
  float total = 0.f;
  for (int i = 0; i < RT / 32; i++) total += ws[i];
  const float inverse_rms = rsqrtf(total / DX + eps);
  for (int i = 0; i < 16; i++) v[i] *= inverse_rms * g[i];
  sth(xn + (size_t)t * DX + c, v); sth(xn + (size_t)t * DX + c + 8, v + 8);
}

void xnorm(torch::Tensor pooler, torch::Tensor weights, double eps, torch::Tensor xn) {
  TORCH_CHECK(pooler.size(1) == DX && xn.size(1) == DX && weights.numel() == DX, "xnorm: 4096 columns");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(pooler.size(0));
  cfg.blockDim = dim3(RT);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, xnorm_kernel, (const __nv_bfloat16*)pooler.data_ptr(), (int)pooler.stride(0),
      weights.data_ptr<float>(), (float)eps, (__nv_bfloat16*)xn.data_ptr(), (int)(pooler.size(0) <= 32)) == cudaSuccess, "xnorm launch failed");
}


template <bool Stacked, int Splits, bool Fixed = false>
void launch_route(torch::Tensor logits, int64_t split_stride, torch::Tensor bias, torch::Tensor pooler, torch::Tensor weights,
    double eps, torch::Tensor local_start, torch::Tensor tw, torch::Tensor ids,
    torch::Tensor lids, torch::Tensor xn, RouteMode mode, torch::Tensor rflag) {
  const bool do_route = mode == RouteMode::Route || mode == RouteMode::RouteAndNorm;
  const bool do_norm = mode == RouteMode::Norm || mode == RouteMode::RouteAndNorm;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(logits.size(0));
  cfg.blockDim = dim3(do_norm ? RT : 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, route<Stacked, Splits, Fixed>, (const float*)logits.data_ptr(), (int)logits.stride(0), (int)split_stride,
      bias.data_ptr<float>(), (const __nv_bfloat16*)pooler.data_ptr(), (int)pooler.stride(0),
      weights.data_ptr<float>(), (float)eps, local_start.data_ptr<int>(), tw.data_ptr<float>(),
      ids.data_ptr<int>(), lids.data_ptr<int>(), (__nv_bfloat16*)xn.data_ptr(), do_route, do_norm,
      rflag.numel() >= 104 ? rflag.data_ptr<int>() : nullptr) == cudaSuccess,
      "routing launch failed");
}

void routing(torch::Tensor logits, torch::Tensor bias, torch::Tensor pooler, torch::Tensor weights,
    double eps, torch::Tensor local_start, torch::Tensor tw, torch::Tensor ids,
    torch::Tensor lids, torch::Tensor xn, int64_t mode, int64_t splits, int64_t split_stride, torch::Tensor rflag) {
  TORCH_CHECK(mode >= (int64_t)RouteMode::Route && mode <= (int64_t)RouteMode::RouteAndNorm, "invalid route mode");
  const RouteMode m = (RouteMode)mode;
  if (logits.scalar_type() == at::kLong) {
    TORCH_CHECK(splits == 1, "routing: fixed-point logits have one slot");
    launch_route<false, 1, true>(logits, split_stride, bias, pooler, weights, eps, local_start, tw, ids, lids, xn, m, rflag);
    return;
  }
  switch (splits) {
    case 1: launch_route<false, 1>(logits, split_stride, bias, pooler, weights, eps, local_start, tw, ids, lids, xn, m, rflag); break;
    case 8: launch_route<false, 8>(logits, split_stride, bias, pooler, weights, eps, local_start, tw, ids, lids, xn, m, rflag); break;
    case 16: launch_route<false, 16>(logits, split_stride, bias, pooler, weights, eps, local_start, tw, ids, lids, xn, m, rflag); break;
    default: TORCH_CHECK(false, "routing: unsupported split count");
  }
}


__global__ void __launch_bounds__(RT + 32) route_st_sep(const float* logits, int logits_stride,
    const float* __restrict__ bias, const float* __restrict__ wexp, float eps, const int* __restrict__ local_start,
    float* tw, int* ids, int* lids, __nv_bfloat16* xn) {
  __shared__ float ws[RT / 32];
  const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float* row = logits + (size_t)t * logits_stride;
  if (warp == RT / 32) {
    float bs[8], lg[8], lo[8];
    ldf(bias + lane * 8, bs);
    const int l0 = local_start[0];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    ldf_cg(row + DX + lane * 8, lg); ldf_cg(row + DX + NE + lane * 8, lo);
    for (int i = 0; i < 8; i++) lg[i] += lo[i];
    select_fast(lg, bs, lane, t, l0, tw, ids, lids);
    return;
  }
  const int c = threadIdx.x * 16;
  float g[16], v[16];
  ldf(wexp + c, g); ldf(wexp + c + 8, g + 8);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float z = 0.f;
  ldf_cg(row + c, v); ldf_cg(row + c + 8, v + 8);
  for (int i = 0; i < 16; i++) { v[i] = __bfloat162float(__float2bfloat16_rn(v[i])); z += v[i] * v[i]; }
  z = wsum(z);
  if (lane == 0) ws[warp] = z;
  asm volatile("bar.sync 1, %0;" :: "r"(RT) : "memory");
  float total = 0.f;
  for (int i = 0; i < RT / 32; i++) total += ws[i];
  const float inverse_rms = rsqrtf(total / DX + eps);
  for (int i = 0; i < 16; i++) v[i] *= inverse_rms * g[i];
  sth(xn + (size_t)t * DX + c, v); sth(xn + (size_t)t * DX + c + 8, v + 8);
}

void routing_st(torch::Tensor stacked, torch::Tensor bias, torch::Tensor weights, double eps,
    torch::Tensor local_start, torch::Tensor tw, torch::Tensor ids, torch::Tensor lids, torch::Tensor xn) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(stacked.size(0));
  cfg.blockDim = dim3(RT + 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, route_st_sep, stacked.data_ptr<float>(), (int)stacked.stride(0),
      bias.data_ptr<float>(), weights.data_ptr<float>(), (float)eps, local_start.data_ptr<int>(), tw.data_ptr<float>(),
      ids.data_ptr<int>(), lids.data_ptr<int>(), (__nv_bfloat16*)xn.data_ptr()) == cudaSuccess, "routing_st launch failed");
}

}
'''

_ROUTING_MODULE = None


def _routing_module():
  global _ROUTING_MODULE
  if _ROUTING_MODULE is None:
    import os
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
    digest = _routing_hashlib.sha256((_ROUTING_CPP + _ROUTING_CUDA).encode()).hexdigest()[:12]
    _ROUTING_MODULE = _routing_load_inline(
        name='decode_routing_' + digest,
        cpp_sources=_ROUTING_CPP,
        cuda_sources=_ROUTING_CUDA,
        functions=['xnorm', 'rtx_run', 'rtx_run1', 'rtx_run6', 'rtx_occ', 'rk', 'routing', 'routing_st'],
        extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-DNDEBUG'],
        no_implicit_headers=True,
        verbose=False,
    )
  return _ROUTING_MODULE


def _g():
  return _routing_module()


def _routing_pack_plane(weight):
  rows, columns = weight.shape
  tiles = weight.view(rows // 16, 2, 8, columns // 64, 4, 4, 2, 2)
  return tiles.permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(rows // 16, columns // 64, 4, 32, 8).contiguous()


def _routing_prepare(weights):
  router = weights['router'].contiguous()
  high = router.to(torch.bfloat16)
  low = (router - high.float()).to(torch.bfloat16)
  high_bits = high.view(torch.int16).to(torch.int32) & 32767
  low_bits = low.view(torch.int16).to(torch.int32) & 32767
  state = dict(
      weight=router,
      high_t=high.t().contiguous(),
      low_t=low.t().contiguous(),
      packed=torch.stack([_routing_pack_plane(high), _routing_pack_plane(low)], 2).reshape(16, 128, -1).contiguous(),
      concatenated=torch.cat([high, low], 1).contiguous(),
      counters=torch.zeros(16, dtype=torch.int32, device=router.device),
      sm_count=torch.cuda.get_device_properties(router.device).multi_processor_count,
      subnormal_weights=bool((((high_bits > 0) & (high_bits < 128)) | ((low_bits > 0) & (low_bits < 128))).any()),
      cluster8_ready=False,
      cluster6_ready=False,
      report='not compiled',
  )
  module = _routing_module()
  try:
    ready = True
    for tokens in (1, 16, 32):
      x = torch.zeros((tokens, 8192), dtype=torch.bfloat16, device=router.device)
      out = torch.empty((tokens, 256), dtype=torch.int64, device=router.device)
      ready = ready and module.rtx_run(state['packed'], x, out) >= 16
    torch.cuda.synchronize()
    state['cluster8_ready'] = ready
    if ready:
      blocks = module.rtx_occ(32, 0)
      clusters8, clusters6 = module.rtx_occ(32, 8), module.rtx_occ(32, 6)
      state['cluster6_ready'] = blocks == 1 and 0 <= clusters8 < 16 and clusters6 >= 16 and module.rtx_occ(16, 6) >= 16
      if state['cluster6_ready']:
        for tokens in (16, 32):
          x = torch.zeros((tokens, 8192), dtype=torch.bfloat16, device=router.device)
          out = torch.empty((tokens, 256), dtype=torch.int64, device=router.device)
          module.rtx_run6(state['packed'], x, out)
        torch.cuda.synchronize()
    state['report'] = 'cluster probe passed' if ready else 'cluster probe returned fewer than 16 active clusters'
  except Exception as error:
    state['report'] = type(error).__name__ + ': ' + str(error)[:240]
  return state


def _routing_reference(x, state):
  if x.shape[0] <= 8 or x.shape[1] != 8192:
    return torch.nn.functional.linear(x.float(), state['weight'])
  output = torch.mm(x, state['high_t'], out_dtype=torch.float32)
  output += torch.mm(x, state['low_t'], out_dtype=torch.float32)
  return output


_ROUTE_SPLITS = (1, 8, 16)


def _router_partials(x, state, variant, tile=None):
  """Run the variant and padded tile selected by the layer's dispatch table.

    Returns (partials, splits): partials is [splits, rows, 256], one slot per K split, rows >= x rows; the logits
    are the sum over the split axis in ascending order. The cluster routers return one int64 slot of fixed-point
    sums (value * 2^32)."""
  tokens = x.shape[0]
  if tokens < 1 or x.shape[1] != 8192 or state['subnormal_weights'] or variant == 'reference':
    return _routing_reference(x, state)[None], 1
  if tile is not None and tokens != tile:
    if tokens > tile:
      raise ValueError('router dispatch tile is smaller than the input')
    padded = _tile_view(x, tile)
    if padded is None:
      padded = torch.empty((tile, x.shape[1]), dtype=x.dtype, device=x.device)
      padded[:tokens].copy_(x)
      padded[tokens:].zero_()
    return _router_partials(padded, state, variant)
  x = x.contiguous()
  module = _routing_module()
  if variant in ('cluster8', 'cluster6', 'cluster8s'):
    if not state['cluster8_ready']:
      return torch.nn.functional.linear(x.float(), state['weight'])[None], 1
    out = torch.empty((1, tokens, 256), dtype=torch.int64, device=x.device)
    if variant == 'cluster6' and state['cluster6_ready']:
      module.rtx_run6(state['packed'], x, out[0])
    elif variant == 'cluster8s' and tokens == 1:
      module.rtx_run1(state['packed'], x, out[0])
    else:
      module.rtx_run(state['packed'], x, out[0])
    return out, 1
  if variant in ('splitk', 'splitk_early'):
    tiles = (tokens + 63) // 64
    early = variant == 'splitk_early'
    split_counts = (32, 16, 11, 8) if early else (8, 8, 8, 8)
    splits = max(1, min(split_counts[tiles - 1], state['sm_count'] // (4 * tiles)))
    stages = 8 if early and tiles == 4 else 6
    out = torch.empty((splits, tokens, 256), dtype=torch.float32, device=x.device)
    module.rk(state['concatenated'], x, out, splits, early, stages)
    return out, splits
  raise ValueError('unknown router variant: ' + str(variant))


def _router_project(x, state, variant, tile=None):
  """Router logits [tokens, 256] for the dispatch table's variant and tile."""
  partials, splits = _router_partials(x, state, variant, tile)
  if partials.dtype == torch.int64:
    partials = partials.double() * 2.0 ** -32
  logits = partials[0] if splits == 1 else partials.sum(0)
  return logits[:x.shape[0]].float()


def _router_split_logits(x, state, variant, tile=None):
  """(first split's rows [tokens, 256], split count, split stride) for the route kernel's ordered sum."""
  partials, splits = _router_partials(x, state, variant, tile)
  if splits not in _ROUTE_SPLITS:
    partials, splits = partials.sum(0, keepdim=True), 1
  return partials[0, :x.shape[0]], splits, partials.stride(0)


def _g_router(h, h32, state, tokens, variant=None, tile=None):
  if variant is None:
    return _project(h, state, 'router', 256)
  return _router_project(h, state['routing'], variant, tile)


def _projection_router_call(x, n, state):
  routing = state['routing']
  tokens = x.shape[0]
  if n != 256 or tokens < 1 or x.shape[1] != 8192:
    return torch.nn.functional.linear(x.float(), routing['weight'][:n])
  if tokens > 256:
    return torch.cat([_projection_router_call(x[start:start + 256], n, state)
                      for start in range(0, tokens, 256)], dim=0)
  plan = layer_plan(tokens)
  return _router_project(x, routing, plan.router, plan.max_tokens)


@triton.jit
def _routing_local_ids_kernel(ids, local_start, out, count,
                              N_EXPERTS: tl.constexpr, LOCAL: tl.constexpr,
                              BLOCK: tl.constexpr, PDL: tl.constexpr):
  if PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  valid = offsets < count
  expert = tl.load(ids + offsets, mask=valid, other=0)
  start = tl.load(local_start)
  local = (expert - start + N_EXPERTS) % N_EXPERTS
  tl.store(out + offsets, tl.where(local < LOCAL, local, -1), mask=valid)


def local_ids(topk_ids, local_start):
  out = torch.empty_like(topk_ids, dtype=torch.int32)
  count = topk_ids.numel()
  _routing_local_ids_kernel[triton.cdiv(count, 1024),](
      topk_ids, local_start, out, count, N_EXPERTS=256, LOCAL=32,
      BLOCK=1024, PDL=True, launch_pdl=True)
  return out


@triton.jit
def _routing_rms_kernel(x, weight, out, eps, stride, D: tl.constexpr, PDL: tl.constexpr):
  if PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  row = tl.program_id(0)
  columns = tl.arange(0, D)
  values = tl.load(x + row * stride + columns).to(tl.float32)
  inverse = tl.rsqrt(tl.sum(values * values, 0) / D + eps)
  tl.store(out + row * D + columns,
           (values * inverse * tl.load(weight + columns).to(tl.float32)).to(tl.bfloat16))


def rms(x, weight, eps):
  out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
  _routing_rms_kernel[x.shape[0],](x, weight, out, eps, x.stride(0),
                                 D=x.shape[1], num_warps=8, PDL=True, launch_pdl=True)
  return out


LOCAL_IDS, RMS = local_ids, rms


# SPDX-License-Identifier: Apache-2.0
"""Residual boundaries for full and sliced projection outputs."""

import hashlib as _boundary_hashlib
from functools import lru_cache as _boundary_cache

_BOUNDARY_HIDDEN = 8192
_BOUNDARY_SLICE_WIDTH = 1024
_BOUNDARY_POST_EPS = 1e-8
_BOUNDARY_PRE_EPS = 1e-5

_BOUNDARY_CUDA = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdexcept>
#include <stdint.h>
namespace torch { using namespace at; }
namespace BOUNDARY_NAMESPACE {
namespace cg = cooperative_groups;
using BF = __nv_bfloat16;
constexpr int H = 8192;

template<int V> __device__ __forceinline__ void load_half(const __half* p, float* x) {
  unsigned u[V/2];
  if constexpr(V==8) { uint4 z=__ldcg((const uint4*)p); u[0]=z.x;u[1]=z.y;u[2]=z.z;u[3]=z.w; }
  else if constexpr(V==4) { uint2 z=__ldcg((const uint2*)p);u[0]=z.x;u[1]=z.y; }
  else u[0]=__ldcg((const unsigned*)p);
  #pragma unroll
  for(int j=0;j<V/2;j++) { float2 z=__half22float2(*reinterpret_cast<const __half2*>(&u[j]));x[2*j]=z.x;x[2*j+1]=z.y; }
}
template<int V> __device__ __forceinline__ void store_half(__half* p, const float* x) {
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++) { __half2 z=__floats2half2_rn(x[2*j],x[2*j+1]);u[j]=*reinterpret_cast<const unsigned*>(&z); }
  if constexpr(V==8) *(uint4*)p=make_uint4(u[0],u[1],u[2],u[3]);
  else if constexpr(V==4) *(uint2*)p=make_uint2(u[0],u[1]);
  else *(unsigned*)p=u[0];
}
__device__ __forceinline__ void load_float8_cg(const __half* p,float* x) { load_half<8>(p,x); }
__device__ __forceinline__ void store_float8(__half* p,const float* x) { store_half<8>(p,x); }
template<int V> __device__ __forceinline__ void load_float(const __half* p,float* x) { load_half<V>(p,x); }
template<int V> __device__ __forceinline__ void store_float(__half* p,const float* x) { store_half<V>(p,x); }
__device__ __forceinline__ void load_float_pair(const __half* p,float* x) { load_half<2>(p,x); }

__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ void load_float8(const float* p, float* v) { float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }
__device__ __forceinline__ void store_float8(float* p, const float* v) { *(float4*)p = make_float4(v[0], v[1], v[2], v[3]); *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]); }
__device__ __forceinline__ void load_bf16_8(const __nv_bfloat16* p, float* v) { uint4 u = *(const uint4*)p; const __nv_bfloat162* h = (const __nv_bfloat162*)&u;
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; } }
__device__ __forceinline__ void load_float8_cg(const float* p, float* v) { float4 a = __ldcg((const float4*)p), b = __ldcg((const float4*)(p + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }
__device__ __forceinline__ void load_bf16_8_cg(const __nv_bfloat16* p, float* v) { uint4 u = __ldcg((const uint4*)p); const __nv_bfloat162* h = (const __nv_bfloat162*)&u;
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; } }
__device__ __forceinline__ void store_bf16_8(__nv_bfloat16* p, const float* v) { uint4 u; __nv_bfloat162* h = (__nv_bfloat162*)&u;
  for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); *(uint4*)p = u; }

template <int NC, int NT> __device__ __forceinline__ float row_sum(float v, float* ws, float* part, int k) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) { float s = 0.f; for (int i = 0; i < NT / 32; i++) s += ws[i]; part[k] = s; }
  if constexpr (NC == 1) { __syncthreads(); return part[k]; }
  else { cg::cluster_group cl = cg::this_cluster(); cl.sync(); float t = 0.f; for (int r = 0; r < NC; r++) t += *cl.map_shared_rank(&part[k], r); return t; }
}

template <int NC, bool POST_NORM, bool SLICED_BRANCH, bool WRITE_FP32, typename SI = float, typename SO = float>
__global__ void __launch_bounds__(H / NC / 8) generic_boundary(const __nv_bfloat16* x, int ldx, const SI* s_in, SO* s_out, __nv_bfloat16* h_out,
    float* h32, const float* __restrict__ al, const float* __restrict__ be, const float* __restrict__ wp, const float* __restrict__ wq,
    float ep, float eq, int early) {
  constexpr int NT = H / NC / 8;
  __shared__ float ws[NT / 32], part[2];
  const int rank = NC == 1 ? 0 : (int)cg::this_cluster().block_rank(), row = blockIdx.y, c = rank * (H / NC) + threadIdx.x * 8;
  float a[8], b[8], p[8], q[8], s[8], v[8];
  load_float8(al + c, a); load_float8(be + c, b); load_float8(wq + c, q);
  if (POST_NORM) load_float8(wp + c, p);
  float r1 = 0.f, z = 0.f;
  if constexpr (SLICED_BRANCH) {
    load_float8_cg(s_in + (size_t)row * H + c, s);
    if (rank * (H / NC) < ldx) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (c < ldx) load_bf16_8_cg(x + (size_t)row * ldx + c, v); else for (int i = 0; i < 8; i++) v[i] = 0.f;
      for (int i = 0; i < 8; i++) { if (POST_NORM) v[i] *= p[i]; z += v[i] * v[i]; }
      r1 = rsqrtf(row_sum<1, NT>(z, ws, part, 0) / H + ep);
    } else {
      for (int i = 0; i < 8; i++) v[i] = 0.f;
    }
  } else {
  if (early) load_float8_cg(s_in + (size_t)row * H + c, s);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!early) load_float8_cg(s_in + (size_t)row * H + c, s);
  load_bf16_8_cg(x + (size_t)row * ldx + c, v);
  for (int i = 0; i < 8; i++) { if (POST_NORM) v[i] *= p[i]; z += v[i] * v[i]; }
  r1 = rsqrtf(row_sum<NC, NT>(z, ws, part, 0) / H + ep);
  }
  z = 0.f;
  for (int i = 0; i < 8; i++) { s[i] = a[i] * s[i] + b[i] * (v[i] * r1); z += s[i] * s[i]; }
  store_float8(s_out + (size_t)row * H + c, s);
  const float r2 = rsqrtf(row_sum<NC, NT>(z, ws, part, 1) / H + eq);
  for (int i = 0; i < 8; i++) s[i] *= r2 * q[i];
  store_bf16_8(h_out + (size_t)row * H + c, s);
  if (WRITE_FP32) { for (int i = 0; i < 8; i++) s[i] = __bfloat162float(__float2bfloat16_rn(s[i])); store_float8(h32 + (size_t)row * H + c, s); }
  if constexpr (NC > 1) cg::this_cluster().sync();
}


template <typename K, typename... A> static void launch_dependent(K k, dim3 grid, dim3 block, int cluster, A... args) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = grid; cfg.blockDim = block; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2]; int n = 0;
  if (cluster > 1) { at[n].id = cudaLaunchAttributeClusterDimension; at[n].val.clusterDim.x = cluster; at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1; n++; }
  at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; n++;
  cfg.attrs = at; cfg.numAttrs = n;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, k, args...) == cudaSuccess, "glue launch failed");
}

template <int NC, typename SI = float, typename SO = float> static void launch_generic_cluster(torch::Tensor x, torch::Tensor si, torch::Tensor so, torch::Tensor h, torch::Tensor h32, torch::Tensor al,
    torch::Tensor be, torch::Tensor wp, torch::Tensor wq, double ep, double eq, bool postw, bool slice, bool hf32, bool early) {
  dim3 grid(NC, si.size(0)), block(H / NC / 8);
  auto X = (const __nv_bfloat16*)x.data_ptr(); int ldx = x.stride(0);
  const SI *Si = (const SI*)si.data_ptr(); const float *A = al.data_ptr<float>(), *B = be.data_ptr<float>(), *P = wp.data_ptr<float>(), *Q = wq.data_ptr<float>();
  SO *So = (SO*)so.data_ptr(); float *F = hf32 ? h32.data_ptr<float>() : nullptr; auto Ho = (__nv_bfloat16*)h.data_ptr();
#define B_(a, b, c) launch_dependent(generic_boundary<NC, a, b, c, SI, SO>, grid, block, NC, X, ldx, Si, So, Ho, F, A, B, P, Q, (float)ep, (float)eq, (int)early)
  if (postw) { if (slice) B_(true, true, false); else B_(true, false, false); } else { if (hf32) B_(false, false, true); else B_(false, false, false); }
#undef B_
}
template <int NC> static void launch_generic_typed(torch::Tensor x, torch::Tensor si, torch::Tensor so, torch::Tensor h, torch::Tensor h32, torch::Tensor al,
    torch::Tensor be, torch::Tensor wp, torch::Tensor wq, double ep, double eq, bool postw, bool slice, bool hf32, bool early) {
  if (so.scalar_type() == at::kHalf) launch_generic_cluster<NC,float,__half>(x,si,so,h,h32,al,be,wp,wq,ep,eq,postw,slice,hf32,early);
  else if (si.scalar_type() == at::kHalf) launch_generic_cluster<NC,__half,float>(x,si,so,h,h32,al,be,wp,wq,ep,eq,postw,slice,hf32,early);
  else launch_generic_cluster<NC>(x,si,so,h,h32,al,be,wp,wq,ep,eq,postw,slice,hf32,early);
}
void boundary(torch::Tensor x, torch::Tensor si, torch::Tensor so, torch::Tensor h, torch::Tensor h32, torch::Tensor al, torch::Tensor be,
    torch::Tensor wp, torch::Tensor wq, double ep, double eq, bool postw, bool slice, bool hf32, bool early, int64_t nc) {
  if (nc == 8) launch_generic_typed<8>(x, si, so, h, h32, al, be, wp, wq, ep, eq, postw, slice, hf32, early);
  else if (nc == 4) launch_generic_typed<4>(x, si, so, h, h32, al, be, wp, wq, ep, eq, postw, slice, hf32, early);
  else launch_generic_typed<1>(x, si, so, h, h32, al, be, wp, wq, ep, eq, postw, slice, hf32, early);
}

struct ClusterBoundaryArgs {
  const BF *branch, *post, *pre;
  const void *stream; const float *alpha, *beta;
  BF *out;
  void *next; float *router;
  int rows;
  const float *post32, *pre32;
};

__device__ __forceinline__ float add_rn(float x, float y) {
  float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float mul_rn(float x, float y) {
  float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float fma_rn(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float round_bf16(float x) {
  BF z = __float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float rms_rsqrt(float x, float eps) {
  float z = fma_rn(x, 0.0001220703125f, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
template<int V> __device__ __forceinline__ void load_float(const float* p, float* x) {
  if constexpr (V == 4) {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
      :"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
      :"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
  }
}
template<int V> __device__ __forceinline__ void load_bf16(const BF* p, float* x) {
  unsigned u[V/2];
  if constexpr (V == 4) {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.b32 %0,[%1];":"=r"(u[0]):"l"(p):"memory");
  }
  #pragma unroll
  for (int j=0;j<V/2;j++) {
    x[2*j]=__uint_as_float(u[j]<<16);
    x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
  }
}
template<int V> __device__ __forceinline__ void store_float(float* p, const float* x) {
  if constexpr (V == 4) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
      ::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
  } else {
    asm volatile("st.global.v2.f32 [%0],{%1,%2};"
      ::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
  }
}
template<int V> __device__ __forceinline__ void store_bf16(BF* p, const float* x) {
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++) {
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
  }
  if constexpr(V==4) {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
  } else {
    asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u[0]):"memory");
  }
}

template<int N> __device__ __forceinline__ float local_squares(const float (&x)[N]) {
  float q[N/2];
  #pragma unroll
  for(int j=0;j<N/2;j++) q[j]=fma_rn(x[2*j],x[2*j],mul_rn(x[2*j+1],x[2*j+1]));
  #pragma unroll
  for(int width=N/2;width>1;width/=2) {
    #pragma unroll
    for(int j=0;j<width/2;j++) q[j]=add_rn(q[2*j],q[2*j+1]);
  }
  return q[0];
}
__device__ __forceinline__ float butterfly(float x, int first) {
  #pragma unroll
  for(int d=first;d;d>>=1) x=add_rn(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares(const float (&x)[N], float* sm,
                                                cg::cluster_group cluster, int rank) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sum=butterfly(local_squares(x),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* p=cluster.map_shared_rank(sm,dst);
      p[rank*warps_per_cta+warp]=sum;
    }
  }
  cluster.sync();
  float all=sm[lane&(NW-1)];
  return butterfly(all,NW/2);
}

struct XchgState { float4 p[32]; unsigned long long bar; };
__device__ __forceinline__ XchgState& xchg_state() { __shared__ __align__(16) XchgState x; return x; }
template<int NW>
__device__ __forceinline__ void cluster_sums4_async(const float (&q)[4], int rank, float (&t)[4]) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  XchgState& x=xchg_state();
  float v[4];
  #pragma unroll
  for(int i=0;i<4;i++) v[i]=butterfly(q[i],16);
  if(lane==0 && warp<warps_per_cta) {
    const uint32_t slot=(uint32_t)__cvta_generic_to_shared(&x.p[rank*warps_per_cta+warp]);
    const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&x.bar);
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      uint32_t rs, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rs) : "r"(slot), "r"(dst));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(dst));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
                   :: "r"(rs), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rb) : "memory");
    }
  }
  const uint32_t lbar=(uint32_t)__cvta_generic_to_shared(&x.bar);
  uint32_t done=0;
  while(!done) {
    asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}\n"
                 : "=r"(done) : "r"(lbar) : "memory");
  }
  const float4 w=x.p[lane&(NW-1)];
  t[0]=butterfly(w.x,NW/2); t[1]=butterfly(w.y,NW/2); t[2]=butterfly(w.z,NW/2); t[3]=butterfly(w.w,NW/2);
}

template<int NW>
__device__ __forceinline__ void cluster_sums4(const float (&q)[4], float* sm, cg::cluster_group cluster, int rank, float (&t)[4]) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float v[4];
  #pragma unroll
  for(int i=0;i<4;i++) v[i]=butterfly(q[i],16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* p=cluster.map_shared_rank(sm,dst);
      #pragma unroll
      for(int i=0;i<4;i++) p[i*NW+rank*warps_per_cta+warp]=v[i];
    }
  }
  cluster.sync();
  #pragma unroll
  for(int i=0;i<4;i++) t[i]=butterfly(sm[i*NW+(lane&(NW-1))],NW/2);
}

template<int V,int NW,bool POST_NORM,bool WRITE_FP32,bool STREAM_FIRST_FMA,typename SI=float,typename SO=float,bool ONE=false,bool SL=false,bool RND=true>
__global__ __launch_bounds__(128) void native_cluster_boundary(ClusterBoundaryArgs a) {
  constexpr int logical_threads=NW*32;
  constexpr int per_cta=logical_threads/8;
  constexpr int N=8192/logical_threads;
  constexpr int repeats=N/V;
  cg::cluster_group cluster=cg::this_cluster();
  int rank=cluster.block_rank(), tid=threadIdx.x;
  int logical=rank*per_cta+(tid%per_cta);
  int row=blockIdx.x/8;
  bool active=tid<per_cta;
  float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N];
  __shared__ float partials[2][NW];
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    load_float<V>((const SI*)a.stream+row*8192+col,s+r*V);
    load_float<V>(a.alpha+col,alpha+r*V);
    load_float<V>(a.beta+col,beta+r*V);
    if constexpr(!RND) {
      load_float<V>(a.pre32+col,pre+r*V);
      if constexpr(POST_NORM) load_float<V>(a.post32+col,post+r*V);
    } else {
      load_bf16<V>(a.pre+col,pre+r*V);
      if constexpr(POST_NORM) load_bf16<V>(a.post+col,post+r*V);
    }

  }
  float qa=0.f;
  if constexpr(ONE) {
    #pragma unroll
    for(int k=0;k<N;k++) { float u=mul_rn(alpha[k],s[k]); qa=fma_rn(u,u,qa); }
    if(tid==0) {
      const uint32_t b=(uint32_t)__cvta_generic_to_shared(&xchg_state().bar);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(8*(NW/8)*16) : "memory");
    }
  }
  cluster.sync();
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if constexpr(SL) {
      if(col<1024) load_bf16<V>(a.branch+row*1024+col,b+r*V);
      else {
        #pragma unroll
        for(int j=0;j<V;j++) b[r*V+j]=0.f;
      }
    } else load_bf16<V>(a.branch+row*8192+col,b+r*V);
    if constexpr(POST_NORM) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=RND?round_bf16(mul_rn(b[r*V+j],post[r*V+j])):mul_rn(b[r*V+j],post[r*V+j]);
    }
  }
  float r1, t4[4];
  if constexpr(ONE) {
    __shared__ float partials4[4*NW];
    float qc=0.f, qd=0.f;
    #pragma unroll
    for(int k=0;k<N;k++) { float u=mul_rn(alpha[k],s[k]), w=mul_rn(beta[k],b[k]); qc=fma_rn(u,w,qc); qd=fma_rn(w,w,qd); }
    const float q[4]={local_squares(b),qa,qc,qd};
    cluster_sums4_async<NW>(q,rank,t4);
    r1=rms_rsqrt(t4[0],1.e-8f);
  } else {
    r1=rms_rsqrt(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);
  }
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    {
      #pragma unroll
      for(int j=0;j<V;j++) {
        int k=r*V+j;
        float bn=RND?round_bf16(mul_rn(b[k],r1)):mul_rn(b[k],r1);
        if(STREAM_FIRST_FMA && col<4096)
          ns[k]=fma_rn(alpha[k],s[k],mul_rn(beta[k],bn));
        else
          ns[k]=fma_rn(beta[k],bn,mul_rn(alpha[k],s[k]));
      }
      if(active) store_float<V>((SO*)a.next+row*8192+col,ns+r*V);
    }
  }
  float r2;
  if constexpr(ONE) {
    const float m=fma_rn(mul_rn(r1,r1),t4[3],fma_rn(2.f*r1,t4[2],t4[1])), g=fma_rn(mul_rn(r1,r1),t4[3],t4[1]);
    if(2.f*m>=g) r2=rms_rsqrt(fmaxf(m,0.f),1.e-5f);
    else r2=rms_rsqrt(cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
  }
  else r2=rms_rsqrt(cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    float h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=mul_rn(mul_rn(ns[r*V+j],r2),pre[r*V+j]);
    if(active) {
      store_bf16<V>(a.out+row*8192+col,h);
      if constexpr(WRITE_FP32) store_float<V>(a.router+row*8192+col,h);
    }
  }
}

template<typename F> void launch_native_cluster(ClusterBoundaryArgs a,F fn,cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim={8,1,1};
  attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=2;
  auto e=cudaLaunchKernelEx(&cfg,fn,a);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void attention_cluster(torch::Tensor branch,torch::Tensor stream,torch::Tensor pre,torch::Tensor alpha,torch::Tensor beta,torch::Tensor out,torch::Tensor next,torch::Tensor router,bool write_router) {
  ClusterBoundaryArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0)};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("attention boundary: rows must be 1..16");
  auto s=(cudaStream_t)at::cuda::getCurrentCUDAStream();
  if(next.scalar_type()==at::kHalf) {
  if(write_router) {
    if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,false,true,true,float,__half>,s);
    else launch_native_cluster(a,native_cluster_boundary<4,32,false,true,false,float,__half>,s);
  } else {
    if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,false,false,true,float,__half>,s);
    else launch_native_cluster(a,native_cluster_boundary<4,32,false,false,false,float,__half>,s);
  }
  } else {
  if(write_router) {
    if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,false,true,true>,s);
    else launch_native_cluster(a,native_cluster_boundary<4,32,false,true,false>,s);
  } else {
    if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,false,false,true,float,float,true>,s);
    else launch_native_cluster(a,native_cluster_boundary<4,32,false,false,false,float,float,true>,s);
  }
  }
}
void ffn_cluster(torch::Tensor branch,torch::Tensor stream,torch::Tensor post,torch::Tensor pre,torch::Tensor alpha,torch::Tensor beta,torch::Tensor out,torch::Tensor next) {
  ClusterBoundaryArgs a{(const BF*)branch.data_ptr(),(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0)};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("FFN boundary: rows must be 1..16");
  auto s=(cudaStream_t)at::cuda::getCurrentCUDAStream();
  if(stream.scalar_type()==at::kHalf) {
  if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,true,false,true,__half,float>,s);
  else launch_native_cluster(a,native_cluster_boundary<4,32,true,false,false,__half,float>,s);
  } else {
  if(a.rows>1) launch_native_cluster(a,native_cluster_boundary<4,32,true,false,true,float,float,true>,s);
  else launch_native_cluster(a,native_cluster_boundary<4,32,true,false,false>,s);
  }
}
__device__ __forceinline__ void load_float_pair(const float* p, float* x) {
  float2 v = *reinterpret_cast<const float2*>(p); x[0]=v.x; x[1]=v.y;
}
__device__ __forceinline__ void load_bf16_pair(const BF* p, float* x) {
  unsigned u = *reinterpret_cast<const unsigned*>(p);
  x[0]=__uint_as_float(u<<16); x[1]=__uint_as_float(u&0xffff0000u);
}
__device__ __forceinline__ void store_float_pair(float* p, const float* x) {
  asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
}
__device__ __forceinline__ void store_bf16_pair(BF* p, const float* x) {
  unsigned u;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u):"f"(x[1]),"f"(x[0]));
  asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u):"memory");
}
__device__ __forceinline__ float pair_sq(float x0, float x1) { return fma_rn(x0,x0,mul_rn(x1,x1)); }
__device__ __forceinline__ float butterfly32(float x) {
  #pragma unroll
  for(int d=16;d;d>>=1) x=add_rn(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}

template<typename SI=float>
__global__ __launch_bounds__(512) void sliced_boundary(const float* part, const SI* stream, const BF* post,
    const BF* pre, const float* alpha, const float* beta, BF* out, float* next, int rows) {
  constexpr int P=512, J=1024/P, JL=512/P, WP=P/32;
  const int t=threadIdx.x, lane=t&31, w=t>>5, row=blockIdx.x;
  __shared__ float sm1[32], sm2[32];
  const SI* srow=stream+(size_t)row*8192;
  float* nrow=next+(size_t)row*8192;
  float ns[J][8], pr[J][8];
  float s0[JL][2], al[JL][2], be[JL][2], po[JL][2];
  float q1[JL], q23[JL];
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      const int col=2*L+2048*r;
      load_bf16_pair(pre+col,pr[j]+2*r);
      if(j<JL && r==0) {
        load_float_pair(srow+col,s0[j]); load_float_pair(alpha+col,al[j]); load_float_pair(beta+col,be[j]); load_bf16_pair(post+col,po[j]);
      } else {
        float s[2],a[2],b[2],p[2];
        load_float_pair(srow+col,s); load_float_pair(alpha+col,a); load_float_pair(beta+col,b); load_bf16_pair(post+col,p);
        #pragma unroll
        for(int k=0;k<2;k++) ns[j][2*r+k]=fma_rn(a[k],s[k],mul_rn(b[k],mul_rn(0.f,p[k])));
      }
    }
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) if(!(j<JL && r==0)) store_float_pair(nrow+2*L+2048*r,ns[j]+2*r);
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    if(j<JL) {
      q1[j]=pair_sq(ns[j][2],ns[j][3]);
      q23[j]=add_rn(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7]));
    } else {
      float v=add_rn(add_rn(pair_sq(ns[j][0],ns[j][1]),pair_sq(ns[j][2],ns[j][3])),
                 add_rn(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7])));
      v=butterfly32(v);
      if(lane==0) { sm2[w+WP*j]=v; sm1[w+WP*j]=0.f; }
    }
  }
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  float b[JL][2];
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
      unsigned u;
      asm volatile("ld.global.b32 %0,[%1];":"=r"(u):"l"(reinterpret_cast<const BF*>(part)+(size_t)row*1024+col):"memory");
      b[j][0]=round_bf16(mul_rn(__uint_as_float(u<<16),po[j][0]));
      b[j][1]=round_bf16(mul_rn(__uint_as_float(u&0xffff0000u),po[j][1]));
    const float z=pair_sq(0.f,0.f);
    float v=add_rn(add_rn(pair_sq(b[j][0],b[j][1]),z),add_rn(z,z));
    v=butterfly32(v);
    if(lane==0) sm1[w+WP*j]=v;
  }
  __syncthreads();
  const float r1=rms_rsqrt(butterfly32(sm1[lane]),1.e-8f);
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
    #pragma unroll
    for(int k=0;k<2;k++) {
      float bn=round_bf16(mul_rn(b[j][k],r1));
      ns[j][k]=fma_rn(al[j][k],s0[j][k],mul_rn(be[j][k],bn));
    }
    store_float_pair(nrow+col,ns[j]);
    float v=add_rn(add_rn(pair_sq(ns[j][0],ns[j][1]),q1[j]),q23[j]);
    v=butterfly32(v);
    if(lane==0) sm2[w+WP*j]=v;
  }
  __syncthreads();
  const float r2=rms_rsqrt(butterfly32(sm2[lane]),1.e-5f);
  BF* orow=out+(size_t)row*8192;
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      float h[2];
      #pragma unroll
      for(int k=0;k<2;k++) h[k]=mul_rn(mul_rn(ns[j][2*r+k],r2),pr[j][2*r+k]);
      store_bf16_pair(orow+2*L+2048*r,h);
    }
  }
}


void ffn_sliced(torch::Tensor branch,torch::Tensor stream,torch::Tensor post,torch::Tensor pre,torch::Tensor alpha,torch::Tensor beta,torch::Tensor out,torch::Tensor next) {
  int rows=(int)stream.size(0);
  if(stream.size(1)!=8192 || branch.size(0)!=rows || branch.size(1)!=1024) throw std::runtime_error("sliced boundary: shape");
  auto s=(cudaStream_t)at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(rows);cfg.blockDim=dim3(512);cfg.stream=s;
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=1;
  cudaError_t e;
  if(rows>1 && stream.scalar_type()!=at::kHalf && next.scalar_type()!=at::kHalf) {
    if(rows<1 || rows>16 || (rows>1 && branch.stride(0)!=1024)) throw std::runtime_error("sliced boundary: shape");
    ClusterBoundaryArgs a{(const BF*)branch.data_ptr(),(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),
               (const float*)stream.data_ptr(),
               (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
               (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),rows};
    launch_native_cluster(a,native_cluster_boundary<4,32,true,false,true,float,float,true,true>,s);
    return;
  }
  if(stream.scalar_type()==at::kHalf) {
    e=cudaLaunchKernelEx(&cfg,sliced_boundary<__half>,(const float*)branch.data_ptr(),(const __half*)stream.data_ptr(),
      (const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
      (BF*)out.data_ptr(),(float*)next.data_ptr(),rows);
  } else {
    e=cudaLaunchKernelEx(&cfg,sliced_boundary<float>,(const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
      (const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
      (BF*)out.data_ptr(),(float*)next.data_ptr(),rows);
  }
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void attention_cluster32(torch::Tensor branch,torch::Tensor stream,torch::Tensor pre,torch::Tensor alpha,torch::Tensor beta,torch::Tensor out,torch::Tensor next) {
  ClusterBoundaryArgs a{(const BF*)branch.data_ptr(),nullptr,nullptr,(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0),nullptr,(const float*)pre.data_ptr()};
  if(a.rows<1 || a.rows>32 || pre.scalar_type()!=at::kFloat || stream.scalar_type()!=at::kFloat || next.scalar_type()!=at::kFloat)
    throw std::runtime_error("attention boundary 32: rows 1..32, FP32 weights and streams");
  launch_native_cluster(a,native_cluster_boundary<4,32,false,false,true,float,float,true,false,false>,(cudaStream_t)at::cuda::getCurrentCUDAStream());
}
void ffn_cluster32(torch::Tensor branch,torch::Tensor stream,torch::Tensor post,torch::Tensor pre,torch::Tensor alpha,torch::Tensor beta,torch::Tensor out,torch::Tensor next) {
  ClusterBoundaryArgs a{(const BF*)branch.data_ptr(),nullptr,nullptr,(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0),(const float*)post.data_ptr(),(const float*)pre.data_ptr()};
  if(a.rows<1 || a.rows>32 || pre.scalar_type()!=at::kFloat || post.scalar_type()!=at::kFloat || stream.scalar_type()!=at::kFloat || next.scalar_type()!=at::kFloat)
    throw std::runtime_error("FFN boundary 32: rows 1..32, FP32 weights and streams");
  launch_native_cluster(a,native_cluster_boundary<4,32,true,false,true,float,float,true,false,false>,(cudaStream_t)at::cuda::getCurrentCUDAStream());
}

}
'''

_BOUNDARY_CPP = r"""
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
namespace torch { using namespace at; }
namespace BOUNDARY_NAMESPACE {
void boundary(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
              torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
              double, double, bool, bool, bool, bool, int64_t);
void attention_cluster(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                       torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool);
void ffn_cluster(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                 torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void ffn_sliced(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void attention_cluster32(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void ffn_cluster32(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("boundary", &BOUNDARY_NAMESPACE::boundary);
  module.def("attention_cluster", &BOUNDARY_NAMESPACE::attention_cluster);
  module.def("ffn_cluster", &BOUNDARY_NAMESPACE::ffn_cluster);
  module.def("ffn_sliced", &BOUNDARY_NAMESPACE::ffn_sliced);
  module.def("attention_cluster32", &BOUNDARY_NAMESPACE::attention_cluster32);
  module.def("ffn_cluster32", &BOUNDARY_NAMESPACE::ffn_cluster32);
}
"""


@_boundary_cache(None)
def _boundaries_module():
  from torch.utils.cpp_extension import load_inline
  digest = _boundary_hashlib.sha256((_BOUNDARY_CUDA + _BOUNDARY_CPP).encode()).hexdigest()[:12]
  namespace = "boundaries_" + digest
  return load_inline(
      name=namespace,
      cpp_sources=_BOUNDARY_CPP.replace("BOUNDARY_NAMESPACE", namespace),
      cuda_sources=_BOUNDARY_CUDA.replace("BOUNDARY_NAMESPACE", namespace),
      extra_cflags=["-O3", "-std=c++20"],
      extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr",
                         "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
      no_implicit_headers=True,
      verbose=False,
  )


def _g_coefs(gate):
  scaled = gate.float() / 0.3
  beta = torch.sigmoid(scaled)
  alpha = torch.sqrt(torch.clamp(torch.sigmoid(-scaled) * (1.0 + beta), min=0.001))
  return alpha.contiguous(), beta.contiguous()


def _boundaries_prepare(weights):
  """Return the boundary entries of the layer's glue state and compile once."""
  state = {
      "c1": _g_coefs(weights["attn_residual_gate"]),
      "c2": _g_coefs(weights["ffn_residual_gate"]),
  }
  for name, weight in (("pre_ffn", "pre_ffn_norm"),
                       ("post_ffn", "post_ffn_norm"),
                       ("next_pre", "next_pre_attn_norm")):
    state[name] = (1.0 + weights[weight].float()).contiguous()
    state[name + "_native"] = state[name].to(torch.bfloat16).contiguous()
  _boundaries_module()
  return state


def _g_bnd(x, stream, c, post, pre, slice_=False, want32=False, early=False,
           packed_pre=None, packed_post=None, variant=None, cluster_size=None):
  """Gate a normalized branch into the residual stream and normalize its output.

    Explicit variants let the layer's dispatch table choose the implementation.
    Omitting variant retains the original entry point's shape and dtype guards.
    """
  rows, width = x.shape
  native_weights = (packed_pre is not None and
                    (post is None or packed_post is not None))
  native = rows <= 16 and x.dtype == torch.bfloat16 and native_weights
  if variant is None:
    if native and width == _BOUNDARY_HIDDEN:
      variant = "attention_cluster" if post is None else "ffn_cluster"
    elif native and post is not None and slice_ and width == _BOUNDARY_SLICE_WIDTH:
      variant = "ffn_sliced"
    else:
      variant = "generic"
  module = _boundaries_module()
  h = _rows_alloc(rows, _BOUNDARY_HIDDEN, torch.bfloat16, stream.device)
  next_stream = torch.empty_like(stream, dtype=torch.float16 if post is None and 33 <= rows <= 128 else torch.float32)
  h32 = torch.empty_like(stream, dtype=torch.float32) if want32 else None
  if variant == "attention_cluster":
    module.attention_cluster(x, stream, packed_pre, c[0], c[1], h, next_stream,
                             h32 if want32 else next_stream, want32)
  elif variant == "ffn_cluster":
    module.ffn_cluster(x, stream, packed_post, packed_pre, c[0], c[1], h, next_stream)
  elif variant == "attention_cluster32":
    module.attention_cluster32(x, stream, pre, c[0], c[1], h, next_stream)
  elif variant == "ffn_cluster32":
    module.ffn_cluster32(x, stream, post, pre, c[0], c[1], h, next_stream)
  elif variant == "ffn_sliced":
    module.ffn_sliced(x, stream, packed_post, packed_pre, c[0], c[1], h, next_stream)
  elif variant == "generic":
    if cluster_size is None:
      cluster_size = 8 if rows <= 1 else 4 if rows <= 16 else 1
    module.boundary(x, stream, next_stream, h, h32 if want32 else next_stream,
                    c[0], c[1], post if post is not None else c[0], pre,
                    _BOUNDARY_POST_EPS, _BOUNDARY_PRE_EPS, post is not None,
                    slice_, want32, early, cluster_size)
  else:
    raise ValueError(f"Unknown boundary variant: {variant}")
  return h, next_stream, h32


"""Decode layer execution and the token-range dispatch table."""

from bisect import bisect_left
from dataclasses import dataclass

from torch import nn
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)

HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
UNPOOL_SLICE = HIDDEN // 8


@dataclass(frozen=True)
class LayerPlan:
  max_tokens: int
  qkv: str
  output: str
  router: str
  pooler: str
  experts: str
  unpooler: str
  boundary: str
  sliced_unpool: bool = False
  fold_expert_norm: bool = False
  priority_router: bool = False
  stacked_router: bool = False
  attention_boundary: str = 'generic'
  ffn_boundary: str = 'generic'


DISPATCH = (
    LayerPlan(1, "gemv_split_k", "sk2_output_8", "cluster8", "gemv_split_k", "w4_fold_norm", "slice_gemv", "native", sliced_unpool=True, fold_expert_norm=True, priority_router=True, attention_boundary='attention_cluster', ffn_boundary='ffn_sliced'),
    LayerPlan(8, "sk2_qkv_8", "sk2_output_8", "cluster8", "cps32", "small_or_ring4", "sk2_slice_8", "native", sliced_unpool=True, attention_boundary='attention_cluster', ffn_boundary='ffn_sliced'),
    LayerPlan(16, "sk2_qkv_16", "sk2_output_16", "cluster6", "dense_cap2", "w4_two_tokens", "dense_cap2", "native", attention_boundary='attention_cluster', ffn_boundary='ffn_cluster'),
    LayerPlan(32, "fixed_order_qkv", "sk2_output_32", "cluster6", "sk2_pooler_32", "w4_two_tokens", "sk2_unpooler_32", "fused", attention_boundary='attention_cluster32', ffn_boundary='ffn_cluster32'),
    LayerPlan(64, "fixed_order_qkv", "output_128", "splitk", "split_k_pooler", "fused_moe", "split_k_unpooler", "fused"),
    LayerPlan(128, "fixed_order_qkv", "output_128", "splitk", "split_k_pooler", "fused_moe", "split_k_unpooler", "fused"),
    LayerPlan(160, "cublaslt_qkv", "output_256", "splitk", "split_k_pooler", "fused_moe", "split_k_unpooler", "fused"),
    LayerPlan(256, "cublaslt_qkv", "dense256_o", "splitk_early", "stacked_pooler", "fused_moe", "cublaslt_unpooler", "reference", stacked_router=True),
)
_TOKEN_LIMITS = tuple(row.max_tokens for row in DISPATCH)

def layer_plan(tokens):
  return DISPATCH[min(bisect_left(_TOKEN_LIMITS, tokens), len(DISPATCH) - 1)]


def _parameter(weight):
  return nn.Parameter(weight.contiguous(), requires_grad=False)


def _norm(norm_type, weight, width, eps, **kwargs):
  norm = norm_type(width, eps=eps, has_weight=weight is not None,
                   zero_centered_gamma=True, **kwargs)
  if weight is not None:
    norm.weight = _parameter(weight)
    norm.precompute_effective_weight()
  return norm


def _residual(weight):
  gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
  gate.gate = _parameter(weight)
  gate.precompute_coefficients()
  return gate


def _layer_weights(weights):
  pre_ffn = _norm(MuseSpark1xRMSNorm, weights['pre_ffn_norm'], HIDDEN, RMS_EPS)
  next_pre = _norm(MuseSpark1xRMSNorm, weights['next_pre_attn_norm'], HIDDEN, RMS_EPS)
  post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS,
                    is_post_norm=True, post_norm_gain_center_type='one', residual_id=1)
  post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights['post_ffn_norm'],
                   HIDDEN, POST_NORM_EPS, is_post_norm=True,
                   post_norm_gain_center_type='one', residual_id=2)
  pre_expert = _norm(MuseSpark1xRMSNorm, weights['pre_expert_norm'], D_EXPERT, RMS_EPS)
  return dict(
      dense={name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')},
      router=weights['router'].contiguous(),
      reference_routing=FusedMuseSparkRouting(
          expert_bias=weights['router_bias'].float().contiguous(), route_scale=1.0,
          router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15),
      attn_boundary=FusedPostNormResidualPreNorm(post_attn, _residual(weights['attn_residual_gate']), pre_ffn),
      ffn_boundary=FusedPostNormResidualPreNorm(post_ffn, _residual(weights['ffn_residual_gate']), next_pre),
      pre_expert_norm=pre_expert,
      side_stream=torch.cuda.Stream(weights['router_bias'].device),
  )


def prepare(weights):
  prepare_attention()
  state = _layer_weights(weights)
  state['stream'] = _stream_prepare_layer(weights)
  state['routing'] = _routing_prepare(weights)
  state['projections'] = _proj_prepare({name: weights[name] for name in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router')})
  state['projections']['routing'] = state['routing']
  glue = _boundaries_prepare(weights)
  glue['pre_exp'] = (1.0 + weights['pre_expert_norm'].float()).contiguous()
  glue['bias'] = weights['router_bias'].float().contiguous()
  glue['wcat'] = _st_wcat(weights)
  glue['st_lt'] = _st_lt_make(glue['wcat'])
  glue['st_kj'] = _kjst_make(glue['wcat'], glue['st_lt'])
  state['glue'] = glue
  state['side_first'] = torch.cuda.Stream(weights['router_bias'].device, priority=-8)
  _g()
  small = state['stream']['small']
  if small is not None and small['sc5']:
    _ring4_module()
  return state


_NO_ROUTE_FLAGS = {}


def _route_flags(state, device):
  """the experts' control tensor, where the route kernel publishes each call's ids (empty: no early reads)"""
  small = (state.get('stream') or {}).get('small')
  if small is not None and small.get('gctl') is not None and small['gctl'].numel() >= 104:
    return small['gctl']
  if device not in _NO_ROUTE_FLAGS:
    _NO_ROUTE_FLAGS[device] = torch.zeros(0, dtype=torch.int32, device=device)
  return _NO_ROUTE_FLAGS[device]


def _route_scratch(tokens, device):
  return (
      torch.empty((tokens, TOP_K), dtype=torch.float32, device=device),
      torch.empty((tokens, TOP_K), dtype=torch.int32, device=device),
      torch.empty((tokens, TOP_K), dtype=torch.int32, device=device),
      torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=device),
  )


def _qkv_window_prefetch(data):
  """Batch-1 sliding attention: the qkv GEMM prefetches the window's K and V lines into L2 (extra CTAs at the end of its
    grid). Returns whether the job is set; the caller clears it after the qkv launch."""
  cfg = data['config']
  if cfg['batch'] != 1 or not cfg['window'] or cfg['q_len'] not in (1, 8) or _route(cfg, data) not in (_SD.step, _SV.step):
    return False
  _projection_module().set_window_prefetch(data['seq_lens'], data['page_table'], data['k_cache'], data['v_cache'])
  return True


def _attention(data, state):
  cfg, dense = data['config'], state['dense']
  fetch = _qkv_window_prefetch(data)
  try:
    qkv = _g_proj(data['attn_input'], state, 'qkv_gate', dense['qkv_gate'].shape[0])
  finally:
    if fetch:
      _projection_module().clear_window_prefetch()
  attention_data = dict(data, qkv=qkv.view(cfg['batch'], cfg['q_len'], -1))
  output = attn_kernel_fn(attention_data).view(cfg['tokens'], cfg['num_q_heads'] * cfg['head_dim'])
  global _O_EDGE_SLIDING
  _O_EDGE_SLIDING = bool(cfg['window'])
  try:
    return _g_proj(output, state, 'o', dense['o'].shape[0])
  finally:
    _O_EDGE_SLIDING = None


def _record_on_main(main, *tensors):
  if not torch.cuda.is_current_stream_capturing():
    for tensor in tensors:
      tensor.record_stream(main)


def _layer_kernel_fn(data, state):
  """Reference boundary path for token counts above the fused range."""
  tokens = data['config']['tokens']
  plan = layer_plan(tokens)
  dense = state['dense']
  attention_output = _attention(data, state)
  hidden, stream, _ = state['attn_boundary'](
      data['stream'], attention_output, branch_dtype=torch.bfloat16, router_dtype=None)
  glue = state['glue']
  if plan.stacked_router and glue.get('wcat') is not None:
    weights, ids, local_ids, normalized = _route_scratch(tokens, hidden.device)
    expert_output = _st_route_experts(tokens, state, glue, hidden, data,
                                       weights, ids, local_ids, normalized)
  else:
    main, side = torch.cuda.current_stream(), state['side_stream']
    side.wait_stream(main)
    pooled = _g_proj(hidden, state, 'pooler', dense['pooler'].shape[0])
    with torch.cuda.stream(side):
      logits = _g_router(hidden, None, state, tokens)
      weights, ids = state['reference_routing'](None, logits, TOP_K, True)
    main.wait_stream(side)
    _record_on_main(main, weights, ids)
    local_ids = LOCAL_IDS(ids, data['local_start'])
    normalized = RMS(pooled, state['pre_expert_norm']._get_effective_weight(), RMS_EPS)
    expert_output = _experts(normalized, weights, local_ids, state)
  ffn_output = _g_proj(expert_output, state, 'unpooler', dense['unpooler'].shape[0])
  output, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
  return output, stream, ids


def kernel_fn(data, state):
  tokens = data['config']['tokens']
  plan = layer_plan(tokens)
  if plan.boundary == 'reference':
    return _layer_kernel_fn(data, state)
  glue, device = state['glue'], data['attn_input'].device
  attention_output = _attention(data, state)
  hidden, stream, hidden32 = _g_bnd(
      attention_output, data['stream'], glue['c1'], None, glue['pre_ffn'],
      early=True, packed_pre=glue['pre_ffn_native'], variant=plan.attention_boundary,
      cluster_size=1)
  weights, ids, local_ids, normalized = _route_scratch(tokens, device)
  main = torch.cuda.current_stream()
  side = state['side_first'] if plan.priority_router else state['side_stream']
  side.wait_stream(main)
  with torch.cuda.stream(side):
    router = 'cluster8s' if tokens == 1 and plan.router == 'cluster8' and data['config']['window'] else plan.router
    logits, splits, split_stride = _router_split_logits(hidden, state['routing'], router, plan.max_tokens)
    _g().routing(logits, glue['bias'], hidden, glue['pre_exp'], RMS_EPS,
                 data['local_start'], weights, ids, local_ids, normalized, RouteMode.ROUTE, splits, split_stride,
                 _route_flags(state, device))
  pooled = _g_proj(hidden, state, 'pooler', state['dense']['pooler'].shape[0])
  main.wait_stream(side)
  _record_on_main(main, logits, weights, ids, local_ids)
  small = state['stream']['small'] if plan.fold_expert_norm else None
  cg1 = state['projections'].get('ext_cg1') if small is not None and tokens == 1 and plan.sliced_unpool else None
  packed = cg1.get('packed') if cg1 is not None else None
  if packed is not None and _projection_backend('unpooler', 1) == 'ext_cg1':
    _stream__bind_context(pooled)
    y, lid, scores, unused = _stream_experts_split(pooled, weights, local_ids, small, glue['pre_exp'])
    ffn_output = torch.empty((1, UNPOOL_SLICE), dtype=torch.bfloat16, device=device)
    cg1['ext'].cg_comb(packed['L'], packed['C'], packed['tab'], packed['pmax'], packed['base4'], y, small['ready_ss'],
                          small['gctl'], scores, lid, small['a2'], ffn_output)
    output, stream, _ = _g_bnd(
        ffn_output, stream, glue['c2'], glue['post_ffn'], glue['next_pre'],
        slice_=plan.sliced_unpool, packed_pre=glue['next_pre_native'],
        packed_post=glue['post_ffn_native'], variant=plan.ffn_boundary, cluster_size=1)
    return output, stream, ids
  if small is not None:
    _stream__bind_context(pooled)
    expert_output = _stream_experts(pooled, weights, local_ids, small, glue['pre_exp'])
  else:
    _g().xnorm(pooled, glue['pre_exp'], RMS_EPS, normalized)
    expert_output = _experts(normalized, weights, local_ids, state)
  width = UNPOOL_SLICE if plan.sliced_unpool else HIDDEN
  ffn_output = _g_proj(expert_output, state, 'unpooler', width)
  output, stream, _ = _g_bnd(
      ffn_output, stream, glue['c2'], glue['post_ffn'], glue['next_pre'],
      slice_=plan.sliced_unpool, packed_pre=glue['next_pre_native'],
      packed_post=glue['post_ffn_native'], variant=plan.ffn_boundary, cluster_size=1)
  return output, stream, ids


# Portions Copyright 2026 team keell0renz (Bohdan Agarkov), Apache-2.0.
# Modifications: preserve the layer's stage API and select the row implementation by token count.
from triton.experimental import gluon as _rowx
from triton.experimental.gluon import language as _rowl
from triton.language.extra.cuda import gdc_wait as _row_wait, gdc_launch_dependents as _row_launch

@_rowx.jit
def _row_boundary_native(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream,
                        H: _rowl.constexpr, F: _rowl.constexpr, POST: _rowl.constexpr, V: _rowl.constexpr, NW: _rowl.constexpr, ROUND: _rowl.constexpr,
                        HALF: _rowl.constexpr):
  _row_wait()
  _row_launch()
  row = _rowl.program_id(0)
  c = _rowl.arange(0, H, layout=_rowl.BlockedLayout([V], [32], [NW], [0]))
  b = _rowl.load(Branch + row * F + c, c < F, 0).to(_rowl.float32)
  if POST:
    w = _rowl.load(PostW + c).to(_rowl.float32)
    b = b * w
    if ROUND:
      b = b.to(_rowl.bfloat16).to(_rowl.float32)
  r = _rowl.rsqrt(_rowl.sum(b * b, 0) / H + 1.e-8)
  b = b * r
  if ROUND:
    b = b.to(_rowl.bfloat16).to(_rowl.float32)
  a = _rowl.load(Alpha + c)
  beta = _rowl.load(Beta + c)
  s = _rowl.load(Stream + row * H + c).to(_rowl.float32)
  ns = a * s + beta * b
  if HALF:
    _rowl.store(NewStream + row * H + c, ns.to(_rowl.float16))
  else:
    _rowl.store(NewStream + row * H + c, ns)
  r = _rowl.rsqrt(_rowl.sum(ns * ns, 0) / H + 1.e-5)
  w = _rowl.load(PreW + c).to(_rowl.float32)
  h = ns * r * w
  _rowl.store(Out + row * H + c, h)


_ROW_PUBLIC_ROUND = False
_RESIDUAL_FP16_ROWS = True
_ROW_PRE_MIN = 256
_ROW_POST_MIN = 256

def _row_apply(x, stream, c, post, pre, rounded):
  t = stream.shape[0]
  out = torch.empty((t, HIDDEN), dtype=torch.bfloat16, device=stream.device)
  half = _RESIDUAL_FP16_ROWS and post is None
  sout = torch.empty(stream.shape, dtype=torch.float16 if half else torch.float32, device=stream.device)
  nw = 16 if t > 192 else 32
  _row_boundary_native[(t,)](x, stream, post if post is not None else pre, pre, c[0], c[1], out, sout,
      HIDDEN, x.shape[1], post is not None, 4, nw, rounded, half, num_warps=nw, launch_pdl=True)
  return out, sout, None

_row_parent_prepare = prepare
def prepare(weights):
  st = _row_parent_prepare(weights)
  st['row_weights'] = {}
  for name in ['pre_ffn', 'post_ffn', 'next_pre']:
    original = st['glue'][name]
    st['row_weights'][original.data_ptr()] = original.to(torch.bfloat16).contiguous()
  for key, post in [('attn_boundary', False), ('ffn_boundary', True)]:
    st[key] = _RowBoundary(st[key], st, post)
  return st

_ROW_WEIGHT_MAP = {}
class _RowBoundary:
  def __init__(self, parent, state, post):
    self.parent, self.state, self.post = parent, state, post
    _ROW_WEIGHT_MAP.update(state['row_weights'])
  def __call__(self, stream, branch, branch_dtype=torch.bfloat16, router_dtype=None):
    minimum = _ROW_POST_MIN if self.post else _ROW_PRE_MIN
    if stream.shape[0] >= max(129, minimum) and branch.shape[1] == HIDDEN and router_dtype is None:
      g = self.state['glue']
      pre = g['next_pre' if self.post else 'pre_ffn']
      post = g['post_ffn'] if self.post else None
      return _row_apply(branch, stream, g['c2' if self.post else 'c1'],
          _ROW_WEIGHT_MAP[post.data_ptr()] if post is not None else None,
          _ROW_WEIGHT_MAP[pre.data_ptr()], True)
    if stream.dtype != torch.float32:
      stream = stream.float()
    return self.parent(stream, branch, branch_dtype=branch_dtype, router_dtype=router_dtype)

_row_parent_boundary = _g_bnd
def _g_bnd(x, stream, c, post, pre, slice_=False, want32=False, early=False, **kw):
  minimum = _ROW_POST_MIN if post is not None else _ROW_PRE_MIN
  if stream.shape[0] >= minimum and x.shape[1] == HIDDEN and not slice_ and not want32:
    if _ROW_PUBLIC_ROUND:
      pre = _ROW_WEIGHT_MAP[pre.data_ptr()]
      post = _ROW_WEIGHT_MAP[post.data_ptr()] if post is not None else None
    return _row_apply(x, stream, c, post, pre, _ROW_PUBLIC_ROUND)
  return _row_parent_boundary(x, stream, c, post, pre, slice_, want32, early, **kw)


_POOL_SLIDING = [False]
_pool_cp_parent_kernel_fn = kernel_fn
def kernel_fn(data, state):
  _POOL_SLIDING[0] = bool(data['config'].get('window'))
  try:
    return _pool_cp_parent_kernel_fn(data, state)
  finally:
    _POOL_SLIDING[0] = False
