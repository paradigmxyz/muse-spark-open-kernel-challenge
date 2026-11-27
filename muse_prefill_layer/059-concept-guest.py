# okc: problem=muse_prefill_layer



# ---------------------------------------------------------------------------------------------------------------------
# This file also contains 24 FlashAttention-3 Hopper source files (flash-attention's hopper/ directory as pinned by sgl-attn
# f89bc23) and fx_host.cu, prefill-B's host glue derived from its flash_api.cpp, carried by prefill-B's FX_ / FXS_ and used
# by the FX_, FXS_, CNG, CNGS and FL_ builds; BSD 3-Clause License,
# Copyright (c) 2022-2024 the flash-attention contributors (Tri Dao, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar,
# Pradeep Ramani); the license text and every file's copyright line are the _LICENSE_FA3 constant in component FX_.
# Changes made to them: prefill-B's (see components FX_ / FXS_); prefill-C (T-1209, Oct 29 2026) stores them as plain text
# (FX__FILES) instead of a packed string, with comments and indentation stripped as slim.py does, and FXS_'s versions of 8
# files as text replacements on FX_'s (FXS__PATCH); the asserted header / host edits of CNGS_headers and _cngn_sources fall
# back to their anchors in that stripped form (_fx_s1).
# ---------------------------------------------------------------------------------------------------------------------



















# ---------------------------------------------------------------------------------------------------------------------
# This file also contains the cuBLASLt plan extension of https://github.com/NathenFernandes/muse-bf16-proj, commit 86aff75e6aca
# (branch 'solution'), file submission.py (sha256 111630ff363e...), its tt_lt__LT_CPP: the PLT_CPP string constant of component
# PLT_. Copyright (c) 2026 Nathen Fernandes, MIT License; the license text is the _LICENSE_NATHEN constant in component PLT_.
# Changes Concept (T-1209, Oct 28-29 2026) made to it:
#   - epilogue bit 2 selects an FP32 C / D matrix (descriptor and algo types), bit 1 the bias epilogue (was: any nonzero)
#   - built by this file's _bg_load as extension okc_pf_plt_v1; its Plan / Context classes are used by PLT_prepare / PLT_run with
#     fixed plan configurations (PLT_PINS) found by Concept's search (ops/clean-max/prefill-C/lts/a_pflts.py)
# Everything outside that string and the license constant is Concept's own code (or the vjeux parts marked above).
# ---------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------
# This file contains parts of muse_prefill_layer.py from https://github.com/vjeux/okc-2026, commit f35a41e
# (sha256 9a12398e9db70abb...), by vjeux, licensed under the Apache License, Version 2.0,
# http://www.apache.org/licenses/LICENSE-2.0. They are the sections between BEGIN / END vjeux okc-2026 markers below; the
# license text itself is the constant _LICENSE_VJEUX right after this block.
# Changes Concept (T-1209, Oct 28 2026) made to them:
#   - (prefill-C, MoE section) only the parts the MoE path needs are kept: from _CUDA_SRC the includes, DEVI, pdl_enter and the first namespace okc_moe block minus moe_gemm_kernel, moe_gemm_persistent, moe_plan_kernel, moe_route_kernel, moe_combine_kernel, consumer_tile (kernels this file doesn't launch); from GLUE okc_launch, MOE_PADFILL, make_args, k_moe_gather_plan, k_moe_fused and k_moe_init; from CPP the includes, cur(), the three k_moe_* declarations and the moe_gather_plan / moe_init / moe_fused wrappers; from the Python layer the triton imports, 22 constants and _fast_scales_ok, _codes, _CODE_POS, _repack, _max_tiles, _moe_forward and the Triton _combine_kernel
#   - (prefill-C) silu_fast computes x / (1 + __expf(-x)) in FP32 instead of 0.5 x (1 + tanh.approx(x / 2)) (tanh.approx.f32 has ~2^-11 relative error; stock's silu_and_mul is an FP32 sigmoid)
#   - (prefill-C) route_rows_kernel / k_route_rows / route_rows added: the local-row half of moe_route_kernel (block-local counters, one global atomic per expert and block), reading this file's routing ids instead of computing them from router logits
#   - (prefill-C) k_moe_init sets the shared-memory attribute of the two fused-kernel instantiations only
#   - (prefill-C) _moe_forward keeps the fused mode with the gather+plan launch only (the source's setting at every size; the other branches raise)
#   - (prefill-C) every public Python name in the MoE section prefixed VJM_ (65 NAME tokens; strings, comments and attributes untouched)
#   - (prefill-C) built as its own extension (pfc_vjm_<hash>) with the source's nvcc flags (-O3, sm_90a, -std=c++20, --use_fast_math) and the fast block-scale decode, used only when the source's _fast_scales_ok holds for the weights (as the source builds it)
#   - (prefill-C) used for the prefill-lane token range (PF_SWITCH <= T <= cap) on this file's pooler output, fed from this file's router and routing; its own router, routing, boundary, pooler and unpooler code is not used
#   - (prefill-C, Oct 29) MOE_GATHER_MINB 1 -> 8 (moe_gather_kernel's __launch_bounds__ minimum blocks per SM; the kernel's code and
#     arithmetic are unchanged)
#   - (prefill-C, Oct 29) the Triton _combine_kernel is kept as a fallback only; this file's VJC_ (Concept code) runs the combine
#   - (prefill-OT, Oct 31) RTA_: at T >= 1025 the router GEMM's hi | lo output goes straight into a copy of SGLang's MuseSpark routing kernel (routing.cuh, Apache-2.0; sigmoid, top-8) whose row load adds the two halves (the fp32 add torch ran as its own kernel) and which ends with route_rows' block step (VJM's counters zeroed at the start of the side stream's work); RTA_prepare keeps it only if its ids and weights equal state['routing']'s bitwise and its route step matches a recount
#   - (prefill-MX, Oct 31) consumer_item takes each lane's scale pair once per k-block (pair t of the k-block's 8 scale bytes) and moe_gather_kernel writes each row's 64-element groups in a K-permuted order, both for the K-permuted banks this file's VJM_prepare builds (header note prefill-MX VKPS)
#   - (prefill-MX, Oct 31) convert8 extracts its four registers with this file's dq4x shifts from code words VJM_prepare recodes to that layout (header note prefill-MX VDQX)
# Everything outside those sections is Concept's own code (see the change lines below the okc marker).
# ---------------------------------------------------------------------------------------------------------------------
# License of the public code used in this file, as shipped by https://github.com/vjeux/okc-2026 (Apache-2.0); license file sha256 c71d239df91726fc...
_LICENSE_VJEUX = r"""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""









































import threading as _threading
from torch.utils.cpp_extension import load_inline as _load_inline_sync

import os as _pfc_sym_os, tempfile as _pfc_sym_tmp
_PFC_SYM_MAP = _pfc_sym_os.path.join(_pfc_sym_tmp.gettempdir(), "pfc_sym_v1.map")
_pfc_sym_part = "%s.%d" % (_PFC_SYM_MAP, _pfc_sym_os.getpid())
with open(_pfc_sym_part, "w") as _pfc_sym_f:
    _pfc_sym_f.write("{ global: PyInit_*; local: *; };\n")
_pfc_sym_os.replace(_pfc_sym_part, _PFC_SYM_MAP)
_pfc_sym_load_inline = _load_inline_sync


def _load_inline_sync(**kw):
    """prefill-C SYM: every extension exports only its module init, so each binds its own C++ symbols and no other library can bind
    them (FX_ and FXS_ define fx_dense_fwd / prepare_varlen_num_blocks / run_flash_fwd<...> under identical names)."""
    kw["name"] = kw["name"] + "_sv1"
    kw["extra_ldflags"] = list(kw.get("extra_ldflags") or []) + ["-Wl,--version-script=" + _PFC_SYM_MAP]
    return _pfc_sym_load_inline(**kw)


class _Lazy:
    """Builds a load_inline extension on a background thread; attribute access waits for it.
    Lets the component extensions compile concurrently."""

    def __init__(self, kw):
        self._r, self._e = None, None
        self._t = _threading.Thread(target=self._run, args=(kw,), daemon=True)
        self._t.start()

    def _run(self, kw):
        try:
            self._r = _load_inline_sync(**kw)
        except BaseException as e:
            self._e = e

    def __getattr__(self, name):
        self._t.join()
        if self._e is not None:
            raise self._e
        return getattr(self._r, name)


def _bg_load(**kw):
    return _Lazy(kw)


"""Dense projections: split-K swap-AB streaming kernels for small m (mma.sync, or TMA + wgmma), cuBLAS elsewhere.

Two variants of the kernel: split-K partials reduced through a global workspace by the last CTA (g), or
through distributed shared memory inside a thread-block cluster (c); each shape uses the faster.

Weights (rows) are the MMA's M side, tokens the N side (8 per n-tile). Each warp streams 16 weight
rows x a K slice through its own cp.async ring in shared memory (2 KB per stage, swizzled so the
fragment reads are conflict-free); the K order inside each 32-wide step is permuted the same way for
weights and activations, so fragments are plain 16-byte reads. The CTA's activation slice is staged
in shared memory while the first weight stages are in flight. Split-K partials are reduced with
fp32 red.add into a workspace; the last warp to finish a row tile (per-tile counter) writes the
output and re-zeroes its workspace and counter, so each call is one self-contained kernel.
The router runs as BF16 hi + lo halves of its FP32 weights (concatenated along K) with FP32
accumulation.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

P_CUDA_G = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ int swz(int c, int r) { return c ^ ((r & 1) << 2) ^ ((r >> 1) & 3); }



template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool OUTF32>
__global__ void __launch_bounds__(WARPS * 32)
skinny_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
float* __restrict__ ws, int* __restrict__ cnt, int N, int KA, int KX, int m, int Ks, int RPW) {
constexpr int TOK = NJ * 8;
constexpr int ROWS = 16 * WARPS * RT;
constexpr int WB = ROWS * KQ * 2;
constexpr int XST = KQ + 32;
constexpr int XB = TOK * XST * 2;
constexpr int SB = WB + XB;
constexpr int CPR = KQ / 8;
constexpr int NTH = WARPS * 32;
extern __shared__ __align__(128) uint8_t smem[];
__shared__ int last_flag;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
const int s = blockIdx.x, S = gridDim.x;
const int k0 = s * Ks;
const int row_base = blockIdx.y * ROWS;
const int kiters = Ks / KQ;
const int kx0 = k0 % KX;

auto issue = [&](int it) {
if (it < kiters) {
uint8_t* st = smem + (it % STAGES) * SB;
const int kk = k0 + it * KQ;
#pragma unroll
for (int i = threadIdx.x; i < ROWS * CPR; i += NTH) {
int r = i / CPR, c = i % CPR;
cp_async16(st + r * (KQ * 2) + swz(c, r) * 16, W + (size_t)(row_base + r) * KA + kk + c * 8);
}
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + WB);
const int kxx = kx0 + it * KQ;
for (int i = threadIdx.x; i < TOK * CPR; i += NTH) {
int r = i / CPR, c = i % CPR;
uint32_t d = (uint32_t)__cvta_generic_to_shared(xs + r * XST + c * 8);
int ok = r < m;
const __nv_bfloat16* src = x + (size_t)(ok ? r : 0) * KX + kxx + c * 8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
}
}
cp_commit();
};
#pragma unroll
for (int i = 0; i < STAGES - 1; i++) issue(i);

float acc[RT][NJ][4];
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int j = 0; j < NJ; j++) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
for (int it = 0; it < kiters; it++) {
cp_wait<STAGES - 2>();
__syncthreads();
issue(it + STAGES - 1);
const uint8_t* st = smem + (it % STAGES) * SB;
const uint8_t* wt = st + warp * 16 * RT * (KQ * 2);
const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + WB);
#pragma unroll
for (int h = 0; h < KQ / 32; h++) {
int po = swz(4 * h + t, g) * 16;
uint4 b[NJ];
#pragma unroll
for (int j = 0; j < NJ; j++) b[j] = *reinterpret_cast<const uint4*>(xs + (j * 8 + g) * XST + 32 * h + 8 * t);
#pragma unroll
for (int q = 0; q < RT; q++) {
uint4 ag = *reinterpret_cast<const uint4*>(wt + (q * 16 + g) * (KQ * 2) + po);
uint4 a8 = *reinterpret_cast<const uint4*>(wt + (q * 16 + g + 8) * (KQ * 2) + po);
#pragma unroll
for (int j = 0; j < NJ; j++) {
mma16816(acc[q][j], ag.x, a8.x, ag.y, a8.y, b[j].x, b[j].y);
mma16816(acc[q][j], ag.z, a8.z, ag.w, a8.w, b[j].z, b[j].w);
}
}
}
}
cp_wait<0>();
if (S == 1) {
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int j = 0; j < NJ; j++)
#pragma unroll
for (int i = 0; i < 4; i++) {
int tok = j * 8 + 2 * t + (i & 1);
int row = row_base + (warp * RT + q) * 16 + g + 8 * (i >> 1);
if (tok < m) {
if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = acc[q][j][i];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(acc[q][j][i]);
}
}
return;
}
float* wss = ws + (size_t)s * N * TOK;
#pragma unroll
for (int q = 0; q < RT; q++) {
const int row0 = row_base + (warp * RT + q) * 16 + g;
#pragma unroll
for (int j = 0; j < NJ; j++) {
*reinterpret_cast<float2*>(wss + (size_t)row0 * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][0], acc[q][j][1]);
*reinterpret_cast<float2*>(wss + (size_t)(row0 + 8) * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][2], acc[q][j][3]);
}
}
__threadfence();
__syncthreads();
if (threadIdx.x == 0) last_flag = atomicAdd(cnt + blockIdx.y, 1) == S - 1;
__syncthreads();
if (!last_flag) return;
__threadfence();
constexpr int G4 = ROWS * TOK / 4;
constexpr int PER = (G4 + NTH - 1) / NTH;
float4 a[PER];
#pragma unroll
for (int p = 0; p < PER; p++) a[p] = make_float4(0.f, 0.f, 0.f, 0.f);
for (int s0 = 0; s0 < S; s0 += 4) {
float4 v[4][PER];
#pragma unroll
for (int u = 0; u < 4; u++)
#pragma unroll
for (int p = 0; p < PER; p++) {
int q = threadIdx.x + NTH * p;
v[u][p] = (s0 + u < S && q < G4)
? __ldcg(reinterpret_cast<const float4*>(ws + (size_t)(s0 + u) * N * TOK + (size_t)row_base * TOK + q * 4))
: make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int u = 0; u < 4; u++)
#pragma unroll
for (int p = 0; p < PER; p++) {
a[p].x += v[u][p].x; a[p].y += v[u][p].y; a[p].z += v[u][p].z; a[p].w += v[u][p].w;
}
}
#pragma unroll
for (int p = 0; p < PER; p++) {
int q = threadIdx.x + NTH * p;
if (q >= G4) continue;
int r = (q * 4) / TOK, tl = (q * 4) % TOK;
int row = row_base + r;
float av[4] = {a[p].x, a[p].y, a[p].z, a[p].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
int tok = tl + e;
if (tok < m) {
if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = av[e];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(av[e]);
}
}
}
if (threadIdx.x == 0) cnt[blockIdx.y] = 0;
}


__global__ void readbw_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
unsigned acc = 0;
for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
acc ^= v.x ^ v.y ^ v.z ^ v.w;
}
if (acc == 0x12345678u) sink[0] = acc;
}
void readbw(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads) {
readbw_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(buf.data_ptr()), buf.numel() * buf.element_size() / 16, (unsigned*)sink.data_ptr());
}

template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool F32>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
int N, int KA, int KX, int m, int S, int RPW) {
int Ks = KA / S;
int R = N / 16;
int Y = R / (WARPS * RT);
size_t smem = (size_t)STAGES * (16 * WARPS * RT * KQ * 2 + NJ * 8 * (KQ + 32) * 2);
auto kern = skinny_kernel<NJ, WARPS, STAGES, KQ, RT, F32>;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024); attr = true; }
kern<<<dim3(S, Y), WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), N, KA, KX, m, Ks, RPW);
}

void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt,
int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps,
int64_t stages, int64_t kq) {
bool f32 = out.scalar_type() == at::kFloat;
#define L(NJ_, W_, ST_, KQ_, RT_) \
  if (nj == NJ_ && warps == W_ && stages == ST_ && kq == KQ_ && RPW == RT_) { \
    if (f32) launch<NJ_, W_, ST_, KQ_, RT_, true>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    else launch<NJ_, W_, ST_, KQ_, RT_, false>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    return; }
L(1, 4, 4, 128, 1) L(1, 4, 3, 128, 1) L(2, 4, 3, 128, 2) L(4, 4, 4, 128, 1)
TORCH_CHECK(false, "bad config");
}
"""

P_CUDA_C = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ int swz(int c, int r) { return c ^ ((r & 1) << 2) ^ ((r >> 1) & 3); }



template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool OUTF32>
__global__ void __launch_bounds__(WARPS * 32)
skinny_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
float* __restrict__ ws, int* __restrict__ cnt, int N, int KA, int KX, int m, int Ks, int RPW) {
constexpr int TOK = NJ * 8;
constexpr int ROWS = 16 * WARPS * RT;
constexpr int WB = ROWS * KQ * 2;
constexpr int XST = KQ + 32;
constexpr int XB = TOK * XST * 2;
constexpr int SB = WB + XB;
constexpr int CPR = KQ / 8;
constexpr int NTH = WARPS * 32;
extern __shared__ __align__(128) uint8_t smem[];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
const int s = blockIdx.x, S = gridDim.x;
const int k0 = s * Ks;
const int row_base = blockIdx.y * ROWS;
const int kiters = Ks / KQ;
const int kx0 = k0 % KX;

auto issue = [&](int it) {
if (it < kiters) {
uint8_t* st = smem + (it % STAGES) * SB;
const int kk = k0 + it * KQ;
#pragma unroll
for (int i = threadIdx.x; i < ROWS * CPR; i += NTH) {
int r = i / CPR, c = i % CPR;
cp_async16(st + r * (KQ * 2) + swz(c, r) * 16, W + (size_t)(row_base + r) * KA + kk + c * 8);
}
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + WB);
const int kxx = kx0 + it * KQ;
for (int i = threadIdx.x; i < TOK * CPR; i += NTH) {
int r = i / CPR, c = i % CPR;
uint32_t d = (uint32_t)__cvta_generic_to_shared(xs + r * XST + c * 8);
int ok = r < m;
const __nv_bfloat16* src = x + (size_t)(ok ? r : 0) * KX + kxx + c * 8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
}
}
cp_commit();
};
#pragma unroll
for (int i = 0; i < STAGES - 1; i++) issue(i);

float acc[RT][NJ][4];
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int j = 0; j < NJ; j++) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
for (int it = 0; it < kiters; it++) {
cp_wait<STAGES - 2>();
__syncthreads();
issue(it + STAGES - 1);
const uint8_t* st = smem + (it % STAGES) * SB;
const uint8_t* wt = st + warp * 16 * RT * (KQ * 2);
const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + WB);
#pragma unroll
for (int h = 0; h < KQ / 32; h++) {
int po = swz(4 * h + t, g) * 16;
uint4 b[NJ];
#pragma unroll
for (int j = 0; j < NJ; j++) b[j] = *reinterpret_cast<const uint4*>(xs + (j * 8 + g) * XST + 32 * h + 8 * t);
#pragma unroll
for (int q = 0; q < RT; q++) {
uint4 ag = *reinterpret_cast<const uint4*>(wt + (q * 16 + g) * (KQ * 2) + po);
uint4 a8 = *reinterpret_cast<const uint4*>(wt + (q * 16 + g + 8) * (KQ * 2) + po);
#pragma unroll
for (int j = 0; j < NJ; j++) {
mma16816(acc[q][j], ag.x, a8.x, ag.y, a8.y, b[j].x, b[j].y);
mma16816(acc[q][j], ag.z, a8.z, ag.w, a8.w, b[j].z, b[j].w);
}
}
}
}
cp_wait<0>();
if (S == 1) {
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int j = 0; j < NJ; j++)
#pragma unroll
for (int i = 0; i < 4; i++) {
int tok = j * 8 + 2 * t + (i & 1);
int row = row_base + (warp * RT + q) * 16 + g + 8 * (i >> 1);
if (tok < m) {
if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = acc[q][j][i];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(acc[q][j][i]);
}
}
return;
}

__syncthreads();
float* P = reinterpret_cast<float*>(smem);
#pragma unroll
for (int q = 0; q < RT; q++) {
const int lr = (warp * RT + q) * 16 + g;
#pragma unroll
for (int j = 0; j < NJ; j++) {
*reinterpret_cast<float2*>(P + lr * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][0], acc[q][j][1]);
*reinterpret_cast<float2*>(P + (lr + 8) * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][2], acc[q][j][3]);
}
}
cg::cluster_group cluster = cg::this_cluster();
cluster.sync();
constexpr int E4 = ROWS * TOK / 4;
const int per = E4 / S;
const int q0 = s * per;
for (int q = q0 + threadIdx.x; q < q0 + per; q += NTH) {
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int rk = 0; rk < S; rk++) {
const float4* rp = reinterpret_cast<const float4*>(cluster.map_shared_rank(P, rk));
float4 v = rp[q];
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
int r = (q * 4) / TOK, tl = (q * 4) % TOK;
int row = row_base + r;
float av[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
int tok = tl + e;
if (tok < m) {
if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = av[e];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(av[e]);
}
}
}
cluster.sync();
}


__global__ void readbw_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
unsigned acc = 0;
for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
acc ^= v.x ^ v.y ^ v.z ^ v.w;
}
if (acc == 0x12345678u) sink[0] = acc;
}
void readbw(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads) {
readbw_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(buf.data_ptr()), buf.numel() * buf.element_size() / 16, (unsigned*)sink.data_ptr());
}

template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool F32>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
int N, int KA, int KX, int m, int S, int RPW) {
int Ks = KA / S;
int R = N / 16;
int Y = R / (WARPS * RT);
size_t smem = (size_t)STAGES * (16 * WARPS * RT * KQ * 2 + NJ * 8 * (KQ + 32) * 2);
auto kern = skinny_kernel<NJ, WARPS, STAGES, KQ, RT, F32>;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
attr = true;
}
TORCH_CHECK(((16 * WARPS * RT * NJ * 8 / 4) % S) == 0, "tile not divisible by S");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(S, Y);
cfg.blockDim = dim3(WARPS * 32);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaError_t e = cudaLaunchKernelEx(&cfg, kern,
reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), N, KA, KX, m, Ks, RPW);
TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt,
int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps,
int64_t stages, int64_t kq) {
bool f32 = out.scalar_type() == at::kFloat;
#define L(NJ_, W_, ST_, KQ_, RT_) \
  if (nj == NJ_ && warps == W_ && stages == ST_ && kq == KQ_ && RPW == RT_) { \
    if (f32) launch<NJ_, W_, ST_, KQ_, RT_, true>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    else launch<NJ_, W_, ST_, KQ_, RT_, false>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    return; }
L(1, 2, 4, 128, 1) L(1, 2, 6, 128, 1) L(2, 4, 3, 128, 1)
TORCH_CHECK(false, "bad config");
}
"""

P__g = _bg_load(name="okc_bf16_v17g", cpp_sources="void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);", cuda_sources=P_CUDA_G, functions=["skinny_g"],
                 extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
P__c = _bg_load(name="okc_bf16_v17c", cpp_sources="void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);", cuda_sources=P_CUDA_C, functions=["skinny_c"],
                 extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)

P_CUDA_T = r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t make_desc(const void* p) {
uint32_t a = smem_u32(p);
return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }"
:: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t* b, int rank) {
asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %0, %1; mbarrier.arrive.shared::cluster.b64 _, [ra]; }"
:: "r"(smem_u32(b)), "r"(rank) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db));
}





template <int NT, int WGS, int STAGES, int C, bool OUTF32, int RT>
__global__ void __launch_bounds__(WGS * 128 + 32)
wgt_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, void* __restrict__ out,
int N, int KX, int m, int Ks) {
constexpr int ROWS = 64 * WGS * RT;
constexpr int WB = ROWS * 128;
constexpr int XB = NT * 128;
constexpr int SB = WB + XB;
constexpr int XPART = NT / C;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * SB);
uint64_t* empty = full + STAGES;
const int tid = threadIdx.x;
const int s = blockIdx.x, S = gridDim.x;
const int cy = blockIdx.y % C;
const int k0 = s * Ks;
const int row_base = blockIdx.y * ROWS;
const int kiters = Ks / 64;
cg::cluster_group cluster = cg::this_cluster();
if (tid == 0) {
for (int i = 0; i < STAGES; i++) { mbar_init(full + i, 1); mbar_init(empty + i, WGS * C); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cluster.sync();
const int wg = tid >> 7;
if (wg == WGS) {
if ((tid & 31) == 0) {
uint16_t mask = 0;
for (int y = 0; y < C; y++) mask |= (uint16_t)(1u << (s + y * S));
for (int it = 0; it < kiters; it++) {
int st = it % STAGES;
if (it >= STAGES) mbar_wait(empty + st, ((it / STAGES) - 1) & 1);
uint8_t* base = smem + st * SB;
mbar_expect(full + st, SB);
int kk = k0 + it * 64;
tma2d(base, &mw, kk, row_base, full + st);
int kx = kk % KX;
if (C == 1) tma2d(base + WB, &mx, kx, 0, full + st);
else tma2d_mc(base + WB + cy * XPART * 128, &mx, kx, cy * XPART, full + st, mask);
}
}
} else {
float d[RT][NT / 2];
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int i = 0; i < NT / 2; i++) d[q][i] = 0.f;
auto release = [&](int st) {
if ((tid & 127) == 0) {
if (C == 1) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + st)) : "memory");
else for (int y = 0; y < C; y++) mbar_arrive_cluster(empty + st, s + y * S);
}
};
for (int it = 0; it < kiters; it++) {
int st = it % STAGES;
mbar_wait(full + st, (it / STAGES) & 1);
const uint8_t* base = smem + st * SB;
uint64_t db = make_desc(base + WB);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int q = 0; q < RT; q++) {
uint64_t da = make_desc(base + (wg * RT + q) * 64 * 128);
#pragma unroll
for (int kk = 0; kk < 4; kk++) {
if constexpr (NT == 8) wgmma_n8(d[q], da + 2 * kk, db + 2 * kk);
else if constexpr (NT == 16) wgmma_n16(d[q], da + 2 * kk, db + 2 * kk);
else if constexpr (NT == 32) wgmma_n32(d[q], da + 2 * kk, db + 2 * kk);
else if constexpr (NT == 64) wgmma_n64(d[q], da + 2 * kk, db + 2 * kk);
else if constexpr (NT == 128) wgmma_n128(d[q], da + 2 * kk, db + 2 * kk);
else wgmma_n256(d[q], da + 2 * kk, db + 2 * kk);
}
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if (it > 0) release((it - 1) % STAGES);
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
constexpr int CW = (ROWS * NT * 4 > STAGES * SB) ? 64 : NT;
float* P = reinterpret_cast<float*>(smem);
const int wt = tid & 127, warp = wt >> 5, lane = tid & 31;
const int lrow0 = warp * 16 + (lane >> 2);
for (int c0 = 0; c0 < NT; c0 += CW) {
if (c0 >= m) break;
#pragma unroll
for (int q = 0; q < RT; q++)
#pragma unroll
for (int i = 0; i < NT / 2; i++) {
int col = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1);
int row = (wg * RT + q) * 64 + lrow0 + 8 * ((i >> 1) & 1);
if (col >= c0 && col < c0 + CW) P[(col - c0) * ROWS + row] = d[q][i];
}
asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
if (S > 1) cluster.sync();
constexpr int E4 = ROWS * CW / 4;
const int per = (E4 + S - 1) / S;
const int q0 = s * per, q1 = min(E4, q0 + per);
for (int q = q0 + tid; q < q1; q += WGS * 128) {
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int rk = 0; rk < S; rk++) {
const float4* rp = reinterpret_cast<const float4*>(S > 1 ? cluster.map_shared_rank(P, rk + cy * S) : P);
float4 v = rp[q];
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
int col = (q * 4) / ROWS + c0, r = (q * 4) % ROWS;
if (col < m) {
size_t o = (size_t)col * N + row_base + r;
if (OUTF32) *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = a;
else {
__nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
uint2 u; u.x = *reinterpret_cast<uint32_t*>(&lo); u.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = u;
}
}
}
if (S > 1) cluster.sync();
else asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
}
}
if (wg == WGS && S > 1) {
__syncwarp();
constexpr int CW = (ROWS * NT * 4 > STAGES * SB) ? 64 : NT;
for (int c0 = 0; c0 < NT && c0 < m; c0 += CW) { cluster.sync(); cluster.sync(); }
}
if (S * C > 1) cluster.sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_rows) {
if (!g_encode) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
}
CUtensorMap m;
cuuint64_t dims[2] = {cols, rows};
cuuint64_t strides[1] = {row_bytes};
cuuint32_t box[2] = {64, box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
return m;
}

template <int NT, int WGS, int STAGES, int C, bool F32, int RT>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int N, int KA, int KX, int m, int S) {
constexpr int ROWS = 64 * WGS * RT;
int Ks = KA / S;
CUtensorMap mw = make_map(W.data_ptr(), N, KA, (uint64_t)KA * 2, ROWS);
CUtensorMap mx = make_map(x.data_ptr(), m, KX, (uint64_t)KX * 2, NT / C);
size_t smem = (size_t)STAGES * (ROWS * 128 + NT * 128) + 2048;
auto kern = wgt_kernel<NT, WGS, STAGES, C, F32, RT>;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(S, N / ROWS);
cfg.blockDim = dim3(WGS * 128 + 32);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = C; at[0].val.clusterDim.z = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mw, mx, out.data_ptr(), N, KX, m, Ks);
TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S,
int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt) {
bool f32 = out.scalar_type() == at::kFloat;
#define L(NT_, WG_, ST_, C_, RT_) \
  if (nt == NT_ && wgs == WG_ && stages == ST_ && c == C_ && rt == RT_) { \
    if (f32) launch<NT_, WG_, ST_, C_, true, RT_>(W, x, out, N, KA, KX, m, S); \
    else launch<NT_, WG_, ST_, C_, false, RT_>(W, x, out, N, KA, KX, m, S); return; }
L(16, 1, 16, 1, 1) L(32, 1, 16, 1, 1) L(32, 1, 6, 1, 1) L(128, 1, 8, 1, 1) L(256, 1, 5, 1, 1)
TORCH_CHECK(false, "bad config");
}
"""

P__t = _bg_load(name="okc_bf16_v17t", cpp_sources="void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, "
                 "int64_t KX, int64_t m, int64_t S, int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt);",
                 cuda_sources=P_CUDA_T, functions=["wgemm"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                 extra_ldflags=["-lcuda"], verbose=False)


class P_Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor



P_CFG = {
    ("router", 1): ("g", 32, 1, 4, 4, 128), ("router", 8): ("g", 32, 1, 4, 4, 128),
    ("router", 16): ("t", 16, 16, 1, 16, 1), ("router", 32): ("t", 16, 32, 1, 16, 1),
    ("qkv_gate", 32): ("t", 4, 32, 1, 6, 1), ("pooler", 32): ("t", 2, 32, 1, 16, 1),
    ("router", 128): ("t", 16, 128, 1, 8, 1), ("router", 256): ("t", 16, 256, 1, 5, 1), ("pooler", 128): ("t", 2, 128, 1, 8, 1),
    ("pooler", 1): ("g", 4, 1, 4, 3, 128), ("pooler", 8): ("g", 4, 1, 4, 3, 128), ("pooler", 16): ("g", 4, 2, 4, 3, 128),
    ("unpooler", 1): ("c", 8, 1, 2, 6, 128), ("unpooler", 8): ("c", 8, 1, 2, 4, 128),
    ("qkv_gate", 1): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 8): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 16): ("c", 8, 1, 4, 3, 128),
}


def P_bucket(m):
    return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0)))))


def P_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router"] = torch.cat([hi, lo], dim=1).contiguous()
    dev = r.device
    state["ws"] = torch.zeros(32 * 8192 * 32, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
    return state


def P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    w = state[layer]
    c = P_CFG.get((layer, P_bucket(m)))
    if c is None:
        if layer == "router":
            return torch.mm(torch.cat([x, x], dim=1), w.t(), out_dtype=torch.float32)
        return torch.mm(x, w[:n].t())
    if c[0] == "t":
        _, S, nt, wgs, stages, cc = c
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        P__t.wgemm(w, x, out, n, w.shape[1], k, m, S, nt, wgs, stages, cc, 1)
        return out
    kind, S, rt, warps, stages, kq = c
    nj = 1 if m <= 8 else (2 if m <= 16 else 4)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    fn = P__g.skinny_g if kind == "g" else P__c.skinny_c
    fn(w, x, out, state["ws"], state["cnt"], n, w.shape[1], k, m, S, rt, nj, warps, stages, kq)
    return out



"""Gated attention decode: one fused split-KV kernel plus a combine kernel.

attn_kernel, grid (kv head, split, batch), 4 warps:
  - every CTA normalizes (and RoPEs) its 8 query heads x L tokens and rounds them to E4M3
    (FA3's FP8 path); CTAs whose key range covers the new tokens also normalize/RoPE the new
    keys, quantize the new keys and values to the cache and write them (identical bytes if two
    CTAs do), then read them back like any cached row
  - keys/values gathered through the page table with cp.async into a 3-stage smem ring
    (128 keys per stage, zero-filled past the end)
  - S^T = K Q^T with mma.m16n8k32 E4M3 (keys as M, query rows as N); online softmax in fp32;
    P (scaled by 256) rounded to E4M3, O^T = V^T P^T with mma.m16n8k32 (V transposed in registers)
  - partial (m, l, O) per split (per warp for decode) to scratch
combine_kernel: merges the splits per (token, head), then RMSNorm x sigmoid(gate) -> bf16.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

A_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

#define D 64
#define G 8
#define TILE 32
#define STAGE_KEYS 128
#define NSTAGE 3
#define ROWB 80
#define NEG (-1e30f)

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t h2_to_e4m3x2(uint32_t h) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h)); return r;
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool valid) {
uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

__device__ __forceinline__ float ex2(float x) {
float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ void fp8x4_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void rope_sincos(float ang, float* sn, float* cs) {
double a = (double)ang;
double r = a - rint(a * 0.15915494309189535) * 6.283185307179586;
__sincosf((float)r, sn, cs);
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

struct Params {
const __nv_bfloat16* qkv;
const int64_t* positions;
const int64_t* cache_loc;
const int* page_table;
const int* seq_lens;
uint8_t* kc; uint8_t* vc;
const float* k_scale; const float* v_scale;
float* part_o;
float* part_ml;
int B, L, hq, hkv, page, max_pages, window, chunk, splits, s_tot;
float rope_theta, qk_factor, sm_scale;
int* counter;
__nv_bfloat16* out;
};




#define RS 144
template <int NTW, int KW>
__global__ void __launch_bounds__(256) attn_kernel(Params p) {
const int pair = blockIdx.x, split = blockIdx.y, b = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int hl = warp >> 2, wq = warp & 3;
const int kvh = pair * 2 + hl;
const int L = p.L;
const int seq = p.seq_lens[b];
const int hi = seq + L;
const int lo = p.window ? max(0, seq - p.window + 1) : 0;
const int k0 = lo + split * p.chunk;
const int k1 = min(hi, k0 + p.chunk);
if (k0 >= hi) return;
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const int rowb = p.hkv * D;

__shared__ __align__(16) __half qs[2][8 * G * D];
extern __shared__ __align__(16) uint8_t kv_smem[];

__shared__ __align__(16) uint8_t nkv[2][8][128];

const int nst = (k1 - k0 + STAGE_KEYS - 1) / STAGE_KEYS;
const int* pt = p.page_table + (size_t)b * p.max_pages;

const int lkey = 32 * (lane & 3) + 4 * warp + ((lane >> 2) & 3);
auto rowof = [&](int st) -> int {
int pos = k0 + st * STAGE_KEYS + lkey;
if (pos >= k1 || pos >= seq) return -1;
return p.page == 1 ? pt[pos] : pt[pos / p.page] * p.page + pos % p.page;
};
int nrow = rowof(0);
auto issue = [&](int st) {
if (st < nst) {
int myrow = nrow;
nrow = rowof(st + 1);
uint8_t* stg = kv_smem + (st % NSTAGE) * (2 * STAGE_KEYS * RS);
#pragma unroll
for (int i = 0; i < 8; i++) {
const int key = 32 * (i & 3) + 4 * warp + (lane >> 3), piece = lane & 7, mat = i >> 2;
int row = __shfl_sync(0xffffffffu, myrow, (i & 3) + 4 * (lane >> 3));
bool valid = row >= 0;
const uint8_t* src = (mat ? p.vc : p.kc) + (size_t)(valid ? row : 0) * rowb + pair * 2 * D + piece * 16;
cp16(stg + mat * STAGE_KEYS * RS + key * RS + piece * 16, src, valid);
}
}
cp_commit();
};
#pragma unroll
for (int s = 0; s < NSTAGE - 1; s++) issue(s);
__shared__ float2 rsc[8][32];
if (p.rope_theta > 0.f && warp < L) {
const float inv = 1.f / powf(p.rope_theta, (float)(2 * lane) / D);
float sn, cs;
rope_sincos((float)p.positions[b * L + warp] * inv, &sn, &cs);
rsc[warp][lane] = make_float2(cs, sn);
}
__syncthreads();
const float kscale = *p.k_scale, vscale = *p.v_scale;
for (int row = warp; row < 2 * L * G; row += 8) {
int hh = row / (L * G), rr = row % (L * G);
int j = rr / G, h = rr % G;
const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * qkv_w + ((pair * 2 + hh) * G + h) * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
float a = x.x * r, c = x.y * r;
if (p.rope_theta > 0.f) {
const float2 r2 = rsc[j][lane];
float a2 = a * r2.x - c * r2.y, c2 = a * r2.y + c * r2.x; a = a2; c = c2;
}
*reinterpret_cast<__half2*>(&qs[hh][rr * D + 2 * lane]) = __floats2half2_rn(a, c);
}
if (k1 > seq) {
for (int row = warp; row < 2 * L; row += 8) {
int hh = row / L, j = row % L;
int kv = pair * 2 + hh;
const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * qkv_w + (p.hq + kv) * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
float a = x.x * r, c = x.y * r;
if (p.rope_theta > 0.f) {
const float2 r2 = rsc[j][lane];
float a2 = a * r2.x - c * r2.y, c2 = a * r2.y + c * r2.x; a = a2; c = c2;
}
size_t rowoff = (size_t)p.cache_loc[b * L + j] * rowb + kv * D;
uint8_t k0b = to_e4m3(a / kscale), k1b = to_e4m3(c / kscale);
float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + p.hkv * D + 2 * lane));
uint8_t v0b = to_e4m3(v.x / vscale), v1b = to_e4m3(v.y / vscale);
p.kc[rowoff + 2 * lane] = k0b; p.kc[rowoff + 2 * lane + 1] = k1b;
p.vc[rowoff + 2 * lane] = v0b; p.vc[rowoff + 2 * lane + 1] = v1b;
nkv[0][j][hh * 64 + 2 * lane] = k0b; nkv[0][j][hh * 64 + 2 * lane + 1] = k1b;
nkv[1][j][hh * 64 + 2 * lane] = v0b; nkv[1][j][hh * 64 + 2 * lane + 1] = v1b;
}
}
__syncthreads();

const int tok0 = (KW == 1) ? wq * NTW : 0;
uint32_t qb[NTW][4][2];
#pragma unroll
for (int n = 0; n < NTW; n++) {
int j = min(tok0 + n, L - 1);
const __half* qr = qs[hl] + (j * G + g) * D;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint2 x = *reinterpret_cast<const uint2*>(qr + 16 * ks + 4 * t);
qb[n][ks][0] = x.x; qb[n][ks][1] = x.y;
}
}
const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;

float m_[NTW][2], l_[NTW][2], o[NTW][4][4];
#pragma unroll
for (int n = 0; n < NTW; n++) {
m_[n][0] = m_[n][1] = NEG; l_[n][0] = l_[n][1] = 0.f;
#pragma unroll
for (int dt = 0; dt < 4; dt++) o[n][dt][0] = o[n][dt][1] = o[n][dt][2] = o[n][dt][3] = 0.f;
}


for (int st = 0; st < nst; st++) {
issue(st + NSTAGE - 1);
cp_wait<NSTAGE - 1>();
__syncthreads();
{
const int s0 = k0 + st * STAGE_KEYS;
if (seq + L > s0 && seq < s0 + STAGE_KEYS) {
uint8_t* stg = kv_smem + (st % NSTAGE) * (2 * STAGE_KEYS * RS);
for (int idx = tid; idx < 2 * L * 128; idx += 256) {
const int mat = idx / (L * 128), rem = idx % (L * 128), j = rem >> 7, byte = rem & 127;
const int key = seq + j - s0;
if (key >= 0 && key < STAGE_KEYS && seq + j < k1) stg[mat * STAGE_KEYS * RS + key * RS + byte] = nkv[mat][j][byte];
}
__syncthreads();
}
}
const uint8_t* ks = kv_smem + (st % NSTAGE) * (2 * STAGE_KEYS * RS) + hl * D;
const uint8_t* vs = ks + STAGE_KEYS * RS;
#pragma unroll
for (int tt = 0; tt < 4; tt++) {
if (KW == 4 && tt != wq) continue;
const int kb = k0 + st * STAGE_KEYS + tt * TILE;
if (kb >= k1) break;
const uint8_t* kt = ks + tt * TILE * RS;
const uint8_t* vt = vs + tt * TILE * RS;

uint32_t ka[2][4][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
const uint8_t* r0 = kt + (mt * 16 + g) * RS + 16 * ks + 4 * t;
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0), ka[mt][ks][0], ka[mt][ks][2]);
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0 + 8 * RS), ka[mt][ks][1], ka[mt][ks][3]);
}

uint32_t va[2][4][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int pr = 0; pr < 2; pr++) {
const int ka0 = 16 * mt + 8 * pr + 2 * t;
uint2 wa = *reinterpret_cast<const uint2*>(vt + ka0 * RS + 8 * g);
uint2 wb = *reinterpret_cast<const uint2*>(vt + (ka0 + 1) * RS + 8 * g);
uint32_t x;
x = prmt(wa.x, wb.x, 0x5140); fp8x4_h2(x, va[mt][0][2 * pr], va[mt][1][2 * pr]);
x = prmt(wa.x, wb.x, 0x7362); fp8x4_h2(x, va[mt][2][2 * pr], va[mt][3][2 * pr]);
x = prmt(wa.y, wb.y, 0x5140); fp8x4_h2(x, va[mt][0][2 * pr + 1], va[mt][1][2 * pr + 1]);
x = prmt(wa.y, wb.y, 0x7362); fp8x4_h2(x, va[mt][2][2 * pr + 1], va[mt][3][2 * pr + 1]);
}
#pragma unroll
for (int n = 0; n < NTW; n++) {
const int j = tok0 + n;
if (j >= L) break;
const int qp = seq + j;
if (kb > qp) break;
float s[2][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 4; ks++) mma16(s[mt], ka[mt][ks], qb[n][ks][0], qb[n][ks][1]);
}
const bool edge = (kb + 32 > qp + 1) || (kb + 32 > k1) || (p.window && kb <= qp - p.window);
float sum0 = 0.f, sum1 = 0.f;
if (!edge) {
float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, m));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, m));
}
float nm0 = fmaxf(m_[n][0], mx0 * sl2), nm1 = fmaxf(m_[n][1], mx1 * sl2);
if (__any_sync(0xffffffffu, nm0 > m_[n][0] || nm1 > m_[n][1])) {
float c0 = ex2(m_[n][0] - nm0), c1 = ex2(m_[n][1] - nm1);
l_[n][0] *= c0; l_[n][1] *= c1;
#pragma unroll
for (int dt = 0; dt < 4; dt++) { o[n][dt][0] *= c0; o[n][dt][1] *= c1; o[n][dt][2] *= c0; o[n][dt][3] *= c1; }
m_[n][0] = nm0; m_[n][1] = nm1;
}
const float b0 = -m_[n][0], b1 = -m_[n][1];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
s[mt][0] = ex2(fmaf(s[mt][0], sl2, b0)); s[mt][1] = ex2(fmaf(s[mt][1], sl2, b1));
s[mt][2] = ex2(fmaf(s[mt][2], sl2, b0)); s[mt][3] = ex2(fmaf(s[mt][3], sl2, b1));
sum0 += s[mt][0] + s[mt][2]; sum1 += s[mt][1] + s[mt][3];
}
} else {
float mx0 = NEG, mx1 = NEG;
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
int key = kb + mt * 16 + g + hh * 8;
bool ok = key <= qp && key < k1 && (!p.window || key > qp - p.window);
float v0 = ok ? s[mt][2 * hh] * sl2 : NEG;
float v1 = ok ? s[mt][2 * hh + 1] * sl2 : NEG;
s[mt][2 * hh] = v0; s[mt][2 * hh + 1] = v1;
mx0 = fmaxf(mx0, v0); mx1 = fmaxf(mx1, v1);
}
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, m));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, m));
}
float nm0 = fmaxf(m_[n][0], mx0), nm1 = fmaxf(m_[n][1], mx1);
float c0 = ex2(m_[n][0] - nm0), c1 = ex2(m_[n][1] - nm1);
m_[n][0] = nm0; m_[n][1] = nm1;
l_[n][0] *= c0; l_[n][1] *= c1;
#pragma unroll
for (int dt = 0; dt < 4; dt++) { o[n][dt][0] *= c0; o[n][dt][1] *= c1; o[n][dt][2] *= c0; o[n][dt][3] *= c1; }
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
float e0 = s[mt][2 * hh] <= 0.5f * NEG ? 0.f : ex2(s[mt][2 * hh] - nm0);
float e1 = s[mt][2 * hh + 1] <= 0.5f * NEG ? 0.f : ex2(s[mt][2 * hh + 1] - nm1);
s[mt][2 * hh] = e0; s[mt][2 * hh + 1] = e1;
sum0 += e0; sum1 += e1;
}
}
l_[n][0] += sum0;
l_[n][1] += sum1;
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
uint32_t pb0 = movtrans(pack_h2(s[mt][0], s[mt][1]));
uint32_t pb1 = movtrans(pack_h2(s[mt][2], s[mt][3]));
#pragma unroll
for (int dt = 0; dt < 4; dt++) mma16(o[n][dt], va[mt][dt], pb0, pb1);
}
}
}
__syncthreads();
}
cp_wait<0>();


#pragma unroll
for (int n = 0; n < NTW; n++)
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
l_[n][0] += __shfl_xor_sync(0xffffffffu, l_[n][0], m);
l_[n][1] += __shfl_xor_sync(0xffffffffu, l_[n][1], m);
}
const int R = L * G;
const size_t base = (((size_t)b * p.hkv + kvh) * p.splits + split) * R;
if (KW == 4) {

float* mrg = reinterpret_cast<float*>(kv_smem);
float* my = mrg + (wq * 2 + hl) * G * 66;
int r0 = 2 * t, r1 = r0 + 1;
#pragma unroll
for (int dt = 0; dt < 4; dt++) {
my[r0 * 66 + 8 * g + dt] = o[0][dt][0]; my[r1 * 66 + 8 * g + dt] = o[0][dt][1];
my[r0 * 66 + 8 * g + 4 + dt] = o[0][dt][2]; my[r1 * 66 + 8 * g + 4 + dt] = o[0][dt][3];
}
if (g == 0) { my[r0 * 66 + 64] = m_[0][0]; my[r0 * 66 + 65] = l_[0][0];
my[r1 * 66 + 64] = m_[0][1]; my[r1 * 66 + 65] = l_[0][1]; }
__syncthreads();

{
int hh = tid >> 7, r = (tid >> 4) & 7, d0 = (tid & 15) * 4;
float M = NEG;
for (int w = 0; w < 4; w++) M = fmaxf(M, mrg[((w * 2 + hh) * G + r) * 66 + 64]);
float lsum = 0.f, acc[4] = {0, 0, 0, 0};
for (int w = 0; w < 4; w++) {
const float* src = mrg + ((w * 2 + hh) * G + r) * 66;
float sc = ex2(src[64] - M);
lsum += src[65] * sc;
#pragma unroll
for (int i = 0; i < 4; i++) acc[i] += src[d0 + i] * sc;
}
size_t bb = (((size_t)b * p.hkv + pair * 2 + hh) * p.splits + split) * R + r;
*reinterpret_cast<float4*>(p.part_o + bb * D + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
if (d0 == 0) reinterpret_cast<float2*>(p.part_ml)[bb] = make_float2(M, lsum);
}
if (p.counter == nullptr) return;

__shared__ int amlast;
__threadfence();
__syncthreads();
const int nvalid = (hi - lo + p.chunk - 1) / p.chunk;
if (tid == 0) {
int* cnt = p.counter + b * (p.hkv / 2) + pair;
int old = atomicAdd(cnt, 1);
amlast = (old == nvalid - 1);
if (amlast) *cnt = 0;
}
__syncthreads();
if (!amlast) return;
__threadfence();
const int qkv_w2 = (2 * p.hq + 2 * p.hkv) * D;
for (int rr = warp; rr < 2 * G; rr += 8) {
const int hh = rr >> 3, h = rr & 7, kv = pair * 2 + hh, qh = kv * G + h;
const size_t base = ((size_t)b * p.hkv + kv) * p.splits;
float Mx = NEG, lsum = 0.f, a0 = 0.f, a1 = 0.f;
for (int s2 = 0; s2 < nvalid; s2++) {
float2 v = __ldcg(reinterpret_cast<const float2*>(p.part_ml) + (base + s2) * R + h);
float2 ov = __ldcg(reinterpret_cast<const float2*>(p.part_o + ((base + s2) * R + h) * D + 2 * lane));
float nm = fmaxf(Mx, v.x);
float c = ex2(Mx - nm), w = ex2(v.x - nm);
lsum = lsum * c + v.y * w; a0 = a0 * c + ov.x * w; a1 = a1 * c + ov.y * w; Mx = nm;
}
float inv = vscale / lsum;
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float rn = rsqrtf(ss * (1.f / D) + 1e-5f);
const __nv_bfloat16* gate = p.qkv + (size_t)b * qkv_w2 + (p.hq + 2 * p.hkv) * D + qh * D;
float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + 2 * lane));
*reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * p.hq * D + qh * D + 2 * lane) =
__floats2bfloat162_rn(a0 * rn / (1.f + __expf(-gv.x)), a1 * rn / (1.f + __expf(-gv.y)));
}
return;
}
#pragma unroll
for (int n = 0; n < NTW; n++) {
const int j = tok0 + n;
if (j >= L) break;
int r0 = j * G + 2 * t, r1 = r0 + 1;
float4* d0 = reinterpret_cast<float4*>(p.part_o + (base + r0) * D + 8 * g);
float4* d1 = reinterpret_cast<float4*>(p.part_o + (base + r1) * D + 8 * g);
d0[0] = make_float4(o[n][0][0], o[n][1][0], o[n][2][0], o[n][3][0]);
d0[1] = make_float4(o[n][0][2], o[n][1][2], o[n][2][2], o[n][3][2]);
d1[0] = make_float4(o[n][0][1], o[n][1][1], o[n][2][1], o[n][3][1]);
d1[1] = make_float4(o[n][0][3], o[n][1][3], o[n][2][3], o[n][3][3]);
if (g == 0) {
reinterpret_cast<float2*>(p.part_ml)[base + r0] = make_float2(m_[n][0], l_[n][0]);
reinterpret_cast<float2*>(p.part_ml)[base + r1] = make_float2(m_[n][1], l_[n][1]);
}
}
}



__global__ void __launch_bounds__(256) combine_kernel(Params p, __nv_bfloat16* __restrict__ out) {
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int h = blockIdx.x, bj = blockIdx.y;
const int b = bj / p.L, j = bj % p.L;
const int kvh = h / G, r = j * G + h % G, R = p.L * G;
const int seq = p.seq_lens[b];
const int hi = seq + p.L;
const int lo = p.window ? max(0, seq - p.window + 1) : 0;
const int ns = (hi - lo + p.chunk - 1) / p.chunk;
const size_t base = ((size_t)b * p.hkv + kvh) * p.splits;
const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
float M = NEG, lsum = 0.f, a0 = 0.f, a1 = 0.f;
for (int s = warp; s < ns; s += 8) {
float2 v = ml[(base + s) * R + r];
float2 ov = *reinterpret_cast<const float2*>(p.part_o + ((base + s) * R + r) * D + 2 * lane);
float nm = fmaxf(M, v.x);
float c = ex2(M - nm), w = ex2(v.x - nm);
lsum = lsum * c + v.y * w; a0 = a0 * c + ov.x * w; a1 = a1 * c + ov.y * w; M = nm;
}
__shared__ float sm[8][68];
sm[warp][2 * lane] = a0; sm[warp][2 * lane + 1] = a1;
if (lane == 0) { sm[warp][64] = M; sm[warp][65] = lsum; }
__syncthreads();
if (warp) return;
float MM = NEG;
for (int w = 0; w < 8; w++) MM = fmaxf(MM, sm[w][64]);
float L2 = 0.f; a0 = a1 = 0.f;
for (int w = 0; w < 8; w++) {
float c = ex2(sm[w][64] - MM);
L2 += sm[w][65] * c; a0 += sm[w][2 * lane] * c; a1 += sm[w][2 * lane + 1] * c;
}
float inv = *p.v_scale / L2;
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float rn = rsqrtf(ss * (1.f / D) + 1e-5f);
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const __nv_bfloat16* gate = p.qkv + (size_t)(b * p.L + j) * qkv_w + (p.hq + 2 * p.hkv) * D + h * D;
float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + 2 * lane));
float o0 = a0 * rn / (1.f + __expf(-gv.x));
float o1 = a1 * rn / (1.f + __expf(-gv.y));
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)(b * p.L + j) * p.hq * D + h * D + 2 * lane) =
__floats2bfloat162_rn(o0, o1);
}




__global__ void pre_kernel(Params p, uint8_t* __restrict__ q8) {
const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const int rowb = p.hkv * D;
const float kscale = *p.k_scale, vscale = *p.v_scale;
for (int row = warp; row < p.hq + p.hkv; row += blockDim.x >> 5) {
const __nv_bfloat16* src = p.qkv + (size_t)tok * qkv_w + row * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
float a = x.x * r, c = x.y * r;
if (p.rope_theta > 0.f) {
float inv = 1.f / powf(p.rope_theta, (float)(2 * lane) / D);
float ang = (float)p.positions[tok] * inv;
float sn, cs; rope_sincos(ang, &sn, &cs);
float a2 = a * cs - c * sn, c2 = a * sn + c * cs; a = a2; c = c2;
}
if (row < p.hq) {
q8[((size_t)tok * p.hq + row) * D + 2 * lane] = to_e4m3(a);
q8[((size_t)tok * p.hq + row) * D + 2 * lane + 1] = to_e4m3(c);
} else {
int kv = row - p.hq;
size_t rowoff = (size_t)p.cache_loc[tok] * rowb + kv * D;
p.kc[rowoff + 2 * lane] = to_e4m3(a / kscale);
p.kc[rowoff + 2 * lane + 1] = to_e4m3(c / kscale);
float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + p.hkv * D + 2 * lane));
p.vc[rowoff + 2 * lane] = to_e4m3(v.x / vscale);
p.vc[rowoff + 2 * lane + 1] = to_e4m3(v.y / vscale);
}
}
}



__global__ void pre_kernel_v(Params p, uint8_t* __restrict__ q8, int T) {
__shared__ float s_inv[32];
const int R = p.hq + p.hkv;
const int t8 = threadIdx.x & 7, rl = threadIdx.x >> 3;
const int tok = blockIdx.x * 2 + rl / R, row = rl % R;
const bool valid = tok < T;
if (threadIdx.x < 32) s_inv[threadIdx.x] = p.rope_theta > 0.f ? 1.f / powf(p.rope_theta, (float)(2 * threadIdx.x) / D) : 0.f;
__syncthreads();
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const int rowb = p.hkv * D;
const float kscale = *p.k_scale, vscale = *p.v_scale;
const __nv_bfloat16* src = p.qkv + (size_t)(valid ? tok : 0) * qkv_w + row * D;
uint4 raw = valid ? *reinterpret_cast<const uint4*>(src + 8 * t8) : make_uint4(0, 0, 0, 0);
const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
float2 x[4];
float ps[4];
#pragma unroll
for (int i = 0; i < 4; i++) { x[i] = __bfloat1622float2(r2[i]); ps[i] = x[i].x * x[i].x + x[i].y * x[i].y; }

#pragma unroll
for (int m = 4; m; m >>= 1) {
#pragma unroll
for (int i = 0; i < 4; i++) ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], m);
}
{ float q0 = ps[0] + ps[2], q1 = ps[1] + ps[3], q2 = ps[2] + ps[0], q3 = ps[3] + ps[1]; ps[0] = q0; ps[1] = q1; ps[2] = q2; ps[3] = q3; }
{ float q0 = ps[0] + ps[1], q1 = ps[1] + ps[0], q2 = ps[2] + ps[3], q3 = ps[3] + ps[2]; ps[0] = q0; ps[1] = q1; ps[2] = q2; ps[3] = q3; }
if (!valid) return;
uint8_t o8[8];
#pragma unroll
for (int i = 0; i < 4; i++) {
const int lane = 4 * t8 + i;
float r = rsqrtf(ps[i] * (1.f / D) + 1e-5f);
float a = x[i].x * r, c = x[i].y * r;
if (p.rope_theta > 0.f) {
float inv = s_inv[lane];
float ang = (float)p.positions[tok] * inv;
float sn, cs; rope_sincos(ang, &sn, &cs);
float a2 = a * cs - c * sn, c2 = a * sn + c * cs; a = a2; c = c2;
}
if (row < p.hq) { o8[2 * i] = to_e4m3(a); o8[2 * i + 1] = to_e4m3(c); }
else { o8[2 * i] = to_e4m3(a / kscale); o8[2 * i + 1] = to_e4m3(c / kscale); }
}
uint2 w; memcpy(&w, o8, 8);
if (row < p.hq) {
*reinterpret_cast<uint2*>(q8 + ((size_t)tok * p.hq + row) * D + 8 * t8) = w;
} else {
const int kv = row - p.hq;
const size_t rowoff = (size_t)p.cache_loc[tok] * rowb + kv * D;
*reinterpret_cast<uint2*>(p.kc + rowoff + 8 * t8) = w;
const uint4 vr = *reinterpret_cast<const uint4*>(src + p.hkv * D + 8 * t8);
const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
uint8_t v8[8];
#pragma unroll
for (int i = 0; i < 4; i++) { float2 v = __bfloat1622float2(v2[i]); v8[2 * i] = to_e4m3(v.x / vscale); v8[2 * i + 1] = to_e4m3(v.y / vscale); }
uint2 wv; memcpy(&wv, v8, 8);
*reinterpret_cast<uint2*>(p.vc + rowoff + 8 * t8) = wv;
}
}



// ======== prefill-OT LEAN helpers ========
__device__ __forceinline__ uint32_t lean_e4m3x2(float lo, float hi) {
  // one cvt for a pair: lo -> byte 0, hi -> byte 1 (the control's o8[2i] / o8[2i + 1]); same rn / satfinite as to_e4m3
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
__global__ void sinv_build_kernel(float theta, float* __restrict__ out) {
  if (threadIdx.x < 32) out[threadIdx.x] = 1.f / powf(theta, (float)(2 * threadIdx.x) / D);
}
template <int K, int MODE>
__global__ void __launch_bounds__(288) pre2_kernel(Params p, uint8_t* __restrict__ q8, int T, const float* __restrict__ sinv_tab) {
asm volatile("griddepcontrol.launch_dependents;");
__shared__ float s_inv[32];
__shared__ float2 s_cs[2 * K][32];
const int HQ = (MODE & 1) ? 16 : p.hq, HKV = (MODE & 1) ? 2 : p.hkv;   // prefill-OT LEAN 1
const int R = HQ + HKV;
const int t8 = threadIdx.x & 7, rl = threadIdx.x >> 3;
const int slot = rl / R, row = rl % R;
const int tok_base = blockIdx.x * 2 * K;
const bool rope = p.rope_theta > 0.f;
const int qkv_w = (2 * HQ + 2 * HKV) * D;
const int rowb = HKV * D;
const bool krow = row >= HQ;
uint4 raw[K], vraw[K];
#pragma unroll
for (int j = 0; j < K; ++j) {
const int tok = tok_base + 2 * j + slot;
const bool valid = tok < T;
const __nv_bfloat16* src = p.qkv + (size_t)(valid ? tok : 0) * qkv_w + row * D;
raw[j] = valid ? *reinterpret_cast<const uint4*>(src + 8 * t8) : make_uint4(0, 0, 0, 0);
vraw[j] = (valid && krow) ? *reinterpret_cast<const uint4*>(src + HKV * D + 8 * t8) : make_uint4(0, 0, 0, 0);
}
if (!(MODE & 4)) {   // prefill-OT LEAN 4: else sinv_tab
if (threadIdx.x < 32) s_inv[threadIdx.x] = rope ? 1.f / powf(p.rope_theta, (float)(2 * threadIdx.x) / D) : 0.f;
__syncthreads();
}
if (rope) {
for (int e = threadIdx.x; e < 2 * K * 32; e += blockDim.x) {
const int jt = e >> 5, pair = e & 31;
const int tok = tok_base + jt;
float sn = 0.f, cs = 1.f;
if (tok < T) rope_sincos((float)p.positions[tok] * ((MODE & 4) ? sinv_tab[pair] : s_inv[pair]), &sn, &cs);
s_cs[jt][pair] = make_float2(cs, sn);
}
__syncthreads();
}
const float kscale = *p.k_scale, vscale = *p.v_scale;
#pragma unroll
for (int j = 0; j < K; ++j) {
const int jt = 2 * j + slot;
const int tok = tok_base + jt;
const bool valid = tok < T;
const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
float2 x[4];
float ps[4];
#pragma unroll
for (int i = 0; i < 4; i++) { x[i] = __bfloat1622float2(r2[i]); ps[i] = x[i].x * x[i].x + x[i].y * x[i].y; }
#pragma unroll
for (int m = 4; m; m >>= 1) {
#pragma unroll
for (int i = 0; i < 4; i++) ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], m);
}
{ float q0 = ps[0] + ps[2], q1 = ps[1] + ps[3], q2 = ps[2] + ps[0], q3 = ps[3] + ps[1]; ps[0] = q0; ps[1] = q1; ps[2] = q2; ps[3] = q3; }
{ float q0 = ps[0] + ps[1], q1 = ps[1] + ps[0], q2 = ps[2] + ps[3], q3 = ps[3] + ps[2]; ps[0] = q0; ps[1] = q1; ps[2] = q2; ps[3] = q3; }
if (!valid) continue;
uint8_t o8[8];
uint32_t ow[2] = {0u, 0u};   // prefill-OT LEAN 2
#pragma unroll
for (int i = 0; i < 4; i++) {
const int lane = 4 * t8 + i;
float r = rsqrtf(ps[i] * (1.f / D) + 1e-5f);
float a = x[i].x * r, c = x[i].y * r;
if (rope) {
const float2 cssn = s_cs[jt][lane];
float cs = cssn.x, sn = cssn.y;
float a2 = a * cs - c * sn, c2 = a * sn + c * cs; a = a2; c = c2;
}
if (MODE & 2) {
if (!krow) ow[i >> 1] |= lean_e4m3x2(a, c) << (16 * (i & 1));
else ow[i >> 1] |= lean_e4m3x2(a / kscale, c / kscale) << (16 * (i & 1));
} else {
if (!krow) { o8[2 * i] = to_e4m3(a); o8[2 * i + 1] = to_e4m3(c); }
else { o8[2 * i] = to_e4m3(a / kscale); o8[2 * i + 1] = to_e4m3(c / kscale); }
}
}
uint2 w;
if (MODE & 2) w = make_uint2(ow[0], ow[1]); else memcpy(&w, o8, 8);
if (!krow) {
*reinterpret_cast<uint2*>(q8 + ((size_t)tok * HQ + row) * D + 8 * t8) = w;
} else {
const int kv = row - HQ;
const size_t rowoff = (size_t)p.cache_loc[tok] * rowb + kv * D;
*reinterpret_cast<uint2*>(p.kc + rowoff + 8 * t8) = w;
const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vraw[j]);
uint8_t v8[8];
uint32_t vw[2] = {0u, 0u};
#pragma unroll
for (int i = 0; i < 4; i++) { float2 v = __bfloat1622float2(v2[i]);
if (MODE & 2) vw[i >> 1] |= lean_e4m3x2(v.x / vscale, v.y / vscale) << (16 * (i & 1));
else { v8[2 * i] = to_e4m3(v.x / vscale); v8[2 * i + 1] = to_e4m3(v.y / vscale); } }
uint2 wv;
if (MODE & 2) wv = make_uint2(vw[0], vw[1]); else memcpy(&wv, v8, 8);
*reinterpret_cast<uint2*>(p.vc + rowoff + 8 * t8) = wv;
}
}
}




// ======== prefill-OT LEAN host state: pre2's RoPE inverse frequencies, built once by lean_prepare() ========
static float* lean_sinv = nullptr;
static float lean_sinv_theta = 0.f;
static bool lean_sinv_ok = false;
void lean_prepare(double rope_theta) {
  if (!lean_sinv) TORCH_CHECK(cudaMalloc(&lean_sinv, 32 * sizeof(float)) == cudaSuccess, "lean_prepare: alloc");
  const float th = (float)rope_theta;   // the float pre() stores in Params::rope_theta
  auto s = at::cuda::getCurrentCUDAStream();
  sinv_build_kernel<<<1, 32, 0, s>>>(th, lean_sinv);
  TORCH_CHECK(cudaStreamSynchronize(s) == cudaSuccess, "lean_prepare: build");
  lean_sinv_theta = th;
  lean_sinv_ok = th > 0.f;
}

void pre(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, int64_t hq, int64_t hkv, double rope_theta) {
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions = positions.data_ptr<int64_t>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.hq = hq; p.hkv = hkv; p.rope_theta = rope_theta;
int T = positions.numel();
int threads = 32 * (int)std::min<int64_t>(hq + hkv, 32);
if (hq == 16 && hkv == 2) {   // prefill-OT LEAN
const bool lean_tab = !(p.rope_theta > 0.f) || (lean_sinv_ok && p.rope_theta == lean_sinv_theta);
if (lean_tab) pre2_kernel<1, 7><<<(T + 1) / 2, 288, 0, at::cuda::getCurrentCUDAStream()>>>(p, reinterpret_cast<uint8_t*>(q8.data_ptr()), T, lean_sinv);
else pre2_kernel<1, 3><<<(T + 1) / 2, 288, 0, at::cuda::getCurrentCUDAStream()>>>(p, reinterpret_cast<uint8_t*>(q8.data_ptr()), T, lean_sinv);
} else if (hq + hkv == 18) {
pre2_kernel<1, 0><<<(T + 1) / 2, 288, 0, at::cuda::getCurrentCUDAStream()>>>(p, reinterpret_cast<uint8_t*>(q8.data_ptr()), T, nullptr);
} else if (T >= 2048 && 16 * (hq + hkv) <= 1024) {
pre_kernel_v<<<(T + 1) / 2, 16 * (int)(hq + hkv), 0, at::cuda::getCurrentCUDAStream()>>>(p, reinterpret_cast<uint8_t*>(q8.data_ptr()), T);
} else {
pre_kernel<<<T, threads, 0, at::cuda::getCurrentCUDAStream()>>>(p, reinterpret_cast<uint8_t*>(q8.data_ptr()));
}
}





#define FR 144
#define FST 4
#define FSTAGE_B (2 * 32 * FR)
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n)); }
template <int NT>
__global__ void __launch_bounds__(256, 1) full_kernel(Params p) {
constexpr int GW = (NT == 1) ? 2 : 4;
constexpr int NSUB = 8 / GW;
const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int hl = warp & 1;
const int tg = (NT == 1) ? 0 : ((warp >> 1) & 1);
const int sub = warp / GW;
const int wig = warp % GW;
const int kvh = pair * 2 + hl;
const int L = p.L;
const int seq = p.seq_lens[b];
const int hi = seq + L;
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const int rowb = p.hkv * D;
const int c0k = split * NSUB * p.chunk;
const int c1k = min(hi, c0k + NSUB * p.chunk);
if (c0k >= hi) return;
const int kw0 = c0k + sub * p.chunk;
const int kw1 = min(hi, kw0 + p.chunk);

__shared__ __align__(16) __half qs[2][8 * G * D];
extern __shared__ __align__(16) uint8_t ring[];

const float kscale = *p.k_scale, vscale = *p.v_scale;
for (int row = warp; row < 2 * L * G; row += 8) {
int hh = row / (L * G), rr = row % (L * G);
int j = rr / G, h = rr % G;
const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * qkv_w + ((pair * 2 + hh) * G + h) * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
*reinterpret_cast<__half2*>(&qs[hh][rr * D + 2 * lane]) = __floats2half2_rn(x.x * r, x.y * r);
}
if (c1k > seq) {
for (int row = warp; row < 2 * L; row += 8) {
int hh = row / L, j = row % L;
int kv = pair * 2 + hh;
const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * qkv_w + (p.hq + kv) * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
size_t rowoff = (size_t)p.cache_loc[b * L + j] * rowb + kv * D;
p.kc[rowoff + 2 * lane] = to_e4m3(x.x * r / kscale);
p.kc[rowoff + 2 * lane + 1] = to_e4m3(x.y * r / kscale);
float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + p.hkv * D + 2 * lane));
p.vc[rowoff + 2 * lane] = to_e4m3(v.x / vscale);
p.vc[rowoff + 2 * lane + 1] = to_e4m3(v.y / vscale);
}
__threadfence();
}
__syncthreads();


uint32_t qb[NT][4][2];
#pragma unroll
for (int n = 0; n < NT; n++) {
int j = min(tg * NT + n, L - 1);
const __half* qr = qs[hl] + (j * G + g) * D;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint2 x = *reinterpret_cast<const uint2*>(qr + 16 * ks + 4 * t);
qb[n][ks][0] = x.x; qb[n][ks][1] = x.y;
}
}
const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
float m_[NT][2], l_[NT][2], o[NT][4][4];
#pragma unroll
for (int n = 0; n < NT; n++) {
m_[n][0] = m_[n][1] = NEG; l_[n][0] = l_[n][1] = 0.f;
#pragma unroll
for (int dt = 0; dt < 4; dt++) o[n][dt][0] = o[n][dt][1] = o[n][dt][2] = o[n][dt][3] = 0.f;
}

uint8_t* myring = ring + sub * FST * FSTAGE_B;
const int ntile = kw0 < kw1 ? (kw1 - kw0 + 31) / 32 : 0;
const int* pt = p.page_table + (size_t)b * p.max_pages;
auto rowof = [&](int it) -> int {
int pos = kw0 + it * 32 + lane;
if (it >= ntile || pos >= kw1) return -1;
return p.page == 1 ? pt[pos] : pt[pos / p.page] * p.page + pos % p.page;
};
int nrow = rowof(0);
const int gl = wig * 32 + lane;
auto issue = [&](int it) {
if (it < ntile) {
int myrow = nrow;
nrow = rowof(it + 1);
uint8_t* stg = myring + (it % FST) * FSTAGE_B;
#pragma unroll
for (int i = 0; i < 512 / (32 * GW); i++) {
const int P = i * 32 * GW + gl;
const int key = (P >> 3) & 31, mat = P >> 8, piece = P & 7;
int row = __shfl_sync(0xffffffffu, myrow, key);
bool valid = row >= 0;
const uint8_t* src = (mat ? p.vc : p.kc) + (size_t)(valid ? row : 0) * rowb + pair * 2 * D + piece * 16;
cp16(stg + mat * 32 * FR + key * FR + piece * 16, src, valid);
}
}
cp_commit();
};
#pragma unroll
for (int s = 0; s < FST - 1; s++) issue(s);

for (int it = 0; it < ntile; it++) {
cp_wait<FST - 2>();
bar_sync(1 + sub, 32 * GW);
issue(it + FST - 1);
const uint8_t* kt = myring + (it % FST) * FSTAGE_B + hl * D;
const uint8_t* vt = kt + 32 * FR;
const int kb = kw0 + it * 32;

uint32_t ka[2][4][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
const uint8_t* r0 = kt + (mt * 16 + g) * FR + 16 * ks + 4 * t;
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0), ka[mt][ks][0], ka[mt][ks][2]);
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0 + 8 * FR), ka[mt][ks][1], ka[mt][ks][3]);
}

uint32_t va[2][4][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int pr = 0; pr < 2; pr++) {
const int ka0 = 16 * mt + 8 * pr + 2 * t;
uint2 wa = *reinterpret_cast<const uint2*>(vt + ka0 * FR + 8 * g);
uint2 wb = *reinterpret_cast<const uint2*>(vt + (ka0 + 1) * FR + 8 * g);
uint32_t x;
x = prmt(wa.x, wb.x, 0x5140); fp8x4_h2(x, va[mt][0][2 * pr], va[mt][1][2 * pr]);
x = prmt(wa.x, wb.x, 0x7362); fp8x4_h2(x, va[mt][2][2 * pr], va[mt][3][2 * pr]);
x = prmt(wa.y, wb.y, 0x5140); fp8x4_h2(x, va[mt][0][2 * pr + 1], va[mt][1][2 * pr + 1]);
x = prmt(wa.y, wb.y, 0x7362); fp8x4_h2(x, va[mt][2][2 * pr + 1], va[mt][3][2 * pr + 1]);
}
#pragma unroll
for (int n = 0; n < NT; n++) {
const int j = tg * NT + n;
if (j >= L) break;
const int qp = seq + j;
if (kb > qp) break;
float s[2][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 4; ks++) mma16(s[mt], ka[mt][ks], qb[n][ks][0], qb[n][ks][1]);
}
const bool edge = (kb + 32 > qp + 1) || (kb + 32 > kw1);
float sum0 = 0.f, sum1 = 0.f;
if (!edge) {
float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, m));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, m));
}
float nm0 = fmaxf(m_[n][0], mx0 * sl2), nm1 = fmaxf(m_[n][1], mx1 * sl2);
if (__any_sync(0xffffffffu, nm0 > m_[n][0] || nm1 > m_[n][1])) {
float c0 = ex2(m_[n][0] - nm0), c1 = ex2(m_[n][1] - nm1);
l_[n][0] *= c0; l_[n][1] *= c1;
#pragma unroll
for (int dt = 0; dt < 4; dt++) { o[n][dt][0] *= c0; o[n][dt][1] *= c1; o[n][dt][2] *= c0; o[n][dt][3] *= c1; }
m_[n][0] = nm0; m_[n][1] = nm1;
}
const float b0 = -m_[n][0], b1 = -m_[n][1];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
s[mt][0] = ex2(fmaf(s[mt][0], sl2, b0)); s[mt][1] = ex2(fmaf(s[mt][1], sl2, b1));
s[mt][2] = ex2(fmaf(s[mt][2], sl2, b0)); s[mt][3] = ex2(fmaf(s[mt][3], sl2, b1));
sum0 += s[mt][0] + s[mt][2]; sum1 += s[mt][1] + s[mt][3];
}
} else {
float mx0 = NEG, mx1 = NEG;
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
int key = kb + mt * 16 + g + hh * 8;
bool ok = key <= qp && key < kw1;
float v0 = ok ? s[mt][2 * hh] * sl2 : NEG;
float v1 = ok ? s[mt][2 * hh + 1] * sl2 : NEG;
s[mt][2 * hh] = v0; s[mt][2 * hh + 1] = v1;
mx0 = fmaxf(mx0, v0); mx1 = fmaxf(mx1, v1);
}
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, m));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, m));
}
float nm0 = fmaxf(m_[n][0], mx0), nm1 = fmaxf(m_[n][1], mx1);
float c0 = ex2(m_[n][0] - nm0), c1 = ex2(m_[n][1] - nm1);
m_[n][0] = nm0; m_[n][1] = nm1;
l_[n][0] *= c0; l_[n][1] *= c1;
#pragma unroll
for (int dt = 0; dt < 4; dt++) { o[n][dt][0] *= c0; o[n][dt][1] *= c1; o[n][dt][2] *= c0; o[n][dt][3] *= c1; }
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
float e0 = s[mt][2 * hh] <= 0.5f * NEG ? 0.f : ex2(s[mt][2 * hh] - nm0);
float e1 = s[mt][2 * hh + 1] <= 0.5f * NEG ? 0.f : ex2(s[mt][2 * hh + 1] - nm1);
s[mt][2 * hh] = e0; s[mt][2 * hh + 1] = e1;
sum0 += e0; sum1 += e1;
}
}
l_[n][0] += sum0;
l_[n][1] += sum1;
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
uint32_t pb0 = movtrans(pack_h2(s[mt][0], s[mt][1]));
uint32_t pb1 = movtrans(pack_h2(s[mt][2], s[mt][3]));
#pragma unroll
for (int dt = 0; dt < 4; dt++) mma16(o[n][dt], va[mt][dt], pb0, pb1);
}
}
}
cp_wait<0>();
if (kw0 >= hi) return;
const int R = L * G;
const int sidx = split * NSUB + sub;
const size_t base = (((size_t)b * p.hkv + kvh) * p.splits + sidx) * R;
#pragma unroll
for (int n = 0; n < NT; n++) {
const int j = tg * NT + n;
if (j >= L) break;
float l0 = l_[n][0], l1 = l_[n][1];
#pragma unroll
for (int m = 4; m < 32; m <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, m);
l1 += __shfl_xor_sync(0xffffffffu, l1, m);
}
int r0 = j * G + 2 * t, r1 = r0 + 1;
float4* d0 = reinterpret_cast<float4*>(p.part_o + (base + r0) * D + 8 * g);
float4* d1 = reinterpret_cast<float4*>(p.part_o + (base + r1) * D + 8 * g);
d0[0] = make_float4(o[n][0][0], o[n][1][0], o[n][2][0], o[n][3][0]);
d0[1] = make_float4(o[n][0][2], o[n][1][2], o[n][2][2], o[n][3][2]);
d1[0] = make_float4(o[n][0][1], o[n][1][1], o[n][2][1], o[n][3][1]);
d1[1] = make_float4(o[n][0][3], o[n][1][3], o[n][2][3], o[n][3][3]);
if (g == 0) {
reinterpret_cast<float2*>(p.part_ml)[base + r0] = make_float2(m_[n][0], l0);
reinterpret_cast<float2*>(p.part_ml)[base + r1] = make_float2(m_[n][1], l1);
}
}
}

void attention_full(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor page_table,
torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t subchunk,
int64_t nsplit, int64_t s_tot, double qk_factor, double sm_scale) {
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions = nullptr;
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.page_table = page_table.data_ptr<int>();
p.seq_lens = seq_lens.data_ptr<int>();
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.part_o = part_o.data_ptr<float>();
p.part_ml = part_ml.data_ptr<float>();
p.B = B; p.L = L; p.hq = hq; p.hkv = hkv; p.page = page; p.max_pages = page_table.size(1);
p.window = 0; p.chunk = subchunk; p.splits = s_tot; p.s_tot = s_tot;
p.rope_theta = 0.f; p.qk_factor = qk_factor; p.sm_scale = sm_scale;
auto stream = at::cuda::getCurrentCUDAStream();
int smem = (L == 1 ? 4 : 2) * FST * FSTAGE_B;
dim3 grid(nsplit, B, hkv / 2);
if (L == 1) {
static bool init = false;
if (!init) { cudaFuncSetAttribute(full_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
full_kernel<1><<<grid, 256, smem, stream>>>(p);
} else {
static bool init = false;
if (!init) { cudaFuncSetAttribute(full_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
full_kernel<4><<<grid, 256, smem, stream>>>(p);
}
dim3 cgrid(hq, B * L);
combine_kernel<<<cgrid, 256, 0, stream>>>(p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}







#define VST 8
__device__ __forceinline__ uint32_t f2_e4m3(float lo, float hi) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__global__ void __launch_bounds__(256, 2) verify_kernel(Params p) {
const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int hl = warp & 1, mt = warp >> 1;
const int kvh = pair * 2 + hl;
const int L = p.L;
const int seq = p.seq_lens[b];
const int hi = seq + L;
const int lo = p.window ? max(0, seq - p.window + 1) : 0;
const int k0 = lo + split * p.chunk;
const int k1 = min(hi, k0 + p.chunk);
if (k0 >= hi) return;
const int qkv_w = (2 * p.hq + 2 * p.hkv) * D;
const int rowb = p.hkv * D;

__shared__ __align__(16) __half qs[2][8 * G * D];
extern __shared__ __align__(16) uint8_t ring[];
const float kscale = *p.k_scale, vscale = *p.v_scale;

__shared__ float2 rsc[8][32];
if (p.rope_theta > 0.f && warp < L) {
const float inv = 1.f / powf(p.rope_theta, (float)(2 * lane) / D);
float sn, cs;
rope_sincos((float)p.positions[b * L + warp] * inv, &sn, &cs);
rsc[warp][lane] = make_float2(cs, sn);
}
__syncthreads();

float2 xpre[16];
float ppre[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
const int row = warp + 8 * i;
const int hh = row / (L * G), rr = row % (L * G), j = rr / G, h = rr % G;
if (row < 2 * L * G) {
xpre[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
p.qkv + (size_t)(b * L + j) * qkv_w + ((pair * 2 + hh) * G + h) * D + 2 * lane));
ppre[i] = p.rope_theta > 0.f ? (float)p.positions[b * L + j] : 0.f;
}
}
#pragma unroll
for (int i = 0; i < 16; i++) {
const int row = warp + 8 * i;
if (row >= 2 * L * G) break;
int hh = row / (L * G), rr = row % (L * G);
float2 x = xpre[i];
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
float a = x.x * r, c = x.y * r;
if (p.rope_theta > 0.f) {
const float2 r2 = rsc[rr / G][lane];
float a2 = a * r2.x - c * r2.y, c2 = a * r2.y + c * r2.x; a = a2; c = c2;
}
*reinterpret_cast<__half2*>(&qs[hh][rr * D + 2 * lane]) = __floats2half2_rn(a, c);
}
if (k1 > seq) {
for (int row = warp; row < 2 * L; row += 8) {
int hh = row / L, j = row % L;
int kv = pair * 2 + hh;
const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * qkv_w + (p.hq + kv) * D;
float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane));
float ss = x.x * x.x + x.y * x.y;
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
float r = rsqrtf(ss * (1.f / D) + 1e-5f);
float a = x.x * r, c = x.y * r;
if (p.rope_theta > 0.f) {
const float2 r2 = rsc[j][lane];
float a2 = a * r2.x - c * r2.y, c2 = a * r2.y + c * r2.x; a = a2; c = c2;
}
size_t rowoff = (size_t)p.cache_loc[b * L + j] * rowb + kv * D;
p.kc[rowoff + 2 * lane] = to_e4m3(a / kscale);
p.kc[rowoff + 2 * lane + 1] = to_e4m3(c / kscale);
float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + p.hkv * D + 2 * lane));
p.vc[rowoff + 2 * lane] = to_e4m3(v.x / vscale);
p.vc[rowoff + 2 * lane + 1] = to_e4m3(v.y / vscale);
}
__threadfence();
}
__syncthreads();


uint32_t qa[4][4];
{
const __half* q0 = qs[hl] + ((2 * mt) * G + g) * D;
const __half* q1 = q0 + G * D;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint2 x0 = *reinterpret_cast<const uint2*>(q0 + 16 * ks + 4 * t);
uint2 x1 = *reinterpret_cast<const uint2*>(q1 + 16 * ks + 4 * t);
qa[ks][0] = x0.x; qa[ks][1] = x1.x; qa[ks][2] = x0.y; qa[ks][3] = x1.y;
}
}
const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
const int qp0 = seq + 2 * mt, qp1 = qp0 + 1;
float m0 = NEG, m1 = NEG, l0 = 0.f, l1 = 0.f;
float o[8][4];
#pragma unroll
for (int nt = 0; nt < 8; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;

const int ntile = (k1 - k0 + 31) / 32;
const int* pt = p.page_table + (size_t)b * p.max_pages;
auto rowof = [&](int it) -> int {
int pos = k0 + it * 32 + lane;
if (it >= ntile || pos >= k1) return -1;
return p.page == 1 ? pt[pos] : pt[pos / p.page] * p.page + pos % p.page;
};
int nrow = rowof(0);
auto issue = [&](int it) {
if (it < ntile) {
int myrow = nrow;
nrow = rowof(it + 1);
uint8_t* stg = ring + (it % VST) * FSTAGE_B;
#pragma unroll
for (int i = 0; i < 2; i++) {
const int P = i * 256 + tid;
const int key = (P >> 3) & 31, mat = P >> 8, piece = P & 7;
int row = __shfl_sync(0xffffffffu, myrow, key);
bool valid = row >= 0;
const uint8_t* src = (mat ? p.vc : p.kc) + (size_t)(valid ? row : 0) * rowb + pair * 2 * D + piece * 16;
cp16(stg + mat * 32 * FR + key * FR + piece * 16, src, valid);
}
}
cp_commit();
};
#pragma unroll
for (int s = 0; s < VST - 1; s++) issue(s);

for (int it = 0; it < ntile; it++) {
cp_wait<VST - 2>();
__syncthreads();
issue(it + VST - 1);
const uint8_t* kt = ring + (it % VST) * FSTAGE_B + hl * D;
const uint8_t* vt = kt + 32 * FR;
const int kb = k0 + it * 32;

float s[4][4];
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint8_t* kr = kt + (8 * j + g) * FR + 4 * t;
s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint32_t b0, b1;
fp8x4_h2(*reinterpret_cast<const uint32_t*>(kr + 16 * ks), b0, b1);
mma16(s[j], qa[ks], b0, b1);
}
}

uint32_t vb[2][8][2];
#pragma unroll
for (int ks = 0; ks < 2; ks++)
#pragma unroll
for (int pr = 0; pr < 2; pr++) {
const int ka = 16 * ks + 8 * pr + 2 * t;
uint2 wa = *reinterpret_cast<const uint2*>(vt + ka * FR + 8 * g);
uint2 wb = *reinterpret_cast<const uint2*>(vt + (ka + 1) * FR + 8 * g);
uint32_t x;
x = prmt(wa.x, wb.x, 0x5140); fp8x4_h2(x, vb[ks][0][pr], vb[ks][1][pr]);
x = prmt(wa.x, wb.x, 0x7362); fp8x4_h2(x, vb[ks][2][pr], vb[ks][3][pr]);
x = prmt(wa.y, wb.y, 0x5140); fp8x4_h2(x, vb[ks][4][pr], vb[ks][5][pr]);
x = prmt(wa.y, wb.y, 0x7362); fp8x4_h2(x, vb[ks][6][pr], vb[ks][7][pr]);
}

const bool edge = (kb + 32 > qp0 + 1) || (kb + 32 > k1) || (p.window && kb <= qp1 - p.window);
float sum0 = 0.f, sum1 = 0.f;
if (!edge) {
float mx0 = s[0][0], mx1 = s[0][2];
#pragma unroll
for (int j = 0; j < 4; j++) {
mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
float nm0 = fmaxf(m0, mx0 * sl2), nm1 = fmaxf(m1, mx1 * sl2);
if (__any_sync(0xffffffffu, nm0 > m0 || nm1 > m1)) {
float c0 = ex2(m0 - nm0), c1 = ex2(m1 - nm1);
l0 *= c0; l1 *= c1;
#pragma unroll
for (int nt = 0; nt < 8; nt++) { o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1; }
m0 = nm0; m1 = nm1;
}
const float b0 = -m0, b1 = -m1;
#pragma unroll
for (int j = 0; j < 4; j++) {
s[j][0] = ex2(fmaf(s[j][0], sl2, b0)); s[j][1] = ex2(fmaf(s[j][1], sl2, b0));
s[j][2] = ex2(fmaf(s[j][2], sl2, b1)); s[j][3] = ex2(fmaf(s[j][3], sl2, b1));
sum0 += s[j][0] + s[j][1]; sum1 += s[j][2] + s[j][3];
}
} else {
float mx0 = NEG, mx1 = NEG;
#pragma unroll
for (int j = 0; j < 4; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
int key = kb + 8 * j + 2 * t + e;
bool ok0 = key <= qp0 && key < k1 && (!p.window || key > qp0 - p.window);
bool ok1 = key <= qp1 && key < k1 && (!p.window || key > qp1 - p.window);
float v0 = ok0 ? s[j][e] * sl2 : NEG;
float v1 = ok1 ? s[j][2 + e] * sl2 : NEG;
s[j][e] = v0; s[j][2 + e] = v1;
mx0 = fmaxf(mx0, v0); mx1 = fmaxf(mx1, v1);
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
float c0 = ex2(m0 - nm0), c1 = ex2(m1 - nm1);
m0 = nm0; m1 = nm1;
l0 *= c0; l1 *= c1;
#pragma unroll
for (int nt = 0; nt < 8; nt++) { o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1; }
#pragma unroll
for (int j = 0; j < 4; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
float e0 = s[j][e] <= 0.5f * NEG ? 0.f : ex2(s[j][e] - nm0);
float e1 = s[j][2 + e] <= 0.5f * NEG ? 0.f : ex2(s[j][2 + e] - nm1);
s[j][e] = e0; s[j][2 + e] = e1;
sum0 += e0; sum1 += e1;
}
}
l0 += sum0;
l1 += sum1;

#pragma unroll
for (int ks = 0; ks < 2; ks++) {
uint32_t pa[4];
pa[0] = pack_h2(s[2 * ks][0], s[2 * ks][1]);
pa[1] = pack_h2(s[2 * ks][2], s[2 * ks][3]);
pa[2] = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
pa[3] = pack_h2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
#pragma unroll
for (int nt = 0; nt < 8; nt++) mma16(o[nt], pa, vb[ks][nt][0], vb[ks][nt][1]);
}
}
cp_wait<0>();
l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
const int R = L * G;
const size_t base = (((size_t)b * p.hkv + kvh) * p.splits + split) * R;
const int r0 = (2 * mt) * G + g, r1 = r0 + G;

float* d0 = p.part_o + (base + r0) * D + 16 * t;
float* d1 = p.part_o + (base + r1) * D + 16 * t;
#pragma unroll
for (int e = 0; e < 2; e++) {
reinterpret_cast<float4*>(d0 + 8 * e)[0] = make_float4(o[0][e], o[1][e], o[2][e], o[3][e]);
reinterpret_cast<float4*>(d0 + 8 * e)[1] = make_float4(o[4][e], o[5][e], o[6][e], o[7][e]);
reinterpret_cast<float4*>(d1 + 8 * e)[0] = make_float4(o[0][2 + e], o[1][2 + e], o[2][2 + e], o[3][2 + e]);
reinterpret_cast<float4*>(d1 + 8 * e)[1] = make_float4(o[4][2 + e], o[5][2 + e], o[6][2 + e], o[7][2 + e]);
}
if (t == 0) {
reinterpret_cast<float2*>(p.part_ml)[base + r0] = make_float2(m0, l0);
reinterpret_cast<float2*>(p.part_ml)[base + r1] = make_float2(m1, l1);
}
}

void attention_verify(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t chunk,
int64_t nsplit, double rope_theta, double qk_factor, double sm_scale) {
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions = positions.data_ptr<int64_t>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.page_table = page_table.data_ptr<int>();
p.seq_lens = seq_lens.data_ptr<int>();
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.part_o = part_o.data_ptr<float>();
p.part_ml = part_ml.data_ptr<float>();
p.B = B; p.L = L; p.hq = hq; p.hkv = hkv; p.page = page; p.max_pages = page_table.size(1);
p.window = window; p.chunk = chunk; p.splits = nsplit; p.s_tot = nsplit;
p.rope_theta = rope_theta; p.qk_factor = qk_factor; p.sm_scale = sm_scale;
auto stream = at::cuda::getCurrentCUDAStream();
int smem = VST * FSTAGE_B;
static bool init = false;
if (!init) { cudaFuncSetAttribute(verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
verify_kernel<<<dim3(nsplit, B, hkv / 2), 256, smem, stream>>>(p);
combine_kernel<<<dim3(hq, B * L), 256, 0, stream>>>(p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

void attention(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t chunk,
int64_t splits, int64_t s_tot, double rope_theta, double qk_factor, double sm_scale, torch::Tensor counter) {
Params p;
p.counter = nullptr;
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions = positions.data_ptr<int64_t>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.page_table = page_table.data_ptr<int>();
p.seq_lens = seq_lens.data_ptr<int>();
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.part_o = part_o.data_ptr<float>();
p.part_ml = part_ml.data_ptr<float>();
p.B = B; p.L = L; p.hq = hq; p.hkv = hkv; p.page = page; p.max_pages = page_table.size(1);
p.window = window; p.chunk = chunk; p.splits = splits; p.s_tot = s_tot;
p.rope_theta = rope_theta; p.qk_factor = qk_factor; p.sm_scale = sm_scale;
auto stream = at::cuda::getCurrentCUDAStream();
int smem = NSTAGE * 2 * STAGE_KEYS * RS;
dim3 grid(hkv / 2, splits, B);
if (L == 1) {
static bool init = false;
if (!init) { cudaFuncSetAttribute(attn_kernel<1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
attn_kernel<1, 4><<<grid, 256, smem, stream>>>(p);
} else {
static bool init = false;
if (!init) { cudaFuncSetAttribute(attn_kernel<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
attn_kernel<2, 1><<<grid, 256, smem, stream>>>(p);
}
dim3 cgrid(hq, B * L);
combine_kernel<<<cgrid, 256, 0, stream>>>(p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
"""

A_CPP_SRC = r"""
void attention_verify(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                      torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                      int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t chunk,
                      int64_t nsplit, double rope_theta, double qk_factor, double sm_scale);
void attention_full(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                    torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                    int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t subchunk,
                    int64_t nsplit, int64_t s_tot, double qk_factor, double sm_scale);
void pre(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
         torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, int64_t hq, int64_t hkv, double rope_theta);
void attention(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
               torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
               torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
               int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t chunk,
               int64_t splits, int64_t s_tot, double rope_theta, double qk_factor, double sm_scale, torch::Tensor counter);
void lean_prepare(double rope_theta);
"""

A__ext = _bg_load(name="okc_attn_v27_prev_pdla", cpp_sources=A_CPP_SRC, cuda_sources=A_CUDA_SRC, functions=["attention", "pre", "attention_full", "attention_verify", "lean_prepare"],
                   extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)

A__SMS = torch.cuda.get_device_properties(0).multi_processor_count

A__COUNTER = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")


def A__plan(B, L, hkv, keys_max):
    target = 2 * A__SMS
    splits = max(1, -(-target // (B * hkv // 2)))
    chunk = -(-keys_max // splits)
    chunk = max(128, -(-chunk // 128) * 128)
    splits = -(-keys_max // chunk)
    return chunk, splits


def A__fa3_path(data):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], 64
    T = B * L
    qkv = data["qkv"].view(T, -1)
    q8 = torch.empty((T, hq, d), dtype=torch.float8_e4m3fn, device=qkv.device)
    A__ext.pre(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
             data["v_scale"], q8, hq, hkv, float(cfg["rope_theta"]))
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(B, hkv))
    pt = data["page_table"]
    if not window and cfg["page_size"] == 1 and FX_use(B, T, L, pt.shape[1]) and CNGN_use(B, T, L, pt.shape[1], True):

        return CNGN_attn(data, cfg, q8, qkv[:, (hq + 2 * hkv) * d:], B, L).view(B, L, hq * d)
    elif not window and cfg["page_size"] == 1 and FX_use(B, T, L, pt.shape[1]):

        S = pt.shape[1]
        kd8 = torch.empty((B * S, hkv * d), dtype=torch.uint8, device=q8.device)
        vd8 = torch.empty((B * S, hkv * d), dtype=torch.uint8, device=q8.device)
        kvs_m = KVS_mod(B, T, L, S)
        fxs = FXS__PLANS.get((B, T, L, S))
        fxs_m = FXS__ext.mod() if fxs is not None else None
        vg = VCMP_gather() if fxs_m is not None and VCMP__ON[0] else None
        if fxs_m is not None and VCMP__ON[0] and vg is None:
            fxs_m = None
        if vg is not None:
            vg.kv_gather_vt_launch(data["k_cache"], data["v_cache"], pt.contiguous(), kd8, vd8.view(B, hkv * d, S))
            vv = vd8.view(torch.float8_e4m3fn).view(B, hkv, d, S).permute(0, 3, 1, 2)
        else:
            if kvs_m is None:
                KVG__ext.kv_gather_launch(data["k_cache"], data["v_cache"], pt.contiguous(), kd8, vd8)
            vv = vd8.view(torch.float8_e4m3fn).view(B, S, hkv, d)
        if fxs_m is not None:
            o = fxs_m.fx_dense_fwd_list_ng(q8, kd8.view(torch.float8_e4m3fn).view(B, S, hkv, d), vv,
                                           data["cache_seqlens"], data["cu_seqlens_q"], data["k_scale"].reshape(1).float(),
                                           data["v_scale"].reshape(1).float(), cfg["sm_scale"] * cfg["qk_scale_factor"], L, fxs[0], fxs[1], fxs[2],
                                           qkv[:, (hq + 2 * hkv) * d:])
            return o.view(B, L, hq * d)
        elif kvs_m is not None:
            out = KVS_attn(kvs_m, data, cfg, q8, kd8, vd8, B, L, S)
        else:
            out = FX__ext.mod().fx_dense_fwd(q8, kd8.view(torch.float8_e4m3fn).view(B, S, hkv, d), vd8.view(torch.float8_e4m3fn).view(B, S, hkv, d),
                                             data["cache_seqlens"], data["cu_seqlens_q"], data["k_scale"].reshape(1).float(),
                                             data["v_scale"].reshape(1).float(), cfg["sm_scale"] * cfg["qk_scale_factor"], L)
    elif not window and L >= 8192 and B == 1 and cfg["page_size"] == 1 and pt.shape[1] >= 32768 + L:

        S = pt.shape[1]
        kd8 = torch.empty((S, hkv * d), dtype=torch.uint8, device=q8.device)
        vd8 = torch.empty((S, hkv * d), dtype=torch.uint8, device=q8.device)
        KVG__ext.kv_gather_launch(data["k_cache"], data["v_cache"], pt.contiguous(), kd8, vd8)
        kd = kd8.view(torch.float8_e4m3fn).view(1, S, hkv, d)
        vd = vd8.view(torch.float8_e4m3fn).view(1, S, hkv, d)
        out = flash_attn_with_kvcache(q=q8, k_cache=kd, v_cache=vd, cache_seqlens=data["cache_seqlens"],
                                      cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=L,
                                      softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                      window_size=(-1, -1), **descale)
    elif cfg["page_size"] == 1 and CNG_use(B, T, L, pt.shape[1], (window - 1) if window else -1):

        cngs = CNGS__PLANS.get((B, T, L, pt.shape[1], (window - 1) if window else -1))
        cngs_m = CNGS__ext.mod() if cngs is not None else None
        if cngs_m is not None:
            o = cngs_m.fxp_attn_ng_list(q8, data["k_cache"], data["v_cache"], pt.contiguous(), data["cache_seqlens"], data["cu_seqlens_q"],
                                        data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float(),
                                        cfg["sm_scale"] * cfg["qk_scale_factor"], L, (window - 1) if window else -1,
                                        qkv[:, (hq + 2 * hkv) * d:], 1e-5, cngs[0], cngs[1], cngs[2], 2)
        else:
            o = CNG__ext.mod().fxp_attn_ng(q8, data["k_cache"], data["v_cache"], pt.contiguous(), data["cache_seqlens"], data["cu_seqlens_q"],
                                           data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float(),
                                           cfg["sm_scale"] * cfg["qk_scale_factor"], L, (window - 1) if window else -1,
                                           qkv[:, (hq + 2 * hkv) * d:], 1e-5,
                                           data["scheduler_metadata"] if data["scheduler_metadata"] is not None else _cng_empty_i32(q8.device))
        return o.view(B, L, hq * d)
    elif window and cfg["page_size"] == 1 and FL_use(B, T, L, pt.shape[1], window - 1):

        fls = FLS__PLANS.get((B, T, L, pt.shape[1], window - 1))
        fls_m = FLS__ext.mod() if fls is not None else None
        if fls_m is not None:
            out = fls_m.fl_local_fwd_list(q8, data["k_cache"], data["v_cache"], pt.contiguous(), data["cache_seqlens"], data["cu_seqlens_q"],
                                          data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float(),
                                          cfg["sm_scale"] * cfg["qk_scale_factor"], L, window - 1, fls[0], fls[1], fls[2])
        else:
            out = FL__ext.mod().fl_local_fwd(q8, data["k_cache"], data["v_cache"], pt.contiguous(), data["cache_seqlens"], data["cu_seqlens_q"],
                                             data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float(),
                                             cfg["sm_scale"] * cfg["qk_scale_factor"], L, window - 1)
    elif not window and cfg["page_size"] == 1 and CNGN_use(B, T, L, pt.shape[1]):

        return CNGN_attn(data, cfg, q8, qkv[:, (hq + 2 * hkv) * d:], B, L).view(B, L, hq * d)
    else:
      out = flash_attn_with_kvcache(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                                  cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=L,
                                  softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                  window_size=(window - 1, 0) if window else (-1, -1),
                                  scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(T, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5, has_norm=True)
    return o.view(B, L, hq * d)


def A__full_path(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    pt = data["page_table"]
    keys_max = pt.shape[1] * page
    nsub = 4 if L == 1 else 2
    ctas = B * (hkv // 2)
    nsplit = max(1, A__SMS // ctas)
    sub = -(-keys_max // (nsplit * nsub))
    sub = -(-sub // 32) * 32
    nsplit = -(-keys_max // (sub * nsub))
    s_tot = nsplit * nsub
    dev = data["qkv"].device
    R = L * 8
    part_o = torch.empty((B, hkv, s_tot, R, 64), dtype=torch.float32, device=dev)
    part_ml = torch.empty((B, hkv, s_tot, R, 2), dtype=torch.float32, device=dev)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    A__ext.attention_full(data["qkv"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"], data["v_cache"],
                        data["k_scale"], data["v_scale"], part_o, part_ml, out, B, L, hq, hkv, page, sub, nsplit,
                        s_tot, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
    return out


A_VERIFY_SLIDING = False
A_USE_VERIFY_KERNEL = False


def A__verify_path(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    cap = pt.shape[1] * page
    keys_max = min(cap, window + L - 1) if window else cap
    ctas = B * (hkv // 2)
    nsplit = max(1, (2 * A__SMS) // ctas)
    chunk = -(-keys_max // nsplit)
    chunk = max(32, -(-chunk // 32) * 32)
    nsplit = -(-keys_max // chunk)
    dev = data["qkv"].device
    R = L * 8
    part_o = torch.empty((B, hkv, nsplit, R, 64), dtype=torch.float32, device=dev)
    part_ml = torch.empty((B, hkv, nsplit, R, 2), dtype=torch.float32, device=dev)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    A__ext.attention_verify(data["qkv"], data["positions"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"],
                          data["v_cache"], data["k_scale"], data["v_scale"], part_o, part_ml, out, B, L, hq, hkv,
                          page, window, chunk, nsplit, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]),
                          float(cfg["sm_scale"]))
    return out


def A__use_mine(cfg):
    if cfg["q_len"] != 1:
        return False
    return bool(cfg["window"]) or cfg["batch"] == 1


def A__md_side(data, cfg):
    """MD-SIDE: FA3 scheduler metadata for the paged prefill FA3 call, or None if this call doesn't take that path. Shape/config keys only."""
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    if data["scheduler_metadata"] is not None:
        return None
    if not window and L == 1 and hkv % 2 == 0:
        return None
    if L == 8 and hkv % 2 == 0 and window and A_VERIFY_SLIDING:
        return None
    if A__use_mine(cfg):
        return None
    if not window and L >= 8192 and B == 1 and page == 1 and pt.shape[1] >= 32768 + L:
        return None
    if not window and page == 1 and FX_use(B, B * L, L, pt.shape[1]):
        return None
    from sgl_kernel.flash_attn import get_scheduler_metadata
    return get_scheduler_metadata(batch_size=B, max_seqlen_q=L, max_seqlen_k=pt.shape[1] * page, num_heads=hq, num_heads_k=hkv, headdim=64,
                                  cache_seqlens=data["cache_seqlens"], qkv_dtype=torch.float8_e4m3fn, cu_seqlens_q=data["cu_seqlens_q"],
                                  page_size=page, causal=True, window_size=(window - 1, 0) if window else (-1, -1), num_splits=0)


def A_kernel_fn(data):
    cfg = data["config"]
    if not cfg["window"] and cfg["q_len"] == 1 and cfg["num_kv_heads"] % 2 == 0:
        return A__full_path(data)
    if cfg["q_len"] == 8 and cfg["num_kv_heads"] % 2 == 0 and cfg["window"] and A_VERIFY_SLIDING:
        return A__verify_path(data)
    if not A__use_mine(cfg):
        return A__fa3_path(data)
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    window = cfg["window"]
    pt = data["page_table"]
    cap = pt.shape[1] * page
    keys_max = min(cap, window + L - 1) if window else cap
    chunk, splits = A__plan(B, L, hkv, keys_max)
    s_tot = splits
    dev = data["qkv"].device
    R = L * 8
    part_o = torch.empty((B, hkv, s_tot, R, 64), dtype=torch.float32, device=dev)
    part_ml = torch.empty((B, hkv, s_tot, R, 2), dtype=torch.float32, device=dev)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    A__ext.attention(data["qkv"], data["positions"], data["cache_loc"], pt, data["seq_lens"],
                   data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], part_o, part_ml, out,
                   B, L, hq, hkv, page, window, chunk, splits, s_tot, float(cfg["rope_theta"]),
                   float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), A__COUNTER)
    return out



"""Routed experts, NVFP4 weights, BF16 activations: custom grouped GEMV path for small batches.

Small batches (<= 64 tokens): four kernels
  route   : per-expert token lists (slots), zero the norm accumulators
  gemm1   : h = x @ W13^T for each (expert, 16 gate rows + 16 up rows) unit; SiLU(gate)*up -> inter (bf16)
  gemm2   : y = inter @ W2^T per (expert, 16 output rows); y (bf16) and sum of squares of y*(1+w)
  combine : out[t] = sum_k w_k * rmsnorm(y_k * (1+w))
Weights are repacked in prepare() so each lane's mma.m16n8k16 A fragment for 4 k-steps is one
16-byte load; E2M1 -> BF16 by bit placement (exponent offset folded into the scales and the
FP32 epilogue), E4M3 block scales -> BF16 by bit placement. Larger batches use SGLang's Marlin
path for now.
"""

from typing import TypedDict
import types

import torch
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline

M_N_EXPERTS = 256
M_TOP_K = 8
M_LOCAL = 32
M_H = 4096
M_I = 4096
M_NT = 16
M_SMALL_MAX = 64
M_BIG_MAX = 16384

M_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>











#ifndef NTOK
#define NTOK 16
#endif
#ifndef CW
#define CW 16
#endif
#ifndef STAGES
#define STAGES 4
#endif
#ifndef L2PF_BYTES
#define L2PF_BYTES (0u)
#endif
#define NE 32
#define KGROUPS 64
#define UNITS 256
#define XS_STRIDE (4096 + 8)
#define MAXN 512
#define STAGE_BYTES (CW * 1152)

struct Params {
const uint8_t* w1p; const uint8_t* w2p;
const __nv_bfloat16* x; const int* ids; const float* wts;
const float* gs1; const float* gs2; const __nv_bfloat16* nw;
float* hbuf; float* ybuf; __nv_bfloat16* out;
unsigned int* bar;
int M; int local_start;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t fp4pair(uint32_t q) { return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u); }
__device__ __forceinline__ uint32_t scale2(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return v * 16u + 0x6C006C00u;
}

__device__ __forceinline__ uint32_t imul(uint32_t a, uint32_t b) { uint32_t r; asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imulhi(uint32_t a, uint32_t b) { uint32_t r; asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }

__device__ __forceinline__ void dq4(uint32_t w, uint32_t scg, uint32_t sc8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
a0 = hmul2(w & M0, scg);
a1 = hmul2(imul(w, 8u) & M0, sc8);
a2 = hmul2(imul(w, 64u) & M0, scg);
uint32_t t = (imul(w, 2u) & 0x80008000u) | (imulhi(w, 1u << 29) & 0x01800180u) | (imulhi(w, 1u << 25) & 0x00400040u);
a3 = hmul2(t, sc8);
}
__device__ __forceinline__ uint32_t scale2m(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return imad(v, 16u, 0x6C006C00u);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void l2_prefetch(const void* src, uint32_t bytes) {
uint64_t pol = pol_last();
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(CW * 32)); }

struct Route {
int cnt[NE];
int off[NE + 1];
int base[NE + 1];
int slot_tok[MAXN];
float slot_w[MAXN];
int tok_slot[MAXN];
int wcnt[MAXN / 32][NE];
};


__device__ __forceinline__ void split(long long total, long long& a, long long& b) {
a = total * blockIdx.x / gridDim.x;
b = total * (blockIdx.x + 1) / gridDim.x;
}

__device__ __forceinline__ void find_seg(const Route& R, long long i0, long long b, int& e, int& ch,
long long& i1, long long& unit0) {
int u = (int)(i0 / KGROUPS);
e = 0;
while (e < NE - 1 && R.base[e + 1] <= u) e++;
ch = (u - R.base[e]) / UNITS;
unit0 = (long long)(R.base[e] + ch * UNITS);
long long seg_end = (unit0 + UNITS) * KGROUPS;
i1 = b < seg_end ? b : seg_end;
}

template <int TILES>
__device__ __forceinline__ void produce(const Route& R, const uint8_t* wp, uint8_t* ring, uint64_t* full,
uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * ITEM;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW - 1) / CW;
const uint8_t* src = wp + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * ITEM;
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
mbar_wait(empty + s, ((id / STAGES) & 1) ^ 1);
uint32_t bytes = min(CW, nitems - c * CW) * ITEM;
mbar_expect_tx(full + s, bytes);
bulk_g2s(ring + s * STAGE_BYTES, src + (long long)c * CHUNK, bytes, full + s, TILES == 2 ? pol_first() : pol_first());
}
chunk_id += nchunks;
i0 = i1;
}
}

template <int TILES>
__device__ __forceinline__ void consume(const Route& R, const Params& P, __nv_bfloat16* xs, uint8_t* ring,
uint64_t* full, uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * ITEM;
constexpr int OUTW = TILES * 4096;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
float* outbuf = TILES == 2 ? P.hbuf : P.ybuf;
const float* gscale = TILES == 2 ? P.gs1 : P.gs2;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nt = min(NTOK, R.cnt[e] - ch * NTOK);
int slot0 = R.off[e] + ch * NTOK;
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW - 1) / CW;
consumer_sync();
for (int idx = threadIdx.x; idx < nt * 512; idx += CW * 32) {
int r = idx >> 9, c8 = (idx & 511) * 8;
uint4 v;
if (TILES == 2) {
v = *reinterpret_cast<const uint4*>(P.x + (size_t)R.slot_tok[slot0 + r] * 4096 + c8);
} else {
const float* hr = P.hbuf + (size_t)(slot0 + r) * 8192;
float4 g0 = __ldcg(reinterpret_cast<const float4*>(hr + c8)), g1 = __ldcg(reinterpret_cast<const float4*>(hr + c8 + 4));
float4 u0 = __ldcg(reinterpret_cast<const float4*>(hr + 4096 + c8)), u1 = __ldcg(reinterpret_cast<const float4*>(hr + 4100 + c8));
float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
float uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
__nv_bfloat16* vb = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
for (int k = 0; k < 8; k++) {
float hg = __bfloat162float(__float2bfloat16(gg[k]));
float hu = __bfloat162float(__float2bfloat16(uu[k]));
vb[k] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
}
*reinterpret_cast<uint4*>(xs + r * XS_STRIDE + c8) = v;
}
consumer_sync();
const int ntiles = (nt + 7) >> 3;
float acc[TILES][2][4];
#pragma unroll
for (int T = 0; T < TILES; T++)
#pragma unroll
for (int nn = 0; nn < 2; nn++) acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
const float gs = gscale[e];
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
int it = c * CW + warp;
mbar_wait(full + s, (id / STAGES) & 1);
if (it < nitems) {
long long gi = i0 + it;
int kg = (int)(gi & (KGROUPS - 1));
const uint8_t* st = ring + s * STAGE_BYTES + warp * ITEM;
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int T = 0; T < TILES; T++) {
w[T] = *reinterpret_cast<const uint4*>(st + T * 512 + lane * 16);
sg[T] = *reinterpret_cast<const uint32_t*>(st + TILES * 512 + T * 64 + g * 4);
s8[T] = *reinterpret_cast<const uint32_t*>(st + TILES * 512 + T * 64 + (g + 8) * 4);
}
const __nv_bfloat16* xrow = xs + g * XS_STRIDE + kg * 64 + 2 * t;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint32_t b00 = *reinterpret_cast<const uint32_t*>(xrow + ks * 16);
uint32_t b01 = *reinterpret_cast<const uint32_t*>(xrow + ks * 16 + 8);
uint32_t b10 = 0, b11 = 0;
if (ntiles > 1) {
b10 = *reinterpret_cast<const uint32_t*>(xrow + 8 * XS_STRIDE + ks * 16);
b11 = *reinterpret_cast<const uint32_t*>(xrow + 8 * XS_STRIDE + ks * 16 + 8);
}
#pragma unroll
for (int T = 0; T < TILES; T++) {
uint32_t ws = ks == 0 ? w[T].x : ks == 1 ? w[T].y : ks == 2 ? w[T].z : w[T].w;
uint32_t scg = scale2m(sg[T], ks), sc8 = scale2m(s8[T], ks);
uint32_t a0, a1, a2, a3;
dq4(ws, scg, sc8, a0, a1, a2, a3);
mma16816(acc[T][0], a0, a1, a2, a3, b00, b01);
if (ntiles > 1) mma16816(acc[T][1], a0, a1, a2, a3, b10, b11);
}
}
__syncwarp();
if (lane == 0) mbar_arrive(empty + s);
bool last = (kg + CW >= KGROUPS) || (it + CW >= nitems);
if (last) {
int jt = (int)(gi / KGROUPS - unit0);
int r0 = jt * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int nn = 0; nn < 2; nn++) {
if (nn < ntiles) {
int tok0 = nn * 8 + 2 * t, tok1 = tok0 + 1;
#pragma unroll
for (int T = 0; T < TILES; T++) {
float* o0 = outbuf + (size_t)(slot0 + tok0) * OUTW + T * 4096;
float* o1 = outbuf + (size_t)(slot0 + tok1) * OUTW + T * 4096;
if (tok0 < nt) { red_add(o0 + r0, acc[T][nn][0] * gs); red_add(o0 + r1, acc[T][nn][2] * gs); }
if (tok1 < nt) { red_add(o1 + r0, acc[T][nn][1] * gs); red_add(o1 + r1, acc[T][nn][3] * gs); }
acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
}
}
}
}
} else {
__syncwarp();
if (lane == 0) mbar_arrive(empty + s);
}
}
chunk_id += nchunks;
i0 = i1;
}
}


__device__ __forceinline__ void grid_barrier(unsigned int* bar) {
consumer_sync();
if (threadIdx.x == 0) {
__threadfence();

unsigned int old = atomicAdd(bar, blockIdx.x == 0 ? 257u - gridDim.x : 1u);
unsigned int target = (old / ((gridDim.x & ~0xFFu) | 0x100u) + 1) * ((gridDim.x & ~0xFFu) | 0x100u);
while (true) {
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar));
if ((int)(v - target) >= 0) break;
}
__threadfence();
}
consumer_sync();
}

__global__ void __launch_bounds__(CW * 32 + 32, 1) moe_fused(Params P) {
extern __shared__ __align__(128) uint8_t smem[];
uint64_t* full = reinterpret_cast<uint64_t*>(smem);
uint64_t* empty = full + STAGES;
Route& R = *reinterpret_cast<Route*>(smem + 128);
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 128 + ((sizeof(Route) + 127) / 128) * 128);
uint8_t* ring = reinterpret_cast<uint8_t*>(xs) + NTOK * XS_STRIDE * 2;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int n = P.M * 8;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) { mbar_init(full + s, 1); mbar_init(empty + s, CW); }
asm volatile("fence.mbarrier_init.release.cluster;");
}

if (tid < NE) R.cnt[tid] = 0;
for (int i = tid; i < (MAXN / 32) * NE; i += blockDim.x) (&R.wcnt[0][0])[i] = 0;
__syncthreads();
int my_e = -1, my_rank = 0;
if (tid < n) {
int e = P.ids[tid] - P.local_start;
if (e >= 0 && e < NE) my_e = e;
}
if (tid < ((n + 31) & ~31)) {
unsigned mask = __match_any_sync(0xffffffffu, my_e);
my_rank = __popc(mask & ((1u << lane) - 1u));
if (my_e >= 0 && my_rank == 0) R.wcnt[warp][my_e] = __popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int w = 0; w < (n + 31) / 32; w++) { int v = R.wcnt[w][tid]; R.wcnt[w][tid] = c; c += v; }
R.cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, b = 0;
for (int e = 0; e < NE; e++) {
R.off[e] = o; R.base[e] = b;
o += R.cnt[e];
b += ((R.cnt[e] + NTOK - 1) / NTOK) * UNITS;
}
R.off[NE] = o; R.base[NE] = b;
}
__syncthreads();
if (tid < n) {
if (my_e >= 0) {
int s = R.off[my_e] + R.wcnt[warp][my_e] + my_rank;
R.slot_tok[s] = tid >> 3; R.slot_w[s] = P.wts[tid]; R.tok_slot[tid] = s;
} else {
R.tok_slot[tid] = -1;
}
}
__syncthreads();

if (warp == CW) {
if (lane == 0) {

long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long cap = (long long)(L2PF_BYTES / gridDim.x) / 576;
long long i0 = a;
long long lim = a + cap < b ? a + cap : b;
while (i0 < lim) {
int e, ch; long long i1, unit0;
find_seg(R, i0, lim, e, ch, i1, unit0);
if (ch == 0) {
const uint8_t* src = P.w2p + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * 576;
long long bytes = (i1 - i0) * 576;
for (long long o = 0; o < bytes; o += 65536) l2_prefetch(src + o, (uint32_t)min(65536LL, bytes - o));
}
i0 = i1;
}
uint32_t chunk_id = 0;
produce<2>(R, P.w1p, ring, full, empty, chunk_id);
produce<1>(R, P.w2p, ring, full, empty, chunk_id);
}
return;
}
uint32_t chunk_id = 0;
consume<2>(R, P, xs, ring, full, empty, chunk_id);
grid_barrier(P.bar);
consume<1>(R, P, xs, ring, full, empty, chunk_id);
grid_barrier(P.bar);

{
const int nslots = R.off[NE];
const size_t nfl4 = (size_t)nslots * 8192 / 4;
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
for (size_t i = (size_t)blockIdx.x * (CW * 32) + tid; i < nfl4; i += (size_t)gridDim.x * (CW * 32))
reinterpret_cast<float4*>(P.hbuf)[i] = zero;
}
__shared__ float red[8][CW];
for (int tk = blockIdx.x; tk < P.M; tk += gridDim.x) {
const int c = tid * 8;
const bool act = c < 4096;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = R.tok_slot[tk * 8 + k];
float nwf[8];
float z[8][8];
float sq[8];
if (act) {
uint4 nv = *reinterpret_cast<const uint4*>(P.nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
for (int i = 0; i < 8; i++) nwf[i] = __bfloat162float(n8[i]);
}
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (act && sl[k] >= 0) {
float* yr = P.ybuf + (size_t)sl[k] * 4096 + c;
float4 y0 = __ldcg(reinterpret_cast<float4*>(yr)), y1 = __ldcg(reinterpret_cast<float4*>(yr + 4));
float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(__float2bfloat16(yv[i])) * nwf[i]; sq[k] += z[k][i] * z[k][i]; }
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
*reinterpret_cast<float4*>(yr) = zero; *reinterpret_cast<float4*>(yr + 4) = zero;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
consumer_sync();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < CW; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * R.slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
if (act) {
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(P.out + (size_t)tk * 4096 + c) = o;
}
consumer_sync();
}
}

static int g_sms = 0;
static size_t smem_bytes() {
return 128 + ((sizeof(Route) + 127) / 128) * 128 + (size_t)NTOK * XS_STRIDE * 2 + (size_t)STAGES * CW * 1152;
}

void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out) {
auto stream = at::cuda::getCurrentCUDAStream();
if (!g_sms) {
cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes());
}
Params P;
P.w1p = w1p.data_ptr<uint8_t>(); P.w2p = w2p.data_ptr<uint8_t>();
P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); P.ids = ids.data_ptr<int>(); P.wts = wts.data_ptr<float>();
P.gs1 = gs1.data_ptr<float>(); P.gs2 = gs2.data_ptr<float>();
P.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
P.hbuf = hbuf.data_ptr<float>(); P.ybuf = ybuf.data_ptr<float>();
P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
P.bar = reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
P.M = x.size(0); P.local_start = (int)local_start;
TORCH_CHECK(g_sms <= 256, "moe_fused grid barrier needs <= 256 CTAs");
moe_fused<<<g_sms, CW * 32 + 32, smem_bytes(), stream>>>(P);
}







#define BG_UNITS 8
#define BG_TOK 128
#define BG_STAGES 5
#define BG_XROW 128

#define MAXCH 2048
struct BigMeta {
int cnt[NE]; int off[NE + 1];
int nchunks; int chunk_e[MAXCH]; int chunk_tok0[MAXCH];
int nchunks2; int chunk2_e[MAXCH / 2]; int chunk2_tok0[MAXCH / 2];
};


__global__ void route_count(const int* __restrict__ ids, int n, int local_start, int* __restrict__ cur) {
__shared__ int c[NE];
if (threadIdx.x < NE) c[threadIdx.x] = 0;
__syncthreads();
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) { int e = ids[i] - local_start; if (e >= 0 && e < NE) atomicAdd(&c[e], 1); }
__syncthreads();
if (threadIdx.x < NE && c[threadIdx.x]) atomicAdd(&cur[threadIdx.x], c[threadIdx.x]);
}
__global__ void route_plan(int* __restrict__ cur, BigMeta* __restrict__ meta) {
if (threadIdx.x != 0) return;
int o = 0, nc = 0, nc2 = 0;
for (int e = 0; e < NE; e++) {
int c = cur[e];
meta->off[e] = o; meta->cnt[e] = c;
for (int t0 = 0; t0 < c && nc < MAXCH; t0 += BG_TOK) { meta->chunk_e[nc] = e; meta->chunk_tok0[nc] = t0; nc++; }
cur[e] = 0; cur[NE + e] = o;
for (int t0 = 0; t0 < c && nc2 < MAXCH / 2; t0 += 2 * BG_TOK) { meta->chunk2_e[nc2] = e; meta->chunk2_tok0[nc2] = t0; nc2++; }
o += c;
}
meta->off[NE] = o; meta->nchunks = nc; meta->nchunks2 = nc2;
}
__global__ void route_assign(const int* __restrict__ ids, const float* __restrict__ wts, int n, int local_start,
int* __restrict__ cur, int* __restrict__ slot_tok, float* __restrict__ slot_w,
int* __restrict__ tok_slot) {
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;
int e = ids[i] - local_start, s = -1;
if (e >= 0 && e < NE) {
s = atomicAdd(&cur[NE + e], 1);
slot_tok[s] = i >> 3; slot_w[s] = wts[i];
}
tok_slot[i] = s;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}


template <int TILES>
__global__ void __launch_bounds__(256, 1)
gemm_big(const uint8_t* __restrict__ wL, const __nv_bfloat16* __restrict__ xin, const int* __restrict__ slot_tok,
const BigMeta* __restrict__ meta, const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out) {
constexpr int ITEM = TILES * 576;
constexpr int WBYTES = BG_UNITS * ITEM;
constexpr int STAGE = WBYTES + BG_TOK * BG_XROW;
extern __shared__ __align__(128) uint8_t smem[];
__shared__ const __nv_bfloat16* rowp[BG_TOK];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const int ntiles_total = meta->nchunks * 32;
for (int tile = blockIdx.x; tile < ntiles_total; tile += gridDim.x) {
const int ci = tile >> 5, ug = tile & 31;
const int e = meta->chunk_e[ci], tok0 = meta->chunk_tok0[ci];
const int ntok = min(BG_TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const int nj = (ntok + 7) >> 3;
const uint8_t* wbase = wL + ((size_t)(e * 32 + ug) * 64) * WBYTES;
auto load_stage = [&](int kg) {
uint8_t* st = smem + (kg % BG_STAGES) * STAGE;
const uint8_t* src = wbase + (size_t)kg * WBYTES;
for (int c = tid; c < WBYTES / 16; c += 256) cp_async16(st + c * 16, src + c * 16);
uint8_t* xs = st + WBYTES;
for (int c = tid; c < ntok * 8; c += 256) {
int r = c >> 3, ch = c & 7;
cp_async16(xs + r * BG_XROW + ((ch ^ (r & 7)) << 4), rowp[r] + kg * 64 + ch * 8);
}
};
float acc[TILES][16][4];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int j = 0; j < 16; j++) acc[A][j][0] = acc[A][j][1] = acc[A][j][2] = acc[A][j][3] = 0.f;
__syncthreads();
if (tid < ntok) rowp[tid] = TILES == 2 ? xin + (size_t)slot_tok[slot0 + tid] * 4096 : xin + (size_t)(slot0 + tid) * 4096;
__syncthreads();
#pragma unroll
for (int s = 0; s < BG_STAGES - 1; s++) { load_stage(s); cp_commit(); }
for (int kg = 0; kg < 64; kg++) {
cp_wait<BG_STAGES - 2>();
__syncthreads();
if (kg + BG_STAGES - 1 < 64) load_stage(kg + BG_STAGES - 1);
cp_commit();
const uint8_t* st = smem + (kg % BG_STAGES) * STAGE;
const uint8_t* wi = st + warp * ITEM;
const uint8_t* xs = st + WBYTES;
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = *reinterpret_cast<const uint4*>(wi + A * 512 + lane * 16);
sg[A] = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + g * 4);
s8[A] = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + (g + 8) * 4);
}
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint32_t a[TILES][4];
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t ws = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
uint32_t scg = scale2m(sg[A], ks), sc8 = scale2m(s8[A], ks);
dq4(ws, scg, sc8, a[A][0], a[A][1], a[A][2], a[A][3]);
}
#pragma unroll
for (int jp = 0; jp < 8; jp++) {
if (2 * jp < nj) {

int mi = lane >> 3, r = (2 * jp + (mi >> 1)) * 8 + (lane & 7);
int ch = ks * 2 + (mi & 1);
uint32_t b0, b1, b2, b3;
ldsm_x4(b0, b1, b2, b3, xs + r * BG_XROW + ((ch ^ (r & 7)) << 4));
#pragma unroll
for (int A = 0; A < TILES; A++) {
mma16816(acc[A][2 * jp], a[A][0], a[A][1], a[A][2], a[A][3], b0, b1);
mma16816(acc[A][2 * jp + 1], a[A][0], a[A][1], a[A][2], a[A][3], b2, b3);
}
}
}
}
}

const float gs = gscale[e];
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int j = 0; j < 16; j++) {
if (j < nj) {
int tk[2] = {8 * j + 2 * t, 8 * j + 2 * t + 1};
#pragma unroll
for (int h = 0; h < 2; h++) {
if (tk[h] < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk[h]) * 4096;
if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(acc[0][j][h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(acc[TILES - 1][j][h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
orow[r0] = __float2bfloat16(acc[0][j][h] * gs);
orow[r1] = __float2bfloat16(acc[0][j][h + 2] * gs);
}
}
}
}
}
}
cp_wait<0>();
}


__device__ __forceinline__ void wgmma_rs_128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
"}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_256(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, 1, 1, 1, 0;\n"
"}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
if constexpr (N == 256) wgmma_rs_256(d, a0, a1, a2, a3, desc); else wgmma_rs_128(d, a0, a1, a2, a3, desc);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t sw128_desc(const void* p) {
uint64_t a = (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4);
return a | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}




template <int TILES, int TOK>
__global__ void __launch_bounds__(256, 1)
gemm_wg(const uint8_t* __restrict__ wL, const __nv_bfloat16* __restrict__ xin, const int* __restrict__ slot_tok,
const BigMeta* __restrict__ meta, const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out) {
constexpr int ITEM = TILES * 576;
constexpr int WBYTES = BG_UNITS * ITEM;
constexpr int XBYTES = TOK * BG_XROW;
constexpr int STAGE = ((XBYTES + WBYTES + 1023) / 1024) * 1024;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
__shared__ const __nv_bfloat16* rowp[TOK];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const int ntiles_total = (TOK == BG_TOK ? meta->nchunks : meta->nchunks2) * 32;
for (int tile = blockIdx.x; tile < ntiles_total; tile += gridDim.x) {
const int ci = tile >> 5, ug = tile & 31;
const int e = TOK == BG_TOK ? meta->chunk_e[ci] : meta->chunk2_e[ci];
const int tok0 = TOK == BG_TOK ? meta->chunk_tok0[ci] : meta->chunk2_tok0[ci];
const int ntok = min(TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const uint8_t* wbase = wL + ((size_t)(e * 32 + ug) * 64) * WBYTES;
auto load_stage = [&](int kg) {
uint8_t* st = smem + (kg % BG_STAGES) * STAGE;
const uint8_t* src = wbase + (size_t)kg * WBYTES;
uint8_t* ws = st + XBYTES;
for (int c = tid; c < WBYTES / 16; c += 256) cp_async16(ws + c * 16, src + c * 16);
for (int c = tid; c < TOK * 8; c += 256) {
int r = c >> 3, ch = c & 7;
int rr = r < ntok ? r : ntok - 1;
cp_async16(st + r * BG_XROW + ((ch ^ (r & 7)) << 4), rowp[rr] + kg * 64 + ch * 8);
}
};
float acc[TILES][TOK / 2];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int i = 0; i < TOK / 2; i++) acc[A][i] = 0.f;
__syncthreads();
for (int q = tid; q < ntok; q += 256) rowp[q] = TILES == 2 ? xin + (size_t)slot_tok[slot0 + tid] * 4096 : xin + (size_t)(slot0 + tid) * 4096;
__syncthreads();

#pragma unroll
for (int s = 0; s < BG_STAGES - 2; s++) { load_stage(s); cp_commit(); }
uint32_t a[2][4][TILES][4];
auto step = [&](int kg, uint32_t (&ab)[4][TILES][4]) {
cp_wait<BG_STAGES - 3>();
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
if (kg + BG_STAGES - 2 < 64) load_stage(kg + BG_STAGES - 2);
cp_commit();
const uint8_t* st = smem + (kg % BG_STAGES) * STAGE;
const uint8_t* wi = st + XBYTES + warp * ITEM;
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = *reinterpret_cast<const uint4*>(wi + A * 512 + lane * 16);
sg[A] = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + g * 4);
s8[A] = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + (g + 8) * 4);
}
#pragma unroll
for (int ks = 0; ks < 4; ks++)
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t wv = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
dq4(wv, scale2m(sg[A], ks), scale2m(s8[A], ks), ab[ks][A][0], ab[ks][A][1], ab[ks][A][2], ab[ks][A][3]);
}
const uint64_t d0 = sw128_desc(st);
wg_fence();
#pragma unroll
for (int ks = 0; ks < 4; ks++)
#pragma unroll
for (int A = 0; A < TILES; A++)
wgmma_rs<TOK>(acc[A], ab[ks][A][0], ab[ks][A][1], ab[ks][A][2], ab[ks][A][3], d0 + 2 * ks);
wg_commit();
wg_wait<1>();
};
for (int kg = 0; kg < 64; kg += 2) {
step(kg, a[0]);
step(kg + 1, a[1]);
}
wg_wait<0>();
const float gs = gscale[e];
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int j = 0; j < TOK / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
int tk = 8 * j + 2 * t + h;
if (tk < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk) * 4096;
if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(acc[0][4 * j + h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(acc[TILES - 1][4 * j + h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
orow[r0] = __float2bfloat16(acc[0][4 * j + h] * gs);
orow[r1] = __float2bfloat16(acc[0][4 * j + h + 2] * gs);
}
}
}
}
}
cp_wait<0>();
}


__device__ __forceinline__ void dq4b(uint32_t w, uint32_t spg, uint32_t sp8, int hsel, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 sg2 = *reinterpret_cast<__nv_bfloat162*>(&spg), s82 = *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg = hsel ? __high2bfloat162(sg2) : __low2bfloat162(sg2);
__nv_bfloat162 b8 = hsel ? __high2bfloat162(s82) : __low2bfloat162(s82);
uint32_t c0 = w & M0, c1 = (w << 3) & M0, c2 = (w << 6) & M0;
uint32_t c3 = ((w << 1) & 0x80008000u) | ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* b) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
template <int R> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }



#define WS_STAGES 6
template <int TILES, int TOK>
__global__ void __launch_bounds__(384, 1)
gemm_ws(const uint8_t* __restrict__ wL, const __nv_bfloat16* __restrict__ xin, const int* __restrict__ slot_tok,
const BigMeta* __restrict__ meta, const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out) {
constexpr int ITEM = TILES * 576;
constexpr int WBYTES = BG_UNITS * ITEM;
constexpr int XBYTES = TOK * BG_XROW;
constexpr int STAGE = ((XBYTES + WBYTES + 1023) / 1024) * 1024;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
__shared__ __align__(8) uint64_t full[WS_STAGES], empty[WS_STAGES];
const int tid = threadIdx.x;
if (tid == 0) {
for (int s = 0; s < WS_STAGES; s++) { mbar_init(full + s, 128); mbar_init(empty + s, 8); }
asm volatile("fence.mbarrier_init.release.cluster;");
}
__syncthreads();
const int nchunks = TOK == BG_TOK ? meta->nchunks : meta->nchunks2;
const int ntiles_total = nchunks * 32;
if (tid >= 256) {
setmaxnreg_dec<40>();
const int p = tid - 256;
uint32_t it = 0;
for (int tile = blockIdx.x; tile < ntiles_total; tile += gridDim.x) {
const int ci = tile >> 5, ug = tile & 31;
const int e = TOK == BG_TOK ? meta->chunk_e[ci] : meta->chunk2_e[ci];
const int tok0 = TOK == BG_TOK ? meta->chunk_tok0[ci] : meta->chunk2_tok0[ci];
const int ntok = min(TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const uint8_t* wbase = wL + ((size_t)(e * 32 + ug) * 64) * WBYTES;
const __nv_bfloat16* rp[TOK / 128];
#pragma unroll
for (int q = 0; q < TOK / 128; q++) {
int r = p + 128 * q;
int rr = r < ntok ? r : ntok - 1;
rp[q] = TILES == 2 ? xin + (size_t)slot_tok[slot0 + rr] * 4096 : xin + (size_t)(slot0 + rr) * 4096;
}
for (int kg = 0; kg < 64; kg++, it++) {
const int s = it % WS_STAGES;
mbar_wait(empty + s, ((it / WS_STAGES) & 1) ^ 1);
uint8_t* st = smem + s * STAGE;
const uint8_t* src = wbase + (size_t)kg * WBYTES;
for (int c = p; c < WBYTES / 16; c += 128) cp_async16(st + XBYTES + c * 16, src + c * 16);
#pragma unroll
for (int q = 0; q < TOK / 128; q++) {
int r = p + 128 * q;
#pragma unroll
for (int ch = 0; ch < 8; ch++) cp_async16(st + r * BG_XROW + ((ch ^ (r & 7)) << 4), rp[q] + kg * 64 + ch * 8);
}
cp_async_mbar_arrive(full + s);
}
}
cp_wait<0>();
return;
}
setmaxnreg_inc<232>();
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
uint32_t it = 0;
for (int tile = blockIdx.x; tile < ntiles_total; tile += gridDim.x) {
const int ci = tile >> 5, ug = tile & 31;
const int e = TOK == BG_TOK ? meta->chunk_e[ci] : meta->chunk2_e[ci];
const int tok0 = TOK == BG_TOK ? meta->chunk_tok0[ci] : meta->chunk2_tok0[ci];
const int ntok = min(TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
float acc[TILES][TOK / 2];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int i = 0; i < TOK / 2; i++) acc[A][i] = 0.f;
uint32_t a[2][4][TILES][4];
auto step = [&](int kg, uint32_t (&ab)[4][TILES][4]) {
const int s = it % WS_STAGES;
mbar_wait(full + s, (it / WS_STAGES) & 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
const uint8_t* st = smem + s * STAGE;
const uint8_t* wi = st + XBYTES + warp * ITEM;
uint4 w[TILES];
uint32_t ugp[TILES], vgp[TILES], u8p[TILES], v8p[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = *reinterpret_cast<const uint4*>(wi + A * 512 + lane * 16);
uint32_t sg = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + g * 4);
uint32_t s8 = *reinterpret_cast<const uint32_t*>(wi + TILES * 512 + A * 64 + (g + 8) * 4);
ugp[A] = (sg & 0x00FF00FFu) * 16u + 0x6C006C00u; vgp[A] = ((sg >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
u8p[A] = (s8 & 0x00FF00FFu) * 16u + 0x6C006C00u; v8p[A] = ((s8 >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
}
#pragma unroll
for (int ks = 0; ks < 4; ks++)
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t wv = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
dq4b(wv, (ks & 1) ? vgp[A] : ugp[A], (ks & 1) ? v8p[A] : u8p[A], ks >> 1, ab[ks][A][0], ab[ks][A][1], ab[ks][A][2], ab[ks][A][3]);
}
const uint64_t d0 = sw128_desc(st);
wg_fence();
#pragma unroll
for (int ks = 0; ks < 4; ks++)
#pragma unroll
for (int A = 0; A < TILES; A++)
wgmma_rs<TOK>(acc[A], ab[ks][A][0], ab[ks][A][1], ab[ks][A][2], ab[ks][A][3], d0 + 2 * ks);
wg_commit();
wg_wait<1>();

if (kg > 0) {
__syncwarp();
if (lane == 0) mbar_arrive(empty + ((it - 1) % WS_STAGES));
}
it++;
};
for (int kg = 0; kg < 64; kg += 2) {
step(kg, a[0]);
step(kg + 1, a[1]);
}
wg_wait<0>();
__syncwarp();
if (lane == 0) mbar_arrive(empty + ((it - 1) % WS_STAGES));
const float gs = gscale[e];
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int j = 0; j < TOK / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
int tk = 8 * j + 2 * t + h;
if (tk < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk) * 4096;
if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(acc[0][4 * j + h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(acc[TILES - 1][4 * j + h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
orow[r0] = __float2bfloat16(acc[0][4 * j + h] * gs);
orow[r1] = __float2bfloat16(acc[0][4 * j + h + 2] * gs);
}
}
}
}
}
}

__global__ void __launch_bounds__(512) combine_big(const __nv_bfloat16* __restrict__ ybuf, const int* __restrict__ tok_slot,
const float* __restrict__ slot_w, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out) {
__shared__ float red[8][16];
const int tk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int c = tid * 8;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = tok_slot[tk * 8 + k];
uint4 nv = *reinterpret_cast<const uint4*>(nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
float z[8][8], sq[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (sl[k] >= 0) {
uint4 yv = *reinterpret_cast<const uint4*>(ybuf + (size_t)sl[k] * 4096 + c);
const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); sq[k] += z[k][i] * z[k][i]; }
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
__syncthreads();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;
}

void moe_big(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
torch::Tensor inter, torch::Tensor ybf, torch::Tensor out) {
auto stream = at::cuda::getCurrentCUDAStream();
static int sms = 0;
const int st1 = WS_STAGES * (((BG_UNITS * 1152 + BG_TOK * BG_XROW) + 1023) / 1024 * 1024) + 1024;
const int st1w = BG_STAGES * (((BG_UNITS * 1152 + BG_TOK * BG_XROW) + 1023) / 1024 * 1024) + 1024;
const int st2 = BG_STAGES * (((BG_UNITS * 576 + 2 * BG_TOK * BG_XROW) + 1023) / 1024 * 1024) + 1024;
const int st2b = WS_STAGES * (((BG_UNITS * 576 + BG_TOK * BG_XROW) + 1023) / 1024 * 1024) + 1024;
if (!sms) {
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(gemm_ws<2, BG_TOK>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
cudaFuncSetAttribute(gemm_wg<1, 2 * BG_TOK>, cudaFuncAttributeMaxDynamicSharedMemorySize, st2);
cudaFuncSetAttribute(gemm_wg<2, BG_TOK>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1w);
}
int n = ids.numel(), M = x.size(0);
BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
int* cur = meta.data_ptr<int>() + (sizeof(BigMeta) / 4 + 1);
route_count<<<(n + 255) / 256, 256, 0, stream>>>(ids.data_ptr<int>(), n, (int)local_start, cur);
route_plan<<<1, 32, 0, stream>>>(cur, bm);
route_assign<<<(n + 255) / 256, 256, 0, stream>>>(ids.data_ptr<int>(), wts.data_ptr<float>(), n, (int)local_start,
cur, slot_tok.data_ptr<int>(), slot_w.data_ptr<float>(), tok_slot.data_ptr<int>());
if (M >= 8192) {
gemm_ws<2, BG_TOK><<<sms, 384, st1, stream>>>(w1L.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
slot_tok.data_ptr<int>(), bm, gs1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()));
} else {
gemm_wg<2, BG_TOK><<<sms, 256, st1w, stream>>>(w1L.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
slot_tok.data_ptr<int>(), bm, gs1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()));
}
gemm_wg<1, 2 * BG_TOK><<<sms, 256, st2, stream>>>(w2L.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()),
slot_tok.data_ptr<int>(), bm, gs2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()));
combine_big<<<M, 512, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()), tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

"""

M_CPP_SRC = r"""
void moe_big(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
             torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
             torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
             torch::Tensor inter, torch::Tensor ybf, torch::Tensor out);
void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
               torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
               torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out);
"""

M__ext = _bg_load(name="okc_moe_pf9", cpp_sources=M_CPP_SRC, cuda_sources=M_CUDA_SRC, functions=["moe_small", "moe_big"],
                   extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=24", "-DSTAGES=4", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"], verbose=False)


class M_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor




M_BITPOS = [(6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (13, 10, 11, 14)]


def M__lane_index(device):
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    r = torch.arange(4, device=device)
    h = torch.arange(2, device=device)
    row = g[:, None, None] + 8 * (r[None, :, None] & 1)
    kk = 2 * t[:, None, None] + h[None, None, :] + 8 * (r[None, :, None] >> 1)
    flat = (row * 16 + kk).expand(32, 4, 2)
    pos = (3 - r)[None, :, None] + 4 * h[None, None, :]
    return flat.reshape(-1), pos.expand(32, 4, 2).reshape(32, 8)


def M__pack_tiles(packed, sf, n_tiles):
    """packed uint8 [E, R, K/2], sf fp8 [E, R, K/16] with R = n_tiles*256*16 rows ordered (tile, unit, row).
    Returns uint8 [E, 256, 64, n_tiles*512 + n_tiles*64]."""
    E, R, K2 = packed.shape
    K = K2 * 2
    dev = packed.device
    flat, pos = M__lane_index(dev)
    out_w = []
    out_s = []
    for e in range(E):
        p = packed[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(R, K)
        c = codes.view(n_tiles, 256, 16, 64, 4, 16).permute(1, 3, 0, 4, 2, 5)
        c = c.reshape(256, 64, n_tiles, 4, 256)[..., flat].view(256, 64, n_tiles, 4, 32, 8)
        c = c.permute(0, 1, 2, 4, 3, 5).to(torch.int64)
        words = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for j in range(8):
            r, h = j // 2, j % 2
            code = c[..., j]
            for b, p in enumerate(M_BITPOS[r]):
                words |= ((code >> b) & 1) << (p + 16 * h)
        words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous().view(torch.uint8).view(256, 64, n_tiles * 512)
        s = sf[e].view(torch.uint8).view(n_tiles, 256, 16, 64, 4).permute(1, 3, 0, 2, 4)
        s = s.reshape(256, 64, n_tiles * 64)
        out_w.append(words)
        out_s.append(s)
    return torch.cat((torch.stack(out_w), torch.stack(out_s)), dim=-1).contiguous()


def M__scales_ok(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())



def M__marlin_prepare(weights):
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    sl = slice(0, M_LOCAL)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    device = weights["w13"].device
    expert_map = torch.full((M_N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:M_LOCAL] = torch.arange(M_LOCAL, dtype=torch.int32, device=device)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
            "workspace": marlin_make_workspace(device, max_blocks_per_sm=4)}


def M__marlin_forward(data, bank, norm_w):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * M_TOP_K / M_LOCAL / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, M_N_EXPERTS)
    cache2 = torch.empty((num_tokens * M_TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * M_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * M_TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * M_TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
                                   sorted_ids, block_experts, n_padded, topk_weights, top_k=M_TOP_K,
                                   size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
                              sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
                              size_m=num_tokens * M_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, M_TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=norm_w, eps=1e-8, weight_first=True,
                                               slot_expert_ids=local_ids)


def M_prepare(weights):
    dev = weights["w13"].device
    sl = slice(0, M_LOCAL)
    state = {"norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous()}
    state["fast"] = M__scales_ok(weights["w13_sf"][sl]) and M__scales_ok(weights["w2_sf"][sl])
    if state["fast"]:
        state["w1p"] = M__pack_tiles(weights["w13"][sl], weights["w13_sf"][sl], 2)
        state["w2p"] = M__pack_tiles(weights["w2"][sl], weights["w2_sf"][sl], 1)
        state["gs1"] = (weights["w13_gs"][sl].float() * 2.0 ** 30).contiguous()
        state["gs2"] = (weights["w2_gs"][sl].float() * 2.0 ** 30).contiguous()
    state["hbuf"] = torch.zeros((M_SMALL_MAX * M_TOP_K, 2 * M_I), dtype=torch.float32, device=dev)
    state["ybuf"] = torch.zeros((M_SMALL_MAX * M_TOP_K, M_H), dtype=torch.float32, device=dev)
    state["bar"] = torch.zeros(1, dtype=torch.int32, device=dev)
    if state["fast"]:
        state["w1L"] = state["w1p"].view(M_LOCAL, 32, 8, 64, 1152).permute(0, 1, 3, 2, 4).contiguous()
        state["w2L"] = state["w2p"].view(M_LOCAL, 32, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous()
        nb = M_BIG_MAX * M_TOP_K
        state["b_slot_tok"] = torch.zeros(nb, dtype=torch.int32, device=dev)
        state["b_slot_w"] = torch.zeros(nb, dtype=torch.float32, device=dev)
        state["b_tok_slot"] = torch.zeros(nb, dtype=torch.int32, device=dev)
        state["b_meta"] = torch.zeros(6400, dtype=torch.int32, device=dev)
        state["b_inter"] = torch.zeros((nb, M_I), dtype=torch.bfloat16, device=dev)
        state["b_y"] = torch.zeros((nb, M_H), dtype=torch.bfloat16, device=dev)
    state["marlin"] = M__marlin_prepare(weights)
    torch.cuda.synchronize()
    return state


def M_kernel_fn(data, state):
    x = data["hidden_states"]
    M = x.shape[0]
    cfg = data["config"]
    if not state["fast"] or M > M_BIG_MAX or cfg["local_start"] != 0 or cfg["local_count"] != M_LOCAL:
        return M__marlin_forward(data, state["marlin"], state["norm_w"])
    out = torch.empty((M, M_H), dtype=torch.bfloat16, device=x.device)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    if M <= M_SMALL_MAX:
        M__ext.moe_small(x.contiguous(), ids, wts, 0, state["w1p"], state["w2p"], state["gs1"], state["gs2"],
                       state["norm_w"], state["hbuf"], state["ybuf"], state["bar"], out)
    else:
        M__ext.moe_big(x.contiguous(), ids, wts, 0, state["w1L"], state["w2L"], state["gs1"], state["gs2"],
                     state["norm_w"], state["b_slot_tok"], state["b_slot_w"], state["b_tok_slot"], state["b_meta"],
                     state["b_inter"], state["b_y"], out)
    return out



"""Routed experts, NVFP4 weights, BF16 activations: custom grouped GEMV path for small batches.

Small batches (<= 64 tokens): four kernels
  route   : per-expert token lists (slots), zero the norm accumulators
  gemm1   : h = x @ W13^T for each (expert, 16 gate rows + 16 up rows) unit; SiLU(gate)*up -> inter (bf16)
  gemm2   : y = inter @ W2^T per (expert, 16 output rows); y (bf16) and sum of squares of y*(1+w)
  combine : out[t] = sum_k w_k * rmsnorm(y_k * (1+w))
Weights are repacked in prepare() so each lane's mma.m16n8k16 A fragment for 4 k-steps is one
16-byte load; E2M1 -> BF16 by bit placement (exponent offset folded into the scales and the
FP32 epilogue), E4M3 block scales -> BF16 by bit placement. Larger batches use SGLang's Marlin
path for now.
"""

from typing import TypedDict
import types

import torch
from torch.utils.cpp_extension import load_inline

N_N_EXPERTS = 256
N_TOP_K = 8
N_LOCAL = 32
N_H = 4096
N_I = 4096
N_NT = 16
N_SMALL_MAX = 32
N_BIG_MAX = 4096

N_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>











#ifndef NTOK
#define NTOK 16
#endif
#ifndef CW
#define CW 16
#endif
#ifndef STAGES
#define STAGES 4
#endif
#ifndef L2PF_BYTES
#define L2PF_BYTES (0u)
#endif
#define NE 32
#define KGROUPS 64
#define UNITS 256
#define XS_STRIDE (4096 + 8)
#define MAXN 512
#ifndef IPW
#define IPW 1
#endif
#define STAGE_BYTES (CW * IPW * 1152)

struct Params {
const uint8_t* w1p; const uint8_t* w2p;
const __nv_bfloat16* x; const int* ids; const float* wts;
const float* gs1; const float* gs2; const __nv_bfloat16* nw;
float* hbuf; float* ybuf; __nv_bfloat16* out;
unsigned int* bar; int* tok_slot_g; int* seg_cnt;
int M; int local_start;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t fp4pair(uint32_t q) { return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u); }
__device__ __forceinline__ uint32_t scale2(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return v * 16u + 0x6C006C00u;
}

__device__ __forceinline__ uint32_t imul(uint32_t a, uint32_t b) { uint32_t r; asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imulhi(uint32_t a, uint32_t b) { uint32_t r; asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }

__device__ __forceinline__ void dq4(uint32_t w, uint32_t scg, uint32_t sc8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
a0 = hmul2(w & M0, scg);
a1 = hmul2(imul(w, 8u) & M0, sc8);
a2 = hmul2(imul(w, 64u) & M0, scg);
uint32_t t = (imul(w, 2u) & 0x80008000u) | (imulhi(w, 1u << 29) & 0x01800180u) | (imulhi(w, 1u << 25) & 0x00400040u);
a3 = hmul2(t, sc8);
}
__device__ __forceinline__ uint32_t scale2m(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return imad(v, 16u, 0x6C006C00u);
}


__device__ __forceinline__ void dq4b(uint32_t w, uint32_t spg, uint32_t sp8, int hsel, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 sg2 = *reinterpret_cast<__nv_bfloat162*>(&spg), s82 = *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg = hsel ? __high2bfloat162(sg2) : __low2bfloat162(sg2);
__nv_bfloat162 b8 = hsel ? __high2bfloat162(s82) : __low2bfloat162(s82);
uint32_t c0 = w & M0, c1 = (w << 3) & M0, c2 = (w << 6) & M0;
uint32_t c3 = ((w << 1) & 0x80008000u) | ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(b)), "r"(parity), "n"(20000) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void l2_prefetch(const void* src, uint32_t bytes) {
uint64_t pol = pol_last();
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(CW * 32)); }

#define MAXL 2112
#define MAXQ (MAXL / 32 + 2)
struct Route {
int cnt[NE];
int off[NE + 1];
int base[NE + 1];
short slot_tok[MAXL];
float slot_w[MAXL];
unsigned short wcnt[MAXQ][NE];
};


__device__ __forceinline__ void split(long long total, long long& a, long long& b) {
a = total * blockIdx.x / gridDim.x;
b = total * (blockIdx.x + 1) / gridDim.x;
}

__device__ __forceinline__ void find_seg(const Route& R, long long i0, long long b, int& e, int& ch,
long long& i1, long long& unit0) {
int u = (int)(i0 / KGROUPS);
e = 0;
while (e < NE - 1 && R.base[e + 1] <= u) e++;
ch = (u - R.base[e]) / UNITS;
unit0 = (long long)(R.base[e] + ch * UNITS);
long long seg_end = (unit0 + UNITS) * KGROUPS;
i1 = b < seg_end ? b : seg_end;
}

template <int TILES>
__device__ __forceinline__ void produce(const Route& R, const uint8_t* wp, uint8_t* ring, uint64_t* full,
uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * IPW * ITEM;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW * IPW - 1) / (CW * IPW);
const uint8_t* src = wp + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * ITEM;
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
mbar_wait(empty + s, ((id / STAGES) & 1) ^ 1);
uint32_t bytes = min(CW * IPW, nitems - c * CW * IPW) * ITEM;
mbar_expect_tx(full + s, bytes);
bulk_g2s(ring + s * STAGE_BYTES, src + (long long)c * CHUNK, bytes, full + s, TILES == 2 ? pol_first() : pol_first());
}
chunk_id += nchunks;
i0 = i1;
}
}

template <int TILES>
__device__ __forceinline__ void consume(const Route& R, const Params& P, __nv_bfloat16* xs, uint8_t* ring,
uint64_t* full, uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * IPW * ITEM;
constexpr int OUTW = TILES * 4096;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
float* outbuf = TILES == 2 ? P.hbuf : P.ybuf;
const float* gscale = TILES == 2 ? P.gs1 : P.gs2;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nt = min(NTOK, R.cnt[e] - ch * NTOK);
int slot0 = R.off[e] + ch * NTOK;
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW * IPW - 1) / (CW * IPW);
const int segid = (int)(unit0 / UNITS);
if (TILES == 1 && threadIdx.x == 0) {

while (true) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(P.seg_cnt + segid) : "memory");
if (v >= UNITS * KGROUPS) break;
__nanosleep(64);
}
}
consumer_sync();
for (int idx = threadIdx.x; idx < nt * 512; idx += CW * 32) {
int r = idx >> 9, c8 = (idx & 511) * 8;
uint4 v;
if (TILES == 2) {
v = *reinterpret_cast<const uint4*>(P.x + (size_t)R.slot_tok[slot0 + r] * 4096 + c8);
} else {
const float* hr = P.hbuf + (size_t)(slot0 + r) * 8192;
float4 g0 = __ldcg(reinterpret_cast<const float4*>(hr + c8)), g1 = __ldcg(reinterpret_cast<const float4*>(hr + c8 + 4));
float4 u0 = __ldcg(reinterpret_cast<const float4*>(hr + 4096 + c8)), u1 = __ldcg(reinterpret_cast<const float4*>(hr + 4100 + c8));
float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
float uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
__nv_bfloat16* vb = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
for (int k = 0; k < 8; k++) {
float hg = __bfloat162float(__float2bfloat16(gg[k]));
float hu = __bfloat162float(__float2bfloat16(uu[k]));
vb[k] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
}
*reinterpret_cast<uint4*>(xs + r * XS_STRIDE + c8) = v;
}
consumer_sync();
const int ntiles = (nt + 7) >> 3;
float acc[TILES][2][4];
#pragma unroll
for (int T = 0; T < TILES; T++)
#pragma unroll
for (int nn = 0; nn < 2; nn++) acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
const float gs = gscale[e];
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
mbar_wait(full + s, (id / STAGES) & 1);
#pragma unroll
for (int sub = 0; sub < IPW; sub++) {
const int it = c * CW * IPW + sub * CW + warp;
if (it < nitems) {
long long gi = i0 + it;
int kg = (int)(gi & (KGROUPS - 1));
const uint8_t* st = ring + s * STAGE_BYTES + (sub * CW + warp) * ITEM;
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int T = 0; T < TILES; T++) {
w[T] = *reinterpret_cast<const uint4*>(st + T * 512 + lane * 16);
sg[T] = *reinterpret_cast<const uint32_t*>(st + TILES * 512 + T * 64 + g * 4);
s8[T] = *reinterpret_cast<const uint32_t*>(st + TILES * 512 + T * 64 + (g + 8) * 4);
}
uint32_t ug[TILES], vg[TILES], u8[TILES], v8[TILES];
#pragma unroll
for (int T = 0; T < TILES; T++) {
ug[T] = (sg[T] & 0x00FF00FFu) * 16u + 0x6C006C00u; vg[T] = ((sg[T] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
u8[T] = (s8[T] & 0x00FF00FFu) * 16u + 0x6C006C00u; v8[T] = ((s8[T] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
}
const __nv_bfloat16* xrow = xs + g * XS_STRIDE + kg * 64 + 2 * t;
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint32_t b00 = *reinterpret_cast<const uint32_t*>(xrow + ks * 16);
uint32_t b01 = *reinterpret_cast<const uint32_t*>(xrow + ks * 16 + 8);
uint32_t b10 = 0, b11 = 0;
if (ntiles > 1) {
b10 = *reinterpret_cast<const uint32_t*>(xrow + 8 * XS_STRIDE + ks * 16);
b11 = *reinterpret_cast<const uint32_t*>(xrow + 8 * XS_STRIDE + ks * 16 + 8);
}
#pragma unroll
for (int T = 0; T < TILES; T++) {
uint32_t ws = ks == 0 ? w[T].x : ks == 1 ? w[T].y : ks == 2 ? w[T].z : w[T].w;
uint32_t a0, a1, a2, a3;
dq4b(ws, (ks & 1) ? vg[T] : ug[T], (ks & 1) ? v8[T] : u8[T], ks >> 1, a0, a1, a2, a3);
mma16816(acc[T][0], a0, a1, a2, a3, b00, b01);
if (ntiles > 1) mma16816(acc[T][1], a0, a1, a2, a3, b10, b11);
}
}
bool last = (kg + CW >= KGROUPS) || (it + CW >= nitems);
if (last) {
int jt = (int)(gi / KGROUPS - unit0);
int r0 = jt * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int nn = 0; nn < 2; nn++) {
if (nn < ntiles) {
int tok0 = nn * 8 + 2 * t, tok1 = tok0 + 1;
#pragma unroll
for (int T = 0; T < TILES; T++) {
float* o0 = outbuf + (size_t)(slot0 + tok0) * OUTW + T * 4096;
float* o1 = outbuf + (size_t)(slot0 + tok1) * OUTW + T * 4096;
if (tok0 < nt) { red_add(o0 + r0, acc[T][nn][0] * gs); red_add(o0 + r1, acc[T][nn][2] * gs); }
if (tok1 < nt) { red_add(o1 + r0, acc[T][nn][1] * gs); red_add(o1 + r1, acc[T][nn][3] * gs); }
acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
}
}
}
}
}
}
__syncwarp();
if (lane == 0) mbar_arrive(empty + s);
}
if (TILES == 2) {
consumer_sync();
if (threadIdx.x == 0) { __threadfence(); atomicAdd(P.seg_cnt + segid, nitems); }
}
chunk_id += nchunks;
i0 = i1;
}
}


__device__ __forceinline__ void grid_barrier(unsigned int* bar) {
consumer_sync();
if (threadIdx.x == 0) {
__threadfence();

unsigned int old = atomicAdd(bar, blockIdx.x == 0 ? 257u - gridDim.x : 1u);
unsigned int target = (old / ((gridDim.x & ~0xFFu) | 0x100u) + 1) * ((gridDim.x & ~0xFFu) | 0x100u);
while (true) {
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar));
if ((int)(v - target) >= 0) break;
}
__threadfence();
}
consumer_sync();
}

__global__ void __launch_bounds__(CW * 32 + 32, 1) moe_fused(Params P) {
extern __shared__ __align__(128) uint8_t smem[];
uint64_t* full = reinterpret_cast<uint64_t*>(smem);
uint64_t* empty = full + STAGES;
Route& R = *reinterpret_cast<Route*>(smem + 128);
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 128 + ((sizeof(Route) + 127) / 128) * 128);
uint8_t* ring = reinterpret_cast<uint8_t*>(xs) + NTOK * XS_STRIDE * 2;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int n = P.M * 8;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) { mbar_init(full + s, 1); mbar_init(empty + s, CW); }
asm volatile("fence.mbarrier_init.release.cluster;");
}

{
const int nthreads = blockDim.x, nwarps = nthreads >> 5, nq = (n + 31) >> 5;
for (int i = tid; i < nq * NE; i += nthreads) (&R.wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = P.ids[i] - P.local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) R.wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = R.wcnt[q][tid]; R.wcnt[q][tid] = (unsigned short)c; c += v; }
R.cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, b = 0;
for (int e = 0; e < NE; e++) {
R.off[e] = o; R.base[e] = b;
o += R.cnt[e];
b += ((R.cnt[e] + NTOK - 1) / NTOK) * UNITS;
}
R.off[NE] = o; R.base[NE] = b;
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = P.ids[i] - P.local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = R.off[e] + R.wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
R.slot_tok[s] = (short)(i >> 3); R.slot_w[s] = P.wts[i];
}
if (blockIdx.x == 0) P.tok_slot_g[i] = s;
}
}
__syncthreads();
}

if (warp == CW) {
if (lane == 0) {

long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long cap = (long long)(L2PF_BYTES / gridDim.x) / 576;
long long i0 = a;
long long lim = a + cap < b ? a + cap : b;
while (i0 < lim) {
int e, ch; long long i1, unit0;
find_seg(R, i0, lim, e, ch, i1, unit0);
if (ch == 0) {
const uint8_t* src = P.w2p + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * 576;
long long bytes = (i1 - i0) * 576;
for (long long o = 0; o < bytes; o += 65536) l2_prefetch(src + o, (uint32_t)min(65536LL, bytes - o));
}
i0 = i1;
}
uint32_t chunk_id = 0;
produce<2>(R, P.w1p, ring, full, empty, chunk_id);
produce<1>(R, P.w2p, ring, full, empty, chunk_id);
}
return;
}
uint32_t chunk_id = 0;
consume<2>(R, P, xs, ring, full, empty, chunk_id);
consume<1>(R, P, xs, ring, full, empty, chunk_id);
grid_barrier(P.bar);

{
const int nslots = R.off[NE];
if (blockIdx.x == 0)
for (int i = tid; i < R.base[NE] / UNITS; i += CW * 32) P.seg_cnt[i] = 0;
const size_t nfl4 = (size_t)nslots * 8192 / 4;
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
for (size_t i = (size_t)blockIdx.x * (CW * 32) + tid; i < nfl4; i += (size_t)gridDim.x * (CW * 32))
reinterpret_cast<float4*>(P.hbuf)[i] = zero;
}
__shared__ float red[8][CW];
for (int tk = blockIdx.x; tk < P.M; tk += gridDim.x) {
const int c = tid * 8;
const bool act = c < 4096;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = __ldcg(P.tok_slot_g + tk * 8 + k);
float nwf[8];
float z[8][8];
float sq[8];
if (act) {
uint4 nv = *reinterpret_cast<const uint4*>(P.nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
for (int i = 0; i < 8; i++) nwf[i] = __bfloat162float(n8[i]);
}
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (act && sl[k] >= 0) {
float* yr = P.ybuf + (size_t)sl[k] * 4096 + c;
float4 y0 = __ldcg(reinterpret_cast<float4*>(yr)), y1 = __ldcg(reinterpret_cast<float4*>(yr + 4));
float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(__float2bfloat16(yv[i])) * nwf[i]; sq[k] += z[k][i] * z[k][i]; }
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
*reinterpret_cast<float4*>(yr) = zero; *reinterpret_cast<float4*>(yr + 4) = zero;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
consumer_sync();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < CW; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * R.slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
if (act) {
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(P.out + (size_t)tk * 4096 + c) = o;
}
consumer_sync();
}
}

static int g_sms = 0;
static size_t smem_bytes() {
return 128 + ((sizeof(Route) + 127) / 128) * 128 + (size_t)NTOK * XS_STRIDE * 2 + (size_t)STAGES * STAGE_BYTES;
}

void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor tok_slot, torch::Tensor segcnt, torch::Tensor out) {
auto stream = at::cuda::getCurrentCUDAStream();
if (!g_sms) {
cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes());
}
Params P;
P.w1p = w1p.data_ptr<uint8_t>(); P.w2p = w2p.data_ptr<uint8_t>();
P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); P.ids = ids.data_ptr<int>(); P.wts = wts.data_ptr<float>();
P.gs1 = gs1.data_ptr<float>(); P.gs2 = gs2.data_ptr<float>();
P.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
P.hbuf = hbuf.data_ptr<float>(); P.ybuf = ybuf.data_ptr<float>();
P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
P.bar = reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
P.tok_slot_g = tok_slot.data_ptr<int>();
P.seg_cnt = segcnt.data_ptr<int>();
P.M = x.size(0); P.local_start = (int)local_start;
TORCH_CHECK(g_sms <= 256, "moe_fused grid barrier needs <= 256 CTAs");
moe_fused<<<g_sms, CW * 32 + 32, smem_bytes(), stream>>>(P);
}


#define BG_UNITS 8
#define BG_TOK 64
#define BG_STAGES 5
#define BG_XROW 128

struct BigMeta {
int cnt[NE]; int off[NE + 1];
int nchunks; int chunk_e[1024]; int chunk_tok0[1024];
};



__global__ void __launch_bounds__(1024) route_gather(const int* __restrict__ ids, const float* __restrict__ wts, int n, int local_start,
int* __restrict__ slot_tok, float* __restrict__ slot_w, int* __restrict__ tok_slot,
BigMeta* __restrict__ meta, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xg) {
extern __shared__ __align__(16) uint8_t rg_smem[];
const int nq_alloc = (n + 31) / 32 + 1;
unsigned short (*wcnt)[NE] = reinterpret_cast<unsigned short (*)[NE]>(rg_smem);
int* s_tok = reinterpret_cast<int*>(rg_smem + ((nq_alloc * NE * 2 + 15) / 16) * 16);
const bool w0 = blockIdx.x == 0;
__shared__ int cnt[NE], off[NE + 1];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
const int nq = (n + 31) >> 5;
for (int i = tid; i < nq * NE; i += blockDim.x) (&wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = ids[i] - local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = wcnt[q][tid]; wcnt[q][tid] = (unsigned short)c; c += v; }
cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, nc = 0;
for (int e = 0; e < NE; e++) {
off[e] = o;
if (w0) { meta->off[e] = o; meta->cnt[e] = cnt[e];
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK) { meta->chunk_e[nc] = e; meta->chunk_tok0[nc] = t0; nc++; } }
o += cnt[e];
}
off[NE] = o; if (w0) { meta->off[NE] = o; meta->nchunks = nc; }
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = ids[i] - local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = off[e] + wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
s_tok[s] = i >> 3;
if (w0) { slot_tok[s] = i >> 3; slot_w[s] = wts[i]; }
}
if (w0) tok_slot[i] = s;
}
}
__syncthreads();
const int nsl = off[NE];
for (int sl = blockIdx.x * 2 + (threadIdx.x >> 9); sl < nsl; sl += gridDim.x * 2) {
const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)s_tok[sl] * 4096);
uint4* dst = reinterpret_cast<uint4*>(xg + (size_t)sl * 4096);
dst[threadIdx.x & 511] = src[threadIdx.x & 511];
}
}


__device__ __forceinline__ uint64_t make_desc_sw128(const void* p) {
uint32_t a = smem_u32(p);
return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgrs_n8(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n16(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n24(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n32(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n40(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n48(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n56(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n64(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

template <int NJ>
__device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint64_t db) {
if constexpr (NJ == 1) wgrs_n8(d, a, db);
else if constexpr (NJ == 2) wgrs_n16(d, a, db);
else if constexpr (NJ == 3) wgrs_n24(d, a, db);
else if constexpr (NJ == 4) wgrs_n32(d, a, db);
else if constexpr (NJ == 5) wgrs_n40(d, a, db);
else if constexpr (NJ == 6) wgrs_n48(d, a, db);
else if constexpr (NJ == 7) wgrs_n56(d, a, db);
else wgrs_n64(d, a, db);
}



__global__ void __launch_bounds__(512) combine_big(const __nv_bfloat16* __restrict__ ybuf, const int* __restrict__ tok_slot,
const float* __restrict__ slot_w, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out) {
__shared__ float red[8][16];
const int tk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int c = tid * 8;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = tok_slot[tk * 8 + k];
uint4 nv = *reinterpret_cast<const uint4*>(nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
float z[8][8], sq[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (sl[k] >= 0) {
uint4 yv = *reinterpret_cast<const uint4*>(ybuf + (size_t)sl[k] * 4096 + c);
const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); sq[k] += z[k][i] * z[k][i]; }
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
__syncthreads();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;
}


#include <cudaTypedefs.h>
__device__ __forceinline__ void tma2d_bf(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_nc(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
struct XMaps { CUtensorMap m[8]; };

#define T2_STAGES 5
template <int TILES, int NJ, int DUAL>
__device__ __forceinline__ void t2_consume(const uint8_t* smem, int STAGE, int XOFF, uint64_t* full, uint64_t* empty,
int& it, float gs, int ug, int slot0, int ntok, __nv_bfloat16* __restrict__ out,
int kb, int ke, int nparts, float* __restrict__ ws, int* __restrict__ cnt, int tile,
int* s_flag) {
constexpr int ITEM = TILES * 576;
constexpr int CODE_STRIDE = DUAL ? 576 : 512;
constexpr int SC_OFF = DUAL ? 512 : TILES * 512;
constexpr int SC_STRIDE = DUAL ? 576 : 64;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
float d[TILES][4 * NJ];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int i = 0; i < 4 * NJ; i++) d[A][i] = 0.f;
for (int kg = kb; kg < ke; kg++, it++) {
const int st = it % T2_STAGES;
mbar_wait(full + st, (it / T2_STAGES) & 1);
const uint8_t* base = smem + st * STAGE;
const uint8_t* wi = base + warp * ITEM;
const uint64_t db0 = make_desc_sw128(base + XOFF);
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = *reinterpret_cast<const uint4*>(wi + A * CODE_STRIDE + lane * 16);
sg[A] = *reinterpret_cast<const uint32_t*>(wi + SC_OFF + A * SC_STRIDE + g * 4);
s8[A] = *reinterpret_cast<const uint32_t*>(wi + SC_OFF + A * SC_STRIDE + (g + 8) * 4);
}
uint32_t ug[TILES], vg[TILES], u8[TILES], v8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
ug[A] = (sg[A] & 0x00FF00FFu) * 16u + 0x6C006C00u; vg[A] = ((sg[A] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
u8[A] = (s8[A] & 0x00FF00FFu) * 16u + 0x6C006C00u; v8[A] = ((s8[A] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
}
uint32_t a[2][TILES][4];
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t ws = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
dq4b(ws, (ks & 1) ? vg[A] : ug[A], (ks & 1) ? v8[A] : u8[A], ks >> 1,
a[ks & 1][A][0], a[ks & 1][A][1], a[ks & 1][A][2], a[ks & 1][A][3]);
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int A = 0; A < TILES; A++) wg_mma<NJ>(d[A], a[ks & 1][A], db0 + 2 * ks);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if (lane == 0) mbar_arrive(empty + st);
}
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
constexpr int WSW = DUAL ? 4096 : TILES * 4096;
constexpr int TROWS = DUAL ? 256 : 128;
if (nparts > 1) {

#pragma unroll
for (int j = 0; j < NJ; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
int tk = 8 * j + 2 * t + h;
if (tk < ntok) {
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
#pragma unroll
for (int A = 0; A < TILES; A++) {
const int c0 = DUAL ? (ug * 16 + 2 * warp + A) * 16 + g : A * 4096 + r0;
red_add(wrow + c0, d[A][4 * j + h] * gs);
red_add(wrow + c0 + 8, d[A][4 * j + h + 2] * gs);
}
}
}
}
__threadfence();
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) *s_flag = atomicAdd(cnt + tile, 1) == nparts - 1;
asm volatile("bar.sync 1, 256;" ::: "memory");
if (*s_flag) {
__threadfence();
const int rbase = ug * TROWS;
for (int q = tid; q < ntok * TROWS; q += 256) {
int tk = q / TROWS, rr = rbase + (q % TROWS);
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
__nv_bfloat16* orow = out + (size_t)(slot0 + tk) * 4096;
if (TILES == 2 && !DUAL) {
float hg = __bfloat162float(__float2bfloat16(__ldcg(wrow + rr)));
float hu = __bfloat162float(__float2bfloat16(__ldcg(wrow + 4096 + rr)));
orow[rr] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
__stcg(wrow + rr, 0.f); __stcg(wrow + 4096 + rr, 0.f);
} else {
orow[rr] = __float2bfloat16(__ldcg(wrow + rr));
__stcg(wrow + rr, 0.f);
}
}
if (tid == 0) cnt[tile] = 0;
}
asm volatile("bar.sync 1, 256;" ::: "memory");
return;
}
#pragma unroll
for (int j = 0; j < NJ; j++) {
int tk[2] = {8 * j + 2 * t, 8 * j + 2 * t + 1};
#pragma unroll
for (int h = 0; h < 2; h++) {
if (tk[h] < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk[h]) * 4096;
if (DUAL) {
#pragma unroll
for (int A = 0; A < 2; A++) {
const int q0 = (ug * 16 + 2 * warp + A) * 16 + g;
orow[q0] = __float2bfloat16(d[A][4 * j + h] * gs);
orow[q0 + 8] = __float2bfloat16(d[A][4 * j + h + 2] * gs);
}
} else if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(d[0][4 * j + h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(d[TILES - 1][4 * j + h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
orow[r0] = __float2bfloat16(d[0][4 * j + h] * gs);
orow[r1] = __float2bfloat16(d[0][4 * j + h + 2] * gs);
}
}
}
}
}




__device__ __forceinline__ bool t2_item(int i, int T, int& tile, int& kb, int& ke, int& np) {
const int P = gridDim.x, q = T / P, r = T - q * P;
if (i < q) { tile = blockIdx.x + i * P; kb = 0; ke = 64; np = 1; return true; }
if (i > q || r == 0) return false;
int s = P / r; if (s > 16) s = 16; if (s < 1) s = 1;
const int b = blockIdx.x;
if (b >= r * s) return false;
const int ti = b / s, p = b % s;
tile = q * P + ti; kb = 64 * p / s; ke = 64 * (p + 1) / s; np = s;
return true;
}
template <int TILES, int DUAL>
__global__ void __launch_bounds__(288, (TILES == 1 && !DUAL) ? 3 : 2)
gemm_t2(const uint8_t* __restrict__ wL, const __grid_constant__ XMaps xm, const BigMeta* __restrict__ meta,
const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt) {
constexpr int ITEM = (DUAL ? 2 : TILES) * 576;
constexpr int WBYTES = BG_UNITS * ITEM;
constexpr int XOFF = (WBYTES + 1023) / 1024 * 1024;
constexpr int STAGE = XOFF + BG_TOK * BG_XROW;
constexpr int UG = DUAL ? 16 : 32;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
__shared__ __align__(8) uint64_t full[T2_STAGES], empty[T2_STAGES];
const int tid = threadIdx.x, warp = tid >> 5;
if (tid == 0) {
for (int i = 0; i < T2_STAGES; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 8); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int ntiles_total = meta->nchunks * UG;
if (warp == 8) {
if ((tid & 31) == 0) {
int it = 0;
int tile, kb, ke, np;
for (int item = 0; t2_item(item, ntiles_total, tile, kb, ke, np); item++) {
const int ci = tile / UG, ug = tile % UG;
const int e = meta->chunk_e[ci], tok0 = meta->chunk_tok0[ci];
const int ntok = min(BG_TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const int nj = (ntok + 7) >> 3;
const CUtensorMap* map = &xm.m[nj - 1];
const uint8_t* wbase = wL + ((size_t)(e * 32 + (DUAL ? 2 * ug : ug)) * 64) * (DUAL ? WBYTES / 2 : WBYTES);
const uint32_t bytes = WBYTES + nj * 8 * 128;
for (int kg = kb; kg < ke; kg++, it++) {
const int st = it % T2_STAGES;
if (it >= T2_STAGES) mbar_wait(empty + st, ((it / T2_STAGES) - 1) & 1);
uint8_t* base = smem + st * STAGE;
mbar_expect_tx(full + st, bytes);
if (DUAL) {
bulk_g2s_nc(base, wbase + (size_t)kg * (WBYTES / 2), WBYTES / 2, full + st);
bulk_g2s_nc(base + WBYTES / 2, wbase + (size_t)(64 + kg) * (WBYTES / 2), WBYTES / 2, full + st);
} else {
bulk_g2s_nc(base, wbase + (size_t)kg * WBYTES, WBYTES, full + st);
}
tma2d_bf(base + XOFF, map, kg * 64, slot0, full + st);
}
}
}
return;
}
__shared__ int s_flag;
int it = 0;
int tile, kb, ke, np;
for (int item = 0; t2_item(item, ntiles_total, tile, kb, ke, np); item++) {
const int ci = tile / UG, ug = tile % UG;
const int e = meta->chunk_e[ci], tok0 = meta->chunk_tok0[ci];
const int ntok = min(BG_TOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const int nj = (ntok + 7) >> 3;
const float gs = gscale[e];
switch (nj) {
case 1: t2_consume<(DUAL ? 2 : TILES), 1, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 2: t2_consume<(DUAL ? 2 : TILES), 2, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 3: t2_consume<(DUAL ? 2 : TILES), 3, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 4: t2_consume<(DUAL ? 2 : TILES), 4, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 5: t2_consume<(DUAL ? 2 : TILES), 5, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 6: t2_consume<(DUAL ? 2 : TILES), 6, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
case 7: t2_consume<(DUAL ? 2 : TILES), 7, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
default: t2_consume<(DUAL ? 2 : TILES), 8, DUAL>(smem, STAGE, XOFF, full, empty, it, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag); break;
}
}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static void make_xmaps(XMaps& xm, const void* ptr, int rows) {
if (!g_enc) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_enc, cudaEnableDefault, &q); }
for (int j = 0; j < 8; j++) {
cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
cuuint64_t strides[1] = {4096 * 2};
cuuint32_t box[2] = {64, (cuuint32_t)(8 * (j + 1))};
cuuint32_t es[2] = {1, 1};
CUresult r = g_enc(&xm.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
}
}

void moe_big2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt) {
auto stream = at::cuda::getCurrentCUDAStream();
static int sms = 0;
const int st1 = T2_STAGES * (9216 + BG_TOK * BG_XROW) + 1024;
const int st2 = T2_STAGES * (5120 + BG_TOK * BG_XROW) + 1024;
if (!sms) {
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(gemm_t2<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
cudaFuncSetAttribute(gemm_t2<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
}
int n = ids.numel(), M = x.size(0);
int nslots = xg.size(0);
XMaps m1, m2;
make_xmaps(m1, xg.data_ptr(), nslots);
make_xmaps(m2, inter.data_ptr(), nslots);
BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
const int rg_bytes = (((n + 31) / 32 + 1) * NE * 2 + 15) / 16 * 16 + n * 4;
{
static bool rg_set = false;
if (!rg_set) { cudaFuncSetAttribute(route_gather, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024); rg_set = true; }
}
route_gather<<<sms, 1024, rg_bytes, stream>>>(ids.data_ptr<int>(), wts.data_ptr<float>(), n, (int)local_start,
slot_tok.data_ptr<int>(), slot_w.data_ptr<float>(), tok_slot.data_ptr<int>(), bm,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()));
gemm_t2<2, 0><<<g1 > 0 ? (int)g1 : 2 * sms, 288, st1, stream>>>(w1L.data_ptr<uint8_t>(), m1, bm, gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>());
gemm_t2<1, 1><<<g2 > 0 ? (int)g2 : 2 * sms, 288, st1, stream>>>(w2L.data_ptr<uint8_t>(), m2, bm, gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>() + 2048);
combine_big<<<M, 512, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()), tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
"""

N_CPP_SRC = r"""
void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
               torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
               torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor tok_slot, torch::Tensor segcnt, torch::Tensor out);
void moe_big2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt);
"""

N__ext = _bg_load(name="okc_moe_m5", cpp_sources=N_CPP_SRC, cuda_sources=N_CUDA_SRC, functions=["moe_small", "moe_big2"],
                   extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=16", "-DSTAGES=2", "-DIPW=3",
                                      "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                   extra_ldflags=["-lcuda"], verbose=False)



class N_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor




N_BITPOS = [(6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (13, 10, 11, 14)]


def N__lane_index(device):
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    r = torch.arange(4, device=device)
    h = torch.arange(2, device=device)
    row = g[:, None, None] + 8 * (r[None, :, None] & 1)
    kk = 2 * t[:, None, None] + h[None, None, :] + 8 * (r[None, :, None] >> 1)
    flat = (row * 16 + kk).expand(32, 4, 2)
    pos = (3 - r)[None, :, None] + 4 * h[None, None, :]
    return flat.reshape(-1), pos.expand(32, 4, 2).reshape(32, 8)


def N__pack_tiles(packed, sf, n_tiles):
    """packed uint8 [E, R, K/2], sf fp8 [E, R, K/16] with R = n_tiles*256*16 rows ordered (tile, unit, row).
    Returns uint8 [E, 256, 64, n_tiles*512 + n_tiles*64]."""
    E, R, K2 = packed.shape
    K = K2 * 2
    dev = packed.device
    flat, pos = N__lane_index(dev)
    out_w = []
    out_s = []
    for e in range(E):
        p = packed[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(R, K)
        c = codes.view(n_tiles, 256, 16, 64, 4, 16).permute(1, 3, 0, 4, 2, 5)
        c = c.reshape(256, 64, n_tiles, 4, 256)[..., flat].view(256, 64, n_tiles, 4, 32, 8)
        c = c.permute(0, 1, 2, 4, 3, 5).to(torch.int64)
        words = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for j in range(8):
            r, h = j // 2, j % 2
            code = c[..., j]
            for b, p in enumerate(N_BITPOS[r]):
                words |= ((code >> b) & 1) << (p + 16 * h)
        words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous().view(torch.uint8).view(256, 64, n_tiles * 512)
        s = sf[e].view(torch.uint8).view(n_tiles, 256, 16, 64, 4).permute(1, 3, 0, 2, 4)
        s = s.reshape(256, 64, n_tiles * 64)
        out_w.append(words)
        out_s.append(s)
    return torch.cat((torch.stack(out_w), torch.stack(out_s)), dim=-1).contiguous()


def N__scales_ok(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())



def N__marlin_prepare(weights):
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    sl = slice(0, N_LOCAL)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    device = weights["w13"].device
    expert_map = torch.full((N_N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:N_LOCAL] = torch.arange(N_LOCAL, dtype=torch.int32, device=device)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
            "workspace": marlin_make_workspace(device, max_blocks_per_sm=4)}


def N__marlin_forward(data, bank, norm_w):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * N_TOP_K / N_LOCAL / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_N_EXPERTS)
    cache2 = torch.empty((num_tokens * N_TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * N_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * N_TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * N_TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
                                   sorted_ids, block_experts, n_padded, topk_weights, top_k=N_TOP_K,
                                   size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
                              sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
                              size_m=num_tokens * N_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, N_TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=norm_w, eps=1e-8, weight_first=True,
                                               slot_expert_ids=local_ids)


def N_prepare(weights):
    dev = weights["w13"].device
    sl = slice(0, N_LOCAL)
    state = {"norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous()}
    state["fast"] = N__scales_ok(weights["w13_sf"][sl]) and N__scales_ok(weights["w2_sf"][sl])
    if state["fast"]:
        state["w1p"] = N__pack_tiles(weights["w13"][sl], weights["w13_sf"][sl], 2)
        state["w2p"] = N__pack_tiles(weights["w2"][sl], weights["w2_sf"][sl], 1)
        state["gs1"] = (weights["w13_gs"][sl].float() * 2.0 ** 30).contiguous()
        state["gs2"] = (weights["w2_gs"][sl].float() * 2.0 ** 30).contiguous()
    state["hbuf"] = torch.zeros((2112, 2 * N_I), dtype=torch.float32, device=dev)
    state["ybuf"] = torch.zeros((2112, N_H), dtype=torch.float32, device=dev)
    state["bar"] = torch.zeros(1, dtype=torch.int32, device=dev)
    state["tok_slot"] = torch.zeros(N_BIG_MAX * N_TOP_K, dtype=torch.int32, device=dev)
    state["segcnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    if state["fast"]:
        state["w1L"] = state["w1p"].view(N_LOCAL, 32, 8, 64, 1152).permute(0, 1, 3, 2, 4).contiguous()
        state["w2L"] = state["w2p"].view(N_LOCAL, 32, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous()
        nb = N_BIG_MAX * N_TOP_K
        state["b_slot_tok"] = torch.zeros(nb, dtype=torch.int32, device=dev)
        state["b_slot_w"] = torch.zeros(nb, dtype=torch.float32, device=dev)
        state["b_tok_slot"] = torch.zeros(nb, dtype=torch.int32, device=dev)
        state["b_meta"] = torch.zeros(4096, dtype=torch.int32, device=dev)
        state["b_inter"] = torch.zeros((nb, N_I), dtype=torch.bfloat16, device=dev)
        state["b_y"] = torch.zeros((nb, N_H), dtype=torch.bfloat16, device=dev)
        state["b_xg"] = torch.zeros((nb, N_H), dtype=torch.bfloat16, device=dev)
        state["b_ws"] = torch.zeros((nb, 2 * N_I), dtype=torch.float32, device=dev)
        state["b_cnt"] = torch.zeros(16384, dtype=torch.int32, device=dev)
    state["marlin"] = N__marlin_prepare(weights)
    torch.cuda.synchronize()
    return state


def N_kernel_fn(data, state):
    x = data["hidden_states"]
    M = x.shape[0]
    cfg = data["config"]
    if not state["fast"] or M > N_BIG_MAX or cfg["local_start"] != 0 or cfg["local_count"] != N_LOCAL:
        return N__marlin_forward(data, state["marlin"], state["norm_w"])
    out = torch.empty((M, N_H), dtype=torch.bfloat16, device=x.device)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    if M <= N_SMALL_MAX:
        N__ext.moe_small(x.contiguous(), ids, wts, 0, state["w1p"], state["w2p"], state["gs1"], state["gs2"],
                       state["norm_w"], state["hbuf"], state["ybuf"], state["bar"], state["tok_slot"], state["segcnt"], out)
    else:
        N__ext.moe_big2(x.contiguous(), ids, wts, 0, state["w1L"], state["w2L"], state["gs1"], state["gs2"],
                      state["norm_w"], state["b_slot_tok"], state["b_slot_w"], state["b_tok_slot"], state["b_meta"],
                      state["b_xg"], state["b_inter"], state["b_y"], out, 0, 0, state["b_ws"], state["b_cnt"])
    return out





"""Routed experts, NVFP4 weights, BF16 activations: custom grouped GEMV path for small batches.

Small batches (<= 64 tokens): four kernels
  route   : per-expert token lists (slots), zero the norm accumulators
  gemm1   : h = x @ W13^T for each (expert, 16 gate rows + 16 up rows) unit; SiLU(gate)*up -> inter (bf16)
  gemm2   : y = inter @ W2^T per (expert, 16 output rows); y (bf16) and sum of squares of y*(1+w)
  combine : out[t] = sum_k w_k * rmsnorm(y_k * (1+w))
Weights are repacked in prepare() so each lane's mma.m16n8k16 A fragment for 4 k-steps is one
16-byte load; E2M1 -> BF16 by bit placement (exponent offset folded into the scales and the
FP32 epilogue), E4M3 block scales -> BF16 by bit placement. Larger batches use SGLang's Marlin
path for now.
"""

from typing import TypedDict
import types

import torch
from torch.utils.cpp_extension import load_inline

S_N_EXPERTS = 256
S_TOP_K = 8
S_LOCAL = 32
S_H = 4096
S_I = 4096
S_NT = 16
S_SMALL_MAX = 32
S_BIG_MAX = 1024

S_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>











#ifndef NTOK
#define NTOK 16
#endif
#ifndef CW
#define CW 16
#endif
#ifndef STAGES
#define STAGES 4
#endif
#ifndef L2PF_BYTES
#define L2PF_BYTES (0u)
#endif
#define NE 32
#define KGROUPS 64
#define UNITS 256
#define XS_STRIDE (4096 + 8)
#define MAXN 512
#ifndef IPW
#define IPW 1
#endif
#define STAGE_BYTES (CW * IPW * 1152)

struct Params {
const uint8_t* w1p; const uint8_t* w2p;
const __nv_bfloat16* x; const int* ids; const float* wts;
const float* gs1; const float* gs2; const __nv_bfloat16* nw;
float* hbuf; float* ybuf; __nv_bfloat16* out;
unsigned int* bar; int* tok_slot_g; int* seg_cnt;
int M; int local_start;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t fp4pair(uint32_t q) { return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u); }
__device__ __forceinline__ uint32_t scale2(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return v * 16u + 0x6C006C00u;
}

__device__ __forceinline__ uint32_t imul(uint32_t a, uint32_t b) { uint32_t r; asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imulhi(uint32_t a, uint32_t b) { uint32_t r; asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }

__device__ __forceinline__ void dq4(uint32_t w, uint32_t scg, uint32_t sc8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
a0 = hmul2(w & M0, scg);
a1 = hmul2(imul(w, 8u) & M0, sc8);
a2 = hmul2(imul(w, 64u) & M0, scg);
uint32_t t = (imul(w, 2u) & 0x80008000u) | (imulhi(w, 1u << 29) & 0x01800180u) | (imulhi(w, 1u << 25) & 0x00400040u);
a3 = hmul2(t, sc8);
}
__device__ __forceinline__ uint32_t scale2m(uint32_t s, int ks) {
uint32_t v = prmt(s, 0u, 0x4040u + 0x0101u * ks);
return imad(v, 16u, 0x6C006C00u);
}


__device__ __forceinline__ void dq4b(uint32_t w, uint32_t spg, uint32_t sp8, int hsel, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 sg2 = *reinterpret_cast<__nv_bfloat162*>(&spg), s82 = *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg = hsel ? __high2bfloat162(sg2) : __low2bfloat162(sg2);
__nv_bfloat162 b8 = hsel ? __high2bfloat162(s82) : __low2bfloat162(s82);
uint32_t c0 = w & M0, c1 = (w << 3) & M0, c2 = (w << 6) & M0;
uint32_t c3 = ((w << 1) & 0x80008000u) | ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void dq4x(uint32_t w, uint32_t spg, uint32_t sp8, int hsel, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 sg2 = *reinterpret_cast<__nv_bfloat162*>(&spg), s82 = *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg = hsel ? __high2bfloat162(sg2) : __low2bfloat162(sg2);
__nv_bfloat162 b8 = hsel ? __high2bfloat162(s82) : __low2bfloat162(s82);
uint32_t c0 = w & M0, c1 = __funnelshift_l(w, w, 6) & M0, c2 = __funnelshift_l(w, w, 10) & M0;
uint32_t c3 = ((w << 4) ^ (w >> 4)) & M0;
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void dq4xs(uint32_t w, uint32_t spg, uint32_t sp8, int hsel, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 sg2 = *reinterpret_cast<__nv_bfloat162*>(&spg), s82 = *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg = hsel ? __high2bfloat162(sg2) : __low2bfloat162(sg2);
__nv_bfloat162 b8 = hsel ? __high2bfloat162(s82) : __low2bfloat162(s82);
uint32_t c0 = w & M0, c1 = (w << 6) & M0, c2 = __funnelshift_l(w, w, 10) & M0;
uint32_t c3 = ((w << 4) ^ (w >> 4)) & M0;
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void t3_wait(uint32_t a, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity), "n"(20000) : "memory");
}
__device__ __forceinline__ void t3_arrive(uint32_t a) {
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint4 t3_ld16(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
return v;
}
__device__ __forceinline__ uint32_t smem_u32_(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4s(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32_(p)));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(b)), "r"(parity), "n"(20000) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void l2_prefetch(const void* src, uint32_t bytes) {
uint64_t pol = pol_last();
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(CW * 32)); }

#define MAXL 2112
#define MAXQ (MAXL / 32 + 2)
struct Route {
int cnt[NE];
int off[NE + 1];
int base[NE + 1];
short slot_tok[MAXL];
float slot_w[MAXL];
unsigned short wcnt[MAXQ][NE];
};


__device__ __forceinline__ void split(long long total, long long& a, long long& b) {
a = total * blockIdx.x / gridDim.x;
b = total * (blockIdx.x + 1) / gridDim.x;
}

__device__ __forceinline__ void find_seg(const Route& R, long long i0, long long b, int& e, int& ch,
long long& i1, long long& unit0) {
int u = (int)(i0 / KGROUPS);
e = 0;
while (e < NE - 1 && R.base[e + 1] <= u) e++;
ch = (u - R.base[e]) / UNITS;
unit0 = (long long)(R.base[e] + ch * UNITS);
long long seg_end = (unit0 + UNITS) * KGROUPS;
i1 = b < seg_end ? b : seg_end;
}

template <int TILES>
__device__ __forceinline__ void produce(const Route& R, const uint8_t* wp, uint8_t* ring, uint64_t* full,
uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * IPW * ITEM;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW * IPW - 1) / (CW * IPW);
const uint8_t* src = wp + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * ITEM;
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
mbar_wait(empty + s, ((id / STAGES) & 1) ^ 1);
uint32_t bytes = min(CW * IPW, nitems - c * CW * IPW) * ITEM;
mbar_expect_tx(full + s, bytes);
bulk_g2s(ring + s * STAGE_BYTES, src + (long long)c * CHUNK, bytes, full + s, TILES == 2 ? pol_first() : pol_first());
}
chunk_id += nchunks;
i0 = i1;
}
}

template <int TILES>
__device__ __forceinline__ void consume(const Route& R, const Params& P, __nv_bfloat16* xs, uint8_t* ring,
uint64_t* full, uint64_t* empty, uint32_t& chunk_id) {
constexpr int ITEM = TILES * 576;
constexpr int CHUNK = CW * IPW * ITEM;
constexpr int OUTW = TILES * 4096;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
float* outbuf = TILES == 2 ? P.hbuf : P.ybuf;
const float* gscale = TILES == 2 ? P.gs1 : P.gs2;
long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long i0 = a;
while (i0 < b) {
int e, ch; long long i1, unit0;
find_seg(R, i0, b, e, ch, i1, unit0);
int nt = min(NTOK, R.cnt[e] - ch * NTOK);
int slot0 = R.off[e] + ch * NTOK;
int nitems = (int)(i1 - i0);
int nchunks = (nitems + CW * IPW - 1) / (CW * IPW);
const int segid = (int)(unit0 / UNITS);
if (TILES == 1 && threadIdx.x == 0) {

while (true) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(P.seg_cnt + segid) : "memory");
if (v >= UNITS * KGROUPS) break;
__nanosleep(64);
}
}
consumer_sync();
for (int idx = threadIdx.x; idx < nt * 512; idx += CW * 32) {
int r = idx >> 9, c8 = (idx & 511) * 8;
uint4 v;
if (TILES == 2) {
v = *reinterpret_cast<const uint4*>(P.x + (size_t)R.slot_tok[slot0 + r] * 4096 + c8);
} else {
const float* hr = P.hbuf + (size_t)(slot0 + r) * 8192;
float4 g0 = __ldcg(reinterpret_cast<const float4*>(hr + c8)), g1 = __ldcg(reinterpret_cast<const float4*>(hr + c8 + 4));
float4 u0 = __ldcg(reinterpret_cast<const float4*>(hr + 4096 + c8)), u1 = __ldcg(reinterpret_cast<const float4*>(hr + 4100 + c8));
float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
float uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
__nv_bfloat16* vb = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
for (int k = 0; k < 8; k++) {
float hg = __bfloat162float(__float2bfloat16(gg[k]));
float hu = __bfloat162float(__float2bfloat16(uu[k]));
vb[k] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
}
*reinterpret_cast<uint4*>(xs + r * XS_STRIDE + c8) = v;
}
consumer_sync();
const int ntiles = (nt + 7) >> 3;
float acc[TILES][2][4];
#pragma unroll
for (int T = 0; T < TILES; T++)
#pragma unroll
for (int nn = 0; nn < 2; nn++) acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
const float gs = gscale[e];
for (int c = 0; c < nchunks; c++) {
uint32_t id = chunk_id + c;
int s = id % STAGES;
mbar_wait(full + s, (id / STAGES) & 1);
#pragma unroll
for (int sub = 0; sub < IPW; sub++) {
const int it = c * CW * IPW + sub * CW + warp;
if (it < nitems) {
long long gi = i0 + it;
int kg = (int)(gi & (KGROUPS - 1));
const uint8_t* st = ring + s * STAGE_BYTES + (sub * CW + warp) * ITEM;
uint4 w[TILES];
uint32_t sg[TILES], s8[TILES];
#pragma unroll
for (int T = 0; T < TILES; T++) {
w[T] = *reinterpret_cast<const uint4*>(st + T * 512 + lane * 16);
}
if (TILES == 2) {
uint4 sc = *reinterpret_cast<const uint4*>(st + 1024 + g * 16);
sg[0] = sc.x; s8[0] = sc.y; sg[TILES - 1] = sc.z; s8[TILES - 1] = sc.w;
} else {
uint2 sc = *reinterpret_cast<const uint2*>(st + 512 + g * 8);
sg[0] = sc.x; s8[0] = sc.y;
}
uint32_t ug[TILES], vg[TILES], u8[TILES], v8[TILES];
#pragma unroll
for (int T = 0; T < TILES; T++) {
ug[T] = (sg[T] & 0x00FF00FFu) * 16u + 0x6C006C00u; vg[T] = ((sg[T] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
u8[T] = (s8[T] & 0x00FF00FFu) * 16u + 0x6C006C00u; v8[T] = ((s8[T] >> 8) & 0x00FF00FFu) * 16u + 0x6C006C00u;
}
const __nv_bfloat16* xrow = xs + g * XS_STRIDE + kg * 64 + 2 * t;
uint32_t bb[8];
{
const int mi = lane >> 3, rr = lane & 7;
const __nv_bfloat16* p0 = xs + rr * XS_STRIDE + kg * 64 + mi * 8;
ldsm_x4s(bb[0], bb[1], bb[2], bb[3], p0);
ldsm_x4s(bb[4], bb[5], bb[6], bb[7], p0 + 32);
}
#pragma unroll
for (int ks = 0; ks < 4; ks++) {
uint32_t b00 = bb[2 * ks], b01 = bb[2 * ks + 1];
uint32_t b10 = 0, b11 = 0;
#pragma unroll
for (int T = 0; T < TILES; T++) {
uint32_t ws = ks == 0 ? w[T].x : ks == 1 ? w[T].y : ks == 2 ? w[T].z : w[T].w;
uint32_t a0, a1, a2, a3;
dq4b(ws, (ks & 1) ? vg[T] : ug[T], (ks & 1) ? v8[T] : u8[T], ks >> 1, a0, a1, a2, a3);
mma16816(acc[T][0], a0, a1, a2, a3, b00, b01);
if (ntiles > 1) mma16816(acc[T][1], a0, a1, a2, a3, b10, b11);
}
}
bool last = (kg + CW >= KGROUPS) || (it + CW >= nitems);
if (last) {
int jt = (int)(gi / KGROUPS - unit0);
int r0 = jt * 16 + g, r1 = r0 + 8;
#pragma unroll
for (int nn = 0; nn < 2; nn++) {
if (nn < ntiles) {
int tok0 = nn * 8 + 2 * t, tok1 = tok0 + 1;
#pragma unroll
for (int T = 0; T < TILES; T++) {
float* o0 = outbuf + (size_t)(slot0 + tok0) * OUTW + T * 4096;
float* o1 = outbuf + (size_t)(slot0 + tok1) * OUTW + T * 4096;
if (tok0 < nt) { red_add(o0 + r0, acc[T][nn][0] * gs); red_add(o0 + r1, acc[T][nn][2] * gs); }
if (tok1 < nt) { red_add(o1 + r0, acc[T][nn][1] * gs); red_add(o1 + r1, acc[T][nn][3] * gs); }
acc[T][nn][0] = acc[T][nn][1] = acc[T][nn][2] = acc[T][nn][3] = 0.f;
}
}
}
}
}
}
__syncwarp();
if (lane == 0) mbar_arrive(empty + s);
}
if (TILES == 2) {
consumer_sync();
if (threadIdx.x == 0) { __threadfence(); atomicAdd(P.seg_cnt + segid, nitems); }
}
chunk_id += nchunks;
i0 = i1;
}
}


__device__ __forceinline__ void grid_barrier(unsigned int* bar) {
consumer_sync();
if (threadIdx.x == 0) {
__threadfence();

unsigned int old = atomicAdd(bar, blockIdx.x == 0 ? 257u - gridDim.x : 1u);
unsigned int target = (old / ((gridDim.x & ~0xFFu) | 0x100u) + 1) * ((gridDim.x & ~0xFFu) | 0x100u);
while (true) {
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar));
if ((int)(v - target) >= 0) break;
}
__threadfence();
}
consumer_sync();
}

__global__ void __launch_bounds__(CW * 32 + 32, 1) moe_fused(Params P) {
extern __shared__ __align__(128) uint8_t smem[];
uint64_t* full = reinterpret_cast<uint64_t*>(smem);
uint64_t* empty = full + STAGES;
Route& R = *reinterpret_cast<Route*>(smem + 128);
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 128 + ((sizeof(Route) + 127) / 128) * 128);
uint8_t* ring = reinterpret_cast<uint8_t*>(xs) + NTOK * XS_STRIDE * 2;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int n = P.M * 8;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) { mbar_init(full + s, 1); mbar_init(empty + s, CW); }
asm volatile("fence.mbarrier_init.release.cluster;");
}

{
const int nthreads = blockDim.x, nwarps = nthreads >> 5, nq = (n + 31) >> 5;
for (int i = tid; i < nq * NE; i += nthreads) (&R.wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = P.ids[i] - P.local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) R.wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = R.wcnt[q][tid]; R.wcnt[q][tid] = (unsigned short)c; c += v; }
R.cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, b = 0;
for (int e = 0; e < NE; e++) {
R.off[e] = o; R.base[e] = b;
o += R.cnt[e];
b += ((R.cnt[e] + NTOK - 1) / NTOK) * UNITS;
}
R.off[NE] = o; R.base[NE] = b;
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = P.ids[i] - P.local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = R.off[e] + R.wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
R.slot_tok[s] = (short)(i >> 3); R.slot_w[s] = P.wts[i];
}
if (blockIdx.x == 0) P.tok_slot_g[i] = s;
}
}
__syncthreads();
}

if (warp == CW) {
if (lane == 0) {

long long a, b;
split((long long)R.base[NE] * KGROUPS, a, b);
long long cap = (long long)(L2PF_BYTES / gridDim.x) / 576;
long long i0 = a;
long long lim = a + cap < b ? a + cap : b;
while (i0 < lim) {
int e, ch; long long i1, unit0;
find_seg(R, i0, lim, e, ch, i1, unit0);
if (ch == 0) {
const uint8_t* src = P.w2p + ((long long)e * UNITS * KGROUPS + (i0 - unit0 * KGROUPS)) * 576;
long long bytes = (i1 - i0) * 576;
for (long long o = 0; o < bytes; o += 65536) l2_prefetch(src + o, (uint32_t)min(65536LL, bytes - o));
}
i0 = i1;
}
uint32_t chunk_id = 0;
produce<2>(R, P.w1p, ring, full, empty, chunk_id);
produce<1>(R, P.w2p, ring, full, empty, chunk_id);
}
return;
}
uint32_t chunk_id = 0;
consume<2>(R, P, xs, ring, full, empty, chunk_id);
consume<1>(R, P, xs, ring, full, empty, chunk_id);
grid_barrier(P.bar);

{
const int nslots = R.off[NE];
if (blockIdx.x == 0)
for (int i = tid; i < R.base[NE] / UNITS; i += CW * 32) P.seg_cnt[i] = 0;
const size_t nfl4 = (size_t)nslots * 8192 / 4;
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
for (size_t i = (size_t)blockIdx.x * (CW * 32) + tid; i < nfl4; i += (size_t)gridDim.x * (CW * 32))
reinterpret_cast<float4*>(P.hbuf)[i] = zero;
}
__shared__ float red[8][CW];
for (int tk = blockIdx.x; tk < P.M; tk += gridDim.x) {
const int c = tid * 8;
const bool act = c < 4096;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = __ldcg(P.tok_slot_g + tk * 8 + k);
float nwf[8];
float z[8][8];
float sq[8];
if (act) {
uint4 nv = *reinterpret_cast<const uint4*>(P.nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
for (int i = 0; i < 8; i++) nwf[i] = __bfloat162float(n8[i]);
}
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (act && sl[k] >= 0) {
float* yr = P.ybuf + (size_t)sl[k] * 4096 + c;
float4 y0 = __ldcg(reinterpret_cast<float4*>(yr)), y1 = __ldcg(reinterpret_cast<float4*>(yr + 4));
float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(__float2bfloat16(yv[i])) * nwf[i]; sq[k] += z[k][i] * z[k][i]; }
float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
*reinterpret_cast<float4*>(yr) = zero; *reinterpret_cast<float4*>(yr + 4) = zero;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
consumer_sync();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < CW; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * R.slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
if (act) {
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(P.out + (size_t)tk * 4096 + c) = o;
}
consumer_sync();
}
}

static int g_sms = 0;
static size_t smem_bytes() {
return 128 + ((sizeof(Route) + 127) / 128) * 128 + (size_t)NTOK * XS_STRIDE * 2 + (size_t)STAGES * STAGE_BYTES;
}

void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor tok_slot, torch::Tensor segcnt, torch::Tensor out) {
auto stream = at::cuda::getCurrentCUDAStream();
if (!g_sms) {
cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes());
}
Params P;
P.w1p = w1p.data_ptr<uint8_t>(); P.w2p = w2p.data_ptr<uint8_t>();
P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); P.ids = ids.data_ptr<int>(); P.wts = wts.data_ptr<float>();
P.gs1 = gs1.data_ptr<float>(); P.gs2 = gs2.data_ptr<float>();
P.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
P.hbuf = hbuf.data_ptr<float>(); P.ybuf = ybuf.data_ptr<float>();
P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
P.bar = reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
P.tok_slot_g = tok_slot.data_ptr<int>();
P.seg_cnt = segcnt.data_ptr<int>();
P.M = x.size(0); P.local_start = (int)local_start;
TORCH_CHECK(g_sms <= 256, "moe_fused grid barrier needs <= 256 CTAs");
moe_fused<<<g_sms, CW * 32 + 32, smem_bytes(), stream>>>(P);
}


#define BG_UNITS 8
#define BG_TOK 32
#define BG_TOK1 96
#ifndef MX_RP2_TOK
#define MX_RP2_TOK 32
#endif
#ifndef MX_RP2_KG
#define MX_RP2_KG 2
#endif
#ifndef MX_B_NST
#define MX_B_NST 4
#endif
#ifndef MX_B_ORDER
#define MX_B_ORDER 1
#endif
#ifndef MX_B_GRID
#define MX_B_GRID 1
#endif
#ifndef MX_B_LAUNCH
#define MX_B_LAUNCH 1
#endif
static_assert(MX_B_LAUNCH || MX_RP2_TOK == 0, "prefill-MX RP2B: the 2-tile items need their kernel");
static_assert(MX_RP2_TOK >= 0 && MX_RP2_TOK <= 32, "prefill-MX RP2B: nj <= 4");
#define BG_STAGES 5
#define BG_XROW 128

struct BigMeta {
int cnt[NE]; int off[NE + 1];
int nchunks; int chunk_e[512]; int chunk_tok0[512];
int nchunks1; int chunk1_e[512]; int chunk1_tok0[512];
int chunk1_ord[512];
int nchunks1_all;
};



__global__ void __launch_bounds__(1024) route_gather(const int* __restrict__ ids, const float* __restrict__ wts, int n, int local_start,
int* __restrict__ slot_tok, float* __restrict__ slot_w, int* __restrict__ tok_slot,
BigMeta* __restrict__ meta, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xg) {
__shared__ short s_tok[8192];
const bool w0 = blockIdx.x == 0;
__shared__ unsigned short wcnt[(8192 + 31) / 32 + 1][NE];
__shared__ int cnt[NE], off[NE + 1];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
const int nq = (n + 31) >> 5;
for (int i = tid; i < nq * NE; i += blockDim.x) (&wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = ids[i] - local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = wcnt[q][tid]; wcnt[q][tid] = (unsigned short)c; c += v; }
cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, nc = 0, nc1 = 0;
for (int e = 0; e < NE; e++) {
off[e] = o;
if (w0) { meta->off[e] = o; meta->cnt[e] = cnt[e];
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK) { meta->chunk_e[nc] = e; meta->chunk_tok0[nc] = t0; nc++; }
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK1) { meta->chunk1_e[nc1] = e; meta->chunk1_tok0[nc1] = t0; nc1++; } }
o += cnt[e];
}
off[NE] = o; if (w0) { meta->off[NE] = o; meta->nchunks = nc; meta->nchunks1 = nc1; meta->nchunks1_all = nc1; }
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = ids[i] - local_start; if (v >= 0 && v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = off[e] + wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
s_tok[s] = i >> 3;
if (w0) { slot_tok[s] = i >> 3; slot_w[s] = wts[i]; }
}
if (w0) tok_slot[i] = s;
}
}
__syncthreads();
const int nsl = off[NE];
for (int sl = blockIdx.x * 2 + (threadIdx.x >> 9); sl < nsl; sl += gridDim.x * 2) {
const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)s_tok[sl] * 4096);
uint4* dst = reinterpret_cast<uint4*>(xg + (size_t)sl * 4096);
dst[threadIdx.x & 511] = src[threadIdx.x & 511];
}
}


__device__ __forceinline__ float rn_fma(float a, float b, float c) { float r; asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float rn_mul(float a, float b) { float r; asm("mul.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float rn_add(float a, float b) { float r; asm("add.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float rn_rsqrt(float a) { float r; asm("rsqrt.approx.f32 %0,%1;" : "=f"(r) : "f"(a)); return r; }
__global__ void __launch_bounds__(1024) route_gather_n(const int* __restrict__ ids, const float* __restrict__ wts, int n, const int* __restrict__ lsp,
int* __restrict__ slot_tok, float* __restrict__ slot_w, int* __restrict__ tok_slot,
BigMeta* __restrict__ meta, const __nv_bfloat16* __restrict__ x, const float* __restrict__ nw, float eps,
__nv_bfloat16* __restrict__ xg) {
__shared__ short s_ts[8192];
__shared__ float nred[2][2][16];
const bool w0 = blockIdx.x == 0;
__shared__ unsigned short wcnt[(8192 + 31) / 32 + 1][NE];
__shared__ int cnt[NE], off[NE + 1];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
const int nq = (n + 31) >> 5;
const int ls = *lsp;


const int half = tid >> 9, ht = tid & 511, hw = ht >> 5, c = ht * 8, T = n >> 3;
const float4 w0v = *reinterpret_cast<const float4*>(nw + c), w1v = *reinterpret_cast<const float4*>(nw + c + 4);
const float ww[8] = {w0v.x, w0v.y, w0v.z, w0v.w, w1v.x, w1v.y, w1v.z, w1v.w};
int par = 0;
auto norm_row = [&](int tk) -> uint4 {
const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)tk * 4096 + c);
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v);
float f[8], sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) f[i] = __bfloat162float(v8[i]);
#pragma unroll
for (int i = 0; i < 8; i++) sq = rn_fma(f[i], f[i], sq);
#pragma unroll
for (int m = 16; m; m >>= 1) sq = rn_add(sq, __shfl_xor_sync(0xffffffffu, sq, m));
if (lane == 0) nred[half][par][hw] = sq;
asm volatile("bar.sync %0, 512;" :: "r"(1 + half) : "memory");
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot = rn_add(tot, nred[half][par][i]);
par ^= 1;
const float inv = rn_rsqrt(rn_fma(tot, 1.f / 4096.f, eps));
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(rn_mul(rn_mul(f[i], inv), ww[i]));
return o;
};
const int t0 = blockIdx.x * 2 + half;
uint4 o0 = make_uint4(0, 0, 0, 0);
if (t0 < T) o0 = norm_row(t0);
for (int i = tid; i < nq * NE; i += blockDim.x) (&wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = (ids[i] - ls) & 255; if (v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = wcnt[q][tid]; wcnt[q][tid] = (unsigned short)c; c += v; }
cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, nc = 0, nc1 = 0;
for (int e = 0; e < NE; e++) {
off[e] = o;
if (w0) { meta->off[e] = o; meta->cnt[e] = cnt[e];
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK) { meta->chunk_e[nc] = e; meta->chunk_tok0[nc] = t0; nc++; }
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK1) { meta->chunk1_e[nc1] = e; meta->chunk1_tok0[nc1] = t0; nc1++; } }
o += cnt[e];
}
off[NE] = o; if (w0) { meta->off[NE] = o; meta->nchunks = nc; meta->nchunks1 = nc1; meta->nchunks1_all = nc1; }
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = (ids[i] - ls) & 255; if (v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = off[e] + wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
if (w0) { slot_tok[s] = i >> 3; slot_w[s] = wts[i]; }
}
s_ts[i] = (short)s;
if (w0) tok_slot[i] = s;
}
}
__syncthreads();
for (int t = t0; t < T; t += gridDim.x * 2) {
const uint4 o = t == t0 ? o0 : norm_row(t);
#pragma unroll
for (int k = 0; k < 8; k++) {
const int sl = s_ts[t * 8 + k];
if (sl >= 0) *reinterpret_cast<uint4*>(xg + (size_t)sl * 4096 + c) = o;
}
}
}


__device__ __forceinline__ uint64_t make_desc_sw128(const void* p) {
uint32_t a = smem_u32(p);
return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgrs_n8(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n16(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n24(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n32(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n40(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n48(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n56(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n64(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

__device__ __forceinline__ void wgrs_n72(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n80(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n88(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%44,%45,%46,%47}, %48, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wgrs_n96(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0; }"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

template <int NJ>
__device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint64_t db) {
if constexpr (NJ == 1) wgrs_n8(d, a, db);
else if constexpr (NJ == 2) wgrs_n16(d, a, db);
else if constexpr (NJ == 3) wgrs_n24(d, a, db);
else if constexpr (NJ == 4) wgrs_n32(d, a, db);
else if constexpr (NJ == 5) wgrs_n40(d, a, db);
else if constexpr (NJ == 6) wgrs_n48(d, a, db);
else if constexpr (NJ == 7) wgrs_n56(d, a, db);
else if constexpr (NJ == 8) wgrs_n64(d, a, db);
else if constexpr (NJ == 9) wgrs_n72(d, a, db);
else if constexpr (NJ == 10) wgrs_n80(d, a, db);
else if constexpr (NJ == 11) wgrs_n88(d, a, db);
else wgrs_n96(d, a, db);
}



__global__ void __launch_bounds__(512) combine_big(const __nv_bfloat16* __restrict__ ybuf, const int* __restrict__ tok_slot,
const float* __restrict__ slot_w, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out) {
__shared__ float red[8][16];
const int tk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int c = tid * 8;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = tok_slot[tk * 8 + k];
uint4 nv = *reinterpret_cast<const uint4*>(nw + c);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);
float z[8][8], sq[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
sq[k] = 0.f;
if (sl[k] >= 0) {
uint4 yv = *reinterpret_cast<const uint4*>(ybuf + (size_t)sl[k] * 4096 + c);
const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
for (int i = 0; i < 8; i++) { z[k][i] = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); sq[k] += z[k][i] * z[k][i]; }
} else {
#pragma unroll
for (int i = 0; i < 8; i++) z[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int m = 16; m; m >>= 1) sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], m);
if (lane < 8) {
float v = sq[0];
#pragma unroll
for (int k = 1; k < 8; k++) if (lane == k) v = sq[k];
red[lane][warp] = v;
}
__syncthreads();
float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; w++) tot += red[k][w];
float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * slot_w[sl[k]];
#pragma unroll
for (int i = 0; i < 8; i++) acc[i] += z[k][i] * r;
}
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;
}


#include <cudaTypedefs.h>
__device__ __forceinline__ void tma2d_bf(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_nc(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
#include <c10/cuda/CUDAException.h>
struct XMaps { CUtensorMap m[12]; };


__device__ __forceinline__ uint32_t mx_kp_ld2(uint32_t a) { uint16_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory"); return (uint32_t)v; }
__device__ __forceinline__ uint32_t mx_sc_pk(uint32_t s) { return imad(__byte_perm(s, 0u, 0x4140u), 16u, 0x6C006C00u); }
__device__ __forceinline__ void mx_dq4k(uint32_t w, uint32_t p, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
const uint32_t M0 = 0x81C081C0u;
__nv_bfloat162 s2 = *reinterpret_cast<__nv_bfloat162*>(&p);
__nv_bfloat162 bg = __low2bfloat162(s2), b8 = __high2bfloat162(s2);
uint32_t c0 = w & M0, c1 = (w << 6) & M0, c2 = __funnelshift_l(w, w, 10) & M0;
uint32_t c3 = ((w << 4) ^ (w >> 4)) & M0;
__nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
__nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
__nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
__nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}

#ifndef KPS
#define KPS 2
#endif
#define T2_STAGES 5
#ifndef NST1
#define NST1 3
#endif
#ifndef NST2
#define NST2 2
#endif
template <int TILES, int NJ, int MODE, int NST>
__device__ __forceinline__ void t2_consume(const uint8_t* smem, int STAGE, int XOFF, uint64_t* full, uint64_t* empty,
int& cst, int& cph, float gs, int ug, int slot0, int ntok, __nv_bfloat16* __restrict__ out,
int kb, int ke, int nparts, float* __restrict__ ws, int* __restrict__ cnt, int tile,
int* s_flag, int* __restrict__ cdone, int ci, int& pend) {
static_assert(TILES == 1 && MODE != 1, "prefill-MX KPS: 576-B units serve only the RP gemm1 and PL gemm2");
constexpr bool DUAL = MODE == 1;
constexpr bool PL = MODE == 2;
constexpr bool RP = TILES == 1 && MODE == 0;
constexpr int ITEM = TILES * 576;
constexpr int CODE_STRIDE = DUAL ? 640 : 512;
constexpr int SC_OFF = DUAL ? 512 : TILES * 512;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
float d[TILES][4 * NJ];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int i = 0; i < 4 * NJ; i++) d[A][i] = 0.f;

const uint32_t t3_ring = smem_u32(smem), t3_full = smem_u32(full), t3_empty = smem_u32(empty);
const uint32_t t3_wo = (uint32_t)(warp * ITEM + lane * 16);
const uint32_t t3_so = (uint32_t)(warp * ITEM + SC_OFF + g * 8 + t * 2);
uint32_t t3_st = t3_ring + (uint32_t)(cst * (KPS * STAGE));
for (int kg0 = kb; kg0 < ke; kg0 += KPS) {
t3_wait(t3_full + (uint32_t)(cst * 8), (uint32_t)cph);

uint4 mx_w[KPS];
uint32_t mx_s[KPS];
#pragma unroll
for (int sub = 0; sub < KPS; sub++) {
mx_w[sub] = t3_ld16(t3_st + (uint32_t)(sub * STAGE) + t3_wo);
mx_s[sub] = mx_kp_ld2(t3_st + (uint32_t)(sub * STAGE) + t3_so);
}
#pragma unroll
for (int sub = 0; sub < KPS; sub++) {
const uint32_t sb = t3_st + (uint32_t)(sub * STAGE);
const uint64_t db0 = ((uint64_t)0x40000040u << 32) | (uint64_t)(((sb + (uint32_t)XOFF) >> 4) | 0x10000u);
uint4 w[TILES];
uint32_t ug[TILES], vg[TILES], u8[TILES], v8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = mx_w[sub];
ug[A] = mx_sc_pk(mx_s[sub]);
vg[A] = u8[A] = v8[A] = ug[A];
}

constexpr int KG = (NJ <= 8 ? 4 : 2);
uint32_t a[2][KG][TILES][4];
#pragma unroll
for (int kq = 0; kq < 4 / KG; kq++) {
const int bq = (KG == 4) ? sub : kq;
#pragma unroll
for (int kk = 0; kk < KG; kk++) {
const int ks = KG * kq + kk;
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t ws = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
mx_dq4k(ws, ug[A], a[bq & 1][kk][A][0], a[bq & 1][kk][A][1], a[bq & 1][kk][A][2], a[bq & 1][kk][A][3]);
}
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int kk = 0; kk < KG; kk++)
#pragma unroll
for (int A = 0; A < TILES; A++) wg_mma<NJ>(d[A], a[bq & 1][kk][A], db0 + 2 * (KG * kq + kk));
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if (lane == 0) t3_arrive(t3_empty + (uint32_t)(cst * 8));
if (++cst == NST) { cst = 0; cph ^= 1; t3_st = t3_ring; } else { t3_st += (uint32_t)(KPS * STAGE); }
if (MODE == 2 && pend >= 0) {
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cdone + 1024 + pend) : "memory");
pend = -1;
}
}
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
constexpr int WSW = (DUAL || PL) ? 4096 : 8192;
constexpr int TROWS = DUAL ? 256 : (RP ? 64 : 128);
const int cg = (ug * BG_UNITS + warp) * 8 + g;
if (nparts > 1) {

#pragma unroll
for (int j = 0; j < NJ; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
int tk = 8 * j + 2 * t + h;
if (tk < ntok) {
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
if constexpr (RP) {
red_add(wrow + cg, d[0][4 * j + h] * gs);
red_add(wrow + 4096 + cg, d[0][4 * j + h + 2] * gs);
} else {
#pragma unroll
for (int A = 0; A < TILES; A++) {
const int c0 = DUAL ? (ug * 16 + 2 * warp + A) * 16 + g : A * 4096 + r0;
red_add(wrow + c0, d[A][4 * j + h] * gs);
red_add(wrow + c0 + 8, d[A][4 * j + h + 2] * gs);
}
}
}
}
}
__threadfence();
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) *s_flag = atomicAdd(cnt + tile, 1) == nparts - 1;
asm volatile("bar.sync 1, 256;" ::: "memory");
if (*s_flag) {
__threadfence();


constexpr int TPR = 256 / TROWS, FXB = 8;
const int rr = ug * TROWS + (tid % TROWS), tk0 = tid / TROWS;
constexpr bool G1 = RP;
for (int tb = 0; tb < ntok; tb += FXB * TPR) {
float vg[FXB], vu[FXB];
#pragma unroll
for (int i = 0; i < FXB; i++) {
const int tk = tb + tk0 + i * TPR;
vg[i] = 0.f; vu[i] = 0.f;
if (tk < ntok) {
const float* wrow = ws + (size_t)(slot0 + tk) * WSW;
vg[i] = __ldcg(wrow + rr);
if (G1) vu[i] = __ldcg(wrow + 4096 + rr);
}
}
#pragma unroll
for (int i = 0; i < FXB; i++) {
const int tk = tb + tk0 + i * TPR;
if (tk < ntok) {
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
__nv_bfloat16* orow = out + (size_t)(slot0 + tk) * 4096;
if (G1) {
float hg = __bfloat162float(__float2bfloat16(vg[i]));
float hu = __bfloat162float(__float2bfloat16(vu[i]));
orow[rr] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
__stcg(wrow + rr, 0.f); __stcg(wrow + 4096 + rr, 0.f);
} else {
orow[rr] = __float2bfloat16(vg[i]);
__stcg(wrow + rr, 0.f);
}
}
}
}
if (tid == 0) cnt[tile] = 0;
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (MODE == 0 && cdone != nullptr && *s_flag && tid == 0) { __threadfence(); atomicAdd(cdone + ci, 1); }
if (MODE == 2 && cdone != nullptr && *s_flag) pend = ci;
return;
}
#pragma unroll
for (int j = 0; j < NJ; j++) {
int tk[2] = {8 * j + 2 * t, 8 * j + 2 * t + 1};
#pragma unroll
for (int h = 0; h < 2; h++) {
if (tk[h] < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk[h]) * 4096;
if (DUAL) {
#pragma unroll
for (int A = 0; A < 2; A++) {
const int q0 = (ug * 16 + 2 * warp + A) * 16 + g;
orow[q0] = __float2bfloat16(d[A][4 * j + h] * gs);
orow[q0 + 8] = __float2bfloat16(d[A][4 * j + h + 2] * gs);
}
} else if (PL) {
orow[r0] = __float2bfloat16(d[0][4 * j + h] * gs);
orow[r1] = __float2bfloat16(d[0][4 * j + h + 2] * gs);
} else if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(d[0][4 * j + h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(d[TILES - 1][4 * j + h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
float hg = __bfloat162float(__float2bfloat16(d[0][4 * j + h] * gs));
float hu = __bfloat162float(__float2bfloat16(d[0][4 * j + h + 2] * gs));
orow[cg] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
}
}
}
if (MODE == 0 && cdone != nullptr) {
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) { __threadfence(); atomicAdd(cdone + ci, 1); }
}
if (MODE == 2 && cdone != nullptr) pend = ci;
}


template <int NJ, int NST>
__device__ __forceinline__ void t2_consume_rp2(const uint8_t* smem, int STAGE, int XOFF, uint64_t* full, uint64_t* empty,
int& cst, int& cph, float gs, int ug, int slot0, int ntok, __nv_bfloat16* __restrict__ out,
int kb, int ke, int nparts, float* __restrict__ ws, int* __restrict__ cnt, int tile,
int* s_flag, int* __restrict__ cdone, int ci, int& pend) {
constexpr int TILES = 2, MODE = 0;
static_assert(NJ <= 4, "prefill-MX RP2B: 2-tile items are chunks of <= 32 tokens");
constexpr bool DUAL = MODE == 1;
constexpr bool PL = MODE == 2;
constexpr bool RP = TILES == 1 && MODE == 0;
constexpr bool RP2 = TILES == 2 && MODE == 0;
constexpr int ITEM = RP2 ? 576 : TILES * 576;
constexpr int CODE_STRIDE = DUAL ? 640 : 512;
constexpr int SC_OFF = (DUAL || RP2) ? 512 : TILES * 512;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
float d[TILES][4 * NJ];
#pragma unroll
for (int A = 0; A < TILES; A++)
#pragma unroll
for (int i = 0; i < 4 * NJ; i++) d[A][i] = 0.f;

const uint32_t t3_ring = smem_u32(smem), t3_full = smem_u32(full), t3_empty = smem_u32(empty);
const uint32_t t3_wo = (uint32_t)(warp * ITEM + lane * 16);
const uint32_t t3_so = (uint32_t)(warp * ITEM + SC_OFF + g * 8 + t * 2);
uint32_t t3_st = t3_ring + (uint32_t)(cst * (KPS * STAGE));
for (int kg0 = kb; kg0 < ke; kg0 += KPS) {
t3_wait(t3_full + (uint32_t)(cst * 8), (uint32_t)cph);

uint4 mx_w[KPS];
uint32_t mx_s[KPS];
#pragma unroll
for (int sub = 0; sub < KPS; sub++) {
mx_w[sub] = t3_ld16(t3_st + (uint32_t)(sub * STAGE) + t3_wo);
mx_s[sub] = mx_kp_ld2(t3_st + (uint32_t)(sub * STAGE) + t3_so);
}
uint4 mx_wb[KPS];
uint32_t mx_sb[KPS];
#pragma unroll
for (int sub = 0; sub < KPS; sub++) {
mx_wb[sub] = t3_ld16(t3_st + (uint32_t)(sub * STAGE + BG_UNITS * 576) + t3_wo);
mx_sb[sub] = mx_kp_ld2(t3_st + (uint32_t)(sub * STAGE + BG_UNITS * 576) + t3_so);
}
#pragma unroll
for (int sub = 0; sub < KPS; sub++) {
const uint32_t sb = t3_st + (uint32_t)(sub * STAGE);
const uint64_t db0 = ((uint64_t)0x40000040u << 32) | (uint64_t)(((sb + (uint32_t)XOFF) >> 4) | 0x10000u);
uint4 w[TILES];
uint32_t ug[TILES], vg[TILES], u8[TILES], v8[TILES];
#pragma unroll
for (int A = 0; A < TILES; A++) {
w[A] = A == 0 ? mx_w[sub] : mx_wb[sub];
ug[A] = mx_sc_pk(A == 0 ? mx_s[sub] : mx_sb[sub]);
vg[A] = u8[A] = v8[A] = ug[A];
}

constexpr int KG = MX_RP2_KG;
uint32_t a[2][KG][TILES][4];
#pragma unroll
for (int kq = 0; kq < 4 / KG; kq++) {
const int bq = (KG == 4) ? sub : kq;
#pragma unroll
for (int kk = 0; kk < KG; kk++) {
const int ks = KG * kq + kk;
#pragma unroll
for (int A = 0; A < TILES; A++) {
uint32_t ws = ks == 0 ? w[A].x : ks == 1 ? w[A].y : ks == 2 ? w[A].z : w[A].w;
mx_dq4k(ws, ug[A], a[bq & 1][kk][A][0], a[bq & 1][kk][A][1], a[bq & 1][kk][A][2], a[bq & 1][kk][A][3]);
}
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int kk = 0; kk < KG; kk++)
#pragma unroll
for (int A = 0; A < TILES; A++) wg_mma<NJ>(d[A], a[bq & 1][kk][A], db0 + 2 * (KG * kq + kk));
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if (lane == 0) t3_arrive(t3_empty + (uint32_t)(cst * 8));
if (++cst == NST) { cst = 0; cph ^= 1; t3_st = t3_ring; } else { t3_st += (uint32_t)(KPS * STAGE); }
if (MODE == 2 && pend >= 0) {
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cdone + 1024 + pend) : "memory");
pend = -1;
}
}
const int r0 = (ug * BG_UNITS + warp) * 16 + g, r1 = r0 + 8;
constexpr int WSW = (DUAL || PL) ? 4096 : 8192;
constexpr int TROWS = DUAL ? 256 : (RP ? 64 : 128);
const int cg = (ug * BG_UNITS + warp) * 8 + g;
if (nparts > 1) {

#pragma unroll
for (int j = 0; j < NJ; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
int tk = 8 * j + 2 * t + h;
if (tk < ntok) {
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
if constexpr (RP || RP2) {
#pragma unroll
for (int A = 0; A < TILES; A++) {
red_add(wrow + cg + 64 * A, d[A][4 * j + h] * gs);
red_add(wrow + 4096 + cg + 64 * A, d[A][4 * j + h + 2] * gs);
}
} else {
#pragma unroll
for (int A = 0; A < TILES; A++) {
const int c0 = DUAL ? (ug * 16 + 2 * warp + A) * 16 + g : A * 4096 + r0;
red_add(wrow + c0, d[A][4 * j + h] * gs);
red_add(wrow + c0 + 8, d[A][4 * j + h + 2] * gs);
}
}
}
}
}
__threadfence();
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) *s_flag = atomicAdd(cnt + tile, 1) == nparts - 1;
asm volatile("bar.sync 1, 256;" ::: "memory");
if (*s_flag) {
__threadfence();


constexpr int TPR = 256 / TROWS, FXB = 8;
const int rr = ug * (RP2 ? 64 : TROWS) + (tid % TROWS), tk0 = tid / TROWS;
constexpr bool G1 = RP || RP2;
for (int tb = 0; tb < ntok; tb += FXB * TPR) {
float vg[FXB], vu[FXB];
#pragma unroll
for (int i = 0; i < FXB; i++) {
const int tk = tb + tk0 + i * TPR;
vg[i] = 0.f; vu[i] = 0.f;
if (tk < ntok) {
const float* wrow = ws + (size_t)(slot0 + tk) * WSW;
vg[i] = __ldcg(wrow + rr);
if (G1) vu[i] = __ldcg(wrow + 4096 + rr);
}
}
#pragma unroll
for (int i = 0; i < FXB; i++) {
const int tk = tb + tk0 + i * TPR;
if (tk < ntok) {
float* wrow = ws + (size_t)(slot0 + tk) * WSW;
__nv_bfloat16* orow = out + (size_t)(slot0 + tk) * 4096;
if (G1) {
float hg = __bfloat162float(__float2bfloat16(vg[i]));
float hu = __bfloat162float(__float2bfloat16(vu[i]));
orow[rr] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
__stcg(wrow + rr, 0.f); __stcg(wrow + 4096 + rr, 0.f);
} else {
orow[rr] = __float2bfloat16(vg[i]);
__stcg(wrow + rr, 0.f);
}
}
}
}
if (tid == 0) cnt[tile] = 0;
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (MODE == 0 && cdone != nullptr && *s_flag && tid == 0) { __threadfence(); atomicAdd(cdone + ci, TILES); }
if (MODE == 2 && cdone != nullptr && *s_flag) pend = ci;
return;
}
#pragma unroll
for (int j = 0; j < NJ; j++) {
int tk[2] = {8 * j + 2 * t, 8 * j + 2 * t + 1};
#pragma unroll
for (int h = 0; h < 2; h++) {
if (tk[h] < ntok) {
__nv_bfloat16* orow = out + (size_t)(slot0 + tk[h]) * 4096;
if (DUAL) {
#pragma unroll
for (int A = 0; A < 2; A++) {
const int q0 = (ug * 16 + 2 * warp + A) * 16 + g;
orow[q0] = __float2bfloat16(d[A][4 * j + h] * gs);
orow[q0 + 8] = __float2bfloat16(d[A][4 * j + h + 2] * gs);
}
} else if (PL) {
orow[r0] = __float2bfloat16(d[0][4 * j + h] * gs);
orow[r1] = __float2bfloat16(d[0][4 * j + h + 2] * gs);
} else if (RP2) {
#pragma unroll
for (int A = 0; A < 2; A++) {
float hg = __bfloat162float(__float2bfloat16(d[A][4 * j + h] * gs));
float hu = __bfloat162float(__float2bfloat16(d[A][4 * j + h + 2] * gs));
orow[cg + 64 * A] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else if (TILES == 2) {
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float hg = __bfloat162float(__float2bfloat16(d[0][4 * j + h + 2 * rr] * gs));
float hu = __bfloat162float(__float2bfloat16(d[TILES - 1][4 * j + h + 2 * rr] * gs));
orow[rr ? r1 : r0] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
} else {
float hg = __bfloat162float(__float2bfloat16(d[0][4 * j + h] * gs));
float hu = __bfloat162float(__float2bfloat16(d[0][4 * j + h + 2] * gs));
orow[cg] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
}
}
}
}
if (MODE == 0 && cdone != nullptr) {
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) { __threadfence(); atomicAdd(cdone + ci, TILES); }
}
if (MODE == 2 && cdone != nullptr) pend = ci;
}




__device__ __forceinline__ bool t2_item(int i, int T, int& tile, int& kb, int& ke, int& np) {
const int P = gridDim.x, q = T / P, r = T - q * P;
if (i < q) { tile = blockIdx.x + i * P; kb = 0; ke = 64; np = 1; return true; }
if (i > q || r == 0) return false;
int s = P / r; if (s > 16) s = 16; if (s < 1) s = 1;
const int b = blockIdx.x;
if (b >= r * s) return false;
const int ti = b / s, p = b % s;
tile = q * P + ti; kb = KPS * ((64 / KPS) * p / s); ke = KPS * ((64 / KPS) * (p + 1) / s); np = s;
return true;
}


__device__ __forceinline__ bool dq_claim(int* qctr, int T, const BigMeta* __restrict__ meta, int UG, int& tile, int& kb, int& ke, int& np) {
const int P = gridDim.x;
int s = 1;
if (T < P) { s = P / T; if (s > 16) s = 16; if (s < 1) s = 1; }
const int u = atomicAdd(qctr, 1);
if (u >= T * s) return false;
const int t = u / s, p = u % s;
tile = meta->chunk1_ord[t / UG] * UG + t % UG;
kb = KPS * ((64 / KPS) * p / s); ke = KPS * ((64 / KPS) * (p + 1) / s); np = s;
return true;
}

__device__ __forceinline__ bool dq_claim_mx(int* qctr, int T, const BigMeta* __restrict__ meta, int UG, int& tile, int& kb, int& ke,
int& np, bool first) {
const int P = gridDim.x;
int s = 1;
if (T < P) { s = P / T; if (s > 16) s = 16; if (s < 1) s = 1; }
const int u = first ? (int)blockIdx.x : P + atomicAdd(qctr, 1);
if (u >= T * s) return false;
const int t = u / s, p = u % s;
tile = meta->chunk1_ord[t / UG] * UG + t % UG;
kb = KPS * ((64 / KPS) * p / s); ke = KPS * ((64 / KPS) * (p + 1) / s); np = s;
return true;
}

__device__ __forceinline__ bool dq_claim_rp2(int* qctr, int T, const BigMeta* __restrict__ meta, int nrp, int& tile, int& kb, int& ke,
int& np, bool first) {
if (T <= 0) return false;
const int P = gridDim.x;
int s = 1;
if (T < P) { s = P / T; if (s > 16) s = 16; if (s < 1) s = 1; }
const int u = first ? (int)blockIdx.x : P + atomicAdd(qctr, 1);
if (u >= T * s) return false;
const int t = u / s, p = u % s;
tile = meta->chunk1_ord[nrp + t / 32] * 32 + t % 32;
kb = KPS * ((64 / KPS) * p / s); ke = KPS * ((64 / KPS) * (p + 1) / s); np = s;
return true;
}
template <int TILES, int MODE>
__global__ void __launch_bounds__(384, 2)
gemm_t2(const uint8_t* __restrict__ wL, const __grid_constant__ XMaps xm, const BigMeta* __restrict__ meta,
const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt,
int* __restrict__ cdone, int* __restrict__ qctr) {
constexpr bool DUAL = MODE == 1, PL = MODE == 2;
constexpr bool MX_B2 = TILES == 2 && MODE == 0;
constexpr int ITEM = (DUAL ? 2 : TILES) * 576;
constexpr int WBYTES = BG_UNITS * ITEM;
constexpr int XOFF = (WBYTES + 1023) / 1024 * 1024;
constexpr bool RP = TILES == 1 && MODE == 0;
constexpr bool W64 = RP || PL;
constexpr int CTOK = W64 ? BG_TOK1 : BG_TOK;
constexpr int STAGE = XOFF + CTOK * BG_XROW;
constexpr int UG = DUAL ? 16 : (RP ? 64 : 32);
constexpr int NST = MX_B2 ? MX_B_NST : (W64 ? NST1 : NST2);
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023u)) & 1023u);
__shared__ __align__(8) uint64_t full[8], empty[8];
__shared__ __align__(8) uint64_t dq_full[4], dq_empty[4];
__shared__ int dq_desc[4][4];
const int tid = threadIdx.x, warp = tid >> 5;
if (tid == 0) {
for (int i = 0; i < NST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 8); }
for (int i = 0; i < 4; i++) { mbar_init(dq_full + i, 1); mbar_init(dq_empty + i, 8); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();

if (MODE == 0 && (MX_B_ORDER ? MX_B2 : !MX_B2) && cdone != nullptr) asm volatile("griddepcontrol.wait;" ::: "memory");
if ((MODE == 0 || MODE == 2) && cdone != nullptr) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int mx_nrp = MX_B2 ? meta->nchunks1 : 0;
const int ntiles_total = (MX_B2 ? meta->nchunks1_all - mx_nrp
: (PL ? meta->nchunks1_all : (W64 ? meta->nchunks1 : meta->nchunks))) * UG;
const int* chunk_e = (W64 || MX_B2) ? meta->chunk1_e : meta->chunk_e;
const int* chunk_tok0 = (W64 || MX_B2) ? meta->chunk1_tok0 : meta->chunk_tok0;
if (warp >= 8) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
if (warp == 8 && (tid & 31) == 0) {
int pst = 0, pph = 1, pwait = 0;
int tile, kb, ke, np;
int dq_i = 0;
for (int item = 0; ; item++) {
bool have;
if (qctr != nullptr) {
have = MX_B2 ? dq_claim_rp2(qctr, ntiles_total, meta, mx_nrp, tile, kb, ke, np, dq_i == 0)
: MODE == 0 ? dq_claim_mx(qctr, ntiles_total, meta, UG, tile, kb, ke, np, dq_i == 0)
: dq_claim(qctr, ntiles_total, meta, UG, tile, kb, ke, np);
const int sl = dq_i & 3, ph = (dq_i >> 2) & 1;
if (dq_i >= 4) mbar_wait(dq_empty + sl, ph ^ 1);
dq_desc[sl][0] = have ? tile : -1; dq_desc[sl][1] = kb; dq_desc[sl][2] = ke; dq_desc[sl][3] = np;
mbar_arrive(dq_full + sl);
dq_i++;
} else {
have = t2_item(item, ntiles_total, tile, kb, ke, np);
}
if (!have) break;
const int ci = tile / UG, ug = tile % UG;
const int e = chunk_e[ci], tok0 = chunk_tok0[ci];
const int ntok = min(CTOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const int nj = (ntok + 7) >> 3;
const CUtensorMap* map = &xm.m[nj - 1];
const uint8_t* wbase = wL + ((size_t)(MX_B2 ? e * 64 + 2 * ug : e * (RP ? 64 : 32) + (DUAL ? 2 * ug : ug)) * 64)
* ((DUAL || MX_B2) ? WBYTES / 2 : WBYTES);
const uint32_t bytes = WBYTES + nj * 8 * 128;
if (MODE == 2 && cdone != nullptr) {
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cdone + ci) : "memory");
if (v >= 64) break;
__nanosleep(128);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
for (int kg0 = kb; kg0 < ke; kg0 += KPS) {
const int st = pst;
if (pwait) mbar_wait(empty + st, pph);
mbar_expect_tx(full + st, bytes * KPS);
for (int sub = 0; sub < KPS; sub++) {
const int kg = kg0 + sub;
uint8_t* base = smem + (st * KPS + sub) * STAGE;
if (DUAL || MX_B2) {
bulk_g2s_nc(base, wbase + (size_t)kg * (WBYTES / 2), WBYTES / 2, full + st);
bulk_g2s_nc(base + WBYTES / 2, wbase + (size_t)(64 + kg) * (WBYTES / 2), WBYTES / 2, full + st);
} else {
bulk_g2s_nc(base, wbase + (size_t)kg * WBYTES, WBYTES, full + st);
}
tma2d_bf(base + XOFF, map, kg * 64, slot0, full + st);
}
if (++pst == NST) { pst = 0; pph ^= 1; pwait = 1; }
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
__shared__ int s_flag;
int cst = 0, cph = 0;
int tile, kb, ke, np;
int dq_c = 0;
int pend = -1;
for (int item = 0; ; item++) {
if (qctr != nullptr) {
const int sl = dq_c & 3, ph = (dq_c >> 2) & 1;
mbar_wait(dq_full + sl, ph);
tile = dq_desc[sl][0]; kb = dq_desc[sl][1]; ke = dq_desc[sl][2]; np = dq_desc[sl][3];
__syncwarp();
if ((tid & 31) == 0) mbar_arrive(dq_empty + sl);
dq_c++;
if (tile < 0) break;
} else if (!t2_item(item, ntiles_total, tile, kb, ke, np)) {
break;
}
const int ci = tile / UG, ug = tile % UG;
const int e = chunk_e[ci], tok0 = chunk_tok0[ci];
const int ntok = min(CTOK, meta->cnt[e] - tok0);
const int slot0 = meta->off[e] + tok0;
const int nj = (ntok + 7) >> 3;
const float gs = gscale[e];
if constexpr (W64) {
switch (nj) {
case 1: t2_consume<(DUAL ? 2 : TILES), 1, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 2: t2_consume<(DUAL ? 2 : TILES), 2, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 3: t2_consume<(DUAL ? 2 : TILES), 3, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 4: t2_consume<(DUAL ? 2 : TILES), 4, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 5: t2_consume<(DUAL ? 2 : TILES), 5, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 6: t2_consume<(DUAL ? 2 : TILES), 6, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 7: t2_consume<(DUAL ? 2 : TILES), 7, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 8: t2_consume<(DUAL ? 2 : TILES), 8, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 9: t2_consume<(DUAL ? 2 : TILES), 9, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 10: t2_consume<(DUAL ? 2 : TILES), 10, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 11: t2_consume<(DUAL ? 2 : TILES), 11, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
default: t2_consume<(DUAL ? 2 : TILES), 12, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
}
} else if constexpr (MX_B2) {
switch (nj) {
case 1: t2_consume_rp2<1, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, 2 * ug, slot0, ntok, out, kb, ke, np, ws, cnt, ci * 64 + 2 * ug, &s_flag, cdone, ci, pend); break;
case 2: t2_consume_rp2<2, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, 2 * ug, slot0, ntok, out, kb, ke, np, ws, cnt, ci * 64 + 2 * ug, &s_flag, cdone, ci, pend); break;
case 3: t2_consume_rp2<3, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, 2 * ug, slot0, ntok, out, kb, ke, np, ws, cnt, ci * 64 + 2 * ug, &s_flag, cdone, ci, pend); break;
default: t2_consume_rp2<4, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, 2 * ug, slot0, ntok, out, kb, ke, np, ws, cnt, ci * 64 + 2 * ug, &s_flag, cdone, ci, pend); break;
}
} else {
switch (nj) {
case 1: t2_consume<(DUAL ? 2 : TILES), 1, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 2: t2_consume<(DUAL ? 2 : TILES), 2, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
case 3: t2_consume<(DUAL ? 2 : TILES), 3, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
default: t2_consume<(DUAL ? 2 : TILES), 4, MODE, NST>(smem, STAGE, XOFF, full, empty, cst, cph, gs, ug, slot0, ntok, out, kb, ke, np, ws, cnt, tile, &s_flag, cdone, ci, pend); break;
}
}
}
if (MODE == 2 && pend >= 0) {
__syncwarp();
if ((threadIdx.x & 31) == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cdone + 1024 + pend) : "memory");
}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static void make_xmaps(XMaps& xm, const void* ptr, int rows) {
if (!g_enc) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_enc, cudaEnableDefault, &q); }
for (int j = 0; j < 12; j++) {
cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
cuuint64_t strides[1] = {4096 * 2};
cuuint32_t box[2] = {64, (cuuint32_t)(8 * (j + 1))};
cuuint32_t es[2] = {1, 1};
CUresult r = g_enc(&xm.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
}
}

void moe_big2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt) {
auto stream = at::cuda::getCurrentCUDAStream();
static int sms = 0;
const int st1 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
const int st2 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
if (!sms) {
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(gemm_t2<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
cudaFuncSetAttribute(gemm_t2<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, st2);
}
int n = ids.numel(), M = x.size(0);
int nslots = xg.size(0);
XMaps m1, m2;
make_xmaps(m1, xg.data_ptr(), nslots);
make_xmaps(m2, inter.data_ptr(), nslots);
BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
route_gather<<<sms, 1024, 0, stream>>>(ids.data_ptr<int>(), wts.data_ptr<float>(), n, (int)local_start,
slot_tok.data_ptr<int>(), slot_w.data_ptr<float>(), tok_slot.data_ptr<int>(), bm,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()));
gemm_t2<1, 0><<<g1 > 0 ? (int)g1 : 2 * sms, 384, st1, stream>>>(w1L.data_ptr<uint8_t>(), m1, bm, gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>(), nullptr, nullptr);
gemm_t2<1, 2><<<g2 > 0 ? (int)g2 : 2 * sms, 384, st2, stream>>>(w2L.data_ptr<uint8_t>(), m2, bm, gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>() + 16384, nullptr, nullptr);
combine_big<<<M, 512, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()), tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

void moe_big2n(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, torch::Tensor nrm, double eps,
torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt) {
auto stream = at::cuda::getCurrentCUDAStream();
static int sms = 0;
const int st1 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
const int st2 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
if (!sms) {
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(gemm_t2<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
cudaFuncSetAttribute(gemm_t2<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, st2);
}
int n = ids.numel(), M = x.size(0);
int nslots = xg.size(0);
XMaps m1, m2;
make_xmaps(m1, xg.data_ptr(), nslots);
make_xmaps(m2, inter.data_ptr(), nslots);
BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
TORCH_CHECK(ids.scalar_type() == at::kInt && lsp.scalar_type() == at::kInt && x.scalar_type() == at::kBFloat16 && x.size(1) == 4096, "moe_big2n inputs");
route_gather_n<<<sms, 1024, 0, stream>>>(ids.data_ptr<int>(), wts.data_ptr<float>(), n, lsp.data_ptr<int>(),
slot_tok.data_ptr<int>(), slot_w.data_ptr<float>(), tok_slot.data_ptr<int>(), bm,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), nrm.data_ptr<float>(), (float)eps, reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()));
gemm_t2<1, 0><<<g1 > 0 ? (int)g1 : 2 * sms, 384, st1, stream>>>(w1L.data_ptr<uint8_t>(), m1, bm, gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>(), nullptr, nullptr);
gemm_t2<1, 2><<<g2 > 0 ? (int)g2 : 2 * sms, 384, st2, stream>>>(w2L.data_ptr<uint8_t>(), m2, bm, gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>() + 16384, nullptr, nullptr);
combine_big<<<M, 512, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()), tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}



__global__ void __launch_bounds__(1024) s_route_only(const int* __restrict__ ids, const float* __restrict__ wts, int n, const int* __restrict__ lsp,
int* __restrict__ slot_tok, float* __restrict__ slot_w, int* __restrict__ tok_slot, BigMeta* __restrict__ meta,
int mx_sms) {
__shared__ unsigned short wcnt[(8192 + 31) / 32 + 1][NE];
__shared__ int cnt[NE], off[NE + 1];
__shared__ int cf[NE];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
const int nq = (n + 31) >> 5;
const int ls = *lsp;
for (int i = tid; i < nq * NE; i += blockDim.x) (&wcnt[0][0])[i] = 0;
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = (ids[i] - ls) & 255; if (v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (mask & ((1u << lane) - 1u)) == 0) wcnt[q][e] = (unsigned short)__popc(mask);
}
__syncthreads();
if (tid < NE) {
int c = 0;
for (int q = 0; q < nq; q++) { int v = wcnt[q][tid]; wcnt[q][tid] = (unsigned short)c; c += v; }
cnt[tid] = c;
}
__syncthreads();
if (tid == 0) {
int o = 0, nc = 0, nc1 = 0;
for (int e = 0; e < NE; e++) {
off[e] = o;
meta->off[e] = o; meta->cnt[e] = cnt[e];
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK) { meta->chunk_e[nc] = e; meta->chunk_tok0[nc] = t0; nc++; }
cf[e] = nc1;
for (int t0 = 0; t0 < cnt[e]; t0 += BG_TOK1) { meta->chunk1_e[nc1] = e; meta->chunk1_tok0[nc1] = t0; nc1++; }
o += cnt[e];
}
off[NE] = o; meta->off[NE] = o; meta->nchunks = nc; meta->nchunks1 = nc1;

int no = 0, tl[NE], tn[NE], nt = 0;
for (int c = 0; c < nc1; c++) {
const int k = min(BG_TOK1, cnt[meta->chunk1_e[c]] - meta->chunk1_tok0[c]);
if (k == BG_TOK1) meta->chunk1_ord[no++] = c;
else { int q = nt++; while (q > 0 && tn[q - 1] < k) { tn[q] = tn[q - 1]; tl[q] = tl[q - 1]; q--; } tn[q] = k; tl[q] = c; }
}
int mx_nrp = no;
for (int q = 0; q < nt; q++) { if (tn[q] > MX_RP2_TOK) mx_nrp++; meta->chunk1_ord[no++] = tl[q]; }



if (2 * mx_nrp * 64 <= 2 * mx_sms || 2 * (nc1 - mx_nrp) * 32 <= MX_B_GRID * mx_sms) mx_nrp = nc1;
meta->nchunks1_all = nc1; meta->nchunks1 = mx_nrp;
}
__syncthreads();
for (int q = warp; q < nq; q += nwarps) {
int i = q * 32 + lane, e = -1;
if (i < n) { int v = (ids[i] - ls) & 255; if (v < NE) e = v; }
unsigned mask = __match_any_sync(0xffffffffu, e);
if (i < n) {
int s = -1;
if (e >= 0) {
s = off[e] + wcnt[q][e] + __popc(mask & ((1u << lane) - 1u));
slot_tok[s] = i >> 3; slot_w[s] = wts[i];
}
tok_slot[i] = s;
tok_slot[8192 + i] = e >= 0 ? cf[e] + (s - off[e]) / BG_TOK1 : -1;
}
}
}

__global__ void __launch_bounds__(1024) gather_s_n(const int* __restrict__ tok_slot, int n, const __nv_bfloat16* __restrict__ x,
const float* __restrict__ nw, float eps, __nv_bfloat16* __restrict__ xg) {
__shared__ float nred[2][2][16];
const int tid = threadIdx.x, lane = tid & 31;
const int half = tid >> 9, ht = tid & 511, hw = ht >> 5, c = ht * 8, T = n >> 3;
const float4 w0v = *reinterpret_cast<const float4*>(nw + c), w1v = *reinterpret_cast<const float4*>(nw + c + 4);
const float ww[8] = {w0v.x, w0v.y, w0v.z, w0v.w, w1v.x, w1v.y, w1v.z, w1v.w};
int par = 0;
auto norm_row = [&](int tk) -> uint4 {
const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)tk * 4096 + c);
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v);
float f[8], sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) f[i] = __bfloat162float(v8[i]);
#pragma unroll
for (int i = 0; i < 8; i++) sq = rn_fma(f[i], f[i], sq);
#pragma unroll
for (int m = 16; m; m >>= 1) sq = rn_add(sq, __shfl_xor_sync(0xffffffffu, sq, m));
if (lane == 0) nred[half][par][hw] = sq;
asm volatile("bar.sync %0, 512;" :: "r"(1 + half) : "memory");
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot = rn_add(tot, nred[half][par][i]);
par ^= 1;
const float inv = rn_rsqrt(rn_fma(tot, 1.f / 4096.f, eps));
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(rn_mul(rn_mul(f[i], inv), ww[i]));
return o;
};
for (int t = blockIdx.x * 2 + half; t < T; t += gridDim.x * 2) {
const uint4 o = norm_row(t);
#pragma unroll
for (int k = 0; k < 8; k++) {
const int sl = tok_slot[t * 8 + k];
if (sl >= 0) *reinterpret_cast<uint4*>(xg + (size_t)sl * 4096 + c) = o;
}
}
}

void s_route(torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot,
torch::Tensor meta) {
auto stream = at::cuda::getCurrentCUDAStream();
TORCH_CHECK(ids.scalar_type() == at::kInt && lsp.scalar_type() == at::kInt && wts.scalar_type() == at::kFloat && ids.numel() <= 8192,
"s_route inputs");
static int mx_sms = 0;
if (!mx_sms) cudaDeviceGetAttribute(&mx_sms, cudaDevAttrMultiProcessorCount, 0);
s_route_only<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), wts.data_ptr<float>(), (int)ids.numel(), lsp.data_ptr<int>(),
slot_tok.data_ptr<int>(), slot_w.data_ptr<float>(), tok_slot.data_ptr<int>(), reinterpret_cast<BigMeta*>(meta.data_ptr<int>()), mx_sms);
}




__global__ void __launch_bounds__(128, 4) combine_s4(     const __nv_bfloat16* ybuf, const int* __restrict__ tok_slot,
const float* __restrict__ slot_w, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, const int* cdone2) {

__shared__ float red[8][16];
const int tk = blockIdx.x, tid = threadIdx.x, W = tid >> 5, lane = tid & 31;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = tok_slot[tk * 8 + k];
float swk[8];
#pragma unroll
for (int k = 0; k < 8; k++) swk[k] = sl[k] >= 0 ? slot_w[sl[k]] : 0.f;
uint4 nv[4];
#pragma unroll
for (int j = 0; j < 4; j++) nv[j] = *reinterpret_cast<const uint4*>(nw + 256 * (4 * W + j) + 8 * lane);
unsigned m = 0;
#pragma unroll
for (int k = 0; k < 8; k++) m |= (sl[k] >= 0 ? 1u : 0u) << k;
if (cdone2 != nullptr) {
if (tid < 8) {
const int ci = tok_slot[8192 + tk * 8 + tid];
if (ci >= 0) {
int v;
while (true) {
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cdone2 + ci) : "memory");
if (v >= 256) break;
__nanosleep(256);
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
}
__syncthreads();
}
while (m) {
int kb[2];
#pragma unroll
for (int q = 0; q < 2; q++) { kb[q] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
uint4 yv[2][4];
#pragma unroll
for (int q = 0; q < 2; q++) {
if (kb[q] < 0) continue;
const int s = tok_slot[tk * 8 + kb[q]];
#pragma unroll
for (int j = 0; j < 4; j++) yv[q][j] = *reinterpret_cast<const uint4*>(ybuf + (size_t)s * 4096 + 256 * (4 * W + j) + 8 * lane);
}
#pragma unroll
for (int q = 0; q < 2; q++) {
if (kb[q] < 0) continue;
#pragma unroll
for (int j = 0; j < 4; j++) {
const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv[q][j]);
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv[j]);
float sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) { float z = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); sq += z * z; }
#pragma unroll
for (int mm = 16; mm; mm >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mm);
if (lane == 0) red[kb[q]][4 * W + j] = sq;
}
}
}
__syncthreads();
float r[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
r[k] = 0.f;
if (sl[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; w++) tot += red[k][w];
r[k] = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * swk[k];
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const int c = 256 * (4 * W + j) + 8 * lane;
const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv[j]);
uint4 yv[8];
#pragma unroll
for (int k = 0; k < 8; k++) if (sl[k] >= 0) yv[k] = *reinterpret_cast<const uint4*>(ybuf + (size_t)sl[k] * 4096 + c);
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < 8; k++) {
if (sl[k] < 0) continue;
const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv[k]);
#pragma unroll
for (int i = 0; i < 8; i++) { float z = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); acc[i] += z * r[k]; }
}
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;
}
}

__global__ void __launch_bounds__(128, 8) gather_s4(const int* __restrict__ tok_slot, const __nv_bfloat16* __restrict__ x,
const float* __restrict__ nw, float eps, __nv_bfloat16* __restrict__ xg, int* __restrict__ cdone) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (cdone != nullptr && blockIdx.x == 0) {
for (int i = threadIdx.x; i < 520; i += 128) cdone[i] = 0;
for (int i = threadIdx.x; i < 512; i += 128) cdone[1024 + i] = 0;
}

__shared__ float nred[16];
__shared__ __align__(16) __nv_bfloat16 mx_row[4096];
const int t = blockIdx.x, tid = threadIdx.x, W = tid >> 5, lane = tid & 31;
int sl[8];
#pragma unroll
for (int k = 0; k < 8; k++) sl[k] = tok_slot[t * 8 + k];
uint4 v[4];
#pragma unroll
for (int j = 0; j < 4; j++) v[j] = *reinterpret_cast<const uint4*>(x + (size_t)t * 4096 + 256 * (4 * W + j) + 8 * lane);
#pragma unroll
for (int j = 0; j < 4; j++) {
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v[j]);
float sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) { const float f = __bfloat162float(v8[i]); sq = rn_fma(f, f, sq); }
#pragma unroll
for (int m = 16; m; m >>= 1) sq = rn_add(sq, __shfl_xor_sync(0xffffffffu, sq, m));
if (lane == 0) nred[4 * W + j] = sq;
}
__syncthreads();
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot = rn_add(tot, nred[i]);
const float inv = rn_rsqrt(rn_fma(tot, 1.f / 4096.f, eps));
#pragma unroll
for (int j = 0; j < 4; j++) {
const int c = 256 * (4 * W + j) + 8 * lane;
const float4 w0v = *reinterpret_cast<const float4*>(nw + c), w1v = *reinterpret_cast<const float4*>(nw + c + 4);
const float ww[8] = {w0v.x, w0v.y, w0v.z, w0v.w, w1v.x, w1v.y, w1v.z, w1v.w};
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v[j]);
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(rn_mul(rn_mul(__bfloat162float(v8[i]), inv), ww[i]));
*reinterpret_cast<uint4*>(&mx_row[c]) = o;
}
__syncthreads();
{
const uint32_t* r32 = reinterpret_cast<const uint32_t*>(mx_row);
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const int q = 128 * jj + tid;
const int G = q >> 3, j = q & 7;
uint4 o;
o.x = r32[32 * G + j]; o.y = r32[32 * G + 8 + j]; o.z = r32[32 * G + 16 + j]; o.w = r32[32 * G + 24 + j];
#pragma unroll
for (int k = 0; k < 8; k++)
if (sl[k] >= 0) *reinterpret_cast<uint4*>(xg + (size_t)sl[k] * 4096 + 8 * q) = o;
}
}
}

void moe_big2g(torch::Tensor x, torch::Tensor nrm, double eps, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2,
torch::Tensor nw, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter,
torch::Tensor ybf, torch::Tensor out, int64_t n, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt,
torch::Tensor ws2, torch::Tensor cdone) {
auto stream = at::cuda::getCurrentCUDAStream();
static int sms = 0;
const int st1 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
const int st2 = NST1 * KPS * (5120 + BG_TOK1 * BG_XROW) + 1024;
if (!sms) {
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(gemm_t2<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, st1);
cudaFuncSetAttribute(gemm_t2<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, st2);
cudaFuncSetAttribute(gemm_t2<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
MX_B_NST * KPS * (9216 + BG_TOK * BG_XROW) + 1024);
}
const int M = x.size(0);
TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == 4096 && n == (int64_t)M * 8, "moe_big2g inputs");
int nslots = xg.size(0);
XMaps m1, m2;
make_xmaps(m1, xg.data_ptr(), nslots);
make_xmaps(m2, inter.data_ptr(), nslots);
BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
int* cd = cdone.data_ptr<int>();
gather_s4<<<(int)(n >> 3), 128, 0, stream>>>(tok_slot.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
nrm.data_ptr<float>(), (float)eps, reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()), cd);
#if MX_B_LAUNCH && MX_B_ORDER == 1
{
cudaLaunchConfig_t cfgb = {};
cfgb.gridDim = dim3(MX_B_GRID * sms); cfgb.blockDim = dim3(384); cfgb.dynamicSmemBytes = MX_B_NST * KPS * (9216 + BG_TOK * BG_XROW) + 1024;
cfgb.stream = stream;
cudaLaunchAttribute atb[1];
atb[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
atb[0].val.programmaticStreamSerializationAllowed = 1;
cfgb.attrs = atb; cfgb.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfgb, gemm_t2<2, 0>, (const uint8_t*)w1L.data_ptr<uint8_t>(), m1, (const BigMeta*)bm,
(const float*)gs1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(),
cnt.data_ptr<int>(), cd, cd + 514));
}
#endif
{
cudaLaunchConfig_t cfg1 = {};
cfg1.gridDim = dim3(g1 > 0 ? (int)g1 : 2 * sms); cfg1.blockDim = dim3(384); cfg1.dynamicSmemBytes = st1; cfg1.stream = stream;
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = 1;
cfg1.attrs = at1; cfg1.numAttrs = 1;
const uint8_t* w1p_ = w1L.data_ptr<uint8_t>();
const float* g1p_ = gs1.data_ptr<float>();
__nv_bfloat16* ip_ = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
float* wsp_ = ws.data_ptr<float>();
int* cntp_ = cnt.data_ptr<int>();
int* q1_ = cd + 512;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg1, gemm_t2<1, 0>, w1p_, m1, (const BigMeta*)bm, g1p_, ip_, wsp_, cntp_, cd, q1_));
}
#if MX_B_LAUNCH && MX_B_ORDER == 0
{
cudaLaunchConfig_t cfgb = {};
cfgb.gridDim = dim3(MX_B_GRID * sms); cfgb.blockDim = dim3(384); cfgb.dynamicSmemBytes = MX_B_NST * KPS * (9216 + BG_TOK * BG_XROW) + 1024;
cfgb.stream = stream;
cudaLaunchAttribute atb[1];
atb[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
atb[0].val.programmaticStreamSerializationAllowed = 1;
cfgb.attrs = atb; cfgb.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfgb, gemm_t2<2, 0>, (const uint8_t*)w1L.data_ptr<uint8_t>(), m1, (const BigMeta*)bm,
(const float*)gs1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(),
cnt.data_ptr<int>(), cd, cd + 514));
}
#endif
{
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(g2 > 0 ? (int)g2 : 2 * sms); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = st2; cfg.stream = stream;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
float* ws2p = ws2.data_ptr<float>();
int* cnt2 = cnt.data_ptr<int>() + 16384;
__nv_bfloat16* ybp = reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr());
const uint8_t* w2p = w2L.data_ptr<uint8_t>();
const float* g2p = gs2.data_ptr<float>();
int* q2 = cd + 513;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gemm_t2<1, 2>, w2p, m2, (const BigMeta*)bm, g2p, ybp, ws2p, cnt2, cd, q2));
}
{
cudaLaunchConfig_t cfg3 = {};
cfg3.gridDim = dim3(M); cfg3.blockDim = dim3(128); cfg3.dynamicSmemBytes = 0; cfg3.stream = stream;
cudaLaunchAttribute at3[1];
at3[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at3[0].val.programmaticStreamSerializationAllowed = 1;
cfg3.attrs = at3; cfg3.numAttrs = 1;
const __nv_bfloat16* yb3 = reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr());
const int* ts3 = tok_slot.data_ptr<int>();
const float* sw3 = slot_w.data_ptr<float>();
const __nv_bfloat16* nw3 = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
__nv_bfloat16* o3 = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const int* cd3 = cd + 1024;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg3, combine_s4, yb3, ts3, sw3, nw3, o3, cd3));
}
}
"""

S_CPP_SRC = r"""
void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
               torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
               torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor tok_slot, torch::Tensor segcnt, torch::Tensor out);
void moe_big2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt);
void moe_big2n(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, torch::Tensor nrm, double eps, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt);
void s_route(torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta);
void moe_big2g(torch::Tensor x, torch::Tensor nrm, double eps, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t n, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt, torch::Tensor ws2, torch::Tensor cdone);
"""

S__ext = _bg_load(name="okc_pf_s3_w96_f5986b49_pob0f0be_dq23a07f_co5bd2372ca0767_cs3e77c2_dqs_t3_kgq4m8_kps1_g1p1_lpf1_rpc32_2_4_o1l1g1", cpp_sources=S_CPP_SRC, cuda_sources=S_CUDA_SRC, functions=["moe_small", "s_route", "moe_big2g"],
                   extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=16", "-DSTAGES=2", "-DIPW=3",
                                      "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                   extra_ldflags=["-lcuda"], verbose=False)



class S_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor




S_BITPOS = [(6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (13, 10, 11, 14)]


def S__lane_index(device):
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    r = torch.arange(4, device=device)
    h = torch.arange(2, device=device)
    row = g[:, None, None] + 8 * (r[None, :, None] & 1)
    kk = 2 * t[:, None, None] + h[None, None, :] + 8 * (r[None, :, None] >> 1)
    flat = (row * 16 + kk).expand(32, 4, 2)
    pos = (3 - r)[None, :, None] + 4 * h[None, None, :]
    return flat.reshape(-1), pos.expand(32, 4, 2).reshape(32, 8)


def S__pack_tiles(packed, sf, n_tiles):
    """packed uint8 [E, R, K/2], sf fp8 [E, R, K/16] with R = n_tiles*256*16 rows ordered (tile, unit, row).
    Returns uint8 [E, 256, 64, n_tiles*512 + n_tiles*64]."""
    E, R, K2 = packed.shape
    K = K2 * 2
    dev = packed.device
    flat, pos = S__lane_index(dev)
    out_w = []
    out_s = []
    for e in range(E):
        p = packed[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(R, K)
        c = codes.view(n_tiles, 256, 16, 64, 4, 16).permute(1, 3, 0, 4, 2, 5)
        c = c.reshape(256, 64, n_tiles, 4, 256)[..., flat].view(256, 64, n_tiles, 4, 32, 8)
        c = c.permute(0, 1, 2, 4, 3, 5).to(torch.int64)
        words = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for j in range(8):
            r, h = j // 2, j % 2
            code = c[..., j]
            for b, p in enumerate(S_BITPOS[r]):
                words |= ((code >> b) & 1) << (p + 16 * h)
        words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous().view(torch.uint8).view(256, 64, n_tiles * 512)
        s = sf[e].view(torch.uint8).view(n_tiles, 256, 2, 8, 64, 4).permute(1, 4, 3, 0, 2, 5)
        s = s.reshape(256, 64, n_tiles * 64)
        out_w.append(words)
        out_s.append(s)
    return torch.cat((torch.stack(out_w), torch.stack(out_s)), dim=-1).contiguous()


def S__scales_ok(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())



def S__marlin_prepare(weights):
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    sl = slice(0, S_LOCAL)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    device = weights["w13"].device
    expert_map = torch.full((S_N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:S_LOCAL] = torch.arange(S_LOCAL, dtype=torch.int32, device=device)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
            "workspace": marlin_make_workspace(device, max_blocks_per_sm=4)}


def S__marlin_forward(data, bank, norm_w):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * S_TOP_K / S_LOCAL / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, S_N_EXPERTS)
    cache2 = torch.empty((num_tokens * S_TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * S_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * S_TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * S_TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
                                   sorted_ids, block_experts, n_padded, topk_weights, top_k=S_TOP_K,
                                   size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
                              sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
                              size_m=num_tokens * S_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, S_TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=norm_w, eps=1e-8, weight_first=True,
                                               slot_expert_ids=local_ids)


def S__scl_bank(w, tiles):
    """Big-path bank with each unit's E4M3 scale bytes pre-converted to the bf16x2 pairs (ug, vg, u8, v8) the
    consumer used to build per k-group: codes unchanged, scales 8 -> 16 B per (g, tile)."""
    sh = w.shape[:-1]
    codes = w[..., : tiles * 512]
    sc = w[..., tiles * 512:].reshape(*sh, 8, tiles, 2, 4).to(torch.int64)
    word = sc[..., 0] | (sc[..., 1] << 8) | (sc[..., 2] << 16) | (sc[..., 3] << 24)
    def cv(x):
        return ((x & 0x00FF00FF) * 16 + 0x6C006C00) & 0xFFFFFFFF
    sg, s8 = word[..., 0], word[..., 1]
    pairs = torch.stack([cv(sg), cv(sg >> 8), cv(s8), cv(s8 >> 8)], -1)
    b = torch.empty((*sh, 8, tiles, 4, 4), dtype=torch.uint8, device=w.device)
    p = pairs.to(torch.int64)
    for k in range(4):
        b[..., k] = ((p >> (8 * k)) & 0xFF).to(torch.uint8)
    if tiles == 1:
        return torch.cat([codes, b.reshape(*sh, 128)[..., :128]], -1).contiguous()
    return torch.cat([codes, b.reshape(*sh, 256)], -1).contiguous()


def S__rp_perm(device):
    """Source w13 row for each row of the (tile, unit, row)-ordered matrix whose tile T, unit u is row-packed unit U = 2u + T:
    rows 0-7 = gate rows 8U..8U+7, rows 8-15 = up rows 4096+8U..+7."""
    T = torch.arange(2, device=device)[:, None, None]
    u = torch.arange(256, device=device)[None, :, None]
    r = torch.arange(16, device=device)[None, None, :]
    U = 2 * u + T
    return torch.where(r < 8, 8 * U + r, 4096 + 8 * U + (r - 8)).reshape(-1)


def S__rp_bank(w13, sf13):
    """Row-packed gemm1 bank: uint8 [E, ug 64, kg 64, warp 8, 640] for unit U = 8*ug + warp (512 codes + 128 bf16x2 scale bytes)."""
    E = w13.shape[0]
    perm = S__rp_perm(w13.device)
    b = S__scl_bank(S__pack_tiles(w13[:, perm].contiguous(), sf13[:, perm].contiguous(), 2), 2)
    codes = b[..., :1024].reshape(E, 256, 64, 2, 512)
    sc = b[..., 1024:].reshape(E, 256, 64, 8, 2, 16)
    units = torch.cat([codes, sc.permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 64, 2, 128)], -1)
    units = units.permute(0, 1, 3, 2, 4).reshape(E, 512, 64, 640)
    return units.view(E, 64, 8, 64, 640).permute(0, 1, 3, 2, 4).contiguous()




DQ4_M = 0x81C081C0
DQ4_P = (6, 7, 8, 15, 22, 23, 24, 31)
_F = 0xFFFFFFFF
def _rotl(w, t): return ((w << t) | (w >> (32 - t))) & _F
def dq4b_regs(w):
    m = DQ4_M
    return (w & m, (w << 3) & _F & m, (w << 6) & _F & m,
            (((w << 1) & _F) & 0x80008000) | ((w >> 3) & 0x01800180) | ((w >> 7) & 0x00400040))
def dq4x_regs(w):
    m = DQ4_M
    return (w & m, _rotl(w, 6) & m, _rotl(w, 10) & m, (((w << 4) & _F) ^ (w >> 4)) & m)
def _inverse_table():
    rows = []
    for k in range(4):
        for p in DQ4_P:
            rows.append(sum(1 << i for i in range(32) if (dq4x_regs(1 << i)[k] >> p) & 1))
    a = [[rows[i], 1 << i] for i in range(32)]
    for col in range(32):
        piv = next(r for r in range(col, 32) if (a[r][0] >> col) & 1)
        a[col], a[piv] = a[piv], a[col]
        for r in range(32):
            if r != col and (a[r][0] >> col) & 1:
                a[r][0] ^= a[col][0]; a[r][1] ^= a[col][1]
    return tuple(a[i][1] for i in range(32))
DQ4X_INV = _inverse_table()
def _parity(x):
    for s in (16, 8, 4, 2, 1):
        x = x ^ (x >> s)
    return x & 1
def dq4x_recode(w):
    """int64 words (0 <= w < 2^32) in dq4b layout -> int64 words in dq4x layout."""
    c = dq4b_regs(w)
    r = 0 * w
    for k in range(4):
        for j, p in enumerate(DQ4_P):
            r = r | (((c[k] >> p) & 1) << (8 * k + j))
    out = 0 * w
    for i in range(32):
        out = out | (_parity(r & DQ4X_INV[i]) << i)
    return out


def _dq4x_bank(bank, code_bytes):
    """Recode the code bytes [..., :code_bytes] of every 640-B big-path unit in place, one expert at a time; scale bytes untouched.
    Asserts on the real weights that dq4x(new) == dq4b(old) for every word."""
    for e in range(bank.shape[0]):
        cb = bank[e][..., :code_bytes].contiguous()
        w = cb.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        n = dq4x_recode(w)
        for x, y in zip(dq4b_regs(w), dq4x_regs(n)):
            assert torch.equal(x, y), "dq4x recode mismatch"
        bank[e][..., :code_bytes] = torch.where(n >= 2**31, n - 2**32, n).to(torch.int32).contiguous().view(torch.uint8).view(cb.shape)
        del w, n, cb
    return bank



def S__kp_perm64(dev):
    """pi(p), p = 0..63: the original K held at stored position p of a 64-K group."""
    p = torch.arange(64, device=dev)
    c = p & 15
    return 16 * ((c >> 1) & 3) + 4 * (p >> 4) + ((c & 1) | ((c >> 3) << 1))


def S__kp_full(n, dev):
    """pi over n (a multiple of 64): position i holds index full[i]."""
    r = torch.arange(n, device=dev)
    return (r // 64) * 64 + S__kp_perm64(dev)[r % 64]


def S__kp_codes(packed, rowperm=None):
    """uint8 [R, K / 2] (low nibble = even K) -> rows taken in rowperm order (if given), K permuted by pi inside every 64-K group."""
    R, K2 = packed.shape
    K = 2 * K2
    nib = torch.stack((packed & 0xF, packed >> 4), -1).reshape(R, K)
    if rowperm is not None:
        nib = nib.index_select(0, rowperm)
    nib = nib.index_select(1, S__kp_full(K, packed.device)).reshape(R, K2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def S__kp_rp_bank(w13, sf13):
    """KPERM row-packed gemm1 bank: uint8 [E, 64 ug, 64 kg, 8 warp, 576], unit U = 8 ug + warp (rows: gate 8U..8U+7, up 4096 + 8U..),
    codes dq4x-recoded as S_prepare's w1L."""
    E = w13.shape[0]
    dev = w13.device
    base = S__kp_full(4096, dev)
    rows = torch.cat([base, base + 4096])
    w13p = torch.stack([S__kp_codes(w13[e], rows) for e in range(E)])
    sf13p = sf13.view(torch.uint8).index_select(1, rows).contiguous()
    full = S__rp_bank(w13p, sf13p.view(torch.float8_e4m3fn))
    codes = full[..., :512].contiguous()
    del full, w13p

    s = sf13p.view(E, 2, 512, 8, 64, 4)
    s = s.view(E, 2, 64, 8, 8, 64, 4)
    s = s.permute(0, 2, 5, 3, 4, 6, 1).reshape(E, 64, 64, 8, 64)
    bank = torch.cat([codes, s.contiguous()], -1).contiguous()
    del codes, s, sf13p
    return _dq4x_bank(bank, 512)


def S__kp_pl_bank(w2, sf2):
    """KPERM gemm2 bank: uint8 [E, 32, 64 kg, 8 warp, 576] (unit = 8 x first + warp: output rows 16 unit .. + 15), K permuted by pi."""
    E = w2.shape[0]
    w2p = torch.stack([S__kp_codes(w2[e]) for e in range(E)])
    pk = S__pack_tiles(w2p, sf2, 1)
    del w2p
    s = sf2.view(torch.uint8).view(E, 256, 2, 8, 64, 4)
    pk[..., 512:] = s.permute(0, 1, 4, 3, 5, 2).reshape(E, 256, 64, 64)
    bank = pk.view(E, 32, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous()
    del pk
    return _dq4x_bank(bank, 512)


def S_prepare(weights):
    dev = weights["w13"].device
    sl = slice(0, S_LOCAL)
    state = {"norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous()}
    state["fast"] = S__scales_ok(weights["w13_sf"][sl]) and S__scales_ok(weights["w2_sf"][sl])
    if state["fast"]:
        state["w1p"] = S__pack_tiles(weights["w13"][sl], weights["w13_sf"][sl], 2)
        state["w2p"] = S__pack_tiles(weights["w2"][sl], weights["w2_sf"][sl], 1)
        state["gs1"] = (weights["w13_gs"][sl].float() * 2.0 ** 30).contiguous()
        state["gs2"] = (weights["w2_gs"][sl].float() * 2.0 ** 30).contiguous()
    state["hbuf"] = torch.zeros((2112, 2 * S_I), dtype=torch.float32, device=dev)
    state["ybuf"] = torch.zeros((2112, S_H), dtype=torch.float32, device=dev)
    state["bar"] = torch.zeros(1, dtype=torch.int32, device=dev)
    state["tok_slot"] = torch.zeros(S_BIG_MAX * S_TOP_K, dtype=torch.int32, device=dev)
    state["segcnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    if state["fast"]:
        state["w1L"] = S__kp_rp_bank(weights["w13"][sl], weights["w13_sf"][sl])
        state["w2L"] = S__kp_pl_bank(weights["w2"][sl], weights["w2_sf"][sl])
        nb = S_BIG_MAX * S_TOP_K
        state["b_slot_tok"] = torch.zeros(nb, dtype=torch.int32, device=dev)
        state["b_slot_w"] = torch.zeros(nb, dtype=torch.float32, device=dev)
        state["b_tok_slot"] = torch.zeros(2 * nb, dtype=torch.int32, device=dev)
        state["b_meta"] = torch.zeros(3072, dtype=torch.int32, device=dev)
        state["b_inter"] = torch.zeros((nb, S_I), dtype=torch.bfloat16, device=dev)
        state["b_y"] = torch.zeros((nb, S_H), dtype=torch.bfloat16, device=dev)
        state["b_xg"] = torch.zeros((nb, S_H), dtype=torch.bfloat16, device=dev)
        state["b_ws"] = torch.zeros((nb, 2 * S_I), dtype=torch.float32, device=dev)
        state["b_cnt"] = torch.zeros(32768, dtype=torch.int32, device=dev)
        state["b_ws2"] = torch.zeros((nb, S_I), dtype=torch.float32, device=dev)
        state["b_cdone"] = torch.zeros(2048, dtype=torch.int32, device=dev)
    state["marlin"] = S__marlin_prepare(weights)
    torch.cuda.synchronize()
    return state


def S_forward_n(x_raw, norm_w, eps, topk_ids, lsp, topk_weights, state):
    """prefill-MX KPS: route-only + gather_s4 (KPERM-order xg) + gemm1 + gemm2 + combine, as the layer runs it."""
    S_route_side(topk_ids, lsp, topk_weights, state)
    return S_forward_ng(x_raw, norm_w, eps, topk_ids.numel(), state)


def S_route_side(topk_ids, lsp, topk_weights, state):
    """prefill-A RG: route-only on the current (side) stream; writes the S path's slot tables and chunk lists."""
    S__ext.s_route(topk_ids.contiguous(), topk_weights.to(torch.float32).contiguous(), lsp, state["b_slot_tok"], state["b_slot_w"],
                   state["b_tok_slot"], state["b_meta"])


def S_forward_ng(x_raw, norm_w, eps, n, state):
    """prefill-A RG: gather (+ pre-expert norm) -> gemm1 -> gemm2 -> combine, using the tables S_route_side wrote."""
    M = x_raw.shape[0]
    out = torch.empty((M, S_H), dtype=torch.bfloat16, device=x_raw.device)
    S__ext.moe_big2g(x_raw.contiguous(), norm_w, eps, state["w1L"], state["w2L"], state["gs1"], state["gs2"], state["norm_w"],
                     state["b_slot_w"], state["b_tok_slot"], state["b_meta"], state["b_xg"], state["b_inter"], state["b_y"], out, n, 0, 0,
                     state["b_ws"], state["b_cnt"], state["b_ws2"], state["b_cdone"])
    return out


def S_kernel_fn(data, state):
    x = data["hidden_states"]
    M = x.shape[0]
    cfg = data["config"]
    if not state["fast"] or M > S_BIG_MAX or cfg["local_start"] != 0 or cfg["local_count"] != S_LOCAL:
        return S__marlin_forward(data, state["marlin"], state["norm_w"])
    out = torch.empty((M, S_H), dtype=torch.bfloat16, device=x.device)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    if M <= S_SMALL_MAX:
        S__ext.moe_small(x.contiguous(), ids, wts, 0, state["w1p"], state["w2p"], state["gs1"], state["gs2"],
                       state["norm_w"], state["hbuf"], state["ybuf"], state["bar"], state["tok_slot"], state["segcnt"], out)
    else:
        return S__marlin_forward(data, state["marlin"], state["norm_w"])
    return out



def pf_prepare(weights, cap_tokens=16384):
    return VJM_prepare(weights, cap_tokens)


def pf_route_side(topk_ids, lsp, topk_weights, st, T):
    VJM_route_side(topk_ids, lsp, T)


def pf_forward_n(x_raw, norm_w, eps, topk_ids, lsp, topk_weights, st, pre=False):
    return VJM_forward(x_raw, topk_ids, lsp, topk_weights, pre)


def pf_forward(x, local_ids, topk_weights, st, nmax=None, grid=0):
    raise RuntimeError("prefill-C VJM: no pf path without the fold dtypes (use_pf requires them)")






# ======================= BEGIN NathenFernandes muse-bf16-proj cuBLASLt plan extension (MIT; changes listed in the license block at

PLT_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

using Config = std::array<int64_t, 9>;

Config config_of(const cublasLtMatmulAlgo_t& a) {
Config c{};
for (int i = 0; i < 9; ++i) {
size_t written = 0;
if (i >= 7) {
uint16_t value = 0;
cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
&value, sizeof(value), &written);
c[i] = value;
} else {
uint32_t value = 0;
cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
&value, sizeof(value), &written);
c[i] = value;
}
}
return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
if (attr >= 7) {
uint16_t v = value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
uint32_t v = value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}

std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
size_t bytes = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
if (!bytes) return {0};
std::vector<uint32_t> values(bytes / sizeof(uint32_t));
if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
return {0};
return values;
}

uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
uint32_t v = 0;
size_t written = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
return v;
}

struct LtContext {
cublasLtHandle_t handle = nullptr;
torch::Tensor workspace;
explicit LtContext(torch::Tensor ws) : workspace(ws) {
c10::cuda::CUDAGuard guard(ws.device());
LT_OK(cublasLtCreate(&handle));
}
~LtContext() { if (handle) cublasLtDestroy(handle); }
};

struct LtPlan {
std::shared_ptr<LtContext> context;
cublasLtMatmulDesc_t operation = nullptr;
cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
torch::Tensor weight, bias;
int m, n, k, layout, epilogue;
std::vector<cublasLtMatmulAlgo_t> algorithms;
std::vector<size_t> workspaces;
std::set<Config> seen;
std::vector<std::vector<int64_t>> diagnostics;
int checked = 0, heuristic_count = 0, id_count = 0;

LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols,
int inner, int variant, int epi)
: context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {
c10::cuda::CUDAGuard guard(w.device());
LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
int8_t fast = 0;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
bool is_row = layout % 2;
bool is_packed = layout >= 2;
cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
if (is_row) {
LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
is_packed ? n : k, is_packed ? n : k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout, (epi & 2) ? CUDA_R_32F : CUDA_R_16BF, m, n, n));
cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
for (auto d : {a_layout, b_layout, d_layout})
LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
} else {
LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
is_packed ? k : n, is_packed ? n : k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout, (epi & 2) ? CUDA_R_32F : CUDA_R_16BF, n, m, n));
}
cublasLtEpilogue_t e = (epi & 1) ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
if (epi & 1) {
bias = torch::zeros({std::max(m, n)}, w.options());
void* ptr = bias.data_ptr();
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
}
}

~LtPlan() {
if (operation) cublasLtMatmulDescDestroy(operation);
if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
}

bool add(const cublasLtMatmulAlgo_t& algo) {
Config c = config_of(algo);
if (seen.count(c)) return false;
seen.insert(c);
++checked;
if (diagnostics.size() < 32) {
uint64_t flags = 0;
size_t written = 0;
int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags, sizeof(flags), &written);
std::vector<int64_t> row(c.begin(), c.end());
row.push_back(flags);
row.push_back(status);
diagnostics.push_back(row);
}
if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
return false;
if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
uint64_t flags = 0;
size_t written = 0;
if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
return false;


if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
return false;
cublasLtMatmulHeuristicResult_t result{};
if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
algorithms.push_back(algo);
workspaces.push_back(result.workspaceSize);
return true;
}

int restore(std::vector<int64_t> values) {
TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
cublasLtMatmulAlgo_t algo{};
if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
for (int i = 1; i < 9; ++i) {
if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
}
if (!add(algo)) return -1;
return algorithms.size() - 1;
}

void enumerate(bool exhaustive) {
c10::cuda::CUDAGuard guard(weight.device());
cublasLtMatmulPreference_t pref;
LT_OK(cublasLtMatmulPreferenceCreate(&pref));
uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
&reduction, sizeof(reduction)));
for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
ws = std::min(ws, size_t(context->workspace.numel()));
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
std::vector<cublasLtMatmulHeuristicResult_t> result(256);
int count = 0;
auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
d_layout, d_layout, pref, 256, result.data(), &count);
if (rc != CUBLAS_STATUS_SUCCESS) continue;
heuristic_count += count;
for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
}
cublasLtMatmulPreferenceDestroy(pref);
if (!exhaustive) return;
std::array<int, 256> ids{};
LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, ids.size(), ids.data(), &id_count));
for (int i = 0; i < id_count; ++i) {
cublasLtMatmulAlgo_t a{};
if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, (epilogue & 2) ? CUDA_R_32F : CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
for (auto tile : tiles) for (auto stage : stages) {
auto b = a;
if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
add(b);
if (tiles.size() > 100) {
for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
auto s = b;
if (set_config(s, 8, cluster)) add(s);
}
}
}
}
}

void expand(std::vector<int> indices) {
for (int index : indices) {
auto a = algorithms.at(index);
if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
(cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
for (int split : {2, 3, 4, 6, 8, 12, 16}) {
auto b = a;
if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
}
}
auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
for (auto stage : stages) {
auto b = a;
if (set_config(b, 6, stage)) add(b);
}
for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
auto b = a;
if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
}
}
}
}
}

std::vector<std::vector<int64_t>> metadata() const {
std::vector<std::vector<int64_t>> result;
for (size_t i = 0; i < algorithms.size(); ++i) {
Config c = config_of(algorithms[i]);
std::vector<int64_t> row(c.begin(), c.end());
row.push_back(workspaces[i]);
result.push_back(row);
}
return result;
}

int run(torch::Tensor x, torch::Tensor out, int index) {
const float alpha = 1.0f, beta = 0.0f;
const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
&beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
}
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("version", []() { return cublasLtGetVersion(); });
pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context")
.def(pybind11::init<torch::Tensor>());
pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan")
.def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int, int>())
.def("enumerate", &LtPlan::enumerate).def("expand", &LtPlan::expand)
.def("metadata", &LtPlan::metadata).def("restore", &LtPlan::restore).def("run", &LtPlan::run)
.def_readonly("checked", &LtPlan::checked).def_readonly("heuristic_count", &LtPlan::heuristic_count)
.def_readonly("diagnostics", &LtPlan::diagnostics)
.def_readonly("id_count", &LtPlan::id_count);
}
'''
# ======================= END NathenFernandes muse-bf16-proj cuBLASLt plan extension =======================

_LICENSE_NATHEN = r"""
MIT License

Copyright (c) 2026 Nathen Fernandes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
PLT__ext = _bg_load(name="okc_pf_plt_v1", cpp_sources=PLT_CPP, with_cuda=True, extra_cflags=["-O3", "-std=c++20"],
                    extra_ldflags=["-l:libcublasLt.so.13"], verbose=False)
PLT_VERSION = 130101
PLT_WS = 32 << 20
PLT_PINS = {('pooler', 753): (0, 0, [66, 32, 1, 0, 0, 5, 35, 0, 3]), ('unpooler', 753): (3, 0, [66, 31, 1, 0, 0, 4, 35, 0, 2]), ('router', 753): (3, 2, [66, 33, 4, 2, 0, 7, 35, 0, 2]), ('qkv_gate', 3012): (0, 0, [66, 496, 1, 0, 0, 5, 35, 0, 2]), ('o', 3012): (0, 0, [66, 166, 1, 0, 0, 2, 35, 0, 3]), ('router', 3012): (0, 2, [66, 33, 1, 0, 0, 7, 35, 0, 5])}


def PLT_prepare(wts, state):
    """Restore PLT_PINS for the weights in wts ({name: BF16 [n, k]}); state['plt_pins'][(layer, T)] = (plan, index, n, k, epi)."""
    pins = {}
    try:
        if PLT__ext.version() != PLT_VERSION:
            raise RuntimeError("cuBLASLt version")
        dev = next(iter(wts.values())).device
        ws = torch.empty(PLT_WS, dtype=torch.uint8, device=dev)
        ctx = PLT__ext.Context(ws)
        g = torch.Generator(device=dev).manual_seed(20261029)
        for (layer, m), (layout, epi, cfg) in PLT_PINS.items():
            w = wts.get(layer)
            if w is None or w.dtype != torch.bfloat16 or not w.is_contiguous():
                continue
            n, k = w.shape
            plan = PLT__ext.Plan(ctx, w.t().contiguous() if layout >= 2 else w, m, n, k, layout, epi)
            idx = plan.restore(list(cfg))
            if idx < 0 or list(plan.metadata()[idx][:9]) != list(cfg) or plan.metadata()[idx][9] > PLT_WS:
                continue
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            x[0].zero_(); x[0, 17] = 32.0
            y = torch.empty((m, n), dtype=torch.float32 if epi & 2 else torch.bfloat16, device=dev)
            if plan.run(x, y, idx) != 0:
                continue
            ref = x.double() @ w.double().t()
            err = ((y.double() - ref).norm() / ref.norm()).item()
            if err < 5e-3 and torch.equal(y[0], (w[:, 17].double() * 32.0).to(y.dtype)):
                pins[(layer, m)] = (plan, idx, n, k, epi)
        state["plt_ctx"] = (ctx, ws)
    except Exception:
        pins = {}
    state["plt_pins"] = pins


def PLT_run(x, key, n, pins):
    """The pinned plan's output for x, or None (no pin for key, or x not as the plan needs it)."""
    p = pins.get(key)
    if (p is None or p[2] != n or x.dtype != torch.bfloat16 or not x.is_contiguous() or tuple(x.shape) != (key[1], p[3])
            or x.data_ptr() % 256):
        return None
    out = torch.empty((key[1], p[2]), dtype=torch.float32 if p[4] & 2 else torch.bfloat16, device=x.device)
    return out if p[0].run(x, out, p[1]) == 0 else None


def PLT_router(x, state):
    """RT-OV's router GEMM, [T, 8192] x [hi | lo]^T -> FP32 [T, 512], on the pinned plan for this T when there is one."""
    lo = PLT_run(x, ("router", x.shape[0]), state["router_hilo_t"].shape[1], state.get("plt_pins", {}))
    return lo if lo is not None else torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)



KVG__SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void __launch_bounds__(256) kv_gather(const uint4* __restrict__ kc, const uint4* __restrict__ vc,
const int* __restrict__ pt, int ntok, uint4* __restrict__ kd, uint4* __restrict__ vd) {
asm volatile("griddepcontrol.launch_dependents;");
const int lane = threadIdx.x & 31, sub = lane >> 3, part = lane & 7;
const int warps = gridDim.x * (blockDim.x >> 5);
for (int t = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub; t < ntok; t += warps * 4) {
int r = __ldg(pt + t); r = r < 0 ? 0 : r;
const size_t s = (size_t)r * 8 + part, d = (size_t)t * 8 + part;
const uint4 k = __ldcs(kc + s), v = __ldcs(vc + s);
__stcs(kd + d, k); __stcs(vd + d, v);
}
}
void kv_gather_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, torch::Tensor vd) {
const int ntok = pt.numel();
static int sms = 0; if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
kv_gather<<<sms * 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(kc.data_ptr()), reinterpret_cast<const uint4*>(vc.data_ptr()),
pt.data_ptr<int>(), ntok, reinterpret_cast<uint4*>(kd.data_ptr()), reinterpret_cast<uint4*>(vd.data_ptr()));
}
"""
KVG__ext = _bg_load(name="okc_pf_kvg27_pdla", cpp_sources="void kv_gather_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, torch::Tensor vd);",
                    cuda_sources=KVG__SRC, functions=["kv_gather_launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                    verbose=False)





import json as _fx_json, os as _fx_os, sys as _fx_sys, tempfile as _fx_tmp, hashlib as _fx_hash
# ======================= BEGIN FlashAttention-3 hopper headers (sgl-attn f89bc23; BSD-3-Clause, text in _LICENSE_FA3; changes listed in the license block at the top of this file) =======================
_LICENSE_FA3 = r"""BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Copyright lines of the vendored headers in FX__FILES (their comments are stripped there):
  block.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  cuda_check.h: Copyright (c) 2024, Tri Dao.
  epilogue_fwd.hpp: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  flash.h: Copyright (c) 2023, Tri Dao.
  flash_fwd_kernel_sm80.h: Copyright (c) 2024, Tri Dao.
  flash_fwd_kernel_sm90.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  flash_fwd_launch_template.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  grouped_num_splits.cuh: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  grouped_prepare.cuh: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  heuristics.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  mainloop_fwd_sm80.hpp: Copyright (c) 2024, Tri Dao.
  mainloop_fwd_sm90_tma_gmma_ws.hpp: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  mask.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  named_barrier.hpp: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  pack_gqa.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  paged_kv.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  rotary.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  seqlen.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  sm90_pipeline_no_cluster.hpp: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  softmax.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  tile_scheduler.hpp: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  tile_size.h: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
  utils.h: Copyright (c) 2024, Tri Dao.
"""
FX__FILES = {
    'LICENSE': r"""BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
""",
    'block.h': r"""/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

namespace flash {

template <class SeqlenInfo_t, int kBlockM, int kBlockN, bool Is_causal, bool Is_local, bool PackGQA=false, bool Split=false>
struct BlockMN {

    static
    CUTLASS_DEVICE
    cute::tuple<int, int, int> get_n_block_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const bidb, int const split_idx, int const num_splits,
            int const window_size_left, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {

        int seqlen_k = seqlen_info.seqlen_k;
        int const seqlen_q = seqlen_info.seqlen_q;
        int n_offset = 0;

        // If local, calculate n_offset and update seqlen_k
        if constexpr (Is_local) {
            int m_idx_min = m_block * kBlockM;
            if (PackGQA) { m_idx_min = qhead_per_khead_divmod.divide(m_idx_min); }
            int const n_idx = m_idx_min + seqlen_k - seqlen_q;
            int n_idx_left = n_idx - window_size_left;
            if (attention_chunk_divmod.divisor > 0) {
                n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
            }
            // unlike previously, we don't divide by kBlockN because we want offset for seqlen_k
            n_offset = std::max(int(0), n_idx_left);
            // Subtract n_offset from seqlen_k for subsequent calculations such as n_block_max
            seqlen_k -= n_offset;
        }

        int n_block_max = cute::ceil_div(seqlen_k, kBlockN);
        if constexpr (Is_causal || Is_local) {
            int m_idx_max = (m_block + 1) * kBlockM;
            // TODO: check off-by-1 error
            if (PackGQA) { m_idx_max = qhead_per_khead_divmod.divide(m_idx_max - 1) + 1 ; }
            // If local, blocking (m_idx_max - m_idx_min + window_size_right + window_size_left)
            n_block_max = std::min(n_block_max,
                                   cute::ceil_div(m_idx_max + seqlen_k - seqlen_q + window_size_right, kBlockN));
        }
        // Now, only adjust n_block_min if split
        int n_block_min = 0;
        // if (threadIdx.x == 128) { printf("Inside, bid.x = %d, bid.y = %d, bid.z = %d, split_idx = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.x, blockIdx.y, blockIdx.z, split_idx, n_block_min, n_block_max); }
        if constexpr (Split) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            int split_idx_actual = split_idx & 0x0000FFFF;
            int num_splits_actual = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            int num_n_blocks_per_split = n_block_max <= n_block_min ? 0 : cute::ceil_div(n_block_max - n_block_min, num_splits_actual);
            n_block_min = n_block_min + split_idx_actual * num_n_blocks_per_split;
            n_block_max = std::min(n_block_min + num_n_blocks_per_split, n_block_max);
            // if (threadIdx.x == 128) { printf("Inside, bid.x = %d, bid.y = %d, bid.z = %d, split_idx = %d, num_splits_dynamic = %d, num_splits_actual = %d, num_n_blocks_per_split = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.x, blockIdx.y, blockIdx.z, split_idx, num_splits_dynamic, num_splits_actual, num_n_blocks_per_split, n_block_min, n_block_max); }
        }
        // if (threadIdx.x == 128) { printf("After split, inside, bid.y = %d, bid.z = %d, split_idx = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.y, blockIdx.z, split_idx, n_block_min, n_block_max); }
        // Return n_offset to add to KV gmem pointers and use in masks
        return {n_block_min, n_block_max, n_offset};
    }

    static
    CUTLASS_DEVICE
    cute::tuple<int, int> get_n_block_k_new_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const bidb, int const split_idx, int const num_splits,
            int const window_size_left, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {

        // TODO: check logic with n_offset
        auto [n_block_min, n_block_max, n_offset] = get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, num_splits,
            window_size_left, window_size_right, attention_chunk_divmod, qhead_per_khead_divmod);
        int const idx_k_new_min = std::max(n_block_min * kBlockN + n_offset - seqlen_info.seqlen_k_og, 0);
        int const idx_k_new_max = std::min(n_block_max * kBlockN + n_offset - seqlen_info.seqlen_k_og, seqlen_info.seqlen_k_new);
        int const n_block_new_min = idx_k_new_min / kBlockN;
        int const n_block_new_max = idx_k_new_max > idx_k_new_min ? cute::ceil_div(idx_k_new_max, kBlockN) : n_block_new_min;
        // if (threadIdx.x == 128 && m_block == 0) { printf("bidb = %d, seqlen_k_new = %d, seqlen_k_og = %d, n_block_min = %d, n_block_max = %d, idx_k_new_min = %d, idx_k_new_max = %d, n_block_new_min = %d, n_block_new_max = %d\n", bidb, seqlen_k_new, seqlen_k_og, n_block_min, n_block_max, idx_k_new_min, idx_k_new_max, n_block_new_min, n_block_new_max);}
        return {n_block_new_min, n_block_new_max};
    }

    static
    CUTLASS_DEVICE
    cute::tuple<int, int> get_m_block_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const n_block, int const bidb,
            int const window_size_left, int const window_size_right, int const sink_token_length) {
        // TODO: support attention_chunk
        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;
        int m_block_max = cute::ceil_div(seqlen_q, kBlockM);
        if constexpr (Is_local) {
            if (n_block >= cute::ceil_div(sink_token_length, kBlockN)) {
                m_block_max = std::min(m_block_max, cute::ceil_div((n_block + 1) * kBlockN + seqlen_q - seqlen_k + window_size_left, kBlockM));
            }
        }
        int m_block_min = 0;
        if constexpr (Is_causal || Is_local) {
            m_block_min = std::max(m_block_min, (n_block * kBlockN + seqlen_q - seqlen_k - window_size_right) / kBlockM);
        }
        return {m_block_min, m_block_max};
    }

    // If we have separate iterations with causal or local masking at the start, where do we stop
    static
    CUTLASS_DEVICE
    int get_n_block_min_causal_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {
        int const m_idx_min = !PackGQA ? m_block * kBlockM : qhead_per_khead_divmod.divide(m_block * kBlockM);
        int const n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
        if (Is_local && attention_chunk_divmod.divisor > 0) {
            n_idx_right = std::min(n_idx_right, flash::round_up(attention_chunk_divmod, n_idx));
        }
        return std::max(n_block_min, n_idx_right / kBlockN);
    }

    // If we have separate iterations with local masking at the end, where do we stop the non-masked iterations
    static
    CUTLASS_DEVICE
    int get_n_block_min_before_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_left,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {
        int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : qhead_per_khead_divmod.divide((m_block + 1) * kBlockM - 1) + 1;
        int const n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int n_idx_left = !Is_local ? n_idx : n_idx - window_size_left;
        if (Is_local && attention_chunk_divmod.divisor > 0) {
            n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
        }
        return !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
    }

};

} // namespace flash
""",
    'cuda_check.h': r"""



#pragma once

#include <assert.h>
#include <stdlib.h>

#define CHECK_CUDA(call)                        \
    do {                                                                                                  \
        cudaError_t status_ = call;                                                                       \
        if (status_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)

#define CHECK_CUDA_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastError())
""",
    'epilogue_fwd.hpp': r"""



#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>
#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"

#include "seqlen.h"
#include "named_barrier.hpp"
#include "pack_gqa.h"
#include "utils.h"

namespace flash {

using namespace cute;

template <class TileShape_MNK_PV_, class ClusterShape_, class Element_, class ArchTag_,
int NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false>
struct CollectiveEpilogueFwd {

using TileShape_MNK_PV = TileShape_MNK_PV_;
using ClusterShape = ClusterShape_;
using Element = Element_;
using ElementPartial = float;
using ArchTag = ArchTag_;
static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
static constexpr bool Varlen = Varlen_;
static constexpr bool PackGQA = PackGQA_;
static constexpr bool Split = Split_;
static constexpr bool Use_smem = !(Split && !Varlen);
static constexpr bool Use_TMA_O = ArchTag::kMinComputeCapability >= 90 && !Varlen && !Split && !PackGQA;

static_assert(ArchTag::kMinComputeCapability >= 80);
static_assert(ArchTag::kMinComputeCapability >= 90 || CUTE_STATIC_V(size(ClusterShape{})) == 1);
static_assert(sizeof(Element) <= 2);

static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});

static constexpr bool LargeHeadDimV = kHeadDimV > 256;

using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;


static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimV % kGmemElemsPerStore == 0, "Headdim must be a multiple of kGmemElemsPerStore");



static constexpr int kBytePerRow = kHeadDimV * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerStore;

static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0);
static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumEpilogueThreads / kGmemThreadsPerRow");
using GmemTiledCopyO = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));

using SmemLayoutAtomOTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
using SmemLayoutOTMA = decltype(tile_to_shape(SmemLayoutAtomOTMA{}, select<0, 1>(TileShape_MNK_PV{})));
static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
using SmemLayoutAtomO = decltype(
composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
Layout<Shape<_8, Int<kBlockKGmem>>,
Stride<Int<kBlockKGmem>, _1>>{}));
using SmemLayoutOSTS = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_MNK_PV{})));
using SmemLayoutO = std::conditional_t<ArchTag::kMinComputeCapability >= 90, SmemLayoutOTMA, SmemLayoutOSTS>;

using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
using StrideLSE = cute::Stride<_1, int64_t, int64_t, int64_t>;

using ShapeOPacked = std::conditional_t<!PackGQA, ShapeO, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t, int32_t>>;
using StrideOPacked = std::conditional_t<!PackGQA, StrideO, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t, int64_t>>;

using ShapeLSEPacked = std::conditional_t<!PackGQA, cute::Shape<int32_t, int32_t, int32_t, int32_t>, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
using StrideLSEPacked = std::conditional_t<!PackGQA, StrideLSE, cute::Stride<cute::Stride<int64_t, _1>, int64_t, int64_t, int64_t>>;

using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
using CopyOpR2S = std::conditional_t<
ArchTag::kMinComputeCapability >= 90,

decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>()),
AutoVectorizingCopyWithAssumedAlignment<128>
>;
using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;






struct TensorStorage : cute::aligned_struct<128> {
cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0> smem_o;
};

using TMA_O = std::conditional_t<
Use_TMA_O,
decltype(make_tma_copy(
GmemTiledCopyOTMA{},
make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeO{}, StrideO{}),
SmemLayoutOTMA{},
select<0, 1>(TileShape_MNK_PV{}),
_1{})),
std::nullptr_t
>;


struct Arguments {
Element* ptr_O;
ShapeO const shape_O;
StrideO const stride_O;
ElementPartial* ptr_O_partial;
StrideO const stride_O_partial;
float* ptr_LSE;
StrideLSE const stride_LSE;
float* ptr_LSE_partial;
StrideLSE const stride_LSE_partial;
int32_t const nheads_kv;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
};


struct Params {
Element* ptr_O;
ShapeO const shape_O;
StrideO const stride_O;
ShapeOPacked const shape_O_packed;
StrideOPacked const stride_O_packed;
ElementPartial* ptr_O_partial;
StrideO const stride_O_partial;
StrideOPacked const stride_O_partial_packed;
float* ptr_LSE;
StrideLSE const stride_LSE;
ShapeLSEPacked const shape_LSE_packed;
StrideLSEPacked const stride_LSE_packed;
float* ptr_LSE_partial;
StrideLSE const stride_LSE_partial;
StrideLSEPacked const stride_LSE_partial_packed;
cutlass::FastDivmod qhead_per_khead_divmod;
TMA_O tma_store_O;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
};

static Params
to_underlying_arguments(Arguments const& args) {
Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
TMA_O tma_store_O = [&]{
if constexpr (Use_TMA_O) {
return make_tma_copy(GmemTiledCopyOTMA{}, mO, SmemLayoutO{}, select<0, 1>(TileShape_MNK_PV{}), _1{});
} else {
return nullptr;
}
}();

int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_O), args.nheads_kv);
auto const shape_O_packed = cute::conditional_return<!PackGQA>(
args.shape_O,
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), get<1>(args.shape_O), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
);
auto const stride_O_packed = cute::conditional_return<!PackGQA>(
args.stride_O,
make_stride(make_stride(get<2>(args.stride_O), get<0>(args.stride_O)), get<1>(args.stride_O), get<2>(args.stride_O) * qhead_per_khead, get<3>(args.stride_O), get<4>(args.stride_O))
);
auto const stride_O_partial_packed = cute::conditional_return<!PackGQA>(
args.stride_O_partial,
make_stride(make_stride(get<2>(args.stride_O_partial), get<0>(args.stride_O_partial)), get<1>(args.stride_O_partial), get<2>(args.stride_O_partial) * qhead_per_khead, get<3>(args.stride_O_partial), get<4>(args.stride_O_partial))
);

auto const shape_LSE_packed = cute::conditional_return<!PackGQA>(
select<0, 2, 3, 4>(args.shape_O),
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
);
auto const stride_LSE_packed = cute::conditional_return<!PackGQA>(
args.stride_LSE,
make_stride(make_stride(get<1>(args.stride_LSE), get<0>(args.stride_LSE)), get<1>(args.stride_LSE) * qhead_per_khead, get<2>(args.stride_LSE), get<3>(args.stride_LSE))
);
auto const stride_LSE_partial_packed = cute::conditional_return<!PackGQA>(
args.stride_LSE_partial,
make_stride(make_stride(get<1>(args.stride_LSE_partial), get<0>(args.stride_LSE_partial)), get<1>(args.stride_LSE_partial) * qhead_per_khead, get<2>(args.stride_LSE_partial), get<3>(args.stride_LSE_partial))
);
return {args.ptr_O, args.shape_O, args.stride_O, shape_O_packed, stride_O_packed,
args.ptr_O_partial, args.stride_O_partial, stride_O_partial_packed,
args.ptr_LSE, args.stride_LSE, shape_LSE_packed, stride_LSE_packed,
args.ptr_LSE_partial, args.stride_LSE_partial, stride_LSE_partial_packed,
cutlass::FastDivmod(qhead_per_khead),
tma_store_O, args.cu_seqlens, args.seqused};
}


CUTLASS_DEVICE
static void prefetch_tma_descriptors(Params const& params) {
if constexpr (Use_TMA_O) {
cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor());
}
}

template <typename SharedStorage, typename FrgTensorO, typename FrgTensorLSE, typename TiledMma>
CUTLASS_DEVICE void
store(Params const& params,
FrgTensorO& tOrO,
FrgTensorLSE const& lse,
SharedStorage& shared_storage,
TiledMma tiled_mma,
int thread_idx,
cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
) {

auto [m_block, bidh, bidb, split_idx] = block_coord;
int num_splits = get<4>(params.shape_O_packed);
if constexpr (Split && Varlen) {
uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
split_idx &= 0x0000FFFF;
}
bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);

Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});


static constexpr bool NeedFP8Permute = FP8PermuteCol && (sizeof(Element) == 2 || sizeof(Element) == 4);


if constexpr (NeedFP8Permute && Split) { flash::permute_output_fp8_Vcolmajor(tOrO); }
Tensor tOrO_out = make_tensor_like<Element>(tOrO);
flash::convert_type_out(tOrO, tOrO_out);
if constexpr (NeedFP8Permute && !Split) { flash::permute_output_fp8_Vcolmajor(tOrO_out); }





flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);


if constexpr (Use_smem) {
auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);
Tensor taccOsO = smem_thr_copy_O.partition_D(sO);

cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
if constexpr (Use_TMA_O) {
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
} else {
flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
}
} else {
if constexpr (ArchTag::kMinComputeCapability >= 90) {
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}

flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
bool is_varlen = Varlen && params.cu_seqlens;
int offset_o = seqlen_info.offset;
int seqlen_o = seqlen_info.seqlen;
int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);


auto thread_mma = tiled_mma.get_thread_slice(thread_idx);

Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));

using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
using PackGQApartial_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, ElementPartial>;

Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
params.shape_LSE_packed,
!is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);

if (!LargeHeadDimV || warp_group_idx == 0) {
if constexpr (!PackGQA) {
#pragma unroll
for (int mi = 0; mi < size(lse); ++mi) {
int const row = m_block * kBlockM + get<0>(taccOcO_row(mi));
if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o) { mLSE(row) = lse(mi); }
}
} else {
PackGQA_t::store_LSE(mLSE, lse, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}


if constexpr (Use_TMA_O) {
Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O)(_, _, bidh, bidb, split_idx);
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
auto block_tma_O = params.tma_store_O.get_slice(_0{});
Tensor tOgO = block_tma_O.partition_D(gO);
Tensor tOsO = block_tma_O.partition_S(sO);
int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
if (cute::elect_one_sync()) {
cute::copy(params.tma_store_O, tOsO, tOgO);
tma_store_arrive();
tma_store_wait<0>();
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}
} else {
if (!is_split) {
Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));

GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor tOsO = gmem_thr_copy_O.partition_S(sO);

Tensor tOrO = make_fragment_like(tOsO);
cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
if constexpr (ArchTag::kMinComputeCapability >= 90) {
cutlass::arch::fence_view_async_shared();
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
if constexpr (!PackGQA) {

Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOsO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
Tensor tOgO = gmem_thr_copy_O.partition_D(gO);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
);
} else {

PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
} else {
Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset_o * get<0>(params.stride_O_partial)), params.shape_O_packed, params.stride_O_partial_packed)(_, _, bidh, !is_varlen ? bidb : 0, split_idx);
Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));

if constexpr (Use_smem) {
if constexpr (ArchTag::kMinComputeCapability >= 90) {
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}
if constexpr (!PackGQA) {
static constexpr int kGmemElemsPerStoreDirect = 2;
cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementPartial> gmem_copy_direct;

Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
Tensor tOgO = thread_mma.partition_C(gOpartial);
Tensor tOgO_rowcol = make_tensor(tOgO.data(), flash::convert_layout_acc_rowcol(tOgO.layout()));
Tensor tOgO_copy = cute::tiled_divide(tOgO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);
#pragma unroll
for (int m = 0; m < size(taccOcO_row); ++m) {
if (get<0>(taccOcO_row(m)) < seqlen_o - m_block * kBlockM) {
#pragma unroll
for (int k = 0; k < size(taccOcO_col) / kGmemElemsPerStoreDirect; ++k) {
if (get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect)) < get<1>(params.shape_O)) {
cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), tOgO_copy(_, m, k));
}
}
}
}
} else {
PackGQApartial_t::store_O_direct(mOpartial, tOrO, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}
}
}

CUTLASS_DEVICE void
store_tail() {

}


CUTLASS_DEVICE void
store_zero(
Params const& params,
int thread_idx,
cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
) {
static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
auto [m_block, bidh, bidb, split_idx] = block_coord;
int num_splits = get<4>(params.shape_O_packed);
if constexpr (Split && Varlen) {
uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
split_idx &= 0x0000FFFF;
}
bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);

flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
bool const is_varlen = Varlen && params.cu_seqlens;
int offset_o = seqlen_info.offset;
int seqlen_o = seqlen_info.seqlen;
int qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
params.shape_LSE_packed,
!is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
Tensor gLSE = local_tile(mLSE, Shape<Int<kBlockM>>{}, make_coord(m_block));

static_assert(kBlockM <= NumEpilogueThreads);
if (thread_idx < kBlockM) {
const int row = m_block * kBlockM + thread_idx;
if constexpr (!PackGQA) {
if (row < seqlen_o) { mLSE(row) = -INFINITY; }
} else {
if (row < seqlen_o * qhead_per_khead) {
int m_idx, h_idx;
m_idx = params.qhead_per_khead_divmod.divmod(h_idx, row);

mLSE(make_coord(make_coord(h_idx, m_idx))) = -INFINITY;
}
}
}



if (!is_split) {
Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});

GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
if constexpr (!PackGQA) {
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
Tensor tOrO = make_fragment_like(tOgO);
cute::clear(tOrO);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
);
} else {

using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
Tensor tOrO = make_tensor<Element>(make_shape(Shape<_1, Int<kGmemElemsPerStore>>{}, size<1>(tOcO), size<2>(tOcO)));
cute::clear(tOrO);
PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}

}

};

}
""",
    'flash.h': r"""



#pragma once

#include <cuda.h>
#include <vector>



struct Qkv_params {
using index_t = int64_t;

void *__restrict__ q_ptr;
void *__restrict__ k_ptr;
void *__restrict__ v_ptr;


index_t q_batch_stride;
index_t k_batch_stride;
index_t v_batch_stride;
index_t q_row_stride;
index_t k_row_stride;
index_t v_row_stride;
index_t q_head_stride;
index_t k_head_stride;
index_t v_head_stride;
index_t v_dim_stride;


int h, h_k;
};



struct Flash_fwd_params : public Qkv_params {
using index_t = int64_t;


void * __restrict__ o_ptr;
void * __restrict__ oaccum_ptr;


index_t o_batch_stride;
index_t o_row_stride;
index_t o_head_stride;


void * __restrict__ softmax_lse_ptr;
void * __restrict__ softmax_lseaccum_ptr;


float * __restrict__ q_descale_ptr;
float * __restrict__ k_descale_ptr;
float * __restrict__ v_descale_ptr;
index_t q_descale_batch_stride;
index_t q_descale_head_stride;
index_t k_descale_batch_stride;
index_t k_descale_head_stride;
index_t v_descale_batch_stride;
index_t v_descale_head_stride;


int b, seqlen_q, seqlen_k, seqlen_knew, d, seqlen_q_rounded, seqlen_k_rounded, d_rounded, rotary_dim;
int total_q, total_k, total_knew;
int b_k;
int dv, dv_rounded;


float scale_softmax;
float softcap;


int * __restrict__ cu_seqlens_q;
int * __restrict__ cu_seqlens_k;
int * __restrict__ cu_seqlens_knew;
int * __restrict__ leftpad_k;


int *__restrict__ seqused_q;
int *__restrict__ seqused_k;


index_t oaccum_split_stride;
index_t oaccum_batch_stride;
index_t oaccum_row_stride;
index_t oaccum_head_stride;


index_t lseaccum_split_stride;
index_t lseaccum_batch_stride;
index_t lseaccum_head_stride;


void * __restrict__ knew_ptr;
void * __restrict__ vnew_ptr;


index_t knew_batch_stride;
index_t vnew_batch_stride;
index_t knew_row_stride;
index_t vnew_row_stride;
index_t knew_head_stride;
index_t vnew_head_stride;

void *__restrict__ qv_ptr;
index_t qv_batch_stride;
index_t qv_row_stride;
index_t qv_head_stride;


void * __restrict__ rotary_cos_ptr;
void * __restrict__ rotary_sin_ptr;
int *__restrict__ seqlens_rotary;


int * __restrict__ kv_batch_idx;


int * __restrict__ page_table;
index_t page_table_batch_stride;
int page_size;
int num_pages;
bool pagedkv_tma;


float p_dropout;


uint8_t p_dropout_in_uint8_t;


float rp_dropout;


int window_size_left, window_size_right;
int attention_chunk;


uint64_t * rng_state;

bool is_bf16;
bool is_fp32;
bool is_e4m3;
bool is_causal;
bool is_local;

bool is_rotary_interleaved;

int num_splits;
bool pack_gqa;

int * __restrict__ tile_count_semaphore;
int * __restrict__ num_m_blocks_ptr;

int * __restrict__ num_splits_dynamic_ptr;
int * __restrict__ varlen_batch_idx_ptr;
int * __restrict__ num_nheads_in_l2_ptr;
bool skip_scheduler_metadata_computation;
bool varlen_sort_batches;
int tile_count_semaphore_offset;
bool head_swizzle;
bool prepare_varlen_pdl;

int arch;
int num_sm;
bool only_qv;


void *__restrict__ sink_ptr;
int * __restrict__ sparse_mask_fine;


int sparse_mask_k_block_size;
int sparse_mask_q_tile_size;
int sparse_mask_max_k_blocks;

int sparse_mask_fine_k_stride;
int sparse_mask_fine_q_stride;

bool use_sparse_mask;
};



struct Flash_bwd_params : public Flash_fwd_params {
using index_t = int64_t;


void *__restrict__ do_ptr;
void *__restrict__ dq_ptr;
void *__restrict__ dk_ptr;
void *__restrict__ dv_ptr;


void *__restrict__ dq_accum_ptr;
void *__restrict__ dk_accum_ptr;
void *__restrict__ dv_accum_ptr;






index_t do_batch_stride;
index_t do_row_stride;
index_t do_head_stride;
index_t dq_batch_stride;
index_t dk_batch_stride;
index_t dv_batch_stride;
index_t dq_row_stride;
index_t dk_row_stride;
index_t dv_row_stride;
index_t dq_head_stride;
index_t dk_head_stride;
index_t dv_head_stride;


void *__restrict__ dsoftmax_sum;
void *__restrict__ softmax_lse_log2_ptr;

int *__restrict__ dq_semaphore;
int *__restrict__ dk_semaphore;
int *__restrict__ dv_semaphore;

bool deterministic;
index_t dq_accum_split_stride;
};



template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream);
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
template <int Arch, typename T, int kHeadDim, bool Has_softcap>
void run_mha_bwd_(Flash_bwd_params &params, cudaStream_t stream);
template <typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, cudaStream_t stream, bool enable_pdl);
""",
    'flash_fwd_kernel_sm80.h': r"""



#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/kernel_hardware_info.h>

#include "seqlen.h"
#include "utils.h"
#include "softmax.h"

namespace flash {

using namespace cute;

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm80 {

public:


using CollectiveMainloop = CollectiveMainloop_;
using CollectiveEpilogue = CollectiveEpilogue_;
static constexpr bool Is_causal = CollectiveMainloop::Is_causal;
static constexpr bool Is_local = CollectiveMainloop::Is_local;
static_assert(CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen);
static constexpr bool Has_softcap = CollectiveMainloop::Has_softcap;
static constexpr bool Varlen = CollectiveMainloop::Varlen;
static constexpr bool PagedKV = CollectiveMainloop::PagedKV;
static constexpr bool Split = CollectiveMainloop::Split;
static constexpr bool Is_FP8 = CollectiveMainloop::Is_FP8;
static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
static constexpr bool AppendKV = CollectiveMainloop::AppendKV;
static constexpr bool PackGQA = CollectiveMainloop::PackGQA;
static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;


using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
using TiledMma = typename CollectiveMainloop::TiledMma;
using ArchTag = typename CollectiveMainloop::ArchTag;
using MainloopArguments = typename CollectiveMainloop::Arguments;
using MainloopParams = typename CollectiveMainloop::Params;


using EpilogueArguments = typename CollectiveEpilogue::Arguments;
using EpilogueParams = typename CollectiveEpilogue::Params;

static_assert(ArchTag::kMinComputeCapability >= 80);

using TileScheduler = TileScheduler_;
using TileSchedulerArguments = typename flash::TileSchedulerArguments;
using TileSchedulerParams = typename TileScheduler::Params;

static constexpr uint32_t NumThreads = CUTE_STATIC_V(size(TiledMma{}));
static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
static constexpr uint32_t MinBlocksPerMultiprocessor = NumThreads == 128 ? 2 : 1;




static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage))
- int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)))
- int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_k)));
static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;
struct SharedStorage {
struct TensorStorage : cute::aligned_struct<128> {
union {
struct {
cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
typename CollectiveMainloop::TensorStorage mainloop;
};

typename CollectiveEpilogue::TensorStorage epilogue;
};
} tensors;

alignas(16) typename TileScheduler::SharedStorage smem_scheduler;

};

static constexpr int SharedStorageSize = sizeof(SharedStorage);


struct Arguments {
MainloopArguments mainloop{};
EpilogueArguments epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerArguments scheduler{};
};


struct Params {
MainloopParams mainloop{};
EpilogueParams epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerParams scheduler{};
};






static
Params
to_underlying_arguments(Arguments const& args) {
CUTLASS_TRACE_HOST("to_underlying_arguments():");


int sm_count = args.hw_info.sm_count;
if (sm_count <= 0) {
CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
"  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
}

CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
return {
CollectiveMainloop::to_underlying_arguments(args.mainloop),
CollectiveEpilogue::to_underlying_arguments(args.epilogue),
hw_info,
TileScheduler::to_underlying_arguments(args.scheduler)
};
}


static dim3
get_grid_shape(Params const& params) {
return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count * MinBlocksPerMultiprocessor);
}

static dim3
get_block_shape() {
return dim3(MaxThreadsPerBlock, 1, 1);
}

CUTLASS_DEVICE
void
operator()(Params const& params, char* smem_buf) {

static constexpr int kBlockM = get<0>(TileShape_MNK{});

SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

CollectiveMainloop mainloop;
CollectiveEpilogue epilogue;

TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.smem_scheduler));

TiledMma tiled_mma;

scheduler.init_consumer();

int warp_idx = cutlass::canonical_warp_idx_sync();
CUTLASS_PRAGMA_NO_UNROLL
for (auto work_tile_info = warp_idx == 0 ? scheduler.template get_initial_work< true>(params.scheduler) : scheduler.template get_initial_work< false>(params.scheduler);
work_tile_info.is_valid(params.scheduler);
work_tile_info = warp_idx == 0 ? scheduler.template get_next_work< true>(params.scheduler, work_tile_info) : scheduler.template get_next_work< false>(params.scheduler, work_tile_info)) {

Tensor tOrO = partition_fragment_C(tiled_mma, select<0, 2>(TileShape_MNK{}));
float softmax_scale_log2 = params.mainloop.softmax_scale_log2;

auto block_coord = work_tile_info.get_block_coord(params.scheduler);
int const bidb = get<2>(block_coord);
if constexpr (Is_FP8 && !Has_softcap) {
int const bidh = get<1>(block_coord);
int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
softmax_scale_log2 *= q_descale * k_descale;
}
flash::Softmax<2 * (2 * kBlockM / NumThreads),  !Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);

SeqlenInfo_t seqlen_info{
bidb,
get<0>(params.mainloop.shape_Q),
!PagedKV ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
get<0>(params.mainloop.shape_K_new),
params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
params.mainloop.seqlens_rotary
};
if constexpr (AppendKV) {
bool tile_new_valid = mainloop.store_kv_new(
params.mainloop, threadIdx.x, shared_storage, seqlen_info, block_coord);
if (tile_new_valid) { __syncthreads(); }
}
bool tile_valid = mainloop.mma(
params.mainloop, tOrO, softmax, threadIdx.x, seqlen_info, block_coord,
shared_storage);
scheduler.prefetch_next_work(params.scheduler, work_tile_info);
if (tile_valid) {

epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage, tiled_mma,
threadIdx.x, block_coord);
} else {

epilogue.store_zero(params.epilogue, threadIdx.x, block_coord);
}
}

}

};

}
""",
    'flash_fwd_kernel_sm90.h': r"""



#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cutlass/arch/grid_dependency_control.h"

#include "seqlen.h"
#include "utils.h"
#include "softmax.h"
#include "tile_scheduler.hpp"

namespace flash {

using namespace cute;

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm90 {

public:


using CollectiveMainloop = CollectiveMainloop_;
using CollectiveEpilogue = CollectiveEpilogue_;
static constexpr bool Is_causal = CollectiveMainloop::Is_causal;
static constexpr bool Is_local = CollectiveMainloop::Is_local;
static_assert(CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen);
static constexpr bool Has_softcap = CollectiveMainloop::Has_softcap;
static constexpr bool Varlen = CollectiveMainloop::Varlen;
static constexpr bool Split = CollectiveMainloop::Split;
static constexpr bool Is_FP8 = CollectiveMainloop::Is_FP8;
static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
static constexpr bool AppendKV = CollectiveMainloop::AppendKV;
static constexpr bool HasQv = CollectiveMainloop::HasQv;
static constexpr bool OnlyQv = CollectiveMainloop::OnlyQv;
static constexpr bool Use_TMA_Q = CollectiveMainloop::Use_TMA_Q;
static constexpr bool Use_TMA_KV = CollectiveMainloop::Use_TMA_KV;
static constexpr bool Use_TMA_O = CollectiveEpilogue::Use_TMA_O;
static constexpr bool PackGQA = CollectiveMainloop::PackGQA;
static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
static constexpr bool SameHeadDim = CollectiveMainloop::SameHeadDim;
static constexpr bool LargeHeadDimV = CollectiveMainloop::LargeHeadDimV;
static constexpr bool Has_sparse_mask = CollectiveMainloop::Has_sparse_mask;
static_assert(CollectiveMainloop::LargeHeadDimV == CollectiveEpilogue::LargeHeadDimV);
using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;


using TiledMmaQK = typename CollectiveMainloop::TiledMmaQK;
using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
using TiledMmaPV = typename CollectiveMainloop::TiledMmaPV;
using ArchTag = typename CollectiveMainloop::ArchTag;
using ClusterShape = typename CollectiveMainloop::ClusterShape;
using MainloopArguments = typename CollectiveMainloop::Arguments;
using MainloopParams = typename CollectiveMainloop::Params;
using BarrierQ = std::conditional_t<Use_TMA_Q, cutlass::arch::ClusterTransactionBarrier, cutlass::arch::ClusterBarrier>;
using SmemLayoutSink = typename CollectiveMainloop::SmemLayoutSink;


using EpilogueArguments = typename CollectiveEpilogue::Arguments;
using EpilogueParams = typename CollectiveEpilogue::Params;

static_assert(ArchTag::kMinComputeCapability >= 90);

using TileScheduler = TileScheduler_;
using TileSchedulerArguments = typename flash::TileSchedulerArguments;
using TileSchedulerParams = typename TileScheduler::Params;

static constexpr uint32_t NumLoadWarpGroups = 1;
static constexpr uint32_t NumMmaWarpGroups = CUTE_STATIC_V(size(TiledMmaPV{})) / cutlass::NumThreadsPerWarpGroup;
static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaPV{})) + (NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup);
static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);



static constexpr uint32_t LoadRegisterRequirement = (NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 24 : 40) : 32));
static constexpr uint32_t MmaRegisterRequirement = (NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 240 : 232) : 160));








static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage)) - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)));
static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;
struct SharedStorage {
struct TensorStorage : cute::aligned_struct<128, _1> {
union {
struct {
cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
typename CollectiveMainloop::TensorStorage mainloop;
};

typename CollectiveEpilogue::TensorStorage epilogue;
};
} tensors;
struct PipelineStorage : cute::aligned_struct<16, _1> {
alignas(16) BarrierQ barrier_Q;
alignas(16) BarrierQ barrier_Qv;
alignas(16) cutlass::arch::ClusterBarrier barrier_O;
alignas(16) typename CollectiveMainloop::MainloopPipelineK::SharedStorage pipeline_k;
alignas(16) typename CollectiveMainloop::MainloopPipelineV::SharedStorage pipeline_v;
alignas(16) typename CollectiveMainloop::MainloopPipelineVt::SharedStorage pipeline_vt;
alignas(16) typename CollectiveMainloop::MainloopPipelineKVNew::SharedStorage pipeline_k_new;
alignas(16) typename CollectiveMainloop::MainloopPipelineKVNew::SharedStorage pipeline_v_new;
alignas(16) typename TileScheduler::SharedStorage smem_scheduler;
alignas(16) typename CollectiveMainloop::MainloopPipelineMask::SharedStorage pipeline_mask;
} pipelines;

};

static constexpr int SharedStorageSize = sizeof(SharedStorage);


struct Arguments {
MainloopArguments mainloop{};
EpilogueArguments epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerArguments scheduler{};
};


struct Params {
MainloopParams mainloop{};
EpilogueParams epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerParams scheduler{};
};






static
Params
to_underlying_arguments(Arguments const& args) {
CUTLASS_TRACE_HOST("to_underlying_arguments():");


int sm_count = args.hw_info.sm_count;
if (sm_count <= 0) {
CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
"  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
}

CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
return {
CollectiveMainloop::to_underlying_arguments(args.mainloop),
CollectiveEpilogue::to_underlying_arguments(args.epilogue),
hw_info,
TileScheduler::to_underlying_arguments(args.scheduler)
};
}


static dim3
get_grid_shape(Params const& params) {
return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count);
}

static dim3
get_block_shape() {
return dim3(MaxThreadsPerBlock, 1, 1);
}

CUTLASS_DEVICE
void
operator()(Params const& params, char* smem_buf) {

static constexpr int NumMmaThreads = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
static constexpr int MmaThreadOffset = NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup;
static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});

using MainloopPipelineK = typename CollectiveMainloop::MainloopPipelineK;
using MainloopPipelineV = typename CollectiveMainloop::MainloopPipelineV;
using MainloopPipelineVt = typename CollectiveMainloop::MainloopPipelineVt;
using MainloopPipelineKVNew = typename CollectiveMainloop::MainloopPipelineKVNew;
using MainloopPipelineMask = typename CollectiveMainloop::MainloopPipelineMask;
using PipelineState = typename CollectiveMainloop::PipelineState;
using PipelineParamsK = typename MainloopPipelineK::Params;
using PipelineParamsV = typename MainloopPipelineV::Params;
using PipelineParamsVt = typename MainloopPipelineVt::Params;
using PipelineParamsKVNew = typename MainloopPipelineKVNew::Params;
using PipelineParamsMask = typename MainloopPipelineMask::Params;

SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

int const lane_predicate = cute::elect_one_sync();
int const warp_idx = cutlass::canonical_warp_idx_sync();


if (warp_idx == 0 && lane_predicate) {
CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
}


int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
int warp_group_idx = cutlass::canonical_warp_group_idx();

if (warp_idx == 0 && lane_predicate) {
shared_storage.pipelines.barrier_Q.init(Use_TMA_Q ? 1 : NumProducerThreads  );
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.init(Use_TMA_Q ? 1 : NumProducerThreads  );
}
shared_storage.pipelines.barrier_O.init(size(ClusterShape{}) * (Use_TMA_O ? 1 : NumMmaThreads)  );
}


PipelineParamsK pipeline_params_k;
pipeline_params_k.role = warp_group_idx == 0
? MainloopPipelineK::ThreadCategory::Producer
: MainloopPipelineK::ThreadCategory::Consumer;
if constexpr (Use_TMA_KV) {
pipeline_params_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
pipeline_params_k.is_leader = warp_group_thread_idx == 0;
pipeline_params_k.num_consumers = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
} else {
pipeline_params_k.consumer_arv_count = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
pipeline_params_k.producer_arv_count = NumProducerThreads;
}


PipelineParamsMask pipeline_params_mask;
pipeline_params_mask.role = warp_group_idx == 0
? MainloopPipelineMask::ThreadCategory::Producer
: MainloopPipelineMask::ThreadCategory::Consumer;
if constexpr (CollectiveMainloop::Use_TMA_Mask) {
pipeline_params_mask.transaction_bytes = CollectiveMainloop::TmaTransactionBytesMask;
pipeline_params_mask.is_leader = warp_group_thread_idx == 0;
pipeline_params_mask.num_consumers = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
} else {
pipeline_params_mask.consumer_arv_count = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
pipeline_params_mask.producer_arv_count = NumProducerThreads;
}

static_assert(is_same_v<PipelineParamsK, PipelineParamsVt>);
PipelineParamsVt pipeline_params_vt = pipeline_params_k;
if constexpr (Use_TMA_KV && !SameHeadDim) {
pipeline_params_vt.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
if constexpr (LargeHeadDimV) { pipeline_params_vt.num_consumers = NumMmaThreads; }
} else {
if constexpr (LargeHeadDimV) { pipeline_params_vt.consumer_arv_count = NumMmaThreads; }
}

MainloopPipelineK pipeline_k = [&] {
if constexpr (Use_TMA_KV) {
return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k, ClusterShape{});
} else {
return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k);
}
}();
MainloopPipelineMask pipeline_mask = [&] {
if constexpr (CollectiveMainloop::Use_TMA_Mask) {
return MainloopPipelineMask(shared_storage.pipelines.pipeline_mask, pipeline_params_mask, ClusterShape{});
} else {
return MainloopPipelineMask(shared_storage.pipelines.pipeline_mask, pipeline_params_mask);
}
}();

MainloopPipelineV pipeline_v = [&] {
if constexpr (!Transpose_V) {
static_assert(is_same_v<PipelineParamsK, PipelineParamsV>);
if constexpr (Use_TMA_KV) {
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt, ClusterShape{});
} else {
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt);
}
} else {
PipelineParamsV pipeline_params_v;
pipeline_params_v.role = warp_group_idx == 0
? MainloopPipelineV::ThreadCategory::Producer
: MainloopPipelineV::ThreadCategory::Consumer;
pipeline_params_v.producer_arv_count = NumProducerThreads;
pipeline_params_v.consumer_arv_count = NumMmaThreads;
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_v);
}
}();





MainloopPipelineVt pipeline_vt = [&] {
if constexpr (Use_TMA_KV) {
pipeline_params_vt.num_consumers = NumProducerThreads;
return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt, ClusterShape{});
} else {
pipeline_params_vt.consumer_arv_count = NumProducerThreads;
return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt);
}
}();

PipelineParamsKVNew pipeline_params_kv_new;
pipeline_params_kv_new.role = warp_group_idx == 0
? MainloopPipelineKVNew::ThreadCategory::Producer
: MainloopPipelineKVNew::ThreadCategory::Consumer;
pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
pipeline_params_kv_new.is_leader = warp_group_thread_idx == 0;
pipeline_params_kv_new.num_consumers = NumMmaThreads;
auto pipeline_k_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_k_new, pipeline_params_kv_new, ClusterShape{}), nullptr);
if constexpr (!SameHeadDim) {
pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
}
auto pipeline_v_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_v_new, pipeline_params_kv_new, ClusterShape{}), nullptr);

CollectiveMainloop mainloop;
CollectiveEpilogue epilogue;


const bool has_sink = params.mainloop.ptr_sink != nullptr;
const int num_heads = get<2>(params.mainloop.shape_Q);
Tensor gSink = make_tensor(make_gmem_ptr(params.mainloop.ptr_sink), make_shape(num_heads));
Tensor sSink = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_sink.data()), SmemLayoutSink{});
if (has_sink) {
#pragma unroll
for (int i = threadIdx.x; i < num_heads; i += blockDim.x) {
sSink(i) = gSink(i);
}
}


if constexpr (size(ClusterShape{}) > 1) {
cute::cluster_arrive_relaxed();
cute::cluster_wait();
} else {
__syncthreads();
}

TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.pipelines.smem_scheduler));

if (warp_group_idx == 0) {
cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();





PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipelineK>();
PipelineState smem_pipe_write_new = cutlass::make_producer_start_state<MainloopPipelineKVNew>();
int work_idx = 0;
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
if constexpr (SingleProducerWarp) {
if (warp_idx_in_warpgroup != 0) { return; }
}
if (!SingleProducerWarp && warp_idx_in_warpgroup != 0) { scheduler.init_consumer(); }

cutlass::arch::wait_on_dependent_grids();


for (auto work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_initial_work< true>(params.scheduler) : scheduler.template get_initial_work< false>(params.scheduler);
work_tile_info.is_valid(params.scheduler);
work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_next_work< true>(params.scheduler, work_tile_info) : scheduler.template get_next_work< false>(params.scheduler, work_tile_info)) {

auto block_coord = work_tile_info.get_block_coord(params.scheduler);
SeqlenInfo_t seqlen_info{
get<2>(block_coord)  ,
get<0>(params.mainloop.shape_Q),
!params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
get<0>(params.mainloop.shape_K_new),
params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
params.mainloop.seqlens_rotary
};
if constexpr (AppendKV) {
bool tile_new_valid = mainloop.load_kv_new(
params.mainloop, pipeline_k_new, pipeline_v_new,
smem_pipe_write_new, shared_storage, seqlen_info, block_coord, work_idx);
if (tile_new_valid) {

cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV)  );

}
}
auto scheduler_prefetch = [&scheduler, &params, &work_tile_info]() {
scheduler.prefetch_next_work(params.scheduler, work_tile_info);
};

mainloop.load(params.mainloop, pipeline_k, pipeline_v, pipeline_vt, pipeline_mask, smem_pipe_write,
shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);
}
mainloop.load_tail(pipeline_k, pipeline_v, pipeline_vt, pipeline_mask, smem_pipe_write, shared_storage, work_idx);
} else {
cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();


TiledMmaPV tiled_mma_pv;

PipelineState smem_pipe_read;
PipelineState smem_pipe_read_new;



scheduler.init_consumer();
mainloop.mma_init();

int work_idx = 0;
CUTLASS_PRAGMA_NO_UNROLL
for (auto work_tile_info = scheduler.template get_initial_work< false>(params.scheduler);
work_tile_info.is_valid(params.scheduler);

) {
auto block_coord = work_tile_info.get_block_coord(params.scheduler);
int const bidb = get<2>(block_coord);
SeqlenInfo_t seqlen_info{
bidb,
get<0>(params.mainloop.shape_Q),
!params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
get<0>(params.mainloop.shape_K_new),
params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
params.mainloop.seqlens_rotary
};
if constexpr (AppendKV) {
bool tile_new_valid = mainloop.store_kv_new(
params.mainloop, pipeline_k_new, pipeline_v_new, smem_pipe_read_new,
threadIdx.x - MmaThreadOffset, shared_storage, seqlen_info, block_coord);
if (tile_new_valid) {



asm volatile ("fence.proxy.async.global;");
cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV)  );




}
}

float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
if constexpr (Is_FP8 && !Has_softcap) {
int const bidh = get<1>(block_coord);
int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
softmax_scale_log2 *= q_descale * k_descale;
}

flash::Softmax<!LargeHeadDimV ? 2 * (2 * kBlockM / NumMmaThreads) : 2,  !Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);

if (has_sink) {
int const split_idx = get<3>(block_coord);
if (!Split || (split_idx & 0x0000FFFF) == 0) {
int const bidh = get<1>(block_coord);
if (!PackGQA) {
softmax.template set_row_sink< PackGQA>(sSink, bidh);
} {
int const m_block = get<0>(block_coord);
int const qhead_per_khead = params.mainloop.qhead_per_khead_divmod.divisor;
TiledMmaQK tiled_mma_qk;
auto thread_mma_qk = tiled_mma_qk.get_thread_slice(threadIdx.x - MmaThreadOffset);
Tensor coord_S = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
Tensor tCoord_S = thread_mma_qk.partition_C(coord_S);
auto tCoord_rowcol = make_tensor(
tCoord_S.data(),
flash::convert_layout_acc_rowcol< false>(tCoord_S.layout())
);
const int row_start = m_block * kBlockM + get<0>(tCoord_rowcol(_0{}, _0{}));
const int row_step = get<0>(tCoord_rowcol(_1{}, _0{})) - get<0>(tCoord_rowcol(_0{}, _0{}));
softmax.template set_row_sink< PackGQA>(sSink, bidh, qhead_per_khead, row_start, row_step);
}
}
}


Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 1>(TileShape_MNK_PV{}));
bool tile_valid;
if constexpr (!LargeHeadDimV) {
tile_valid = mainloop.mma(
params.mainloop, pipeline_k, pipeline_v, pipeline_mask, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
} else {
if (warp_group_idx == 1) {
tile_valid = mainloop.mma(
params.mainloop, pipeline_k, pipeline_v, pipeline_mask, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
} else {
tile_valid = mainloop.mma_pv(
params.mainloop, pipeline_v, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, seqlen_info, block_coord, shared_storage);
}
}

work_tile_info = scheduler.template get_next_work< false>(params.scheduler, work_tile_info);
if constexpr (Split && Varlen) {
if (!work_tile_info.is_valid(params.scheduler)) {
cutlass::arch::launch_dependent_grids();
}
}
if (tile_valid) {

epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage, tiled_mma_pv,
threadIdx.x - MmaThreadOffset, block_coord);
} else {

epilogue.store_zero(params.epilogue, threadIdx.x - MmaThreadOffset, block_coord);
}
}
epilogue.store_tail();
}

}

};

}
""",
    'flash_fwd_launch_template.h': r"""



#pragma once

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/cluster_launch.hpp"
#include "cutlass/kernel_launch.h"

#include "static_switch.h"
#include "flash.h"
#include "tile_size.h"
#include "tile_scheduler.hpp"
#include "flash_fwd_kernel_sm90.h"
#include "flash_fwd_kernel_sm80.h"
#include "mainloop_fwd_sm90_tma_gmma_ws.hpp"
#include "mainloop_fwd_sm80.hpp"
#include "epilogue_fwd.hpp"
#include "heuristics.h"

using namespace cute;

template <int Arch, int kHeadDim, int kHeadDimV, int ClusterM, typename Element, typename ElementOut,
bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool AppendKV, bool HasQv, bool OnlyQv,
bool PackGQA, bool Split, bool V_colmajor, bool Use_one_mma_wg, bool Has_sparse_mask=false>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
static_assert(!(Is_causal && Is_local), "Causal and Local cannot be enabled at the same time");
static_assert(!(AppendKV && V_colmajor), "AppendKV and V_colmajor cannot be enabled at the same time");
static_assert(!(AppendKV && !Varlen), "AppendKV requires Varlen");
static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;
static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;
using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::Sm90, cutlass::arch::Sm80>;
using ElementSink=cutlass::bfloat16_t;


static constexpr std::tuple<int, int, bool, bool> kBlockMN_RS_IntraWGOverlap = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element)  , V_colmajor, PagedKVNonTMA, Has_softcap, Use_one_mma_wg);
static constexpr std::tuple<int, int, int, int, bool> kBlockMN_kNWarps_Stages_RS = tile_size_fwd_sm8x(Arch == 86 || Arch == 89, kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element)  , PagedKVNonTMA, Varlen && Split, Has_softcap, AppendKV);
static constexpr int kBlockM = Arch >= 90 ? std::get<0>(kBlockMN_RS_IntraWGOverlap) : std::get<0>(kBlockMN_kNWarps_Stages_RS);
static constexpr int kBlockN = Arch >= 90 ? std::get<1>(kBlockMN_RS_IntraWGOverlap) : std::get<1>(kBlockMN_kNWarps_Stages_RS);
static constexpr bool MmaPV_is_RS = std::get<2>(kBlockMN_RS_IntraWGOverlap);
static constexpr bool IntraWGOverlap = std::get<3>(kBlockMN_RS_IntraWGOverlap);
static constexpr int kNWarps = std::get<2>(kBlockMN_kNWarps_Stages_RS);
static constexpr int kStages = Arch >= 90 ? 2 : std::get<3>(kBlockMN_kNWarps_Stages_RS);
static constexpr bool Q_in_regs = Arch >= 90 ? false : std::get<4>(kBlockMN_kNWarps_Stages_RS);

using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
using CollectiveMainloop = std::conditional_t<
Arch >= 90,
flash::CollectiveMainloopFwdSm90<kStages, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm90, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, OnlyQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor, ElementSink, Has_sparse_mask>,
flash::CollectiveMainloopFwdSm80<kNWarps, kStages, Q_in_regs, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm80, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, PackGQA, Split, ElementSink>
>;
using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;

static constexpr int NumProducerThreads = Arch >= 90 ? CollectiveMainloop::NumProducerThreads : CollectiveMainloop::NumMmaThreads;
static constexpr bool LPT = Is_causal || Is_local;
static constexpr bool Sort = !Is_local;
using SchedulerPersistent = std::conditional_t<Varlen,
flash::VarlenDynamicPersistentTileScheduler<kBlockM, kBlockN, CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90  , LPT, Sort, true  >,
std::conditional_t<!Is_causal && !Is_local,
flash::StaticPersistentTileScheduler<Split>,
flash::DynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90  >
>
>;
using SchedulerSingleTile = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;




static constexpr bool UsePersistentScheduler = Arch >= 90 ? !(Split && !Varlen) : ((Is_causal && !Varlen) || (Varlen && Split));
using Scheduler = std::conditional_t<!UsePersistentScheduler, SchedulerSingleTile, SchedulerPersistent>;
using AttnKernel = std::conditional_t<
Arch >= 90,
flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>,
flash::enable_sm80_to_sm89<flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>
>;

bool const is_varlen_q = params.cu_seqlens_q;
bool const is_varlen_k = params.cu_seqlens_k;
bool const is_varlen_k_new = params.cu_seqlens_knew;
int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
int batch_q = !is_varlen_q ? params.b : 1;
int batch_k = !is_varlen_k ? (params.kv_batch_idx ? params.b_k : params.b) : 1;
typename CollectiveMainloop::StrideV v_strides =
cute::conditional_return<!V_colmajor>(
make_stride(params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0),
make_stride(_1{}, params.v_dim_stride, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0));
typename CollectiveMainloop::Arguments mainloop_args = {
static_cast<Element const*>(params.q_ptr),
{seqlen_q, params.d, params.h, batch_q},
{params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},
static_cast<Element*>(params.k_ptr),
{!params.page_table ? (!is_varlen_k ? params.seqlen_k : params.total_k) : params.page_size,
params.d, params.h_k, !params.page_table ? batch_k : params.num_pages},
{params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},
static_cast<Element*>(params.v_ptr),
params.dv,
v_strides,
static_cast<Element const*>(params.knew_ptr),
{!is_varlen_k_new ? params.seqlen_knew : params.total_knew, params.d, params.h_k, !is_varlen_k_new ? params.b : 1},
{params.knew_row_stride, _1{}, params.knew_head_stride, !is_varlen_k_new ? params.knew_batch_stride : 0},
static_cast<Element const*>(params.vnew_ptr),
{params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0},
static_cast<Element const*>(params.qv_ptr),
{params.qv_row_stride, _1{}, params.qv_head_stride, !is_varlen_q ? params.qv_batch_stride : 0},
static_cast<Element const*>(params.rotary_cos_ptr),
{params.seqlen_k, params.rotary_dim / 2},
{params.rotary_dim / 2, _1{}},
static_cast<Element const*>(params.rotary_sin_ptr),
{params.rotary_dim / 2, _1{}},
params.is_rotary_interleaved,
params.page_table,

{params.kv_batch_idx ? params.b_k : params.b, !params.page_table ? 0 : params.seqlen_k / params.page_size},
{params.page_table_batch_stride, _1{}},
params.scale_softmax,
params.q_descale_ptr, params.k_descale_ptr, params.v_descale_ptr,
{params.q_descale_batch_stride, params.q_descale_head_stride},
{params.k_descale_batch_stride, params.k_descale_head_stride},
{params.v_descale_batch_stride, params.v_descale_head_stride},
params.window_size_left, params.window_size_right, params.attention_chunk,
params.softcap,
params.num_splits,
params.kv_batch_idx,
params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k,
params.leftpad_k, params.seqlens_rotary,
static_cast<ElementSink const*>(params.sink_ptr)
};

if constexpr (Arch >= 90) {
mainloop_args.sparse_mask_fine = params.sparse_mask_fine;
mainloop_args.sparse_mask_max_k_blocks = params.sparse_mask_max_k_blocks;
mainloop_args.sparse_mask_fine_q_stride = params.sparse_mask_fine_q_stride;
mainloop_args.sparse_mask_fine_k_stride = params.sparse_mask_fine_k_stride;
mainloop_args.total_q = params.total_q;
}
typename CollectiveEpilogue::Arguments epilogue_args {
static_cast<ElementOut*>(params.o_ptr),
{seqlen_q, params.dv, params.h, batch_q, params.num_splits},
{params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0, 0},
static_cast<float*>(params.oaccum_ptr),
{params.oaccum_row_stride, _1{}, params.oaccum_head_stride, !is_varlen_q ? params.oaccum_batch_stride : 0, params.oaccum_split_stride},
static_cast<float*>(params.softmax_lse_ptr),
{_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, 0},
static_cast<float*>(params.softmax_lseaccum_ptr),
{_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, params.h * seqlen_q * batch_q},
params.h_k,
params.cu_seqlens_q, params.seqused_q
};

int qhead_per_khead = !PackGQA ? 1 : cutlass::ceil_div(params.h, params.h_k);
int num_blocks_m = cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
num_blocks_m = cutlass::round_up(num_blocks_m, size<0>(ClusterShape{}));
typename flash::TileSchedulerArguments scheduler_args {
num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
params.h / params.h_k,
params.seqlen_q,
params.seqlen_k, params.d, params.dv, sizeof(Element),
params.tile_count_semaphore, params.cu_seqlens_q, params.seqused_q,
params.num_splits_dynamic_ptr,
params.num_m_blocks_ptr,
params.varlen_batch_idx_ptr,
params.num_nheads_in_l2_ptr
};

if (Varlen && !params.skip_scheduler_metadata_computation) {
prepare_varlen_num_blocks(params, stream, PackGQA, kBlockM, kBlockN, Arch >= 90 && params.prepare_varlen_pdl  );
CHECK_CUDA_KERNEL_LAUNCH();
}

int device;
CHECK_CUDA(cudaGetDevice(&device));
typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
});

dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
dim3 block_dims = AttnKernel::get_block_shape();
int smem_size = AttnKernel::SharedStorageSize;





if constexpr (size(ClusterShape{}) > 1) {
void const* kernel = (void const*) cutlass::device_kernel<AttnKernel>;
if (smem_size >= 48 * 1024) {
CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
}
dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
cutlass::launch_kernel_on_cluster(launch_params, kernel, kernel_params);
} else {
auto kernel = cutlass::device_kernel<AttnKernel>;
if (smem_size >= 48 * 1024) {
CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
}

cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params,
Arch >= 90 && Varlen && !params.skip_scheduler_metadata_computation && params.prepare_varlen_pdl  );
}
CHECK_CUDA_KERNEL_LAUNCH();
}

template<int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream) {
static_assert(sizeof(T) == 2 || sizeof(T) == 1, "Only 16bit and 8bit are supported");
static constexpr bool Is_FP8 = cute::is_same_v<T, cutlass::float_e4m3_t> || cute::is_same_v<T, cutlass::float_e5m2_t>;
using T_out = std::conditional_t<!Is_FP8, T, cutlass::bfloat16_t>;
CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
VCOLMAJOR_SWITCH(params.v_dim_stride != 1, V_colmajor_, [&] {
static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1;
VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k, Varlen, [&] {
BOOL_SWITCH(use_one_mma_wg(params), Use_one_mma_wg_, [&] {

static constexpr bool Use_one_mma_wg = Use_one_mma_wg_ && Arch >= 90 && (kHeadDim == 128 || kHeadDim == 64) && (kHeadDimV == kHeadDim);

static constexpr int kBlockM = Arch >= 90 ? std::get<0>(tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(T)  , V_colmajor, PagedKVNonTMA, Has_softcap, Use_one_mma_wg)) : 128;
static constexpr bool Enable_cluster = Arch == 90 && (sizeof(T) == 2 ? (kHeadDim >= 128) : (kHeadDim == 192)) && !Is_causal && !Is_local && !Split && !PagedKVNonTMA && !Varlen && !Use_one_mma_wg;
BOOL_SWITCH(params.qv_ptr, HasQV_, [&] {
static constexpr bool HasQv = HasQV_ && Arch == 90 && !Is_FP8 && kHeadDim == 64 && kHeadDimV >= 256;
BOOL_SWITCH(params.only_qv, OnlyQv_, [&] {
static constexpr bool OnlyQv = OnlyQv_ && HasQv;
APPENDKV_SWITCH(params.knew_ptr, AppendKV, [&] {

CLUSTER_SWITCH(cutlass::ceil_div(params.seqlen_q * (!PackGQA ? 1 : params.h / params.h_k), kBlockM) % 2 == 0, Use_cluster, [&] {
static constexpr int ClusterM = Enable_cluster && Use_cluster ? 2 : 1;


SPARSE_MASK_SWITCH(params.use_sparse_mask && Arch >= 90 && Varlen, Has_sparse_mask, [&] {
run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV && Varlen, HasQv, OnlyQv, PackGQA, Split, V_colmajor, Use_one_mma_wg, Has_sparse_mask>(params, stream);
});
});
});
});
});
});
});
});
});
}
""",
    'fx_host.cu': r"""



#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash_fwd_launch_template.h"
#include "grouped_prepare.cuh"
#include "grouped_num_splits.cuh"


void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl) {
TORCH_CHECK(params.b <= 31);
const int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}



#ifndef FA_VCOL
#define FA_VCOL 0
#endif
torch::Tensor fx_dense_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = k.size(0), T = q.size(0), S = k.size(1);
TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && k.is_contiguous());
TORCH_CHECK(k.dim() == 4 && k.size(2) == 2 && k.size(3) == 64 && v.sizes() == k.sizes());
TORCH_CHECK(FA_VCOL ? (v.stride(1) == 1 && v.stride(3) == S) : v.is_contiguous());
Flash_fwd_params p{};
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.seqlen_k = S; p.seqlen_k_rounded = ((S + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.q_ptr = q.data_ptr(); p.k_ptr = k.data_ptr(); p.v_ptr = v.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2); p.k_batch_stride = k.stride(0);
p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2); p.v_batch_stride = v.stride(0);
p.v_dim_stride = v.stride(3);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.is_e4m3 = true; p.is_causal = true; p.pack_gqa = true; p.pagedkv_tma = false;
p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = true; p.varlen_sort_batches = true; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int *>(1);
p.num_splits = get_num_splits(p);
TORCH_CHECK(p.num_splits == 1, "fx dense: only the no-split instantiation is built");
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, false, false, false, false, true, false, bool(FA_VCOL), false, false>(p, stream);
return out;
}


int64_t fx_nsplit(int64_t B, int64_t T, int64_t S, int64_t max_seqlen_q) {
Flash_fwd_params p{};
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = (int)B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = (int)T; p.seqlen_k = (int)S;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.cu_seqlens_q = reinterpret_cast<int*>(1); p.seqused_k = reinterpret_cast<int*>(1);
p.is_e4m3 = true; p.is_causal = true; p.is_local = false; p.pack_gqa = true; p.pagedkv_tma = false; p.page_table = nullptr;
p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0;
return get_num_splits(p);
}
""",
    'grouped_num_splits.cuh': r"""/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

inline int get_num_splits(Flash_fwd_params const& params) {
    #ifdef FLASHATTENTION_DISABLE_SPLIT
    return 1;
    #else
    // Always enable PackGQA for Split
    // params.page_table must already be set
    // This needs to match the kernel configs
    bool varlen = params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k;
    auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, false /*v_colmajor*/, params.page_table && !params.pagedkv_tma, params.softcap > 0.f, use_one_mma_wg(params));
    // Strictly speaking we need to pass in (varlen && params.num_splits > 1) but num_splits
    // has not been set here. It's OK though because we might just underestimate kBlockN a bit
    auto kBlockMN_kernel_args_sm8x = tile_size_fwd_sm8x(params.arch == 86 || params.arch == 89, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, params.page_table, varlen, params.softcap > 0.f, params.knew_ptr);
    int const kBlockM = params.arch >= 90 ? std::get<0>(kBlockMN_kernel_args_sm90) : std::get<0>(kBlockMN_kernel_args_sm8x);
    int const kBlockN = params.arch >= 90 ? std::get<1>(kBlockMN_kernel_args_sm90) : std::get<1>(kBlockMN_kernel_args_sm8x);
    int seqlen_q_packgqa = params.seqlen_q * (params.h / params.h_k);
    // If is_local, we're not going to load all of seqlen_k
    int const seqlen_k_loaded = !params.is_local
        ? params.seqlen_k
        : std::max(0, std::min(params.seqlen_k, params.window_size_right + params.window_size_left + 1 + kBlockM));
    int const num_n_blocks = (seqlen_k_loaded + kBlockN - 1) / kBlockN;
    int const num_m_blocks = (seqlen_q_packgqa + kBlockM - 1) / kBlockM;
    int const size_one_kv_head = params.seqlen_k * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2);
    // Use total_q so varlen with many short segments doesn't underestimate total_mblocks and over-split.
    // Non-varlen path keeps the original B * H * num_m_blocks formula (byte-identical),
    // since b * ceil(s / kBlockM) is the real per-batch padded tile count.
    int total_mblocks;
    if (varlen) {
        int const packgqa_factor = params.h / params.h_k;
        int const effective_total_q = params.total_q > 0 ? params.total_q : params.b * params.seqlen_q;
        int const total_m_blocks_real = (effective_total_q * packgqa_factor + kBlockM - 1) / kBlockM;
        total_mblocks = total_m_blocks_real * params.h_k;
    } else {
        total_mblocks = params.b * params.h_k * num_m_blocks;
    }
    return num_splits_heuristic(total_mblocks, params.num_sm, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    #endif
}

""",
    'grouped_prepare.cuh': r"""



#include <cub/cub.cuh>
#include "cutlass/fast_math.h"
#include "cutlass/barrier.h"
#include "cutlass/arch/barrier.h"

#include "cutlass/arch/grid_dependency_control.h"

#include "flash.h"

#include "static_switch.h"

namespace flash {


template <typename T>
struct PrepareSortOp
{
__device__ __forceinline__ bool operator()(T const & lhs, T const & rhs)
{
return lhs > rhs;
}
};

template <>
struct PrepareSortOp<int2> {
__device__ __forceinline__ bool operator()(int2 const & lhs, int2 const & rhs) const {
return lhs.x > rhs.x;
}
};

template <>
struct PrepareSortOp<int4> {
__device__ __forceinline__ bool operator()(int4 const & lhs, int4 const & rhs) const {
return lhs.x > rhs.x;
}
};

template <int NumWarps, bool Sort>
__global__ void prepare_varlen_num_blocks_kernel(
int seqlen_q_static, int seqlen_k_static, int seqlen_k_new_static,
int const* const cu_seqlens_q, int const* const cu_seqlens_k, int const* const cu_seqlens_k_new,
int const* const seqused_q, int const* const seqused_k, int const* const leftpad_k_ptr,
int num_batch, int num_head, int qhead_per_khead, int num_sm, int num_splits_static,
cutlass::FastDivmod blockm_divmod, cutlass::FastDivmod blockn_divmod,
int* const tile_count_semaphore,
int* const num_m_blocks_ptr,
int* const num_splits_dynamic_ptr,
int* const varlen_batch_idx_ptr,

int* const num_nheads_in_l2_ptr,
bool enable_pdl,
bool is_causal,
bool packgqa,
int max_kvblocks_in_l2) {

static constexpr int kNumBatchPerWarp = cutlass::NumThreadsPerWarp - 1;
static constexpr int kSmemSize = 1;
static constexpr int BLOCK_DIM_X = NumWarps * 32;
static constexpr int ITEMS_PER_THREAD = 1;
static_assert(BLOCK_DIM_X * ITEMS_PER_THREAD == NumWarps * 32);
using BlockMergeSort = cub::BlockMergeSort<int4, BLOCK_DIM_X, ITEMS_PER_THREAD>;

__shared__ int total_blocks_smem[kSmemSize];


__shared__ typename BlockMergeSort::TempStorage temp_storage;

if (enable_pdl) { cutlass::arch::launch_dependent_grids(); }

if (threadIdx.x < kSmemSize) { total_blocks_smem[threadIdx.x] = 0; }
__syncthreads();

if (threadIdx.x == 0 && tile_count_semaphore) { *tile_count_semaphore = 0; }

int lane = threadIdx.x % cutlass::NumThreadsPerWarp;

auto get_num_m_blocks = [&](int batch_idx) {
int seqlen;
if (seqused_q) {
seqlen = batch_idx < num_batch ? seqused_q[batch_idx] : 0;
} else if (cu_seqlens_q) {
int cur_cu_seqlen = batch_idx <= num_batch ? cu_seqlens_q[batch_idx] : 0;
int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
seqlen = next_cu_seqlen - cur_cu_seqlen;
} else {
seqlen = seqlen_q_static;
}
if(packgqa) { seqlen *= qhead_per_khead; }
return batch_idx < num_batch && lane < kNumBatchPerWarp
? blockm_divmod.div(seqlen + blockm_divmod.divisor - 1) : 0;
};

auto get_num_n_blocks = [&](int batch_idx) {
int leftpad_k = batch_idx < num_batch && leftpad_k_ptr != nullptr ? leftpad_k_ptr[batch_idx] : 0;
int seqlen;
if (seqused_k) {
seqlen = batch_idx < num_batch ? seqused_k[batch_idx] : 0;
} else if (cu_seqlens_k) {
int cur_cu_seqlen = batch_idx <= num_batch ? cu_seqlens_k[batch_idx] : 0;
int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
seqlen = next_cu_seqlen - cur_cu_seqlen;
} else {
seqlen = seqlen_k_static;
}
int seqlen_new;
if (cu_seqlens_k_new) {
int cur_cu_seqlen_new = batch_idx <= num_batch ? cu_seqlens_k_new[batch_idx] : 0;
int next_cu_seqlen_new = __shfl_down_sync(0xffffffff, cur_cu_seqlen_new, 1);
seqlen_new = next_cu_seqlen_new - cur_cu_seqlen_new;
} else {
seqlen_new = seqlen_k_new_static;
}

seqlen = seqlen - leftpad_k + seqlen_new;
return batch_idx < num_batch && lane < kNumBatchPerWarp
? blockn_divmod.div(seqlen + blockn_divmod.divisor - 1) : 0;
};

int warp_idx = threadIdx.x / cutlass::NumThreadsPerWarp;
int batch_cta_idx_offset = int(blockIdx.x) * 992;
int bidb_start = batch_cta_idx_offset + kNumBatchPerWarp * warp_idx;
int batch_idx = lane + bidb_start;
int num_m_blocks = get_num_m_blocks(batch_idx);
int num_n_blocks = get_num_n_blocks(batch_idx);

auto get_nheads_in_l2 = [&](int n_blocks) {
int nheads_in_l2 = n_blocks * 16 <= max_kvblocks_in_l2 ? 16
: n_blocks * 8 <= max_kvblocks_in_l2 ? 8
: n_blocks * 4 <= max_kvblocks_in_l2 ? 4
: n_blocks * 2 <= max_kvblocks_in_l2 ? 2
: 1;
if(!packgqa) { nheads_in_l2 *= qhead_per_khead; }
return min(nheads_in_l2, num_head);
};

int num_splits_dynamic;
if (int(gridDim.x) > 1 || num_splits_static == 1) {


num_splits_dynamic = 1;
} else {
int total_blocks = num_m_blocks * num_n_blocks;

#pragma unroll
for (int i = cutlass::NumThreadsPerWarp / 2; i >= 1; i /= 2) {
total_blocks += __shfl_down_sync(0xffffffff, total_blocks, i);
}
if (lane == 0) { atomicAdd(total_blocks_smem, total_blocks); }
__syncthreads();
total_blocks = total_blocks_smem[0];

int blocks_per_sm = static_cast<int>(ceilf(float(total_blocks) * 1.1f * float(num_head) / float(num_sm)));

num_splits_dynamic = std::max(std::min((num_n_blocks + blocks_per_sm - 1) / blocks_per_sm, num_splits_static), 1);

num_n_blocks = cutlass::ceil_div(num_n_blocks, num_splits_dynamic);
}

if constexpr (Sort) {
if(lane == kNumBatchPerWarp || batch_idx >= num_batch) {
num_n_blocks = INT_MIN;
} else if (is_causal) {

num_n_blocks = num_n_blocks * blockn_divmod.divisor - num_m_blocks * blockm_divmod.divisor;
}
int4 batch_coords[ITEMS_PER_THREAD];
batch_coords[0] = make_int4(num_n_blocks, num_m_blocks, num_splits_dynamic, batch_idx);







BlockMergeSort(temp_storage).Sort(batch_coords, PrepareSortOp<int4>());






if (is_causal) {

batch_coords[0].x = blockn_divmod.div(batch_coords[0].x + batch_coords[0].y * blockm_divmod.divisor);
}







batch_idx = batch_cta_idx_offset + threadIdx.x;
if (batch_idx < num_batch && threadIdx.x < 992) {

if(num_nheads_in_l2_ptr) { num_nheads_in_l2_ptr[batch_idx] = get_nheads_in_l2(max(batch_coords[0].x, 1)); }
num_m_blocks_ptr[batch_idx] = batch_coords[0].y;
num_splits_dynamic_ptr[batch_idx] = batch_coords[0].z;
varlen_batch_idx_ptr[batch_idx] = batch_coords[0].w;
}
} else {
if (batch_idx < num_batch && lane < kNumBatchPerWarp) {

if(num_nheads_in_l2_ptr) { num_nheads_in_l2_ptr[batch_idx] = get_nheads_in_l2(max(num_n_blocks, 1)); }
num_splits_dynamic_ptr[batch_idx] = num_splits_dynamic;
num_m_blocks_ptr[batch_idx] = num_m_blocks;

}
}

asm volatile("griddepcontrol.wait;" ::: "memory");
}

}

""",
    'heuristics.h': r"""



#pragma once

#include <vector>
#include "flash.h"

inline bool use_one_mma_wg(Flash_fwd_params const& params) {


return params.arch >= 90 && (params.d == 128 || params.d == 64) &&
params.seqlen_q * (params.h / params.h_k) <= 64;
};

inline bool should_pack_gqa(bool varlen_q, int seqlen_q, int qhead_per_khead, int blockM) {

if (varlen_q) return true;

auto round_up = [](int a, int b) { return (a + b - 1) / b * b; };
float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM));
float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM));
return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency;
};







inline int num_splits_heuristic(int total_mblocks, int num_SMs, int num_n_blocks, int num_m_blocks, int size_one_kv_head, bool is_causal_or_local, int max_splits) {



if (total_mblocks >= 0.8f * num_SMs) {
int const size_l2 = 50 * 1024 * 1024;


if (size_one_kv_head > size_l2 && num_m_blocks >= num_SMs * 2 && !is_causal_or_local) {
return std::min((size_one_kv_head + size_l2 - 1) / size_l2, max_splits);
} else {
return 1;
}
}

if (num_n_blocks <= 4) { return 1; }
max_splits = std::min({max_splits, num_SMs, num_n_blocks});
float max_efficiency = 0.f;
std::vector<float> efficiency;
efficiency.reserve(max_splits);
for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
float n_waves = float(total_mblocks * num_splits) / num_SMs;
float eff = n_waves / ceil(n_waves);

if (eff > max_efficiency) { max_efficiency = eff; }
efficiency.push_back(eff);
}
for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
if (efficiency[num_splits - 1] >= 0.85 * max_efficiency) {

return num_splits;
}
}
return 1;
}
""",
    'mainloop_fwd_sm80.hpp': r"""



#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>

#include "cute/tensor.hpp"

#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"

namespace flash {

using namespace cute;

template <int kNWarps, int Stages, bool Q_in_regs, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKV_, bool AppendKV_,
bool PackGQA_, bool Split_, class ElementSink_>
struct CollectiveMainloopFwdSm80 {

static constexpr int kStages = Stages;
static_assert(kStages > 0, "kStages must be greater than 0");
using TileShape_MNK = TileShape_MNK_;
using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
using Element = Element_;
using ElementAccum = ElementAccum_;
using ElementSink = ElementSink_;
using ArchTag = ArchTag_;
static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
static constexpr bool Is_causal = Is_causal_;
static constexpr bool Is_local = Is_local_;
static constexpr bool Has_softcap = Has_softcap_;
static constexpr bool Varlen = Varlen_;
static constexpr bool PagedKV = PagedKV_;
static constexpr bool AppendKV = AppendKV_;
static constexpr bool PackGQA = PackGQA_;
static constexpr bool Split = Split_;
static constexpr bool Transpose_V = Is_FP8;

static_assert(ArchTag::kMinComputeCapability >= 80);

static constexpr bool Has_cp_async = ArchTag::kMinComputeCapability >= 80;

static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});

using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;

using MMA_Atom_Arch = std::conditional_t<
ArchTag::kMinComputeCapability >= 80,
std::conditional_t<
std::is_same_v<Element, cutlass::half_t>,
MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>,
MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>
>,
MMA_Atom<SM75_16x8x8_F32F16F16F32_TN>
>;
using TiledMma = TiledMMA<
MMA_Atom_Arch,
Layout<Shape<Int<kNWarps>,_1,_1>>,
Tile<Int<16 * kNWarps>, _16, _16>>;

static constexpr int NumMmaThreads = size(TiledMma{});
static constexpr int NumProducerThreads = NumMmaThreads;

static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");


static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);

static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
using SmemLayoutAtomQKV = decltype(
composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
Layout<Shape<_8, Int<kBlockKGmem>>,
Stride<Int<kBlockKGmem>, _1>>{}));
using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQKV{}, select<0, 2>(TileShape_MNK{})));

using SmemLayoutK = decltype(tile_to_shape(
SmemLayoutAtomQKV{},
make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));

using SmemLayoutV = decltype(tile_to_shape(
SmemLayoutAtomQKV{},
make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
using SmemLayoutVt = decltype(
composition(SmemLayoutV{},
make_ordered_layout(make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{}), Int<kStages>{}),
Step<_2, _1, _3>{})));

using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
using SmemCopyAtomTransposed = Copy_Atom<SM75_U16x8_LDSM_T, Element>;



using GmemCopyAtom = Copy_Atom<std::conditional_t<
Has_cp_async,
SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>,
AutoVectorizingCopyWithAssumedAlignment<128>
>, Element>;

static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using GmemTiledCopyQKV = decltype(
make_tiled_copy(GmemCopyAtom{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0);




static constexpr int kBytePerHalfRow = kHeadDim / 2 * sizeof(Element);
static constexpr int kBlockKGmemAppend = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRowAppend = kBlockKGmemAppend / kGmemElemsPerLoad;
static_assert(NumMmaThreads % kGmemThreadsPerRowAppend == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRowAppend");


static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRowAppend == 0, "kGmemThreadsPerRowAppend must divide NumThreadsPerWarp");
using GmemLayoutAtomAppend = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRowAppend>, Int<kGmemThreadsPerRowAppend>>,
Stride<Int<kGmemThreadsPerRowAppend>, _1>>;

static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtomAppend{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRowAppend");
using GmemTiledCopyAppendKV = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtomAppend{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
using StrideV = StrideQK;

using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
using ShapePageTable = cute::Shape<int32_t, int32_t>;
using StridePageTable = cute::Stride<int64_t, _1>;
using ShapeRotary = cute::Shape<int32_t, int32_t>;
using StrideRotary = cute::Stride<int64_t, _1>;
using StrideDescale = cute::Stride<int64_t, int64_t>;

static constexpr bool Share_QV_Smem = Q_in_regs;

struct TensorStorageSharedQV : cute::aligned_struct<128> {
union {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
};
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
};

struct TensorStorageSeparateQV : cute::aligned_struct<128> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
};

using TensorStorage = std::conditional_t<Share_QV_Smem, TensorStorageSharedQV, TensorStorageSeparateQV>;


struct Arguments {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_Qv;
StrideQK const stride_Qv;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
float const softmax_scale;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
float const softcap_val;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const* const seqlens_rotary = nullptr;
ElementSink const* const ptr_sink = nullptr;
};


struct Params {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
ShapeQPacked const shape_Q_packed;
StrideQPacked const stride_Q_packed;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
cutlass::FastDivmod page_size_divmod;
cutlass::FastDivmod qhead_per_khead_divmod;
float const softmax_scale_log2;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
float const softcap_val;
int const window_size_left, window_size_right;
cutlass::FastDivmod attention_chunk_divmod;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const* const seqlens_rotary = nullptr;
ElementSink const* const ptr_sink = nullptr;
};

static Params
to_underlying_arguments(Arguments const& args) {

int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
args.shape_Q,
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
);
auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
args.stride_Q,
make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
);
if (get<1>(args.shape_rotary) > 0) {
assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
}
assert(args.num_splits >= 1);

cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
attention_chunk_divmod.divisor = args.attention_chunk;





return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
cutlass::FastDivmod(int(get<0>(args.shape_K))),
cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
!Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
args.ptr_q_descale, args.ptr_k_descale, args.ptr_v_descale,
args.stride_q_descale, args.stride_k_descale, args.stride_v_descale,
!Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
args.window_size_left, args.window_size_right, attention_chunk_divmod,
!Split ? 1 : args.num_splits,
args.kv_batch_idx,
args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary, args.ptr_sink};
}

template <typename SharedStorage, typename FrgTensorO, typename Softmax>
CUTLASS_DEVICE bool
mma(Params const& params,
FrgTensorO& tOrO,
Softmax& softmax,
int const thread_idx,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
SharedStorage& shared_storage
) {
static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});


int const m_block = get<0>(block_coord);
int const bidh = get<1>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
auto n_block_min_max = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
int const n_block_min = get<0>(n_block_min_max);
int const n_block_max = get<1>(n_block_min_max);

if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) { return false; }
}

Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});
Tensor sVt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});

bool const is_varlen_q = Varlen && params.cu_seqlens_q;
bool const is_varlen_k = Varlen && params.cu_seqlens_k;

int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor gQ = local_tile(mQ, select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K + seqlen_info.offset_k * get<0>(params.stride_K)), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
Tensor gK = local_tile(mK, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), params.shape_K, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
Tensor gV = local_tile(mV, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));

GmemTiledCopyQKV gmem_tiled_copy_QKV;
auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(thread_idx);
auto gmem_thr0_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(_0{});

Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

TiledMma tiled_mma;
auto thr_mma = tiled_mma.get_slice(thread_idx);


Tensor tSrQ = thr_mma.partition_fragment_A(sQ);


auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtom{}, tiled_mma);
auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtom{}, tiled_mma);
auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(thread_idx);
auto smem_tiled_copy_V = make_tiled_copy_B(SmemCopyAtomTransposed{}, tiled_mma);
auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(thread_idx);
Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
Tensor tSsK = smem_thr_copy_K.partition_S(sK);
Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);


Tensor cKV = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
Tensor t0KVcKV = gmem_thr0_copy_QKV.partition_S(cKV);
Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));
#pragma unroll
for (int k = 0; k < size(tKVpKV); ++k) { tKVpKV(k) = get<1>(tKVcKV(_0{}, _0{}, k)) < get<1>(params.shape_K); }

int const seqlen_q = seqlen_info.seqlen_q;
int const seqlen_k = seqlen_info.seqlen_k;
int n_block = n_block_max - 1;







if constexpr (Share_QV_Smem) { __syncthreads(); }
if constexpr (!PackGQA) {
Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
Tensor cQ = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
Tensor tQcQ = gmem_thr_copy_QKV.partition_S(cQ);
Tensor t0QcQ = gmem_thr0_copy_QKV.partition_S(cQ);
Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
#pragma unroll
for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < get<1>(params.shape_Q); }



flash::copy< false,  false,  false,  true>(
gmem_tiled_copy_QKV, tQgQ, tQsQ, t0QcQ, tQpQ, seqlen_info.seqlen_q - m_block * kBlockM - get<0>(tQcQ(_0{}, _0{}, _0{}))
);
} else {
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumMmaThreads, Element>;
PackGQAt::load_Q(mQ, sQ, params.qhead_per_khead_divmod, thread_idx, seqlen_q, m_block);
}
cute::cp_async_fence();

using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod,
params.page_size_divmod  ,
bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k, seqlen_info.leftpad_k,
0
);

auto load_K = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
if constexpr (!PagedKV) {

static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_write);


int const seqlenk_row_limit = -int(get<0>(tKVcKV(_0{}, _0{}, _0{}))) + (EvenN
? seqlen_info.seqlen_k - n_block * kBlockN
: (!Seqlenk_mask ? kBlockN : std::min(seqlen_info.seqlen_k - n_block * kBlockN, kBlockN)));

flash::copy< !Seqlenk_mask && EvenN,  false,  false,  true>(
gmem_tiled_copy_QKV, tKgK(_, _, _, n_block), tKsK_cur, t0KVcKV, tKVpKV, seqlenk_row_limit);
} else {
paged_kv_manager.template load_page_table<Seqlenk_mask>(n_block);
paged_kv_manager.template load_K<Seqlenk_mask>(n_block, sK(_, _, smem_pipe_write));
}
};

auto load_V = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
if constexpr (!PagedKV) {

static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_write);


Tensor tVgV_cur = tVgV(_, _, _, n_block);
int const seqlenk_row_limit = seqlen_info.seqlen_k - n_block * kBlockN - get<0>(tKVcKV(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tVsV); ++m) {

if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tKVcKV(_0{}, m, _0{})) < kBlockN) {
bool const predicate_n = !Seqlenk_mask || get<0>(t0KVcKV(_0{}, m, _0{})) < seqlenk_row_limit;
#pragma unroll
for (int k = 0; k < size<2>(tVsV); ++k) {
cute::copy(gmem_tiled_copy_QKV.with(tKVpKV(k) && predicate_n), tVgV_cur(_, m, k), tVsV_cur(_, m, k));
}
}
}
} else {
paged_kv_manager.template load_V<Seqlenk_mask>(n_block, sV(_, _, smem_pipe_write));
}
};

auto preprocess_Q = [&] {
if constexpr (!AppendKV) {
flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
} else {
if (get<1>(params.shape_rotary) > 0) {
using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreads, Element, !(Is_causal || Is_local)  >;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_q,
seqlen_info.seqlen_rotary);
int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<true  >(m_block),
rotary.template load_cos_sin_packgqa<true  >(m_block, params.qhead_per_khead_divmod)
);
flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
__syncthreads();
rotary.apply_Q_interleaved(sQ, tRrCos, tRrSin, m_block, qhead_per_khead);
} else {
auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<false  >(m_block),
rotary.template load_cos_sin_packgqa<false  >(m_block, params.qhead_per_khead_divmod)
);
flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
__syncthreads();
rotary.apply_Q_contiguous(sQ, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
}
} else {
flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
}
}

if constexpr (Q_in_regs) {
__syncthreads();
Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
Tensor tSsQ_copy_view = smem_thr_copy_Q.partition_S(sQ);
cute::copy(smem_tiled_copy_Q, tSsQ_copy_view, tSrQ_copy_view);
}
};





if constexpr (Share_QV_Smem) {
load_K(n_block, 0, cute::true_type{}  );
cute::cp_async_fence();
preprocess_Q();
__syncthreads();
}


if constexpr (!Share_QV_Smem) { __syncthreads(); }

for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
if constexpr (!Share_QV_Smem || !Is_first_stage) {
if (Is_first_stage || n_block - stage >= n_block_min) {
load_K(n_block - stage, stage, cute::bool_constant<Is_first_stage>{}  );
}


cute::cp_async_fence();
}
if constexpr (!Is_last_stage) {
if (Is_first_stage || n_block - stage >= n_block_min) {
load_V(n_block - stage, stage, cute::bool_constant<Is_first_stage>{}  );
}
cute::cp_async_fence();
}
});

if constexpr (!Share_QV_Smem) { preprocess_Q(); }

flash::Mask<kBlockM, kBlockN, PackGQA, TiledMma> mask(
thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0  ,
params.attention_chunk_divmod, params.qhead_per_khead_divmod
);

float softcap_val = params.softcap_val;
if constexpr (Has_softcap && Is_FP8) {
float const q_descale = params.ptr_q_descale == nullptr ? 1.0f : params.ptr_q_descale[bidb * get<0>(params.stride_q_descale) + bidh_kv * get<1>(params.stride_q_descale)];
float const k_descale = params.ptr_k_descale == nullptr ? 1.0f : params.ptr_k_descale[bidb * get<0>(params.stride_k_descale) + bidh_kv * get<1>(params.stride_k_descale)];
softcap_val *= q_descale * k_descale;
}


auto scoremod_premask_fn = [&](auto& tSrS) {
if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
};

int smem_pipe_read = 0, smem_pipe_write = kStages - 1;

auto load_K_next = [&] {
if (n_block - kStages >= n_block_min) {
load_K(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{}  );
}
cute::cp_async_fence();
};

auto sync = [&] {
flash::cp_async_wait<kStages * 2 - 2>();
__syncthreads();
};

clear(tOrO);

auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
static constexpr bool Check_inf = decltype(check_inf_type)::value;
Tensor tSrS = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
clear(tSrS);
sync();
auto load_V_next = [&] {
if (n_block - kStages + 1 >= n_block_min) {
load_V(n_block - kStages + 1, kStages > 1 ? smem_pipe_write : 0, cute::bool_constant<Is_first_iter && kStages == 1>{}  );
}
cute::cp_async_fence();
};
Tensor tSrQ_cur = cute::conditional_return<Q_in_regs>(tSrQ, thr_mma.partition_fragment_A(sQ));
Tensor tSrK = thr_mma.partition_fragment_B(sK(_, _, _0{}));
flash::gemm_sm80<Q_in_regs>(
tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, load_V_next
);
smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
scoremod_premask_fn(tSrS);

if constexpr (kStages == 1) { sync(); load_K_next(); }
mask_fn(tSrS, n_block);
Tensor scores_scale = softmax.template max_get_scale< Is_first_iter, Check_inf>(tSrS);
softmax.template online_softmax< Is_first_iter, Check_inf>(tSrS);
if constexpr (Is_FP8) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (kStages > 1) { sync(); }
Tensor tOrV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
flash::gemm_rs_sm80(tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
if constexpr (kStages > 1) { load_K_next(); }
smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
};

auto first_iter_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<true  , Is_causal, Is_local>(tSrS, m_block, n_block); };
fwd_step(n_block, first_iter_mask_fn, cute::true_type{}  , cute::true_type{}  );
--n_block;
if constexpr (Is_causal || Is_local) {
auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , Is_causal, Is_local>(tSrS, m_block, n_block); };
int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_right,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
#pragma unroll 1
for (; n_block >= n_block_min_causal_local_mask; --n_block) {
fwd_step(n_block, mask_fn, cute::false_type{}  , cute::true_type{}  );
}
}
int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_left,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
auto no_mask_fn = [](auto& tSrS, int n_block) { };
#pragma unroll 1
for (; n_block >= n_block_min_before_local_mask; --n_block) {
fwd_step(n_block, no_mask_fn, cute::false_type{}  , cute::false_type{}  );
}

if constexpr (Is_local) {
auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , false  , Is_local>(tSrS, m_block, n_block); };
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, local_mask_fn, cute::false_type{}  , cute::bool_constant<Is_local>{}  );
}
}
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
Tensor scores_scale = softmax.finalize(v_descale);
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8) { flash::permute_output_fp8(tOrO); }
return true;
}

template <typename SharedStorage>
CUTLASS_DEVICE bool
store_kv_new(Params const& params,
int const thread_idx,
SharedStorage &shared_storage,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
) {
auto [m_block, bidh, bidb, split_idx] = block_coord;
auto n_block_new_min_max = BlockMN_t::get_n_block_k_new_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
int const n_block_new_min = get<0>(n_block_new_min_max);
int const n_block_new_max = get<1>(n_block_new_min_max);
if (n_block_new_max <= n_block_new_min) { return false; }

Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});

int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
Tensor mKnew = make_tensor(make_gmem_ptr(params.ptr_K_new), params.shape_K_new, params.stride_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
Tensor mVnew = make_tensor(make_gmem_ptr(params.ptr_V_new), params.shape_K_new, params.stride_V_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);

bool const is_varlen_k = Varlen && params.cu_seqlens_k;
Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), params.shape_K, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);

Tensor gKnew = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gVnew = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mVnew), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));

static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});
int const seqlen_k_new = seqlen_info.seqlen_k_new;
using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_k_new,
seqlen_info.seqlen_rotary);

using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true  , 2  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod,
params.page_size_divmod  ,
bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k,

0
);

static_assert(std::is_same_v<GmemLayoutAtomAppend, typename Rotary_t::LayoutAtom>);
static_assert(!PagedKV || std::is_same_v<GmemLayoutAtomAppend, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
GmemTiledCopyQKV gmem_tiled_copy_kv_g2s;
auto gmem_thr_copy_kv_g2s = gmem_tiled_copy_kv_g2s.get_thread_slice(thread_idx);
auto gmem_thr0_copy_kv_g2s = gmem_tiled_copy_kv_g2s.get_thread_slice(_0{});
GmemTiledCopyAppendKV gmem_tiled_copy_kv_s2g;
auto gmem_thr_copy_kv_s2g = gmem_tiled_copy_kv_s2g.get_thread_slice(thread_idx);
auto gmem_thr0_copy_kv_s2g = gmem_tiled_copy_kv_s2g.get_thread_slice(_0{});
Tensor tKgKnew = gmem_thr_copy_kv_g2s.partition_S(gKnew);
Tensor tKsKg2s = gmem_thr_copy_kv_g2s.partition_S(sK);
Tensor tKsKs2g = gmem_thr_copy_kv_s2g.partition_S(sK);
Tensor tKgK = gmem_thr_copy_kv_s2g.partition_D(gK);
Tensor tVgVnew = gmem_thr_copy_kv_g2s.partition_S(gVnew);
Tensor tVsVg2s = gmem_thr_copy_kv_g2s.partition_S(sV);
Tensor tVsVs2g = gmem_thr_copy_kv_s2g.partition_S(sV);
Tensor tVgV = gmem_thr_copy_kv_s2g.partition_D(gV);
Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
Tensor tKcKg2s = gmem_thr_copy_kv_g2s.partition_D(cK);
Tensor t0KcKg2s = gmem_thr0_copy_kv_g2s.partition_D(cK);
Tensor tKpKg2s = make_tensor<bool>(make_shape(size<2>(tKsKg2s)));
Tensor tKcKs2g = gmem_thr_copy_kv_s2g.partition_D(cK);
Tensor t0KcKs2g = gmem_thr0_copy_kv_s2g.partition_D(cK);
Tensor tKpKs2g = make_tensor<bool>(make_shape(size<2>(tKsKs2g)));
#pragma unroll
for (int k = 0; k < size(tKpKg2s); ++k) { tKpKg2s(k) = get<1>(tKcKg2s(_0{}, _0{}, k)) < get<1>(params.shape_K); }
#pragma unroll
for (int k = 0; k < size(tKpKs2g); ++k) { tKpKs2g(k) = get<1>(tKcKs2g(_0{}, _0{}, k)) < get<1>(params.shape_K); }

auto load_K_new = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
Tensor tKsK_cur = tKsKg2s(_, _, _, smem_pipe_write);
int const seqlenk_row_limit = -int(get<0>(tKcKg2s(_0{}, _0{}, _0{}))) + (EvenN
? seqlen_k_new - n_block * kBlockN
: (!Seqlenk_mask ? kBlockN : std::min(seqlen_k_new - n_block * kBlockN, kBlockN)));

flash::copy< !Seqlenk_mask && EvenN,  false,  false,  true>(
gmem_tiled_copy_kv_g2s, tKgKnew(_, _, _, n_block), tKsK_cur, t0KcKg2s, tKpKg2s, seqlenk_row_limit);
};

auto load_V_new = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
Tensor tVsV_cur = tVsVg2s(_, _, _, smem_pipe_write);
int const seqlenk_row_limit = -int(get<0>(tKcKg2s(_0{}, _0{}, _0{}))) + (EvenN
? seqlen_k_new - n_block * kBlockN
: (!Seqlenk_mask ? kBlockN : std::min(seqlen_k_new - n_block * kBlockN, kBlockN)));

flash::copy< !Seqlenk_mask && EvenN,  false,  false,  true>(
gmem_tiled_copy_kv_g2s, tVgVnew(_, _, _, n_block), tVsV_cur, t0KcKg2s, tKpKg2s, seqlenk_row_limit);
};

auto store_K = [&] (int const n_block, int const smem_pipe_read) {
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
if (get<1>(params.shape_rotary) <= 0) {
Tensor tKsK_cur = tKsKs2g(_, _, _, smem_pipe_read);
if constexpr (!PagedKV) {
Tensor tKgK_cur = tKgK(_, _, _, n_block);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv_s2g, tKsK_cur, tKgK_cur, tKcKs2g, tKpKs2g, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
);
} else {
paged_kv_manager.store_K(n_block, tKsK_cur);
}
} else {
Tensor gK_cur = gK(_, _, n_block);
auto tPrKPtr = cute::conditional_return<PagedKV>(paged_kv_manager.compute_K_ptr(), nullptr);
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true  >(n_block);
rotary.template apply_K_interleaved<PagedKV>(sK(_, _, smem_pipe_read), gK_cur, tKpKs2g, tRrCos, tRrSin, tPrKPtr, n_block);
} else {
auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false  >(n_block);
rotary.template apply_K_contiguous<PagedKV>(sK(_, _, smem_pipe_read), gK_cur, tKpKs2g, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
}
}
};

auto store_V = [&] (int const n_block, int const smem_pipe_read) {
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
Tensor tVsV_cur = tVsVs2g(_, _, _, smem_pipe_read);
if constexpr (!PagedKV) {
Tensor tVgV_cur = tVgV(_, _, _, n_block);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv_s2g, tVsV_cur, tVgV_cur, tKcKs2g, tKpKs2g, n_limit);
} else {
paged_kv_manager.store_V(n_block, tVsV_cur);
}
};

int n_block = n_block_new_max - 1;

for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
if (Is_first_stage || n_block - stage >= n_block_new_min) {
load_K_new(n_block - stage, stage, cute::bool_constant<Is_first_stage>{}  );
}
cute::cp_async_fence();

if constexpr (Is_first_stage) { __syncthreads(); }
if constexpr (!Is_last_stage) {
if (Is_first_stage || n_block - stage >= n_block_new_min) {
load_V_new(n_block - stage, stage, cute::bool_constant<Is_first_stage>{}  );
}
cute::cp_async_fence();
}
});

int smem_pipe_read = 0, smem_pipe_write = kStages - 1;
#pragma unroll 1
for (; n_block >= n_block_new_min; --n_block) {
if constexpr (PagedKV) { paged_kv_manager.template load_page_table<true  >(n_block); }
flash::cp_async_wait<kStages * 2 - 2>();
__syncthreads();
store_K(n_block, kStages > 1 ? smem_pipe_read : 0);
if (n_block - kStages + 1 >= n_block_new_min) {
load_V_new(n_block - kStages + 1, kStages > 1 ? smem_pipe_write : 0, cute::bool_constant<kStages == 1>{}  );
}
cute::cp_async_fence();
smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
flash::cp_async_wait<kStages * 2 - 2>();
__syncthreads();
store_V(n_block, kStages > 1 ? smem_pipe_read : 0);
smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
if (n_block - kStages >= n_block_new_min) {
load_K_new(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{}  );
}
cute::cp_async_fence();
}

return true;

}

};

}
""",
    'mainloop_fwd_sm90_tma_gmma_ws.hpp': r"""



#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"

#include "named_barrier.hpp"
#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"
#include "sm90_pipeline_no_cluster.hpp"

namespace flash {

using namespace cute;

template <int Stages, class ClusterShape_, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKVNonTMA_, bool AppendKV_, bool HasQv_, bool OnlyQv_,
bool MmaPV_is_RS, bool IntraWGOverlap, bool PackGQA_, bool Split_, bool V_colmajor_, class ElementSink_, bool Has_sparse_mask_=false, int kBlockH_=1>
struct CollectiveMainloopFwdSm90 {

static constexpr int kStages = Stages;
using ClusterShape = ClusterShape_;
using TileShape_MNK = TileShape_MNK_;
using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
using TileShape_MNK_QV = Shape<decltype(get<0>(TileShape_MNK{})), decltype(get<1>(TileShape_MNK{})), Int<kHeadDimV>>;
using Element = Element_;
using ElementAccum = ElementAccum_;
using ElementSink = ElementSink_;
using ArchTag = ArchTag_;
static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
static constexpr bool Is_causal = Is_causal_;
static constexpr bool Is_local = Is_local_;
static constexpr bool Has_softcap = Has_softcap_;
static constexpr bool Varlen = Varlen_;
static constexpr bool PagedKVNonTMA = PagedKVNonTMA_;
static constexpr bool AppendKV = AppendKV_;
static constexpr bool HasQv = HasQv_;
static constexpr bool OnlyQv = OnlyQv_;
static constexpr bool PackGQA = PackGQA_;
static constexpr bool PackGQA_TMA = PackGQA && kBlockH_ > 1;
static constexpr bool Split = Split_;
static constexpr bool V_colmajor = V_colmajor_;
static constexpr bool Has_sparse_mask = Has_sparse_mask_;
static constexpr bool Transpose_V = Is_FP8 && !V_colmajor;
static constexpr bool Use_TMA_Q = !PackGQA || PackGQA_TMA;
static constexpr bool Use_TMA_KV = !PagedKVNonTMA;
static_assert(Use_TMA_KV || CUTE_STATIC_V(size(ClusterShape{})) == 1, "If not using TMA for KV, ClusterShape must be 1");
static_assert(Use_TMA_KV || !V_colmajor, "If not using TMA for KV, V_colmajor is not supported");
static constexpr bool SameHeadDim = get<2>(TileShape_MNK{}) == kHeadDimV;
static constexpr bool LargeHeadDimV = kHeadDimV > 256;
static_assert(!OnlyQv || HasQv, "OnlyQv requires HasQv");

static_assert(ArchTag::kMinComputeCapability >= 90);

static constexpr cute::GMMA::Major MmaMajorV = !Is_FP8 && !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
static constexpr cute::GMMA::Major TmaMajorV = !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;

static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});
static constexpr int kBlockH = kBlockH_;
static constexpr int kNumInt32PerBlock = (kBlockN + 31) / 32;

using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;

static_assert(!LargeHeadDimV || kHeadDimV % 256 == 0);
static_assert(!LargeHeadDimV || kBlockM <= 64, "kBlockM must be 64 or less for large Headdim_V");
static_assert(!LargeHeadDimV || !MmaPV_is_RS, "MmaPV must be SS for large Headdim_V");



static constexpr bool MmaQK_is_RS = false;

static_assert(!(!MmaPV_is_RS && Is_FP8), "MmaPV must be RS if FP8");
static_assert(!(!MmaPV_is_RS && Transpose_V), "MmaPV must be RS if Transpose_V");


static constexpr bool MmaPV_use_RS_WG1 = !MmaPV_is_RS && kHeadDim == 64 && kHeadDimV == 512;

using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
using TiledMmaQK = decltype(cute::make_tiled_mma(
std::conditional_t<
!MmaQK_is_RS,
decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>()),
decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK>())
>{},
AtomLayoutQK{}));
using AtomLayoutPV = std::conditional_t<
!LargeHeadDimV,
AtomLayoutQK,
Layout<Shape<_1, Int<kHeadDimV / 256>, _1>>
>;
using TiledMmaPV = decltype(cute::make_tiled_mma(
std::conditional_t<
!MmaPV_is_RS,
decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum,
TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>()),
decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum,
TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>())
>{},
AtomLayoutPV{}));
using TiledMmaQV = decltype(cute::make_tiled_mma(
cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK_QV>(),
AtomLayoutQK{}));

using TiledMmaPV_RS = decltype(cute::make_tiled_mma(
cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>(),
AtomLayoutPV{}));

static constexpr int NumMmaThreadsQK = size(TiledMmaQK{});
static constexpr int NumMmaThreads = size(TiledMmaPV{});
static constexpr int NumProducerThreads = !Transpose_V && Use_TMA_KV && Use_TMA_Q ? cutlass::NumThreadsPerWarp : cutlass::NumThreadsPerWarpGroup;
static_assert(NumMmaThreadsQK % cutlass::NumThreadsPerWarpGroup == 0);
static_assert(NumMmaThreads % cutlass::NumThreadsPerWarpGroup == 0);
static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);

using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));

using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
using SmemLayoutK = decltype(tile_to_shape(
SmemLayoutAtomK{},
make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));

using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::ss_smem_selector<TmaMajorV, Element,
Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
using SmemLayoutVt = decltype(tile_to_shape(
SmemLayoutAtomVt{},
make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
std::conditional_t<TmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));

using SmemLayoutAtomVtMma = decltype(cutlass::gemm::collective::detail::ss_smem_selector<MmaMajorV, Element,
Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
using SmemLayoutVtMma = decltype(tile_to_shape(
SmemLayoutAtomVtMma{},
make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
std::conditional_t<MmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));

using SmemLayoutAtomQv = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
using SmemLayoutQv = decltype(tile_to_shape(SmemLayoutAtomQv{}, select<0, 2>(TileShape_MNK_QV{})));
using SmemLayoutAtomVMmaQV = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
using SmemLayoutVMmaQV = decltype(tile_to_shape(
SmemLayoutAtomVMmaQV{},
make_shape(shape<1>(TileShape_MNK_QV{}), Int<kHeadDimV>{}, Int<kStages>{})));
static_assert(CUTE_STATIC_V(size(SmemLayoutVMmaQV{})) == size(SmemLayoutVtMma{}));


using SmemLayoutAtomVCpAsync = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK{})), Int<kHeadDimV>>());
using SmemLayoutVCpAsync = decltype(tile_to_shape(
SmemLayoutAtomVCpAsync{},
make_shape(shape<1>(TileShape_MNK{}), Int<kHeadDimV>{}, Int<kStages>{})));

using SmemLayoutAtomP = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<1>(TileShape_MNK{}))>());
using SmemLayoutP = decltype(tile_to_shape(SmemLayoutAtomP{}, select<0, 1>(TileShape_MNK{})));


using SmemLayoutScale = cute::Layout<cute::Shape<Int<kBlockM>, Int<kStages>>>;

using SmemCopyAtomP = Copy_Atom<cute::SM90_U32x4_STSM_N, Element>;

using SmemLayoutSink = Layout<Shape<_64>>;



static_assert(!Transpose_V || (kHeadDimV % 32 == 0 && kBlockN % 32 == 0));
static constexpr bool kHeadDimV_multiple_64 = kHeadDimV % 64 == 0;


static_assert(!Transpose_V || (kHeadDimV_multiple_64 || kBlockN % 64 == 0));
using LDSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_32, _4, _1, _1>, Shape<_16, _4, _1, _2>>;
using LDSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _0, _0>, Stride<_4, _1, _0, _64>>;
using LDSM_value_shape = Shape<_2, _2, _1, _4>;
using LDSM_value_stride = Stride<_1, _2, _16, _4>;
using LDSM_divide_shape = std::conditional_t<kHeadDimV_multiple_64, Shape<_64, _8>, Shape<_32, _8>>;
using S2RTiledCopyVt = decltype(make_tiled_copy(
Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<LDSM_thread_shape, LDSM_thread_stride>{},
Layout<LDSM_value_shape, LDSM_value_stride>{}));

using STSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_8, _4, _4, _1>, Shape<_8, _4, _2, _2>>;
using STSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _32, _0>, Stride<_4, _1, _32, _64>>;
using STSM_value_shape = Shape<_1, _4, _2, _2>;
using STSM_value_stride = Stride<_0, _1, _4, _8>;
using STSM_divide_shape = Shape<_8, _16>;






using R2STiledCopyV = decltype(make_tiled_copy(
Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<STSM_thread_shape, STSM_thread_stride>{},
Layout<STSM_value_shape, STSM_value_stride>{}));

using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
using GmemTiledCopyKV = decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));


static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");





static constexpr int kBytePerHalfRow = kHeadDimGCD / 2 * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");


static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;

static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRow");
using GmemTiledCopyAppendKV = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
using StrideV = std::conditional_t<!V_colmajor, StrideQK, cute::Stride<_1, int64_t, int64_t, int64_t>>;

using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
using ShapePageTable = cute::Shape<int32_t, int32_t>;
using StridePageTable = cute::Stride<int64_t, _1>;
using ShapeRotary = cute::Shape<int32_t, int32_t>;
using StrideRotary = cute::Stride<int64_t, _1>;
using StrideDescale = cute::Stride<int64_t, int64_t>;

using TMA_Q = decltype(make_tma_copy_A_sm90(
GmemTiledCopyQ{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
SmemLayoutQ{},
TileShape_MNK{},
ClusterShape{}));

using TMA_K = decltype(make_tma_copy_B_sm90(
GmemTiledCopyKV{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{}));

using TMA_V = decltype(make_tma_copy(
GmemTiledCopyKV{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, select<1, 0, 2, 3>(StrideV{})),
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{})));

using TMA_Qv_ = decltype(make_tma_copy_A_sm90(
GmemTiledCopyQ{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
SmemLayoutQv{},
TileShape_MNK_QV{},
ClusterShape{}));
using TMA_Qv = std::conditional_t<HasQv, TMA_Qv_, std::nullptr_t>;


using ShapeMask = cute::Shape<int32_t, int32_t>;
using StrideMask = cute::Stride<int64_t, _1>;

using SmemLayoutMask = Layout<Shape<Int<kBlockM>, Int<kNumInt32PerBlock>, Int<kStages>>,
Stride<Int<kNumInt32PerBlock>, _1, Int<kBlockM * kNumInt32PerBlock>>>;
using TMA_Mask_ = decltype(make_tma_copy(
SM90_TMA_LOAD{},
make_tensor(make_gmem_ptr(static_cast<int32_t const*>(nullptr)), ShapeMask{}, StrideMask{}),
take<0, 2>(SmemLayoutMask{}),
Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
_1{}));
using TMA_Mask = std::conditional_t<Has_sparse_mask && Use_TMA_KV, TMA_Mask_, std::nullptr_t>;


static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutVt{})) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesQv = static_cast<uint32_t>(size(SmemLayoutQv{}) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesMask = static_cast<uint32_t>(kBlockM * kNumInt32PerBlock * sizeof(int));


static constexpr bool Use_TMA_Mask = Use_TMA_KV && Has_sparse_mask;

using PipelineTmaAsync = std::conditional_t<CUTE_STATIC_V(size(ClusterShape{})) == 1, typename cutlass::PipelineTmaAsyncNoCluster<kStages>, typename cutlass::PipelineTmaAsync<kStages>>;

using PipelineTmaAsyncMask = typename cutlass::PipelineTmaAsyncNoCluster<kStages>;
using MainloopPipelineK = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineV = std::conditional_t<!Transpose_V && Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineVt = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineMask = std::conditional_t<Use_TMA_Mask, PipelineTmaAsyncMask, typename cutlass::PipelineAsync<kStages>>;

using MainloopPipelineKVNew = PipelineTmaAsync;
using PipelineState = cutlass::PipelineState<kStages>;




static constexpr size_t SmemAlignmentQ = Use_TMA_Q && !MmaQK_is_RS ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQ{});
static constexpr size_t SmemAlignmentK = Use_TMA_KV && !AppendKV ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutK{});
static constexpr size_t SmemAlignmentVtNoTranspose = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
static constexpr size_t SmemAlignmentQv = Use_TMA_Q ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQv{});
static_assert(SmemAlignmentQ >= 128 and SmemAlignmentK >= 128 && SmemAlignmentVtNoTranspose >= 128, "Require at least 128B alignment");
static constexpr size_t SmemAlignmentP = cutlass::detail::alignment_for_swizzle(SmemLayoutP{});
static_assert(SmemAlignmentP >= 128, "Require at least 128B alignment");

using SmemP_t = std::conditional_t<MmaPV_is_RS, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutP>, SmemAlignmentP>>;
using SmemScale_t = std::conditional_t<!LargeHeadDimV, cute::array<float, 0>, cute::array_aligned<float, cute::cosize_v<SmemLayoutScale>, 128>>;
using SmemQv_t = std::conditional_t<!HasQv, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutQv>, SmemAlignmentQv>>;
using SmemMask_t = std::conditional_t<!Has_sparse_mask, cute::array<int, 0>, cute::array_aligned<int, kStages * kBlockM * kNumInt32PerBlock, 128>>;



struct TensorStorageWithoutPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
SmemMask_t smem_mask;
};

struct TensorStorageWithPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemP_t smem_p;
cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
SmemMask_t smem_mask;
};
struct TensorStorageWithPScaleNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemP_t smem_p;
SmemScale_t smem_scale;
cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
SmemMask_t smem_mask;
};

using TensorStorageNoTranspose = std::conditional_t<
MmaPV_is_RS,
TensorStorageWithoutPNoTranspose,
std::conditional_t<!LargeHeadDimV, TensorStorageWithPNoTranspose, TensorStorageWithPScaleNoTranspose>
>;

static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
static constexpr size_t SmemAlignmentV = cutlass::detail::alignment_for_swizzle(SmemLayoutVtMma{});
static_assert(SmemAlignmentVt >= 128 and SmemAlignmentV >= 128, "Require at least 128B alignment");
struct TensorStorageTransposeV : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_vt;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemScale_t smem_scale;
cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
SmemMask_t smem_mask;
};

using TensorStorage = std::conditional_t<!Transpose_V, TensorStorageNoTranspose, TensorStorageTransposeV>;


static constexpr bool UseSchedulerBarrier = (IntraWGOverlap
? (NumMmaWarpGroups >= 2) && (!Is_FP8 ? kHeadDim <= 128 : kHeadDim >= 128)
: NumMmaWarpGroups == 2)
&& !LargeHeadDimV;
static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;


struct Arguments {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_Qv;
StrideQK const stride_Qv;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
float const softmax_scale;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
float const softcap_val;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const* const seqlens_rotary = nullptr;
ElementSink const* const ptr_sink = nullptr;
int const* sparse_mask_fine = nullptr;
int sparse_mask_max_k_blocks = 0;
int sparse_mask_fine_q_stride = 0;
int sparse_mask_fine_k_stride = 0;
int total_q = 0;
};


struct Params {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
ShapeQPacked const shape_Q_packed;
StrideQPacked const stride_Q_packed;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_Qv;
StrideV const stride_Qv;
ShapeQPacked const shape_Qv_packed;
StrideQPacked const stride_Qv_packed;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
cutlass::FastDivmod page_size_divmod;
cutlass::FastDivmod blockN_per_page_size_divmod;
cutlass::FastDivmod qhead_per_khead_divmod;
TMA_Q tma_load_Q;
TMA_K tma_load_K;
TMA_V tma_load_V;
TMA_K tma_load_K_new;
TMA_V tma_load_V_new;
TMA_Qv tma_load_Qv;
TMA_Mask tma_load_Mask;
float const softmax_scale_log2;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
float const softcap_val;
int const window_size_left, window_size_right;
cutlass::FastDivmod attention_chunk_divmod;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const *const seqlens_rotary = nullptr;
ElementSink const* const ptr_sink = nullptr;
int const* sparse_mask_fine = nullptr;
int sparse_mask_max_k_blocks = 0;
int sparse_mask_fine_q_stride = 0;
int sparse_mask_fine_k_stride = 0;
int total_q = 0;
};

static Params
to_underlying_arguments(Arguments const& args) {
Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
TMA_Q tma_load_Q = make_tma_copy_A_sm90(
GmemTiledCopyQ{},
mQ,
SmemLayoutQ{},
TileShape_MNK{},
ClusterShape{});
Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
TMA_K tma_load_K = make_tma_copy_B_sm90(
GmemTiledCopyKV{},
mK,
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{});
Tensor mV = make_tensor(make_gmem_ptr(args.ptr_V),
make_shape(args.headdim_v, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K)),
select<1, 0, 2, 3>(args.stride_V));
TMA_V tma_load_V = make_tma_copy(
GmemTiledCopyKV{},
mV,
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{}));
Tensor mKnew = make_tensor(make_gmem_ptr(args.ptr_K_new), args.shape_K_new, args.stride_K_new);
TMA_K tma_load_K_new = make_tma_copy_B_sm90(
GmemTiledCopyKV{},
cute::conditional_return<AppendKV>(mKnew, mK),
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{});
Tensor mVnew = make_tensor(make_gmem_ptr(args.ptr_V_new),
make_shape(args.headdim_v, get<0>(args.shape_K_new), get<2>(args.shape_K_new), get<3>(args.shape_K_new)),
select<1, 0, 2, 3>(args.stride_V_new));
TMA_V tma_load_V_new = make_tma_copy(
GmemTiledCopyKV{},
cute::conditional_return<AppendKV>(mVnew, mV),
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{}));
auto shape_Qv = make_shape(get<0>(args.shape_Q), args.headdim_v, get<2>(args.shape_Q), get<3>(args.shape_Q));
Tensor mQv = make_tensor(make_gmem_ptr(args.ptr_Qv), shape_Qv, args.stride_Qv);
TMA_Qv tma_load_Qv = [&] {
if constexpr (HasQv) {
return make_tma_copy_A_sm90(
GmemTiledCopyQ{},
mQv,
SmemLayoutQv{},
TileShape_MNK_QV{},
ClusterShape{});
} else {
return nullptr;
}
}();

TMA_Mask tma_load_Mask = [&] {
if constexpr (Has_sparse_mask && Use_TMA_KV) {


auto shape_Mask = make_shape(
static_cast<int32_t>(args.total_q),
static_cast<int32_t>(args.sparse_mask_fine_q_stride)
);
auto stride_Mask = make_stride(args.sparse_mask_fine_q_stride, Int<1>{});
Tensor mMask = make_tensor(make_gmem_ptr(args.sparse_mask_fine), shape_Mask, stride_Mask);
return make_tma_copy(
SM90_TMA_LOAD{},
mMask,
take<0, 2>(SmemLayoutMask{}),
Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
_1{});
} else {
return nullptr;
}
}();

int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
args.shape_Q,
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
);
auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
args.stride_Q,
make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
);
auto const shape_Qv_packed = cute::conditional_return<!PackGQA>(
shape_Qv,
make_shape(make_shape(qhead_per_khead, get<0>(shape_Qv)), get<1>(shape_Qv), get<2>(args.shape_K), get<3>(shape_Qv))
);
auto const stride_Qv_packed = cute::conditional_return<!PackGQA>(
args.stride_Qv,
make_stride(make_stride(get<2>(args.stride_Qv), get<0>(args.stride_Qv)), get<1>(args.stride_Qv), get<2>(args.stride_Qv) * qhead_per_khead, get<3>(args.stride_Qv))
);
if (get<1>(args.shape_rotary) > 0) {
assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
}
assert(args.num_splits >= 1);
int page_size = !args.ptr_pagetable ? 1 : get<0>(args.shape_K);
if (!PagedKVNonTMA && args.ptr_pagetable != nullptr) {
assert(page_size % kBlockN == 0);
assert(!args.leftpad_k);
}

cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
attention_chunk_divmod.divisor = args.attention_chunk;





return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
args.ptr_Qv, args.stride_Qv, shape_Qv_packed, stride_Qv_packed,
args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
cutlass::FastDivmod(page_size),
cutlass::FastDivmod(!args.ptr_pagetable ? 1 : cute::ceil_div(page_size, kBlockN)),
cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
tma_load_Q, tma_load_K, tma_load_V, tma_load_K_new, tma_load_V_new, tma_load_Qv, tma_load_Mask,
!Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
args.ptr_q_descale, args.ptr_k_descale, args.ptr_v_descale,
args.stride_q_descale, args.stride_k_descale, args.stride_v_descale,
!Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
args.window_size_left, args.window_size_right, attention_chunk_divmod,
!Split ? 1 : args.num_splits,
args.kv_batch_idx,
args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary, args.ptr_sink,
args.sparse_mask_fine,
args.sparse_mask_max_k_blocks,
args.sparse_mask_fine_q_stride, args.sparse_mask_fine_k_stride,
};
}


CUTLASS_DEVICE
static void prefetch_tma_descriptors(Params const& params) {
if constexpr (Use_TMA_Q) {
cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
if constexpr (HasQv) {
cute::prefetch_tma_descriptor(params.tma_load_Qv.get_tma_descriptor());
}
}
if constexpr (Use_TMA_KV) {
cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
}
if constexpr (AppendKV) {
cute::prefetch_tma_descriptor(params.tma_load_K_new.get_tma_descriptor());
cute::prefetch_tma_descriptor(params.tma_load_V_new.get_tma_descriptor());
}
if constexpr (Use_TMA_Mask) {
cute::prefetch_tma_descriptor(params.tma_load_Mask.get_tma_descriptor());
}
}

template <typename SchedulerPrefetch, typename SharedStorage>
CUTLASS_DEVICE void
load(Params const& params,
MainloopPipelineK pipeline_k,
MainloopPipelineV pipeline_v,
MainloopPipelineVt pipeline_vt,
MainloopPipelineMask pipeline_mask,
PipelineState& smem_pipe_write,
SharedStorage &shared_storage,
SchedulerPrefetch const& scheduler_prefetch,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
int &work_idx
) {


int const m_block = get<0>(block_coord);
int const bidh = get<1>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);



auto [n_block_min, n_block_max, n_offset] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);

if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) {
scheduler_prefetch();
return;
}
}

Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sK_pi = as_position_independent_swizzle_tensor(sK);


Tensor sVt = [&] {
if constexpr (!Transpose_V) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{}));
}
}();

Tensor sV = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{}));

Tensor sVcpasync = [&] {
if constexpr (!Transpose_V) {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
}
}();
Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});

int const thread_idx = threadIdx.x % NumProducerThreads;
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];


uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

bool const is_varlen_q = Varlen && params.cu_seqlens_q;
bool const is_varlen_k = Varlen && params.cu_seqlens_k;
Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);

Tensor gQ = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));


Tensor gK_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k + n_offset, _0{}, _0{}), mK_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));
Tensor gVt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k + n_offset, _0{}), mVt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));

auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));
Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));
if (Use_TMA_Q && thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); }

auto block_tma_K = params.tma_load_K.get_slice(cluster_local_block_id.x);
Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));
Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));
auto block_tma_V = params.tma_load_V.get_slice(cluster_local_block_id.x);
Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));
Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));
auto [tQvgQv, tQvsQv] = [&] {
if constexpr (HasQv) {
auto shape_Qv = make_shape(get<0>(params.shape_Q), params.headdim_v, get<2>(params.shape_Q), get<3>(params.shape_Q));
Tensor mQv = params.tma_load_Qv.get_tma_tensor(shape_Qv)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor gQv = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQv), select<0, 2>(TileShape_MNK_QV{}), make_coord(m_block, _0{}));
auto block_tma_Qv = params.tma_load_Qv.get_slice(_0{});
Tensor tQvgQv = group_modes<0, 3>(block_tma_Qv.partition_S(gQv));
Tensor tQvsQv = group_modes<0, 3>(block_tma_Qv.partition_D(sQv));
return cute::make_tuple(tQvgQv, tQvsQv);
} else {
return cute::make_tuple(nullptr, nullptr);
}
}();


int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumProducerThreads, Element, Transpose_V || !IntraWGOverlap  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod, params.blockN_per_page_size_divmod,
bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k - n_offset, seqlen_info.leftpad_k + n_offset, bidb_kv_idx
);


S2RTiledCopyVt s2r_tiled_copy_vt;
R2STiledCopyV r2s_tiled_copy_v;
auto s2r_thr_copy_vt = s2r_tiled_copy_vt.get_thread_slice(thread_idx);
auto r2s_thr_copy_v = r2s_tiled_copy_v.get_thread_slice(thread_idx);

Tensor tTranssVt_ = s2r_thr_copy_vt.partition_S(flat_divide(sVt, LDSM_divide_shape{}));

Tensor tTranssV_ = r2s_thr_copy_v.partition_D(flat_divide(sV, STSM_divide_shape{}));
CUTE_STATIC_ASSERT_V(rank(tTranssVt_) == rank(tTranssV_));
CUTE_STATIC_ASSERT_V(size<0>(tTranssVt_) == size<0>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<1>(tTranssVt_) == size<1>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<2>(tTranssVt_) == size<2>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<3>(tTranssVt_) == size<3>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<4>(tTranssVt_) == size<4>(tTranssV_));

static constexpr int Transpose_ILP = (size<2>(tTranssVt_) * size<3>(tTranssVt_)) % 2 == 0 ? 2 : 1;
Tensor tTranssVt = logical_divide(group_modes<1, rank(tTranssVt_) - 1>(tTranssVt_), Shape<Underscore, Int<Transpose_ILP>>{});
Tensor tTranssV = logical_divide(group_modes<1, rank(tTranssV_) - 1>(tTranssV_), Shape<Underscore, Int<Transpose_ILP>>{});
auto transpose_V = [&](int stage) {
if constexpr (Transpose_V) {
#pragma unroll
for (int i = 0; i < size<1, 1>(tTranssVt); ++i) {
Tensor tTransrV = make_fragment_like(tTranssV(_, make_coord(_, _0{}), _0{}));
static_assert(size<0>(tTransrV) == 16);
Tensor tTransrV_64 = recast<uint2>(tTransrV);
cute::copy(s2r_tiled_copy_vt, tTranssVt(_, make_coord(_, i), stage), tTransrV);
#pragma unroll
for (int j = 0; j < size(tTransrV_64); ++j) {
uint32_t upper = tTransrV_64[j].x;
uint32_t lower = tTransrV_64[j].y;
tTransrV_64[j].x = __byte_perm(upper, lower, 0x6420);
tTransrV_64[j].y = __byte_perm(upper, lower, 0x7531);
}
cute::copy(r2s_tiled_copy_v, tTransrV, tTranssV(_, make_coord(_, i), stage));
}
}
};

uint16_t mcast_mask_kv = 0;
if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
auto block_layout = Layout<ClusterShape>{};
for (int m = 0; m < size<0>(block_layout); ++m) {
mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
}
}


Tensor sMask = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_mask.data()), SmemLayoutMask{});
auto tMaskgMask_tMasksMask_tuple = [&] {
if constexpr (Use_TMA_Mask) {



auto shape_Mask_gmem = make_shape(
static_cast<int32_t>(params.total_q),
static_cast<int32_t>(params.sparse_mask_fine_q_stride)
);
Tensor mMask_TMA = params.tma_load_Mask.get_tma_tensor(shape_Mask_gmem);

Tensor gMask_TMA = local_tile(
domain_offset(make_coord(seqlen_info.offset_q, _0{}), mMask_TMA),
Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
make_coord(_, _)
);
auto block_tma_Mask = params.tma_load_Mask.get_slice(_0{});
Tensor tMaskgMask = group_modes<0, 3>(block_tma_Mask.partition_S(gMask_TMA));
Tensor tMasksMask = group_modes<0, 3>(block_tma_Mask.partition_D(sMask));
return cute::make_tuple(tMaskgMask, tMasksMask);
} else {
return cute::make_tuple(nullptr, nullptr);
}
}();
auto tMaskgMask_TMA = cute::get<0>(tMaskgMask_tMasksMask_tuple);
auto tMasksMask_TMA = cute::get<1>(tMaskgMask_tMasksMask_tuple);

auto load_Mask = [&] (int const m_block, int const n_block, auto const& smem_pipe_write) {
if constexpr (!Has_sparse_mask) {
return;
} else if constexpr (Use_TMA_Mask) {

pipeline_mask.producer_acquire(smem_pipe_write);
copy(params.tma_load_Mask.with(*pipeline_mask.producer_get_barrier(smem_pipe_write), 0  , TMA::CacheHintSm90::EVICT_FIRST),
tMaskgMask_TMA(_, m_block, n_block), tMasksMask_TMA(_, smem_pipe_write.index()));
} else {

pipeline_mask.producer_acquire(smem_pipe_write);

int* stage_smem_base = shared_storage.tensors.mainloop.smem_mask.data() +
smem_pipe_write.index() * (kBlockM * kNumInt32PerBlock);

int const* src_base_common = params.sparse_mask_fine +
n_block * params.sparse_mask_fine_k_stride +
(seqlen_info.offset_q + m_block * kBlockM) * params.sparse_mask_fine_q_stride;

constexpr int total_elems = kBlockM * kNumInt32PerBlock;

int const block_row_start = m_block * kBlockM;

#pragma unroll
for (int i = thread_idx; i < total_elems; i += NumProducerThreads) {

int const row_offset = i / kNumInt32PerBlock;
int const word_idx   = i % kNumInt32PerBlock;

int const row_logic = block_row_start + row_offset;
bool const valid = (row_logic < seqlen_info.seqlen_q);

int const* src = src_base_common +
row_offset * params.sparse_mask_fine_q_stride +
word_idx;

flash::cp_async_ca_zfill(stage_smem_base + i, src, valid);
}

flash::cp_async_fence();
pipeline_mask.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
}
};

auto load_K = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
pipeline_k.producer_acquire(smem_pipe_write);
if constexpr (!PagedKVNonTMA) {
auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_K_TMA();
copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_NORMAL),
tKgK_TMA(_, n_block_idx, bidb_kv_idx), tKsK_TMA(_, smem_pipe_write.index()));
} else {
constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
paged_kv_manager.template load_K<Seqlenk_mask>(n_block, sK_pi(_, _, smem_pipe_write.index()));
pipeline_k.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
}
};

auto load_V = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
auto pipeline_v_load = cute::conditional_return<!Transpose_V>(pipeline_v, pipeline_vt);
pipeline_v_load.producer_acquire(smem_pipe_write);
if constexpr (!PagedKVNonTMA) {
auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_V_TMA();
copy(params.tma_load_V.with(*pipeline_v_load.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_NORMAL),
tVgVt_TMA(_, n_block_idx, bidb_kv_idx), tVsVt_TMA(_, smem_pipe_write.index()));
} else {
constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
paged_kv_manager.template load_V<Seqlenk_mask>(n_block, sVcpasync(_, _, smem_pipe_write.index()));
pipeline_v_load.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
}
};

auto copy_Vt_to_V = [&] (auto const& smem_pipe_write) {



PipelineState smem_pipe_read{smem_pipe_write.index(), smem_pipe_write.phase() ^ 1, smem_pipe_write.count()};
pipeline_vt.consumer_wait(smem_pipe_read);
pipeline_v.producer_acquire(smem_pipe_write);
transpose_V(smem_pipe_write.index());

cutlass::arch::fence_view_async_shared();
pipeline_v.producer_commit(smem_pipe_write);


cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, cutlass::arch::ReservedNamedBarriers::TransposeBarrier  );
pipeline_vt.consumer_release(smem_pipe_read);
};

int n_block = n_block_max - 1;

int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);

static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync());


bool const pfb_qf = !Use_TMA_Q && !HasQv && !PagedKVNonTMA && work_idx == 0;
if constexpr (!Use_TMA_Q && !HasQv) {
if (pfb_qf) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Q = shared_storage.pipelines.barrier_Q;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
barrier_Q.arrive();
}
}
if (should_load_KV) {
if constexpr (PagedKVNonTMA) {
paged_kv_manager.template load_page_table<true  , true  >(n_block);
} else {
paged_kv_manager.template load_page_table_TMA<true  >(n_block);
}
if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::true_type{}  ); }

load_K(n_block, smem_pipe_write, cute::true_type{}  );

}

if constexpr (Has_sparse_mask) {

if constexpr (Use_TMA_Mask) {
if (should_load_KV) { load_Mask(m_block, n_block, smem_pipe_write); }
} else {
load_Mask(m_block, n_block, smem_pipe_write);
}
}

if constexpr (Use_TMA_Q) {

if (SingleProducerWarp || warp_idx_in_warpgroup == 0) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
}

if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync()) {
shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0  , !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_NORMAL),
tQgQ, tQsQ);
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.arrive_and_expect_tx(TmaTransactionBytesQv);
copy(params.tma_load_Qv.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Qv), 0  , !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_NORMAL),
tQvgQv, tQvsQv);
}
}
} else if (!pfb_qf) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Q = shared_storage.pipelines.barrier_Q;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
barrier_Q.arrive();
if constexpr (HasQv) {
Tensor mQv = make_tensor(make_gmem_ptr(params.ptr_Qv + seqlen_info.offset_q * get<0>(params.stride_Qv)), params.shape_Qv_packed, params.stride_Qv_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQv_pi = cute::as_position_independent_swizzle_tensor(sQv);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK_QV{}), get<2>(TileShape_MNK_QV{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQv, sQv_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Qv = shared_storage.pipelines.barrier_Qv;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Qv));
barrier_Qv.arrive();
}
}





shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);


if constexpr (!Transpose_V && !IntraWGOverlap) {
if (should_load_KV) { load_V(n_block, smem_pipe_write, cute::true_type{}  ); }
}
int n_block_prev = n_block;
--n_block;
#pragma unroll (!Transpose_V && Use_TMA_KV && !Has_sparse_mask ? 2 : 1)
for (; n_block >= n_block_min; --n_block) {
PipelineState smem_pipe_write_v = smem_pipe_write;
++smem_pipe_write;
if (should_load_KV) {
if constexpr (PagedKVNonTMA) {
paged_kv_manager.template load_page_table<false  >(n_block);
} else {
paged_kv_manager.load_page_table_TMA(n_block);
}
if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::false_type{}  ); }
load_K(n_block, smem_pipe_write, cute::false_type{}  );
if constexpr (!Transpose_V) {
if constexpr (IntraWGOverlap) {
load_V(n_block_prev, smem_pipe_write_v, cute::true_type{}  );
} else {
load_V(n_block, smem_pipe_write, cute::false_type{}  );
}
}
}
if constexpr (Has_sparse_mask) {

if constexpr (Use_TMA_Mask) {
if (should_load_KV) { load_Mask(m_block, n_block, smem_pipe_write); }
} else {
load_Mask(m_block, n_block, smem_pipe_write);
}
}
n_block_prev = n_block;
if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write_v); }
}
scheduler_prefetch();
if constexpr (!Transpose_V && IntraWGOverlap) {
if (should_load_KV) { load_V(n_block_prev, smem_pipe_write, cute::true_type{}  ); }
}
if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write); }
++smem_pipe_write;

++work_idx;
}

template <typename SharedStorage>
CUTLASS_DEVICE void
load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v, MainloopPipelineVt pipeline_vt, MainloopPipelineMask pipeline_mask,
PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {


shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);


if (warp_idx_in_warpgroup == 0 && cute::elect_one_sync()) {




pipeline_k.producer_tail(smem_pipe_write);
pipeline_v.producer_tail(smem_pipe_write);
if constexpr (Has_sparse_mask) {pipeline_mask.producer_tail(smem_pipe_write);}
if constexpr (Transpose_V) { pipeline_vt.producer_tail(smem_pipe_write); }
}
}

CUTLASS_DEVICE void
warp_scheduler_barrier_sync() {
if constexpr (UseSchedulerBarrier) {
cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
}
}

CUTLASS_DEVICE void
warp_scheduler_barrier_arrive() {
if constexpr (UseSchedulerBarrier) {
static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
int const next_WG = NumMmaWarpGroups == 2
? 1 - cur_WG
: (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG  );
}
}

CUTLASS_DEVICE void
mma_init() {
int warp_group_idx = flash::canonical_warp_group_idx_nosync();

if (!LargeHeadDimV || warp_group_idx == 1) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
}
if (LargeHeadDimV && warp_group_idx > 1) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
}
if constexpr (UseSchedulerBarrier) {

static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);

if (warp_group_idx == 1) {
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}
}

template <typename SharedStorage, typename FrgTensorO, typename Softmax>
CUTLASS_DEVICE bool
mma(Params const& params,
MainloopPipelineK pipeline_k,
MainloopPipelineV pipeline_v,
MainloopPipelineMask pipeline_mask,
PipelineState& smem_pipe_read,
FrgTensorO& tOrO,
Softmax& softmax,
int const thread_idx,
int &work_idx,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
SharedStorage& shared_storage
) {
static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});


int const m_block = get<0>(block_coord);
int const bidh = get<1>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
auto [n_block_min, n_block_max, n_offset] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);

if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) { return false; }
}

Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
Tensor sP = [&] {
if constexpr (MmaPV_is_RS) {

return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutP{});
} else {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
}
}();
Tensor sScale = [&] {
if constexpr (LargeHeadDimV) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
} else {
return make_tensor(make_smem_ptr(static_cast<float*>(nullptr)), SmemLayoutScale{});
}
}();
Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});
Tensor sVMmaQV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVMmaQV{});

if constexpr (!MmaQK_is_RS) {
static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
"Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
}
static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
TiledMmaQK tiled_mma_qk;
TiledMmaPV tiled_mma_pv;
TiledMmaQV tiled_mma_qv;
auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
auto wg_mma_qv = tiled_mma_qv.get_slice(warp_group_thread_layout(warp_group_idx));

auto smem_tiled_copy_P = make_tiled_copy_C(SmemCopyAtomP{}, tiled_mma_qk);
auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(thread_idx);


Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);
Tensor tSrQv = wg_mma_qv.partition_fragment_A(sQv);
Tensor tSrV = wg_mma_qv.partition_fragment_B(sVMmaQV);
Tensor tPsP = smem_thr_copy_P.partition_D(cute::as_position_independent_swizzle_tensor(sP));


auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
auto store_scales = [&](auto& scales, int stage) {
static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
#pragma unroll
for (int mi = 0; mi < size(taccOcO_row); ++mi) {
if (get<1>(taccOcO_row(_0{})) == 0) {
sScale(get<0>(taccOcO_row(mi)), stage) = scales(mi);
}
}
};

auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
pipeline.consumer_wait(smem_pipe_read, barrier_token);
};

int const seqlen_q = seqlen_info.seqlen_q;

int const seqlen_k = seqlen_info.seqlen_k - n_offset;

int const m_idx_min = !PackGQA ? m_block * kBlockM : params.qhead_per_khead_divmod.divide(m_block * kBlockM);
int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : params.qhead_per_khead_divmod.divide((m_block + 1) * kBlockM - 1) + 1;
int n_block = n_block_max - 1;

flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK> mask(
thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0  ,
params.attention_chunk_divmod, params.qhead_per_khead_divmod
);



[[maybe_unused]] flash::SparseMask<kBlockM, kBlockN, PackGQA, TiledMmaQK> sparse_mask(
thread_idx, seqlen_q, seqlen_k,
params.sparse_mask_max_k_blocks,
params.qhead_per_khead_divmod
);

float softcap_val = params.softcap_val;
if constexpr (Has_softcap && Is_FP8) {
float const q_descale = params.ptr_q_descale == nullptr ? 1.0f : params.ptr_q_descale[bidb * get<0>(params.stride_q_descale) + bidh_kv * get<1>(params.stride_q_descale)];
float const k_descale = params.ptr_k_descale == nullptr ? 1.0f : params.ptr_k_descale[bidb * get<0>(params.stride_k_descale) + bidh_kv * get<1>(params.stride_k_descale)];
softcap_val *= q_descale * k_descale;
}


auto scoremod_premask_fn = [&](auto& tSrS) {
if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
};

auto write_P_to_smem = [&](auto& tOrP) {
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
}
cute::copy(smem_tiled_copy_P, smem_thr_copy_P.retile_S(tOrP), tPsP);
};

auto arrive_on_P_write_barrier = [&] {
cutlass::arch::fence_view_async_shared();
__syncwarp();
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
};

auto &barrier_Q = shared_storage.pipelines.barrier_Q;
if constexpr (!AppendKV) {
barrier_Q.wait(work_idx % 2);
} else {
if (get<1>(params.shape_rotary) > 0) {
using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreadsQK, Element, !(Is_causal || Is_local)  >;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_q,
seqlen_info.seqlen_rotary);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<true  >(m_block),
rotary.template load_cos_sin_packgqa<true  >(m_block, params.qhead_per_khead_divmod)
);
barrier_Q.wait(work_idx % 2);
rotary.apply_Q_interleaved(sQ_pi, tRrCos, tRrSin, m_block, qhead_per_khead);
} else {
auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<false  >(m_block),
rotary.template load_cos_sin_packgqa<false  >(m_block, params.qhead_per_khead_divmod)
);
barrier_Q.wait(work_idx % 2);
rotary.apply_Q_contiguous(sQ_pi, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
}

cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK, static_cast<uint32_t>(FwdNamedBarriers::QueryRotated)  );
} else {
barrier_Q.wait(work_idx % 2);
}
}

if constexpr (MmaQK_is_RS) {
using SmemCopyAtomQ = Copy_Atom<cute::SM75_U32x4_LDSM_N, Element>;
auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
Tensor tSsQ_copy_view = smem_thr_copy_Q.partition_S(cute::as_position_independent_swizzle_tensor(sQ));
cute::copy(smem_tiled_copy_Q, tSsQ_copy_view, tSrQ_copy_view);
}

if constexpr (IntraWGOverlap) {
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
consumer_wait(pipeline_k, smem_pipe_read);
if constexpr (!OnlyQv) {
flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
warpgroup_wait<0>();
}
pipeline_k.consumer_release(smem_pipe_read);
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< OnlyQv,  0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
}
scoremod_premask_fn(tSrS);

if constexpr (Has_sparse_mask) {
consumer_wait(pipeline_mask, smem_pipe_read);
uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
shared_storage.tensors.mainloop.smem_mask.data() +
smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
);
sparse_mask.template apply<true  >(tSrS, m_block, n_block, mask_ptr);
pipeline_mask.consumer_release(smem_pipe_read);
} else {
mask.template apply<true  , Is_causal, Is_local>(tSrS, m_block, n_block);
}

Tensor scores_scale = softmax.template max_get_scale< true,  true>(tSrS);


softmax.template online_softmax< true,  true>(tSrS);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
--n_block;


clear(tOrO);



auto fwd_step = [&](int const n_block, auto mask_fn, auto check_inf_type) {
static constexpr bool Check_inf = decltype(check_inf_type)::value;
PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
++smem_pipe_read;
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
warp_scheduler_barrier_sync();
if constexpr (!OnlyQv) {
flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
}
if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr(!HasQv) {
if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
}
flash::gemm< false,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();
pipeline_k.consumer_release(smem_pipe_read);
if constexpr (HasQv) {
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read_v);
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< OnlyQv,  0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
}
scoremod_premask_fn(tSrS);
if constexpr (Has_sparse_mask) {
consumer_wait(pipeline_mask, smem_pipe_read);
}
mask_fn(tSrS, n_block);
if constexpr (Has_sparse_mask) {
pipeline_mask.consumer_release(smem_pipe_read);
}
cute::copy(softmax.template max_get_scale< false, Check_inf>(tSrS), scores_scale);
if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
softmax.template online_softmax< false, Check_inf>(tSrS);
if constexpr (!HasQv) {
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read_v);
}
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
};



if constexpr (Has_sparse_mask) {
auto sparse_mask_fn = [&](auto& tSrS, int n_block) {
uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
shared_storage.tensors.mainloop.smem_mask.data() +
smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
);
sparse_mask.template apply<false  >(tSrS, m_block, n_block, mask_ptr);
};
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, sparse_mask_fn, cute::true_type{}  );
}
} else {
if constexpr (Is_causal || Is_local) {
auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , Is_causal, Is_local>(tSrS, m_block, n_block); };
int n_block_min_causal_local_mask;
{
int const n_idx_cm = m_idx_min + seqlen_k - seqlen_q;
int n_idx_right = !Is_local ? n_idx_cm : n_idx_cm + params.window_size_right;
if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_right = std::min(n_idx_right, flash::round_up(params.attention_chunk_divmod, n_idx_cm)); } }
n_block_min_causal_local_mask = std::max(n_block_min, n_idx_right / kBlockN);
}
#pragma unroll 1
for (; n_block >= n_block_min_causal_local_mask; --n_block) {
fwd_step(n_block, mask_fn, cute::true_type{}  );
}
}

int n_block_min_before_local_mask;
{
int const n_idx_bm = m_idx_max + seqlen_k - seqlen_q;
int n_idx_left = !Is_local ? n_idx_bm : n_idx_bm - params.window_size_left;
if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_left = std::max(n_idx_left, flash::round_down(params.attention_chunk_divmod, n_idx_bm)); } }
n_block_min_before_local_mask = !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
}
auto no_mask_fn = [](auto& tSrS, int n_block) { };
#pragma unroll 1
for (; n_block >= n_block_min_before_local_mask; --n_block) {
fwd_step(n_block, no_mask_fn, cute::false_type{}  );
}

if constexpr (Is_local) {
auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , false  , Is_local>(tSrS, m_block, n_block); };
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, local_mask_fn, cute::bool_constant<Is_local>{}  );
}
}
}

cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
flash::gemm< false,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
cute::copy(softmax.finalize(v_descale), scores_scale);
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
store_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read);
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;

} else {

warp_scheduler_barrier_sync();

auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
static constexpr bool Check_inf = decltype(check_inf_type)::value;
auto smem_pipe_read_prev = smem_pipe_read;
if constexpr (!Is_first_iter) { ++smem_pipe_read; }
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
consumer_wait(pipeline_k, smem_pipe_read);
if constexpr (!OnlyQv) {
flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
}
if constexpr (!HasQv) {
warp_scheduler_barrier_arrive();
warpgroup_wait<0>();
pipeline_k.consumer_release(smem_pipe_read);
} else {
if constexpr (Is_first_iter) {
shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
}
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< OnlyQv,  -1>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();
pipeline_k.consumer_release(smem_pipe_read);
warpgroup_wait<0>();
}
scoremod_premask_fn(tSrS);
if constexpr (Has_sparse_mask) {
consumer_wait(pipeline_mask, smem_pipe_read);
}
mask_fn(tSrS, n_block);
if constexpr (Has_sparse_mask) {
pipeline_mask.consumer_release(smem_pipe_read);
}
Tensor scores_scale = softmax.template max_get_scale< Is_first_iter, Check_inf>(tSrS);
if constexpr (LargeHeadDimV && !Is_first_iter) { store_scales(scores_scale, smem_pipe_read_prev.index()); }
softmax.template online_softmax< Is_first_iter, Check_inf>(tSrS);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!MmaPV_is_RS && !MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
warp_scheduler_barrier_sync();
if constexpr (!MmaPV_use_RS_WG1) {
flash::gemm< Is_first_iter,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
} else {
TiledMmaPV_RS tiled_mma_pv_rs;
flash::gemm< Is_first_iter,  -1>(tiled_mma_pv_rs, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
}
if constexpr (!MmaPV_is_RS && MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read);
};


auto first_iter_mask_fn = [&](auto& tSrS, int n_block) {
if constexpr (Has_sparse_mask) {
uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
shared_storage.tensors.mainloop.smem_mask.data() +
smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
);
sparse_mask.template apply<true  >(tSrS, m_block, n_block, mask_ptr);
} else {
mask.template apply<true  , Is_causal, Is_local>(tSrS, m_block, n_block);
}
};
fwd_step(n_block, first_iter_mask_fn, cute::true_type{}  , cute::true_type{}  );
--n_block;
if constexpr (Is_causal || Is_local) {
auto mask_fn = [&](auto& tSrS, int n_block) {
if constexpr (Has_sparse_mask) {
uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
shared_storage.tensors.mainloop.smem_mask.data() +
smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
);
sparse_mask.template apply<false  >(tSrS, m_block, n_block, mask_ptr);
} else {
mask.template apply<false  , Is_causal, Is_local>(tSrS, m_block, n_block);
}
};
int n_block_min_causal_local_mask;
{
int const n_idx_cm = m_idx_min + seqlen_k - seqlen_q;
int n_idx_right = !Is_local ? n_idx_cm : n_idx_cm + params.window_size_right;
if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_right = std::min(n_idx_right, flash::round_up(params.attention_chunk_divmod, n_idx_cm)); } }
n_block_min_causal_local_mask = std::max(n_block_min, n_idx_right / kBlockN);
}
#pragma unroll 1
for (; n_block >= n_block_min_causal_local_mask; --n_block) {
fwd_step(n_block, mask_fn, cute::false_type{}  , cute::true_type{}  );
}
}
int n_block_min_before_local_mask;
{
int const n_idx_bm = m_idx_max + seqlen_k - seqlen_q;
int n_idx_left = !Is_local ? n_idx_bm : n_idx_bm - params.window_size_left;
if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_left = std::max(n_idx_left, flash::round_down(params.attention_chunk_divmod, n_idx_bm)); } }
n_block_min_before_local_mask = !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
}
auto no_mask_fn = [](auto& tSrS, int n_block) { };
#pragma unroll 1
for (; n_block >= n_block_min_before_local_mask; --n_block) {
fwd_step(n_block, no_mask_fn, cute::false_type{}  , cute::false_type{}  );
}

if constexpr (Is_local) {
auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , false  , Is_local>(tSrS, m_block, n_block); };
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, local_mask_fn, cute::false_type{}  , cute::bool_constant<Is_local>{}  );
}
}
warp_scheduler_barrier_arrive();

cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
Tensor scores_scale = softmax.finalize(v_descale);
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
store_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;
}
++work_idx;
return true;
}

template <typename SharedStorage, typename FrgTensorO, typename Softmax>
CUTLASS_DEVICE bool
mma_pv(Params const& params,
MainloopPipelineV pipeline_v,
PipelineState& smem_pipe_read,
FrgTensorO& tOrO,
Softmax& softmax,
int const thread_idx,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
SharedStorage& shared_storage
) {
static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");

int const m_block = get<0>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
auto [n_block_min, n_block_max, n_offset_pv] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);

if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) { return false; }
}

Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
Tensor sP = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
Tensor sScale = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
TiledMmaPV tiled_mma_pv;
auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));


Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);


auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx % cutlass::NumThreadsPerWarpGroup);
Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
auto load_scales = [&](auto& scales, int stage) {
static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
#pragma unroll
for (int mi = 0; mi < size(taccOcO_row); ++mi) {
scales(mi) = sScale(get<0>(taccOcO_row(mi)), stage);
}
};




typename Softmax::TensorT scores_scale;

int n_block = n_block_max - 1;

if constexpr (!HasQv) { pipeline_v.consumer_wait(smem_pipe_read); }
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
flash::gemm< true,  0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
pipeline_v.consumer_release(smem_pipe_read);
--n_block;

#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
load_scales(scores_scale, smem_pipe_read.index());
softmax.rescale_o(tOrO, scores_scale);
++smem_pipe_read;
if constexpr (!HasQv) {
auto barrier_token = pipeline_v.consumer_try_wait(smem_pipe_read);
pipeline_v.consumer_wait(smem_pipe_read, barrier_token);
}
flash::gemm< false,  0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
pipeline_v.consumer_release(smem_pipe_read);
};
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
load_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;
return true;
}

template <typename SharedStorage>
CUTLASS_DEVICE bool
load_kv_new(Params const& params,
MainloopPipelineKVNew pipeline_k_new,
MainloopPipelineKVNew pipeline_v_new,
PipelineState& smem_pipe_write,
SharedStorage &shared_storage,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
int const work_idx
) {

auto [m_block, bidh, bidb, split_idx] = block_coord;
auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);

if (n_block_new_max <= n_block_new_min) { return false; }

Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sVt = [&] {
if constexpr (!Transpose_V) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
} else {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{});
}
}();


int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;


uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
Tensor mKnew_TMA = params.tma_load_K_new.get_tma_tensor(params.shape_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
auto shape_Vnew = make_shape(params.headdim_v, get<0>(params.shape_K_new), get<2>(params.shape_K_new), get<3>(params.shape_K_new));
Tensor mVnewt_TMA = params.tma_load_V_new.get_tma_tensor(shape_Vnew)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);

Tensor gKnew_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gVnewt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k_new), mVnewt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _));

auto block_tma_K_new = params.tma_load_K_new.get_slice(cluster_local_block_id.x);
Tensor tKgKnew_TMA = group_modes<0, 3>(block_tma_K_new.partition_S(gKnew_TMA));
Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K_new.partition_D(sK));
auto block_tma_V_new = params.tma_load_V_new.get_slice(cluster_local_block_id.x);
Tensor tVgVnewt_TMA = group_modes<0, 3>(block_tma_V_new.partition_S(gVnewt_TMA));
Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V_new.partition_D(sVt));

uint16_t mcast_mask_kv = 0;
if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
auto block_layout = Layout<ClusterShape>{};
for (int m = 0; m < size<0>(block_layout); ++m) {
mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
}
}

auto load_K_new = [&] (int const n_block, auto const& smem_pipe_write) {
pipeline_k_new.producer_acquire(smem_pipe_write);
copy(params.tma_load_K_new.with(*pipeline_k_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
tKgKnew_TMA(_, n_block), tKsK_TMA(_, smem_pipe_write.index()));
};

auto load_V_new = [&] (int const n_block, auto const& smem_pipe_write) {
pipeline_v_new.producer_acquire(smem_pipe_write);
copy(params.tma_load_V_new.with(*pipeline_v_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
tVgVnewt_TMA(_, n_block), tVsVt_TMA(_, smem_pipe_write.index()));
};

int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);

static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
bool should_load_KV = (SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync();

int n_block = n_block_new_max - 1;



shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
if (should_load_KV) { load_K_new(n_block, smem_pipe_write); }

if (should_load_KV) { load_V_new(n_block, smem_pipe_write); }

++smem_pipe_write;
--n_block;

#pragma unroll 1
for (; n_block >= n_block_new_min; --n_block) {
if (should_load_KV) {
load_K_new(n_block, smem_pipe_write);

load_V_new(n_block, smem_pipe_write);

}
++smem_pipe_write;
}


return true;
}

template <typename SharedStorage>
CUTLASS_DEVICE bool
store_kv_new(Params const& params,
MainloopPipelineKVNew pipeline_k_new,
MainloopPipelineKVNew pipeline_v_new,
PipelineState& smem_pipe_read,
int const thread_idx,
SharedStorage &shared_storage,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
) {
auto [m_block, bidh, bidb, split_idx] = block_coord;
auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if (n_block_new_max <= n_block_new_min) { return false; }


Tensor sK = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{}));

Tensor sV = [&] {
if constexpr (!Transpose_V) {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
}
}();

int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

bool const is_varlen_k = Varlen && params.cu_seqlens_k;
Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);

int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));

static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});
int const seqlen_k_new = seqlen_info.seqlen_k_new;
using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_k_new,
seqlen_info.seqlen_rotary);


int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true  , 2  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod, params.blockN_per_page_size_divmod,
bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k, bidb_kv_idx

);

if constexpr (UseSchedulerBarrier) {


if (flash::canonical_warp_group_idx_nosync() == 1) {
cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}

static_assert(std::is_same_v<GmemLayoutAtom, typename Rotary_t::LayoutAtom>);
static_assert(!PagedKVNonTMA || std::is_same_v<GmemLayoutAtom, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
GmemTiledCopyAppendKV gmem_tiled_copy_kv;
auto gmem_thr_copy_kv = gmem_tiled_copy_kv.get_thread_slice(thread_idx);
Tensor tKsK = gmem_thr_copy_kv.partition_S(sK);
Tensor tKgK = gmem_thr_copy_kv.partition_D(gK);
Tensor tVsV = gmem_thr_copy_kv.partition_S(sV);
Tensor tVgV = gmem_thr_copy_kv.partition_D(gV);
Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
Tensor tKcK = gmem_thr_copy_kv.partition_D(cK);
Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
#pragma unroll
for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(params.shape_K); }
Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));
Tensor tVcV = cute::conditional_return<SameHeadDim>(tKcK, gmem_thr_copy_kv.partition_D(cV));
Tensor tVpV_ = make_tensor<bool>(make_shape(size<2>(tVsV)));
#pragma unroll
for (int k = 0; k < size(tVpV_); ++k) { tVpV_(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.headdim_v; }
Tensor tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);

auto store_K = [&] (int const n_block, auto const& smem_pipe_read) {
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
if (get<1>(params.shape_rotary) <= 0) {
pipeline_k_new.consumer_wait(smem_pipe_read);
Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_read.index());
if constexpr (!PagedKVNonTMA) {
Tensor tKgK_cur = tKgK(_, _, _, n_block);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv, tKsK_cur, tKgK_cur, tKcK, tKpK, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
);
} else {
paged_kv_manager.store_K(n_block, tKsK_cur);
}
} else {
Tensor gK_cur = gK(_, _, n_block);
auto tPrKPtr = cute::conditional_return<PagedKVNonTMA>(paged_kv_manager.compute_K_ptr(), nullptr);
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true  >(n_block);
pipeline_k_new.consumer_wait(smem_pipe_read);
rotary.template apply_K_interleaved<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCos, tRrSin, tPrKPtr, n_block);
} else {
auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false  >(n_block);
pipeline_k_new.consumer_wait(smem_pipe_read);
rotary.template apply_K_contiguous<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
}
}

cutlass::arch::fence_view_async_shared();


cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
pipeline_k_new.consumer_release(smem_pipe_read);

};

auto store_V = [&] (int const n_block, auto const& smem_pipe_read) {
pipeline_v_new.consumer_wait(smem_pipe_read);
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_read.index());
if constexpr (!PagedKVNonTMA) {
Tensor tVgV_cur = tVgV(_, _, _, n_block);

flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv, tVsV_cur, tVgV_cur, tVcV, tVpV, n_limit);
} else {
paged_kv_manager.store_V(n_block, tVsV_cur);
}
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
pipeline_v_new.consumer_release(smem_pipe_read);
};

#pragma unroll 1
for (int n_block = n_block_new_max - 1; n_block >= n_block_new_min; --n_block) {
if constexpr (PagedKVNonTMA) { paged_kv_manager.template load_page_table<true  >(n_block); }
store_K(n_block, smem_pipe_read);

store_V(n_block, smem_pipe_read);

++smem_pipe_read;
}



if constexpr (UseSchedulerBarrier) {
if (flash::canonical_warp_group_idx_nosync() == 1) {
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}

return true;

}

};

}
""",
    'mask.h': r"""



#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct Mask {

static_assert(!(PackGQA && SwapAB), "Cannot be both PackGQA and SwapAB");

int const thread_idx;
int const seqlen_q, seqlen_k;
int const window_size_left, window_size_right, sink_token_length;
cutlass::FastDivmod const attention_chunk_divmod;
cutlass::FastDivmod const qhead_per_khead_divmod;

CUTLASS_DEVICE
Mask(const int thread_idx, const int seqlen_q, const int seqlen_k,
const int window_size_left, const int window_size_right, const int sink_token_length,
cutlass::FastDivmod const &attention_chunk_divmod,
cutlass::FastDivmod const &qhead_per_khead_divmod)
: thread_idx(thread_idx)
, seqlen_q(seqlen_q)
, seqlen_k(seqlen_k)
, window_size_left(window_size_left)
, window_size_right(window_size_right)
, sink_token_length(sink_token_length)
, attention_chunk_divmod(attention_chunk_divmod)
, qhead_per_khead_divmod(qhead_per_khead_divmod)
{
};

template <bool Seqlenk_mask=false, bool Causal_mask=false, bool Local_mask=false,
typename Engine, typename Layout>
CUTLASS_DEVICE
void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block) const {
static_assert(!(Causal_mask && Local_mask), "Cannot be both causal and local");
static_assert(Layout::rank == 3, "Only support 3D Tensor");
if (!Seqlenk_mask && !Causal_mask && !Local_mask) { return; }

auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

Tensor cS = cute::make_identity_tensor(Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
Tensor tScS = thread_mma.partition_C(cS);
Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tSrS.layout()));
Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tScS.layout()));
Tensor t0ScS = thread0_mma.partition_C(cS);
Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(t0ScS.layout()));


int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));
int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
if constexpr (!Causal_mask && !Local_mask) {
if constexpr (Seqlenk_mask) {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= seqlenk_col_limit) {
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
} else {
if constexpr (!SwapAB) {

static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(!PackGQA || CUTE_STATIC_V(size<0>(tSrS_rowcol)) <= kMmaThreadsPerRow);
int mma_m_idx;

if constexpr (PackGQA) {
mma_m_idx = qhead_per_khead_divmod.divide(m_block * kBlockM + get<Row>(tScS_rowcol(thread_idx % kMmaThreadsPerRow, _0{})));
}
int const causal_row_offset = 1 + seqlen_k - n_block * kBlockN - seqlen_q - thread_col_offset;
if constexpr (Causal_mask) {
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = !PackGQA
? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
:  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
int const col_limit_right = !Seqlenk_mask
? row_idx + causal_row_offset
: __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
int const local_row_offset_right = causal_row_offset + window_size_right;
int const local_row_offset_left = causal_row_offset - 1 - window_size_left;
int const col_limit_sink = sink_token_length - n_block * kBlockN;
bool const fmk_ok = attention_chunk_divmod.divisor == 0 && sink_token_length == 0 && n_block >= 0;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = !PackGQA
? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
:  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
int col_limit_right = !Seqlenk_mask
? row_idx + local_row_offset_right
: __viaddmin_s32(row_idx, local_row_offset_right, seqlenk_col_limit);
int col_limit_left = row_idx + local_row_offset_left;
if (attention_chunk_divmod.divisor > 0) {
int col_limit_left_chunk = flash::round_down(attention_chunk_divmod, row_idx + seqlen_k - seqlen_q) - n_block * kBlockN - thread_col_offset;
col_limit_left = std::max(col_limit_left, col_limit_left_chunk);
col_limit_right = std::min(col_limit_right, col_limit_left_chunk + attention_chunk_divmod.divisor);
}
if (fmk_ok) {
constexpr int kNCol = decltype(size<1>(tSrS_rowcol))::value;
bool fmk_layout = (kNCol % 2 == 0) && (kNCol / 2 <= 31);
#pragma unroll
for (int n = 0; n < kNCol; ++n) { fmk_layout &= int(get<Col>(t0ScS_rowcol(m, n))) == 8 * (n / 2) + (n % 2); }
if (fmk_layout) {
auto fmk_bits = [](int lo, int hi) -> uint32_t {
lo = max(lo, 0); hi = min(hi, kNCol / 2);
return hi > lo ? (((1u << hi) - 1u) & ~((1u << lo) - 1u)) : 0u;
};

uint32_t const fmk_e = fmk_bits((col_limit_left + 7) >> 3, (col_limit_right + 7) >> 3);
uint32_t const fmk_o = fmk_bits((col_limit_left + 6) >> 3, (col_limit_right + 6) >> 3);
#pragma unroll
for (int n = 0; n < kNCol; ++n) {
uint32_t const fmk_b = (n & 1) ? fmk_o : fmk_e;
if (!((fmk_b >> (n / 2)) & 1u)) { tSrS_rowcol(m, n) = -INFINITY; }
}
} else {
uint32_t const fmk_w = uint32_t(max(col_limit_right - col_limit_left, 0));
#pragma unroll
for (int n = 0; n < kNCol; ++n) {
int const col_idx = int(get<Col>(t0ScS_rowcol(m, n)));
if (!(uint32_t(col_idx - col_limit_left) < fmk_w)) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col_idx = int(get<Col>(t0ScS_rowcol(m, n)));
if (col_idx >= col_limit_right || (col_idx < col_limit_left && col_idx >= col_limit_sink)) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
}
} else {

int const thread_row_offset = get<Row>(tScS_rowcol(_0{}, _0{}));
int const causal_row_offset = seqlenk_col_limit - seqlen_q + m_block * kBlockM + thread_row_offset;
if constexpr (Causal_mask) {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));


int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
if (int(get<Row>(t0ScS_rowcol(m, _0{}))) < row_limit_top) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
int const col_limit_sink = sink_token_length - n_block * kBlockN - thread_col_offset;
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));


int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset - window_size_right;
int const row_limit_bot = col0 < col_limit_sink ? kBlockM : col0 - causal_row_offset + window_size_left;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = int(get<Row>(t0ScS_rowcol(m, _0{})));
if (row_idx < row_limit_top || row_idx > row_limit_bot) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
}
}
};

};

template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct SparseMask {
static constexpr int kNumInt32PerBlock = (kBlockN + 31) / 32;

int const thread_idx;
int const seqlen_q, seqlen_k;
int const max_k_blocks;
cutlass::FastDivmod const qhead_per_khead_divmod;

CUTLASS_DEVICE
SparseMask(const int thread_idx, const int seqlen_q, const int seqlen_k,
int const max_k_blocks,
cutlass::FastDivmod const qhead_per_khead_divmod
)
: thread_idx(thread_idx)
, seqlen_q(seqlen_q)
, seqlen_k(seqlen_k)
, max_k_blocks(max_k_blocks)
, qhead_per_khead_divmod(qhead_per_khead_divmod)
{
}








template <bool Seqlenk_mask=false, typename Engine, typename Layout>
CUTLASS_DEVICE
void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block,
uint32_t const* __restrict__ smem_mask_ptr) const {

auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
auto thread0_mma = TiledMma{}.get_thread_slice(_0{});
static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

Tensor cS = cute::make_identity_tensor(Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
Tensor tScS = thread_mma.partition_C(cS);
Tensor t0ScS = thread0_mma.partition_C(cS);
Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tSrS.layout()));
Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tScS.layout()));
Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(t0ScS.layout()));

static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});



int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));
int const quad_lane = thread_col_offset / 2;


int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;

const bool is_block_safe = n_block < max_k_blocks;

#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int local_row = get<Row>(tScS_rowcol(m, _0{}));

int global_row_idx;
if constexpr (!PackGQA) {
global_row_idx = local_row + m_block * kBlockM;
} else {
int mma_m_idx = qhead_per_khead_divmod.divide(m_block * kBlockM + local_row);
global_row_idx = __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
}

bool const is_row_safe = (global_row_idx < seqlen_q) && is_block_safe;
if (!is_row_safe) {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
tSrS_rowcol(m, n) = -INFINITY;
}
continue;
}

if constexpr (kBlockN == 128) {


uint32_t const mask_word = smem_mask_ptr[local_row * 4 + quad_lane];

#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {

bool const mask_bit = (mask_word >> n) & 1;

if constexpr (Seqlenk_mask) {

int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
bool const is_valid = col0 < seqlenk_col_limit;
bool const final_keep = is_valid && mask_bit;
if (!final_keep) {
tSrS_rowcol(m, n) = -INFINITY;
}
} else {
if (!mask_bit) {
tSrS_rowcol(m, n) = -INFINITY;
}
}
}
} else if constexpr (kBlockN == 64) {


int const word_idx = quad_lane / 2;
int const half_idx = quad_lane % 2;
uint32_t const full_word = smem_mask_ptr[local_row * 2 + word_idx];
uint32_t const mask_word = half_idx ? (full_word >> 16) : full_word;

#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {

bool const mask_bit = (mask_word >> n) & 1;

if constexpr (Seqlenk_mask) {
int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
bool const is_valid = col0 < seqlenk_col_limit;
bool const final_keep = is_valid && mask_bit;
if (!final_keep) {
tSrS_rowcol(m, n) = -INFINITY;
}
} else {
if (!mask_bit) {
tSrS_rowcol(m, n) = -INFINITY;
}
}
}
} else {


#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const token_in_block = int(get<Col>(tScS_rowcol(m, n)));
int const word_idx = token_in_block / 32;
int const bit_idx = token_in_block % 32;

bool const mask_bit = (smem_mask_ptr[local_row * kNumInt32PerBlock + word_idx] >> bit_idx) & 1;

if constexpr (Seqlenk_mask) {
bool const is_valid = (n_block * kBlockN + token_in_block < seqlen_k);
bool const final_keep = is_valid && mask_bit;
if (!final_keep) {
tSrS_rowcol(m, n) = -INFINITY;
}
} else {
if (!mask_bit) {
tSrS_rowcol(m, n) = -INFINITY;
}
}
}
}
}
}
};

}
""",
    'named_barrier.hpp': r"""



#pragma once

#include "cutlass/arch/barrier.h"

namespace flash {






CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, uint32_t barrier_id_) {
static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}

CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}

CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, uint32_t barrier_id_) {
static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}

CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}





enum class FwdNamedBarriers {
QueryEmpty = 0,
WarpSchedulerWG1 = 1,
WarpSchedulerWG2 = 2,
WarpSchedulerWG3 = 3,
AppendKV = 4,
QueryRotated = 5,
PFull = 6,
PEmpty = 7,
};

enum class BwdNamedBarriers {
KVEmpty = 0,
PdS = 1,
dQEmptyWG1 = 2,
dQEmptyWG2 = 3,
dQEmptyWG3 = 4,
dQFullWG1 = 5,
dQFullWG2 = 6,
dQFullWG3 = 7,
};

}
""",
    'pack_gqa.h': r"""



#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockM, int kHeadDim, int NumThreads, typename Element>
struct PackGQAManager {

static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static constexpr int kGmemElemsPerStore = kGmemElemsPerLoad;
static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");



static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");


static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
using GmemLayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using GmemTiledCopyQCpAsync = decltype(
make_tiled_copy(GmemCopyAtomCpAsync{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));










using GmemTiledCopyO = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));

template <int NumThreadsPerRow=kGmemThreadsPerRow, typename Engine, typename Layout, typename TensorC>
CUTLASS_DEVICE
static auto
compute_ptr(Tensor<Engine, Layout> &tensor, TensorC const &tRows,
cutlass::FastDivmod const &qhead_per_khead_divmod, int const thread_idx, int const m_block) {

static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size(tRows)), NumThreadsPerRow);
using TensorType = typename Engine::value_type;
Tensor tPrPtr = make_tensor<TensorType const*>(Shape<Int<NumPtrPerThread>>{});
#pragma unroll
for (int i = 0; i < NumPtrPerThread; ++i) {
int const row = i * NumThreads + get<0>(tRows(thread_idx % NumThreadsPerRow));
int const idx = m_block * kBlockM + row;
int m_idx, h_idx;
m_idx = qhead_per_khead_divmod.divmod(h_idx, idx);
tPrPtr[i] = &tensor(make_coord(make_coord(h_idx, m_idx)));
}
return tPrPtr;
}


template <typename TensormQ, typename TensorsQ>
CUTLASS_DEVICE
static void
load_Q(TensormQ const &mQ,
TensorsQ &sQ,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_q, int const m_block
)
{
GmemTiledCopyQCpAsync gmem_tiled_copy_Q_cp_async;

auto gmem_thr_copy_Q_cp_async = gmem_tiled_copy_Q_cp_async.get_thread_slice(thread_idx);
Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
Tensor tQcQ = gmem_thr_copy_Q_cp_async.partition_S(cQ);
Tensor tQsQ = gmem_thr_copy_Q_cp_async.partition_D(sQ);




Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
#pragma unroll
for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < size<1>(mQ); }



Tensor mQ_0 = mQ(_, _0{});
Tensor tQcQ_row = tQcQ(_0{}, _, _0{});
Tensor tPrQPtr = compute_ptr(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tQsQ); ++m) {
int idx = m_block * kBlockM + get<0>(tQcQ(_0{}, m, _0{}));
Element const* q_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrQPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
if (idx < seqlen_q * qhead_per_khead) {

Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
#pragma unroll
for (int k = 0; k < size<2>(tQsQ); ++k) {
int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;


cute::copy(gmem_tiled_copy_Q_cp_async.with(tQpQ(k)), mQ_cur_copy(_, ki), tQsQ(_, m, k));
}
}
}
};

template <typename TensormLSE, typename TensorsLSE, typename TiledMma>
CUTLASS_DEVICE
static void
store_LSE(TensormLSE &mLSE,
TensorsLSE const &tLSErLSE,
TiledMma tiled_mma,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma.partition_C(caccO);
Tensor taccOcO_row = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()))(_, _0{});
CUTE_STATIC_ASSERT_V(size(tLSErLSE) == size(taccOcO_row));


static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(CUTE_STATIC_V(size(tLSErLSE)) <= kMmaThreadsPerRow);
static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);

Tensor tPrLSEPtr = compute_ptr<kMmaThreadsPerRow>(mLSE, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
static_assert(CUTE_STATIC_V(size(tPrLSEPtr)) == 1);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int mi = 0; mi < size(tLSErLSE); ++mi) {
int const row = m_block * kBlockM + get<0>(taccOcO_row(mi));
float* ptr_LSE_cur = reinterpret_cast<float*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrLSEPtr[0]), mi % kMmaThreadsPerRow, kMmaThreadsPerRow));
if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o * qhead_per_khead) {
*ptr_LSE_cur = tLSErLSE(mi);
}
}
};

template <typename TensormO, typename TensorrO>
CUTLASS_DEVICE
static void
store_O(TensormO &mO,
TensorrO const &tOrO,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < size<1>(mO); }



Tensor mO_0 = mO(_, _0{});
Tensor tOcO_row = tOcO(_0{}, _, _0{});
Tensor tPrOPtr = compute_ptr(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tOrO); ++m) {
int idx = m_block * kBlockM + get<0>(tOcO(_0{}, m, _0{}));
Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
if (idx < seqlen_o * qhead_per_khead) {
Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStore>>{});
#pragma unroll
for (int k = 0; k < size<2>(tOrO); ++k) {
int ki = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerStore;
if (tOpO(k)) {
cute::copy(gmem_tiled_copy_O, tOrO(_, m, k), mO_cur_copy(_, ki));
}
}
}
}
};

template <typename TensormO, typename TensorrO, typename TiledMma>
CUTLASS_DEVICE
static void
store_O_direct(TensormO &mO,
TensorrO const &tOrO,
TiledMma tiled_mma,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
static constexpr int kGmemElemsPerStoreDirect = 2;
cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element> gmem_copy_direct;

Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});

Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma.partition_C(caccO);
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);


static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);



Tensor mO_0 = mO(_, _0{});
Tensor tPrOPtr = compute_ptr<kMmaThreadsPerRow>(mO_0, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
static_assert(CUTE_STATIC_V(size(tPrOPtr)) == 1);

int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tOrO_copy); ++m) {
int row = m_block * kBlockM + get<0>(taccOcO_row(m));
Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr[0]), m % kMmaThreadsPerRow, kMmaThreadsPerRow));
if (row < seqlen_o * qhead_per_khead) {
Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStoreDirect>>{});
#pragma unroll
for (int k = 0; k < size<2>(tOrO_copy); ++k) {
int col = get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect));
if (col < size<1>(mO)) {
cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), mO_cur_copy(_, col / kGmemElemsPerStoreDirect));
}
}
}
}
};

};

}
""",
    'paged_kv.h': r"""



#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false, int LoadsPerRow_LB=1>
struct PagedKVManager {







static constexpr bool SameHeadDim = (kHeadDim == kHeadDimV);
static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);


static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");



static_assert(kHeadDimGCD % LoadsPerRow_LB == 0, "Headdim and HeaddimV must be a multiple of LoadsPerRow_LB");
static constexpr int kBytePerRow = kHeadDimGCD / LoadsPerRow_LB * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");


static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
using GmemLayoutAtomKVCpAsync = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using GmemTiledCopyKVCpAsync = decltype(
make_tiled_copy(GmemCopyAtomCpAsync{},
GmemLayoutAtomKVCpAsync{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using GmemTiledCopyKVStore = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtomKVCpAsync{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

using ShapeKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
using StrideKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
using ShapePageTable = cute::Shape<int32_t, int32_t>;
using StridePageTable = cute::Stride<int64_t, _1>;

using TensorPageTable = decltype(make_tensor(make_gmem_ptr(static_cast<int const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int(0), _));
using TensorKV = decltype(make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeKV{}, StrideKV{})(_, _, int(0), _));
using GmemThrCopyKVCpAsync = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)));
using TensortKcK = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{})));
using TensortKpK = decltype(make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{}));
using TensortVcV = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{})));
using TensortVpV = decltype(make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{}));







static_assert(CUTE_STATIC_V(size<1>(TensortKcK{})) == CUTE_STATIC_V(size<1>(TensortVcV{})));
static constexpr int kPageEntryPerThread = cute::ceil_div(size<1>(TensortKcK{}), kGmemThreadsPerRow);
using TensorPageOffset = decltype(make_tensor<cute::tuple<int, int>>(Shape<Int<kPageEntryPerThread>>{}));
using TensorKVPtr = decltype(make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{}));

GmemTiledCopyKVCpAsync gmem_tiled_copy_kv;
cutlass::FastDivmod const &page_size_divmod;
cutlass::FastDivmod const &blockN_per_page_size_divmod;
int const thread_idx;
int const seqlen_k;
int const leftpad_k;
int const* const ptr_page_table;
GmemThrCopyKVCpAsync const gmem_thr_copy_kv;
TensorPageTable mPageTable;
TensorKV mK_paged, mV_paged;
TensortKpK tKpK;
TensortVpV tVpV;
TensorPageOffset tPrPageOffset;
TensorKVPtr tPrVPtr;
int bidb_kv_idx, bidb_kv_idx_prev, n_block_idx, n_block_idx_prev;

CUTLASS_DEVICE
PagedKVManager(int const* const ptr_page_table_,
ShapePageTable const &shape_pagetable, StridePageTable const &stride_pagetable,
Element* const ptr_K, ShapeKV const &shape_K, StrideKV const &stride_K,
Element* const ptr_V, int const headdim_v, StrideKV const &stride_V,
cutlass::FastDivmod const &page_size_divmod,
cutlass::FastDivmod const &blockN_per_page_size_divmod,
int const bidb, int const bidh, int const thread_idx, int const seqlen_k, int const leftpad_k,
int bidb_kv_idx
)
: page_size_divmod(page_size_divmod)
, blockN_per_page_size_divmod(blockN_per_page_size_divmod)
, thread_idx(thread_idx)
, seqlen_k(seqlen_k)
, leftpad_k(leftpad_k)
, ptr_page_table(ptr_page_table_)
, gmem_thr_copy_kv(gmem_tiled_copy_kv.get_thread_slice(thread_idx))
, bidb_kv_idx(bidb_kv_idx)
, bidb_kv_idx_prev(bidb_kv_idx)

{
mPageTable = make_tensor(make_gmem_ptr(ptr_page_table), shape_pagetable, stride_pagetable)(bidb, _);
mK_paged = make_tensor(make_gmem_ptr(ptr_K), shape_K, stride_K)(_, _, bidh, _);
auto shape_V = make_shape(get<0>(shape_K), headdim_v, get<2>(shape_K), get<3>(shape_K));
mV_paged = make_tensor(make_gmem_ptr(ptr_V), shape_V, stride_V)(_, _, bidh, _);
tKpK = make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{});
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});
Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
#pragma unroll
for (int k = 0; k < size<1>(tKpK); ++k) { tKpK(_0{}, k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(shape_K); }
Tensor tVpV_ = make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{});
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});
Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
#pragma unroll
for (int k = 0; k < size<1>(tVpV_); ++k) { tVpV_(_0{}, k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }
tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
};

template <bool Seqlenk_mask=false, bool First_iter=false>
CUTLASS_DEVICE
void load_page_table(const int n_block) {




#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
int const row_idx = n_block * kBlockN + row;
int page_idx, page_offset;
page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);


int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
tPrPageOffset[i] = {page, page_offset};

}
if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr(); }
};

template <bool First_iter=false>
CUTLASS_DEVICE
void load_page_table_TMA(const int n_block) {

if (ptr_page_table) {
bidb_kv_idx = mPageTable[blockN_per_page_size_divmod.divmod(n_block_idx, n_block)];
} else {
n_block_idx = n_block;
}
if constexpr (First_iter && !KV_Same_Iter) {
bidb_kv_idx_prev = bidb_kv_idx;
n_block_idx_prev = n_block_idx;
}
};

CUTLASS_DEVICE
cute::tuple<int, int> get_indices_for_K_TMA() {
return {n_block_idx, bidb_kv_idx};
};

CUTLASS_DEVICE
cute::tuple<int, int> get_indices_for_V_TMA() {
if constexpr (KV_Same_Iter) {
return {n_block_idx, bidb_kv_idx};
} else {
cute::tuple<int, int> const indices = {n_block_idx_prev, bidb_kv_idx_prev};
bidb_kv_idx_prev = bidb_kv_idx;
n_block_idx_prev = n_block_idx;
return indices;
}
};

CUTLASS_DEVICE
TensorKVPtr compute_K_ptr() {
Tensor tPrKPtr = make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{});
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
auto [page, page_offset] = tPrPageOffset[i];
tPrKPtr[i] = &mK_paged(page_offset, _0{}, page);
}
return tPrKPtr;
};

CUTLASS_DEVICE
void compute_V_ptr() {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
auto [page, page_offset] = tPrPageOffset[i];
tPrVPtr[i] = &mV_paged(page_offset, _0{}, page);
}
};

template <bool Seqlenk_mask=false, typename TensorK>
CUTLASS_DEVICE
void load_K(const int n_block, TensorK &&sK) {

static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

Tensor tPrKPtr = compute_K_ptr();


auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor tKsK = gmem_thr_copy_kv.partition_D(sK);
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});

Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);



int const seqlenk_row_limit = -int(get<0>(tKcK(_0{}, _0{}, _0{}))) + (EvenN
? seqlen_k - n_block * kBlockN
: (!Seqlenk_mask ? kBlockN : std::min(seqlen_k - n_block * kBlockN, kBlockN)));
#pragma unroll
for (int m = 0; m < size<1>(tKsK); ++m) {
bool const should_load = EvenN
? (!Seqlenk_mask || get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit)
: get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
Element const* k_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tKsK); ++k) {
int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(gmem_tiled_copy_kv.with(tKpK(_0{}, k)), mK_paged_cur_copy(_, ki), tKsK(_, m, k));
}
}
}
};

template <bool Seqlenk_mask=false, typename TensorV>
CUTLASS_DEVICE
void load_V(const int n_block, TensorV &&sV) {

static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

if constexpr (KV_Same_Iter) { compute_V_ptr(); }

auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor tVsV = gmem_thr_copy_kv.partition_D(sV);
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});

Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);

int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tVsV); ++m) {




if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
bool const should_load = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
Element const* v_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
#pragma unroll
for (int k = 0; k < size<2>(tVsV); ++k) {
int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(gmem_tiled_copy_kv.with(tVpV(_0{}, k) && should_load), mV_paged_cur_copy(_, ki), tVsV(_, m, k));
}
}
}
if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
};

template <typename TensorK>
CUTLASS_DEVICE
void store_K(const int n_block, TensorK &&tKrK) {
Tensor tPrKPtr = compute_K_ptr();


auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});

Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);

GmemTiledCopyKVStore gmem_tiled_copy_kv_store;



int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tKcK(_0{}, _0{}, _0{}));

#pragma unroll
for (int m = 0; m < size<1>(tKrK); ++m) {
bool const should_load = get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tKrK); ++k) {
int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
if (tKpK(_0{}, k)) {
cute::copy(gmem_tiled_copy_kv_store, tKrK(_, m, k), mK_paged_cur_copy(_, ki));
}
}
}
}
};

template <typename TensorV>
CUTLASS_DEVICE
void store_V(const int n_block, TensorV &&tVrV) {
if constexpr (KV_Same_Iter) { compute_V_ptr(); }

auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});

Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);

GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tVcV(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tVrV); ++m) {
bool const should_load = get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
Element* v_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tVrV); ++k) {
int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
if (tVpV(_0{}, k)) {
cute::copy(gmem_tiled_copy_kv_store, tVrV(_, m, k), mV_paged_cur_copy(_, ki));
}
}
}
}
if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
};


};

}
""",
    'rotary.h': r"""



#pragma once

#include <cute/tensor.hpp>

#include "utils.h"

namespace flash {

using namespace cute;



template <typename Engine1, typename Layout1, typename Engine2, typename Layout2>
CUTLASS_DEVICE void
apply_rotary_interleaved(Tensor<Engine1, Layout1> &rK,
Tensor<Engine2, Layout2> const &rCos,
Tensor<Engine2, Layout2> const &rSin) {
CUTE_STATIC_ASSERT_V(rank(rK) == _1{});
CUTE_STATIC_ASSERT_V(rank(rCos) == _1{});
CUTE_STATIC_ASSERT_V(rank(rSin) == _1{});
CUTE_STATIC_ASSERT_V(size<0>(rCos) == size<0>(rSin));
static_assert(decltype(size<0>(rK))::value == decltype(size<0>(rCos))::value * 2);
static_assert(decltype(size<0>(rCos))::value % 2 == 0);
Tensor K_fp32 = make_tensor_like<float>(rK);
convert_type_out(rK, K_fp32);
Tensor cos_fp32 = make_tensor_like<float>(rCos);
convert_type_out(rCos, cos_fp32);
Tensor sin_fp32 = make_tensor_like<float>(rSin);
convert_type_out(rSin, sin_fp32);
#pragma unroll
for (int i = 0; i < size<0>(K_fp32) / 2; ++i) {
float real = K_fp32[2 * i] * cos_fp32[i] - K_fp32[2 * i + 1] * sin_fp32[i];
float imag = K_fp32[2 * i] * sin_fp32[i] + K_fp32[2 * i + 1] * cos_fp32[i];
K_fp32[2 * i] = real;
K_fp32[2 * i + 1] = imag;
}
convert_type_out(K_fp32, rK);
}



template <typename Engine1, typename Layout1, typename Engine2, typename Layout2>
CUTLASS_DEVICE void
apply_rotary_contiguous(Tensor<Engine1, Layout1> &rK_left,
Tensor<Engine1, Layout1> &rK_right,
Tensor<Engine2, Layout2> const &rCos,
Tensor<Engine2, Layout2> const &rSin) {
CUTE_STATIC_ASSERT_V(rank(rK_left) == _1{});
CUTE_STATIC_ASSERT_V(rank(rK_right) == _1{});
CUTE_STATIC_ASSERT_V(rank(rCos) == _1{});
CUTE_STATIC_ASSERT_V(rank(rSin) == _1{});
CUTE_STATIC_ASSERT_V(size<0>(rK_left) == size<0>(rK_right));
CUTE_STATIC_ASSERT_V(size<0>(rK_left) == size<0>(rCos));
CUTE_STATIC_ASSERT_V(size<0>(rCos) == size<0>(rSin));
static_assert(decltype(size<0>(rCos))::value % 2 == 0);
Tensor K_left_fp32 = make_tensor_like<float>(rK_left);
convert_type_out(rK_left, K_left_fp32);
Tensor K_right_fp32 = make_tensor_like<float>(rK_right);
convert_type_out(rK_right, K_right_fp32);
Tensor cos_fp32 = make_tensor_like<float>(rCos);
convert_type_out(rCos, cos_fp32);
Tensor sin_fp32 = make_tensor_like<float>(rSin);
convert_type_out(rSin, sin_fp32);
#pragma unroll
for (int i = 0; i < size<0>(K_left_fp32); ++i) {
float real = K_left_fp32[i] * cos_fp32[i] - K_right_fp32[i] * sin_fp32[i];
float imag = K_left_fp32[i] * sin_fp32[i] + K_right_fp32[i] * cos_fp32[i];
K_left_fp32[i] = real;
K_right_fp32[i] = imag;
}
convert_type_out(K_left_fp32, rK_left);
convert_type_out(K_right_fp32, rK_right);
}



template <int kBlockMN, int kHeadDim, int NumThreads, typename Element, bool FixedPosition=false>
struct Rotary {

static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");





static constexpr int kBytePerHalfRow = kHeadDim / 2 * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");

static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");

using LayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using TiledCopyQK = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
LayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using GmemTiledCopyRotary = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<64>, Element>{},
LayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad / 2>>>{}));
using GmemTiledCopyRotaryCont = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
LayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

using ShapeRotary = cute::Shape<int32_t, int32_t>;
using StrideRotary = cute::Stride<int64_t, _1>;

using GmemThrCopyRotary = decltype(GmemTiledCopyRotary{}.get_thread_slice(int(0)));
using GmemThrCopyRotaryCont = decltype(GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)));
using TensortRcR = decltype(GmemTiledCopyRotary{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{})));
using TensortRpR = decltype(make_tensor<bool>(make_shape(size<2>(TensortRcR{}))));
using TensortRcRCont = decltype(GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{})));
using TensortRpRCont = decltype(make_tensor<bool>(make_shape(size<2>(TensortRcRCont{}))));
using TensormR = decltype(make_tensor(
make_gmem_ptr((Element const*)nullptr),
ShapeRotary{},
make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{})));
using TensortRgR = decltype(
GmemTiledCopyRotary{}.get_thread_slice(int(0)).partition_S(make_tensor(
make_gmem_ptr((Element const*)nullptr),
make_shape(Int<kBlockMN>{}, Int<kHeadDim / 2>{}, int(0)),
make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{}, cute::conditional_return<FixedPosition>(_0{}, int64_t(0))))));
using TensortRgRCont = decltype(
GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)).partition_S(make_tensor(
make_gmem_ptr((Element const*)nullptr),
make_shape(Int<kBlockMN>{}, Int<kHeadDim / 2>{}, int(0)),
make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{}, cute::conditional_return<FixedPosition>(_0{}, int64_t(0))))));

GmemTiledCopyRotary gmem_tiled_copy_rotary;
GmemTiledCopyRotaryCont gmem_tiled_copy_rotary_cont;
bool const is_rotary_interleaved;
int const rotary_dim;
int const thread_idx;
int const max_seqlen;
GmemThrCopyRotary const gmem_thr_copy_rotary;
GmemThrCopyRotaryCont const gmem_thr_copy_rotary_cont;
TensortRpR tRpR;
TensortRpRCont tRpRCont;
TensormR mCos, mSin;
TensortRgR tRgCos, tRgSin;
TensortRgRCont tRgCosCont, tRgSinCont;

CUTLASS_DEVICE
Rotary(Element const* const ptr_rotary_cos, ShapeRotary const &shape_rotary, StrideRotary const &stride_rotary_cos_,
Element const* const ptr_rotary_sin, StrideRotary const &stride_rotary_sin_,
bool const is_rotary_interleaved, int const thread_idx, int const max_seqlen, int const start_idx)
: is_rotary_interleaved(is_rotary_interleaved)
, rotary_dim(get<1>(shape_rotary) * 2)
, thread_idx(thread_idx)
, max_seqlen(max_seqlen)
, gmem_thr_copy_rotary(gmem_tiled_copy_rotary.get_thread_slice(thread_idx))
, gmem_thr_copy_rotary_cont(gmem_tiled_copy_rotary_cont.get_thread_slice(thread_idx))

{
auto stride_rotary_cos = make_stride(cute::conditional_return<!FixedPosition>(get<0>(stride_rotary_cos_), _0{}), get<1>(stride_rotary_cos_));
auto stride_rotary_sin = make_stride(cute::conditional_return<!FixedPosition>(get<0>(stride_rotary_sin_), _0{}), get<1>(stride_rotary_sin_));
mCos = make_tensor(make_gmem_ptr(ptr_rotary_cos + start_idx * get<0>(stride_rotary_cos_)), shape_rotary, stride_rotary_cos);
mSin = make_tensor(make_gmem_ptr(ptr_rotary_sin + start_idx * get<0>(stride_rotary_sin_)), shape_rotary, stride_rotary_sin);
Tensor gCos = local_tile(mCos, Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}, make_coord(_, _0{}));
Tensor gSin = local_tile(mSin, Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}, make_coord(_, _0{}));
tRgCos = gmem_thr_copy_rotary.partition_S(gCos);
tRgSin = gmem_thr_copy_rotary.partition_S(gSin);
tRgCosCont = gmem_thr_copy_rotary_cont.partition_S(gCos);
tRgSinCont = gmem_thr_copy_rotary_cont.partition_S(gSin);
Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});
Tensor tRcR = gmem_thr_copy_rotary.partition_D(cR);
tRpR = make_tensor<bool>(make_shape(size<2>(tRcR)));
#pragma unroll
for (int k = 0; k < size(tRpR); ++k) { tRpR(k) = get<1>(tRcR(_0{}, _0{}, k)) < get<1>(shape_rotary); }
Tensor tRcRCont = gmem_thr_copy_rotary_cont.partition_D(cR);
tRpRCont = make_tensor<bool>(make_shape(size<2>(tRcRCont)));
#pragma unroll
for (int k = 0; k < size(tRpRCont); ++k) { tRpRCont(k) = get<1>(tRcRCont(_0{}, _0{}, k)) < get<1>(shape_rotary); }
};

template <bool kInterleaved=true>
CUTLASS_DEVICE
auto load_cos_sin(int const block) {
using GmemTiledCopyRo = std::conditional_t<kInterleaved, GmemTiledCopyRotary, GmemTiledCopyRotaryCont>;
auto gmem_thr_copy_ro = cute::conditional_return<kInterleaved>(gmem_thr_copy_rotary, gmem_thr_copy_rotary_cont);
Tensor tRpRCur = cute::conditional_return<kInterleaved>(tRpR, tRpRCont);
Tensor tRgCosCur = cute::conditional_return<kInterleaved>(tRgCos, tRgCosCont)(_, _, _, block);
Tensor tRgSinCur = cute::conditional_return<kInterleaved>(tRgSin, tRgSinCont)(_, _, _, block);

Tensor tRrCos = make_tensor_like(tRgCosCur);
Tensor tRrSin = make_tensor_like(tRgSinCur);
Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});
Tensor tRcR = gmem_thr_copy_ro.partition_D(cR);

#pragma unroll
for (int m = 0; m < (!FixedPosition ? size<1>(tRrCos) : 1); ++m) {
if (get<0>(tRcR(_0{}, m, _0{})) < std::min(max_seqlen - block * kBlockMN, kBlockMN)) {
#pragma unroll
for (int k = 0; k < size<2>(tRrCos); ++k) {
if (tRpRCur(k)) {
cute::copy(GmemTiledCopyRo{}, tRgCosCur(_, m, k), tRrCos(_, m, k));
cute::copy(GmemTiledCopyRo{}, tRgSinCur(_, m, k), tRrSin(_, m, k));
}
}
}
}
return cute::make_tuple(tRrCos, tRrSin);;
}

template <bool kInterleaved=true>
CUTLASS_DEVICE
auto load_cos_sin_packgqa(int const block, cutlass::FastDivmod const &qhead_per_khead_divmod) {
static constexpr int kGmemElemsPerLoadCur = kInterleaved ? kGmemElemsPerLoad / 2 : kGmemElemsPerLoad;
using GmemTiledCopyRo = std::conditional_t<kInterleaved, GmemTiledCopyRotary, GmemTiledCopyRotaryCont>;
auto gmem_thr_copy_ro = cute::conditional_return<kInterleaved>(gmem_thr_copy_rotary, gmem_thr_copy_rotary_cont);
Tensor tRpRCur = cute::conditional_return<kInterleaved>(tRpR, tRpRCont);

Tensor tRrCos = make_tensor_like(cute::conditional_return<kInterleaved>(tRgCos, tRgCosCont)(_, _, _, _0{}));
Tensor tRrSin = make_tensor_like(cute::conditional_return<kInterleaved>(tRgSin, tRgSinCont)(_, _, _, _0{}));
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});
Tensor tRcR = gmem_thr_copy_ro.partition_D(cR);





static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size<1>(tRrCos)), kGmemThreadsPerRow);
Tensor tPrCosPtr = make_tensor<Element const*>(Shape<Int<NumPtrPerThread>>{});
Tensor tPrSinPtr = make_tensor<Element const*>(Shape<Int<NumPtrPerThread>>{});
#pragma unroll
for (int i = 0; i < NumPtrPerThread; ++i) {
int const row = i * NumThreads + get<0>(tRcR(_0{}, thread_idx % kGmemThreadsPerRow, _0{}));
int const idx = block * kBlockMN + row;
int row_actual = qhead_per_khead_divmod.divide(idx);
tPrCosPtr[i] = &mCos(row_actual, _0{});
tPrSinPtr[i] = &mSin(row_actual, _0{});
}

#pragma unroll
for (int m = 0; m < (!FixedPosition ? size<1>(tRgCos) : 1); ++m) {
int const idx = block * kBlockMN + get<0>(tRcR(_0{}, m, _0{}));
Element const* cos_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrCosPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
Element const* sin_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrSinPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
if (idx < max_seqlen * qhead_per_khead) {
Tensor mCos_copy = cute::tiled_divide(make_tensor(make_gmem_ptr(cos_ptr), Shape<Int<kHeadDim / 2>>{}),
Shape<Int<kGmemElemsPerLoadCur>>{});
Tensor mSin_copy = cute::tiled_divide(make_tensor(make_gmem_ptr(sin_ptr), Shape<Int<kHeadDim / 2>>{}),
Shape<Int<kGmemElemsPerLoadCur>>{});
#pragma unroll
for (int k = 0; k < size<2>(tRgCos); ++k) {
int const ki = get<1>(tRcR(_0{}, _0{}, k)) / (kGmemElemsPerLoadCur);
if (tRpRCur(k)) {
cute::copy(GmemTiledCopyRo{}, mCos_copy(_, ki), tRrCos(_, m, k));
cute::copy(GmemTiledCopyRo{}, mSin_copy(_, ki), tRrSin(_, m, k));
}
}
}
}
return cute::make_tuple(tRrCos, tRrSin);
}

template <typename TensorsQ, typename TensortRrR>
CUTLASS_DEVICE
void
apply_Q_interleaved(TensorsQ &sQ,
TensortRrR const &tRrCos,
TensortRrR const &tRrSin,
int const m_block, int const qhead_per_khead=1)
{
TiledCopyQK tiled_copy_q;
auto gmem_thr_copy_q = tiled_copy_q.get_thread_slice(thread_idx);
Tensor tQsQ = gmem_thr_copy_q.partition_S(sQ);
Tensor tQcQ = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim>>{}));

CUTE_STATIC_ASSERT_V(rank(tQsQ) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrCos) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrSin) == _3{});
CUTE_STATIC_ASSERT_V(size<1>(tQsQ) == size<1>(tRrCos));
CUTE_STATIC_ASSERT_V(size<2>(tQsQ) == size<2>(tRrCos));
CUTE_STATIC_ASSERT_V(size<1>(tQsQ) == size<1>(tRrSin));
CUTE_STATIC_ASSERT_V(size<2>(tQsQ) == size<2>(tRrSin));
CUTE_STATIC_ASSERT_V(size<0>(tRrCos) == size<0>(tRrSin));
static_assert(decltype(size<0>(tQsQ))::value == decltype(size<0>(tRrCos))::value * 2);
static_assert(decltype(size<0>(tRrCos))::value % 2 == 0);

#pragma unroll
for (int m = 0; m < size<1>(tQsQ); ++m) {
if (get<0>(tQcQ(_0{}, m, _0{})) < std::min(max_seqlen * qhead_per_khead - m_block * kBlockMN, kBlockMN)) {
#pragma unroll
for (int k = 0; k < size<2>(tQsQ); ++k) {
if (tRpR(k)) {
Tensor rQ = make_fragment_like(tQsQ(_, m, k));
cute::copy(tiled_copy_q, tQsQ(_, m, k), rQ);
apply_rotary_interleaved(rQ, tRrCos(_, m, k), tRrSin(_, m, k));
cute::copy(tiled_copy_q, rQ, tQsQ(_, m, k));
}
}
}
}
};

template <typename TensorsQ, typename TensortRrR>
CUTLASS_DEVICE
void
apply_Q_contiguous(TensorsQ &sQ,
TensortRrR const &tRrCosCont,
TensortRrR const &tRrSinCont,
int const m_block, int const qhead_per_khead=1)
{
TiledCopyQK tiled_copy_q;
auto gmem_thr_copy_q = tiled_copy_q.get_thread_slice(thread_idx);
Tensor sQ_copy = cute::tiled_divide(sQ, Shape<_1, Int<kGmemElemsPerLoad>>{});
Tensor tQcQ = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}));

CUTE_STATIC_ASSERT_V(rank(tQcQ) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrCosCont) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrSinCont) == _3{});
CUTE_STATIC_ASSERT_V(size<1>(tQcQ) == size<1>(tRrCosCont));
CUTE_STATIC_ASSERT_V(size<2>(tQcQ) == size<2>(tRrCosCont));
CUTE_STATIC_ASSERT_V(size<1>(tQcQ) == size<1>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<2>(tQcQ) == size<2>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<0>(tRrCosCont) == size<0>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<0>(tQcQ) == size<0>(tRrCosCont));
static_assert(decltype(size<0>(tRrCosCont))::value % 2 == 0);

#pragma unroll
for (int m = 0; m < size<1>(tQcQ); ++m) {
int const row = get<0>(tQcQ(_0{}, m, _0{}));
if (row < std::min(max_seqlen * qhead_per_khead - m_block * kBlockMN, kBlockMN)) {
#pragma unroll
for (int k = 0; k < size<2>(tQcQ); ++k) {
int const col = get<1>(tQcQ(_0{}, _0{}, k));
if (col < rotary_dim / 2) {
int const col_idx_left = col / kGmemElemsPerLoad;
int const col_idx_right = col / kGmemElemsPerLoad + rotary_dim / (2 * kGmemElemsPerLoad);
Tensor rQ_left = make_fragment_like(sQ_copy(_, row, col_idx_left));
cute::copy(tiled_copy_q, sQ_copy(_, row, col_idx_left), rQ_left);
Tensor rQ_right = make_fragment_like(rQ_left);
cute::copy(tiled_copy_q, sQ_copy(_, row, col_idx_right), rQ_right);
apply_rotary_contiguous(rQ_left, rQ_right, tRrCosCont(_, m, k), tRrSinCont(_, m, k));
cute::copy(tiled_copy_q, rQ_left, sQ_copy(_, row, col_idx_left));
cute::copy(tiled_copy_q, rQ_right, sQ_copy(_, row, col_idx_right));
}
}
}
}
};

template <bool PagedKVNonTMA=false, typename TensorsK, typename TensorgK, typename TensorpK, typename TensortRrR, typename TensorKPtr>
CUTLASS_DEVICE
void
apply_K_interleaved(TensorsK const &sK,
TensorgK &gK,
TensorpK const &tKpK,
TensortRrR const &tRrCos,
TensortRrR const &tRrSin,
TensorKPtr const &tPrKPtr,
int const n_block)
{
TiledCopyQK tiled_copy_k;
auto gmem_thr_copy_q = tiled_copy_k.get_thread_slice(thread_idx);
Tensor tKsK = gmem_thr_copy_q.partition_S(sK);
Tensor tKgK = gmem_thr_copy_q.partition_S(gK);
Tensor tKcK = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim>>{}));

CUTE_STATIC_ASSERT_V(rank(tKsK) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrCos) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrSin) == _3{});
CUTE_STATIC_ASSERT_V(size<1>(tKsK) == size<1>(tRrCos));
CUTE_STATIC_ASSERT_V(size<2>(tKsK) == size<2>(tRrCos));
CUTE_STATIC_ASSERT_V(size<1>(tKsK) == size<1>(tRrSin));
CUTE_STATIC_ASSERT_V(size<2>(tKsK) == size<2>(tRrSin));
CUTE_STATIC_ASSERT_V(size<0>(tRrCos) == size<0>(tRrSin));
static_assert(decltype(size<0>(tKsK))::value == decltype(size<0>(tRrCos))::value * 2);
static_assert(decltype(size<0>(tRrCos))::value % 2 == 0);
if constexpr (PagedKVNonTMA) {
static_assert(decltype(size(tPrKPtr))::value == cute::ceil_div(size<1>(tKcK), kGmemThreadsPerRow));
}

#pragma unroll
for (int m = 0; m < size<1>(tKsK); ++m) {
int const row = get<0>(tKcK(_0{}, m, _0{}));
auto mK_cur_copy = [&] {
if constexpr (PagedKVNonTMA) {
Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
return cute::tiled_divide(mK_cur, Shape<Int<kGmemElemsPerLoad>>{});
} else {
return nullptr;
}
}();
if (row < std::min(max_seqlen - n_block * kBlockMN, kBlockMN)) {
#pragma unroll
for (int k = 0; k < size<2>(tKsK); ++k) {
if (tKpK(k)) {
Tensor rK = make_fragment_like(tKsK(_, m, k));
cute::copy(tiled_copy_k, tKsK(_, m, k), rK);
if (tRpR(k)) { apply_rotary_interleaved(rK, tRrCos(_, m, k), tRrSin(_, m, k)); }
if constexpr (!PagedKVNonTMA) {
cute::copy(tiled_copy_k, rK, tKgK(_, m, k));
} else {
int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(tiled_copy_k, rK, mK_cur_copy(_, ki));
}
}
}
}
}
};

template <bool PagedKVNonTMA=false, typename TensorsK, typename TensorgK, typename TensorpK, typename TensortRrR, typename TensorKPtr>
CUTLASS_DEVICE
void
apply_K_contiguous(TensorsK const &sK,
TensorgK &gK,
TensorpK const &tKpK,
TensortRrR const &tRrCosCont,
TensortRrR const &tRrSinCont,
TensorKPtr const &tPrKPtr,
int const n_block, int const max_k)
{
TiledCopyQK tiled_copy_k;
auto gmem_thr_copy_q = tiled_copy_k.get_thread_slice(thread_idx);
Tensor sK_copy = cute::tiled_divide(sK, Shape<_1, Int<kGmemElemsPerLoad>>{});
Tensor gK_copy = cute::tiled_divide(gK, Shape<_1, Int<kGmemElemsPerLoad>>{});
Tensor tKcK = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}));

CUTE_STATIC_ASSERT_V(rank(tKcK) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrCosCont) == _3{});
CUTE_STATIC_ASSERT_V(rank(tRrSinCont) == _3{});
CUTE_STATIC_ASSERT_V(size<1>(tKcK) == size<1>(tRrCosCont));
CUTE_STATIC_ASSERT_V(size<2>(tKcK) == size<2>(tRrCosCont));
CUTE_STATIC_ASSERT_V(size<1>(tKcK) == size<1>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<2>(tKcK) == size<2>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<0>(tRrCosCont) == size<0>(tRrSinCont));
CUTE_STATIC_ASSERT_V(size<0>(tKcK) == size<0>(tRrCosCont));
static_assert(decltype(size<0>(tRrCosCont))::value % 2 == 0);
if constexpr (PagedKVNonTMA) {
static_assert(decltype(size(tPrKPtr))::value == cute::ceil_div(size<1>(tKcK), kGmemThreadsPerRow));
}

const int ro_dim_vec = rotary_dim / kGmemElemsPerLoad;
const int non_ro_dim_vec = (max_k - rotary_dim) / kGmemElemsPerLoad;
#pragma unroll
for (int m = 0; m < size<1>(tKcK); ++m) {
int const row = get<0>(tKcK(_0{}, m, _0{}));
Tensor gK_cur_copy = [&] {
if constexpr (PagedKVNonTMA) {
Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
return cute::tiled_divide(mK_cur, Shape<Int<kGmemElemsPerLoad>>{});
} else {
return gK_copy(_, row, _);
}
}();
if (row < std::min(max_seqlen - n_block * kBlockMN, kBlockMN)) {
#pragma unroll
for (int k = 0; k < size<2>(tKcK); ++k) {
if (tKpK(k)) {
int const col = get<1>(tKcK(_0{}, _0{}, k));
bool rotate = col < rotary_dim / 2;
int const col_idx_left = rotate ? col / kGmemElemsPerLoad : (col + rotary_dim / 2) / kGmemElemsPerLoad;
int const col_idx_right = col_idx_left + (rotate ? ro_dim_vec / 2 : non_ro_dim_vec / 2);
Tensor rK_left = make_fragment_like(sK_copy(_, row, col_idx_left));
cute::copy(tiled_copy_k, sK_copy(_, row, col_idx_left), rK_left);
Tensor rK_right = make_fragment_like(rK_left);
cute::copy(tiled_copy_k, sK_copy(_, row, col_idx_right), rK_right);
if (rotate) {
apply_rotary_contiguous(rK_left, rK_right, tRrCosCont(_, m, k), tRrSinCont(_, m, k));
}
cute::copy(tiled_copy_k, rK_left, gK_cur_copy(_, col_idx_left));
if (col_idx_right * kGmemElemsPerLoad < max_k) {
cute::copy(tiled_copy_k, rK_right, gK_cur_copy(_, col_idx_right));
}
}
}
}
}
};

};



}
""",
    'seqlen.h': r"""/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

namespace flash {

// We consolidate all the info related to sequence length here. This is so that we can do all
// the gmem reads once at the beginning of each tile, rather than having to repeat these reads
// to compute various things like n_block_min, n_block_max, etc.

template <bool Varlen, int kBlock>
struct SeqlenInfo {

    int const offset, offset_padded;
    int const seqlen;

    CUTLASS_DEVICE
    SeqlenInfo(int const bidb, int const seqlen_static, int const* const cu_seqlens, int const* const seqused)
        : offset(!Varlen || cu_seqlens == nullptr ? 0 : cu_seqlens[bidb])
        , offset_padded(!Varlen || cu_seqlens == nullptr ? 0 : (cu_seqlens[bidb] + bidb * kBlock) / kBlock * kBlock)
        , seqlen(!Varlen
                 ? seqlen_static
                 : (seqused ? seqused[bidb] : (cu_seqlens ? cu_seqlens[bidb + 1] - cu_seqlens[bidb] : seqlen_static)))
    {
    }

};

template <bool Varlen, int kBlockM>
struct SeqlenInfoQK {

    int const offset_q, offset_k, offset_q_padded;
    int const seqlen_q, seqlen_k;

    CUTLASS_DEVICE
    SeqlenInfoQK(int const bidb, int const seqlen_q_static, int const seqlen_k_static,
                 int const* const cu_seqlens_q, int const* const cu_seqlens_k,
                 int const* const seqused_q, int const* const seqused_k
                 )
        : offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
        , offset_k(!Varlen || cu_seqlens_k == nullptr ? 0 : cu_seqlens_k[bidb])
        // If varlen, the layout for dPSum, LSE_log2, and dQaccum is that we pad each sequence in the batch
        // by an extra kBlockM, so that the write for each sequence doesn't touch the next sequence.
        // Sequence i starts at cu_seqlens[i] + i * kBlockM and ends at cu_seqlens[i + 1] + i * kBlockM
        // However, the start must align to multiples of kBlockM.
        , offset_q_padded(!Varlen || cu_seqlens_q == nullptr ? 0 : (cu_seqlens_q[bidb] + bidb * kBlockM) / kBlockM * kBlockM)
        , seqlen_q(!Varlen
                   ? seqlen_q_static
                   : (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
        , seqlen_k(!Varlen
                   ? seqlen_k_static
                   : (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)))
    {
    }

};

template <bool Varlen, bool AppendKV>
struct SeqlenInfoQKNewK {

    static_assert(!(AppendKV && !Varlen), "AppendKV is only supported with Varlen");

    int const leftpad_k;
    int const offset_q, offset_k, offset_k_new;
    int const seqlen_q, seqlen_k_og, seqlen_k_new, seqlen_k, seqlen_rotary;

    CUTLASS_DEVICE
    SeqlenInfoQKNewK(int const bidb, int const seqlen_q_static, int const seqlen_k_static, int const shape_K_new_0,
                     int const* const cu_seqlens_q, int const* const cu_seqlens_k, int const* const cu_seqlens_k_new,
                     int const* const seqused_q, int const* const seqused_k, int const* const ptr_leftpad_k,
                     int const* const seqlens_rotary
                     )
        : leftpad_k(ptr_leftpad_k ? ptr_leftpad_k[bidb] : 0)
        , offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
        , offset_k(!Varlen ? 0 : (cu_seqlens_k ? cu_seqlens_k[bidb] : 0) + leftpad_k)
        , offset_k_new(!AppendKV || cu_seqlens_k_new == nullptr ? 0 : cu_seqlens_k_new[bidb])
        , seqlen_q(!Varlen
                   ? seqlen_q_static
                   : (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
        , seqlen_k_og(!Varlen
                      ? seqlen_k_static
                      : (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)) - leftpad_k)
        , seqlen_k_new(!AppendKV
                       ? 0
                       : (cu_seqlens_k_new ? cu_seqlens_k_new[bidb + 1] - cu_seqlens_k_new[bidb] : shape_K_new_0))
        , seqlen_k(!AppendKV ? seqlen_k_og : seqlen_k_og + seqlen_k_new)
        , seqlen_rotary(!AppendKV || !seqlens_rotary ? seqlen_k_og + leftpad_k : seqlens_rotary[bidb])
    {
    }

};

} // namespace flash
""",
    'sm90_pipeline_no_cluster.hpp': r"""



#pragma once

#include<cutlass/pipeline/sm90_pipeline.hpp>

namespace cutlass {

using namespace cute;









template <int Stages_, class Base=cutlass::PipelineTmaAsync<Stages_>>
class PipelineTmaAsyncNoCluster: public Base {
public:
using FullBarrier = typename Base::FullBarrier;
using EmptyBarrier = typename Base::EmptyBarrier;
static constexpr uint32_t Stages = Stages_;
using PipelineState = typename Base::PipelineState;

using SharedStorage = typename Base::SharedStorage;
using ThreadCategory = typename Base::ThreadCategory;
using Params = typename Base::Params;

static
CUTLASS_DEVICE
void
init_barriers(SharedStorage& storage, Params params) {
int warp_idx = canonical_warp_idx_sync();
bool is_initializing_warp = (warp_idx == 0);
if (is_initializing_warp) {

constexpr int producer_arv_cnt = 1;
uint32_t const num_consumer_warpgroups_per_cluster = (params.num_consumers + NumThreadsPerWarpGroup - 1) / NumThreadsPerWarpGroup;
uint32_t const multicast_consumer_arrival_count = num_consumer_warpgroups_per_cluster;

cutlass::arch::detail::initialize_barrier_array_pair_aligned<decltype(storage.full_barrier_), decltype(storage.empty_barrier_), Stages>(
storage.full_barrier_, storage.empty_barrier_, producer_arv_cnt, multicast_consumer_arrival_count);
}
cutlass::arch::fence_barrier_init();
}

template<class ClusterShape, class InitBarriers, class InitMasks>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {}, InitMasks = {})
: Base(storage, params, make_shape(_1{}, _1{}, _1{})  , cute::false_type{}  , cute::false_type{}  )
, empty_barrier_ptr_(&storage.empty_barrier_[0]) {

int warp_idx = canonical_warp_idx_sync();
int lane_predicate = cute::elect_one_sync();

static_assert(cute::is_same_v<InitBarriers, cute::true_type> || cute::is_same_v<InitBarriers, cute::false_type>);
static_assert(cute::is_same_v<InitMasks, cute::true_type> || cute::is_same_v<InitMasks, cute::false_type>);
if constexpr (cute::is_same_v<InitBarriers, cute::true_type>) {
init_barriers(storage, params);
}

}


template<class ClusterShape>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape)
: PipelineTmaAsyncNoCluster(storage, params, cluster_shape, cute::true_type{}, cute::true_type{}) { }

template<class ClusterShape, class InitBarriers>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {})
: PipelineTmaAsyncNoCluster(storage, params, cluster_shape, InitBarriers{}, cute::true_type{}) { }

CUTLASS_DEVICE
void consumer_release(PipelineState state) {
consumer_release(state.index());
}

private:
EmptyBarrier* const empty_barrier_ptr_ = nullptr;



CUTLASS_DEVICE
void consumer_release(uint32_t stage, uint32_t skip = false) {
empty_barrier_ptr_[stage].arrive(0  , uint32_t(threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0) & (!skip)  );
}

};




}
""",
    'softmax.h': r"""



#pragma once

#include <cmath>

#include <cute/tensor.hpp>

#include <cutlass/numeric_types.h>

#include "utils.h"

namespace flash {

using namespace cute;



template <typename T> struct MaxOp;
template <typename T> struct SumOp;
#ifndef FA_TREEM
#define FA_TREEM 4
#endif
template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(Tensor<Engine0, Layout0> const &tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
static_assert(Layout0::rank == 2, "Only support 2D Tensor");
static_assert(Layout1::rank == 1, "Only support 1D Tensor");
CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));


constexpr int NC = decltype(size<1>(tensor))::value;
constexpr int NT = std::is_same_v<Operator, MaxOp<float>> ? FA_TREEM : 1;
constexpr int NA = (NT > 1 && NC % NT == 0) ? NT : 1;
if constexpr (NA > 1) {
#pragma unroll
for (int mi = 0; mi < size<0>(tensor); mi++) {
float acc[NA];
#pragma unroll
for (int a = 0; a < NA; ++a) { acc[a] = tensor(mi, a); }
#pragma unroll
for (int ni = NA; ni < NC; ni += NA) {
#pragma unroll
for (int a = 0; a < NA; ++a) { acc[a] = op(acc[a], tensor(mi, ni + a)); }
}
#pragma unroll
for (int s = NA / 2; s > 0; s /= 2) {
#pragma unroll
for (int a = 0; a < s; ++a) { acc[a] = op(acc[a], acc[a + s]); }
}
summary(mi) = zero_init ? acc[0] : op(summary(mi), acc[0]);
}
} else {
#pragma unroll
for (int ni = 0; ni < size<1>(tensor); ni++) {
#pragma unroll
for (int mi = 0; mi < size<0>(tensor); mi++) {
summary(mi) = zero_init && ni == 0 ? tensor(mi, ni) : op(summary(mi), tensor(mi, ni));
}
}
}
}

template<typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(Tensor<Engine0, Layout0> &dst, Tensor<Engine1, Layout1> &src, Operator &op) {
CUTE_STATIC_ASSERT_V(size(dst) == size(src));
#pragma unroll
for (int i = 0; i < size(dst); i++) {
dst(i) = Allreduce<4>::run(src(i), op);
}
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
thread_reduce_<zero_init>(tensor, summary, op);
quad_allreduce_(summary, summary, op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
MaxOp<float> max_op;
reduce_<zero_init>(tensor, max, max_op);
}

template<bool zero_init=true, bool warp_reduce=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
SumOp<float> sum_op;
thread_reduce_<zero_init>(tensor, sum, sum_op);
if constexpr (warp_reduce) { quad_allreduce_(sum, sum, sum_op); }
}



__forceinline__ __device__ float fa_exp2_poly(float x) {
const bool tiny = x < -126.f;
x = fmaxf(x, -126.f);
const float xm = __fadd_rn(x, 12582912.f);
const float j = __fsub_rn(xm, 12582912.f);
const float f = __fsub_rn(x, j);
float p = 0.0013266970636323094f;
p = __fmaf_rn(p, f, 0.009675459936261177f);
p = __fmaf_rn(p, f, 0.05550742521882057f);
p = __fmaf_rn(p, f, 0.24022121727466583f);
p = __fmaf_rn(p, f, 0.6931469440460205f);
p = __fmaf_rn(p, f, 1.0000001192092896f);
const int e = (__float_as_int(xm) - 0x4B400000) << 23;
return tiny ? 0.f : __int_as_float(__float_as_int(p) + e);
}
#ifndef FA_EMU
#define FA_EMU 0
#endif


template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0,
typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {


static constexpr float max_offset = float(Max_offset);
static_assert(Layout0::rank == 2, "Only support 2D Tensor");
static_assert(Layout1::rank == 1, "Only support 1D Tensor");
CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
#pragma unroll
for (int mi = 0; mi < size<0>(tensor); ++mi) {


const float max_scaled = Check_inf
? (max(mi) == -INFINITY ? 0.f : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset)
: (!Scale_max ? max(mi) : max(mi) * scale) - max_offset;
#pragma unroll
for (int ni = 0; ni < size<1>(tensor); ++ni)  {



if constexpr (FA_EMU > 0) {
if ((ni & 7) < FA_EMU) { tensor(mi, ni) = fa_exp2_poly(tensor(mi, ni) * scale - max_scaled); continue; }
}
tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
}
}
}



template <int kNRows, int Max_offset=0>
struct Softmax {

using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
TensorT row_max, row_sum;
float const softmax_scale_log2;

bool has_sink = false;
TensorT row_sink;

CUTLASS_DEVICE Softmax(float const softmax_scale_log2_) : softmax_scale_log2(softmax_scale_log2_) {};

template<bool Is_first, bool Check_inf=false, typename Tensor0>
__forceinline__ __device__ TensorT max_get_scale(Tensor0 &acc_s) {

Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
TensorT scores_scale;
if constexpr (Is_first) {
flash::template reduce_max< true>(scores, row_max);
cute::fill(scores_scale, 1.f);
} else {
Tensor scores_max_prev = make_fragment_like(row_max);
cute::copy(row_max, scores_max_prev);
flash::template reduce_max< false>(scores, row_max);
#pragma unroll
for (int mi = 0; mi < size(row_max); ++mi) {
float scores_max_cur = !Check_inf
? row_max(mi)
: (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
#ifdef FA_CRS

if (scores_max_prev(mi) != -INFINITY && (scores_max_cur - scores_max_prev(mi)) * softmax_scale_log2 <= float(FA_CRS)) {
row_max(mi) = scores_max_prev(mi); scores_scale(mi) = 1.f; continue;
}
#endif
scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
row_sum(mi) *= scores_scale(mi);
}
}
return scores_scale;
};

template<bool Is_packGQA, typename Tensor0>
__forceinline__ __device__ void set_row_sink(Tensor0 &sSink, int bidh, int qhead_per_khead = 0, int row_start = 0, int row_step = 0) {
has_sink = true;
if constexpr (!Is_packGQA) {
#pragma unroll
for(int mi = 0; mi < size(row_sink); ++mi) {
row_sink(mi) = static_cast<float>(sSink(bidh));
}
} else {
#pragma unroll
for(int mi = 0; mi < size(row_sink); ++mi) {
int row   = row_start + mi * row_step;
int head  = bidh * qhead_per_khead + row % qhead_per_khead;
row_sink(mi) = static_cast<float>(sSink(head));
}
}
}

template<bool Is_first, bool Check_inf=false, typename Tensor0>
__forceinline__ __device__ void online_softmax(Tensor0 &acc_s) {

Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
flash::template scale_apply_exp2< true, Check_inf, Max_offset>(scores, row_max, softmax_scale_log2);


flash::reduce_sum< Is_first,  false>(scores, row_sum);
};

__forceinline__ __device__ TensorT finalize(float const final_scale=1.f) {
SumOp<float> sum_op;
quad_allreduce_(row_sum, row_sum, sum_op);

TensorT scores_scale;
#pragma unroll
for (int mi = 0; mi < size(row_sum); ++mi) {
if (row_max(mi) == -INFINITY) { row_max(mi) = 0.f; }

float sum = row_sum(mi);
if (has_sink) {
const float max_scaled = row_max(mi) * softmax_scale_log2 - Max_offset;
float const extra = exp2f(float(M_LOG2E) * row_sink(mi) - max_scaled);
sum += extra;
}

float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
scores_scale(mi) = inv_sum * final_scale;

if constexpr (Max_offset != 0) {
static constexpr float sum_scale = 1.f / float(1 << Max_offset);
sum *= sum_scale;
}
row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
}
return scores_scale;
};

template<typename Tensor1>
__forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {

Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
#ifdef FA_CRS
{ bool all1 = true;
#pragma unroll
for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) { all1 &= scores_scale(mi) == 1.f; }
if (__all_sync(0xffffffffu, all1)) { return; } }
#endif
#pragma unroll
for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
#pragma unroll
for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale(mi); }
}
};

};

}
""",
    'static_switch.h': r"""// Inspired by
// https://github.com/NVIDIA/DALI/blob/main/include/dali/core/static_switch.h
// and https://github.com/pytorch/pytorch/blob/master/aten/src/ATen/Dispatch.h

#pragma once

/// @param COND       - a boolean expression to switch by
/// @param CONST_NAME - a name given for the constexpr bool variable.
/// @param ...       - code to execute for true and false
///
/// Usage:
/// ```
/// BOOL_SWITCH(flag, BoolConst, [&] {
///     some_function<BoolConst>(...);
/// });
/// ```
//

#define BOOL_SWITCH(COND, CONST_NAME, ...)                                                       \
  [&] {                                                                                          \
    if (COND) {                                                                                  \
      constexpr static bool CONST_NAME = true;                                                   \
      return __VA_ARGS__();                                                                      \
    } else {                                                                                     \
      constexpr static bool CONST_NAME = false;                                                  \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()

#ifdef FLASHATTENTION_DISABLE_LOCAL
  #define CAUSAL_LOCAL_SWITCH(CAUSAL_COND, LOCAL_COND, CAUSAL_CONST_NAME, LOCAL_CONST_NAME, ...) \
    [&] {                                                                                        \
      constexpr static bool LOCAL_CONST_NAME = false;                                            \
      if (CAUSAL_COND) {                                                                         \
        constexpr static bool CAUSAL_CONST_NAME = true;                                          \
        return __VA_ARGS__();                                                                    \
      } else {                                                                                   \
        constexpr static bool CAUSAL_CONST_NAME = false;                                         \
        return __VA_ARGS__();                                                                    \
      }                                                                                          \
    }()
#else
  #define CAUSAL_LOCAL_SWITCH(CAUSAL_COND, LOCAL_COND, CAUSAL_CONST_NAME, LOCAL_CONST_NAME, ...) \
    [&] {                                                                                        \
      if (CAUSAL_COND) {                                                                         \
        constexpr static bool CAUSAL_CONST_NAME = true;                                          \
        constexpr static bool LOCAL_CONST_NAME = false;                                          \
        return __VA_ARGS__();                                                                    \
      } else if (LOCAL_COND) {                                                                   \
        constexpr static bool CAUSAL_CONST_NAME = false;                                         \
        constexpr static bool LOCAL_CONST_NAME = true;                                           \
        return __VA_ARGS__();                                                                    \
      } else {                                                                                   \
        constexpr static bool CAUSAL_CONST_NAME = false;                                         \
        constexpr static bool LOCAL_CONST_NAME = false;                                          \
        return __VA_ARGS__();                                                                    \
      }                                                                                          \
    }()
#endif

#ifdef FLASHATTENTION_DISABLE_SOFTCAP
  #define SOFTCAP_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define SOFTCAP_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_PAGEDKV
  #define PAGEDKV_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define PAGEDKV_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_SPLIT
  #define SPLIT_SWITCH(COND, CONST_NAME, ...)                                                    \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define SPLIT_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_APPENDKV
  #define APPENDKV_SWITCH(COND, CONST_NAME, ...)                                                 \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define APPENDKV_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_PACKGQA
  #define PACKGQA_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define PACKGQA_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_VARLEN
  #define VARLEN_SWITCH(COND, CONST_NAME, ...)                                                   \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define VARLEN_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_CLUSTER
  #define CLUSTER_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define CLUSTER_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_SM8x
  #define ARCH_SWITCH(ARCH, ARCH_NAME, ...)                                                      \
  [&] {                                                                                          \
    constexpr static int ARCH_NAME = 90;                                                         \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define ARCH_SWITCH(ARCH, ARCH_NAME, ...)                                                      \
  [&] {                                                                                          \
    if (ARCH == 86 || ARCH == 89) {                                                              \
      constexpr static int ARCH_NAME = 86;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (ARCH < 90) {                                                                      \
      constexpr static int ARCH_NAME = 80;                                                       \
      return __VA_ARGS__();                                                                      \
    } else {                                                                                     \
      constexpr static int ARCH_NAME = 90;                                                       \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()
#endif

#ifndef FLASHATTENTION_ENABLE_VCOLMAJOR
  #define VCOLMAJOR_SWITCH(COND, CONST_NAME, ...)                                                \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define VCOLMAJOR_SWITCH BOOL_SWITCH
#endif

#define HEADDIM_SWITCH(HEADDIM, ...)                                                             \
  [&] {                                                                                          \
    if (HEADDIM == 64) {                                                                         \
      constexpr static int kHeadSize = 64;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 96) {                                                                  \
      constexpr static int kHeadSize = 96;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 128) {                                                                 \
      constexpr static int kHeadSize = 128;                                                      \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 96) {                                                                  \
      constexpr static int kHeadSize = 96;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 256) {                                                                 \
      constexpr static int kHeadSize = 256;                                                      \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()

#define NUM_WARP_SWITCH(VALUE, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    if (VALUE <= 1) {                                                                            \
      constexpr static int CONST_NAME = 1;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 2) {                                                                     \
      constexpr static int CONST_NAME = 2;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 4) {                                                                     \
      constexpr static int CONST_NAME = 4;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 8) {                                                                     \
      constexpr static int CONST_NAME = 8;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 16) {                                                                    \
      constexpr static int CONST_NAME = 16;                                                      \
      return __VA_ARGS__();                                                                      \
    } else {                                                                                     \
      constexpr static int CONST_NAME = 32;                                                      \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()

// Sparse mask switch for Masked MHA (topk-based sparse attention)
// Only supported on SM90+ with the TMA GMMA mainloop
#ifdef FLASHATTENTION_DISABLE_SPARSE_MASK
  #define SPARSE_MASK_SWITCH(COND, CONST_NAME, ...)                                              \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define SPARSE_MASK_SWITCH BOOL_SWITCH
#endif
""",
    'tile_scheduler.hpp': r"""



#pragma once

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

#include "named_barrier.hpp"
#include "utils.h"

namespace flash {




struct TileSchedulerArguments {

int const num_blocks, num_head, num_batch, num_splits;
int const qhead_per_khead;
int const seqlen;
int const seqlen_k, headdim, headdim_v, element_size;
int* const tile_count_semaphore = nullptr;
int const* const cu_seqlens = nullptr;
int const* const seqused = nullptr;
int const* const num_splits_dynamic_ptr = nullptr;
int const* const num_m_blocks_ptr = nullptr;
int const* const varlen_batch_idx_ptr = nullptr;

int const* const num_nheads_in_l2_ptr = nullptr;
};



template<bool Varlen=false, bool Split=false, bool PackGQA=false, int kBlock=128>
class SingleTileScheduler {

public:

using SharedStorage = int;


struct Params {
int const num_blocks, num_head, num_batch, num_splits;
int const qhead_per_khead;
int const seqlen;
cutlass::FastDivmod nsplits_divmod;
int const* const cu_seqlens;
int const* const seqused;
int const* const num_splits_dynamic_ptr = nullptr;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {
assert(!Split || !Varlen || args.num_splits_dynamic_ptr != nullptr);
assert(!Split || !Varlen || args.num_splits < (1 << 16));
return {args.num_blocks, args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
args.qhead_per_khead, args.seqlen,
cutlass::FastDivmod(!Split ? 1 : args.num_splits),
!Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
args.num_splits_dynamic_ptr};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(params.num_blocks), uint32_t((!Split ? 1 : params.num_splits) * params.num_head), uint32_t(params.num_batch)};
}

struct WorkTileInfo {
int block_idx = 0;
int bidh = 0;
int bidb = 0;
int split_idx = 0;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return bidb >= 0;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
return {block_idx, bidh, bidb, !Split ? 0 : split_idx};
}

};

CUTLASS_DEVICE
SingleTileScheduler(SharedStorage* const smem_scheduler) { }

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
WorkTileInfo work_info {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), 0};
if constexpr (Split) {
int split_idx;
work_info.bidh = params.nsplits_divmod.divmod(split_idx, work_info.bidh);
work_info.split_idx = split_idx;
}
bool is_valid_tile = true;
if constexpr (Varlen) {
int seqlen = params.seqused
? params.seqused[work_info.bidb]
: (params.cu_seqlens ? params.cu_seqlens[work_info.bidb + 1] - params.cu_seqlens[work_info.bidb] : params.seqlen);
if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
is_valid_tile = work_info.block_idx * kBlock < seqlen;
}
if constexpr (Varlen && Split) {
int num_splits_dynamic = params.num_splits_dynamic_ptr ? params.num_splits_dynamic_ptr[work_info.bidb] : params.num_splits;
is_valid_tile &= work_info.split_idx < num_splits_dynamic;

work_info.split_idx |= (num_splits_dynamic << 16);
}
work_info.bidb = is_valid_tile ? work_info.bidb : -1;
return work_info;
}

CUTLASS_DEVICE
void
init_consumer() const {}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
return {0, 0, -1, 0};
}

};



template<bool Split=false>
class StaticPersistentTileScheduler {

public:

using SharedStorage = int;


struct Params {
int total_blocks;
cutlass::FastDivmod m_block_divmod, head_divmod;
cutlass::FastDivmod nsplits_divmod;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {
return {args.num_blocks * args.num_head * args.num_batch * (!Split ? 1 : args.num_splits),
cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head * (!Split ? 1 : args.num_splits)),
cutlass::FastDivmod(!Split ? 1 : args.num_splits)};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(num_sm)};
}

struct WorkTileInfo {
int tile_idx;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return tile_idx < params.total_blocks;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
int block, bidh, bidb;
bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block, tile_idx));
int split_idx = 0;
if constexpr (Split) {
bidh = params.nsplits_divmod.divmod(split_idx, bidh);
}
return {block, bidh, bidb, split_idx};
}

};

CUTLASS_DEVICE
StaticPersistentTileScheduler(SharedStorage* const smem_scheduler) {};

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
return {int(blockIdx.x)};
}

CUTLASS_DEVICE
void
init_consumer() const {}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
return {current_work.tile_idx + int(gridDim.x)};
}

};



template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
bool Split=false, bool PackGQA=false, bool WarpSpecialized=true>
class DynamicPersistentTileScheduler {










static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
using SharedStorage = int;

protected:
SharedStorage* const tile_count_smem;

public:


struct Params {
int const total_blocks;
cutlass::FastDivmod const m_block_divmod, head_divmod;
cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
cutlass::FastDivmod const l2_minor_residual_divmod;
int const num_hb_quotient;
int* const tile_count_semaphore;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {
long long const size_one_kv_head = long(args.seqlen_k) * long(args.headdim + args.headdim_v) * long(args.element_size);
int const size_l2 = 32 * 1024 * 1024;



auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };

int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * (PackGQA ? 1 : args.qhead_per_khead);


int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
int const num_split_blocks = args.num_blocks * (!Split ? 1 : args.num_splits);

assert(args.tile_count_semaphore != nullptr);
return {num_split_blocks * args.num_head * args.num_batch,
cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * num_split_blocks),

cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
(args.num_head * args.num_batch) / swizzle,
args.tile_count_semaphore};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(num_sm)};
}

struct WorkTileInfo {
int tile_idx;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return tile_idx < params.total_blocks;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
int block, bidh, bidb;
int l2_mod, bidhb, bidhb_residual;
bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);


if (bidhb < params.num_hb_quotient) {
block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
} else {
block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
}
bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
int split_idx = 0;
if constexpr (Split) {
split_idx = params.m_block_divmod.divmod(block, block);
}

block = params.m_block_divmod.divisor - 1 - block;
return {block, bidh, bidb, split_idx};
}

};

CUTLASS_DEVICE
DynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
return {int(blockIdx.x)};
}

CUTLASS_DEVICE
void
init_consumer() const {
if (WarpSpecialized || cutlass::canonical_warp_idx_sync() > 0) {
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0  );
}
}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
if (threadIdx.x % NumProducerThreads == 0) {
current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
}
}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
if constexpr (IsProducerWarp) {

int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0  );
flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0  );
if (threadIdx.x % NumProducerThreads == 0) {
*tile_count_smem = current_work.tile_idx;
}
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1  );
return {new_tile_idx};
} else {
flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1  );
int tile_idx = *tile_count_smem;
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0  );
return {tile_idx};
}
}

};



template <bool Varlen, int kBlock, bool SPT = false>
class SingleTileBwdLPTScheduler {

public:

using SharedStorage = int;


struct Params {
int const total_blocks;
cutlass::FastDivmod const block_divmod, head_divmod;
cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
cutlass::FastDivmod const l2_minor_residual_divmod;
int const num_hb_quotient;
int const seqlen;
int const* const cu_seqlens;
int const* const seqused;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {

long long const size_one_qdo_head = long(args.seqlen_k) * long(args.headdim + args.headdim_v) * long(args.element_size);
long long const size_one_dqaccum_head = long(args.seqlen_k) * long(args.headdim) * sizeof(float);
long long const size_one_head = size_one_qdo_head + size_one_dqaccum_head;
int const size_l2 = 40 * 1024 * 1024;


auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };

int const swizzle = size_l2 < size_one_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_head));


int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;

assert(args.tile_count_semaphore != nullptr);
return {args.num_blocks * args.num_head * args.num_batch,
cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * args.num_blocks),

cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
(args.num_head * args.num_batch) / swizzle,
args.seqlen, !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(params.total_blocks)};
}

struct WorkTileInfo {
int block;
int bidh;
int bidb;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return bidb >= 0;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
return {block, bidh, bidb, 0  };
}

};

CUTLASS_DEVICE
SingleTileBwdLPTScheduler(SharedStorage* const smem_scheduler) { }

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
int tile_idx = blockIdx.x;
int block, bidh, bidb;
int l2_mod, bidhb, bidhb_residual;
bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);


if (bidhb < params.num_hb_quotient) {
block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
} else {
block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
}
bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
bool is_valid_tile = true;
int num_blocks;
if constexpr (Varlen) {
int seqlen = params.seqused
? params.seqused[bidb]
: (params.cu_seqlens ? params.cu_seqlens[bidb + 1] - params.cu_seqlens[bidb] : params.seqlen);
num_blocks = cute::ceil_div(seqlen, Int<kBlock>{});
is_valid_tile = block < num_blocks;
} else {
num_blocks = params.block_divmod.divisor;
}
if constexpr (SPT) {
block = num_blocks - block - 1;
}
return {block, bidh, is_valid_tile ? bidb : -1};
}

CUTLASS_DEVICE
void
init_consumer() const {}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
return {0, 0, -1};
}

};



template<int kBlockM, int kBlockN, int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
bool Split=false, bool PackGQA=false, bool WarpSpecialized=true, bool LPT = false, bool Sort = false, bool Prepared = true>
class VarlenDynamicPersistentTileScheduler {

static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
using SharedStorage = int4;

protected:
SharedStorage* const work_info_smem;

public:


struct Params {
int num_head, num_batch;
int const qhead_per_khead;
int const seqlen;

cutlass::FastDivmod head_divmod;
cutlass::FastDivmod nsplits_divmod;
int* const tile_count_semaphore;
int const* const cu_seqlens;
int const* const seqused;
int const* const num_splits_dynamic_ptr;
int const* const num_m_blocks_ptr;
int const* const varlen_batch_idx_ptr;

int const* const num_nheads_in_l2_ptr;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {


assert(args.tile_count_semaphore != nullptr);
assert(args.num_head < (1 << 16));
assert(!Split || args.num_splits < (1 << 8));



return {args.num_head, args.num_batch,
args.qhead_per_khead, args.seqlen,

cutlass::FastDivmod(args.num_head),
cutlass::FastDivmod(!Split ? 1 : args.num_splits),
args.tile_count_semaphore, args.cu_seqlens, args.seqused,
args.num_splits_dynamic_ptr,
args.num_m_blocks_ptr,
args.varlen_batch_idx_ptr,

args.num_nheads_in_l2_ptr};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(num_sm)};
}

struct WorkTileInfo {
int tile_idx, block, bidh, bidb;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {

return bidb < params.num_batch;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
auto get_actual_batch = [&](int virtual_batch) {
if constexpr(Prepared && Sort) {
return params.varlen_batch_idx_ptr[virtual_batch];
} else {
return virtual_batch;
}
};
if constexpr (!Split) {
return {block, bidh, get_actual_batch(bidb), 0  };
} else {


uint32_t bidh_packed = reinterpret_cast<uint32_t const&>(bidh);
uint32_t bidh_actual_u = bidh_packed & 0x0000FFFF;
int bidh_actual = reinterpret_cast<int&>(bidh_actual_u);

uint32_t split_idx_u = ((bidh_packed & 0x00FF0000) >> 16) + ((bidh_packed & 0xFF000000) >> 8);
int split_idx = reinterpret_cast<int&>(split_idx_u);




return {block, bidh_actual, get_actual_batch(bidb), split_idx};
}
}
};

CUTLASS_DEVICE
VarlenDynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : work_info_smem(smem_scheduler) {};

CUTLASS_DEVICE
WorkTileInfo
tile_idx_to_work_tile(Params const& params, int next_tile_idx, WorkTileInfo const& current_work) const {
int lane = threadIdx.x % cutlass::NumThreadsPerWarp;
auto get_num_m_blocks = [&] (int bidb_start) {
int batch_idx = lane + bidb_start;
if constexpr (Prepared) {
return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
? params.num_m_blocks_ptr[batch_idx] : 0;
} else {
int seqlen = params.seqlen * (!PackGQA ? 1 : params.qhead_per_khead);
if (seqlen > kBlockM) {
if (params.seqused) {
seqlen = batch_idx < params.num_batch ? params.seqused[batch_idx] : 0;
} else if (params.cu_seqlens) {
int cur_cu_seqlen = batch_idx <= params.num_batch ? params.cu_seqlens[batch_idx] : 0;
int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
seqlen = next_cu_seqlen - cur_cu_seqlen;
} else {
seqlen = params.seqlen;
}
if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
}
return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
? cute::ceil_div(seqlen, kBlockM) : 0;

}
};

auto get_num_splits = [&] (int bidb_start) {
int batch_idx = lane + bidb_start;
bool is_valid = batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1;
if constexpr (!Split) {
return is_valid ? 1 : 0;
} else if constexpr(Prepared) {
return is_valid ? params.num_splits_dynamic_ptr[batch_idx] : 0;
} else {
return is_valid ? params.nsplits_divmod.divisor : 0;
}
};

int num_m_blocks = get_num_m_blocks(current_work.bidb);
int num_splits = get_num_splits(current_work.bidb);
int num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;

int num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);

int m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);








int group_end_tile = current_work.tile_idx + m_blocks_in_group * params.num_head;
int bidb = current_work.bidb;




while (group_end_tile <= next_tile_idx) {
bidb += cutlass::NumThreadsPerWarp - 1;
if (bidb >= params.num_batch) {



return {next_tile_idx, 0, 0, params.num_batch};
}
num_m_blocks = get_num_m_blocks(bidb);
num_splits = get_num_splits(bidb);
num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;
num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);
m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
group_end_tile += m_blocks_in_group * params.num_head;



}
int group_start_tile = group_end_tile - m_blocks_in_group * params.num_head;


int batch_idx_in_group = __popc(__ballot_sync(0xffffffff, group_start_tile + num_m_blocks_cumulative * params.num_head <= next_tile_idx));

bidb += batch_idx_in_group;
num_m_blocks = __shfl_sync(0xffffffff, num_m_blocks, batch_idx_in_group);
if constexpr (Split) { num_splits = __shfl_sync(0xffffffff, num_splits, batch_idx_in_group); }
group_start_tile += (batch_idx_in_group == 0 ? 0 : __shfl_sync(0xffffffff, num_m_blocks_cumulative, batch_idx_in_group - 1)) * params.num_head;
int mh_block = next_tile_idx - group_start_tile;
int block, bidh;
if constexpr (LPT) {
if (!Split || num_splits == 1) {







auto get_nheads_in_l2 = [&](int batch_idx) {
if constexpr(Prepared) {
return params.num_nheads_in_l2_ptr[batch_idx];
} else {
return !PackGQA ? params.qhead_per_khead : 1;
}
};
int nheads_in_l2 = get_nheads_in_l2(bidb);
int mh_in_l2 = nheads_in_l2 * num_m_blocks;
int section_idx = mh_block / mh_in_l2;
int l2_mod = mh_block - section_idx * mh_in_l2;

int nheads_remainder = params.num_head - section_idx * nheads_in_l2;
int nheads_in_this_section = nheads_in_l2 <= nheads_remainder ? nheads_in_l2 : nheads_remainder;
block = l2_mod / nheads_in_this_section;
int bidh_residual = l2_mod - block * nheads_in_this_section;
bidh = section_idx * nheads_in_l2 + bidh_residual;
if constexpr(Split) {

uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
bidh = reinterpret_cast<int&>(bidh_packed);
}
} else {








bidh = mh_block / num_m_blocks;
block = mh_block - bidh * num_m_blocks;
if constexpr (Split) {
int bidh_actual = bidh / num_splits;
int split_idx = bidh - bidh_actual * num_splits;
uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh_actual) + (reinterpret_cast<uint32_t&>(split_idx) << 16) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
bidh = reinterpret_cast<int&>(bidh_packed);
}
}
block = num_m_blocks - 1 - block;
} else {
bidh = mh_block / num_m_blocks;
block = mh_block - bidh * num_m_blocks;
if constexpr (Split) {
int bidh_actual = bidh / num_splits;
int split_idx = bidh - bidh_actual * num_splits;





uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh_actual) + (reinterpret_cast<uint32_t&>(split_idx) << 16) + (reinterpret_cast<uint32_t&>(num_splits) << 24);



bidh = reinterpret_cast<int&>(bidh_packed);
}



}
return {group_start_tile, block, bidh, bidb};
}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
if constexpr (IsProducerWarp) {
WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});
if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
*work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
}
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1  );
return work_info;
} else {
return get_next_work<false>(params, {0, 0, 0, 0});
}
}

CUTLASS_DEVICE
void
init_consumer() const {

}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
if (threadIdx.x % NumProducerThreads == 0) {
current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
}
}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
if constexpr (IsProducerWarp) {

int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0  );
WorkTileInfo work_info = {__shfl_sync(0xffffffff, current_work.tile_idx, 1  ), current_work.block, current_work.bidh, current_work.bidb};
work_info = tile_idx_to_work_tile(params, new_tile_idx, work_info);
flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0  );
if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
*work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
}
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1  );
return work_info;
} else {
flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1  );
int4 work_info = *work_info_smem;
flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0  );
return WorkTileInfo{work_info.x, work_info.y, work_info.z, work_info.w};
}
}

};



}
""",
    'tile_size.h': r"""



#pragma once

#include <tuple>


constexpr std::tuple<int, int, bool, bool> tile_size_fwd_sm90(
int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
bool v_colmajor=false, bool paged_kv_non_TMA=false, bool softcap=false, bool use_one_mma_wg=false) {
if (element_size == 2) {
if (headdim <= 64) {



if (headdim_v == 512) {
return {64, 64, false, false};
} else if (headdim_v == 256) {
return {128, 96, true, false};
} else {
if (use_one_mma_wg) {
return {64, 192, true, true};
} else {

bool const use_blockN_128 = is_causal || (!is_local && paged_kv_non_TMA);
return {192, use_blockN_128 ? 128 : 192, use_blockN_128, true};
}
}


} else if (headdim <= 96) {
return {192, is_local || paged_kv_non_TMA ? 128 : 144, false, true};
} else if (headdim <= 128) {
if (use_one_mma_wg) {
return {64, is_causal || is_local || paged_kv_non_TMA ? 128 : 176, true, true};
} else {
bool const use_blockN_128 = is_causal || is_local || paged_kv_non_TMA;
return {128, use_blockN_128 ? 128 : 176, true, true};
}


} else if (headdim <= 192) {
return {128, paged_kv_non_TMA || is_local ? 96 : (headdim_v <= 128 ? 128 : 112), true, true};
} else {
return {128, is_local ? 64 : 80, true, true};
}
} else {
if (headdim <= 64) {
if (use_one_mma_wg) {
return {64, 128, true, true};
} else {
#ifdef FA_TILE_M
return {FA_TILE_M, FA_TILE_N, bool(FA_TILE_RS), bool(FA_TILE_OV)};
#else
return {192, 160, true, true};
#endif
}
} else if (headdim <= 96) {
return {192, 128, true, true};
} else if (headdim <= 128) {
if (use_one_mma_wg) {
return {64, 96, true, true};
} else {
return {128, paged_kv_non_TMA ? 160 : (v_colmajor || (softcap && is_local) ? 192 : 224), true, true};
}
} else if (headdim <= 192) {
return {128, (paged_kv_non_TMA || softcap) && is_local ? 128 : 160, true, true};
} else {
return {128, is_local ? 64 : 128, true, !paged_kv_non_TMA};
}
}
}


constexpr std::tuple<int, int, int, int, bool> tile_size_fwd_sm8x(
bool sm86_or_89, int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
bool paged_kv=false, bool varlen_and_split=false,
bool softcap=false, bool append_kv=false) {
if (element_size == 2) {
if (headdim <= 64) {
return {128, varlen_and_split ? 80 : (is_local ? 96 : 112), 4, 1, false};
} else if (headdim <= 96) {
return {128, varlen_and_split || is_local ? 48 : 64, 4, 1, false};
} else if (headdim <= 128) {
bool const use_8_warps = sm86_or_89 | varlen_and_split;
return {128, use_8_warps ? (varlen_and_split ? (is_local ? 96 : 112) : (is_local ? 96 : 128)) : (is_local ? 48 : 64), use_8_warps ? 8 : 4, 1, use_8_warps};
} else if (headdim <= 192) {
bool const kBlockN_64 = append_kv || is_local || varlen_and_split || paged_kv;
return {128, kBlockN_64 ? 64 : 96, 8, sm86_or_89 ? 1 : 2, !kBlockN_64};
} else {
return {128, sm86_or_89 ? (append_kv ? 32 : (varlen_and_split || is_local ? 48 : 64)) : (append_kv ? 48 : (varlen_and_split || is_local ? 64 : 96)), 8, 1, sm86_or_89 && !append_kv};
}
} else {

return {128, 64, 8, 2, false};
}
}
""",
    'utils.h': r"""



#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif

#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include "cuda_check.h"

namespace flash {

using namespace cute;







template <typename Kernel>
struct enable_sm90_or_later : Kernel {
template <typename... Args>
CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
Kernel::operator()(std::forward<Args>(args)...);
#endif
}
};

template <typename Kernel>
struct enable_sm80_to_sm89 : Kernel {
template <typename... Args>
CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ <= 890)
Kernel::operator()(std::forward<Args>(args)...);
#endif
}
};



template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {

__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};



template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};



template<int THREADS>
struct Allreduce {
static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
constexpr int OFFSET = THREADS / 2;
x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
return Allreduce<OFFSET>::run(x, op);
}
};



template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
return x;
}
};



CUTLASS_HOST_DEVICE
int div_floor(cutlass::FastDivmod const& divmod, int dividend) {


return dividend >= 0 ? divmod.divide(dividend) : -1 - divmod.divide(-1 - dividend);
}

CUTLASS_HOST_DEVICE
int round_down(cutlass::FastDivmod const& divmod, int dividend) {
return div_floor(divmod, dividend) * divmod.divisor;
}

CUTLASS_HOST_DEVICE
int round_up(cutlass::FastDivmod const& divmod, int dividend) {
return div_floor(divmod, dividend - 1) * divmod.divisor + divmod.divisor;
}





template<bool Transposed=false, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
if constexpr (decltype(rank<0>(acc_layout))::value == 3) {
static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
static_assert(decltype(rank(acc_layout))::value == 3);
auto l = acc_layout;
if constexpr (!Transposed) {
return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
} else {
return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
}

} else {
static_assert(decltype(size<0>(acc_layout))::value == 4);
static_assert(decltype(rank(acc_layout))::value == 3);
auto l = logical_divide(acc_layout, Shape<_2>{});
if constexpr (!Transposed) {
return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
} else {
return make_layout(make_layout(get<0, 0>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
}
}
};







template<typename MMA_Traits, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
using X = Underscore;
if constexpr (decltype(rank<0>(acc_layout))::value == 3) {
static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
static_assert(decltype(rank(acc_layout))::value == 3);
static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
if constexpr (sizeof(typename MMA_Traits::ValTypeA) == 2) {
auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});
return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)), get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
} else {
static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});


return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
get<1>(acc_layout),
coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));




}
} else {
static_assert(decltype(size<0>(acc_layout))::value == 4);
static_assert(decltype(rank(acc_layout))::value == 3);
constexpr int mma_shape_K = get<2>(typename MMA_Traits::Shape_MNK{});
static_assert(mma_shape_K == 8 || mma_shape_K == 16);
if constexpr (mma_shape_K == 8) {
return acc_layout;
} else {
auto l = logical_divide(acc_layout, Shape<X, X, _2>{});
return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
}
}
};



template <typename To_type, typename Engine, typename Layout>
CUTLASS_DEVICE auto convert_type_unsafe(Tensor<Engine, Layout> const &tensor) {
using From_type = typename Engine::value_type;
static constexpr int numel = decltype(size(tensor))::value;
cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;

auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());


}



template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out(Tensor<Engine, Layout> const &tensor, Tensor<EngineOut, Layout> &out) {

using From_type = typename Engine::value_type;
using To_type = typename EngineOut::value_type;
static constexpr int FragmentSize = std::max(sizeof(From_type) / sizeof(To_type), sizeof(To_type) / sizeof(From_type));
static_assert(CUTE_STATIC_V(size(tensor)) % FragmentSize == 0, "Fragment size does not vectorize properly");
Tensor frag = recast<cutlass::Array<From_type, FragmentSize> const>(tensor);
Tensor out_frg = recast<cutlass::Array<To_type, FragmentSize>>(out);
static_assert(size(frag) == size(out_frg));
cutlass::NumericArrayConverter<To_type, From_type, FragmentSize> convert_op;
#pragma unroll
for (int i = 0; i < size(frag); ++i) { out_frg[i] = convert_op(frag[i]); }
}








template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}



template <typename TS, typename TD>
CUTE_HOST_DEVICE
void cp_async_ca_zfill(TD* smem_ptr, TS const* gmem_ptr, bool pred) {
SM80_CP_ASYNC_CACHEALWAYS_ZFILL<TS, TD>::copy(*gmem_ptr, *smem_ptr, pred);
}




template <bool A, class Mma, class Tensor0>
CUTLASS_DEVICE
auto mma_partition_fragment_AB(Mma const& mma, Tensor0 const& tensor0) {
if constexpr (A) {
return mma.partition_fragment_A(tensor0);
} else {
return mma.partition_fragment_B(tensor0);
}
}



template <bool zero_init=false, int wg_wait=0, bool SwapAB=false, int M_slice=-1,
typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
if constexpr (M_slice >= 0) {
static constexpr int MMA_M = decltype(size<1>(tCrC))::value;
static_assert(M_slice < MMA_M);

Tensor tCrC_slice = cute::logical_divide(tCrC, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
if constexpr (!SwapAB) {
Tensor tCrA_slice = cute::logical_divide(tCrA, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
gemm<zero_init, wg_wait, SwapAB,  -1>(tiled_mma, tCrA_slice, tCrB, tCrC_slice);
} else {
Tensor tCrB_slice = cute::logical_divide(tCrB, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
gemm<zero_init, wg_wait, SwapAB,  -1>(tiled_mma, tCrA, tCrB_slice, tCrC_slice);
}
} else {
constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;

if constexpr (Is_RS) {
if constexpr (!SwapAB) {
warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
} else {
warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
}
}
warpgroup_fence_operand(tCrC);
warpgroup_arrive();
if constexpr (zero_init) {
tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
}
static constexpr int kNumKIters = CUTE_STATIC_V(size<2>(tCrA));
static constexpr int kMaxKIters = 16;

CUTLASS_PRAGMA_UNROLL
for (int k_block = 0; k_block < std::min(kNumKIters, kMaxKIters); ++k_block) {
if constexpr (!SwapAB) {
cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
} else {
cute::gemm(tiled_mma, tCrB(_,_,k_block), tCrA(_,_,k_block), tCrC);
}
tiled_mma.accumulate_ = GMMA::ScaleOut::One;
}


if constexpr (kNumKIters > kMaxKIters) {


int const k_offset = cutlass::canonical_warp_group_idx() < 128 ? 0 : 1;
CUTLASS_PRAGMA_UNROLL
for (int k_block = kMaxKIters; k_block < kNumKIters; ++k_block) {
if constexpr (!SwapAB) {
cute::gemm(tiled_mma, tCrA(_,_,k_block + k_offset), tCrB(_,_,k_block + k_offset), tCrC);
} else {
cute::gemm(tiled_mma, tCrB(_,_,k_block + k_offset), tCrA(_,_,k_block + k_offset), tCrC);
}
tiled_mma.accumulate_ = GMMA::ScaleOut::One;
}
}
warpgroup_commit_batch();
if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
warpgroup_fence_operand(tCrC);
if constexpr (Is_RS) {
if constexpr (!SwapAB) {
warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
} else {
warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
}
}
}
}



template<bool A_in_regs=false, bool B_in_regs=false, bool SwapAB=false,
typename Tensor0, typename Tensor1,
typename Tensor2, typename Tensor3, typename Tensor4,
typename TiledMma, typename TiledCopyA, typename TiledCopyB,
typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
Tensor4 const& tCsB, TiledMma tiled_mma,
TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
if constexpr (SwapAB) {
gemm_sm80<B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B, smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
} else {
CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
#pragma unroll
for (int i = 0; i < size<2>(tCrA); ++i) {
if (i < size<2>(tCrA) - 1) {
if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
}
if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
if (i == 0) { fn(); }
}
cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
}
}
}



template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
ThrCopy smem_thr_copy_B) {
CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
#pragma unroll
for (int i = 0; i < size<2>(tCrA); ++i) {
if (i < size<2>(tCrA) - 1) {
cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
}
cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
}
}



template <bool zero_init=false, typename Atom, typename TA, typename TB, typename TC>
CUTLASS_DEVICE void gemm_sm100(Atom& atom, TA const& tA, TB const& tB, TC&& tC) {
static constexpr int rA = decltype(rank(tA))::value;
static constexpr int rB = decltype(rank(tB))::value;
static constexpr int rC = decltype(rank(tC))::value;
static_assert(rA == 3 && rB == 3 && rC == 3);

if constexpr (zero_init) { atom.accumulate_ = decltype(atom.accumulate_)::Zero; }
CUTLASS_PRAGMA_UNROLL
for (int k_block = 0; k_block < size<2>(tA); k_block++) {
cute::gemm(atom, tA(_,_,k_block), tB(_,_,k_block), tC);
atom.accumulate_ = decltype(atom.accumulate_)::One;
}
}



template <class a_type, class b_type, class c_type,
int M, int N, UMMA::Major a_major, UMMA::Major b_major,
UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
TiledMMA<MMA_Atom<
MMA_Traits<SM100_MMA_F8F6F4_SS, a_type, b_type, c_type,
cute::C<M>, cute::C<N>,
cute::integral_constant<UMMA::Major, a_major>,
cute::integral_constant<UMMA::Major, b_major>,
cute::integral_constant<UMMA::ScaleIn, a_neg>,
cute::integral_constant<UMMA::ScaleIn, b_neg>>,
TAs...>, TMs...>) {

return TiledMMA<MMA_Atom<
MMA_Traits<SM100_MMA_F8F6F4_TS<a_type, b_type, c_type,
M, N,
a_major, b_major,
a_neg, b_neg, UMMA::Saturate::False>>,
TAs...>, TMs...>{};
}

template <class a_type, class b_type, class c_type,
int M, int N, UMMA::Major a_major, UMMA::Major b_major,
UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
TiledMMA<MMA_Atom<
SM100_MMA_F16BF16_SS<a_type, b_type, c_type,
M, N,
a_major,
b_major,
a_neg,
b_neg>,
TAs...>, TMs...>) {
return TiledMMA<MMA_Atom<
SM100_MMA_F16BF16_TS<a_type, b_type, c_type,
M, N,
a_major, b_major,
a_neg, b_neg, UMMA::Saturate::False>,
TAs...>, TMs...>{};
}



template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler> const &tiled_copy, Tensor<Engine0, Layout0> const &S,
Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {

auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));
CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));
CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));

static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
auto has_with_bool = cute::is_valid([](auto t)->void_t<decltype(declval<typename decltype(t)::Traits>().with(true))>{}, copy_atom);
#pragma unroll
for (int m = 0; m < size<1>(S); ++m) {
bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;
if constexpr (Is_even_MN || !Clear_OOB_MN) {
if (Is_even_MN || predicate_mn) {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
if constexpr (Is_even_K || !Clear_OOB_K) {
if (Is_even_K || predicate_K(k)) { cute::copy(copy_atom, S(_, m, k), D(_, m, k)); }
} else {

if constexpr (has_with_bool) {
cute::copy(copy_atom.with(predicate_K(k)), S(_, m, k), D(_, m, k));
} else {
if (predicate_K(k)) {
cute::copy(copy_atom, S(_, m, k), D(_, m, k));
} else {
cute::clear(D(_, m, k));
}
}
}
}
}
} else {
if constexpr (!has_with_bool) {
if (predicate_mn) {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
if (Is_even_K || predicate_K(k)) {
cute::copy(copy_atom, S(_, m, k), D(_, m, k));
} else if (Clear_OOB_K) {
cute::clear(D(_, m, k));
}
}
} else {
cute::clear(D(_, m, _));
}
} else {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
cute::copy(copy_atom.with(predicate_mn && (Is_even_K || predicate_K(k))), S(_, m, k), D(_, m, k));
}
}
}
}
}





template <typename Fragment>
CUTLASS_DEVICE void permute_Aregs_fp8(Fragment &frag) {

static_assert(decltype(size<0, 0>(frag))::value == 4);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(decltype(stride<0, 1>(frag))::value == 4);
static_assert(sizeof(typename Fragment::value_type) == 1);

int quad_idx = threadIdx.x % 4;
bool lane_03 = quad_idx == 0 || quad_idx == 3;
int selector_upper = lane_03 ? 0x5410 : 0x1054;
int selector_lower = lane_03 ? 0x7632 : 0x3276;

static constexpr int upper_map[4] = {0, 3, 1, 2};


Tensor frag_64b = recast<uint2>(frag);
#pragma unroll
for (int i = 0; i < size(frag_64b); ++i) {
uint32_t upper = frag_64b[i].x;
uint32_t lower = frag_64b[i].y;
uint32_t upper0 = lane_03 ? upper : lower;
uint32_t lower0 = lane_03 ? lower : upper;
upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);

lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 1, 4);
frag_64b[i].x = __byte_perm(upper0, lower0, selector_upper);
frag_64b[i].y = __byte_perm(upper0, lower0, selector_lower);
}
}



template <typename Fragment>
CUTLASS_DEVICE void permute_Cregs_fp8(Fragment &frag) {

static_assert(decltype(size<0, 0>(frag))::value == 2);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 4);
Tensor frag_64b = group_modes<1, 3>(recast<uint2>(frag));
#pragma unroll
for (int mi = 0; mi < size<1>(frag_64b); ++mi) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag_64b) / 2; ++i) {
cutlass::swap(frag_64b(make_coord(_0{}, _1{}, 2 * i), mi), frag_64b(make_coord(_0{}, _0{}, 2 * i + 1), mi));
}
}
}



template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment &out) {

static_assert(decltype(size<0, 0>(out))::value == 2);
static_assert(decltype(size<0, 1>(out))::value == 2);
static_assert(decltype(size<0, 2>(out))::value % 2 == 0);
static_assert(decltype(stride<0, 0>(out))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 4);
Tensor frag = group_modes<1, 3>(out);
#pragma unroll
for (int mi = 0; mi < size<1>(frag); ++mi) {
#pragma unroll
for (int j = 0; j < size<0, 1>(frag); ++j) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag) / 2; ++i) {
cutlass::swap(frag(make_coord(_1{}, j, 2 * i), mi), frag(make_coord(_0{}, j, 2 * i + 1), mi));
}
}
}
}



template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8_Vcolmajor(Fragment &frag) {

static_assert(decltype(size<0, 0>(frag))::value == 2);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 2 || sizeof(typename Fragment::value_type) == 4);

int quad_idx = threadIdx.x % 4;
bool lane_03 = quad_idx == 0 || quad_idx == 3;

static constexpr int upper_map[4] = {0, 2, 3, 1};



using type2 = std::conditional_t<sizeof(typename Fragment::value_type) == 2, uint32_t, uint64_t>;
Tensor frag_2 = group_modes<1, 3>(recast<type2>(frag));

#pragma unroll
for (int mi = 0; mi < size<1>(frag_2); ++mi) {
#pragma unroll
for (int j = 0; j < size<0, 1>(frag_2); ++j) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag_2) / 2; ++i) {
type2 upper = frag_2(make_coord(_0{}, j, 2 * i), mi);
type2 lower = frag_2(make_coord(_0{}, j, 2 * i + 1), mi);
type2 upper0 = lane_03 ? upper : lower;
type2 lower0 = lane_03 ? lower : upper;
upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);

lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 2, 4);
frag_2(make_coord(_0{}, j, 2 * i), mi) = lane_03 ? upper0 : lower0;
frag_2(make_coord(_0{}, j, 2 * i + 1), mi) = lane_03 ? lower0 : upper0;
}
}
}

}



template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_softcap(Tensor<Engine, Layout> &tensor, float const softcap){
#pragma unroll
for (int i = 0; i < size(tensor); ++i) {
tensor(i) = cutlass::fast_tanh(tensor(i) * softcap);
}
}

template <typename Engine, typename Layout>
CUTLASS_DEVICE auto calculate_dtanh(Tensor<Engine, Layout> &tensor){
Tensor out = make_fragment_like<float>(tensor);
#pragma unroll
for (int i = 0; i < size(tensor); ++i) {
out(i) = 1.f - (tensor(i) * tensor(i));
}
return out;
}



template<class T>
CUTE_DEVICE T warp_prefix_sum(T val) {
int lane = threadIdx.x % cutlass::NumThreadsPerWarp;
CUTLASS_PRAGMA_UNROLL
for (int i = 1; i < cutlass::NumThreadsPerWarp; i <<= 1) {
T partial_sum = __shfl_up_sync(0xffffffff, val, i);
if (lane >= i) { val += partial_sum; }
}
return val;
}



template<class T>
CUTE_DEVICE T warp_uniform(T a) {
return __shfl_sync(0xffffffff, a, 0);
}



CUTLASS_DEVICE
int canonical_warp_group_idx_nosync() {
return threadIdx.x / cutlass::NumThreadsPerWarpGroup;
}



}
""",
}
# ======================= END FlashAttention-3 hopper headers =======================
FX__DIGEST = _fx_hash.sha256(_fx_json.dumps(FX__FILES, sort_keys=True).encode()).hexdigest()


def _fx_files():
    return dict(FX__FILES)


def _fx_norm(src):
    """prefill-C plain: main's slim.py strip_c with --indent (same code): C/C++ comments outside string / char literals removed (a
    block comment becomes one space plus its newlines), trailing and leading whitespace stripped per line, line count kept."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "\n":
                    break
                j += 1
            if j < n and src[j] == c:
                out.append(src[i:j + 1]); i = j + 1
            else:
                out.append(c); i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            if src[i:j].rstrip(" \t\r").endswith("\\"):
                out.append(src[i:j]); i = j
                continue
            i = j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            assert j >= 0, "unterminated block comment"
            out.append(" " + "\n" * src.count("\n", i, j + 2)); i = j + 2
            continue
        out.append(c); i += 1
    lines = [line.rstrip(" \t") for line in "".join(out).split("\n")]
    lines = [line if k and lines[k - 1].endswith("\\") else line.lstrip(" \t") for k, line in enumerate(lines)]
    return "\n".join(lines)


def _fx_s1(s, old, new):
    """prefill-C plain: replace the one occurrence of old in s (the asserted edits of CNGS_headers / _cngn_sources). The header texts
    (FX__FILES) and this file's C/C++ strings are in slim.py --indent's form, while those edits' anchors were written against the
    original texts; when old isn't found as written, the anchor in that stripped form is used (an edit that only changes a comment is
    then a no-op: the comment isn't in the text)."""
    if s.count(old) == 1:
        return s.replace(old, new)
    o2 = _fx_norm(old)
    if not o2.strip() and not _fx_norm(new).strip():
        return s
    assert s.count(o2) == 1, (old[:100], s.count(old), s.count(o2))
    return s.replace(o2, new)
FX__CPP = ("torch::Tensor fx_dense_fwd(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t);\n"
           "int64_t fx_nsplit(int64_t, int64_t, int64_t, int64_t);")
FX__FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
             "-DNDEBUG", "-DFLASHATTENTION_DISABLE_BACKWARD", "-DCUTE_USE_PACKED_TUPLE=1", "-DCUTLASS_ENABLE_GDC_FOR_SM90",
             "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED", "-DFA_TREEM=4"]


def _fx_cutlass_inc():
    import importlib.util
    roots = []
    try:
        spec = importlib.util.find_spec("flashinfer")
        if spec is not None and spec.submodule_search_locations:
            roots += list(spec.submodule_search_locations)
    except Exception:
        pass
    roots += [_fx_os.path.join(p, "flashinfer") for p in _fx_sys.path if p]
    for r in roots:
        c = _fx_os.path.join(r, "data", "cutlass", "include")
        if _fx_os.path.isdir(_fx_os.path.join(c, "cute")):
            return c
    raise RuntimeError("FX_: cutlass headers not found")


def _fx_load():
    files = _fx_files()
    host, cpp, fns = files["fx_host.cu"], FX__CPP, ["fx_dense_fwd", "fx_nsplit"]
    try:
        host, cpp, fns = host + KVS_into_src(host), cpp + KVS__CPP, fns + ["fx_dense_fwd_into"]
    except Exception:
        pass
    tok = _fx_hash.sha256((FX__DIGEST + host).encode()).hexdigest()[:12] if len(fns) == 3 else _fx_hash.sha256(FX__DIGEST.encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfb_fx_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfb_fx_" + tok, cpp_sources=cpp, cuda_sources=host, functions=fns,
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=FX__FLAGS, verbose=False)


class _FxLazy:
    """Background build; .mod() is the extension, or None if it could not be built (then the existing FA3 path is used)."""

    def __init__(self):
        self._r, self._e = None, None
        self._t = _threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        try:
            self._r = _fx_load()
        except BaseException as e:
            self._e = e

    def mod(self):
        self._t.join()
        return self._r






KVS__SHAPES = {(4, 3012, 753, 80753)}
KVS__NCTA = 4
KVS__RT = {}
KVS__USE = {}
KVS__CPP = ("\ntorch::Tensor fx_dense_fwd_into(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
            "torch::Tensor, double, int64_t, torch::Tensor);")
KVS__G_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>


template <int U>
__global__ void __launch_bounds__(512, 1) kvs_gather(const uint4* __restrict__ kc, const uint4* __restrict__ vc, const int* __restrict__ pt,
int ntok, uint4* __restrict__ kd, uint4* __restrict__ vd) {
const int lane = threadIdx.x & 31, sub = lane >> 3, part = lane & 7;
const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = gridDim.x * (blockDim.x >> 5);
for (int base = gw * 4 * U; base < ntok; base += nw * 4 * U) {
uint4 k[U], v[U]; int ok[U];
#pragma unroll
for (int j = 0; j < U; j++) {
const int t = base + j * 4 + sub;
ok[j] = t < ntok;
int r = ok[j] ? __ldg(pt + t) : 0; r = r < 0 ? 0 : r;
const size_t s = (size_t)r * 8 + part;
if (ok[j]) { k[j] = __ldcs(kc + s); v[j] = __ldcs(vc + s); }
}
#pragma unroll
for (int j = 0; j < U; j++) {
const int t = base + j * 4 + sub;
if (ok[j]) { const size_t d = (size_t)t * 8 + part; __stcs(kd + d, k[j]); __stcs(vd + d, v[j]); }
}
}
}
void kvs_gather_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, torch::Tensor vd, int64_t nctas) {
TORCH_CHECK(pt.is_contiguous() && pt.scalar_type() == at::kInt && kd.is_contiguous() && vd.is_contiguous());
TORCH_CHECK(kd.numel() >= pt.numel() * 128 && vd.numel() >= pt.numel() * 128);
kvs_gather<8><<<(int)nctas, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(kc.data_ptr()), reinterpret_cast<const uint4*>(vc.data_ptr()),
pt.data_ptr<int>(), (int)pt.numel(), reinterpret_cast<uint4*>(kd.data_ptr()), reinterpret_cast<uint4*>(vd.data_ptr()));
}
"""
KVS__G = _bg_load(name="pffa_kvsg_v1", cpp_sources="void kvs_gather_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, "
                  "torch::Tensor vd, int64_t nctas);", cuda_sources=KVS__G_SRC, functions=["kvs_gather_launch"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def KVS_into_src(host):
    """fx_dense_fwd's text from FX_'s host source, renamed fx_dense_fwd_into, with the output taken from the caller (asserted edits)"""
    def s1(t, old, new):
        return _fx_s1(t, old, new)   # prefill-GN plain: exact, else the anchor in slim.py's form
    i = host.index("torch::Tensor fx_dense_fwd(")
    j = host.index("\n}\n", i) + 3
    fn = s1(host[i:j], "torch::Tensor fx_dense_fwd(", "torch::Tensor fx_dense_fwd_into(")
    fn = s1(fn, "double softmax_scale, int64_t max_seqlen_q) {", "double softmax_scale, int64_t max_seqlen_q, torch::Tensor out_into) {")
    fn = s1(fn, "    auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));\n",
            "    TORCH_CHECK(out_into.is_contiguous() && out_into.dim() == 3 && out_into.size(0) == T && out_into.size(1) == 16 && "
            "out_into.size(2) == 64 && out_into.scalar_type() == at::kBFloat16);\n"
            "    auto out = out_into;   // prefill-FA KVS: a sequence range of the caller's [T, 16, 64] output\n")
    return "\n// prefill-FA KVS: fx_dense_fwd with the caller's output buffer (same body otherwise)\n" + fn


def KVS_prepare(device):
    KVS__RT["side"] = torch.cuda.Stream(device)
    KVS__RT["s3"] = torch.cuda.Stream(device)


def KVS_mod(B, T, L, S):
    """(FX_ extension, gather launcher) when the call is a KVS shape and every piece is built, else None (shape-only, cached)"""
    key = (B, T, L, S)
    if key not in KVS__USE:
        use = None
        if key in KVS__SHAPES and "s3" in KVS__RT:
            m = FX__ext.mod()
            if m is not None and hasattr(m, "fx_dense_fwd_into"):
                try:
                    use = (m, KVS__G.kvs_gather_launch)
                except BaseException:
                    use = None
        KVS__USE[key] = use
    return KVS__USE[key]


def KVS_attn(kvs, data, cfg, q8, kd8, vd8, B, L, S):
    """KVS: kv_gather(0 .. H-1) -> FX_(0 .. H-1) on the current stream; side: the 4-CTA copy of H .. B-1; s3: FX_(H .. B-1); both write
    one [B * L, 16, 64] output"""
    m, gather = kvs
    H = B // 2
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"].contiguous()
    cs, cu = data["cache_seqlens"], data["cu_seqlens_q"]
    ks, vs = data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float()
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    out = torch.empty((B * L, 16, 64), dtype=torch.bfloat16, device=q8.device)
    kv = lambda t8, b0, b1: t8[b0 * S:b1 * S].view(torch.float8_e4m3fn).view(b1 - b0, S, 2, 64)
    cu_h = cu[:H + 1]
    main, side, s3 = torch.cuda.current_stream(), KVS__RT["side"], KVS__RT["s3"]
    KVG__ext.kv_gather_launch(kc, vc, pt[:H], kd8[:H * S], vd8[:H * S])
    side.wait_stream(main)
    with torch.cuda.stream(side):
        gather(kc, vc, pt[H:], kd8[H * S:], vd8[H * S:], KVS__NCTA)
    m.fx_dense_fwd_into(q8[:H * L], kv(kd8, 0, H), kv(vd8, 0, H), cs[:H], cu_h, ks, vs, scale, L, out[:H * L])
    s3.wait_stream(side)
    with torch.cuda.stream(s3):
        m.fx_dense_fwd_into(q8[H * L:], kv(kd8, H, B), kv(vd8, H, B), cs[H:], cu_h, ks, vs, scale, L, out[H * L:])
    main.wait_stream(s3)
    return out


FX__ext = _FxLazy()
FX__SPLITS = {}


def FX_use(B, T, L, S):
    """True when FX_ handles this full-attention call: FX_ built and FA3's own heuristic gives 1 split (shape-only, cached)."""
    key = (B, T, L, S)
    if key not in FX__SPLITS:
        m = FX__ext.mod()
        FX__SPLITS[key] = m is not None and int(m.fx_nsplit(B, T, S, L)) == 1
    return FX__SPLITS[key]



# ======================= BEGIN FlashAttention-3 hopper headers, FXS_ edits (sgl-attn f89bc23; BSD-3-Clause, text in _LICENSE_FA3; changes listed in the license block at the top of this file) =======================
FXS__PATCH = {
    'epilogue_fwd.hpp': [
        (r"""int32_t const nheads_kv;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
};


""",
         r"""int32_t const nheads_kv;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
void const* ng_gate = nullptr;
int64_t ng_gate_row_stride = 0;
float ng_eps = 0.f;
};


"""),
        (r"""int const* seqused = nullptr;
};
""",
         r"""int const* seqused = nullptr;
void const* ng_gate = nullptr;
int64_t ng_gate_row_stride = 0;
float ng_eps = 0.f;
};
"""),
        (r"""cutlass::FastDivmod(qhead_per_khead),
tma_store_O, args.cu_seqlens, args.seqused};
}
""",
         r"""cutlass::FastDivmod(qhead_per_khead),
tma_store_O, args.cu_seqlens, args.seqused, args.ng_gate, args.ng_gate_row_stride, args.ng_eps};
}
"""),
        (r"""} else {

PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
""",
         r"""} else {

if (params.ng_gate != nullptr) {
static_assert(kHeadDimV == 64 && kGmemElemsPerStore == 8 && kGmemThreadsPerRow == 8 && sizeof(Element) == 2, "NGF layout");
Tensor tOcO_ng = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
int const ng_qhpk = params.qhead_per_khead_divmod.divisor;
int const ng_lane8 = thread_idx % kGmemThreadsPerRow;
__nv_bfloat16 const* ng_gate = static_cast<__nv_bfloat16 const*>(params.ng_gate);
#pragma unroll
for (int m = 0; m < size<1>(tOrO); ++m) {
int const ng_idx = m_block * kBlockM + get<0>(tOcO_ng(_0{}, m, _0{}));
int ng_hq;
int const ng_tok = params.qhead_per_khead_divmod.divmod(ng_hq, ng_idx);
bool const ng_valid = ng_idx < seqlen_o * ng_qhpk;
__nv_bfloat162 ob[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
Element e0 = tOrO(2 * i, m, _0{}), e1 = tOrO(2 * i + 1, m, _0{});
ob[i] = __halves2bfloat162(reinterpret_cast<__nv_bfloat16 const&>(e0), reinterpret_cast<__nv_bfloat16 const&>(e1));
}
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(ob[i]); ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); }
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rstd = rsqrtf(ss / 64.0f + params.ng_eps);
if (ng_valid) {
int const ng_head = bidh * ng_qhpk + ng_hq;
const uint4 graw = *reinterpret_cast<const uint4*>(ng_gate + (int64_t)(offset_o + ng_tok) * params.ng_gate_row_stride + ng_head * 64 + 8 * ng_lane8);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
__nv_bfloat162 yv[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 acc = __bfloat1622float2(ob[i]);
acc.x *= rstd; acc.y *= rstd;
const float2 g = __bfloat1622float2(g2[i]);
acc.x *= __fdividef(1.0f, 1.0f + __expf(-g.x));
acc.y *= __fdividef(1.0f, 1.0f + __expf(-g.y));
yv[i] = __float22bfloat162_rn(acc);
}
Element* ng_o = params.ptr_O + (int64_t)(offset_o + ng_tok) * get<0>(params.stride_O) + (int64_t)ng_head * get<2>(params.stride_O) + 8 * ng_lane8;
*reinterpret_cast<uint4*>(ng_o) = *reinterpret_cast<const uint4*>(yv);
}
}
} else
PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
"""),
    ],
    'flash.h': [
        (r"""bool head_swizzle;
bool prepare_varlen_pdl;
""",
         r"""bool head_swizzle;
int const* tile_list = nullptr;
int tile_list_maxlen = 0, tile_list_nbins = 0;
bool prepare_varlen_pdl;
"""),
        (r"""bool prepare_varlen_pdl;

""",
         r"""bool prepare_varlen_pdl;
void const* ng_gate = nullptr;
int64_t ng_gate_row_stride = 0;
float ng_eps = 0.f;

"""),
    ],
    'flash_fwd_launch_template.h': [
        (r"""static constexpr bool Sort = !Is_local;
using SchedulerPersistent = std::conditional_t<Varlen,
""",
         r"""static constexpr bool Sort = !Is_local;
#ifdef FA_STATIC_LIST
using SchedulerPersistent = flash::StaticListTileScheduler<Split>;
#else
using SchedulerPersistent = std::conditional_t<Varlen,
"""),
        (r""">;
using SchedulerSingleTile = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;
""",
         r""">;
#endif
using SchedulerSingleTile = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;
"""),
        (r"""params.h_k,
params.cu_seqlens_q, params.seqused_q
};
""",
         r"""params.h_k,
params.cu_seqlens_q, params.seqused_q,
params.ng_gate, params.ng_gate_row_stride, params.ng_eps
};
"""),
        (r"""params.varlen_batch_idx_ptr,
params.num_nheads_in_l2_ptr
};
""",
         r"""params.varlen_batch_idx_ptr,
params.num_nheads_in_l2_ptr,
params.tile_list, params.tile_list_maxlen, params.tile_list_nbins
};
"""),
    ],
    'fx_host.cu': [
        (r"""const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
""",
         r"""const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
flash::prepare_varlen_num_blocks_kernel<1, true><<<1, 32, 0, stream>>>(
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
"""),
        (r"""params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}
""",
         r"""params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
"""),
        (r"""}


int64_t fx_nsplit(int64_t B, int64_t T, int64_t S, int64_t max_seqlen_q) {
""",
         r"""}

#ifdef FA_STATIC_LIST

torch::Tensor fx_dense_fwd_list(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q,
torch::Tensor tile_list, int64_t maxlen, int64_t nbins) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = k.size(0), T = q.size(0), S = k.size(1);
TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && k.is_contiguous());
TORCH_CHECK(k.dim() == 4 && k.size(2) == 2 && k.size(3) == 64 && v.sizes() == k.sizes());
TORCH_CHECK(FA_VCOL ? (v.stride(1) == 1 && v.stride(3) == S) : v.is_contiguous());
Flash_fwd_params p{};
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.seqlen_k = S; p.seqlen_k_rounded = ((S + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.q_ptr = q.data_ptr(); p.k_ptr = k.data_ptr(); p.v_ptr = v.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2); p.k_batch_stride = k.stride(0);
p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2); p.v_batch_stride = v.stride(0);
p.v_dim_stride = v.stride(3);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.is_e4m3 = true; p.is_causal = true; p.pack_gqa = true; p.pagedkv_tma = false;
p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = true; p.varlen_sort_batches = true; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int *>(1);
p.num_splits = get_num_splits(p);
TORCH_CHECK(p.num_splits == 1, "fx dense: only the no-split instantiation is built");
TORCH_CHECK(nbins == p.num_sm && tile_list.scalar_type() == at::kInt && tile_list.is_contiguous() && tile_list.numel() == nbins * maxlen,
"FXS: tile list does not match this device");
p.tile_list = tile_list.data_ptr<int>(); p.tile_list_maxlen = (int)maxlen; p.tile_list_nbins = (int)nbins;
p.skip_scheduler_metadata_computation = true;
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, false, false, false, false, true, false, bool(FA_VCOL), false, false>(p, stream);
return out;
}


torch::Tensor fx_dense_fwd_list_ng(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q,
torch::Tensor tile_list, int64_t maxlen, int64_t nbins, torch::Tensor ng_gate_t) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = k.size(0), T = q.size(0), S = k.size(1);
TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && k.is_contiguous());
TORCH_CHECK(k.dim() == 4 && k.size(2) == 2 && k.size(3) == 64 && v.sizes() == k.sizes());
TORCH_CHECK(FA_VCOL ? (v.stride(1) == 1 && v.stride(3) == S) : v.is_contiguous());
Flash_fwd_params p{};
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.seqlen_k = S; p.seqlen_k_rounded = ((S + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.q_ptr = q.data_ptr(); p.k_ptr = k.data_ptr(); p.v_ptr = v.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2); p.k_batch_stride = k.stride(0);
p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2); p.v_batch_stride = v.stride(0);
p.v_dim_stride = v.stride(3);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.is_e4m3 = true; p.is_causal = true; p.pack_gqa = true; p.pagedkv_tma = false;
p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = true; p.varlen_sort_batches = true; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int *>(1);
p.num_splits = get_num_splits(p);
TORCH_CHECK(p.num_splits == 1, "fx dense: only the no-split instantiation is built");
TORCH_CHECK(nbins == p.num_sm && tile_list.scalar_type() == at::kInt && tile_list.is_contiguous() && tile_list.numel() == nbins * maxlen,
"FXS: tile list does not match this device");
p.tile_list = tile_list.data_ptr<int>(); p.tile_list_maxlen = (int)maxlen; p.tile_list_nbins = (int)nbins;
p.skip_scheduler_metadata_computation = true;
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
TORCH_CHECK(ng_gate_t.scalar_type() == at::kBFloat16 && ng_gate_t.stride(1) == 1 && ng_gate_t.size(0) == T && ng_gate_t.size(1) == 1024, "NGF gate");
p.ng_gate = ng_gate_t.data_ptr(); p.ng_gate_row_stride = ng_gate_t.stride(0); p.ng_eps = 1e-5f;
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, false, false, false, false, true, false, bool(FA_VCOL), false, false>(p, stream);
return out;
}
#endif


int64_t fx_nsplit(int64_t B, int64_t T, int64_t S, int64_t max_seqlen_q) {
"""),
    ],
    'grouped_prepare.cuh': [
        (r"""
asm volatile("griddepcontrol.wait;" ::: "memory");
}
""",
         r"""
}
"""),
    ],
    'mainloop_fwd_sm90_tma_gmma_ws.hpp': [
        (r"""

bool const pfb_qf = !Use_TMA_Q && !HasQv && !PagedKVNonTMA && work_idx == 0;
if constexpr (!Use_TMA_Q && !HasQv) {
if (pfb_qf) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Q = shared_storage.pipelines.barrier_Q;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
barrier_Q.arrive();
}
}
if (should_load_KV) {
""",
         r"""
if (should_load_KV) {
"""),
        (r"""}
} else if (!pfb_qf) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
""",
         r"""}
} else {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
"""),
    ],
    'mask.h': [
        (r"""int const col_limit_sink = sink_token_length - n_block * kBlockN;
bool const fmk_ok = attention_chunk_divmod.divisor == 0 && sink_token_length == 0 && n_block >= 0;
#pragma unroll
""",
         r"""int const col_limit_sink = sink_token_length - n_block * kBlockN;
#pragma unroll
"""),
        (r"""}
if (fmk_ok) {
constexpr int kNCol = decltype(size<1>(tSrS_rowcol))::value;
bool fmk_layout = (kNCol % 2 == 0) && (kNCol / 2 <= 31);
#pragma unroll
for (int n = 0; n < kNCol; ++n) { fmk_layout &= int(get<Col>(t0ScS_rowcol(m, n))) == 8 * (n / 2) + (n % 2); }
if (fmk_layout) {
auto fmk_bits = [](int lo, int hi) -> uint32_t {
lo = max(lo, 0); hi = min(hi, kNCol / 2);
return hi > lo ? (((1u << hi) - 1u) & ~((1u << lo) - 1u)) : 0u;
};

uint32_t const fmk_e = fmk_bits((col_limit_left + 7) >> 3, (col_limit_right + 7) >> 3);
uint32_t const fmk_o = fmk_bits((col_limit_left + 6) >> 3, (col_limit_right + 6) >> 3);
#pragma unroll
for (int n = 0; n < kNCol; ++n) {
uint32_t const fmk_b = (n & 1) ? fmk_o : fmk_e;
if (!((fmk_b >> (n / 2)) & 1u)) { tSrS_rowcol(m, n) = -INFINITY; }
}
} else {
uint32_t const fmk_w = uint32_t(max(col_limit_right - col_limit_left, 0));
#pragma unroll
for (int n = 0; n < kNCol; ++n) {
int const col_idx = int(get<Col>(t0ScS_rowcol(m, n)));
if (!(uint32_t(col_idx - col_limit_left) < fmk_w)) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
#pragma unroll
""",
         r"""}
#pragma unroll
"""),
        (r"""if (col_idx >= col_limit_right || (col_idx < col_limit_left && col_idx >= col_limit_sink)) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
""",
         r"""if (col_idx >= col_limit_right || (col_idx < col_limit_left && col_idx >= col_limit_sink)) { tSrS_rowcol(m, n) = -INFINITY; }
}
"""),
    ],
    'tile_scheduler.hpp': [
        (r"""int const* const num_nheads_in_l2_ptr = nullptr;
};
""",
         r"""int const* const num_nheads_in_l2_ptr = nullptr;
int const* const tile_list = nullptr;
int const tile_list_maxlen = 0, tile_list_nbins = 0;
};
"""),
        (r"""return {current_work.tile_idx + int(gridDim.x)};
}
""",
         r"""return {current_work.tile_idx + int(gridDim.x)};
}

};






template<bool Split=false>
class StaticListTileScheduler {
static_assert(!Split, "FXS: no-split only");

public:

using SharedStorage = int;

struct Params {
int const* list;
int maxlen, nbins;
};

static Params
to_underlying_arguments(TileSchedulerArguments const& args) {
return {args.tile_list, args.tile_list_maxlen, args.tile_list_nbins};
}

static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(num_sm)};
}

struct WorkTileInfo {
int k, code;

CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return code >= 0;
}

CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
return {code & 0xFFFF, (code >> 16) & 0xFF, (code >> 24) & 0x7F, 0};
}
};

CUTLASS_DEVICE
StaticListTileScheduler(SharedStorage* const smem_scheduler) {};

CUTLASS_DEVICE
WorkTileInfo
fetch(Params const& params, int k) const {
int const c = int(blockIdx.x);
int const code = (c < params.nbins && k < params.maxlen) ? params.list[c * params.maxlen + k] : -1;
return {k, code};
}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
return fetch(params, 0);
}

CUTLASS_DEVICE
void
init_consumer() const {}

CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
return fetch(params, current_work.k + 1);
}
"""),
    ],
}
# ======================= END FlashAttention-3 hopper headers, FXS_ edits =======================


def _fxs_files():
    files = dict(FX__FILES)
    for name, ops in FXS__PATCH.items():
        t = files[name]
        for old, new in ops:
            assert t.count(old) == 1, ('FXS__PATCH', name)
            t = t.replace(old, new, 1)
        files[name] = t
    return files


FXS__DIGEST = _fx_hash.sha256(_fx_json.dumps(_fxs_files(), sort_keys=True).encode()).hexdigest()
FXS__CPP = ("torch::Tensor fx_dense_fwd_list(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, torch::Tensor, int64_t, int64_t);\n"
            "torch::Tensor fx_dense_fwd_list_ng(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, torch::Tensor, int64_t, int64_t, torch::Tensor);\n"
            "int64_t fx_nsplit(int64_t, int64_t, int64_t, int64_t);")
FXS__SHAPES = ((1, 16384, 49152), (1, 16384, 81920))
FXS__PLANS = {}







VCMP__EDITS = (
    ("flash_fwd_launch_template.h", "{params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0},",
     "cute::conditional_return<!V_colmajor>(make_stride(params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? "
     "params.vnew_batch_stride : 0), make_stride(_1{}, params.vnew_row_stride, params.vnew_head_stride, !is_varlen_k_new ? "
     "params.vnew_batch_stride : 0)),", 1),
    ("mainloop_fwd_sm90_tma_gmma_ws.hpp", "params.ptr_V, params.headdim_v, params.stride_V,",
     "params.ptr_V, params.headdim_v, cute::conditional_return<!V_colmajor>(params.stride_V, params.stride_K),", 2),
    ("mainloop_fwd_sm90_tma_gmma_ws.hpp", "StrideV const stride_Qv;", "StrideQK const stride_Qv;", 1),
    ("mainloop_fwd_sm90_tma_gmma_ws.hpp", "if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }",
     "if constexpr (Is_FP8) { flash::permute_Cregs_fp8(tSrS); }", 3),
    ("mainloop_fwd_sm90_tma_gmma_ws.hpp", "if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }", "", 3),
)
VCMP__ON = [False]


def VCMP_files(files):
    f = dict(files)
    for fn, old, new, n in VCMP__EDITS:
        lines = f[fn].split("\n")
        idx = [i for i, l in enumerate(lines) if l.split("//")[0].strip() == old]
        assert len(idx) == n, (fn, old[:60], len(idx))
        for i in idx:
            lines[i] = new
        f[fn] = "\n".join(lines)
    return f


VCMP__SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>



__global__ void __launch_bounds__(256) kv_gather_vt(const uint4* __restrict__ kc, const uint4* __restrict__ vc, const int* __restrict__ pt,
int ntok, int S, uint4* __restrict__ kd, unsigned char* __restrict__ vt) {
asm volatile("griddepcontrol.launch_dependents;");
__shared__ uint32_t sv[128][33];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ntile = ntok >> 7;
for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
const int t0 = tile << 7;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int tt = (tid >> 3) + 32 * i, part = tid & 7, t = t0 + tt;
int r = __ldg(pt + t); r = r < 0 ? 0 : r;
const size_t s = (size_t)r * 8 + part;
const uint4 k = __ldcs(kc + s), v = __ldcs(vc + s);
__stcs(kd + (size_t)t * 8 + part, k);
sv[tt][part * 4 + 0] = v.x; sv[tt][part * 4 + 1] = v.y; sv[tt][part * 4 + 2] = v.z; sv[tt][part * 4 + 3] = v.w;
}
__syncthreads();
uint32_t w[16];
#pragma unroll
for (int r = 0; r < 16; ++r) w[r] = sv[16 * warp + r][lane];
uint32_t o[4][4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t a0 = __byte_perm(w[2 * q], w[2 * q + 1], 0x5140), a1 = __byte_perm(w[2 * q], w[2 * q + 1], 0x7362);
const uint32_t c0 = __byte_perm(w[8 + 2 * q], w[9 + 2 * q], 0x5140), c1 = __byte_perm(w[8 + 2 * q], w[9 + 2 * q], 0x7362);
o[0][q] = __byte_perm(a0, c0, 0x5410); o[1][q] = __byte_perm(a0, c0, 0x7632);
o[2][q] = __byte_perm(a1, c1, 0x5410); o[3][q] = __byte_perm(a1, c1, 0x7632);
}
const int b = t0 / S, s0 = t0 - b * S + 16 * warp;
#pragma unroll
for (int j = 0; j < 4; ++j)
__stcs(reinterpret_cast<uint4*>(vt + ((size_t)b * 128 + 4 * lane + j) * S + s0), make_uint4(o[j][0], o[j][1], o[j][2], o[j][3]));
__syncthreads();
}
}
void kv_gather_vt_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, torch::Tensor vt) {
const int ntok = pt.numel(), S = pt.size(1);
TORCH_CHECK(pt.dim() == 2 && S % 128 == 0 && kd.numel() == (int64_t)ntok * 128 && vt.numel() == (int64_t)ntok * 128);
static int sms = 0; if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
const int ntile = ntok >> 7, grid = ntile < sms * 8 ? ntile : sms * 8;
kv_gather_vt<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(kc.data_ptr()), reinterpret_cast<const uint4*>(vc.data_ptr()), pt.data_ptr<int>(), ntok, S,
reinterpret_cast<uint4*>(kd.data_ptr()), reinterpret_cast<unsigned char*>(vt.data_ptr()));
}
"""
VCMP__ext = _bg_load(name="okc_pf_vcmp_g1", cpp_sources="void kv_gather_vt_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor kd, torch::Tensor vt);",
                     cuda_sources=VCMP__SRC, functions=["kv_gather_vt_launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     verbose=False)


def VCMP_gather():
    """VCMP__ext once built, or None (then FXS_'s column-major build isn't used)."""
    VCMP__ext._t.join()
    return VCMP__ext._r if VCMP__ext._e is None else None


def _fxs_load():
    files = _fxs_files()
    try:
        files, vc = VCMP_files(files), ["-DFA_VCOL=1"]
    except Exception:
        vc = []
    VCMP__ON[0] = bool(vc)
    tok = _fx_hash.sha256((FXS__DIGEST + " ".join(vc)).encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfb_fxs_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfb_fxs_" + tok, cpp_sources=FXS__CPP, cuda_sources=files["fx_host.cu"], functions=["fx_dense_fwd_list", "fx_dense_fwd_list_ng", "fx_nsplit"],
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=FX__FLAGS + ["-DFA_STATIC_LIST"] + vc, verbose=False)


class _FxsLazy(_FxLazy):
    def _run(self):
        try:
            self._r = _fxs_load()
        except BaseException as e:
            self._e = e


FXS__ext = _FxsLazy()


def FXS_plan(B, L, S, nbins):
    """Balanced static tile list for FX_'s causal dense call (PackGQA, 192-row m-blocks, 160-key n-blocks, 2 kv heads): tile cost =
    key blocks - 4.6 (pfB-e56b: 1.449 us per block - 6.7 us); LPT, then move / swap between the heaviest and lightest CTA until no
    improvement. Returns (flat list, maxlen)."""
    import heapq, math
    nmb = math.ceil(L * 8 / 192)
    items = []
    for b in range(B):
        for mb in range(nmb):
            keys = min(S, S - L + min(L, (mb + 1) * 24))
            cost = math.ceil(keys / 160) - 4.6
            for h in range(2):
                items.append((cost, mb | (h << 16) | (b << 24)))
    items.sort(key=lambda t: (-t[0], t[1]))
    loads = [0.0] * nbins
    bins = [[] for _ in range(nbins)]
    heap = [(0.0, i) for i in range(nbins)]
    for c, code in items:
        l, i = heapq.heappop(heap)
        loads[i] += c; bins[i].append((c, code)); heapq.heappush(heap, (loads[i], i))
    for _ in range(100000):
        hi = max(range(nbins), key=lambda i: (loads[i], -i)); lo = min(range(nbins), key=lambda i: (loads[i], i))
        gap = loads[hi] - loads[lo]
        best = None
        for x in bins[hi]:
            if 0 < x[0] < gap:
                v = max(loads[hi] - x[0], loads[lo] + x[0])
                if best is None or v < best[0]:
                    best = (v, x, None)
            for y in bins[lo]:
                d = x[0] - y[0]
                if 0 < d < gap:
                    v = max(loads[hi] - d, loads[lo] + d)
                    if best is None or v < best[0]:
                        best = (v, x, y)
        if best is None or best[0] >= loads[hi] - 1e-9:
            break
        _, x, y = best
        bins[hi].remove(x); bins[lo].append(x); loads[hi] -= x[0]; loads[lo] += x[0]
        if y is not None:
            bins[lo].remove(y); bins[hi].append(y); loads[lo] -= y[0]; loads[hi] += y[0]
    maxlen = max(len(x) for x in bins)
    flat = []
    for x in bins:
        x = sorted(x, key=lambda t: (-t[0], t[1]))
        flat += [t[1] for t in x] + [-1] * (maxlen - len(x))
    assert sorted(t for t in flat if t >= 0) == sorted(code for _, code in items)
    return flat, maxlen


def FXS_prepare(device):
    nbins = torch.cuda.get_device_properties(device).multi_processor_count
    for (B, L, S) in FXS__SHAPES:
        flat, maxlen = FXS_plan(B, L, S, nbins)
        FXS__PLANS[(B, B * L, L, S)] = (torch.tensor(flat, dtype=torch.int32, device=device), maxlen, nbins)



LT2_SRC = r"""
#include <torch/extension.h>
#include <cublasLt.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
static cublasLtHandle_t H = nullptr;
struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> res; };
static std::vector<Plan> plans;
int64_t lt_plan(int64_t M, int64_t N, int64_t K, int64_t want, int64_t ws) {
if (!H) cublasLtCreate(&H);
Plan p;
cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t));
cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof(n));
cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K);
cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N);
cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
size_t w = ws; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w));
p.res.resize(want); int got = 0;
cublasLtMatmulAlgoGetHeuristic(H, p.op, p.a, p.b, p.c, p.c, pref, (int)want, p.res.data(), &got);
p.res.resize(got);
cublasLtMatmulPreferenceDestroy(pref);
plans.push_back(p);
return ((int64_t)(plans.size() - 1) << 16) | got;
}
void lt_run(int64_t pid, int64_t ai, torch::Tensor x, torch::Tensor W, torch::Tensor y, torch::Tensor ws) {
Plan& p = plans[pid];
float one = 1.f, zero = 0.f;
cublasStatus_t s = cublasLtMatmul(H, p.op, &one, W.data_ptr(), p.a, x.data_ptr(), p.b, &zero, y.data_ptr(), p.c,
y.data_ptr(), p.c, &p.res[ai].algo, ws.data_ptr(), ws.numel(),
at::cuda::getCurrentCUDAStream());
TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed ", (int)s);
}
std::vector<int64_t> lt_info(int64_t pid, int64_t ai) {
Plan& p = plans[pid]; int v[5] = {0, 0, 0, 0, 0}; size_t sz;
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_ID, &v[0], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &v[1], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v[2], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &v[3], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &v[4], sizeof(int), &sz);
return {v[0], v[1], v[2], v[3], v[4], (int64_t)p.res[ai].workspaceSize};
}
"""
LT2_ext = _bg_load(name="pfb_lt2_v1", cpp_sources=LT2_SRC, functions=["lt_plan", "lt_run", "lt_info"], with_cuda=True,
                   extra_ldflags=["-lcublasLt"], extra_cflags=["-O2"], verbose=False)

LT2_PICK = {("qkv_gate", 16384): 24, ("o", 16384): 201, ("pooler", 16384): 29, ("unpooler", 16384): 201,
            ("qkv_gate", 3012): 496, ("pooler", 3012): 24}


LT3_WS0_ONLY = {("o", 3012): 501, ("unpooler", 3012): 501, ("o", 753): 20, ("unpooler", 753): 20}
LT3_WS0 = [('o', 753), ('o', 3012), ('unpooler', 753), ('unpooler', 3012)] + [('qkv_gate', 16384), ('o', 16384), ('pooler', 16384), ('unpooler', 16384)]
LT2_WS_BYTES = 64 << 20


def LT2_select(dense):
    """{(layer, m): (plan id, algo index)} for the LT2_PICK tiles that cuBLASLt offers and that are bitwise equal to torch.mm."""
    dev = dense["qkv_gate"].device
    ws = torch.empty(LT2_WS_BYTES, dtype=torch.uint8, device=dev)
    ws0 = ws[:0]
    sel, log = {}, []
    try:
        for (layer, m), tile in list(LT2_PICK.items()) + list(LT3_WS0_ONLY.items()):
            w = dense[layer]
            n, k = w.shape
            x = torch.randn(m, k, device=dev).to(torch.bfloat16)
            ref = torch.mm(x, w.t())
            y = torch.empty_like(ref)
            kept = None
            for wsb, wst in ((0 if (layer, m) in LT3_WS0 else None, ws0), (None if (layer, m) in LT3_WS0_ONLY else LT2_WS_BYTES, ws)):
                if wsb is None:
                    continue
                r = LT2_ext.lt_plan(m, n, k, 64, wsb)
                pid, got = r >> 16, r & 0xFFFF
                ai = next((a for a in range(got) if list(LT2_ext.lt_info(pid, a))[1:3] == [tile, 1]), None)
                if ai is None:
                    log.append({"layer": layer, "m": m, "tile": tile, "ws": wsb, "kept": "tile not offered"}); continue
                y.zero_()
                LT2_ext.lt_run(pid, ai, x, w, y, wst)
                same = bool(torch.equal(y, ref))
                log.append({"layer": layer, "m": m, "tile": tile, "ws": wsb, "algo": ai, "bitwise_vs_torch_mm": same})
                if same:
                    kept = (pid, ai, wsb == 0)
                    break
            if kept is not None:
                sel[(layer, m)] = kept
            if log:
                log[-1]["kept"] = ("LT3 ws0" if kept[2] else "LT2") if kept is not None else "default"
            del x, ref, y
    except Exception as e:
        sel, log = {}, [{"error": repr(e)[:200]}]
    print("prepare LT2_select:", log, flush=True)
    return sel, ws






CNG__HOST = r"""



#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include "flash_fwd_launch_template.h"
#include "grouped_prepare.cuh"
#include "grouped_num_splits.cuh"

void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl) {
TORCH_CHECK(params.b <= 31);
const int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
if (params.varlen_sort_batches) {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
} else {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, false>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}
}

static void fill_params(Flash_fwd_params& p, int B, int T, int npages, int seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.page_size = 1; p.num_pages = npages; p.seqlen_k = seqlen_k; p.total_k = npages;
p.seqlen_k_rounded = ((p.seqlen_k + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.is_e4m3 = true; p.pack_gqa = true; p.pagedkv_tma = false;
const bool local = window_left >= 0 && window_left < seqlen_k - 1;
p.is_causal = !local; p.is_local = local;
p.window_size_left = local ? (int)window_left : seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = B <= 992; p.varlen_sort_batches = !local; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int*>(1);
}


int64_t fxp_nsplit(int64_t B, int64_t T, int64_t seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
Flash_fwd_params p{};
fill_params(p, (int)B, (int)T, 1, (int)seqlen_k, max_seqlen_q, window_left);
p.cu_seqlens_q = reinterpret_cast<int*>(1); p.seqused_k = reinterpret_cast<int*>(1); p.page_table = reinterpret_cast<int*>(1);
return get_num_splits(p);
}





__global__ void __launch_bounds__(256) cng_kernel(const float* __restrict__ oacc, const float* __restrict__ lacc,
const __nv_bfloat16* __restrict__ o_direct, const int* __restrict__ nsplit_dyn,
const __nv_bfloat16* __restrict__ gate, int64_t gate_stride,
__nv_bfloat16* __restrict__ out, int T, float eps) {
const int lane = threadIdx.x & 7;
const int row0 = (blockIdx.x * 256 + threadIdx.x) >> 3;
const bool valid = row0 < T * 16;
const int row = valid ? row0 : T * 16 - 1;
const int t = row >> 4, h = row & 15;
__nv_bfloat162 ob[4];
if (nsplit_dyn[0] <= 1) {
const uint4 raw = *reinterpret_cast<const uint4*>(o_direct + ((int64_t)t * 16 + h) * 64 + 8 * lane);
const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = r2[i];
} else {
const float l0 = lacc[(int64_t)h * T + t], l1 = lacc[((int64_t)16 + h) * T + t];
const float lse_max = max(l0, l1);
const float lmc = lse_max == -INFINITY ? 0.0f : lse_max;
float s0 = expf(l0 - lmc), s1 = expf(l1 - lmc);
float lsum = 0.f; lsum += s0; lsum += s1;
const float inv_sum = (lsum == 0.f || lsum != lsum) ? 0.f : 1.f / lsum;
s0 *= inv_sum; s1 *= inv_sum;
const float4* p0 = reinterpret_cast<const float4*>(oacc + ((int64_t)h * T + t) * 64 + 8 * lane);
const float4* p1 = reinterpret_cast<const float4*>(oacc + (((int64_t)16 + h) * T + t) * 64 + 8 * lane);
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
if (s0 > 0.f) { float4 u = p0[0], v = p0[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s0, o[i], a[i]); }
if (s1 > 0.f) { float4 u = p1[0], v = p1[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s1, o[i], a[i]); }
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
}
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(ob[i]); ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); }
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rstd = rsqrtf(ss / 64.0f + eps);
const uint4 graw = *reinterpret_cast<const uint4*>(gate + (int64_t)t * gate_stride + h * 64 + 8 * lane);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
__nv_bfloat162 y[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 acc = __bfloat1622float2(ob[i]);
acc.x *= rstd; acc.y *= rstd;
const float2 g = __bfloat1622float2(g2[i]);
acc.x *= __fdividef(1.0f, 1.0f + __expf(-g.x));
acc.y *= __fdividef(1.0f, 1.0f + __expf(-g.y));
y[i] = __float22bfloat162_rn(acc);
}
if (valid) *reinterpret_cast<uint4*>(out + (int64_t)t * 1024 + h * 64 + 8 * lane) = *reinterpret_cast<const uint4*>(y);
}


torch::Tensor fxp_attn_ng(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left,
torch::Tensor gate, double eps, torch::Tensor sched) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B == 1 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && gate.size(0) == T && gate.size(1) == 1024 && gate.stride(1) == 1);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 2;
const int b_rounded = 4;
const int nvec = p.varlen_sort_batches ? 4 : 3;
auto fopt = q.options().dtype(at::kFloat);
auto oacc = torch::empty({2, 16, T, 64}, fopt);
auto lacc = torch::empty({2, 16, T}, fopt);
auto lse = torch::empty({16, T}, fopt);
auto o_direct = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));


const bool use_sched = sched.defined() && sched.numel() == nvec * b_rounded + 1 && sched.scalar_type() == at::kInt && sched.is_contiguous();
auto meta = use_sched ? sched : torch::empty({nvec * b_rounded + 1}, q.options().dtype(at::kInt));
p.skip_scheduler_metadata_computation = use_sched;
auto out = torch::empty({T, 1024}, q.options().dtype(at::kBFloat16));
p.o_ptr = o_direct.data_ptr(); p.o_row_stride = o_direct.stride(0); p.o_head_stride = o_direct.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.is_fp32 = false;
p.oaccum_ptr = oacc.data_ptr(); p.softmax_lseaccum_ptr = lacc.data_ptr();
p.oaccum_split_stride = oacc.stride(0); p.oaccum_row_stride = oacc.stride(-2); p.oaccum_head_stride = oacc.stride(-3);
p.lseaccum_split_stride = lacc.stride(0); p.lseaccum_head_stride = lacc.stride(-2);
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
if (p.varlen_sort_batches) {
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
} else {
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
}
p.tile_count_semaphore = meta.data_ptr<int>() + nvec * b_rounded; p.tile_count_semaphore_offset = nvec * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
if (p.is_local) {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
} else {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
}
const int rows = T * 16;
cng_kernel<<<(rows * 8 + 255) / 256, 256, 0, stream>>>(oacc.data_ptr<float>(), lacc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(o_direct.data_ptr()), meta.data_ptr<int>(),
reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gate.stride(0), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, (float)eps);
return out;
}
"""
CNG__CPP = ("int64_t fxp_nsplit(int64_t, int64_t, int64_t, int64_t, int64_t);\n"
            "torch::Tensor fxp_attn_ng(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
            "torch::Tensor, double, int64_t, int64_t, torch::Tensor, double, torch::Tensor);")
CNG__FLAGS = [f for f in FX__FLAGS if not f.startswith("-DFA_TREEM")] + ["-DFA_TREEM=2"]


def _cng_load():
    files = _fx_files()
    tok = _fx_hash.sha256((FX__DIGEST + CNG__HOST + 'pfc_tm2').encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfb_cng_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfb_cng_" + tok, cpp_sources=CNG__CPP, cuda_sources=CNG__HOST, functions=["fxp_nsplit", "fxp_attn_ng"],
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=CNG__FLAGS, verbose=False)


class _CngLazy:
    """Background build; .mod() is the extension, or None if it could not be built (then the existing path is used)."""

    def __init__(self):
        self._r, self._e = None, None
        self._t = _threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        try:
            self._r = _cng_load()
        except BaseException as e:
            self._e = e

    def mod(self):
        self._t.join()
        return self._r


CNG__ext = _CngLazy()
_CNG_EMPTY = {}


def _cng_empty_i32(dev):
    if dev not in _CNG_EMPTY:
        _CNG_EMPTY[dev] = torch.empty(0, dtype=torch.int32, device=dev)
    return _CNG_EMPTY[dev]
CNG__USE = {}


def CNG_use(B, T, L, S, wl):
    """True for B == 1 calls FA3's own heuristic splits in exactly 2 (shape-only, cached); wl = window - 1, or -1 for full layers."""
    key = (B, T, L, S, wl)
    if key not in CNG__USE:
        m = CNG__ext.mod() if B == 1 else None
        CNG__USE[key] = m is not None and int(m.fxp_nsplit(B, T, S, L, wl)) == 2
    return CNG__USE[key]





CNGS__HOST = r"""



#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include "flash_fwd_launch_template.h"
#include "grouped_prepare.cuh"
#include "grouped_num_splits.cuh"

void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl) {
TORCH_CHECK(params.b <= 31);
const int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
if (params.varlen_sort_batches) {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
} else {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, false>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}
}

static void fill_params(Flash_fwd_params& p, int B, int T, int npages, int seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.page_size = 1; p.num_pages = npages; p.seqlen_k = seqlen_k; p.total_k = npages;
p.seqlen_k_rounded = ((p.seqlen_k + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.is_e4m3 = true; p.pack_gqa = true; p.pagedkv_tma = false;
const bool local = window_left >= 0 && window_left < seqlen_k - 1;
p.is_causal = !local; p.is_local = local;
p.window_size_left = local ? (int)window_left : seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = B <= 992; p.varlen_sort_batches = !local; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int*>(1);
}


int64_t fxp_nsplit(int64_t B, int64_t T, int64_t seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
Flash_fwd_params p{};
fill_params(p, (int)B, (int)T, 1, (int)seqlen_k, max_seqlen_q, window_left);
p.cu_seqlens_q = reinterpret_cast<int*>(1); p.seqused_k = reinterpret_cast<int*>(1); p.page_table = reinterpret_cast<int*>(1);
return get_num_splits(p);
}





__global__ void __launch_bounds__(256) cng_kernel(const float* __restrict__ oacc, const float* __restrict__ lacc,
const __nv_bfloat16* __restrict__ o_direct, const int* __restrict__ nsplit_dyn,
const __nv_bfloat16* __restrict__ gate, int64_t gate_stride,
__nv_bfloat16* __restrict__ out, int T, float eps) {
const int lane = threadIdx.x & 7;
const int row0 = (blockIdx.x * 256 + threadIdx.x) >> 3;
const bool valid = row0 < T * 16;
const int row = valid ? row0 : T * 16 - 1;
const int t = row >> 4, h = row & 15;
__nv_bfloat162 ob[4];
if (nsplit_dyn[0] <= 1) {
const uint4 raw = *reinterpret_cast<const uint4*>(o_direct + ((int64_t)t * 16 + h) * 64 + 8 * lane);
const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = r2[i];
} else {
const float l0 = lacc[(int64_t)h * T + t], l1 = lacc[((int64_t)16 + h) * T + t];
const float lse_max = max(l0, l1);
const float lmc = lse_max == -INFINITY ? 0.0f : lse_max;
float s0 = expf(l0 - lmc), s1 = expf(l1 - lmc);
float lsum = 0.f; lsum += s0; lsum += s1;
const float inv_sum = (lsum == 0.f || lsum != lsum) ? 0.f : 1.f / lsum;
s0 *= inv_sum; s1 *= inv_sum;
const float4* p0 = reinterpret_cast<const float4*>(oacc + ((int64_t)h * T + t) * 64 + 8 * lane);
const float4* p1 = reinterpret_cast<const float4*>(oacc + (((int64_t)16 + h) * T + t) * 64 + 8 * lane);
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
if (s0 > 0.f) { float4 u = p0[0], v = p0[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s0, o[i], a[i]); }
if (s1 > 0.f) { float4 u = p1[0], v = p1[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s1, o[i], a[i]); }
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
}
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(ob[i]); ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); }
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rstd = rsqrtf(ss / 64.0f + eps);
const uint4 graw = *reinterpret_cast<const uint4*>(gate + (int64_t)t * gate_stride + h * 64 + 8 * lane);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
__nv_bfloat162 y[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 acc = __bfloat1622float2(ob[i]);
acc.x *= rstd; acc.y *= rstd;
const float2 g = __bfloat1622float2(g2[i]);
acc.x *= __fdividef(1.0f, 1.0f + __expf(-g.x));
acc.y *= __fdividef(1.0f, 1.0f + __expf(-g.y));
y[i] = __float22bfloat162_rn(acc);
}
if (valid) *reinterpret_cast<uint4*>(out + (int64_t)t * 1024 + h * 64 + 8 * lane) = *reinterpret_cast<const uint4*>(y);
}


torch::Tensor fxp_attn_ng(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left,
torch::Tensor gate, double eps, torch::Tensor sched) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B == 1 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && gate.size(0) == T && gate.size(1) == 1024 && gate.stride(1) == 1);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 2;
const int b_rounded = 4;
const int nvec = p.varlen_sort_batches ? 4 : 3;
auto fopt = q.options().dtype(at::kFloat);
auto oacc = torch::empty({2, 16, T, 64}, fopt);
auto lacc = torch::empty({2, 16, T}, fopt);
auto lse = torch::empty({16, T}, fopt);
auto o_direct = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));


const bool use_sched = sched.defined() && sched.numel() == nvec * b_rounded + 1 && sched.scalar_type() == at::kInt && sched.is_contiguous();
auto meta = use_sched ? sched : torch::empty({nvec * b_rounded + 1}, q.options().dtype(at::kInt));
p.skip_scheduler_metadata_computation = use_sched;
auto out = torch::empty({T, 1024}, q.options().dtype(at::kBFloat16));
p.o_ptr = o_direct.data_ptr(); p.o_row_stride = o_direct.stride(0); p.o_head_stride = o_direct.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.is_fp32 = false;
p.oaccum_ptr = oacc.data_ptr(); p.softmax_lseaccum_ptr = lacc.data_ptr();
p.oaccum_split_stride = oacc.stride(0); p.oaccum_row_stride = oacc.stride(-2); p.oaccum_head_stride = oacc.stride(-3);
p.lseaccum_split_stride = lacc.stride(0); p.lseaccum_head_stride = lacc.stride(-2);
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
if (p.varlen_sort_batches) {
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
} else {
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
}
p.tile_count_semaphore = meta.data_ptr<int>() + nvec * b_rounded; p.tile_count_semaphore_offset = nvec * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
if (p.is_local) {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
} else {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
}
const int rows = T * 16;
cng_kernel<<<(rows * 8 + 255) / 256, 256, 0, stream>>>(oacc.data_ptr<float>(), lacc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(o_direct.data_ptr()), meta.data_ptr<int>(),
reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gate.stride(0), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, (float)eps);
return out;
}


__global__ void __launch_bounds__(256) cng_kernel_pdl(const float* __restrict__ oacc, const float* __restrict__ lacc,
const __nv_bfloat16* __restrict__ o_direct, const int nsplit,
const __nv_bfloat16* __restrict__ gate, int64_t gate_stride,
__nv_bfloat16* __restrict__ out, int T, float eps) {
const int lane = threadIdx.x & 7;
const int row0 = (blockIdx.x * 256 + threadIdx.x) >> 3;
const bool valid = row0 < T * 16;
const int row = valid ? row0 : T * 16 - 1;
const int t = row >> 4, h = row & 15;

const uint4 graw = *reinterpret_cast<const uint4*>(gate + (int64_t)t * gate_stride + h * 64 + 8 * lane);
asm volatile("griddepcontrol.wait;" ::: "memory");
__nv_bfloat162 ob[4];
if (nsplit <= 1) {
const uint4 raw = *reinterpret_cast<const uint4*>(o_direct + ((int64_t)t * 16 + h) * 64 + 8 * lane);
const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = r2[i];
} else {
const float l0 = lacc[(int64_t)h * T + t], l1 = lacc[((int64_t)16 + h) * T + t];
const float lse_max = max(l0, l1);
const float lmc = lse_max == -INFINITY ? 0.0f : lse_max;
float s0 = expf(l0 - lmc), s1 = expf(l1 - lmc);
float lsum = 0.f; lsum += s0; lsum += s1;
const float inv_sum = (lsum == 0.f || lsum != lsum) ? 0.f : 1.f / lsum;
s0 *= inv_sum; s1 *= inv_sum;
const float4* p0 = reinterpret_cast<const float4*>(oacc + ((int64_t)h * T + t) * 64 + 8 * lane);
const float4* p1 = reinterpret_cast<const float4*>(oacc + (((int64_t)16 + h) * T + t) * 64 + 8 * lane);
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
if (s0 > 0.f) { float4 u = p0[0], v = p0[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s0, o[i], a[i]); }
if (s1 > 0.f) { float4 u = p1[0], v = p1[1]; float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(s1, o[i], a[i]); }
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
}
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(ob[i]); ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); }
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rstd = rsqrtf(ss / 64.0f + eps);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
__nv_bfloat162 y[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 acc = __bfloat1622float2(ob[i]);
acc.x *= rstd; acc.y *= rstd;
const float2 g = __bfloat1622float2(g2[i]);
acc.x *= __fdividef(1.0f, 1.0f + __expf(-g.x));
acc.y *= __fdividef(1.0f, 1.0f + __expf(-g.y));
y[i] = __float22bfloat162_rn(acc);
}
if (valid) *reinterpret_cast<uint4*>(out + (int64_t)t * 1024 + h * 64 + 8 * lane) = *reinterpret_cast<const uint4*>(y);
}

torch::Tensor fxp_attn_ng_list(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left,
torch::Tensor gate, double eps, torch::Tensor tile_list, int64_t maxlen, int64_t nbins, int64_t nsplit) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B == 1 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && gate.size(0) == T && gate.size(1) == 1024 && gate.stride(1) == 1);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 2;
TORCH_CHECK(nsplit == 2 && nbins == p.num_sm && tile_list.scalar_type() == at::kInt && tile_list.is_contiguous()
&& tile_list.numel() == nbins * maxlen, "CNGS: tile list does not match this call / device");
p.tile_list = tile_list.data_ptr<int>(); p.tile_list_maxlen = (int)maxlen; p.tile_list_nbins = (int)nbins;
const int b_rounded = 4;
const int nvec = p.varlen_sort_batches ? 4 : 3;
auto fopt = q.options().dtype(at::kFloat);
auto oacc = torch::empty({2, 16, T, 64}, fopt);
auto lacc = torch::empty({2, 16, T}, fopt);
auto lse = torch::empty({16, T}, fopt);
auto o_direct = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));


const bool use_sched = false;
auto meta = torch::empty({nvec * b_rounded + 1}, q.options().dtype(at::kInt));
p.skip_scheduler_metadata_computation = true;
auto out = torch::empty({T, 1024}, q.options().dtype(at::kBFloat16));
p.o_ptr = o_direct.data_ptr(); p.o_row_stride = o_direct.stride(0); p.o_head_stride = o_direct.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.is_fp32 = false;
p.oaccum_ptr = oacc.data_ptr(); p.softmax_lseaccum_ptr = lacc.data_ptr();
p.oaccum_split_stride = oacc.stride(0); p.oaccum_row_stride = oacc.stride(-2); p.oaccum_head_stride = oacc.stride(-3);
p.lseaccum_split_stride = lacc.stride(0); p.lseaccum_head_stride = lacc.stride(-2);
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
if (p.varlen_sort_batches) {
p.varlen_batch_idx_ptr = meta.data_ptr<int>() + 2 * b_rounded; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 3 * b_rounded;
} else {
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
}
p.tile_count_semaphore = meta.data_ptr<int>() + nvec * b_rounded; p.tile_count_semaphore_offset = nvec * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
if (p.is_local) {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
} else {
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
true, false, false, true, true, false, false, false, true, true, false, false, false>(p, stream);
}
const int rows = T * 16;
cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((rows * 8 + 255) / 256); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
cudaLaunchAttribute at_[1]; at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at_[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at_; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, cng_kernel_pdl, (const float*)oacc.data_ptr<float>(), (const float*)lacc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(o_direct.data_ptr()), (int)nsplit,
reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gate.stride(0), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, (float)eps);
return out;
}
"""
CNGS__CPP = ("torch::Tensor fxp_attn_ng_list(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
             "torch::Tensor, double, int64_t, int64_t, torch::Tensor, double, torch::Tensor, int64_t, int64_t, int64_t);")

CNGS__STATIC = """
///////////////////////////////////////////////////////////////////////////////
// prefill-B CNGS: static tile list for B == 1 split calls. CTA c processes list[c * maxlen + k], k = 0, 1, ... until -1;
// entry = m_block | kv head << 16 | (split calls: split, otherwise: batch) << 24. The split count is the call's params.num_splits.

template<bool Split=false>
class StaticListTileScheduler {

public:

    using SharedStorage = int;

    struct Params {
        int const* list;
        int maxlen, nbins;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {args.tile_list, args.tile_list_maxlen, args.tile_list_nbins};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int k, code;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return code >= 0;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            return {code & 0xFFFF, (code >> 16) & 0xFF, !Split ? ((code >> 24) & 0x7F) : 0, !Split ? 0 : ((code >> 24) & 0x7F)};
        }
    };

    CUTLASS_DEVICE
    StaticListTileScheduler(SharedStorage* const smem_scheduler) {};

    CUTLASS_DEVICE
    WorkTileInfo
    fetch(Params const& params, int k) const {
        int const c = int(blockIdx.x);
        int const code = (c < params.nbins && k < params.maxlen) ? params.list[c * params.maxlen + k] : -1;
        return {k, code};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return fetch(params, 0);
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return fetch(params, current_work.k + 1);
    }

};
"""


PFFA_ST_CNGS = 4


PFFA_EPI_EDITS = (
    ('epilogue_fwd.hpp',
     'int NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false>\nstruct CollectiveEpilogueFwd {',
     '\n#ifdef FA_PFA_EPI\nint NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false, bool PfaOn=true>\n#else\nint NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false>\n#endif\nstruct CollectiveEpilogueFwd {'),
    ('epilogue_fwd.hpp',
     'auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);',
     '\n#ifdef FA_PFA_EPI\nif (!(PfaOn && Split && PackGQA && is_split)) {   // prefill-FA EPI: a split tile never reads this BF16 copy of O\n#endif\nauto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);'),
    ('epilogue_fwd.hpp',
     '            } else {\n                flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);\n            }\n        } else {\n            if constexpr (ArchTag::kMinComputeCapability >= 90) {\n',
     '            } else {\n                flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);\n            }\n#ifdef FA_PFA_EPI\n          }\n#endif\n        } else {\n            if constexpr (ArchTag::kMinComputeCapability >= 90) {\n'),
    ('epilogue_fwd.hpp',
     'Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));',
     'Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));\n#if defined(FA_PFA_EPI) && FA_PFA_EPI >= 1\nif constexpr (PfaOn && Use_smem && PackGQA && kHeadDimV == 64 && kBlockM == 192 && NumEpilogueThreads == 384) {\n    // prefill-FA EPI 2: stage the FP32 partial through smem_o (24 KB = 192 rows x 32 FP32 columns), two column passes, full-line\n    // 16-B stores; smem_o (aliasing smem_v) is released to the producer after this thread\'s last smem read\n    Tensor pfa_rc = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));   // (2 rows, 16 cols) per thread\n    Tensor pfa_ccol = taccOcO_rowcol(_0{}, _);\n    Tensor pfa_mO0 = mOpartial(_, _0{});\n    int const pfa_qpk = params.qhead_per_khead_divmod.divisor;\n    int const pfa_d = size<1>(mOpartial);\n    static_assert(sizeof(TensorStorage) >= kBlockM * 32 * sizeof(float));\n    static_assert(static_cast<int>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier) >= 8,\n                  "prefill-FA EPI: hardware barrier ids 3 / 6 / 7 must be outside FA3\'s FirstUserBarrier + 0..7");\n    int const pfa_wg = thread_idx / 128, pfa_wt = thread_idx % 128;\n    uint32_t const pfa_bar = pfa_wg == 0 ? 3u : (pfa_wg == 1 ? 6u : 7u);   // hardware barrier ids this kernel leaves unused\n    float* pfa_sw = reinterpret_cast<float*>(shared_storage.tensors.epilogue.smem_o.data()) + pfa_wg * (64 * 32);\n    #pragma unroll\n    for (int pass = 0; pass < 2; ++pass) {\n        #pragma unroll\n        for (int mi = 0; mi < size<0>(pfa_rc); ++mi) {\n            int const rr = get<0>(taccOcO_row(mi)) - pfa_wg * 64;\n            #pragma unroll\n            for (int c = 8 * pass; c < 8 * pass + 8; c += 2) {   // column pairs j = 4 pass .. 4 pass + 3\n                int const lc = get<1>(pfa_ccol(c)) - 32 * pass;\n                *reinterpret_cast<float2*>(pfa_sw + rr * 32 + (((lc >> 2) ^ (rr & 7)) << 2) + (lc & 3)) = make_float2(pfa_rc(mi, c), pfa_rc(mi, c + 1));\n            }\n        }\n        asm volatile("bar.sync %0, 128;" :: "r"(pfa_bar) : "memory");\n        #pragma unroll\n        for (int i = 0; i < 4; ++i) {\n            int const R = 16 * i + pfa_wt / 8, ch = pfa_wt % 8;\n            float4 const v = *reinterpret_cast<float4 const*>(pfa_sw + R * 32 + ((ch ^ (R & 7)) << 2));\n            int const idx = m_block * kBlockM + pfa_wg * 64 + R;\n            if (idx < seqlen_o * pfa_qpk && 32 * pass + 4 * ch + 3 < pfa_d) {\n                int h_idx;\n                int const t_idx = params.qhead_per_khead_divmod.divmod(h_idx, idx);\n                *reinterpret_cast<float4*>(&pfa_mO0(make_coord(make_coord(h_idx, t_idx))) + 32 * pass + 4 * ch) = v;\n            }\n        }\n        if (pass == 0) { asm volatile("bar.sync %0, 128;" :: "r"(pfa_bar) : "memory"); }\n    }\n    #pragma unroll\n    for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) { shared_storage.pipelines.barrier_O.arrive(cta_id); }\n} else {\n#endif'),
    ('epilogue_fwd.hpp',
     '                } else {\n                    PackGQApartial_t::store_O_direct(mOpartial, tOrO, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);\n                }\n',
     '                } else {\n                    PackGQApartial_t::store_O_direct(mOpartial, tOrO, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);\n                }\n#if defined(FA_PFA_EPI) && FA_PFA_EPI >= 1\n                }\n#endif\n'),
    ('flash_fwd_launch_template.h',
     'using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;',
     "\n#if defined(FA_PFA_EPI) && defined(FA_PFA_EPIC)\nusing CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV, Is_causal && PagedKVNonTMA>;   // prefill-FA EPIC\n// (PagedKVNonTMA: K / V / Q arrive by cp.async, so no TMA (async proxy) ever writes the smem_v bytes the staged epilogue reads;\n// the barrier_O release / acquire orders those generic reads before the producer's next generic writes, so FA3's\n// fence_view_async_shared, which guards its TMA-V path, isn't needed here)\n#else\nusing CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;\n#endif"),
)


# T-1616 TCM edits, applied under FA_TCM (a / b / r: after / before / replace)
TCM__FN = dict(zip('MPKL', ('mainloop_fwd_sm90_tma_gmma_ws.hpp', 'paged_kv.h', 'flash_fwd_kernel_sm90.h', 'flash_fwd_launch_template.h')))
TCM__E = r'''Mb``
using SmemLayoutAtomK`static constexpr bool TcK=Is_local&&Is_FP8&&PackGQA&&kBlockM==192&&kBlockN==160;
using TcQ=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<Element>{},Shape<Int<kBlockM>,_32>{}));
using TcL=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<Element>{},Shape<Int<kBlockN>,_32,_3>{}));
static constexpr int TcN=kBlockM*32,TcB=TcN+3*kBlockN*32;
template<class S>static constexpr int TcO(){return int((sizeof(S)+1023)/1024*1024);}
struct TcT{static constexpr bool value=true;};
`Mr``paged_kv_manager.template load_K`paged_kv_manager.template load_K<Seqlenk_mask,TcK&&Seqlenk_mask>(n_block,sK_pi(_,_,smem_pipe_write.index()));
`Ma``G  );
}
}

`template<class S>CUTLASS_DEVICE void TcI(Params const&params,S&ss,int const tid){
if constexpr(TcK){
char*tb=(char*)&ss+TcO<S>();
Tensor sQe=make_tensor(make_smem_ptr((Element*)tb),TcQ{});
Tensor sKe=make_tensor(make_smem_ptr((Element*)(tb+TcN)),TcL{});
int const wl=params.window_size_left,r0=wl-kBlockN*((kBlockM/8+wl+kBlockN-1)/kBlockN-1);
for(int i=tid;i<(kBlockM+3*kBlockN)*2;i+=NumMmaThreads){
int const row=i>>1,h=16*(i&1),p=row<kBlockM?3:(row-kBlockM)/kBlockN,r=row<kBlockM?row:(row-kBlockM)%kBlockN;
int const lo=p==3?r/8:(p==1?r+1:0),hi=p==3?r/8+1:(p==1?kBlockM/8:(p==2?min(kBlockM/8,r-r0):0));
uint32_t const fill=p==3?0x7E7E7E7Eu:0xFEFEFEFEu;
uint32_t w[4];
#pragma unroll
for(int q=0;q<4;++q){int const a=max(0,min(4,lo-h-4*q)),b=max(0,min(4,hi-h-4*q));w[q]=b>a?fill&uint32_t((1ull<<(8*b))-(1ull<<(8*a))):0u;}
Element*dst=p==3?&sQe(r,h):&sKe(r,h,p);
*(uint4*)dst=make_uint4(w[0],w[1],w[2],w[3]);
}
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(NumMmaThreads,4);
}
}
`Mb``
flash::M`bool tcm=false;
int TcP=0;
if constexpr(TcK){
int const wl=params.window_size_left,nb=(kBlockM/8+wl+kBlockN-1)/kBlockN;
tcm=params.qhead_per_khead_divmod.divisor==8&&params.window_size_right==0&&params.attention_chunk_divmod.divisor==0&&nb>=2&&wl>=kBlockN*(nb-1)&&m_idx_min+seqlen_info.seqlen_k-seqlen_q-wl>=0&&cute::ceil_div(seqlen_k,kBlockN)>=nb;
TcP=!tcm?0:(n_block==nb-1?2:(n_block==0?1:0));
}
`Ma``P));
`char*TcD=(char*)&shared_storage+TcO<SharedStorage>();
Tensor sQe=make_tensor(make_smem_ptr((Element*)TcD),TcQ{});
Tensor sKe=make_tensor(make_smem_ptr((Element*)(TcD+TcN)),TcL{});
Tensor TcE=wg_mma_qk.partition_fragment_A(sQe);
Tensor TcF=wg_mma_qk.partition_fragment_B(sKe);
`Ma``{
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
`if constexpr(TcK){flash::gemm<true,-1>(tiled_mma_qk,TcE,TcF(_,_,_,TcP),tSrS);}
`Mr`f
consumer_wait(pipeline_k, smem_pipe_read);
if constexpr (!OnlyQv) {
`f`flash::gemm<!TcK,-1>(tiled_mma_qk,tSrQ,tSrK(_,_,_,smem_pipe_read.index()),tSrS);
`Ma``sk.consumer_release(smem_pipe_read);
} else {
`if(!(TcK&&tcm))
`Mb``if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k`static constexpr bool TcS=std::is_same_v<decltype(check_inf_type),TcT>;
if constexpr(TcS){flash::gemm<true,-1>(tiled_mma_qk,TcE,TcF(_,_,_,tcm?1:0),tSrS);}
`Mr`();
if constexpr (!OnlyQv) {
`f`flash::gemm<!TcS,-1>(tiled_mma_qk,tSrQ,tSrK(_,_,_,smem_pipe_read.index()),tSrS);
`Mb``mask_fn(tSrS, n_block);
if constexpr (Has_sparse_mask) {
pipeline_mask.consumer_release(smem_pipe_read);
}
c`if(!(TcS&&tcm))
`Mr``fwd_step(n_block, local_mask_fn, cute::b`fwd_step(n_block,local_mask_fn,std::conditional_t<TcK,TcT,cute::bool_constant<Is_local>>{});
`Pr`;
}
};

`t`template<bool Seqlenk_mask=false,bool TcZ=false,typename TensorK>
`Pb``if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tKs`if constexpr(TcZ){
#pragma unroll
for(int k=0;k<size<2>(tKsK);++k){int const ki=get<1>(tKcK(_0{},_0{},k))/kGmemElemsPerLoad;cute::copy(gmem_tiled_copy_kv.with(tKpK(_0{},k)&&should_load),mK_paged_cur_copy(_,ki),tKsK(_,m,k));}
} else
`Ka``nit();
`if constexpr(CollectiveMainloop::TcK){mainloop.TcI(params.mainloop,shared_storage,threadIdx.x-MmaThreadOffset);}
`La``ze;
`if constexpr(CollectiveMainloop::TcK){smem_size=(smem_size+1023)/1024*1024+CollectiveMainloop::TcB;}
'''


def CNGS_headers(files):
    """FX__DIGEST's headers + the CNGS static list (selected by -DFA_STATIC_LIST) + PDL launch of FA3 when a static list is set"""
    def s1(s, old, new):
        return _fx_s1(s, old, new)
    f = dict(files)
    f["flash.h"] = s1(f["flash.h"], "    bool head_swizzle;\n",
                      "    bool head_swizzle;\n    int const* tile_list = nullptr;   // prefill-B CNGS: static tile list [nbins][maxlen]\n"
                      "    int tile_list_maxlen = 0, tile_list_nbins = 0;\n")
    ts = s1(f["tile_scheduler.hpp"], "    int const* const num_nheads_in_l2_ptr = nullptr;\n};",
            "    int const* const num_nheads_in_l2_ptr = nullptr;\n    int const* const tile_list = nullptr;   // prefill-B CNGS\n"
            "    int const tile_list_maxlen = 0, tile_list_nbins = 0;\n};")
    anchor = ("///////////////////////////////////////////////////////////////////////////////\n\ntemplate<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, "
              "int NumProducerThreads=cutlass::NumThreadsPerWarp,\n        bool Split=false, bool PackGQA=false, bool WarpSpecialized=true>\n"
              "class DynamicPersistentTileScheduler {")
    f["tile_scheduler.hpp"] = s1(ts, anchor, CNGS__STATIC + "\n" + anchor)
    lt = s1(f["flash_fwd_launch_template.h"], "    using SchedulerPersistent = std::conditional_t<Varlen,\n",
            "#ifdef FA_STATIC_LIST\n    using SchedulerPersistent = flash::StaticListTileScheduler<Split>;   // prefill-B CNGS\n#else\n"
            "    using SchedulerPersistent = std::conditional_t<Varlen,\n")
    lt = s1(lt, """            flash::DynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/>
        >
    >;
""", """            flash::DynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/>
        >
    >;
#endif
""")
    lt = s1(lt, "        params.num_nheads_in_l2_ptr\n    };",
            "        params.num_nheads_in_l2_ptr,\n        params.tile_list, params.tile_list_maxlen, params.tile_list_nbins   // prefill-B CNGS\n    };")
    lt = s1(lt, "Arch >= 90 && Varlen && !params.skip_scheduler_metadata_computation && params.prepare_varlen_pdl /*launch_with_pdl*/);",
            "Arch >= 90 && Varlen && ((!params.skip_scheduler_metadata_computation && params.prepare_varlen_pdl) || params.tile_list != nullptr) /*launch_with_pdl*/);")
    lt = s1(lt, "static constexpr int kStages = Arch >= 90 ? 2 :", "static constexpr int kStages = Arch >= 90 ? FA_STAGES :")
    lt = "#ifndef FA_STAGES\n#define FA_STAGES 2\n#endif\n" + lt
    f["flash_fwd_launch_template.h"] = lt


    for pffa_fn, pffa_old, pffa_new in PFFA_EPI_EDITS:
        f[pffa_fn] = s1(f[pffa_fn], pffa_old, pffa_new)
    e = TCM__E.split('`')
    for i in range(0, len(e), 4):
        (n, m), p, c, t = e[i], e[i + 1], e[i + 2], '#ifdef FA_TCM\n' + e[i + 3]
        n = TCM__FN[n]
        s = f[n]
        assert s.count(p + c) == 1, c
        a = s.index(p + c) + len(p)
        b = s.index('\n', a) + 1 if m == 'r' else a + len(c)
        f[n] = s[:a] + (s[a:b] + t + '#endif\n' if m == 'a' else t + '#endif\n' + s[a:b] if m == 'b' else t + '#else\n' + s[a:b] + '#endif\n') + s[b:]
    return f

CNGS__SHAPES = ((1, 753, 80753, 2047), (1, 753, 80753, -1))
CNGS__PLANS = {}


def _cngs_load():
    files = CNGS_headers(_fx_files())
    tok = _fx_hash.sha256((FX__DIGEST + CNGS__HOST + CNGS__STATIC + 'pfc_tm2' + f'pffa_st{PFFA_ST_CNGS}' + 'pffa_epi2c2' + TCM__E).encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfb_cngs_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfb_cngs_" + tok, cpp_sources=CNGS__CPP, cuda_sources=CNGS__HOST, functions=["fxp_attn_ng_list"],
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=CNG__FLAGS + ["-DFA_STATIC_LIST", f"-DFA_STAGES={PFFA_ST_CNGS}", "-DFA_PFA_EPI=2", "-DFA_PFA_EPIC", "-DFA_TCM"], verbose=False)


class _CngsLazy(_CngLazy):
    def _run(self):
        try:
            self._r = _cngs_load()
        except BaseException as e:
            self._e = e


CNGS__ext = _CngsLazy()


def CNGS_prepare(device):
    """one (m-block, kv head, split) unit per CTA for each scored turn-1 call: ceil(L * 8 / 192) m-blocks x 2 kv heads x 2 splits"""
    import math
    nbins = torch.cuda.get_device_properties(device).multi_processor_count
    for (B, L, S, wl) in CNGS__SHAPES:
        nmb = math.ceil(L * 8 / 192)
        codes = [mb | (h << 16) | (s << 24) for s in range(2) for h in range(2) for mb in range(nmb)]
        if B != 1 or len(codes) > nbins:
            continue
        CNGS__PLANS[(B, B * L, L, S, wl)] = (torch.tensor(codes + [-1] * (nbins - len(codes)), dtype=torch.int32, device=device), 1, nbins)









CNGN__COMBINE = r"""


__global__ void __launch_bounds__(256) cngn_kernel_pdl(const float* __restrict__ oacc, const float* __restrict__ lacc, const int nsplit,
const __nv_bfloat16* __restrict__ gate, int64_t gate_stride,
__nv_bfloat16* __restrict__ out, int T, float eps) {
const int lane = threadIdx.x & 7;
const int row0 = (blockIdx.x * 256 + threadIdx.x) >> 3;
const bool valid = row0 < T * 16;
const int row = valid ? row0 : T * 16 - 1;
const int t = row >> 4, h = row & 15;
const uint4 graw = *reinterpret_cast<const uint4*>(gate + (int64_t)t * gate_stride + h * 64 + 8 * lane);
asm volatile("griddepcontrol.wait;" ::: "memory");
float l[8], s[8];
float lse_max = -INFINITY;
#pragma unroll
for (int k = 0; k < 8; ++k) {
l[k] = k < nsplit ? lacc[((int64_t)k * 16 + h) * T + t] : -INFINITY;
lse_max = max(lse_max, l[k]);
}
const float lmc = lse_max == -INFINITY ? 0.0f : lse_max;
float lsum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) { s[k] = k < nsplit ? expf(l[k] - lmc) : 0.f; lsum += s[k]; }
const float inv_sum = (lsum == 0.f || lsum != lsum) ? 0.f : 1.f / lsum;
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float sk = s[k] * inv_sum;
if (k < nsplit && sk > 0.f) {
const float4* p = reinterpret_cast<const float4*>(oacc + (((int64_t)k * 16 + h) * T + t) * 64 + 8 * lane);
const float4 u = p[0], v = p[1];
const float o[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = fmaf(sk, o[i], a[i]);
}
}
__nv_bfloat162 ob[4];
#pragma unroll
for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(ob[i]); ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); }
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss = ss + __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rstd = rsqrtf(ss / 64.0f + eps);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
__nv_bfloat162 y[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 acc = __bfloat1622float2(ob[i]);
acc.x *= rstd; acc.y *= rstd;
const float2 g = __bfloat1622float2(g2[i]);
acc.x *= __fdividef(1.0f, 1.0f + __expf(-g.x));
acc.y *= __fdividef(1.0f, 1.0f + __expf(-g.y));
y[i] = __float22bfloat162_rn(acc);
}
if (valid) *reinterpret_cast<uint4*>(out + (int64_t)t * 1024 + h * 64 + 8 * lane) = *reinterpret_cast<const uint4*>(y);
}

"""
CNGN__CPP = ("torch::Tensor fxn_attn_ng_list(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
             "torch::Tensor, double, int64_t, int64_t, torch::Tensor, double, torch::Tensor, int64_t, int64_t, int64_t);")
CNGN__BMAX, CNGN__MMAX, CNGN__SMAX = 4, 96, 8
CNGN__SCORED = {(1, 753), (4, 753), (1, 16384)}
CNGN__PLANS = {}
CNGN__USE = {}


def _cngn_sources():
    """CNGS_'s host source and static-list scheduler, generalized (asserted text edits; any mismatch -> no CNGN_ extension)"""
    def s1(s, old, new):
        return _fx_s1(s, old, new)
    static = s1(CNGS__STATIC,
                "{code & 0xFFFF, (code >> 16) & 0xFF, !Split ? ((code >> 24) & 0x7F) : 0, !Split ? 0 : ((code >> 24) & 0x7F)}",
                "{code & 0xFFFF, (code >> 16) & 0xF, !Split ? ((code >> 24) & 0x7F) : ((code >> 20) & 0xF), !Split ? 0 : ((code >> 24) & 0x7F)}")
    static = s1(static, "// entry = m_block | kv head << 16 | (split calls: split, otherwise: batch) << 24.",
                "// entry = m_block | kv head << 16 | (split calls: batch << 20 | split << 24, otherwise: batch << 24).   (prefill-A CNGN)")
    host = CNGS__HOST
    k0 = host.index("__global__ void __launch_bounds__(256) cng_kernel_pdl(")
    k1 = host.index("torch::Tensor fxp_attn_ng_list(")
    head, fn = host[:k0] + CNGN__COMBINE, host[k1:]
    fn = s1(fn, "torch::Tensor fxp_attn_ng_list(", "torch::Tensor fxn_attn_ng_list(")
    fn = s1(fn, "TORCH_CHECK(B == 1 && q.dim() == 3", "TORCH_CHECK(B >= 1 && B <= 15 && q.dim() == 3")
    fn = s1(fn, "p.num_splits = 2;\n    TORCH_CHECK(nsplit == 2 && nbins == p.num_sm",
            "p.num_splits = (int)nsplit;\n    TORCH_CHECK(nsplit >= 2 && nsplit <= 8 && nbins == p.num_sm")
    fn = s1(fn, '"CNGS: tile list does not match this call / device"', '"CNGN: tile list does not match this call / device"')
    fn = s1(fn, "auto oacc = torch::empty({2, 16, T, 64}, fopt);", "auto oacc = torch::empty({nsplit, 16, T, 64}, fopt);")
    fn = s1(fn, "auto lacc = torch::empty({2, 16, T}, fopt);", "auto lacc = torch::empty({nsplit, 16, T}, fopt);")
    fn = s1(fn, "cudaLaunchKernelEx(&cfg, cng_kernel_pdl, (const float*)oacc.data_ptr<float>(), (const float*)lacc.data_ptr<float>(),\n"
                "        reinterpret_cast<const __nv_bfloat16*>(o_direct.data_ptr()), (int)nsplit,",
            "cudaLaunchKernelEx(&cfg, cngn_kernel_pdl, (const float*)oacc.data_ptr<float>(), (const float*)lacc.data_ptr<float>(), (int)nsplit,")
    return head + fn, static


def _cngn_load():
    host, static = _cngn_sources()
    files = CNGS_headers(_fx_files())
    assert files["tile_scheduler.hpp"].count(CNGS__STATIC) == 1
    files["tile_scheduler.hpp"] = files["tile_scheduler.hpp"].replace(CNGS__STATIC, static)
    tok = _fx_hash.sha256((FX__DIGEST + host + static + 'pfc_tm2').encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfa_cngn_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfa_cngn_" + tok, cpp_sources=CNGN__CPP, cuda_sources=host, functions=["fxn_attn_ng_list"],
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=CNG__FLAGS + ["-DFA_STATIC_LIST"], verbose=False)


class _CngnLazy(_CngLazy):
    def _run(self):
        try:
            self._r = _cngn_load()
        except BaseException as e:
            self._e = e


CNGN__ext = _CngnLazy()


def _cngn_tiles(B, M, ns, nk, L):
    """(code, cost in key blocks) of every (batch, kv head, m-block, split) tile of a B x L causal call over nk keys per batch, as FA3's
    BlockMN splits it: m-block m reaches key block ceil((24 (m + 1) + nk - L) / 160), split k takes [k p, min((k + 1) p, n)), p = ceil(n / ns)"""
    out = []
    for k in range(ns):
        for b in range(B):
            for h in range(2):
                for m in range(M):
                    n = min(-(-nk // 160), -(-(min(24 * (m + 1), L) + nk - L) // 160))
                    p = -(-n // ns)
                    out.append((m | (h << 16) | (b << 20) | (k << 24), max(0, min((k + 1) * p, n) - k * p)))
    return out


def _cngn_deal(tiles, nbins, B=1):
    """per batch, a snake deal of that batch's (split, head, m)-ordered tiles over the SMs (each round of nbins concurrent tiles covers
    few key ranges, for L2; alternating directions pair longer and shorter tiles), rotated by b * nbins / B so the remainders land on
    different SMs; each SM's list holds batch 0's tiles first. Every SM gets an equal share (+- one tile) of every batch, so the balance
    holds whatever the requests' lengths are (FA3's dynamic scheduler adapts to them; a static list can't see them). B 1: the plain
    snake deal (v3's lists). v3 dealt B >= 2 calls as one sequence, which a heavy length spread could leave ~2x off balance."""
    bins = [[] for _ in range(nbins)]
    for b in range(B):
        bt = [t for t in tiles if ((t[0] >> 20) & 0xF) == b]
        off = (b * nbins) // B
        for i, t in enumerate(bt):
            r, c = divmod(i, nbins)
            bins[((c if r % 2 == 0 else nbins - 1 - c) + off) % nbins].append(t)
    return bins


def CNGN_cost(bins, ns, T):
    """modeled us: the slowest CTA's tiles (paged FA3 1.59 us per 192 x 160 block and 1.5 us per tile: pfA-ntl1, CNGS 403 us for 253
    blocks, stock 817 us for two waves of 254) + the combine's partial reads"""
    return max(1.59 * sum(c for _, c in b) + 1.5 * len(b) for b in bins) + ns * T * 16 * 64 * 4 / 3.0e6


def CNGN_stock_cost(B, M, L, nk, nbins, ns_static):
    """modeled us of the stock call: FA3's prepare-kernel split count, then its equal tiles dealt in waves to nbins CTAs"""
    n = -(-nk // 160)
    bps = int(-(-(B * M * n * 1.1 * 2) // nbins))
    ns = max(min(-(-n // max(bps, 1)), ns_static), 1)
    tiles = B * 2 * M * ns
    waves = -(-tiles // nbins)
    return waves * (1.59 * -(-n // ns) + 1.5) + (ns * B * L * 16 * 64 * 4 / 3.0e6 if ns > 1 else 0.0), ns


def CNGN_fx_cost(B, M, L, nk, nbins):
    """modeled us of FX_'s call (dense FA3, one split): its B x 2 x M full-row tiles in waves over nbins CTAs at 1.43 us per block
    (pfA-ntl1: B 1 q1500 730 us, B 3 q753 1444, B 4 q1000 2152) + kv_gather's dense copy (0.138 us per 1,000 keys over the batch)"""
    n = -(-nk // 160)
    return -(-(B * 2 * M) // nbins) * (1.43 * n + 1.5) + 0.138 * B * nk / 1000.0


def _cngn_static_splits(B, L, nk, nbins):
    """FA3's get_num_splits for this paged causal varlen call (grouped_num_splits.cuh: m-blocks counted over total_q); prepare()-time
    pruning only, the call-time decision uses the extension's own fxp_nsplit"""
    tot = -(-(B * L * 8) // 192) * 2
    n = -(-nk // 160)
    if tot >= 0.8 * nbins or n <= 4:
        return 1
    mx = min(128, nbins, n)
    eff = [(tot * s / nbins) / -(-(tot * s) // nbins) for s in range(1, mx + 1)]
    best = max(eff)
    return next(s for s in range(1, mx + 1) if eff[s - 1] >= 0.85 * best)


def CNGN_prepare(device):
    """one plan per (B, m-block count) where the path CNGN_ would replace (the stock call, or FX_ when FA3's static count is 1) models
    >= 5% slower at an 80K context: the split count 2-8 with the lowest modeled cost, dealt over the SMs; all plans in one int32 buffer
    so a call only indexes it"""
    nbins = torch.cuda.get_device_properties(device).multi_processor_count
    flat, metas = [], []
    for B in range(1, CNGN__BMAX + 1):
        for M in range(1, CNGN__MMAX + 1):
            L = 24 * M
            nk = 80000 + L
            ns_static = _cngn_static_splits(B, L, nk, nbins)
            if ns_static == 1:
                stock = CNGN_fx_cost(B, M, L, nk, nbins)
                if B * 2 * M >= 0.9 * nbins * -(-(B * 2 * M) // nbins):
                    continue
            else:
                stock, _ = CNGN_stock_cost(B, M, L, nk, nbins, ns_static)
            best = None
            for ns in range(2, CNGN__SMAX + 1):
                bins = _cngn_deal(_cngn_tiles(B, M, ns, nk, L), nbins, B)
                c = CNGN_cost(bins, ns, B * L)
                if best is None or c < best[0] * 0.99:
                    best = (c, ns, bins)
            if best[0] > 0.95 * stock:
                continue
            _, ns, bins = best
            maxlen = max(len(b) for b in bins)
            metas.append((B, M, len(flat), maxlen, ns, [[cd for cd, _ in b] for b in bins]))
            for b in bins:
                flat.extend([cd for cd, _ in b] + [-1] * (maxlen - len(b)))
    buf = torch.tensor(flat, dtype=torch.int32, device=device)
    for B, M, off, maxlen, ns, codes in metas:
        CNGN__PLANS[(B, M)] = (buf[off:off + nbins * maxlen], maxlen, nbins, ns, codes)


def CNGN_use(B, T, L, S, fx=False):
    """True when a full-attention call (page 1) should take CNGN_: shape-only, cached. fx: the call would otherwise take FX_ (dense,
    one split), else the stock call. Needs the extension, a plan, that path modeled at >= 100 us, and a modeled makespan >= 10% below
    it at this shape's key count (the page-table width)."""
    key = (B, T, L, S, fx)
    if key not in CNGN__USE:
        M = -(-L // 24)
        use = False
        if (B, L) not in CNGN__SCORED and (B, M) in CNGN__PLANS and T == B * L:
            m_cng = CNG__ext.mod()
            if m_cng is not None and CNGN__ext.mod() is not None:
                pl = CNGN__PLANS[(B, M)]
                if fx:
                    stock = CNGN_fx_cost(B, M, L, S, pl[2])
                else:
                    stock, _ = CNGN_stock_cost(B, M, L, S, pl[2], int(m_cng.fxp_nsplit(B, T, S, L, -1)))
                cost = {cd: c for cd, c in _cngn_tiles(B, M, pl[3], S, L)}
                mine = CNGN_cost([[(cd, cost[cd]) for cd in b] for b in pl[4]], pl[3], T)
                use = stock >= 100.0 and mine <= 0.9 * stock
        CNGN__USE[key] = use
    return CNGN__USE[key]


def CNGN_attn(data, cfg, q8, gate, B, L):
    """the CNGN_ call for a full-attention page-1 call that CNGN_use accepted: rms_norm(attention) * sigmoid(gate), bf16 [B * L, 1024]"""
    pl = CNGN__PLANS[(B, -(-L // 24))]
    return CNGN__ext.mod().fxn_attn_ng_list(q8, data["k_cache"], data["v_cache"], data["page_table"].contiguous(), data["cache_seqlens"],
                                            data["cu_seqlens_q"], data["k_scale"].reshape(1).float(), data["v_scale"].reshape(1).float(),
                                            cfg["sm_scale"] * cfg["qk_scale_factor"], L, -1, gate, 1e-5, pl[0], pl[1], pl[2], pl[3])


# ======================= BEGIN vjeux okc-2026 f35a41e muse_prefill_layer.py, MoE parts (Apache-2.0; changes listed in the license block at the top of this file) =======================
VJM_CUDA = r'''#ifndef MX_EORD
#define MX_EORD 1
#endif
#ifndef MX_EORD_MINT
#define MX_EORD_MINT 1025
#endif
#ifndef MX_EORD_MAXT
#define MX_EORD_MAXT 8192
#endif
#ifndef MX_VADU_OPAQUE
#define MX_VADU_OPAQUE 0
#endif
#ifndef MX_VADU_K
#define MX_VADU_K 1
#endif




#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__




__device__ __forceinline__ void pdl_enter() {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
}




#define MOE_ALLLANE_RELEASE 1
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)

namespace okc_moe {

constexpr int KS = 64;
constexpr int WBLK = 4608;
constexpr int MAX_STAGES = 24;

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }


DEVI float4 g1p4(const __nv_bfloat16* g) {
const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
"@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
"r"(parity)
: "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
uint64_t state;
asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}


#define MOE_L2PF 1
#define MOE_L2PF_ALL 1
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}



DEVI void rel_sync() {
}
DEVI void slot_proxy_fence() {
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
"l"(src), "r"(bytes), "r"(bar)
: "memory");
}

DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}


DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }



DEVI float silu_fast(float x) { return x / (1.f + __expf(-x)); }
DEVI uint32_t mx_opq(int v) {
uint32_t r;
asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
return r;
}


DEVI uint64_t desc_sw128(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
"wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
"wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
"wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

#define MOE_XPF256 0
#define MOE_XPFSMALL 0
#define MOE_FINE_MASK 6

DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }

DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }





#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t h2;
asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));

return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#endif
}



DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}
















DEVI uint32_t opaque_zero() {
uint32_t z;
asm volatile("mov.u32 %0, 0;" : "=r"(z));
return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
const __nv_bfloat162 s = u32_bf162(sb);
const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
constexpr uint32_t M = 0x81C081C0u;

const uint32_t r0 = q & M;
const uint32_t r1 = (q * m64) & M;
const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
const uint32_t r3 = ((q * m16) ^ (q >> 4)) & M;
a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}


struct Args {
const uint8_t* wrep;
const uint8_t* xt;
const int4* tiles;
const int* ntiles;
const float* gscale;
uint8_t* out;
int NT;
int smem_bytes;
int* counter;
int flags;
uint32_t mul16, mul64;

};
#define MOE_OPAQUE_MUL 1

#define MOE_UNIFORM_WG 0



constexpr int SLOT = 43008;
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056;


#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128


DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }


static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");




DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
const int n = *cnt;
volatile long long* e = pubq + 4 * (n & 7);
e[0] = (long long)dst;
e[1] = (long long)done;
reinterpret_cast<volatile int*>(e)[4] = kind;
reinterpret_cast<volatile int*>(e)[5] = amount;
reinterpret_cast<volatile int*>(e)[6] = row0;
reinterpret_cast<volatile int*>(e)[7] = nreal;
*cnt = n + 1;
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}

DEVI void wait_staging_free(volatile long long* pubq) {
const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
while (true) {
int f;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
if (f >= n) break;
}
}




#define MOE_CONS_FIRST 0

#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
volatile long long* pubq = nullptr, int nreal = 256) {
#define MOE_IMAD_MAXN 64
const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;

const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
constexpr int XB = N * 128;
const int ctid = threadIdx.x - CB;

const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
const int lane = ctid & 31;
const int g = lane >> 2, t = lane & 3;


#define MOE_G4_96 0
constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);


#define MOE_NACC2 1




#define MOE_NACC4 1
#define MOE_NACC4_MAXN 32


#define MOE_TRI 0
#if MOE_TRI
#error "prefill-MX VKPS: KPERM banks need one scale pair per lane and k-block; the TRI path is not converted"
#endif
#define MOE_TRI_ARCH 1
constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;
constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);
float acc[128];
float acc2[128];
float acc3[128], acc4[128];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;


#define MOE_SMALL_WAIT 1
constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#define MOE_MMA32 0

constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
constexpr int AFB = DEEP ? 4 : 2;
uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
int prev = -1;


const int woff = ctid * 16, soff = 4096 + ctid * 2;

constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;

uint4 nwq = make_uint4(0u, 0u, 0u, 0u);
uint32_t nsc = 0u;
if constexpr (XPF || TRI) {
mbar_wait(bars + 8 * slot, ph);
nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
nsc = *reinterpret_cast<const uint16_t*>(ring + slot * SLOT + KPS * XB + soff);
}
if constexpr (TRI) {
uint32_t af3[3][4][4];


auto stage = [&]<int P>(int it) {
uint8_t* st = ring + slot * SLOT;
if (it > 0) {
mbar_wait(bars + 8 * slot, ph);
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
nsc = *reinterpret_cast<const uint16_t*>(st + KPS * XB + soff);
}
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const int b = (P + kk) % 3;
const uint4 wq = nwq;
const uint32_t sc = nsc;
if (kk + 1 < 4) {
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
nsc = *reinterpret_cast<const uint16_t*>(st + KPS * XB + (kk + 1) * WBLK + soff);
}
const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
convert8(q, scale_pair_sel(sc, 0, m16), af3[b][j], m16, m64);
}
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);
wg_commit();
wg_wait<2>();

if (kk == 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
}
prev = slot;
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
};
for (int it = 0; it < KS / KPS; ++it) {
const int ph3 = (it * 4) % 3;
if (ph3 == 0) stage.template operator()<0>(it);
else if (ph3 == 1) stage.template operator()<1>(it);
else stage.template operator()<2>(it);
}
wg_wait<0>();
rel_sync();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
} else {
#define MOE_HOIST 1


const uint32_t mx_wo = MX_VADU_OPAQUE ? mx_opq(woff) : (uint32_t)woff, mx_so = MX_VADU_OPAQUE ? mx_opq(soff) : (uint32_t)soff;
for (int it = 0; it < KS / KPS; ++it) {
uint8_t* st = ring + slot * SLOT;
const uint8_t* wbase = st + KPS * XB + woff;
const uint8_t* sbase = st + KPS * XB + soff;
const uint64_t dbase = desc_sw128(smem_u32(st));

const int mx_ps = slot == 0 ? NSLOT - 1 : slot - 1;
if (!XPF) {
mbar_wait(bars + 8 * slot, ph);
const uint32_t mx_su = smem_u32(st) + KPS * XB;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nwq.x), "=r"(nwq.y), "=r"(nwq.z), "=r"(nwq.w) : "r"(mx_su + mx_wo) : "memory");
{ uint16_t h; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h) : "r"(mx_su + mx_so) : "memory"); nsc = h; }
}
#pragma unroll
for (int kk = 0; kk < KPS; ++kk) {
const uint4 wq = nwq;
const uint32_t mx_spk = scale_pair_sel(nsc, 0, m16);
if (kk + 1 < KPS) {
if (MOE_HOIST) {
#if MX_VADU_K
const uint32_t mx_sk = smem_u32(st) + KPS * XB + (kk + 1) * WBLK;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nwq.x), "=r"(nwq.y), "=r"(nwq.z), "=r"(nwq.w) : "r"(mx_sk + mx_wo) : "memory");
{ uint16_t h; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h) : "r"(mx_sk + mx_so) : "memory"); nsc = h; }
#else
nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
nsc = *reinterpret_cast<const uint16_t*>(sbase + (kk + 1) * WBLK);
#endif
} else {
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
nsc = *reinterpret_cast<const uint16_t*>(st + KPS * XB + (kk + 1) * WBLK + soff);
}
} else if (XPF && it + 1 < KS / KPS) {
const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
nsc = *reinterpret_cast<const uint16_t*>(ring + ns * SLOT + KPS * XB + soff);
}

uint8_t* xs = st + kk * XB;

const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
if constexpr (GROUP4) {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
convert8(q, mx_spk, afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
}
if constexpr (MMA32) {


const uint32_t xbase = smem_u32(st + kk * XB);
#pragma unroll
for (int j = 0; j < 4; ++j) {
float* ca = (NACC > 1 && (j & 1)) ? acc2 : acc;
#pragma unroll
for (int q2 = 0; q2 < 2; ++q2) {
if (2 * q2 < nblk) {
const int mrow = 8 * (2 * q2 + (lane >> 4)) + (lane & 7);
const int chunk = (2 * j + ((lane >> 3) & 1)) ^ (lane & 7);
uint32_t bfr[4];
ldsm_x4(bfr, xbase + mrow * 128 + (chunk << 4));
mma16816(ca + 8 * q2, afrag[(kk & 1) * 4 + j], bfr[0], bfr[1]);
if (2 * q2 + 1 < nblk) mma16816(ca + 8 * q2 + 4, afrag[(kk & 1) * 4 + j], bfr[2], bfr[3]);
}
}
}
if (kk == 0 && it > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * mx_ps); }
} else {
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j)
wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
: ((NACC > 1 && (kk & 1)) ? acc2 : acc),
afrag[(DEEP ? kk : (kk & 1)) * 4 + j], desc + 2 * j, 1);
wg_commit();
if constexpr (DEEP) {
wg_wait<MOE_SMALL_WAIT>();

if (kk == MOE_SMALL_WAIT - 1 && it > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * mx_ps); }
} else {
wg_wait<1>();

if (kk == 0 && it > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * mx_ps); }
}
}
} else {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
convert8(q, mx_spk, afrag[j & 1], m16, m64);
wg_fence();
wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
wg_commit();
wg_wait<1>();
if (kk == 0 && j == 0 && it > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * mx_ps); }
}
}
}
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
wg_wait<0>();
rel_sync();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * (slot == 0 ? NSLOT - 1 : slot - 1));
}
if (t_mid) {
unsigned long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
*t_mid = t;
}
if constexpr (NACC > 3) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
} else if constexpr (NACC > 2) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];
} else if constexpr (NACC > 1) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
}

const float cs = p.gscale[e] * 128.f;
if (pubq && ctid == 0) wait_staging_free(pubq);
named_bar_sync(1, 256);
if (GATED) {
const int q = wg * 4 + w;


#pragma unroll
for (int j4 = 0; j4 < N / 32; ++j4) {
uint32_t r[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int jj = 4 * j4 + u;
const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
}
const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
"r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
if (pubq) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
named_bar_sync(1, 256);
if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
} else {
named_bar_sync(1, 256);
uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
const uint4* src = reinterpret_cast<const uint4*>(stg);
for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
if (done) {
__threadfence();
named_bar_sync(1, 256);
if (ctid == 0) atomicAdd(done, 1);
}
}
} else {
const int c0 = (wg * 4 + w) * 16 + g;

auto gemm2_half = [&]<int half, int NJ>() {
if (half) named_bar_sync(1, 256);

if constexpr (NJ >= 2) {
#pragma unroll
for (int j2 = 0; j2 < NJ / 2; ++j2) {
uint32_t r[4];
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int ai = 4 * (2 * j2 + u + half * 16);
r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
}
const int m = lane >> 3, rr = lane & 7;
const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
"r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
} else {
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int tl = 8 * jj + 2 * t + b;
const int ai = 4 * (jj + half * 16) + b;
__nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
r[c0] = __float2bfloat16_rn(acc[ai] * cs);
r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
}
}
}
constexpr int ntok = 8 * NJ;


if (pubq && half == (N > 128 ? 1 : 0)) {
named_bar_sync(1, 256);
if (ctid == 0)
enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
} else {
named_bar_sync(1, 256);
for (int i = ctid; i < ntok * 16; i += 256) {
const int tl = i >> 4, c = i & 15;
*reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
*reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
}
}
};
gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
}
}




struct FusedArgs {
Args g1, g2;
int* done;
unsigned long long* dbg;
int flags;




int* cit;
int* qctl;
int* tok_left;
int* cq;
const int* row_tok;
const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;
__nv_bfloat16* out;
int T;
};

#define MOE_FINE_NOINLINE 0
template <int N>
__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
volatile long long* pubq, int nreal = 256) {
consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);
}








#define MOE_CIT 0
#define CIT_BACKOFF_NS 500
#define CIT_SPIN_NS 200000000ull

__noinline__ __device__ void cit_release(const int* row_tok, int* tok_left, int* qctl, int* cq, int r0, int nreal, int lane) {



int t[8], prev[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int lr = lane + 32 * u;
t[u] = lr < nreal ? row_tok[r0 + lr] : -1;
}
#pragma unroll
for (int u = 0; u < 8; ++u) prev[u] = t[u] >= 0 ? atomicAdd(tok_left + t[u], -1) : 0;
bool any = false;
#pragma unroll
for (int u = 0; u < 8; ++u) any |= prev[u] == 1;
if (any) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
for (int u = 0; u < 8; ++u) {
if (prev[u] == 1) {
const int i = atomicAdd(qctl + 1, 1);
asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(t[u] + 1) : "memory");
}
}
}
}
DEVI void cit_combine(const FusedArgs& fa, int ctid, uint8_t* base) {



volatile int* slot = reinterpret_cast<volatile int*>(base + 768);
const int lane = ctid & 31, warp = ctid >> 5;
if (lane == 0) slot[warp] = 0;
named_bar_sync(1, 256);
if (warp == 0) {
if (lane == 0) {
unsigned long long t0, now;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
bool done = false;
while (!done) {
bool idle = true;
for (int w = 1; w < 8 && !done; ++w) {
if (slot[w] != 0) continue;
int head, tail;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(head) : "l"(fa.qctl) : "memory");
if (head >= fa.T) { done = true; break; }
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(tail) : "l"(fa.qctl + 1) : "memory");
if (tail <= head) break;
const int idx = atomicAdd(fa.qctl, 1);
if (idx >= fa.T) { done = true; break; }
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.cq + idx) : "memory");
if (v != 0) break;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
__nanosleep(100);
}
if (v != 0)
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(slot + w))), "r"(v) : "memory");
idle = false;
}
if (done) break;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
if (idle) __nanosleep(CIT_BACKOFF_NS);
}
for (int w = 1; w < 8; ++w) {
while (slot[w] != 0) __nanosleep(64);
slot[w] = -1;
}
}
__syncwarp();
return;
}
while (true) {
int v = 0;
if (lane == 0) {
while (true) {
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32((const void*)(slot + warp))) : "memory");
if (v != 0) break;
__nanosleep(32);
}
}
v = __shfl_sync(0xffffffffu, v, 0);
if (v < 0) break;
__syncwarp();
const int tok = v - 1;


int rows[8], nl = 0;
float wts[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int l = fa.lid[tok * 8 + k];
rows[k] = -1;
wts[k] = 0.f;
if (l >= 0) {
rows[k] = fa.rrow[tok * 8 + k];
wts[k] = fa.topw[tok * 8 + k];
++nl;
}
}
float sc[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
sc[k] = 0.f;
if (rows[k] >= 0) {
const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8;
uint4 q[16];
#pragma unroll
for (int j = 0; j < 16; ++j) asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q[j].x), "=r"(q[j].y), "=r"(q[j].z), "=r"(q[j].w) : "l"(src + 256 * j) : "memory");
float ss = 0.f;
#pragma unroll
for (int j = 0; j < 16; ++j) {
const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q[j]);
const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h[i]);
const float a = f.x * gv[2 * i], b = f.y * gv[2 * i + 1];
ss += a * a + b * b;
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
sc[k] = rsqrtf(ss / 4096.f + 1e-8f) * wts[k];
}
}
(void)nl;
#pragma unroll 4
for (int j = 0; j < 16; ++j) {
const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rows[k] >= 0) {
uint4 q;
asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
: "l"(reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8 + 256 * j) : "memory");
const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h[i]);
acc[2 * i] += (f.x * gv[2 * i]) * sc[k];
acc[2 * i + 1] += (f.y * gv[2 * i + 1]) * sc[k];
}
}
}
uint4 o;
__nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
*reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + lane * 8 + 256 * j) = o;
}
__syncwarp();
if (lane == 0) slot[warp] = 0;
}
}

template <int FINE>
#define MOE_EARLY_INIT 0
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
if constexpr (!MOE_EARLY_INIT) pdl_enter();
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t raw = smem_u32(smem_raw);
const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
uint8_t* base = smem_raw + pad;
const uint32_t bars = smem_u32(base);
const uint32_t ibar = bars + 16 * NSLOT;
volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
uint8_t* ring = base + 1024;
uint8_t* stg = ring + NSLOT * SLOT;

volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
if (threadIdx.x == 0) {
*reinterpret_cast<volatile int*>(base + 240) = 0;
*reinterpret_cast<volatile int*>(base + 244) = 0;
*reinterpret_cast<volatile int*>(base + 248) = 0;
for (int s = 0; s < NSLOT; ++s) {
mbar_init(bars + 8 * s, 1);
mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
}
for (int k = 0; k < 2; ++k) {
mbar_init(ibar + 8 * k, 1);
mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if constexpr (MOE_EARLY_INIT) pdl_enter();
const int nt = *fa.g1.ntiles;
const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
int slot = 0;
uint32_t ph = 0;
if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (threadIdx.x == MOE_PB) {
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
const int item = atomicAdd(fa.g1.counter, 1);
iring[k] = item;
mbar_arrive(ibar + 8 * k);
if (item >= nitems) break;
const bool second = item >= n1;
const Args& p = second ? fa.g2 : fa.g1;
const int it2 = second ? item - n1 : item;
const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
if (second) {
const int need = fa.g1.NT;
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
if (v >= need) break;
__nanosleep(64);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
const int kps = kps_for(n);
const uint32_t xb = n * 128;
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
if (pf) {
for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
}
for (int it = 0; it < KS / kps; ++it) {
if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
slot_proxy_fence();
const uint32_t full = bars + 8 * slot;
const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
const uint32_t dst = smem_u32(ring + slot * SLOT);
if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
k ^= 1;
if (k == 0) iph ^= 1;
}
} else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {



const int lane = threadIdx.x - (MOE_PB + 32);
const uint32_t stg_s = smem_u32(stg);
int seen = 0;
while (true) {
int r = 0;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
r = __shfl_sync(0xffffffffu, r, 0);
const int avail = r < 0 ? -r - 1 : r;
while (seen < avail) {
volatile long long* e = pubq + 4 * (seen & 7);
uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
int* d = reinterpret_cast<int*>(e[1]);
const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
if (kind == 0) {
if (lane == 0) {
bulk_s2g(dst, stg_s, amount);
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
} else {
for (int i = lane; i < amount * 16; i += 32) {
const int tl = i >> 4, c = i & 15;
*reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
}
}
__syncwarp();
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
int old = -1;
if (lane == 0) {
if (d) {
if (kind == 0) {
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
old = atomicAdd(d, 1);
}
}
if (MOE_CIT && kind == 1 && d != nullptr) {
old = __shfl_sync(0xffffffffu, old, 0);
__syncwarp();
if (old == fa.g2.NT - 1) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");

cit_release(fa.row_tok, fa.tok_left, fa.qctl, fa.cq, reinterpret_cast<volatile int*>(e)[6],
reinterpret_cast<volatile int*>(e)[7], lane);
}
}
++seen;
}
if (r < 0) break;
__nanosleep(64);
}
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
} else {
if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
int k = 0;
uint32_t iph = 0;
volatile long long* pq = pubq;
while (true) {
mbar_wait(ibar + 8 * k, iph);
const int item = iring[k];
named_bar_sync(1, 256);
if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);
if (item >= nitems) {
if (threadIdx.x == MOE_CB) {
const int pubn = *reinterpret_cast<volatile int*>(base + 244);
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
}
#define CIT_DBG_NOCOMBINE 0
if (MOE_CIT && fa.cit != nullptr && !CIT_DBG_NOCOMBINE) cit_combine(fa, threadIdx.x - MOE_CB, base);
break;
}
k ^= 1;
if (k == 0) iph ^= 1;
unsigned long long t_start = 0;
if (fa.dbg && threadIdx.x == MOE_CB) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
const bool first = item < n1;
const Args& p = first ? fa.g1 : fa.g2;
const int it2 = first ? item : item - n1;
const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
const int4 ti = p.tiles[tile];
int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);
unsigned long long t_mid = 0;
unsigned long long* tm = (fa.dbg && threadIdx.x == MOE_CB) ? &t_mid : nullptr;
switch (ti.z) {
case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
case 160:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
case 192:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
}
if (fa.dbg && threadIdx.x == MOE_CB) {
unsigned long long t_end;
unsigned int smid;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
fa.dbg[(size_t)item * 4 + 0] = t_start;
fa.dbg[(size_t)item * 4 + 1] = t_end;
fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;
}
}
}
}



DEVI int rem_tile(int r, int fine) {
if (r == 0) return 0;
if (r <= 32) return 32;
if (r <= 64) return 64;
if (!fine) return r <= 128 ? 128 : 256;
if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
if (r <= 128) return 128;
if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
return 256;
}
#define MOE_SPLIT_REM 1


DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
na = 128;
nb = rem_tile(r - 128, 0);
} else {
na = rem_tile(r, fine);
nb = 0;
}
}
template <int EO = 0>
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
const int fine = order >> 8;
order &= 255;





const int c = counts[e];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
const int rows = full * 256 + nr + nb;
const int nt = full + (nr > 0) + (nb > 0);


int cnt[10];
cnt[0] = rows;
#pragma unroll
for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
cnt[9] = nt;
int incl[10];
#pragma unroll
for (int k = 0; k < 10; ++k) {
int v = cnt[k];
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int a2 = __shfl_up_sync(0xffffffffu, v, o);
if (e >= o) v += a2;
}
incl[k] = v;
}
int tot[10];
#pragma unroll
for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
const int r0 = incl[0] - rows;
offsets[e] = r0;
rows_per_expert[e] = rows;
if (e == 31) *ntiles = tot[9];
if constexpr (EO) {
if (order == 3) {
int t0 = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j), ntj = __shfl_sync(0xffffffffu, nt, j);
if (cj > c || (cj == c && j < e)) t0 += ntj;
}
for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
return;
}
}
if (order == 0) {
const int t0 = incl[9] - nt;
for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
return;
}

int cbase[8];
{
int acc = 0;
#pragma unroll
for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
}
const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
auto pos_big = [&](int k) -> int {
if (order == 1 || B == 0) return k;
return k + min(S, (4 * k * S) / (5 * B));
};
auto pos_small = [&](int j) -> int {
if (order == 1) return B + j;
if (B == 0) return j;
const int lim = (4 * S) / 5;
const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
return j + bb;
};

const int p256 = cbase[0] + incl[1] - cnt[1];
for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
for (int k = 1; k < 6; ++k)
if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);

if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}




#define MOE_GATHER_MINB 8
#define MOE_PADFILL_PARTS 8


template <bool PLAN, int EO = 0>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
const int* __restrict__ pos, const int* __restrict__ offsets_in,
const int* __restrict__ counts, uint8_t* __restrict__ xt,
int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
int* __restrict__ rows_out = nullptr, int order = 0,
int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
int* __restrict__ qtail = nullptr) {
pdl_enter();
const int tok = blockIdx.x;
const int tid = threadIdx.x;
const int fine = order >> 8;
__shared__ float red[8];
__shared__ int off_s[32];
__shared__ __align__(16) uint32_t mx_grow[2048];
const int* offsets = offsets_in;
if constexpr (PLAN) {
if (tid < 32) {
const int c = counts[tid];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
const int rows = full * 256 + nr + nb;
int v = rows;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int a2 = __shfl_up_sync(0xffffffffu, v, o);
if (tid >= o) v += a2;
}
off_s[tid] = v - rows;
if (blockIdx.x == 0) plan_warp<EO>(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
}
offsets = off_s;
}
if (tok >= T) {
if constexpr (PLAN) __syncthreads();

const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
const int c = counts[e];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);

#pragma unroll
for (int q = 0; q < 2; ++q) {
const int n = q ? nb : nr;
if (n == 0) continue;
const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
const int used = q ? r - nr : (r < nr ? r : nr);
for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
for (int i = tid; i < 64 * 8; i += 256) {
const int stg = i >> 3, ch = i & 7;
*reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
make_uint4(0, 0, 0, 0);
}
}
}
return;
}

const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
uint4 v0 = src[0], v1 = src[1];

__shared__ long long mrow[8];
__shared__ int mn[8], mlr[8];
if constexpr (PLAN) __syncwarp();
if (tid < 8) {
const int k = tid;
const int l = lid[tok * 8 + k];
if (l < 0) {
rrow[tok * 8 + k] = -1;
mn[k] = 0;
} else {
const int ps = pos[tok * 8 + k];
const int c = counts[l];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
const int tl = ps >> 8;
int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
if (tl >= full && nb && lr >= nr) {
row0 += nr;
lr -= nr;
n = nb;
}
rrow[tok * 8 + k] = row0 + lr;
if (row_tok != nullptr) row_tok[row0 + lr] = tok;
mrow[k] = (long long)row0 * 8192 + lr * 128;
mn[k] = n;
mlr[k] = lr;
}
if (cq != nullptr) {
const unsigned lm = __ballot_sync(0xffu, l >= 0);
if (k == 0 && lm == 0) {
const int i = atomicAdd(qtail, 1);
asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
}
}
}
float f[16];
const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
}
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if ((tid & 31) == 0) red[tid >> 5] = ss;
__syncthreads();
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i];
const float rr = rsqrtf(tot / 4096.f + 1e-5f);
uint32_t outw[8];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 gg = g1p4(gw + tid * 16 + 4 * i);
__nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
__nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
outw[2 * i] = bf162_u32(a);
outw[2 * i + 1] = bf162_u32(b);
}
const int stg = tid >> 2, ch0 = 2 * (tid & 3);
uint32_t mx_o[8];
{
const int sw8 = (stg & 3) << 3, u0 = tid & 3;
uint4* wr = reinterpret_cast<uint4*>(mx_grow + 32 * stg + ((8 * u0) ^ sw8));
wr[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
wr[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
__syncwarp();
#pragma unroll
for (int u = 0; u < 4; ++u) {
const uint2 v = *reinterpret_cast<const uint2*>(mx_grow + 32 * stg + ((8 * u + 2 * u0) ^ sw8));
mx_o[u] = v.x; mx_o[4 + u] = v.y;
}
}
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int n = mn[k];
if (n == 0) continue;
const int lr = mlr[k];
uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
const int x = lr & 7;
*reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(mx_o[0], mx_o[1], mx_o[2], mx_o[3]);
*reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(mx_o[4], mx_o[5], mx_o[6], mx_o[7]);
}
}







__global__ void __launch_bounds__(512) route_rows_kernel(const int* __restrict__ ids, const int* __restrict__ lstart,
int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt, int T) {
__shared__ int s_cnt[32], s_base[32];
const int t = blockIdx.x * 16 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
__syncthreads();
int loc = 0, lpos = 0;
bool local = false;
if (t < T && lane < 8) {
const int e = ids[t * 8 + lane];
loc = (e - *lstart + 256) % 256;
local = loc < 32;
if (local) lpos = atomicAdd(&s_cnt[loc], 1);
}
__syncthreads();
if (threadIdx.x < 32) {
const int c = s_cnt[threadIdx.x];
s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
}
__syncthreads();
if (t < T && lane < 8) {
lid[t * 8 + lane] = local ? loc : -1;
pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
}
}
}

#include <cuda_runtime.h>
using namespace okc_moe;

template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
#define MOE_PADFILL 1
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
int NT, int smem, int* counter) {
Args a;
a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;
return a;
}
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
int* row_tok, int* cq, int* qtail) {
if (MX_EORD && T >= MX_EORD_MINT && T < MX_EORD_MAXT && (order & 255) == 1) {
order = (order & ~255) | 3;
okc_launch(moe_gather_kernel<true, 1>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
return;
}
okc_launch(moe_gather_kernel<true>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
}
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,
cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
const int* lid, const float* topw, const void* pw, void* out, int T) {
FusedArgs fa;
fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;
fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;
fa.dbg = (unsigned long long*)dbg;
fa.flags = flags;
fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);
fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);
fa.g1.flags = flags;
fa.g2.flags = flags;
fa.done = done;
if ((fa.flags >> 8) & 1)
okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
else
okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
void k_route_rows(const int* ids, const int* lstart, int* lid, int* pos, int* cnt, int T, cudaStream_t st) {
route_rows_kernel<<<(unsigned)((T + 15) / 16), 512, 0, st>>>(ids, lstart, lid, pos, cnt, T);
}
'''

VJM_CPP = r'''#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
int* row_tok, int* cq, int* qtail);
void k_moe_init(int smem);
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,
cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
const int* lid, const float* topw, const void* pw, void* out, int T);
void k_route_rows(const int* ids, const int* lstart, int* lid, int* pos, int* cnt, int T, cudaStream_t st);
static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
torch::Tensor rows, int64_t order, torch::Tensor cit, torch::Tensor tok) {

const bool on = cit.numel() > 0;
const int T = (int)p.size(0);
int* tk = on ? tok.data_ptr<int>() : nullptr;
k_moe_gather_plan(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),
(int)order, T, cur(), on ? tk + 2 * T : nullptr, on ? tk + T : nullptr,
on ? cit.data_ptr<int>() + (cit.numel() - 3) : nullptr);
}
void moe_init(int64_t smem) { k_moe_init((int)smem); }
void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
torch::Tensor done, torch::Tensor dbg, int64_t flags, torch::Tensor cit, torch::Tensor tok, torch::Tensor rrow,
torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {

const bool on = cit.numel() > 0;
const int T = (int)rrow.size(0);
int* c = on ? cit.data_ptr<int>() : nullptr;
int* tk = on ? tok.data_ptr<int>() : nullptr;
k_moe_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem, counter.data_ptr<int>(),
done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr, (int)flags, cur(),
c, on ? c + (cit.numel() - 4) : nullptr, tk, on ? tk + T : nullptr, on ? tk + 2 * T : nullptr,
rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(), on ? out.data_ptr() : nullptr, T);
}
void route_rows(torch::Tensor ids, torch::Tensor lstart, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, int64_t T) {
k_route_rows(ids.data_ptr<int>(), lstart.data_ptr<int>(), lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)T,
cur());
}
'''

import triton
import triton.language as tl

VJM_D_EXPERT = 4096
VJM_TOP_K = 8
VJM_LOCAL_EXPERTS = 32
VJM_KS, VJM_WBLK = 64, 4608
VJM_MOE_LARGE_T = 8192
VJM_MOE_MODE_SMALL = "fused"
VJM_MOE_MODE_LARGE = "fused"
VJM_MOE_ORDER_SMALL = 1
VJM_MOE_ORDER_LARGE = 1
VJM_MOE_FINE_ORDER_SHIFT = 8
VJM_MIN_TILE_ROWS = 32
VJM_MOE_TILE_SLACK = 64
VJM_MAX_PADDED_ROWS_PER_EXPERT = 256
VJM_FINE_MIN_T = 2048
VJM_SKINNY_TEST = False
VJM_CIT = False
VJM_GATHER_PLAN = True
VJM_MOE_SMEM_SM90 = 227 * 1024
VJM_COMBINE_NW_SMALL = 8
VJM_COMBINE_SMALL_T = 4096
VJM_COMBINE_PW_EARLY = tl.constexpr(False)


def VJM__fast_scales_ok(weights):



    return all(bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
               for k in ("w13_sf", "w2_sf"))


def VJM__codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)




VJM__CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}


def VJM__repack(w, sf, gated):
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]."""
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    if gated:
        nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, n_tiles, VJM_KS, VJM_WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)
    pos = torch.tensor([VJM__CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)
    for e in range(E):
        c = VJM__codes(w[e][perm]).to(torch.int32)

        c = c.view(n_tiles, 2, 4, 2, 8, VJM_KS, 4, 2, 4, 2)

        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, VJM_KS, 2, 4, 8, 4, 4, 8)




        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, VJM_KS, 4096)
        s = sf_u8[e][perm].view(n_tiles, 2, 4, 2, 8, VJM_KS, 4)
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, VJM_KS, 512)
        out[e, :, :, 4096:] = s
    return out


def VJM__max_tiles(T):
    """Upper bound on the plan's tile count for T tokens (min-size tiles + slack)."""
    return T * VJM_TOP_K // VJM_MIN_TILE_ROWS + VJM_MOE_TILE_SLACK


def VJM__moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None):
    """Routed experts on the pooler output p [T, 4096]: returns per-route rows y [rows, 4096] (bf16) and rrow.
    With cit (dict: zc = [max tiles | 4] zeroed counters, tok = [2T + rows] ints, topw, out) the fused kernel
    also writes the combined output (combine in the tail) and the caller skips the combine kernel."""
    dev = p.device
    mod = st["mod"]
    maxrows = T * VJM_TOP_K + VJM_LOCAL_EXPERTS * VJM_MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = VJM__max_tiles(T)
    offsets = torch.empty((VJM_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((VJM_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    large = T >= VJM_MOE_LARGE_T
    mode = VJM_MOE_MODE_LARGE if large else VJM_MOE_MODE_SMALL
    if order is None:
        order = VJM_MOE_ORDER_LARGE if large else VJM_MOE_ORDER_SMALL
    fine = 1 if (VJM_FINE_MIN_T and T >= VJM_FINE_MIN_T) else 0
    order = order | (fine << VJM_MOE_FINE_ORDER_SHIFT)
    xt = torch.empty((maxrows, VJM_D_EXPERT), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, VJM_TOP_K), dtype=torch.int32, device=dev)
    if cit is not None and (not VJM_GATHER_PLAN or mode != "fused"):
        raise RuntimeError("CIT needs the fused kernel and the gather+plan launch")
    cz = cit["zc"] if cit is not None else st["no_zero"]
    ctok = cit["tok"] if cit is not None else st["no_zero"]
    if not VJM_GATHER_PLAN:
        raise RuntimeError("VJM: only the gather+plan launch is carried")
    mod.moe_gather_plan(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, cz, ctok)
    inter = torch.empty((maxrows, VJM_D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, VJM_D_EXPERT), dtype=torch.bfloat16, device=dev)
    if mode == "fused":
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
        mod.moe_fused(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"],
                      st["nsm"] * (2 if VJM_SKINNY_TEST else 1), st["smem"],
                      zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"], st["moe_flags"] | (fine << VJM_MOE_FINE_ORDER_SHIFT), cz, ctok,
                      rrow, lid, cit["topw"] if cit is not None else st["no_zero_f"], st["g_post_expert_norm"],
                      cit["out"] if cit is not None else st["no_zero_b"])
    else:
        raise RuntimeError("VJM: only the fused mode is carried")
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets)


@triton.jit
def VJM__combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr = False):
    offs = tl.arange(0, H)
    if VJM_COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if not VJM_COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (tl.load(gs_ptr + lid) * pw)
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))

# ======================= END vjeux okc-2026 f35a41e muse_prefill_layer.py, MoE parts =======================





VJM__TOK = _fx_hash.sha256((VJM_CUDA + VJM_CPP).encode()).hexdigest()[:12]


def _vjm_load():
    return _load_inline_sync(name="pfc_vjm_" + VJM__TOK, cpp_sources=VJM_CPP, cuda_sources=VJM_CUDA,
                             functions=["moe_gather_plan", "moe_fused", "moe_init", "route_rows"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--use_fast_math"], verbose=False)


class _VjmLazy(_CngLazy):
    def _run(self):
        try:
            self._r = _vjm_load()
        except BaseException as e:
            self._e = e


VJM__ext = _VjmLazy()
VJM__ST = {}
VJM__HB = {}



def VJM__kp_perm64(dev):
    """pi(p), p = 0..63: the original index held at stored position p of a 64 group."""
    p = torch.arange(64, device=dev)
    c = p & 15
    return 16 * ((c >> 1) & 3) + 4 * (p >> 4) + ((c & 1) | ((c >> 3) << 1))


def VJM__kp_codes(packed, rowperm=None):
    """uint8 [R, K / 2] (low nibble = even K) -> rows in rowperm order (if given), K permuted by pi inside every 64-K group."""
    R, K2 = packed.shape
    K = 2 * K2
    nib = torch.stack((packed & 0xF, packed >> 4), -1).reshape(R, K)
    if rowperm is not None:
        nib = nib.index_select(0, rowperm)
    k = torch.arange(K, device=packed.device)
    nib = nib.index_select(1, (k // 64) * 64 + VJM__kp_perm64(packed.device)[k % 64]).reshape(R, K2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def VJM__vjm_regs(q):
    """VJM convert8's integer stage before the VDQX change (registers fed to HMUL2), q int64 words in [0, 2^32)."""
    m = DQ4_M
    return (q & m, (q << 4) & _F & m, _rotl(q, 10) & m, (((q << 6) & _F) & 0x80C080C0) | (_rotl(q, 14) & 0x01000100))


def VJM__dqx_bank(bank):
    """prefill-MX VDQX: recode the 4096 code bytes of every [.., WBLK] block in place, one expert at a time, so that dq4x_regs(new) ==
    VJM__vjm_regs(old) word for word (asserted on the real weights); scale bytes untouched."""
    for e in range(bank.shape[0]):
        cb = bank[e][..., :4096].contiguous()
        q = cb.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        c = VJM__vjm_regs(q)
        r = 0 * q
        for k in range(4):
            for jj, p in enumerate(DQ4_P):
                r = r | (((c[k] >> p) & 1) << (8 * k + jj))
        n = 0 * q
        for b in range(32):
            n = n | (_parity(r & DQ4X_INV[b]) << b)
        for x, y in zip(c, dq4x_regs(n)):
            assert torch.equal(x, y), "VDQX recode mismatch"
        bank[e][..., :4096] = torch.where(n >= 2**31, n - 2**32, n).to(torch.int32).contiguous().view(torch.uint8).view(cb.shape)
        del q, c, r, n, cb
    return bank


def VJM__kp_banks(weights):
    """(w13r, w2r): VJM__repack of W13 with K and its gate / up rows permuted by pi (rows: inside every 64-row block of each half; scales
    follow their rows), and of W2 with K permuted by pi."""
    w13, sf13, w2, sf2 = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    E, dev = w13.shape[0], w13.device
    r = torch.arange(4096, device=dev)
    base = (r // 64) * 64 + VJM__kp_perm64(dev)[r % 64]
    rows = torch.cat([base, base + 4096])
    w13r = VJM__repack(torch.stack([VJM__kp_codes(w13[e], rows) for e in range(E)]),
                       sf13.view(torch.uint8).index_select(1, rows).contiguous().view(torch.float8_e4m3fn), True)
    w2r = VJM__repack(torch.stack([VJM__kp_codes(w2[e]) for e in range(E)]), sf2, False)
    return VJM__dqx_bank(w13r), VJM__dqx_bank(w2r)


def VJM_prepare(weights, cap_tokens=16384):
    """state["moe_pf"]: {"fast", "cap_tokens"}; fills VJM__ST (the source's MoE state keys) when VJM_ can run"""
    dev = weights["w13"].device
    st = {"fast": False, "cap_tokens": cap_tokens}
    VJM__ST.clear()
    m = VJM__ext.mod()
    if (m is None or not VJM__fast_scales_ok(weights) or weights["w13"].shape[0] != VJM_LOCAL_EXPERTS or RMS_EPS != 1e-5
            or POST_NORM_EPS != 1e-8):
        return st
    m.moe_init(VJM_MOE_SMEM_SM90)
    VJM__ST.update(mod=m, smem=VJM_MOE_SMEM_SM90, nsm=torch.cuda.get_device_properties(dev).multi_processor_count,
                   **dict(zip(("w13r", "w2r"), VJM__kp_banks(weights))),
                   w13_gs=weights["w13_gs"].float().contiguous(), w2_gs=weights["w2_gs"].float().contiguous(),
                   g_pre_expert_norm=weights["pre_norm_w"].contiguous(), g_post_expert_norm=weights["post_norm_w"].contiguous(),
                   ones32=torch.ones(VJM_LOCAL_EXPERTS, dtype=torch.float32, device=dev),
                   no_zero=torch.empty((0,), dtype=torch.int32, device=dev), no_zero_f=torch.empty((0,), dtype=torch.float32, device=dev),
                   no_zero_b=torch.empty((0,), dtype=torch.bfloat16, device=dev),
                   moe_dbg=torch.empty((0,), dtype=torch.int64, device=dev), moe_flags=0)
    try:
        VJM__ST["vjc"] = callable(VJC__ext.vjc_combine)
    except Exception:
        VJM__ST["vjc"] = False
    st["fast"] = True
    return st


def VJM_route_side(topk_ids, lsp, T):
    """route-to-rows on the current stream: per-route local expert (or -1) and row position, per-expert counts in zb"""
    dev = topk_ids.device
    zb = torch.zeros((VJM_LOCAL_EXPERTS + 1 + VJM__max_tiles(T),), dtype=torch.int32, device=dev)
    lid = torch.empty((T, VJM_TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((T, VJM_TOP_K), dtype=torch.int32, device=dev)
    VJM__ST["mod"].route_rows(topk_ids.contiguous(), lsp.contiguous(), lid, pos, zb[:VJM_LOCAL_EXPERTS], T)
    VJM__HB["r"] = (zb, lid, pos)


def VJM_forward(p, topk_ids, lsp, topk_weights, pre):
    """the routed experts' combined output, bf16 [T, 4096], from the pooler output p (the pre-expert norm runs in the gather)"""
    T = p.shape[0]
    r = VJM__HB.pop("r", None) if pre else None
    VJM__HB.clear()
    if r is None:
        VJM_route_side(topk_ids, lsp, T)
        r = VJM__HB.pop("r")
    elif not torch.cuda.is_current_stream_capturing():
        for t in r:
            t.record_stream(torch.cuda.current_stream())
    zb, lid, pos = r
    ex = VJM__moe_forward(VJM__ST, p.contiguous(), lid, pos, zb[:VJM_LOCAL_EXPERTS], T, zb=zb[VJM_LOCAL_EXPERTS:])
    moe = torch.empty((T, VJM_D_EXPERT), dtype=torch.bfloat16, device=p.device)
    if VJM__ST.get("vjc"):
        VJC__ext.vjc_combine(ex["y"], ex["rrow"], lid, topk_weights.to(torch.float32).contiguous(), VJM__ST["g_post_expert_norm"], moe)
    else:
        VJM__combine_kernel[(T,)](ex["y"], ex["rrow"], lid, topk_weights.to(torch.float32).contiguous(), VJM__ST["ones32"],
                                  VJM__ST["g_post_expert_norm"], moe, H=VJM_D_EXPERT,
                                  num_warps=VJM_COMBINE_NW_SMALL if T <= VJM_COMBINE_SMALL_T else 8)
    return moe




VJC_CUDA = r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>





__device__ __forceinline__ void vjc_bf8(const uint4 u, float* f) {
const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(q[i] << 16); f[2 * i + 1] = __uint_as_float(q[i] & 0xffff0000u); }
}
__global__ void __launch_bounds__(256) vjc_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
const int* __restrict__ lid, const float* __restrict__ w, const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out, int T) {
constexpr int P = 256, R = 2, V = 4096 / P, U = V / 8, NW = P / 32;
__shared__ float red[2][R][NW];
const int lt = threadIdx.x, warp = lt >> 5, lane = lt & 31;
const int t = blockIdx.x;
if (t >= T) return;
const int c0 = lt * V;
const uint4* pp = reinterpret_cast<const uint4*>(pw + c0);
const int ml = lane < 8 ? __ldg(lid + t * 8 + lane) : -1;
const int mr = lane < 8 ? __ldg(rrow + t * 8 + lane) : 0;
const float mw = lane < 8 ? __ldg(w + t * 8 + lane) : 0.f;
unsigned mask = __ballot_sync(0xffffffffu, ml >= 0);
float acc[V];
#pragma unroll
for (int i = 0; i < V; i++) acc[i] = 0.f;
int par = 0;
while (mask) {
int ks[R]; bool on[R];
#pragma unroll
for (int i = 0; i < R; i++) { on[i] = mask != 0u; ks[i] = on[i] ? __ffs(mask) - 1 : 0; mask &= mask - 1u; }
uint4 cu[R][U];
#pragma unroll
for (int i = 0; i < R; i++) {
const int r = __shfl_sync(0xffffffffu, mr, ks[i]);
if (on[i]) {
const uint4* yp = reinterpret_cast<const uint4*>(y + (size_t)r * 4096 + c0);
#pragma unroll
for (int j = 0; j < U; j++) cu[i][j] = __ldcs(yp + j);
} else {
#pragma unroll
for (int j = 0; j < U; j++) cu[i][j] = make_uint4(0u, 0u, 0u, 0u);
}
}
float sq[R];
#pragma unroll
for (int i = 0; i < R; i++) {
float s = 0.f;
#pragma unroll
for (int j = 0; j < U; j++) { float f[8], q[8]; vjc_bf8(cu[i][j], f); vjc_bf8(__ldg(pp + j), q);
#pragma unroll
for (int e = 0; e < 8; e++) { const float v = f[e] * (1.f + q[e]); s = fmaf(v, v, s); } }
sq[i] = s;
}
#pragma unroll
for (int i = 0; i < R; i++) {
#pragma unroll
for (int m = 16; m; m >>= 1) sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], m);
}
if (lane == 0) {
#pragma unroll
for (int i = 0; i < R; i++) red[par][i][warp] = sq[i];
}
__syncthreads();
#pragma unroll
for (int i = 0; i < R; i++) {
if (!on[i]) continue;
float tot = 0.f;
#pragma unroll
for (int q = 0; q < NW; q++) tot += red[par][i][q];
const float sc = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * __shfl_sync(0xffffffffu, mw, ks[i]);
#pragma unroll
for (int j = 0; j < U; j++) { float f[8], q[8]; vjc_bf8(cu[i][j], f); vjc_bf8(__ldg(pp + j), q);
#pragma unroll
for (int e = 0; e < 8; e++) acc[8 * j + e] = fmaf(f[e] * (1.f + q[e]), sc, acc[8 * j + e]); }
}
par ^= 1;
}
uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0);
#pragma unroll
for (int j = 0; j < U; j++) {
uint4 o; uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int i = 0; i < 4; i++) { __nv_bfloat162 b = __floats2bfloat162_rn(acc[8 * j + 2 * i], acc[8 * j + 2 * i + 1]); ow[i] = *reinterpret_cast<uint32_t*>(&b); }
op[j] = o;
}
}
void vjc_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor w, torch::Tensor pw, torch::Tensor out) {
const int T = lid.size(0);
TORCH_CHECK(y.size(1) == 4096 && out.size(1) == 4096 && rrow.size(0) == T && lid.size(1) == 8 && w.size(0) == T && pw.numel() == 4096
&& y.is_contiguous() && rrow.is_contiguous() && lid.is_contiguous() && w.is_contiguous() && out.is_contiguous()
&& y.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kFloat && pw.scalar_type() == at::kBFloat16, "vjc_combine");
if (T == 0) return;
vjc_combine_kernel<<<T, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), rrow.data_ptr<int>(), lid.data_ptr<int>(), w.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T);
}
"""
VJC__ext = _bg_load(name="pfc_vjc_c7ed685d56", cpp_sources="void vjc_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor w, torch::Tensor pw, torch::Tensor out);",
                     cuda_sources=VJC_CUDA, functions=["vjc_combine"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     verbose=False)




FLS__HOST = r"""
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash_fwd_launch_template.h"
#include "grouped_prepare.cuh"
#include "grouped_num_splits.cuh"
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl) {
TORCH_CHECK(params.b <= 31);
const int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
if (params.varlen_sort_batches) {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
} else {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, false>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}
}

static void fill_params(Flash_fwd_params& p, int B, int T, int npages, int seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.page_size = 1; p.num_pages = npages; p.seqlen_k = seqlen_k; p.total_k = npages;
p.seqlen_k_rounded = ((p.seqlen_k + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.is_e4m3 = true; p.pack_gqa = true; p.pagedkv_tma = false;
const bool local = window_left >= 0 && window_left < seqlen_k - 1;
p.is_causal = !local; p.is_local = local;
p.window_size_left = local ? (int)window_left : seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = B <= 992; p.varlen_sort_batches = !local; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int*>(1);
}


torch::Tensor fl_local_fwd(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B <= 31 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && page_table.is_contiguous() && page_table.scalar_type() == at::kInt);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
TORCH_CHECK(p.is_local, "FL: local calls only");
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 1;
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, false, false, false, false>(p, stream);
return out;
}


torch::Tensor fl_local_fwd_list(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left,
torch::Tensor tile_list, int64_t maxlen, int64_t nbins) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B <= 31 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && page_table.is_contiguous() && page_table.scalar_type() == at::kInt);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
TORCH_CHECK(p.is_local, "FL: local calls only");
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 1;
TORCH_CHECK(nbins == p.num_sm && tile_list.scalar_type() == at::kInt && tile_list.is_contiguous() && tile_list.numel() == nbins * maxlen,
"STL: tile list does not match this device");
p.tile_list = tile_list.data_ptr<int>(); p.tile_list_maxlen = (int)maxlen; p.tile_list_nbins = (int)nbins;
p.skip_scheduler_metadata_computation = true;
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, false, false, false, false>(p, stream);
return out;
}
"""
FLS__CPP = ("torch::Tensor fl_local_fwd_list(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
            "torch::Tensor, double, int64_t, int64_t, torch::Tensor, int64_t, int64_t);")
FLS__SHAPES = ((4, 753, 80753, 2047), (1, 16384, 49152, 2047))
FLS__PLANS = {}


def _stl_load(tag, host, cpp, fns, flags):
    files = CNGS_headers(_fx_files())
    tok = _fx_hash.sha256((FX__DIGEST + host + CNGS__STATIC + TCM__E).encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), f"pfb_{tag}_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name=f"pfb_{tag}_" + tok, cpp_sources=cpp, cuda_sources=host, functions=fns,
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=flags + ["-DFA_STATIC_LIST"], verbose=False)


class _FlsLazy(_CngLazy):
    def _run(self):
        try:
            self._r = _stl_load("fls", FLS__HOST, FLS__CPP, ["fl_local_fwd_list"], FX__FLAGS + ["-DFA_TCM"])
        except BaseException as e:
            self._e = e


FLS__ext = _FlsLazy()


def STL_prepare(device):
    """FLS_: (batch, m-block, kv head) order dealt round-robin over the CTAs (equal tiles)"""
    import math
    nbins = torch.cuda.get_device_properties(device).multi_processor_count
    for (B, L, S, wl) in FLS__SHAPES:
        nmb = math.ceil(L * 8 / 192)
        codes = [mb | (h << 16) | (b << 24) for b in range(B) for mb in range(nmb) for h in range(2)]
        maxlen = -(-len(codes) // nbins)
        flat = []
        for c in range(nbins):
            row = codes[c::nbins]
            flat += row + [-1] * (maxlen - len(row))
        assert sorted(x for x in flat if x >= 0) == sorted(codes)
        FLS__PLANS[(B, B * L, L, S, wl)] = (torch.tensor(flat, dtype=torch.int32, device=device), maxlen, nbins)



FL__HOST = r"""
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash_fwd_launch_template.h"
#include "grouped_prepare.cuh"
#include "grouped_num_splits.cuh"
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl) {
TORCH_CHECK(params.b <= 31);
const int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
const int max_kvblocks_in_l2 = (8 * 1024 * 1024) / (blockN * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2));
if (params.varlen_sort_batches) {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, true>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
} else {
{
cudaLaunchConfig_t pfb_cfg = {}; pfb_cfg.gridDim = dim3(1); pfb_cfg.blockDim = dim3(32); pfb_cfg.dynamicSmemBytes = 0; pfb_cfg.stream = stream;
cudaLaunchAttribute pfb_at[1]; pfb_at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pfb_at[0].val.programmaticStreamSerializationAllowed = 1; pfb_cfg.attrs = pfb_at; pfb_cfg.numAttrs = 1;
cudaLaunchKernelEx(&pfb_cfg, flash::prepare_varlen_num_blocks_kernel<1, false>,
params.seqlen_q, params.seqlen_k, params.seqlen_knew, params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k, params.leftpad_k, params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN), params.tile_count_semaphore, params.num_m_blocks_ptr, params.num_splits_dynamic_ptr,
params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr, enable_pdl, params.is_causal, packgqa, max_kvblocks_in_l2);
}
}
}

static void fill_params(Flash_fwd_params& p, int B, int T, int npages, int seqlen_k, int64_t max_seqlen_q, int64_t window_left) {
p.arch = 90; p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
p.b = p.b_k = B; p.h = 16; p.h_k = 2;
p.seqlen_q = (int)max_seqlen_q; p.total_q = T; p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
p.page_size = 1; p.num_pages = npages; p.seqlen_k = seqlen_k; p.total_k = npages;
p.seqlen_k_rounded = ((p.seqlen_k + 127) / 128) * 128;
p.d = p.d_rounded = p.dv = p.dv_rounded = 64;
p.is_e4m3 = true; p.pack_gqa = true; p.pagedkv_tma = false;
const bool local = window_left >= 0 && window_left < seqlen_k - 1;
p.is_causal = !local; p.is_local = local;
p.window_size_left = local ? (int)window_left : seqlen_k - 1; p.window_size_right = 0;
p.p_dropout = p.rp_dropout = 1.f; p.p_dropout_in_uint8_t = 255;
p.prepare_varlen_pdl = B <= 992; p.varlen_sort_batches = !local; p.head_swizzle = true;
p.num_splits_dynamic_ptr = reinterpret_cast<int*>(1);
}


torch::Tensor fl_local_fwd(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqused_k, torch::Tensor cuq,
torch::Tensor k_scale, torch::Tensor v_scale, double softmax_scale, int64_t max_seqlen_q, int64_t window_left) {
const c10::cuda::CUDAGuard device_guard(q.device());
const int B = page_table.size(0), T = q.size(0);
TORCH_CHECK(B <= 31 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
TORCH_CHECK(kc.size(1) == 1 && page_table.is_contiguous() && page_table.scalar_type() == at::kInt);
Flash_fwd_params p{};
fill_params(p, B, T, (int)kc.size(0), (int)page_table.size(1), max_seqlen_q, window_left);
TORCH_CHECK(p.is_local, "FL: local calls only");
p.q_ptr = q.data_ptr(); p.k_ptr = kc.data_ptr(); p.v_ptr = vc.data_ptr();
p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
p.k_row_stride = kc.stride(1); p.k_head_stride = kc.stride(2); p.k_batch_stride = kc.stride(0);
p.v_row_stride = vc.stride(1); p.v_head_stride = vc.stride(2); p.v_batch_stride = vc.stride(0);
p.v_dim_stride = 1;
p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>();
p.k_descale_ptr = k_scale.data_ptr<float>(); p.v_descale_ptr = v_scale.data_ptr<float>();
p.scale_softmax = static_cast<float>(softmax_scale);
p.num_splits = 1;
const int b_rounded = ((B + 3) / 4) * 4;
auto out = torch::empty({T, 16, 64}, q.options().dtype(at::kBFloat16));
auto lse = torch::empty({16, T}, q.options().dtype(at::kFloat));
auto meta = torch::empty({4 * b_rounded + 1}, q.options().dtype(at::kInt));
p.o_ptr = out.data_ptr(); p.o_row_stride = out.stride(0); p.o_head_stride = out.stride(1);
p.softmax_lse_ptr = lse.data_ptr();
p.num_splits_dynamic_ptr = meta.data_ptr<int>(); p.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
p.varlen_batch_idx_ptr = nullptr; p.num_nheads_in_l2_ptr = meta.data_ptr<int>() + 2 * b_rounded;
p.tile_count_semaphore = meta.data_ptr<int>() + 4 * b_rounded; p.tile_count_semaphore_offset = 4 * b_rounded;
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_flash_fwd<90, 64, 64, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
false, true, false, true, true, false, false, false, true, false, false, false, false>(p, stream);
return out;
}
"""
FL__CPP = "torch::Tensor fl_local_fwd(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t);"


def _fl_load():
    files = _fx_files()
    tok = _fx_hash.sha256((FX__DIGEST + FL__HOST).encode()).hexdigest()[:12]
    d = _fx_os.path.join(_fx_tmp.gettempdir(), "pfb_fl_hdr_" + tok)
    _fx_os.makedirs(d, exist_ok=True)
    for n, t in files.items():
        with open(_fx_os.path.join(d, n), "w") as f:
            f.write(t)
    return _load_inline_sync(name="pfb_fl_" + tok, cpp_sources=FL__CPP, cuda_sources=FL__HOST, functions=["fl_local_fwd"],
                             extra_include_paths=[d, _fx_cutlass_inc()], extra_cflags=["-O3", "-std=c++20"],
                             extra_cuda_cflags=FX__FLAGS, verbose=False)


class _FlLazy(_CngLazy):
    def _run(self):
        try:
            self._r = _fl_load()
        except BaseException as e:
            self._e = e


FL__ext = _FlLazy()
FL__USE = {}


def FL_use(B, T, L, S, wl):
    """True for page-1 local calls (wl = window - 1 < S - 1) that FA3's own heuristic runs with 1 split (CNG_'s fxp_nsplit: the installed
    call's parameters), B <= 31, both extensions built (shape-only, cached)."""
    key = (B, T, L, S, wl)
    if key not in FL__USE:
        ok = B <= 31 and 0 <= wl < S - 1
        if ok:
            c = CNG__ext.mod()
            ok = c is not None and int(c.fxp_nsplit(B, T, S, L, wl)) == 1 and FL__ext.mod() is not None
        FL__USE[key] = ok
    return FL__USE[key]


"""SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline as _li

_L_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

__global__ void __launch_bounds__(512) rms4096(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
__nv_bfloat16* __restrict__ y, float eps) {
__shared__ float red[16];
const int r = blockIdx.x, c = threadIdx.x * 8;
uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)r * 4096 + c);
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v);
float f[8], sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) { f[i] = __bfloat162float(v8[i]); sq += f[i] * f[i]; }
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sq;
__syncthreads();
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot += red[i];
float inv = rsqrtf(tot * (1.f / 4096.f) + eps);
float4 w0 = *reinterpret_cast<const float4*>(w + c), w1 = *reinterpret_cast<const float4*>(w + c + 4);
float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(f[i] * inv * ww[i]);
*reinterpret_cast<uint4*>(y + (size_t)r * 4096 + c) = o;
}
torch::Tensor rmsnorm4096(torch::Tensor x, torch::Tensor w, double eps) {
auto y = torch::empty_like(x);
rms4096<<<x.size(0), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (float)eps);
return y;
}





__global__ void __launch_bounds__(1024) boundary8192(const float* __restrict__ stream, const __nv_bfloat16* __restrict__ br,
int nb, const float* __restrict__ in_scale, const float* __restrict__ alpha, const float* __restrict__ beta,
const float* __restrict__ next_w, float* __restrict__ s_out, __nv_bfloat16* __restrict__ y_out,
float* __restrict__ y32, float eps_post, float eps) {
__shared__ float red[32];
const int r = blockIdx.x, c = threadIdx.x * 8, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
float b[8];
if (c < nb) {
uint4 v = *reinterpret_cast<const uint4*>(br + (size_t)r * nb + c);
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
for (int i = 0; i < 8; i++) b[i] = __bfloat162float(v8[i]);
if (in_scale) {
float4 a0 = *reinterpret_cast<const float4*>(in_scale + c), a1 = *reinterpret_cast<const float4*>(in_scale + c + 4);
b[0] *= a0.x; b[1] *= a0.y; b[2] *= a0.z; b[3] *= a0.w; b[4] *= a1.x; b[5] *= a1.y; b[6] *= a1.z; b[7] *= a1.w;
}
} else {
#pragma unroll
for (int i = 0; i < 8; i++) b[i] = 0.f;
}
float sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) sq += b[i] * b[i];
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if (lane == 0) red[warp] = sq;
__syncthreads();
float t = lane < 32 ? red[lane] : 0.f;
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invb = rsqrtf(t * (1.f / 8192.f) + eps_post);
float st[8], ss = 0.f;
const float* sr = stream + (size_t)r * 8192 + c;
float4 s0 = *reinterpret_cast<const float4*>(sr), s1 = *reinterpret_cast<const float4*>(sr + 4);
float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
float4 al0 = *reinterpret_cast<const float4*>(alpha + c), al1 = *reinterpret_cast<const float4*>(alpha + c + 4);
float4 be0 = *reinterpret_cast<const float4*>(beta + c), be1 = *reinterpret_cast<const float4*>(beta + c + 4);
float al[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
float be[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};
#pragma unroll
for (int i = 0; i < 8; i++) { st[i] = al[i] * sv[i] + be[i] * (b[i] * invb); ss += st[i] * st[i]; }
float* so = s_out + (size_t)r * 8192 + c;
*reinterpret_cast<float4*>(so) = make_float4(st[0], st[1], st[2], st[3]);
*reinterpret_cast<float4*>(so + 4) = make_float4(st[4], st[5], st[6], st[7]);
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
__syncthreads();
if (lane == 0) red[warp] = ss;
__syncthreads();
t = red[lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invs = rsqrtf(t * (1.f / 8192.f) + eps);
float4 n0 = *reinterpret_cast<const float4*>(next_w + c), n1 = *reinterpret_cast<const float4*>(next_w + c + 4);
float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
float y[8];
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int i = 0; i < 8; i++) { y[i] = st[i] * invs * nw[i]; o8[i] = __float2bfloat16(y[i]); }
*reinterpret_cast<uint4*>(y_out + (size_t)r * 8192 + c) = o;
if (y32) {
float* yo = y32 + (size_t)r * 8192 + c;
*reinterpret_cast<float4*>(yo) = make_float4(y[0], y[1], y[2], y[3]);
*reinterpret_cast<float4*>(yo + 4) = make_float4(y[4], y[5], y[6], y[7]);
}
}
std::vector<torch::Tensor> boundary(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale,
torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps) {
const int T = stream.size(0);
auto s_out = torch::empty_like(stream);
auto y = torch::empty({T, 8192}, br.options());
torch::Tensor y32;
if (want32) y32 = torch::empty({T, 8192}, stream.options());
boundary8192<<<T, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(stream.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()), (int)br.size(1),
in_scale.has_value() ? in_scale->data_ptr<float>() : nullptr, alpha.data_ptr<float>(), beta.data_ptr<float>(),
next_w.data_ptr<float>(), s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
want32 ? y32.data_ptr<float>() : nullptr, (float)eps_post, (float)eps);
if (want32) return {y, s_out, y32};
return {y, s_out};
}





__device__ __forceinline__ uint32_t bp_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bp_mbar_wait(uint64_t* b, uint32_t parity) {
asm volatile("{\n .reg .pred p;\n BPW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra BPW_%=;\n}\n"
:: "r"(bp_smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bp_issue_row(uint8_t* slot, uint64_t* bar, const __nv_bfloat16* a_row, const float* s_row) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bp_smem_u32(bar)), "r"(49152) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(slot)), "l"(a_row), "r"(16384), "r"(bp_smem_u32(bar)) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(slot + 16384)), "l"(s_row), "r"(32768), "r"(bp_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void glc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void glc_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(dst)), "l"(src), "r"(bytes), "r"(bp_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void glc_expect(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bp_smem_u32(bar)), "r"(bytes) : "memory");
}
// GLC loads ahead of the wait are volatile asm, so the compiler keeps them ahead of it.
template <int GLC> __device__ __forceinline__ float4 glc_ld4(const float* p) {
if constexpr (GLC) { float4 v; asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
else return __ldg(reinterpret_cast<const float4*>(p));
}
// During capture: make the next node's kernel dependencies programmatic edges from the launch-completion port (it fires once every
// block of the preceding kernel has started; the kernel's griddepcontrol.wait still waits for its completion). True if set.
static bool glc_edge(cudaStream_t s) {
cudaStreamCaptureStatus cs; unsigned long long id = 0; cudaGraph_t g = nullptr;
const cudaGraphNode_t* deps = nullptr; const cudaGraphEdgeData* ed = nullptr; size_t n = 0;
#if CUDART_VERSION >= 13000
if (cudaStreamGetCaptureInfo(s, &cs, &id, &g, &deps, &ed, &n) != cudaSuccess || cs != cudaStreamCaptureStatusActive || n != 1) return false;
#else
if (cudaStreamGetCaptureInfo_v3(s, &cs, &id, &g, &deps, &ed, &n) != cudaSuccess || cs != cudaStreamCaptureStatusActive || n != 1) return false;
#endif
cudaGraphNodeType t;
if (cudaGraphNodeGetType(deps[0], &t) != cudaSuccess || t != cudaGraphNodeTypeKernel) return false;
cudaGraphNode_t d = deps[0];
cudaGraphEdgeData e = ed ? ed[0] : cudaGraphEdgeData{};
e.from_port = cudaGraphKernelNodePortLaunchCompletion; e.type = cudaGraphDependencyTypeProgrammatic;
#if CUDART_VERSION >= 13000
return cudaStreamUpdateCaptureDependencies(s, &d, &e, 1, cudaStreamSetCaptureDependencies) == cudaSuccess;
#else
return cudaStreamUpdateCaptureDependencies_v2(s, &d, &e, 1, cudaStreamSetCaptureDependencies) == cudaSuccess;
#endif
}
static inline bool glc_t2y(int T) { return T == 753; }
__global__ void __launch_bounds__(1024, 1) bnd1p(const float* __restrict__ stream, const __nv_bfloat16* __restrict__ br,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
__nv_bfloat16* __restrict__ y_out, float* __restrict__ invb_out, float eps_post, float eps, int T) {
constexpr int DEPTH = 2, ROWB = 16384 + 32768;
extern __shared__ __align__(128) uint8_t bp_ring[];
__shared__ __align__(8) uint64_t fullb[DEPTH];
__shared__ float red[2][32];
const int tid = threadIdx.x, c = tid * 8, lane = tid & 31, warp = tid >> 5;
const int G = gridDim.x;
const int nrows = (int)blockIdx.x < T ? (T - 1 - (int)blockIdx.x) / G + 1 : 0;
if (tid == 0) {
for (int d = 0; d < DEPTH; d++) asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bp_smem_u32(fullb + d)), "r"(1));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (tid == 0)
for (int d = 0; d < DEPTH && d < nrows; d++) {
const int rj = (int)blockIdx.x + d * G;
bp_issue_row(bp_ring + d * ROWB, fullb + d, br + (size_t)rj * 8192, stream + (size_t)rj * 8192);
}
float al[8], be[8], nw[8];
{
const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + c)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + c + 4));
const float4 b0 = __ldg(reinterpret_cast<const float4*>(beta + c)), b1 = __ldg(reinterpret_cast<const float4*>(beta + c + 4));
const float4 n0 = __ldg(reinterpret_cast<const float4*>(next_w + c)), n1 = __ldg(reinterpret_cast<const float4*>(next_w + c + 4));
al[0] = a0.x; al[1] = a0.y; al[2] = a0.z; al[3] = a0.w; al[4] = a1.x; al[5] = a1.y; al[6] = a1.z; al[7] = a1.w;
be[0] = b0.x; be[1] = b0.y; be[2] = b0.z; be[3] = b0.w; be[4] = b1.x; be[5] = b1.y; be[6] = b1.z; be[7] = b1.w;
nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w; nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
}
for (int i = 0; i < nrows; i++) {
const int r = (int)blockIdx.x + i * G, sl = i % DEPTH;
bp_mbar_wait(fullb + sl, (uint32_t)((i / DEPTH) & 1));
const uint8_t* slot = bp_ring + sl * ROWB;
const uint4 av = *reinterpret_cast<const uint4*>(slot + c * 2);
const float4 s0a = *reinterpret_cast<const float4*>(slot + 16384 + c * 4);
const float4 s0b = *reinterpret_cast<const float4*>(slot + 16384 + c * 4 + 16);
const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&av);
float sq = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) { const float bi = __bfloat162float(v8[k]); sq += bi * bi; }
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if (lane == 0) red[0][warp] = sq;
__syncthreads();
float t = red[0][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invb = rsqrtf(t * (1.f / 8192.f) + eps_post);
if (tid == 0) invb_out[r] = invb;
const float sv[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
float st[8], ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) { st[k] = al[k] * sv[k] + be[k] * (__bfloat162float(v8[k]) * invb); ss += st[k] * st[k]; }
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
if (lane == 0) red[1][warp] = ss;
__syncthreads();
if (tid == 0 && i + DEPTH < nrows) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
const int rj = (int)blockIdx.x + (i + DEPTH) * G;
bp_issue_row(bp_ring + sl * ROWB, fullb + sl, br + (size_t)rj * 8192, stream + (size_t)rj * 8192);
}
t = red[1][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invs = rsqrtf(t * (1.f / 8192.f) + eps);
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int k = 0; k < 8; k++) { const float y = st[k] * invs * nw[k]; o8[k] = __float2bfloat16(y); }
*reinterpret_cast<uint4*>(y_out + (size_t)r * 8192 + c) = o;
}
}

__global__ void __launch_bounds__(1024, 1) bnd2p(const float* __restrict__ stream0, const __nv_bfloat16* __restrict__ a1,
const float* __restrict__ invb1, const float* __restrict__ alpha1, const float* __restrict__ beta1,
const __nv_bfloat16* __restrict__ br, const float* __restrict__ in_scale, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ next_w, float* __restrict__ s_out, __nv_bfloat16* __restrict__ y_out,
float eps_post, float eps, int T) {
extern __shared__ __align__(16) float4 bp_cq[];
__shared__ float red[2][32];
const int tid = threadIdx.x, c = tid * 8, lane = tid & 31, warp = tid >> 5;
{
const float* src[6] = {alpha1, beta1, in_scale, alpha, beta, next_w};
#pragma unroll
for (int v = 0; v < 6; v++) {
bp_cq[(2 * v) * 1024 + tid] = __ldg(reinterpret_cast<const float4*>(src[v] + c));
bp_cq[(2 * v + 1) * 1024 + tid] = __ldg(reinterpret_cast<const float4*>(src[v] + c + 4));
}
}
int r = blockIdx.x;
if (r >= T) return;
uint4 cf = __ldg(reinterpret_cast<const uint4*>(br + (size_t)r * 8192 + c));
uint4 ca = __ldg(reinterpret_cast<const uint4*>(a1 + (size_t)r * 8192 + c));
float cib = __ldg(invb1 + r);
float4 cs0a = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)r * 8192 + c));
float4 cs0b = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)r * 8192 + c + 4));
for (; r < T; r += gridDim.x) {
const int rn = r + gridDim.x;
{ const int rp = r + 2 * gridDim.x;
if (tid == 0 && rp < T) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(stream0 + (size_t)rp * 8192), "r"(32768) : "memory"); }
const float4 s0a = cs0a, s0b = cs0b;
uint4 nf, na; float nib; float4 ns0a, ns0b;
if (rn < T) {
nf = __ldg(reinterpret_cast<const uint4*>(br + (size_t)rn * 8192 + c));
na = __ldg(reinterpret_cast<const uint4*>(a1 + (size_t)rn * 8192 + c));
nib = __ldg(invb1 + rn);
ns0a = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)rn * 8192 + c));
ns0b = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)rn * 8192 + c + 4));
}
const __nv_bfloat16* f8 = reinterpret_cast<const __nv_bfloat16*>(&cf);
const __nv_bfloat16* a8 = reinterpret_cast<const __nv_bfloat16*>(&ca);
float sq = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 is = bp_cq[(4 + h) * 1024 + tid];
const float isv[4] = {is.x, is.y, is.z, is.w};
#pragma unroll
for (int q = 0; q < 4; q++) { const float bi = __bfloat162float(f8[4 * h + q]) * isv[q]; sq += bi * bi; }
}
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if (lane == 0) red[0][warp] = sq;
__syncthreads();
float t = red[0][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invb = rsqrtf(t * (1.f / 8192.f) + eps_post);
float st[8], ss = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 a1v = bp_cq[(0 + h) * 1024 + tid], b1v = bp_cq[(2 + h) * 1024 + tid], isc = bp_cq[(4 + h) * 1024 + tid];
const float4 a2v = bp_cq[(6 + h) * 1024 + tid], b2v = bp_cq[(8 + h) * 1024 + tid];
const float4 s0h = h ? s0b : s0a;
const float s0v[4] = {s0h.x, s0h.y, s0h.z, s0h.w};
const float al1[4] = {a1v.x, a1v.y, a1v.z, a1v.w}, be1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
const float al2[4] = {a2v.x, a2v.y, a2v.z, a2v.w}, be2[4] = {b2v.x, b2v.y, b2v.z, b2v.w}, is4[4] = {isc.x, isc.y, isc.z, isc.w};
#pragma unroll
for (int q = 0; q < 4; q++) {
const int i = 4 * h + q;
const float sv = al1[q] * s0v[q] + be1[q] * (__bfloat162float(a8[i]) * cib);
const float bi = __bfloat162float(f8[i]) * is4[q];
st[i] = al2[q] * sv + be2[q] * (bi * invb);
ss += st[i] * st[i];
}
}
float* so = s_out + (size_t)r * 8192 + c;
*reinterpret_cast<float4*>(so) = make_float4(st[0], st[1], st[2], st[3]);
*reinterpret_cast<float4*>(so + 4) = make_float4(st[4], st[5], st[6], st[7]);
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
if (lane == 0) red[1][warp] = ss;
__syncthreads();
t = red[1][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invs = rsqrtf(t * (1.f / 8192.f) + eps);
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 nw4 = bp_cq[(10 + h) * 1024 + tid];
const float nw[4] = {nw4.x, nw4.y, nw4.z, nw4.w};
#pragma unroll
for (int q = 0; q < 4; q++) { const float y = st[4 * h + q] * invs * nw[q]; o8[4 * h + q] = __float2bfloat16(y); }
}
*reinterpret_cast<uint4*>(y_out + (size_t)r * 8192 + c) = o;
if (rn < T) { cf = nf; ca = na; cib = nib; cs0a = ns0a; cs0b = ns0b; }
}
}

__global__ void __launch_bounds__(1024, 1) bnd2p_h(const float* __restrict__ stream0, const __nv_bfloat16* __restrict__ a1,
const float* __restrict__ invb1, const float* __restrict__ alpha1, const float* __restrict__ beta1,
const __nv_bfloat16* __restrict__ br, const __nv_bfloat16* __restrict__ in_w, const float* __restrict__ alpha,
const float* __restrict__ beta, const __nv_bfloat16* __restrict__ next_ww, float* __restrict__ s_out, __nv_bfloat16* __restrict__ y_out,
float eps_post, float eps, int T) {
extern __shared__ __align__(16) float4 bp_cq[];
__shared__ float red[2][32];
const int tid = threadIdx.x, c = tid * 8, lane = tid & 31, warp = tid >> 5;
{
const float* src[4] = {alpha1, beta1, alpha, beta};
#pragma unroll
for (int v = 0; v < 4; v++) {
bp_cq[(2 * v) * 1024 + tid] = __ldg(reinterpret_cast<const float4*>(src[v] + c));
bp_cq[(2 * v + 1) * 1024 + tid] = __ldg(reinterpret_cast<const float4*>(src[v] + c + 4));
}
reinterpret_cast<uint4*>(bp_cq + 8 * 1024)[tid] = __ldg(reinterpret_cast<const uint4*>(in_w + c));
reinterpret_cast<uint4*>(bp_cq + 8 * 1024)[1024 + tid] = __ldg(reinterpret_cast<const uint4*>(next_ww + c));
}
int r = blockIdx.x;
if (r >= T) return;
uint4 cf = __ldg(reinterpret_cast<const uint4*>(br + (size_t)r * 8192 + c));
uint4 ca = __ldg(reinterpret_cast<const uint4*>(a1 + (size_t)r * 8192 + c));
float cib = __ldg(invb1 + r);
float4 cs0a = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)r * 8192 + c));
float4 cs0b = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)r * 8192 + c + 4));
for (; r < T; r += gridDim.x) {
const int rn = r + gridDim.x;
{ const int rp = r + 2 * gridDim.x;
if (tid == 0 && rp < T) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(stream0 + (size_t)rp * 8192), "r"(32768) : "memory"); }
const float4 s0a = cs0a, s0b = cs0b;
uint4 nf, na; float nib; float4 ns0a, ns0b;
if (rn < T) {
nf = __ldg(reinterpret_cast<const uint4*>(br + (size_t)rn * 8192 + c));
na = __ldg(reinterpret_cast<const uint4*>(a1 + (size_t)rn * 8192 + c));
nib = __ldg(invb1 + rn);
ns0a = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)rn * 8192 + c));
ns0b = __ldg(reinterpret_cast<const float4*>(stream0 + (size_t)rn * 8192 + c + 4));
}
const __nv_bfloat16* f8 = reinterpret_cast<const __nv_bfloat16*>(&cf);
const __nv_bfloat16* a8 = reinterpret_cast<const __nv_bfloat16*>(&ca);
float sq = 0.f;
const uint4 iw1 = reinterpret_cast<const uint4*>(bp_cq + 8 * 1024)[tid];
const __nv_bfloat16* iw1b = reinterpret_cast<const __nv_bfloat16*>(&iw1);
#pragma unroll
for (int h = 0; h < 2; h++) {
const float isv[4] = {1.f + __bfloat162float(iw1b[4 * h]), 1.f + __bfloat162float(iw1b[4 * h + 1]),
1.f + __bfloat162float(iw1b[4 * h + 2]), 1.f + __bfloat162float(iw1b[4 * h + 3])};
#pragma unroll
for (int q = 0; q < 4; q++) { const float bi = __bfloat162float(f8[4 * h + q]) * isv[q]; sq += bi * bi; }
}
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if (lane == 0) red[0][warp] = sq;
__syncthreads();
float t = red[0][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invb = rsqrtf(t * (1.f / 8192.f) + eps_post);
float st[8], ss = 0.f;
const uint4 iw2 = reinterpret_cast<const uint4*>(bp_cq + 8 * 1024)[tid];
const __nv_bfloat16* iw2b = reinterpret_cast<const __nv_bfloat16*>(&iw2);
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 a1v = bp_cq[(0 + h) * 1024 + tid], b1v = bp_cq[(2 + h) * 1024 + tid];
const float4 isc = make_float4(1.f + __bfloat162float(iw2b[4 * h]), 1.f + __bfloat162float(iw2b[4 * h + 1]),
1.f + __bfloat162float(iw2b[4 * h + 2]), 1.f + __bfloat162float(iw2b[4 * h + 3]));
const float4 a2v = bp_cq[(4 + h) * 1024 + tid], b2v = bp_cq[(6 + h) * 1024 + tid];
const float4 s0h = h ? s0b : s0a;
const float s0v[4] = {s0h.x, s0h.y, s0h.z, s0h.w};
const float al1[4] = {a1v.x, a1v.y, a1v.z, a1v.w}, be1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
const float al2[4] = {a2v.x, a2v.y, a2v.z, a2v.w}, be2[4] = {b2v.x, b2v.y, b2v.z, b2v.w}, is4[4] = {isc.x, isc.y, isc.z, isc.w};
#pragma unroll
for (int q = 0; q < 4; q++) {
const int i = 4 * h + q;
const float sv = al1[q] * s0v[q] + be1[q] * (__bfloat162float(a8[i]) * cib);
const float bi = __bfloat162float(f8[i]) * is4[q];
st[i] = al2[q] * sv + be2[q] * (bi * invb);
ss += st[i] * st[i];
}
}
float* so = s_out + (size_t)r * 8192 + c;
*reinterpret_cast<float4*>(so) = make_float4(st[0], st[1], st[2], st[3]);
*reinterpret_cast<float4*>(so + 4) = make_float4(st[4], st[5], st[6], st[7]);
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
if (lane == 0) red[1][warp] = ss;
__syncthreads();
t = red[1][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invs = rsqrtf(t * (1.f / 8192.f) + eps);
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
const uint4 nwq = reinterpret_cast<const uint4*>(bp_cq + 8 * 1024)[1024 + tid];
const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nwq);
#pragma unroll
for (int h = 0; h < 2; h++) {
const float nw[4] = {1.f + __bfloat162float(nwb[4 * h]), 1.f + __bfloat162float(nwb[4 * h + 1]),
1.f + __bfloat162float(nwb[4 * h + 2]), 1.f + __bfloat162float(nwb[4 * h + 3])};
#pragma unroll
for (int q = 0; q < 4; q++) { const float y = st[4 * h + q] * invs * nw[q]; o8[4 * h + q] = __float2bfloat16(y); }
}
*reinterpret_cast<uint4*>(y_out + (size_t)r * 8192 + c) = o;
if (rn < T) { cf = nf; ca = na; cib = nib; cs0a = ns0a; cs0b = ns0b; }
}
}
static int bp_nsm() {
static int nsm = 0;
if (!nsm) {
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
cudaFuncSetAttribute(bnd1p, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 49152);
cudaFuncSetAttribute(bnd2p, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 8192 * 4);
cudaFuncSetAttribute(bnd2p_h, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 8192 * 4 + 2 * 8192 * 2);
}
return nsm;
}
std::vector<torch::Tensor> boundary1p(torch::Tensor stream, torch::Tensor br, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w,
double eps_post, double eps) {
const int T = stream.size(0);
TORCH_CHECK(stream.size(1) == 8192 && br.size(1) == 8192 && br.size(0) == T && stream.is_contiguous() && br.is_contiguous(), "boundary1p");
auto y = torch::empty({T, 8192}, br.options());
auto invb = torch::empty({T}, stream.options());
const int nsm = bp_nsm(), G = T < nsm ? T : nsm;
bnd1p<<<G, 1024, 2 * 49152, at::cuda::getCurrentCUDAStream()>>>(stream.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()), alpha.data_ptr<float>(), beta.data_ptr<float>(), next_w.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), invb.data_ptr<float>(), (float)eps_post, (float)eps, T);
return {y, invb};
}
std::vector<torch::Tensor> boundary2p(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1,
torch::Tensor br, torch::Tensor in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w,
double eps_post, double eps) {
const int T = stream0.size(0);
TORCH_CHECK(stream0.size(1) == 8192 && a1.size(1) == 8192 && br.size(1) == 8192 && a1.size(0) == T && br.size(0) == T
&& invb1.numel() == T && stream0.is_contiguous() && a1.is_contiguous() && br.is_contiguous(), "boundary2p");
auto s_out = torch::empty_like(stream0);
auto y = torch::empty({T, 8192}, br.options());
const int nsm = bp_nsm(), G = T < nsm ? T : nsm;
bnd2p<<<G, 1024, 6 * 8192 * 4, at::cuda::getCurrentCUDAStream()>>>(stream0.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(a1.data_ptr()), invb1.data_ptr<float>(), alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()), in_scale.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
next_w.data_ptr<float>(), s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (float)eps_post, (float)eps, T);
return {y, s_out};
}
std::vector<torch::Tensor> boundary2ph(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1,
torch::Tensor br, torch::Tensor in_w, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_ww,
double eps_post, double eps) {
const int T = stream0.size(0);
TORCH_CHECK(stream0.size(1) == 8192 && a1.size(1) == 8192 && br.size(1) == 8192 && a1.size(0) == T && br.size(0) == T
&& invb1.numel() == T && stream0.is_contiguous() && a1.is_contiguous() && br.is_contiguous()
&& in_w.scalar_type() == at::kBFloat16 && next_ww.scalar_type() == at::kBFloat16 && in_w.numel() == 8192 && next_ww.numel() == 8192
&& in_w.is_contiguous() && next_ww.is_contiguous(), "boundary2ph");
auto s_out = torch::empty_like(stream0);
auto y = torch::empty({T, 8192}, br.options());
const int nsm = bp_nsm(), G = T < nsm ? T : nsm;
bnd2p_h<<<G, 1024, 4 * 8192 * 4 + 2 * 8192 * 2, at::cuda::getCurrentCUDAStream()>>>(stream0.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(a1.data_ptr()), invb1.data_ptr<float>(), alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(in_w.data_ptr()), alpha.data_ptr<float>(),
beta.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(next_ww.data_ptr()), s_out.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (float)eps_post, (float)eps, T);
return {y, s_out};
}




__device__ __forceinline__ void y2_issue_row(uint8_t* slot, uint64_t* bar, const __nv_bfloat16* f_row, const __nv_bfloat16* a_row, const float* s_row) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bp_smem_u32(bar)), "r"(65536) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(slot)), "l"(f_row), "r"(16384), "r"(bp_smem_u32(bar)) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(slot + 16384)), "l"(a_row), "r"(16384), "r"(bp_smem_u32(bar)) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(bp_smem_u32(slot + 32768)), "l"(s_row), "r"(32768), "r"(bp_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ float4 bt_f4(const uint4 u, int h) {
const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u) + 4 * h;
return make_float4(1.f + __bfloat162float(b[0]), 1.f + __bfloat162float(b[1]), 1.f + __bfloat162float(b[2]), 1.f + __bfloat162float(b[3]));
}
template <int GLC, int BT = 0> __global__ void __launch_bounds__(1024, 1) bnd2y(const float* __restrict__ stream0, const __nv_bfloat16* __restrict__ a1,
const float* __restrict__ invb1, const float* __restrict__ alpha1, const float* __restrict__ beta1,
const __nv_bfloat16* __restrict__ br, const float* __restrict__ in_scale, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ next_w, float* __restrict__ s_out, __nv_bfloat16* __restrict__ y_out,
float eps_post, float eps, int T) {
constexpr int DEPTH = 2, ROWB = 16384 + 16384 + 32768;
extern __shared__ __align__(128) uint8_t y2s[];
__shared__ __align__(8) uint64_t fullb[DEPTH];
__shared__ float red[2][32];
const int tid = threadIdx.x, c = tid * 8, lane = tid & 31, warp = tid >> 5;
const int G = gridDim.x;
const int nrows = (int)blockIdx.x < T ? (T - 1 - (int)blockIdx.x) / G + 1 : 0;
float4* isq = reinterpret_cast<float4*>(y2s + DEPTH * ROWB);
float4* nwq = isq + 2048;
uint4* isb = reinterpret_cast<uint4*>(isq);
uint4* nwb = isb + 1024;
float* ibs = BT ? reinterpret_cast<float*>(nwb + 1024) : reinterpret_cast<float*>(nwq + 2048);
if (tid == 0) {
for (int d = 0; d < DEPTH; d++) asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bp_smem_u32(fullb + d)), "r"(1));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (tid == 0)
for (int d = 0; d < DEPTH && d < nrows; d++) {
const int rj = (int)blockIdx.x + d * G;
if (GLC) { glc_expect(fullb + d, 65536); glc_copy(y2s + d * ROWB + 16384, a1 + (size_t)rj * 8192, 16384, fullb + d);
glc_copy(y2s + d * ROWB + 32768, stream0 + (size_t)rj * 8192, 32768, fullb + d); }
else y2_issue_row(y2s + d * ROWB, fullb + d, br + (size_t)rj * 8192, a1 + (size_t)rj * 8192, stream0 + (size_t)rj * 8192);
}
if (BT) {
isb[tid] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(in_scale) + c));
nwb[tid] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(next_w) + c));
} else {
isq[tid] = __ldg(reinterpret_cast<const float4*>(in_scale + c));
isq[1024 + tid] = __ldg(reinterpret_cast<const float4*>(in_scale + c + 4));
nwq[tid] = __ldg(reinterpret_cast<const float4*>(next_w + c));
nwq[1024 + tid] = __ldg(reinterpret_cast<const float4*>(next_w + c + 4));
}
for (int j = tid; j < nrows; j += 1024) ibs[j] = __ldg(invb1 + (int)blockIdx.x + j * G);
float al1[8], be1[8], al2[8], be2[8];
{
const float4 p0 = glc_ld4<GLC>(alpha1 + c), p1 = glc_ld4<GLC>(alpha1 + c + 4);
const float4 q0 = glc_ld4<GLC>(beta1 + c), q1 = glc_ld4<GLC>(beta1 + c + 4);
const float4 u0 = glc_ld4<GLC>(alpha + c), u1 = glc_ld4<GLC>(alpha + c + 4);
const float4 w0 = glc_ld4<GLC>(beta + c), w1 = glc_ld4<GLC>(beta + c + 4);
al1[0] = p0.x; al1[1] = p0.y; al1[2] = p0.z; al1[3] = p0.w; al1[4] = p1.x; al1[5] = p1.y; al1[6] = p1.z; al1[7] = p1.w;
be1[0] = q0.x; be1[1] = q0.y; be1[2] = q0.z; be1[3] = q0.w; be1[4] = q1.x; be1[5] = q1.y; be1[6] = q1.z; be1[7] = q1.w;
al2[0] = u0.x; al2[1] = u0.y; al2[2] = u0.z; al2[3] = u0.w; al2[4] = u1.x; al2[5] = u1.y; al2[6] = u1.z; al2[7] = u1.w;
be2[0] = w0.x; be2[1] = w0.y; be2[2] = w0.z; be2[3] = w0.w; be2[4] = w1.x; be2[5] = w1.y; be2[6] = w1.z; be2[7] = w1.w;
}
__syncthreads();
if (GLC) {
glc_wait();
if (tid == 0)
for (int d = 0; d < DEPTH && d < nrows; d++) glc_copy(y2s + d * ROWB, br + (size_t)((int)blockIdx.x + d * G) * 8192, 16384, fullb + d);
}
for (int i = 0; i < nrows; i++) {
const int r = (int)blockIdx.x + i * G, sl = i % DEPTH;
bp_mbar_wait(fullb + sl, (uint32_t)((i / DEPTH) & 1));
const uint8_t* slot = y2s + sl * ROWB;
const uint4 fv = *reinterpret_cast<const uint4*>(slot + c * 2);
const __nv_bfloat16* f8 = reinterpret_cast<const __nv_bfloat16*>(&fv);
float sq = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 is = BT ? bt_f4(isb[tid], h) : isq[h * 1024 + tid];
const float isv[4] = {is.x, is.y, is.z, is.w};
#pragma unroll
for (int q = 0; q < 4; q++) { const float bi = __bfloat162float(f8[4 * h + q]) * isv[q]; sq += bi * bi; }
}
#pragma unroll
for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
if (lane == 0) red[0][warp] = sq;
__syncthreads();
float t = red[0][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invb = rsqrtf(t * (1.f / 8192.f) + eps_post);
const float cib = ibs[i];
const uint4 av = *reinterpret_cast<const uint4*>(slot + 16384 + c * 2);
const __nv_bfloat16* a8 = reinterpret_cast<const __nv_bfloat16*>(&av);
float st[8], ss = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 is = BT ? bt_f4(isb[tid], h) : isq[h * 1024 + tid];
const float4 s0h = *reinterpret_cast<const float4*>(slot + 32768 + c * 4 + 16 * h);
const float s0v[4] = {s0h.x, s0h.y, s0h.z, s0h.w}, is4[4] = {is.x, is.y, is.z, is.w};
#pragma unroll
for (int q = 0; q < 4; q++) {
const int k = 4 * h + q;
const float sv = al1[k] * s0v[q] + be1[k] * (__bfloat162float(a8[k]) * cib);
const float bi = __bfloat162float(f8[k]) * is4[q];
st[k] = al2[k] * sv + be2[k] * (bi * invb);
ss += st[k] * st[k];
}
}
float* so = s_out + (size_t)r * 8192 + c;
*reinterpret_cast<float4*>(so) = make_float4(st[0], st[1], st[2], st[3]);
*reinterpret_cast<float4*>(so + 4) = make_float4(st[4], st[5], st[6], st[7]);
#pragma unroll
for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
if (lane == 0) red[1][warp] = ss;
__syncthreads();
if (tid == 0 && i + DEPTH < nrows) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
const int rj = (int)blockIdx.x + (i + DEPTH) * G;
y2_issue_row(y2s + sl * ROWB, fullb + sl, br + (size_t)rj * 8192, a1 + (size_t)rj * 8192, stream0 + (size_t)rj * 8192);
}
t = red[1][lane];
#pragma unroll
for (int m = 16; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
const float invs = rsqrtf(t * (1.f / 8192.f) + eps);
uint4 o;
__nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int h = 0; h < 2; h++) {
const float4 nw4 = BT ? bt_f4(nwb[tid], h) : nwq[h * 1024 + tid];
const float nw[4] = {nw4.x, nw4.y, nw4.z, nw4.w};
#pragma unroll
for (int q = 0; q < 4; q++) { const float y = st[4 * h + q] * invs * nw[q]; o8[4 * h + q] = __float2bfloat16(y); }
}
*reinterpret_cast<uint4*>(y_out + (size_t)r * 8192 + c) = o;
}
}
std::vector<torch::Tensor> boundary2y(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1,
torch::Tensor br, torch::Tensor in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w,
double eps_post, double eps) {
const int T = stream0.size(0);
TORCH_CHECK(stream0.size(1) == 8192 && a1.size(1) == 8192 && br.size(1) == 8192 && a1.size(0) == T && br.size(0) == T
&& invb1.numel() == T && stream0.is_contiguous() && a1.is_contiguous() && br.is_contiguous(), "boundary2y");
auto s_out = torch::empty_like(stream0);
auto y = torch::empty({T, 8192}, br.options());
const int nsm = bp_nsm(), G = T < nsm ? T : nsm;
TORCH_CHECK((T - 1) / G + 1 <= 1024, "boundary2y: rows per CTA");
constexpr int SMEM = 2 * 65536 + 2 * 2048 * 16 + 4096;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(bnd2y<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(bnd2y<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(bnd2y<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(bnd2y<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
const bool bt = in_scale.scalar_type() == at::kBFloat16;
TORCH_CHECK(bt == (next_w.scalar_type() == at::kBFloat16) && (!bt || (in_scale.numel() == 8192 && next_w.numel() == 8192 && in_scale.is_contiguous() && next_w.is_contiguous())), "boundary2y tables");
const bool glc = glc_t2y(T);
if (glc) glc_edge(at::cuda::getCurrentCUDAStream());
auto kf = bt ? (glc ? bnd2y<1, 1> : bnd2y<0, 1>) : (glc ? bnd2y<1> : bnd2y<0>);
kf<<<G, 1024, SMEM, at::cuda::getCurrentCUDAStream()>>>(stream0.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(a1.data_ptr()), invb1.data_ptr<float>(), alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()), reinterpret_cast<const float*>(in_scale.data_ptr()), alpha.data_ptr<float>(), beta.data_ptr<float>(),
reinterpret_cast<const float*>(next_w.data_ptr()), s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (float)eps_post, (float)eps, T);
return {y, s_out};
}
"""
_L = _bg_load(name="pfc_glue_glc3_ba279c6c", cpp_sources="std::vector<torch::Tensor> boundary2y(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor br, torch::Tensor in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, double eps_post, double eps);\n"
                     "torch::Tensor rmsnorm4096(torch::Tensor x, torch::Tensor w, double eps);\n"
                     "std::vector<torch::Tensor> boundary(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps);\n"
                     "std::vector<torch::Tensor> boundary1p(torch::Tensor stream, torch::Tensor br, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, double eps_post, double eps);\n"
                     "std::vector<torch::Tensor> boundary2p(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor br, torch::Tensor in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, double eps_post, double eps);\n"
                     "std::vector<torch::Tensor> boundary2ph(torch::Tensor stream0, torch::Tensor a1, torch::Tensor invb1, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor br, torch::Tensor in_w, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_ww, double eps_post, double eps);",
         cuda_sources=_L_SRC, functions=["rmsnorm4096", "boundary", "boundary1p", "boundary2p", "boundary2ph", "boundary2y"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
BP_MIN = 1025
PFA_T1B = 1
PFA_T1B_MIN = 640


import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config



HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
N_SWITCH = 4097
PF_SWITCH = 1025
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096

ROUTER_FP32_MAX_TOKENS = 8

SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8

BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _proj(x, layer, st):
    m, k = x.shape
    lo = PLT_run(x, (layer, m), st[layer].shape[0], st.get("plt_pins", {})) if layer != "router" else None
    if lo is not None:
        return lo
    lt = st.get("lt_sel", {}).get((layer, m))
    if lt is not None:
        y = torch.empty((m, st[layer].shape[0]), dtype=torch.bfloat16, device=x.device)
        LT2_ext.lt_run(lt[0], lt[1], x.contiguous(), st[layer], y, st["lt_ws"][:0] if lt[2] else st["lt_ws"])
        return y
    n = st[layer].shape[0]
    if layer == "unpooler" and m <= SLICED_UNPOOL_MAX_TOKENS:
        n = UNPOOL_SLICE
    return P_kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, st)


def _coef(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def prepare(weights):
    device = weights["qkv_gate"].device
    FXS_prepare(device)
    CNGS_prepare(device)
    CNGN_prepare(device)
    STL_prepare(device)
    KVS_prepare(device)
    A__ext.lean_prepare(float(ROPE_THETA))   # prefill-OT LEAN: pre2's RoPE inverse frequencies, built once (untimed)
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)

    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "bank": _marlin_bank(weights),
        "proj": P_prepare({n: weights[n] for n in ("qkv_gate", "o", "pooler", "unpooler", "router")}),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_hilo_t": torch.cat([hi.t(), lo.t()], dim=1).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "res1": _coef(weights["attn_residual_gate"]),
        "res2": _coef(weights["ffn_residual_gate"]),
        "pre_ffn_w": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "post_ffn_w": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "next_attn_w": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),

        "post_ffn_wb": (weights["post_ffn_norm"].detach().clone().contiguous() if weights["post_ffn_norm"].dtype == torch.bfloat16
                        and weights["post_ffn_norm"].numel() == 8192 else None),
        "next_attn_wb": (weights["next_pre_attn_norm"].detach().clone().contiguous() if weights["next_pre_attn_norm"].dtype == torch.bfloat16
                         and weights["next_pre_attn_norm"].numel() == 8192 else None),
        "pre_expert_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),

        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "moe": M_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                          "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                          "post_norm_w": weights["post_expert_norm"]}),
        "moe_n": N_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                            "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                            "post_norm_w": weights["post_expert_norm"]}),
        "moe_pf": pf_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                              "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                              "post_norm_w": weights["post_expert_norm"],
                              "pre_norm_w": weights["pre_expert_norm"]}),
        "moe_s": S_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                            "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                            "post_norm_w": weights["post_expert_norm"]}),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    state["proj"]["lt_sel"], state["proj"]["lt_ws"] = LT2_select(state["dense"])
    p2 = dict(state["proj"])
    p2["ws"] = torch.zeros_like(p2["ws"]); p2["cnt"] = torch.zeros_like(p2["cnt"])
    state["proj_side"] = p2
    PLT_prepare({"qkv_gate": state["proj"]["qkv_gate"], "o": state["proj"]["o"], "pooler": state["proj"]["pooler"],
                 "unpooler": state["proj"]["unpooler"], "router": state["router_hilo_t"].t().contiguous()}, state)
    state["proj"]["plt_pins"] = state["plt_pins"]
    RKB_prepare(state)
    RTA_prepare(state)
    del freqs
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)






RKB__SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void rkb_sum_k(const float4* __restrict__ p, float4* __restrict__ out, int S, int T, int NE4) {
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= T * NE4) return;
const int t = i / NE4, e = i - t * NE4;
const long long ss = (long long)T * 2 * NE4;
const float4* q = p + (long long)t * 2 * NE4 + e;
float4 h = q[0], l = q[NE4];
for (int s = 1; s < S; ++s) {
const float4 a = q[s * ss], c = q[s * ss + NE4];
h.x += a.x; h.y += a.y; h.z += a.z; h.w += a.w;
l.x += c.x; l.y += c.y; l.z += c.z; l.w += c.w;
}
out[i] = make_float4(h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w);
}
torch::Tensor rkb_sum(torch::Tensor p) {
TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.dim() == 3 && p.scalar_type() == torch::kFloat32 && p.size(2) % 8 == 0,
"rkb_sum: contiguous FP32 [S, T, 2 NE]");
const int S = p.size(0), T = p.size(1), NE4 = p.size(2) / 8;
auto out = torch::empty({T, NE4 * 4}, p.options());
const int n = T * NE4;
if (n > 0)
rkb_sum_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const float4*>(p.data_ptr()),
reinterpret_cast<float4*>(out.data_ptr()), S, T, NE4);
return out;
}
"""
RKB__ext = _bg_load(name="pfc_rkb_v1", cpp_sources="torch::Tensor rkb_sum(torch::Tensor p);\n", cuda_sources=RKB__SRC,
                    functions=["rkb_sum"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
RKB_ON = True


def RKB_router(x, state, s):
    """The router GEMM's FP32 partials over s K slices of x and [hi | lo]: [s, T, 512], one strided-batched GEMM, no reduce."""
    T, K = x.shape
    w = state["router_hilo_t"]
    return torch.bmm(x.view(T, s, K // s).transpose(0, 1), w.view(s, K // s, w.shape[1]), out_dtype=torch.float32)


def RKB_prepare(state):
    """state['rkb'][T] = s for each restored split-K router pin (s > 1) whose RKB result is bitwise the pinned path's on a test input."""
    on = {}
    try:
        w = state["router_hilo_t"]
        g = torch.Generator(device=w.device).manual_seed(20261030)
        for (layer, m), (layout, epi, cfg) in PLT_PINS.items():
            s = int(cfg[2])
            if layer != "router" or s <= 1 or w.shape[0] % s or (layer, m) not in state.get("plt_pins", {}):
                continue
            x = torch.randn((m, w.shape[0]), generator=g, device=w.device).to(torch.bfloat16)
            a = PLT_router(x, state)
            b = RKB__ext.rkb_sum(RKB_router(x, state, s))
            if torch.equal(a[:, :N_EXPERTS] + a[:, N_EXPERTS:], b):
                on[m] = s
    except Exception:
        on = {}
    state["rkb"] = on



RTA__SRC = r"""


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
namespace rta {
constexpr float kNegInf = -__builtin_huge_valf();
constexpr float kLog2e = 1.4426950408889634f;
__device__ __forceinline__ float ex2_approx(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float div_full(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float triton_sigmoid(float x) { return div_full(1.0f, ex2_approx((0.0f - x) * kLog2e) + 1.0f); }
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
for (unsigned m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
return v;
}
template <int kWPB, bool RR>
__global__ void rta_kernel(const float* __restrict__ lg, const float* __restrict__ bias, float* __restrict__ topk_weights,
int32_t* __restrict__ topk_ids, int num_tokens, float mult, float route_scale, float eps,
const int* __restrict__ lstart, int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt) {
constexpr int kEPL = 8, kTopK = 8, kVecs = 2, kGroupExperts = 128, kE = 256;
const int lane = threadIdx.x % 32;
const int token = blockIdx.x * kWPB + (int)(threadIdx.x / 32);
__shared__ int s_cnt[32], s_base[32];
if (RR && threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
int out_id = 0;
if (token < num_tokens) {
const float* __restrict__ hi = lg + (int64_t)token * (2 * kE);
const float* __restrict__ lo = hi + kE;
float score[kEPL];
int expert[kEPL];
#pragma unroll
for (int v = 0; v < kVecs; ++v) {
const int base = v * kGroupExperts + lane * 4;
const float4 a = *reinterpret_cast<const float4*>(hi + base);
const float4 b = *reinterpret_cast<const float4*>(lo + base);
score[v * 4 + 0] = a.x + b.x;
score[v * 4 + 1] = a.y + b.y;
score[v * 4 + 2] = a.z + b.z;
score[v * 4 + 3] = a.w + b.w;
#pragma unroll
for (int j = 0; j < 4; ++j) expert[v * 4 + j] = base + j;
}
#pragma unroll
for (int s = 0; s < kEPL; ++s) score[s] *= mult;
#pragma unroll
for (int s = 0; s < kEPL; ++s) score[s] = triton_sigmoid(score[s]);
float biased[kEPL];
#pragma unroll
for (int v = 0; v < kVecs; ++v) {
const int base = v * kGroupExperts + lane * 4;
const float4 b = *reinterpret_cast<const float4*>(bias + base);
biased[v * 4 + 0] = b.x;
biased[v * 4 + 1] = b.y;
biased[v * 4 + 2] = b.z;
biased[v * 4 + 3] = b.w;
}
float key[kEPL];
#pragma unroll
for (int s = 0; s < kEPL; ++s) key[s] = biased[s] + score[s];

#pragma unroll
for (int r = 0; r < kEPL; ++r) {
#pragma unroll
for (int i = r % 2; i + 1 < kEPL; i += 2) {
const bool swap = key[i + 1] > key[i];
const float k0 = swap ? key[i + 1] : key[i];
const float k1 = swap ? key[i] : key[i + 1];
const int e0 = swap ? expert[i + 1] : expert[i];
const int e1 = swap ? expert[i] : expert[i + 1];
const float s0 = swap ? score[i + 1] : score[i];
const float s1 = swap ? score[i] : score[i + 1];
key[i] = k0;
key[i + 1] = k1;
expert[i] = e0;
expert[i + 1] = e1;
score[i] = s0;
score[i + 1] = s1;
}
}
float score_sum = 0.0f;
float out_score = 0.0f;
#pragma unroll
for (int k = 0; k < kTopK; ++k) {
const float round_max = warp_max(key[0]);
const bool is_head = key[0] == round_max;
unsigned owners = 0;
#pragma unroll
for (int g = kVecs - 1; g >= 0; --g) {
const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / kGroupExperts == g);
owners = (m != 0u) ? m : owners;
}
const int owner = __ffs(owners) - 1;
const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
const float selected = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < kEPL; ++s)
if (s + k <= kTopK - 2) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
if (kEPL - 1 + k <= kTopK - 2) key[kEPL - 1] = pop ? kNegInf : key[kEPL - 1];
score_sum += selected;
if (lane == k) {
out_id = winner;
out_score = selected;
}
}
score_sum += eps;
const float inv_sum_scaled = div_full(route_scale, score_sum);
if (lane < kTopK) {
topk_ids[token * kTopK + lane] = out_id;
topk_weights[token * kTopK + lane] = out_score * inv_sum_scaled;
}
}
if constexpr (RR) {
__syncthreads();
int loc = 0, lpos = 0;
bool local = false;
if (token < num_tokens && lane < 8) {
loc = (out_id - *lstart + 256) % 256;
local = loc < 32;
if (local) lpos = atomicAdd(&s_cnt[loc], 1);
}
__syncthreads();
if (threadIdx.x < 32) {
const int c = s_cnt[threadIdx.x];
s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
}
__syncthreads();
if (token < num_tokens && lane < 8) {
lid[token * 8 + lane] = local ? loc : -1;
pos[token * 8 + lane] = local ? s_base[loc] + lpos : 0;
}
}
}
}

void rta_route(torch::Tensor lg, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double route_scale, double eps,
torch::Tensor lstart, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt) {

const int T = (int)lg.size(0);
auto s = at::cuda::getCurrentCUDAStream();
const bool rr = lid.numel() > 0;
const int* ls = rr ? lstart.data_ptr<int>() : nullptr;
int* li = rr ? lid.data_ptr<int>() : nullptr;
int* po = rr ? pos.data_ptr<int>() : nullptr;
int* cn = rr ? cnt.data_ptr<int>() : nullptr;
#define RTA_L(W, R) rta::rta_kernel<W, R><<<(T + W - 1) / W, 32 * W, 0, s>>>(lg.data_ptr<float>(), bias.data_ptr<float>(), w.data_ptr<float>(), \
    ids.data_ptr<int32_t>(), T, (float)mult, (float)route_scale, (float)eps, ls, li, po, cn)
if (T <= 2048) { if (rr) RTA_L(1, true); else RTA_L(1, false); }
else { if (rr) RTA_L(4, true); else RTA_L(4, false); }
#undef RTA_L
}
"""
RTA__ext = _bg_load(name="pfot_rtarr_v1", cpp_sources="void rta_route(torch::Tensor lg, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double route_scale, double eps, torch::Tensor lstart, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt);\n",
                    cuda_sources=RTA__SRC, functions=["rta_route"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                    verbose=False)
RTA_ON = True


def RTA_prepare(state):
    """state['rta'] = (bias, mult, route_scale, eps) when RTA_'s ids and weights equal state['routing']'s bitwise on test logits."""
    state["rta"] = None
    if not RTA_ON:
        return
    try:
        r = state["routing"]
        if (getattr(r, "local_expert_mapping", None) is not None or getattr(r, "num_valid_tokens", None) is not None
                or getattr(r, "sol_topk_out", None) is not None or getattr(r, "router_score_normalization", "sigmoid") != "sigmoid"):
            return
        bias = r.expert_bias.float().contiguous()
        if bias.numel() != N_EXPERTS or TOP_K != 8 or N_EXPERTS != 256:
            return
        mult = float(r.router_output_multiplier if r.router_output_multiplier is not None else 1.0)
        rs = float(r.route_scale)
        eps = float(r.router_score_division_eps if r.router_score_division_eps is not None else 0.0)
        g = torch.Generator(device=bias.device).manual_seed(20261031)
        ok = True
        for T, scale in ((3012, 4.0), (16384, 4.0), (2048, 40.0), (1025, 0.5)):
            lg = torch.randn((T, 2 * N_EXPERTS), generator=g, device=bias.device) * scale
            lg[: T // 4, N_EXPERTS + 1: N_EXPERTS + 64] = 0.0
            lg[: T // 4, 1: 64] = lg[: T // 4, :1]
            lg[T // 4: T // 2, :N_EXPERTS] = lg[T // 4: T // 2, :N_EXPERTS].round()
            lg = lg.contiguous()
            wr, ir = r(None, lg[:, :N_EXPERTS] + lg[:, N_EXPERTS:], TOP_K, True)
            w = torch.empty((T, TOP_K), dtype=torch.float32, device=bias.device)
            ids = torch.empty((T, TOP_K), dtype=torch.int32, device=bias.device)
            none = torch.empty((0,), dtype=torch.int32, device=bias.device)
            RTA__ext.rta_route(lg, bias, w, ids, mult, rs, eps, none, none, none, none)
            if T == 3012:
                lsp = torch.full((1,), 32, dtype=torch.int32, device=bias.device)
                zb = torch.zeros((32,), dtype=torch.int32, device=bias.device)
                lid = torch.empty((T, TOP_K), dtype=torch.int32, device=bias.device)
                pos = torch.empty((T, TOP_K), dtype=torch.int32, device=bias.device)
                w2 = torch.empty_like(w)
                i2 = torch.empty_like(ids)
                RTA__ext.rta_route(lg, bias, w2, i2, mult, rs, eps, lsp, lid, pos, zb)
                loc = (ir.long() - 32 + 256) % 256
                lid_ref = torch.where(loc < 32, loc, torch.full_like(loc, -1)).to(torch.int32)
                cnt_ref = torch.bincount(loc[loc < 32], minlength=32).to(torch.int32)
                okr = torch.equal(i2, ir) and torch.equal(w2, wr) and torch.equal(lid, lid_ref) and torch.equal(zb, cnt_ref)
                for e in range(32):
                    pe = pos[lid == e]
                    okr = okr and torch.equal(torch.sort(pe).values, torch.arange(int(cnt_ref[e]), dtype=pe.dtype, device=pe.device))
                ok = ok and okr
            ok = ok and ir.dtype == torch.int32 and wr.dtype == torch.float32 and torch.equal(ids, ir) and torch.equal(w, wr)
        if ok:
            state["rta"] = (bias, mult, rs, eps)
    except Exception:
        state["rta"] = None


RTA_RR_MIN = 8192



def RTA_rr_alloc(T, dev, state):
    """VJM's route buffers (zb = counts | work counter | tile done, zeroed; lid; pos) for the folded route step, made at the start of
    the side stream's work so the zero fill runs beside the pooler; None when RTA is off."""
    if state.get("rta") is None:
        return None
    zb = torch.zeros((VJM_LOCAL_EXPERTS + 1 + VJM__max_tiles(T),), dtype=torch.int32, device=dev)
    return zb, torch.empty((T, VJM_TOP_K), dtype=torch.int32, device=dev), torch.empty((T, VJM_TOP_K), dtype=torch.int32, device=dev)


def RTA_route(lg, state, rr=None, lsp=None):
    """(topk_weights, topk_ids) from the router GEMM's [T, 512] hi | lo output, or None (the file's add + routing). With rr (from
    RTA_rr_alloc) and lsp the kernel also does route_rows' step and VJM__HB['r'] is set as VJM_route_side would set it."""
    p = state.get("rta")
    if p is None or lg.dtype != torch.float32 or not lg.is_contiguous() or lg.dim() != 2 or lg.shape[1] != 2 * N_EXPERTS:
        return None
    w = torch.empty((lg.shape[0], TOP_K), dtype=torch.float32, device=lg.device)
    ids = torch.empty((lg.shape[0], TOP_K), dtype=torch.int32, device=lg.device)
    if rr is not None and lsp is not None and lsp.dtype == torch.int32 and rr[1].shape[0] == lg.shape[0]:
        zb, lid, pos = rr
        RTA__ext.rta_route(lg, p[0], w, ids, p[1], p[2], p[3], lsp.contiguous(), lid, pos, zb[:VJM_LOCAL_EXPERTS])
        VJM__HB["r"] = (zb, lid, pos)
    else:
        none = torch.empty((0,), dtype=torch.int32, device=lg.device)
        RTA__ext.rta_route(lg, p[0], w, ids, p[1], p[2], p[3], none, none, none, none)
    return w, ids


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]


    md = None
    qkv = _proj(data["attn_input"], "qkv_gate", state["proj"])
    attn = A_kernel_fn({"qkv": qkv.view(batch, length, -1), "positions": data["positions"],
                        "cache_loc": data["cache_loc"], "cache_seqlens": data["cache_seqlens"],
                        "cu_seqlens_q": data["cu_seqlens_q"], "scheduler_metadata": md if md is not None else data["scheduler_metadata"],
                        "k_cache": data["k_cache"], "v_cache": data["v_cache"], "k_scale": data["k_scale"],
                        "v_scale": data["v_scale"], "page_table": data["page_table"], "seq_lens": data["seq_lens"],
                        "config": {k2: cfg[k2] for k2 in ("batch", "q_len", "num_q_heads", "num_kv_heads", "head_dim",
                                                          "page_size", "window", "rope_theta", "qk_scale_factor",
                                                          "sm_scale", "kv_scale")}})
    o = attn.reshape(tokens, hq * d)
    attn_output = _proj(o.contiguous(), "o", state["proj"])


    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    bp = (tokens >= (PFA_T1B_MIN if PFA_T1B else BP_MIN) and split_router and attn_output.dtype == torch.bfloat16 and attn_output.shape[-1] == 8192
          and data["stream"].dtype == torch.float32)
    if bp:
        attn_output = attn_output.contiguous()
        r = _L.boundary1p(data["stream"], attn_output, state["res1"][0], state["res1"][1], state["pre_ffn_w"], POST_NORM_EPS, RMS_EPS)
        ffn_input, bp_invb1, stream = r[0], r[1], None
    else:
        r = _L.boundary(data["stream"], attn_output, None, state["res1"][0], state["res1"][1], state["pre_ffn_w"],
                        not split_router, POST_NORM_EPS, RMS_EPS)
        ffn_input, stream = r[0], r[1]
    router_input = None if split_router else r[2]

    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)

    rt_pf = (tokens >= PF_SWITCH and state["moe_pf"]["fast"] and tokens <= state["moe_pf"]["cap_tokens"]
             and data["local_start"].dtype == torch.int32 and ffn_input.dtype == torch.bfloat16)
    rf = split_router and tokens > 32 and not rt_pf
    rg_done = False
    if rf:
        rkb_s = state.get("rkb", {}).get(tokens, 0) if RKB_ON and ffn_input.dtype == torch.bfloat16 and ffn_input.is_contiguous() else 0

        lg = RKB_router(ffn_input, state, rkb_s) if rkb_s else PLT_router(ffn_input, state)
        side_stream.wait_stream(main_stream)
        if not torch.cuda.is_current_stream_capturing():
            lg.record_stream(side_stream)
        expert_input = _proj(ffn_input, "pooler", state["proj"])
        with torch.cuda.stream(side_stream):
            logits = RKB__ext.rkb_sum(lg) if rkb_s else lg[:, :N_EXPERTS] + lg[:, N_EXPERTS:]
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            _use_pf = tokens >= PF_SWITCH and state["moe_pf"]["fast"] and tokens <= state["moe_pf"]["cap_tokens"]
            _use_s = (not _use_pf) and tokens < N_SWITCH and S_SMALL_MAX < tokens <= S_BIG_MAX and state["moe_s"]["fast"]
            _fold = topk_ids.dtype == torch.int32 and data["local_start"].dtype == torch.int32 and expert_input.dtype == torch.bfloat16
            if _fold and _use_s:
                S_route_side(topk_ids, data["local_start"].reshape(-1)[:1], topk_weights, state["moe_s"])
                rg_done = True
        main_stream.wait_stream(side_stream)
    else:
        expert_input = _proj(ffn_input, "pooler", state["proj"])
        with torch.cuda.stream(side_stream):
            rta = rr = None
            if split_router:
                if tokens > 32:
                    rr = RTA_rr_alloc(tokens, ffn_input.device, state) if rt_pf and tokens >= RTA_RR_MIN else None
                    lg = PLT_router(ffn_input, state)
                    rta = RTA_route(lg, state, rr, data["local_start"].reshape(-1)[:1])
                    logits = None if rta is not None else lg[:, :N_EXPERTS] + lg[:, N_EXPERTS:]
                else:
                    logits = _proj(ffn_input, "router", state["proj_side"])
            else:
                logits = F.linear(router_input, state["router"])
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True) if logits is not None else rta
            rt_pf = rt_pf and topk_ids.dtype == torch.int32
            if rt_pf and not (rta is not None and rr is not None and VJM__HB.get("r") is not None and VJM__HB["r"][0] is rr[0]):
                pf_route_side(topk_ids, data["local_start"].reshape(-1)[:1], topk_weights, state["moe_pf"], tokens)
        main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)

    fold = topk_ids.dtype == torch.int32 and data["local_start"].dtype == torch.int32 and expert_input.dtype == torch.bfloat16
    use_pf = fold and tokens >= PF_SWITCH and state["moe_pf"]["fast"] and tokens <= state["moe_pf"]["cap_tokens"]
    use_s = (not use_pf) and tokens < N_SWITCH and S_SMALL_MAX < tokens <= S_BIG_MAX and state["moe_s"]["fast"]
    if fold and (use_pf or use_s):
        lsp = data["local_start"].reshape(-1)[:1]
        if use_pf:
            expert_output = pf_forward_n(expert_input, state["pre_expert_w"], RMS_EPS, topk_ids, lsp, topk_weights, state["moe_pf"], pre=rt_pf)
        else:
            if rg_done:
                expert_output = S_forward_ng(expert_input, state["pre_expert_w"], RMS_EPS, topk_ids.numel(), state["moe_s"])
            else:
                expert_output = S_forward_n(expert_input, state["pre_expert_w"], RMS_EPS, topk_ids, lsp, topk_weights, state["moe_s"])
    else:
        expert_output = None

    local_ids = (topk_ids - data["local_start"]) % N_EXPERTS if expert_output is None else None

    if expert_output is not None:
        pass
    elif (moe_in := {"hidden_states": _L.rmsnorm4096(expert_input.contiguous(), state["pre_expert_w"], RMS_EPS), "topk_ids": local_ids.to(torch.int32),
              "topk_weights": topk_weights.to(torch.float32),
              "config": {"bs": tokens, "d_hidden": D_EXPERT, "d_expert": D_EXPERT, "n_experts": N_EXPERTS,
                         "local_start": 0, "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": "ep8"}}) and use_pf:
        expert_output = pf_forward(moe_in["hidden_states"], moe_in["topk_ids"], moe_in["topk_weights"], state["moe_pf"])
    elif tokens >= N_SWITCH:
        expert_output = M_kernel_fn(moe_in, state["moe"])
    elif S_SMALL_MAX < tokens <= S_BIG_MAX:
        expert_output = S_kernel_fn(moe_in, state["moe_s"])
    else:
        expert_output = N_kernel_fn(moe_in, state["moe_n"])
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        ffn_output = _proj(expert_output, "unpooler", state["proj"])
    else:
        ffn_output = _proj(expert_output, "unpooler", state["proj"])


    if bp and ffn_output.shape[-1] == 8192 and PFA_T1B and tokens < BP_MIN:
        _bt = True and tokens == 753 and state.get("post_ffn_wb") is not None and state.get("next_attn_wb") is not None
        r = _L.boundary2y(data["stream"], attn_output, bp_invb1, state["res1"][0], state["res1"][1], ffn_output.contiguous(),
                          state["post_ffn_wb" if _bt else "post_ffn_w"], state["res2"][0], state["res2"][1],
                          state["next_attn_wb" if _bt else "next_attn_w"], POST_NORM_EPS, RMS_EPS)
    elif bp and ffn_output.shape[-1] == 8192:
        if state.get("post_ffn_wb") is not None and state.get("next_attn_wb") is not None:
            r = _L.boundary2ph(data["stream"], attn_output, bp_invb1, state["res1"][0], state["res1"][1], ffn_output.contiguous(),
                               state["post_ffn_wb"], state["res2"][0], state["res2"][1], state["next_attn_wb"], POST_NORM_EPS, RMS_EPS)
        else:
            r = _L.boundary2p(data["stream"], attn_output, bp_invb1, state["res1"][0], state["res1"][1], ffn_output.contiguous(),
                              state["post_ffn_w"], state["res2"][0], state["res2"][1], state["next_attn_w"], POST_NORM_EPS, RMS_EPS)
    else:
        if bp:
            r1 = _L.boundary(data["stream"], attn_output, None, state["res1"][0], state["res1"][1], state["pre_ffn_w"],
                             False, POST_NORM_EPS, RMS_EPS)
            stream = r1[1]
        r = _L.boundary(stream, ffn_output.contiguous(), state["post_ffn_w"], state["res2"][0], state["res2"][1],
                        state["next_attn_w"], False, POST_NORM_EPS, RMS_EPS)
    next_attn_input, stream = r[0], r[1]
    return next_attn_input, stream, topk_ids
