# ---- tour_S1 (josemiguel, 2026-11-03): rk256v3.py + route-table changes only (no kernel text change): qkv_gate m=16 -> sk2e qkv8t_r144 (tokr 16); router m=128 -> vjh rk, K splits 16.
# okc: problem=muse_bf16_proj
# ---- att_climbB rk (josemiguel, 2026-11-02): re2.py + the router at m = 256 on alygg77's rk split-K kernel (Apache-2.0, RK_SRC restored verbatim
#   from alygg77's public submission; user ruling 2026-11-02 on its order-dependent fp32 adds; its launch counter converted to a self-resetting arrive counter (last arriver resets it), zero at rest). Everything else byte-identical to re2.py.
# ---- att_re2 (josemiguel, 2026-10-31): re1.py (sha d467a96c...) + chenwainuo's rq kernel at NT = m (rs32) on: qkv_gate m=32 -> rq t32s5hzwE KS 7. Every other shape is byte-identical to re1.py; carried counters documented at the rs32 layer.
# ---- att_re (josemiguel, 2026-10-31): c2r.py (posted 1.578) + qkv_gate m=1 and pooler m=1 on att_code11's c11m1 (lossless 11-bit cgemv, exactness proved in prepare); evict_last L2 hint on the m=1 cgemv weight planes of o (12.6 MB) and the unpooler slice (6.3 MB) so they survive the harness flush like the router weights (hint allowed 2026-10-31); evict_last L2 hint on the unpooler m=8 slice weights (v18sso route, 6.3 MB). Every other shape is byte-identical to c2r.py.
# ---- bigm (josemiguel, 2026-10-31): RS128, a swap-AB register-A split-K wgmma kernel for m = 128 on qkv_gate, pooler and unpooler, ported from
# chenwainuo/okc (https://github.com/chenwainuo/okc, muse_bf16_proj/submission.py, "RS128"/rq kernel; Apache License 2.0). The kernel
# source, the lossless 12-bit weight pack (_c12) and the escape-list builders below (string _RQ_SRC) are theirs, verbatim except: the
# variant table is cut to two instances, the extension name is a content hash, and _rqval (the exactness proof) is rewritten.
# Design: CTA = 128 W rows x all 128 tokens x K/KS; two math warpgroups decode the 12-bit pack into wgmma A registers; x is the smem B
# operand; split-K partials (each accumulated in FP32 over its K slice) are added with the hardware BF16 TMA reduce-add
# (cp.reduce.async.bulk.tensor ... .add) into the BF16 output, as in the published kernel (user-approved for this kernel on the bf16 board
# 2026-10-31: the partials are rounded to BF16 once each, KS = 7 / 4 / 2 of them). L2 hints (evict_first W, evict_last x) are used
# in these two instances only (user-approved 2026-10-31). Picks are static per (layer, m): no timing anywhere in prepare().
# USER RULINGS (the user's answers in this session, 2026-10-31, as relayed by the coordinator): ~02:10 UTC, 'Approve both' = for the ported
# 128-token RS128 kernel, cross-call carry-over counters and evict_last on x (with evict_first on W) are allowed; ~02:40 UTC, 'Allow it (bf16 only)' =
# the split-K partials (each accumulated in fp32 over its K slice) may be added with the hardware BF16 TMA reduce-add into the bf16 output;
# ~02:45 UTC, 'Allowed for everything' (all boards). Nothing else in this file is a cross-call state, a hint or a reduced-precision step.
# The 'approved' in the EH static_assert message of the kernel source below is chenwainuo's upstream wording, not a user ruling.
# CARRY-OVER PROTOCOL (the only cross-call state of this file; user-approved 2026-10-31 for this kernel only): each routed layer keeps one
# int32 tensor, plan["carry"] (allocated zeroed in prepare(); read and written only by the rq kernel of that layer). INVARIANT between
# calls: every word is 0. Inside a call, the CTAs of a row block zero their slices of the output, release-increment word [block], poll it
# to KS, reduce-add, and the last poller resets words [block] and [NB + block] to 0 (ordered before the next call by the kernel boundary).
# FAILURE MODE: a call killed mid-way (a context-fatal CUDA error, which forces a new process and a new prepare()) leaves counters dirty
# and a later call in the same context could be wrong or hang (the in-kernel waits are bounded and trap). Outputs, activations and the
# output zeroing are rewritten in every call; nothing derived from inputs or outputs is kept. Everything else is t1.py unchanged.
# ROUTER L2 HINT (att_rt2, josemiguel, 2026-10-31): every router weight load (rt14 small LDG, rt14 wide weight TMA, rgemv m=1) carries an
# L2::cache_hint evict_last policy so the 8.4 MB router weight copies survive the harness's read-only flush between calls (evict_last allowed by the
# user's 2026-10-31 rulings quoted above). No state is carried across calls by this hint; x and the outputs keep the default policy. The router edits are the
# diff t1.py -> att_rt2/c1h.py (sha cf2e8526...) and touch none of the RS128 code.
# ---- top80 (josemiguel, 2026-10-30): o m=128 on a pinned cuBLASLt TN plan (nvjet 128x64 1x2, custom option 3). Static cuBLASLt algorithm configurations in the lt14 table, each
# gated by cublasLtMatmulAlgoCheck and the existing numerical check at prepare (no timing). Everything else as below.
# ---- alyggport (josemiguel, 2026-10-30): this file = vjhG plus, on a static (layer, m) table, routes ported from
# alygg77's public muse_bf16_proj submission, which carries this notice (Apache License 2.0):
#   "Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
#   'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
#   attribution is retained here."  "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
#   licensed under the Apache License 2.0."  "Submitted by alygg77 under the Apache License 2.0 with this notice
#   retained."  Nathen Fernandes routes in that file are derived from https://github.com/NathenFernandes/muse-bf16-proj
#   under the MIT License, reproduced in full here for the cps kernel ported below:
#   MIT License
#  
#   Copyright (c) 2026 Nathen Fernandes
#  
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#  
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#  
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#   Credit: alygg77 (route choices, escape-warp sk2 variant, u32 geometry), vjeux (sk2/cgemv base),
#   NathenFernandes (cps pooler m=16 route, MIT), Matsvei (kernarc 'matvey', see the quoted notice).
#   Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0); distributed on an
#   "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND. Changes by josemiguel (Apache 2.0 section 4(b)):
#   static routes only (no prepare-time timing: alygg's _iv_choose and _autotune are not ported; the d1 qkv pick is
#   fixed from fleet A/Bs); fixed extension names; a correctness-only selftest gates each route in prepare(); not
#   ported: the rk router (cross-call counter), the evict_last qbig/olayer kernels, the cuBLASLt pins and the
#   per-thread context bind. See the 'alyggport' entries in _VJ_ROUTES and the section at the end of this file.
# Candidate vjh (josemiguel): candidate_063 plus team vjeux's public bf16 kernels (github.com/vjeux/okc-2026,
# Apache License 2.0) on a static (layer, m) route table; every other shape runs 063 unchanged. See the
# 'vjh' section at the end of this file for the license notice, the list of changes, and the route table.
# Candidate 063 = 062 with unpooler m=1 on a CUDA BF16 GEMV (fc_ug) instead of Triton (loop r1 fixed_cost, fleet-confirmed
# -4.3 to -5.1% on that case, 2 seeds). Candidate 062 = 061 with every timing loop removed from prepare() (its picks were always the default). Candidate 061 = 058 with o 8, qkv_gate 256 and pooler 1 on the v18 paths. Candidate 058 = 057 with the router at 2 <= m <= 8 back on the BF16 hi + lo paths. Candidate 057 = 056 with tuned cuBLASLt plans for pooler/unpooler at m=128. Candidate 056 = 055 with the router at 2 <= m <= 8 in pure FP32 (SGLang's rule). Candidate 055 = 054 with a shorter prepare (base tuning limited to the shapes that still use it; extensions built in
# parallel). Candidate 054 = 053 with plans rebound to the judge's cloned state on every call. Candidate 053 = 052 with prepare trimmed (no lw12 build), unscored m routed to v18's bucketed paths, and no
# launch-dependents hooks. Candidate 052 = 051 + bal14 (load-balanced qkv_gate kernel) at m=1 and m=8. Candidate 051 = 050 with qkv_gate/o at m=128 back on our paths. Candidate 050 = 049 with every keep-in-L2 (evict-last) cache-policy hint replaced by evict_normal, in our kernels and
# in the embedded MIT code's CUDA sources, so no input line can outlive the judge's L2 flush. Candidate 049: candidate 046 plus, for the shapes where it measured faster on the judge, the v18 submission of
# github.com/NathenFernandes/muse-bf16-proj.
# That code is used under the MIT License:
#   Copyright (c) 2026 Nathen Fernandes
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
#   permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
#   notice and this permission notice shall be included in all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
# It runs in its own namespace (_V18), unmodified except for that cache-hint change; only _V18_SHAPES are routed to it, every other shape stays on 046.
"""Candidate 046 (lw14 + rt14 + dw14 + lt14 + mw14 on top of 037n; see the 038/040/041 sections at the end). Candidate 037n: 037j with fixed per-(layer, m) choices taken from the judge logs instead of
prepare()-time selection (stable mix, shorter prepare). 037j: 037f-r1 plus plain torch.mm where it beats the cuBLASLt plans (qkv m=256 on Modal), each
chosen per (layer, m) in prepare(); no new kernels. 037f (r1, torch.sum dim fix): 037e with lw12 tuning timed after a read-only L2 eviction, as the judge does (037e's write
flush favoured lw12 at m=32, which then lost on the judge in check 82244947). 037e: 037d with lw12 variants chosen in prepare() by cold-L2 graph timing against the 032 path
on the judge GPU (fixed choices lost at qkv/pooler m=32 in check 3f2316ee0cd84222).
037d was: 037c with the lossless12 extension built as C++20 (the judge's torch
headers reject C++17, which silently disabled lw12 in 037c). 037c was: 037b with the native032 extension split so nvcc compiles only the CUDA
kernels and g++ compiles all host code (pybind, cublasLt, std), avoiding the judge nvcc
internal compiler error; official evaluation pending.

Router uses the rules-permitted BF16 high/low weight split, FP32 accumulation.
"""

from typing import TypedDict
import time

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline


_GEMV_CPP = r"""
#include <torch/extension.h>
torch::Tensor native_gemv(torch::Tensor x, torch::Tensor w);
torch::Tensor native_bf16_vec(torch::Tensor x, torch::Tensor w);
torch::Tensor tuned_bf16_vec(torch::Tensor x, torch::Tensor w, int choice);
"""

_GEMV_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

template<bool FP32_W, int THREADS>
__global__ void gemv_kernel(const __nv_bfloat16* __restrict__ x,
                            const void* __restrict__ weights,
                            void* __restrict__ output, int k) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = tid * 4; i < k; i += THREADS * 4) {
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + i));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + i + 2));
        float4 v;
        if constexpr (FP32_W) {
            v = *reinterpret_cast<const float4*>(static_cast<const float*>(weights) + row * k + i);
        } else {
            const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(weights) + row * k + i;
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + 2));
            v = make_float4(w0.x, w0.y, w1.x, w1.y);
        }
        a0 = fmaf(x0.x, v.x, a0);
        a1 = fmaf(x0.y, v.y, a1);
        a2 = fmaf(x1.x, v.z, a2);
        a3 = fmaf(x1.y, v.w, a3);
    }
    float sum = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[THREADS / 32];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < THREADS / 32 ? warp_sums[tid] : 0.f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (tid == 0) {
            if constexpr (FP32_W) static_cast<float*>(output)[row] = sum;
            else static_cast<__nv_bfloat16*>(output)[row] = __float2bfloat16_rn(sum);
        }
    }
}

__global__ void bf16_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                __nv_bfloat16* __restrict__ y, int n, int k) {
    const int tid = threadIdx.x;
    const int group = tid / 64, lane = tid % 64;
    const int row = blockIdx.x * 4 + group;
    float acc[16] = {};
    for (int offset = lane * 16; offset < k; offset += 1024) {
        uint4 x0 = *reinterpret_cast<const uint4*>(x + offset);
        uint4 x1 = *reinterpret_cast<const uint4*>(x + offset + 8);
        uint4 w0 = make_uint4(0, 0, 0, 0), w1 = w0;
        if (row < n) {
            w0 = *reinterpret_cast<const uint4*>(w + row * k + offset);
            w1 = *reinterpret_cast<const uint4*>(w + row * k + offset + 8);
        }
        uint32_t xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j * 2] = fmaf(__uint_as_float(xs[j] << 16),
                              __uint_as_float(ws[j] << 16), acc[j * 2]);
            acc[j * 2 + 1] = fmaf(__uint_as_float(xs[j] & 0xffff0000u),
                                  __uint_as_float(ws[j] & 0xffff0000u), acc[j * 2 + 1]);
        }
    }
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) sum += acc[j];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid / 32] = sum;
    __syncthreads();
    if (lane == 0 && row < n)
        y[row] = __float2bfloat16_rn(warp_sums[group * 2] + warp_sums[group * 2 + 1]);
}

template<bool CG>
__device__ __forceinline__ uint4 weight_load(const __nv_bfloat16* p) {
    if constexpr (CG) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    } else return *reinterpret_cast<const uint4*>(p);
}

template<int R, int V, bool CG>
__global__ void tuned_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w,
                                 __nv_bfloat16* __restrict__ y, int n, int k) {
    const int tid = threadIdx.x, group = tid / R, lane = tid % R;
    const int row = blockIdx.x * (256 / R) + group;
    float acc[V] = {};
    for (int offset = lane * V; offset < k; offset += R * V) {
        #pragma unroll
        for (int chunk = 0; chunk < V; chunk += 8) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + offset + chunk);
            uint4 wv = make_uint4(0,0,0,0);
            if (row < n) wv = weight_load<CG>(w + row * k + offset + chunk);
            uint32_t xs[4] = {xv.x,xv.y,xv.z,xv.w};
            uint32_t ws[4] = {wv.x,wv.y,wv.z,wv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[chunk+j*2] = fmaf(__uint_as_float(xs[j]<<16), __uint_as_float(ws[j]<<16), acc[chunk+j*2]);
                acc[chunk+j*2+1] = fmaf(__uint_as_float(xs[j]&0xffff0000u), __uint_as_float(ws[j]&0xffff0000u), acc[chunk+j*2+1]);
            }
        }
    }
    float sum = 0.f;
    #pragma unroll
    for (int j=0; j<V; ++j) sum += acc[j];
    #pragma unroll
    for (int delta=16; delta>0; delta>>=1) sum += __shfl_down_sync(0xffffffff,sum,delta);
    if constexpr (R == 32) {
        if (lane == 0 && row < n) y[row] = __float2bfloat16_rn(sum);
    } else {
        __shared__ float sums[8];
        if ((tid & 31) == 0) sums[tid/32] = sum;
        __syncthreads();
        if (lane == 0 && row < n) {
            float total = 0.f;
            #pragma unroll
            for (int j=0; j<R/32; ++j) total += sums[group*(R/32)+j];
            y[row] = __float2bfloat16_rn(total);
        }
    }
}

template<int R, int V, bool CG>
void launch_tuned(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    constexpr int rows = 256 / R;
    tuned_vec_kernel<R,V,CG><<<(w.size(0)+rows-1)/rows,256,0,stream.stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),w.size(0),x.size(1));
}

torch::Tensor tuned_bf16_vec(torch::Tensor x, torch::Tensor w, int choice) {
    auto out = torch::empty({1,w.size(0)},w.options());
    switch(choice) {
        case 0: launch_tuned<64,8,false>(x,w,out); break;
        case 1: launch_tuned<128,8,false>(x,w,out); break;
        case 2: launch_tuned<32,16,false>(x,w,out); break;
        case 3: launch_tuned<32,32,false>(x,w,out); break;
        case 4: launch_tuned<64,32,false>(x,w,out); break;
        case 5: launch_tuned<64,8,true>(x,w,out); break;
        case 6: launch_tuned<128,8,true>(x,w,out); break;
        case 7: launch_tuned<32,32,true>(x,w,out); break;
        default: TORCH_CHECK(false,"Invalid vector configuration");
    }
    auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess,cudaGetErrorString(status));
    return out;
}

torch::Tensor native_bf16_vec(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.size(0) == 1 && x.size(1) % 1024 == 0, "Unsupported vector GEMV shape");
    auto out = torch::empty({1, w.size(0)}, w.options());
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    bf16_vec_kernel<<<(w.size(0) + 3) / 4, 256, 0, stream.stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), w.size(0), x.size(1));
    auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    return out;
}

torch::Tensor native_gemv(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "GEMV requires contiguous operands");
    TORCH_CHECK(x.size(0) == 1 && x.size(1) % 4 == 0, "Unsupported GEMV shape");
    auto out = torch::empty({1, w.size(0)}, w.options());
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    if (w.scalar_type() == at::kFloat) {
        gemv_kernel<true, 512><<<w.size(0), 512, 0, stream.stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr(), out.data_ptr(), x.size(1));
    } else {
        gemv_kernel<false, 128><<<w.size(0), 128, 0, stream.stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr(), out.data_ptr(), x.size(1));
    }
    auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    return out;
}
"""


@triton.jit
def _merged_router(X, PAIR, PART,
                   M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   SPLITS: tl.constexpr, TRANSPOSE: tl.constexpr):
    pm,pn,ps = tl.program_id(0),tl.program_id(1),tl.program_id(2)
    mm = pm*BM+tl.arange(0,BM)
    nc = pn*(2*BN)+tl.arange(0,2*BN)
    kk0 = tl.arange(0,BK)
    if TRANSPOSE:
        acc = tl.zeros((2*BN,BM),tl.float32)
    else:
        acc = tl.zeros((BM,2*BN),tl.float32)
    for step in range(tl.cdiv(K,SPLITS*BK)):
        kk = ps*(K//SPLITS)+step*BK+kk0
        a = tl.load(X+mm[:,None]*K+kk[None,:],(mm[:,None]<M)&(kk[None,:]<K),other=0)
        b = tl.load(PAIR+kk[:,None]*(2*N)+nc[None,:],(kk[:,None]<K)&(nc[None,:]<2*N),other=0)
        if TRANSPOSE:
            acc = tl.dot(tl.trans(b),tl.trans(a),acc)
        else:
            acc = tl.dot(a,b,acc)
    if TRANSPOSE:
        acc = tl.trans(acc)
    combined = tl.sum(tl.reshape(acc,(BM,BN,2)),axis=2)
    nn = pn*BN+tl.arange(0,BN)
    tl.store(PART+ps*M*N+mm[:,None]*N+nn[None,:],combined,(mm[:,None]<M)&(nn[None,:]<N))


def _merged_call(x, state, config, diagnostic=False):
    bm,splits,transpose = config
    m,k = x.shape
    n = state["router"].shape[0]
    out = torch.empty((m,n),device=x.device,dtype=torch.float32)
    partial = out if splits==1 else torch.empty((splits,m,n),device=x.device,dtype=torch.float32)
    compiled = _merged_router[(triton.cdiv(m,bm),triton.cdiv(n,32),splits)](
        x,state["router_interleaved"],partial,M=m,N=n,K=k,
        BM=bm,BN=32,BK=64,SPLITS=splits,TRANSPOSE=transpose,num_warps=4,num_stages=3)
    if diagnostic:
        print("Merged router generated",config,"registers",compiled.n_regs,
              "shared",compiled.metadata.shared,"WGMMA",compiled.asm["ptx"].count("wgmma.mma_async"))
    if splits>1:
        _reduce_partials[(triton.cdiv(m*n,128),)](partial,out,SIZE=m*n,SPLITS=splits,BLOCK=128,num_warps=4)
    return out


@triton.jit
def _router_sum_pair(PAIR, Y, M: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // N, offsets % N
    hi = tl.load(PAIR + row * (2 * N) + col, offsets < M * N, other=0)
    lo = tl.load(PAIR + row * (2 * N) + col + N, offsets < M * N, other=0)
    tl.store(Y + offsets, hi + lo, offsets < M * N)


@triton.jit
def _single_token_projection(
    X, W, Y,
    N: tl.constexpr, K: tl.constexpr,
    X_STRIDE: tl.constexpr,
    W_ROW_STRIDE: tl.constexpr, W_COL_STRIDE: tl.constexpr,
    ROWS: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_K)
    acc = tl.full((ROWS, BLOCK_K), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        kk = start * BLOCK_K + cols
        x = tl.load(X + kk * X_STRIDE, kk < K, other=0).to(tl.float32)
        w = tl.load(
            W + rows[:, None] * W_ROW_STRIDE + kk[None, :] * W_COL_STRIDE,
            (rows[:, None] < N) & (kk[None, :] < K),
            other=0,
        ).to(tl.float32)
        acc = acc + w * x[None, :]
    result = tl.sum(acc, axis=1)
    tl.store(Y + rows, result, rows < N)


@triton.jit
def _router_partial(
    X, HI, LO, PART,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SXM: tl.constexpr, SXK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    mm = pm * BM + tl.arange(0, BM)
    nn = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    ahi = tl.zeros((BM, BN), tl.float32)
    alo = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(K, BK * SPLITS)):
        ks = (step * SPLITS + ps) * BK + kk
        a = tl.load(
            X + mm[:, None] * SXM + ks[None, :] * SXK,
            (mm[:, None] < M) & (ks[None, :] < K), other=0,
        )
        offsets = ks[:, None] * N + nn[None, :]
        mask = (ks[:, None] < K) & (nn[None, :] < N)
        hi = tl.load(HI + offsets, mask, other=0)
        lo = tl.load(LO + offsets, mask, other=0)
        ahi = tl.dot(a, hi, ahi)
        alo = tl.dot(a, lo, alo)
    tl.store(
        PART + ps * M * N + mm[:, None] * N + nn[None, :],
        ahi + alo,
        (mm[:, None] < M) & (nn[None, :] < N),
    )


@triton.jit
def _bf16_partial(
    X, W, PART,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SXM: tl.constexpr, SXK: tl.constexpr,
    SWN: tl.constexpr, SWK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    mm = pm * BM + tl.arange(0, BM)
    nn = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(K, BK * SPLITS)):
        ks = (step * SPLITS + ps) * BK + kk
        a = tl.load(
            X + mm[:, None] * SXM + ks[None, :] * SXK,
            (mm[:, None] < M) & (ks[None, :] < K), other=0,
        )
        b = tl.load(
            W + ks[:, None] * SWK + nn[None, :] * SWN,
            (ks[:, None] < K) & (nn[None, :] < N), other=0,
        )
        acc = tl.dot(a, b, acc)
    tl.store(
        PART + ps * M * N + mm[:, None] * N + nn[None, :], acc,
        (mm[:, None] < M) & (nn[None, :] < N),
    )


@triton.jit
def _reduce_partials(PART, Y, SIZE: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    vals = tl.load(
        PART + splits[:, None] * SIZE + offsets[None, :],
        offsets[None, :] < SIZE, other=0,
    )
    tl.store(Y + offsets, tl.sum(vals, axis=0), offsets < SIZE)


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


def _fi_call(backend, x, w, state):
    if backend == "tinygemm":
        out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.bfloat16)
        state["fi_tiny"](x, w, out, use_pdl=False)
        return out
    return state["fi_mm"](x, w.T, backend="cudnn", out_dtype=torch.bfloat16)


# 055: (layer, m) shapes that still reach this base path; the backend search is limited to them.
_BASE_PATH_SHAPES = {("unpooler", 1), ("o", 128)}


def prepare(weights: Weights) -> Weights:
    """Called once, untimed, before any case. Repack the weights as you like."""
    started = time.monotonic()
    state = dict(weights)
    state["vector_choices"] = {}
    state["merged_choices"] = {}
    hi = weights["router"].to(torch.bfloat16)
    lo = (weights["router"] - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.T.contiguous()
    state["router_lo"] = lo.T.contiguous()
    state["router_pair"] = torch.cat((hi.T, lo.T), dim=1).contiguous()
    state["router_interleaved"] = torch.stack((hi.T,lo.T),dim=-1).reshape(hi.shape[1],2*hi.shape[0]).contiguous()
    state["pooler_t"] = weights["pooler"].T.contiguous()
    state["unpooler_t"] = weights["unpooler"].T.contiguous()
    state["native_gemv"] = load_inline(
        name="muse_native_vector_portfolio_v2", cpp_sources=_GEMV_CPP, cuda_sources=_GEMV_CUDA,
        functions=["native_gemv", "native_bf16_vec", "tuned_bf16_vec"], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
        with_cuda=True, verbose=False,
    )
    state["fi_choices"] = {}
    try:
        from flashinfer.gemm import tinygemm_bf16
        state["fi_tiny"] = tinygemm_bf16
    except ImportError as exc:
        print("TinyGEMM unavailable:", str(exc))
    try:
        from flashinfer.gemm import mm_bf16
        state["fi_mm"] = mm_bf16
    except ImportError as exc:
        print("FlashInfer mm_bf16 unavailable:", str(exc))
    # 062: no timing in prepare(). The 055 backend/vector searches never selected anything on the judge
    # (logs of 4879ea03, 0884022e, 3cd1ee23), so the choices stay empty, as they always ended up.
    return state


def kernel_fn(data: Inputs, weights: Weights) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    w = weights[data["config"]["layer"]][: data["config"]["n"]]
    x = data["x"]
    if w.dtype == torch.float32 and x.shape[0] in weights["merged_choices"]:
        return _merged_call(x,weights,weights["merged_choices"][x.shape[0]])
    if w.dtype == torch.bfloat16 and x.shape[0]==1 and (w.shape[0],w.shape[1]) in weights["vector_choices"]:
        return weights["native_gemv"].tuned_bf16_vec(x,w,weights["vector_choices"][(w.shape[0],w.shape[1])])
    if w.dtype == torch.bfloat16:
        backend = weights["fi_choices"].get((x.shape[0], w.shape[0], w.shape[1]))
        if backend is not None:
            return _fi_call(backend, x, w, weights)
    if x.shape[0] == 1 and w.dtype == torch.float32:
        return weights["native_gemv"].native_gemv(x, w)
    if x.shape[0] == 1 and w.dtype == torch.bfloat16 and w.shape[1] == 8192 and w.shape[0] >= 2048:
        return weights["native_gemv"].native_bf16_vec(x, w)
    if data["config"]["layer"] == "unpooler" and 8 < x.shape[0] <= 128:
        return x @ weights["unpooler_t"]
    if w.dtype == torch.bfloat16 and data["config"]["layer"] == "pooler" and 32 <= x.shape[0] <= 128:
        return x @ weights["pooler_t"]
    if x.shape[0] == 1 and w.dtype == torch.bfloat16:
        n, k = w.shape
        out = torch.empty((1, n), device=x.device, dtype=w.dtype)
        rows = 1 if n <= 1024 else 4
        _single_token_projection[(triton.cdiv(n, rows),)](
            x, w, out,
            N=n, K=k, X_STRIDE=x.stride(1),
            W_ROW_STRIDE=w.stride(0), W_COL_STRIDE=w.stride(1),
            ROWS=rows, BLOCK_K=1024, num_warps=4,
        )
        return out
    if w.dtype == torch.float32:
        m, k = x.shape
        n = w.shape[0]
        if m >= 64:
            pair = torch.mm(x, weights["router_pair"], out_dtype=torch.float32)
            out = torch.empty((m, n), device=x.device, dtype=torch.float32)
            _router_sum_pair[(triton.cdiv(m * n, 256),)](
                pair, out, M=m, N=n, BLOCK=256, num_warps=4,
            )
            return out
        bm = 16 if m <= 32 else 32
        splits = 16
        partials = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        _router_partial[(triton.cdiv(m, bm), triton.cdiv(n, 32), splits)](
            x, weights["router_hi"], weights["router_lo"], partials,
            M=m, N=n, K=k, SXM=x.stride(0), SXK=x.stride(1),
            BM=bm, BN=32, BK=64, SPLITS=splits,
            num_warps=4, num_stages=3,
        )
        _reduce_partials[(triton.cdiv(m * n, 128),)](
            partials, out, SIZE=m * n, SPLITS=splits, BLOCK=128, num_warps=4,
        )
        return out
    if x.shape[0] <= 32 and w.shape[0] == 4096 and w.shape[1] == 8192:
        m, k = x.shape
        n = w.shape[0]
        bm = 16 if m <= 16 else 32
        splits = 8
        partials = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        _bf16_partial[(triton.cdiv(m, bm), triton.cdiv(n, 64), splits)](
            x, w, partials,
            M=m, N=n, K=k, SXM=x.stride(0), SXK=x.stride(1),
            SWN=w.stride(0), SWK=w.stride(1),
            BM=bm, BN=64, BK=64, SPLITS=splits,
            num_warps=4, num_stages=3,
        )
        _reduce_partials[(triton.cdiv(m * n, 128),)](
            partials, out, SIZE=m * n, SPLITS=splits, BLOCK=128, num_warps=4,
        )
        return out
    return data["x"] @ w.T


# Candidate029 research additions; official scoring is pending.

from triton.tools.tensor_descriptor import TensorDescriptor

_CHOICES029 = {'o:8': {'backend': 'native_mlp', 'cg': False, 'choice': 6},
 'pooler:1': {'backend': 'native_mlp', 'cg': False, 'choice': 9},
 'pooler:128': {'backend': 'torch', 'layout': 'row', 'swap': True},
 'pooler:16': {'algorithm': [66, 312, 35, 1, 0, 1, 1],
               'backend': 'cublaslt',
               'base_index': 0,
               'index': 15,
               'layout': 'column',
               'swap': False,
               'waves': 0.484848,
               'workspace_bytes': 0},
 'pooler:256': {'algorithm': [66, 17, 35, 1, 0, 1, 0, 3],
                'backend': 'cublaslt',
                'base_index': 1,
                'index': 15,
                'layout': 'column',
                'swap': True,
                'waves': 0.969697,
                'workspace_bytes': 0},
 'pooler:32': {'algorithm': [66, 12, 35, 1, 0, 0, 2],
               'backend': 'cublaslt',
               'base_index': 1,
               'index': 9,
               'layout': 'column',
               'swap': True,
               'waves': 0.484848,
               'workspace_bytes': 0},
 'pooler:8': {'backend': 'native_mlp', 'cg': False, 'choice': 3},
 'qkv_gate:128': {'algorithm': [66, 17, 35, 3, 2, 0, 0, 4],
                  'backend': 'cublaslt',
                  'base_index': 2,
                  'index': 2,
                  'layout': 'column',
                  'swap': False,
                  'waves': 0.272727,
                  'workspace_bytes': 3538960},
 'qkv_gate:16': {'backend': 'tma',
                 'bk': 128,
                 'bm': 16,
                 'bn': 64,
                 'layout': 'row',
                 'out_n_m': False,
                 's': 8,
                 'stages': 3},
 'qkv_gate:256': {'algorithm': [66, 184, 35, 4, 2, 0, 2, 5],
                  'backend': 'cublaslt',
                  'base_index': 4,
                  'index': 4,
                  'layout': 'row',
                  'swap': False,
                  'waves': 0.242424,
                  'workspace_bytes': 9437200},
 'qkv_gate:8': {'backend': 'native_sparse', 'cg': True, 'choice': 2},
 'router:128': {'backend': 'router_merged', 'bm': 64, 's': 16, 'swap': True},
 'router:16': {'backend': 'router_cluster', 'cg': False, 'choice': 0},
 'router:32': {'backend': 'router_cluster', 'cg': False, 'choice': 1},
 'router:8': {'backend': 'router_cluster', 'cg': False, 'choice': 0},
 'unpooler:8': {'backend': 'native_mlp', 'cg': True, 'choice': 5}}

_FUNCTIONS029 = ['projected029', 'lt_prepare029', 'lt_project029']

_LDFLAGS029 = ['-lcublasLt']

_CPP029 = '#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAGuard.h>\nextern "C" {\nint muse029_mlp(const void*,const void*,void*,int,int,int,int,int,void*);\nint muse029_sparse(const void*,const void*,void*,int,int,int,int,int,void*);\nint muse029_general(const void*,const void*,void*,int,int,int,int,int,void*);\nint muse029_router(const void*,const void*,void*,int,int,int,int,int,void*);\nint muse029_cluster(const void*,const void*,void*,int,int,int,int,int,void*);\n}\n#include <cublasLt.h>\n#include <pybind11/stl.h>\n#include <vector>\n#include <cstdint>\ntorch::Tensor projected029(torch::Tensor x,torch::Tensor packed,int64_t choice,int64_t cg,int64_t sparse) {\n    TORCH_CHECK(x.is_cuda() && packed.is_cuda() && x.is_contiguous() && packed.is_contiguous(),\n                "Expected contiguous CUDA operands");\n    TORCH_CHECK(x.scalar_type()==at::kBFloat16 && packed.scalar_type()==at::kInt,\n                "Unexpected operand types");\n    c10::cuda::CUDAGuard guard(x.device());\n    int m=x.size(0),k=x.size(1),n=packed.size(0)*(sparse>=3 ? 4 : sparse ? 8 : 16);\n    int pitch=m<=8 ? 8 : 16;\n    auto out=sparse>=3 ? torch::empty({m,n},x.options().dtype(torch::kFloat32))\n        : sparse ? torch::empty({m,n},x.options()) : torch::empty({n,pitch},x.options());\n    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());\n    int error=sparse==4\n        ? muse029_cluster(x.data_ptr(),packed.data_ptr(),out.data_ptr(),m,n,k,choice,cg,(void*)stream.stream())\n        : sparse==3\n        ? muse029_router(x.data_ptr(),packed.data_ptr(),out.data_ptr(),m,n,k,choice,cg,(void*)stream.stream())\n        : sparse==2 ? muse029_general(x.data_ptr(),packed.data_ptr(),out.data_ptr(),m,n,k,choice,cg,(void*)stream.stream())\n        : sparse==1 ? muse029_sparse(x.data_ptr(),packed.data_ptr(),out.data_ptr(),m,n,k,choice,cg,(void*)stream.stream())\n        : muse029_mlp(x.data_ptr(),packed.data_ptr(),out.data_ptr(),m,n,k,choice,cg,(void*)stream.stream());\n    TORCH_CHECK(error==0,"Projection launch failed: ",error);\n    return sparse ? out : out.narrow(1,0,m).transpose(0,1);\n}\n\n#include <cublasLt.h>\n#include <pybind11/stl.h>\n#include <vector>\n#include <cstdint>\nnamespace lt029 {\n\n\nstatic thread_local int last_error=0;\nstruct Plan {\n    cublasLtHandle_t handle=nullptr;\n    cublasLtMatmulDesc_t op=nullptr;\n    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;\n    cublasLtMatmulPreference_t pref=nullptr;\n    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;\n    int count=0;\n    bool swapped=false;\n    ~Plan() {\n        if(pref)cublasLtMatmulPreferenceDestroy(pref);\n        if(a)cublasLtMatrixLayoutDestroy(a);\n        if(b)cublasLtMatrixLayoutDestroy(b);\n        if(c)cublasLtMatrixLayoutDestroy(c);\n        if(op)cublasLtMatmulDescDestroy(op);\n        if(handle)cublasLtDestroy(handle);\n    }\n};\n\nstatic cublasStatus_t layout(cublasLtMatrixLayout_t* dest,int rows,int cols,bool column) {\n    cublasStatus_t s=cublasLtMatrixLayoutCreate(dest,CUDA_R_16BF,rows,cols,column?rows:cols);\n    if(s!=CUBLAS_STATUS_SUCCESS)return s;\n    cublasLtOrder_t order=column?CUBLASLT_ORDER_COL:CUBLASLT_ORDER_ROW;\n    return cublasLtMatrixLayoutSetAttribute(*dest,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order));\n}\n\nvoid* create_plan(int m,int n,int k,int column,int swapped,int limit) {\n    Plan* p=new Plan();p->swapped=swapped;p->algorithms.resize(limit);\n    #define CHECK(call) do {auto status=(call);if(status!=CUBLAS_STATUS_SUCCESS){last_error=(int)status;delete p;return nullptr;}} while(0)\n    CHECK(cublasLtCreate(&p->handle));\n    CHECK(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));\n    cublasOperation_t trans=CUBLAS_OP_T;\n    CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof(trans)));\n    CHECK(layout(&p->a,swapped?n:m,k,swapped&&column));\n    CHECK(layout(&p->b,swapped?m:n,k,!swapped&&column));\n    CHECK(layout(&p->c,swapped?n:m,swapped?m:n,false));\n    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));\n    size_t workspace=64ull*1024*1024;\n    CHECK(cublasLtMatmulPreferenceSetAttribute(\n        p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));\n    CHECK(cublasLtMatmulAlgoGetHeuristic(\n        p->handle,p->op,p->a,p->b,p->c,p->c,p->pref,limit,p->algorithms.data(),&p->count));\n    #undef CHECK\n    last_error=0;return p;\n}\nint get_last_error(){return last_error;}\nint get_count(void* v){return ((Plan*)v)->count;}\nvoid destroy_plan(void* v){delete (Plan*)v;}\nint algorithm_info(void* v,int index,uint64_t* values) {\n    Plan* p=(Plan*)v;\n    if(index<0||index>=p->count)return -1;\n    auto& h=p->algorithms[index];\n    cublasLtMatmulAlgoConfigAttributes_t attributes[]={\n        CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,\n        CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,\n        CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};\n    for(int j=0;j<7;++j){\n        uint32_t value=0;size_t written=0;\n        auto s=cublasLtMatmulAlgoConfigGetAttribute(&h.algo,attributes[j],&value,sizeof(value),&written);\n        values[j]=s==CUBLAS_STATUS_SUCCESS?value:0xFFFFFFFFull;\n    }\n    values[7]=h.workspaceSize;values[8]=(uint64_t)(h.wavesCount*1000000);\n    uint16_t cluster=0;size_t cluster_written=0;\n    auto cluster_status=cublasLtMatmulAlgoConfigGetAttribute(&h.algo,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,\n                                                           &cluster,sizeof(cluster),&cluster_written);\n    values[9]=cluster_status==CUBLAS_STATUS_SUCCESS?cluster:0xFFFFFFFFull;\n    return (int)h.state;\n}\nint launch_plan(void* v,int index,const void*x,const void*w,void*y,void*workspace,void*stream){\n    Plan* p=(Plan*)v;if(index<0||index>=p->count)return -1;\n    float alpha=1.0f,beta=0.0f;\n    return (int)cublasLtMatmul(p->handle,p->op,&alpha,\n        p->swapped?w:x,p->a,p->swapped?x:w,p->b,&beta,y,p->c,y,p->c,\n        &p->algorithms[index].algo,workspace,64ull*1024*1024,(cudaStream_t)stream);\n}\nstruct Holder {\n    Plan* p;\n    int index,m,n,k;\n    bool column,swapped;\n    ~Holder(){delete p;}\n};\n}\n\npybind11::object lt_prepare029(torch::Tensor w,int64_t m,bool swapped,int64_t preferred,\n                              std::vector<int64_t> expected) {\n    TORCH_CHECK(w.is_cuda() && w.scalar_type()==at::kBFloat16 && (expected.size()==7 || expected.size()==8),\n                "Invalid cuBLASLt preparation operands");\n    c10::cuda::CUDAGuard guard(w.device());\n    int n=w.size(0),k=w.size(1);\n    bool column=w.stride(0)==1 && w.stride(1)==n;\n    TORCH_CHECK(column || w.is_contiguous(),"Unsupported weight layout");\n    auto* p=(lt029::Plan*)lt029::create_plan(m,n,k,column,swapped,32);\n    if(!p)return pybind11::none();\n    int selected=-1;\n    for(int pass=0;pass<=p->count;++pass) {\n        int i=pass==0?(int)preferred:pass-1;\n        if(i<0 || i>=p->count)continue;\n        uint64_t values[10];\n        if(lt029::algorithm_info(p,i,values)!=0)continue;\n        bool match=true;\n        for(int j=0;j<7;++j)match=match && values[j]==(uint64_t)expected[j];\n        if(expected.size()==8)match=match && values[9]==(uint64_t)expected[7];\n        if(match){selected=i;break;}\n    }\n    // A manually tuned configuration can be a valid variation of an existing\n    // algorithm even when it is absent from the heuristic shortlist.\n    if(selected<0) {\n        cublasLtMatmulAlgoConfigAttributes_t attributes[]={\n            CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,\n            CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,\n            CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};\n        int original_count=p->count;\n        for(int pass=0;pass<=original_count;++pass) {\n            int i=pass==0?(int)preferred:pass-1;\n            if(i<0 || i>=original_count)continue;\n            uint64_t values[10];\n            if(lt029::algorithm_info(p,i,values)!=0 || values[0]!=(uint64_t)expected[0])continue;\n            auto trial=p->algorithms[i];\n            bool valid=true;\n            for(int j=1;j<7;++j) {\n                uint32_t value=(uint32_t)expected[j];\n                if(cublasLtMatmulAlgoConfigSetAttribute(&trial.algo,attributes[j],&value,sizeof(value))\n                   !=CUBLAS_STATUS_SUCCESS){valid=false;break;}\n            }\n            if(valid && expected.size()==8 && expected[7]!=0xFFFFFFFFll) {\n                uint16_t cluster=(uint16_t)expected[7];\n                valid=cublasLtMatmulAlgoConfigSetAttribute(&trial.algo,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,\n                         &cluster,sizeof(cluster))==CUBLAS_STATUS_SUCCESS;\n            }\n            cublasLtMatmulHeuristicResult_t checked;\n            if(valid && cublasLtMatmulAlgoCheck(p->handle,p->op,p->a,p->b,p->c,p->c,\n                    &trial.algo,&checked)==CUBLAS_STATUS_SUCCESS &&\n                    checked.state==CUBLAS_STATUS_SUCCESS && checked.workspaceSize<=64ull*1024*1024) {\n                trial.workspaceSize=checked.workspaceSize;\n                trial.state=checked.state;\n                trial.wavesCount=checked.wavesCount;\n                p->algorithms.resize(p->count);\n                selected=p->count++;\n                p->algorithms.push_back(trial);\n                break;\n            }\n        }\n    }\n    if(selected<0){delete p;return pybind11::none();}\n    auto* holder=new lt029::Holder{p,selected,(int)m,n,k,column,swapped};\n    return pybind11::capsule(holder,[](void* pointer){delete (lt029::Holder*)pointer;});\n}\n\ntorch::Tensor lt_project029(torch::Tensor x,torch::Tensor w,pybind11::capsule capsule) {\n    auto* h=(lt029::Holder*)capsule.get_pointer();\n    TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device()==w.device() && x.is_contiguous()\n                && x.scalar_type()==at::kBFloat16 && w.scalar_type()==at::kBFloat16,\n                "Invalid cuBLASLt projection operands");\n    TORCH_CHECK(x.size(0)==h->m && x.size(1)==h->k && w.size(0)==h->n && w.size(1)==h->k,\n                "cuBLASLt shape mismatch");\n    TORCH_CHECK(w.stride(0)==(h->column?1:h->k) && w.stride(1)==(h->column?h->n:1),\n                "cuBLASLt layout mismatch");\n    c10::cuda::CUDAGuard guard(x.device());\n    auto out=torch::empty({h->swapped?h->n:h->m,h->swapped?h->m:h->n},x.options());\n    auto workspace=torch::empty({64ll*1024*1024},x.options().dtype(at::kByte));\n    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());\n    int status=lt029::launch_plan(h->p,h->index,x.data_ptr(),w.data_ptr(),out.data_ptr(),\n                                 workspace.data_ptr(),(void*)stream.stream());\n    TORCH_CHECK(status==0,"cuBLASLt execution failed: ",status);\n    return h->swapped?out.transpose(0,1):out;\n}\n'

_CUDA029 = '#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cooperative_groups.h>\n\nnamespace mlp029 {\n\n\ntemplate<bool CG>\n__device__ __forceinline__ uint4 read_weight(const uint4* p) {\n    if constexpr (CG) {\n        uint4 a;\n        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"\n            : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "l"(p));\n        return a;\n    } else return *p;\n}\n\ntemplate<int TM, int WK, int PREFETCH, bool CG, bool CYCLIC>\n__global__ __launch_bounds__(WK*32,1) void intrinsic_gemm(\n    const __nv_bfloat16* __restrict__ x,\n    const uint4* __restrict__ weights,\n    __nv_bfloat16* __restrict__ output,\n    int m, int k\n) {\n    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;\n    const int feature=blockIdx.x*16+(lane>>2);\n    const int pair=(lane&3)*2;\n    const int kb=k/16, count=kb/WK, begin=warp*count;\n    float acc[TM][4]={};\n    for(int outer=0;outer<count;outer+=PREFETCH) {\n        uint4 ar[PREFETCH];\n        uint2 br[PREFETCH][TM];\n        #pragma unroll\n        for(int j=0;j<PREFETCH;++j) {\n            const int tile=CYCLIC ? warp+(outer+j)*WK : begin+outer+j;\n            ar[j]=read_weight<CG>(weights+(blockIdx.x*kb+tile)*32+lane);\n            const int kk=tile*16+pair;\n            #pragma unroll\n            for(int t=0;t<TM;++t) {\n                const int token=t*8+(lane>>2);\n                br[j][t]=make_uint2(0,0);\n                if(token<m) {\n                    br[j][t].x=*reinterpret_cast<const unsigned*>(x+token*k+kk);\n                    br[j][t].y=*reinterpret_cast<const unsigned*>(x+token*k+kk+8);\n                }\n            }\n        }\n        #pragma unroll\n        for(int j=0;j<PREFETCH;++j) {\n            #pragma unroll\n            for(int t=0;t<TM;++t) {\n                asm volatile(\n                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n                    : "+f"(acc[t][0]),"+f"(acc[t][1]),"+f"(acc[t][2]),"+f"(acc[t][3])\n                    : "r"(ar[j].x),"r"(ar[j].y),"r"(ar[j].z),"r"(ar[j].w),\n                      "r"(br[j][t].x),"r"(br[j][t].y));\n            }\n        }\n    }\n    __shared__ float4 partial[WK][TM][32];\n    #pragma unroll\n    for(int t=0;t<TM;++t)\n        partial[warp][t][lane]=make_float4(acc[t][0],acc[t][1],acc[t][2],acc[t][3]);\n    __syncthreads();\n    if(warp==0) {\n        #pragma unroll\n        for(int t=0;t<TM;++t) {\n            float4 sum=partial[0][t][lane];\n            #pragma unroll\n            for(int j=1;j<WK;++j) {\n                float4 a=partial[j][t][lane];\n                sum.x+=a.x;sum.y+=a.y;sum.z+=a.z;sum.w+=a.w;\n            }\n            const int token=t*8+pair, pitch=TM*8;\n            *reinterpret_cast<__nv_bfloat162*>(output+feature*pitch+token)\n                =__floats2bfloat162_rn(sum.x,sum.y);\n            *reinterpret_cast<__nv_bfloat162*>(output+(feature+8)*pitch+token)\n                =__floats2bfloat162_rn(sum.z,sum.w);\n        }\n    }\n}\n\n\nint raw_launch(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream) {\n\n    if(m==8 && n==8192 && k==1024 && choice==6 && cg==0) {\n        intrinsic_gemm<1,8,8,false,true><<<512,256,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(__nv_bfloat16*)y,m,k);\n        return (int)cudaGetLastError();\n    }\n\n    if(m==1 && n==4096 && k==8192 && choice==9 && cg==0) {\n        intrinsic_gemm<1,16,8,false,true><<<256,512,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(__nv_bfloat16*)y,m,k);\n        return (int)cudaGetLastError();\n    }\n\n    if(m==8 && n==4096 && k==8192 && choice==3 && cg==0) {\n        intrinsic_gemm<1,16,8,false,false><<<256,512,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(__nv_bfloat16*)y,m,k);\n        return (int)cudaGetLastError();\n    }\n\n    if(m==8 && n==1024 && k==4096 && choice==5 && cg==1) {\n        intrinsic_gemm<1,32,8,true,false><<<64,1024,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(__nv_bfloat16*)y,m,k);\n        return (int)cudaGetLastError();\n    }\nreturn -1;\n}\n}\n\nnamespace sparse029 {\n\n\ntemplate<bool CG>\n__device__ __forceinline__ uint4 read_weight(const uint4* p) {\n    if constexpr(CG) {\n        uint4 v;\n        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"\n            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));\n        return v;\n    } else return *p;\n}\n\ntemplate<int WK,int P,bool CG,bool CYCLIC>\n__global__ __launch_bounds__(WK*32,1) void intrinsic_gemm(\n    const __nv_bfloat16* __restrict__ x,\n    const uint4* __restrict__ packed,\n    __nv_bfloat16* __restrict__ y,int m,int n,int k\n) {\n    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;\n    const int token=lane>>2, pair=(lane&3)*2;\n    const int kb=k/32, count=kb/WK;\n    float d0=0,d1=0,d2=0,d3=0;\n    for(int outer=0;outer<count;outer+=P) {\n        uint4 a[P],b[P];\n        #pragma unroll\n        for(int j=0;j<P;++j) {\n            int tile=CYCLIC ? warp+(outer+j)*WK : warp*count+outer+j;\n            b[j]=read_weight<CG>(packed+(blockIdx.x*kb+tile)*32+lane);\n            a[j]=make_uint4(0,0,0,0);\n            if(token<m) {\n                const int kk=tile*32+(lane&3)*4;\n                const uint2 ab=*reinterpret_cast<const uint2*>(x+token*k+kk);\n                const uint2 cd=*reinterpret_cast<const uint2*>(x+token*k+kk+16);\n                a[j]=make_uint4(ab.x,ab.y,cd.x,cd.y);\n            }\n        }\n        #pragma unroll\n        for(int j=0;j<P;++j) {\n            asm volatile(\n                "mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "\n                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},"\n                "{%0,%1,%2,%3},%12,0;"\n                :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)\n                :"r"(a[j].x),"r"(a[j].y),"r"(a[j].z),"r"(a[j].w),\n                 "r"(b[j].x),"r"(b[j].y),"r"(b[j].z),"r"(b[j].w),\n                 "r"(0xEEEE4444u));\n        }\n    }\n    __shared__ float2 partial[WK][32];\n    partial[warp][lane]=make_float2(d0+d2,d1+d3);\n    __syncthreads();\n    if(warp==0) {\n        float2 v=partial[0][lane];\n        #pragma unroll\n        for(int j=1;j<WK;++j) {\n            float2 z=partial[j][lane];v.x+=z.x;v.y+=z.y;\n        }\n        if(token<m) *reinterpret_cast<__nv_bfloat162*>(\n            y+token*n+blockIdx.x*8+pair)=__floats2bfloat162_rn(v.x,v.y);\n    }\n}\n\n\nint raw_launch(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream) {\n\n    if(m==8 && n==2304 && k==8192 && choice==2 && cg==1) {\n        intrinsic_gemm<8,8,true,false><<<288,256,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(__nv_bfloat16*)y,m,n,k);\n        return (int)cudaGetLastError();\n    }\nreturn -1;\n}\n}\n\nnamespace general029 {\n\nint raw_launch(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream) {\nreturn -1;\n}\n}\n\nnamespace router029 {\n\n\ntemplate<bool CG>\n__device__ __forceinline__ uint4 read_weight(const uint4* p) {\n    if constexpr(CG) {\n        uint4 v;\n        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"\n            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));\n        return v;\n    } else return *p;\n}\n\n\ntemplate<int TM,int WK,int P,bool CG,bool N4>\n__global__ __launch_bounds__(WK*32,1) void intrinsic_gemm(\n    const __nv_bfloat16* __restrict__ x,\n    const uint4* __restrict__ packed,\n    float* __restrict__ y,int m,int n,int k\n) {\n    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;\n    const int token=blockIdx.y*(TM*8)+(lane>>2),pair=(lane&3)*2;\n    const int kb=k/32,count=kb/WK;\n    const int group=N4 ? blockIdx.x/2 : blockIdx.x;\n    const int offset=N4 ? (blockIdx.x&1)*16 : 0;\n    float d[TM][4]={};\n    for(int outer=0;outer<count;outer+=P) {\n        uint4 a[P][TM],b[P];\n        #pragma unroll\n        for(int j=0;j<P;++j) {\n            int tile=warp*count+outer+j;\n            b[j]=make_uint4(0,0,0,0);\n            if(!N4 || lane<16)\n                b[j]=read_weight<CG>(packed+(group*kb+tile)*32+offset+lane);\n            #pragma unroll\n            for(int t=0;t<TM;++t) {\n                a[j][t]=make_uint4(0,0,0,0);\n                if(token+t*8<m) {\n                    const int kk=tile*32+(lane&3)*4;\n                    const uint2 ab=*reinterpret_cast<const uint2*>(x+(token+t*8)*k+kk);\n                    const uint2 cd=*reinterpret_cast<const uint2*>(x+(token+t*8)*k+kk+16);\n                    a[j][t]=make_uint4(ab.x,ab.y,cd.x,cd.y);\n                }\n            }\n        }\n        #pragma unroll\n        for(int j=0;j<P;++j) {\n            #pragma unroll\n            for(int t=0;t<TM;++t) {\n                asm volatile(\n                    "mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "\n                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},"\n                    "{%0,%1,%2,%3},%12,0;"\n                    :"+f"(d[t][0]),"+f"(d[t][1]),"+f"(d[t][2]),"+f"(d[t][3])\n                    :"r"(a[j][t].x),"r"(a[j][t].y),"r"(a[j][t].z),"r"(a[j][t].w),\n                     "r"(b[j].x),"r"(b[j].y),"r"(b[j].z),"r"(b[j].w),\n                     "r"(0xEEEE4444u));\n            }\n        }\n    }\n\n    __shared__ float partial[WK][TM][32];\n    #pragma unroll\n    for(int t=0;t<TM;++t)\n        partial[warp][t][lane]=(d[t][0]+d[t][2])+(d[t][1]+d[t][3]);\n    __syncthreads();\n    if(warp==0) {\n        #pragma unroll\n        for(int t=0;t<TM;++t) {\n            float v=partial[0][t][lane];\n            #pragma unroll\n            for(int j=1;j<WK;++j) v+=partial[j][t][lane];\n            if(token+t*8<m && (!N4 || pair<4))\n                y[(token+t*8)*n+blockIdx.x*(N4?2:4)+(pair/2)]=v;\n        }\n    }\n}\n\nint raw_launch(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream) {\n\n    if(m==16 && n==256 && k==8192 && choice==7 && cg==0) {\n        intrinsic_gemm<1,8,4,false,false><<<dim3(64,2),256,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(float*)y,m,n,k);\n        return (int)cudaGetLastError();\n    }\n\n    if(m==8 && n==256 && k==8192 && choice==2 && cg==1) {\n        intrinsic_gemm<1,16,2,true,false><<<dim3(64,1),512,0,(cudaStream_t)stream>>>(\n            (const __nv_bfloat16*)x,(const uint4*)w,(float*)y,m,n,k);\n        return (int)cudaGetLastError();\n    }\nreturn -1;\n}\n}\n\nnamespace cluster032 {\nnamespace cg = cooperative_groups;\n\n\n// G feature groups (4 router outputs each) per CTA share each activation fragment.\ntemplate<int TM,int WK,int P,int G,int S>\n__global__ __launch_bounds__(WK*32,1) void router_cluster(\n    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ packed,\n    float* __restrict__ y, int m, int n, int k) {\n    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n    const int gidx = blockIdx.x / S, rank = blockIdx.x % S;\n    const int token = blockIdx.y * (TM * 8) + (lane >> 2), pair = (lane & 3) * 2;\n    const int kb = k / 32, kbr = kb / S, count = kbr / WK, begin = rank * kbr + warp * count;\n    if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n    float d[G][TM][4] = {};\n    for (int outer = 0; outer < count; outer += P) {\n        uint4 a[P][TM], b[P][G];\n        #pragma unroll\n        for (int j = 0; j < P; ++j) {\n            const int tile = begin + outer + j;\n            #pragma unroll\n            for (int g = 0; g < G; ++g)\n                b[j][g] = packed[((gidx * G + g) * kb + tile) * 32 + lane];\n            #pragma unroll\n            for (int t = 0; t < TM; ++t) {\n                a[j][t] = make_uint4(0, 0, 0, 0);\n                if (token + t * 8 < m) {\n                    const int kk = tile * 32 + (lane & 3) * 4;\n                    const uint2 ab = *reinterpret_cast<const uint2*>(x + (token + t * 8) * k + kk);\n                    const uint2 cd = *reinterpret_cast<const uint2*>(x + (token + t * 8) * k + kk + 16);\n                    a[j][t] = make_uint4(ab.x, ab.y, cd.x, cd.y);\n                }\n            }\n        }\n        #pragma unroll\n        for (int j = 0; j < P; ++j)\n            #pragma unroll\n            for (int g = 0; g < G; ++g)\n                #pragma unroll\n                for (int t = 0; t < TM; ++t)\n                    asm volatile(\n                        "mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "\n                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},"\n                        "{%0,%1,%2,%3},%12,0;"\n                        : "+f"(d[g][t][0]),"+f"(d[g][t][1]),"+f"(d[g][t][2]),"+f"(d[g][t][3])\n                        : "r"(a[j][t].x),"r"(a[j][t].y),"r"(a[j][t].z),"r"(a[j][t].w),\n                          "r"(b[j][g].x),"r"(b[j][g].y),"r"(b[j][g].z),"r"(b[j][g].w),\n                          "r"(0xEEEE4444u));\n    }\n    __shared__ float partial[WK][G * TM][32];\n    __shared__ float red[S][G * TM][32];\n    #pragma unroll\n    for (int g = 0; g < G; ++g)\n        #pragma unroll\n        for (int t = 0; t < TM; ++t)\n            partial[warp][g * TM + t][lane] = (d[g][t][0] + d[g][t][2]) + (d[g][t][1] + d[g][t][3]);\n    __syncthreads();\n    // Spread the cross-warp sum over all warps: warp w handles entries w, w+WK, ...\n    float v[(G * TM + WK - 1) / WK];\n    #pragma unroll\n    for (int q = 0; q < (G * TM + WK - 1) / WK; ++q) {\n        const int e = warp + q * WK;\n        v[q] = 0.f;\n        if (e < G * TM) {\n            #pragma unroll\n            for (int j = 0; j < WK; ++j) v[q] += partial[j][e][lane];\n        }\n    }\n    if constexpr (S > 1) {\n        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n        cg::cluster_group cluster = cg::this_cluster();\n        if (rank != 0) {\n            float* remote = cluster.map_shared_rank(&red[0][0][0], 0);\n            #pragma unroll\n            for (int q = 0; q < (G * TM + WK - 1) / WK; ++q) {\n                const int e = warp + q * WK;\n                if (e < G * TM) remote[(rank * G * TM + e) * 32 + lane] = v[q];\n            }\n        }\n        cluster.sync();\n        if (rank != 0) return;\n        #pragma unroll\n        for (int q = 0; q < (G * TM + WK - 1) / WK; ++q) {\n            const int e = warp + q * WK;\n            if (e < G * TM)\n                #pragma unroll\n                for (int r = 1; r < S; ++r) v[q] += red[r][e][lane];\n        }\n    }\n    #pragma unroll\n    for (int q = 0; q < (G * TM + WK - 1) / WK; ++q) {\n        const int e = warp + q * WK;\n        if (e < G * TM) {\n            const int g = e / TM, t = e % TM;\n            if (token + t * 8 < m)\n                y[(token + t * 8) * n + (gidx * G + g) * 4 + (pair / 2)] = v[q];\n        }\n    }\n}\n\ntemplate<int TM,int WK,int P,int G,int S>\nint run(const void* x, const void* w, void* y, int m, int n, int k, cudaStream_t stream) {\n    const int kb = k / 32;\n    if (kb % S || (kb / S) % WK || ((kb / S) / WK) % P || (n / 4) % G) return -5;\n    auto kernel = router_cluster<TM, WK, P, G, S>;\n    if constexpr (S > 8) {\n        static const cudaError_t allowed = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n        if (allowed != cudaSuccess) return 1000 + (int)allowed;\n    }\n    cudaLaunchConfig_t config = {};\n    config.gridDim = dim3((n / (4 * G)) * S, (m + TM * 8 - 1) / (TM * 8));\n    config.blockDim = dim3(WK * 32);\n    config.stream = stream;\n    cudaLaunchAttribute attr[1];\n    attr[0].id = cudaLaunchAttributeClusterDimension;\n    attr[0].val.clusterDim.x = S; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;\n    config.attrs = attr; config.numAttrs = 1;\n    cudaError_t e = cudaLaunchKernelEx(&config, kernel, (const __nv_bfloat16*)x, (const uint4*)w, (float*)y, m, n, k);\n    if (e != cudaSuccess) return 2000 + (int)e;\n    return (int)cudaGetLastError();\n}\n\nint raw_launch(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg_unused,void*stream) {\n    if(m==8 && n==256 && k==8192 && choice==0) return run<2,4,2,1,8>(x,w,y,m,n,k,(cudaStream_t)stream);\n    if(m==16 && n==256 && k==8192 && choice==0) return run<2,4,2,1,8>(x,w,y,m,n,k,(cudaStream_t)stream);\n    if(m==32 && n==256 && k==8192 && choice==1) return run<2,4,2,2,8>(x,w,y,m,n,k,(cudaStream_t)stream);\nreturn -1;\n}\n}\n\n\nextern "C" int muse029_mlp(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream){return mlp029::raw_launch(x,w,y,m,n,k,choice,cg,stream);}\nextern "C" int muse029_sparse(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream){return sparse029::raw_launch(x,w,y,m,n,k,choice,cg,stream);}\nextern "C" int muse029_general(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream){return general029::raw_launch(x,w,y,m,n,k,choice,cg,stream);}\nextern "C" int muse029_router(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream){return router029::raw_launch(x,w,y,m,n,k,choice,cg,stream);}\nextern "C" int muse029_cluster(const void*x,const void*w,void*y,int m,int n,int k,int choice,int cg,void*stream){return cluster032::raw_launch(x,w,y,m,n,k,choice,cg,stream);}\n'


def _pack_mlp029(w):
    n, k = w.shape
    blocks = (w.view(torch.int16).to(torch.int32) & 65535).reshape(
        n // 16, 16, k // 16, 16
    ).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=w.device)
    group, pair = lane // 4, (lane % 4) * 2
    rows = torch.stack((group, group, group + 8, group + 8, group, group, group + 8, group + 8), dim=1)
    cols = torch.stack((pair, pair + 1, pair, pair + 1, pair + 8, pair + 9, pair + 8, pair + 9), dim=1)
    frag = blocks[:, :, rows, cols].to(torch.int64)
    raw = torch.stack(
        tuple(frag[..., j] | (frag[..., j + 1] << 16) for j in (0, 2, 4, 6)),
        dim=-1,
    ).to(torch.int32).contiguous()
    unsigned = raw.to(torch.int64) & 0xffffffff
    roundtrip = torch.stack((unsigned & 65535, unsigned >> 16), dim=-1).flatten(-2)
    assert torch.equal(roundtrip, frag), "Weight bit pattern changed"
    return raw


def _pack_sparse029(w):
    n, k = w.shape
    blocks = (w.view(torch.int16).to(torch.int32) & 65535).reshape(
        n//8, 8, k//32, 32
    ).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=w.device)
    row, pair = lane//4, (lane%4)*2
    rows = row[:, None].expand(-1, 8)
    offsets = torch.tensor([0, 1, 8, 9, 16, 17, 24, 25], device=w.device)
    cols = pair[:, None] + offsets
    frag = blocks[:, :, rows, cols].to(torch.int64)
    raw = torch.stack(
        [frag[..., j] | (frag[..., j+1] << 16) for j in (0, 2, 4, 6)], dim=-1
    ).to(torch.int32).contiguous()
    unsigned = raw.to(torch.int64) & 0xffffffff
    restored = torch.stack((unsigned & 65535, unsigned >> 16), dim=-1).flatten(-2)
    assert torch.equal(restored, frag), "Weight bits changed"
    return raw


def _pack_router029(w):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    paired = torch.stack((hi, lo), dim=1).reshape(w.shape[0]*2, w.shape[1])
    return _pack_sparse029(paired)


@triton.jit
def _dense029(
    X, W, P, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SWN: tl.constexpr, SWK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    S: tl.constexpr, SWAP: tl.constexpr, ORDER: tl.constexpr,
):
    pid, split = tl.program_id(0), tl.program_id(1)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    if ORDER == 0:
        pm, pn = pid % nm, pid // nm
    else:
        pm, pn = pid // nn, pid % nn
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = split * (K // S) + tl.arange(0, BK)
    if SWAP:
        acc = tl.zeros((BN, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    for offset in range(tl.cdiv(K // S, BK)):
        kk = rk + offset * BK
        if SWAP:
            a = tl.load(W + rn[:, None] * SWN + kk[None, :] * SWK,
                        mask=rn[:, None] < N, other=0)
            b = tl.load(X + rm[None, :] * K + kk[:, None],
                        mask=rm[None, :] < M, other=0)
        else:
            a = tl.load(X + rm[:, None] * K + kk[None, :],
                        mask=rm[:, None] < M, other=0)
            b = tl.load(W + rn[None, :] * SWN + kk[:, None] * SWK,
                        mask=rn[None, :] < N, other=0)
        acc = tl.dot(a, b, acc)
    if SWAP:
        result = acc.T
    else:
        result = acc
    offsets = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if S == 1:
        tl.store(Y + offsets, result, mask=mask)
    else:
        tl.store(P + split * M * N + offsets, result, mask=mask)


@triton.jit
def _reduce029(P, Y, SIZE: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, S)
    values = tl.load(P + splits[:, None] * SIZE + offsets[None, :],
                     mask=offsets[None, :] < SIZE, other=0)
    tl.store(Y + offsets, tl.sum(values, axis=0), mask=offsets < SIZE)


@triton.jit
def _tma029(
    XD, WD, PART, OUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr,
    OUT_NM: tl.constexpr,
):
    pid, split = tl.program_id(0), tl.program_id(1)
    nm = tl.cdiv(M, BM)
    pm, pn = pid % nm, pid // nm
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for step in range(K // (S * BK)):
        kk = split * (K // S) + step * BK
        w = WD.load([pn * BN, kk])
        x = XD.load([pm * BM, kk])
        acc = tl.dot(w, x.T, acc)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    if OUT_NM:
        offset = rn[:, None] * M + rm[None, :]
        mask = (rn[:, None] < N) & (rm[None, :] < M)
        values = acc
    else:
        offset = rm[:, None] * N + rn[None, :]
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        values = acc.T
    if S == 1:
        tl.store(OUT + offset, values, mask)
    else:
        tl.store(PART + split*M*N + offset, values, mask)


_incumbent_prepare029 = prepare
_incumbent_kernel029 = kernel_fn


def prepare(weights):
    state = _incumbent_prepare029(weights)
    state["columns029"] = {}
    state["packed029"] = {}
    for key, config in _CHOICES029.items():
        layer, m_text = key.split(":")
        if config.get("layout") == "column" and layer not in state["columns029"]:
            if layer in ("pooler", "unpooler"):
                state["columns029"][layer] = state[layer + "_t"].T
            else:
                state["columns029"][layer] = weights[layer].T.contiguous().T
        backend = config["backend"]
        if backend in ("native_mlp", "native_sparse", "native_general", "native_router", "router_cluster") and (backend, layer) not in state["packed029"]:
            tensor = weights[layer]
            related = [int(k.split(":")[1]) for k, v in _CHOICES029.items()
                       if k.split(":")[0] == layer and v["backend"] == backend]
            if layer == "unpooler" and max(related) <= 8:
                tensor = tensor[:1024]
            pack = _pack_mlp029 if backend == "native_mlp" else _pack_router029 if backend in ("native_router", "router_cluster") else _pack_sparse029
            state["packed029"][(backend, layer)] = pack(tensor)
    if state["packed029"] or any(c["backend"] in ("vector_coalesced","cublaslt") for c in _CHOICES029.values()):
        state["module029"] = load_inline(
            name="muse_projection_native032", cpp_sources=_CPP029, cuda_sources=_CUDA029,
            functions=_FUNCTIONS029, extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
            extra_ldflags=_LDFLAGS029,
            with_cuda=True, verbose=False,
        )
    state["lt029"] = {}
    state["lt_weights029"] = {}
    for key, config in _CHOICES029.items():
        if config["backend"] != "cublaslt":
            continue
        layer, m_text = key.split(":")
        m = int(m_text)
        w = state["columns029"][layer] if config["layout"] == "column" else state[layer]
        if layer == "unpooler" and m <= 8:
            w = w[:1024]
            if config["layout"] == "column":
                w = w.T.contiguous().T
        state["lt_weights029"][key] = w
        state["lt029"][key] = state["module029"].lt_prepare029(
            w, m, config["swap"], config.get("base_index",config["index"]), config["algorithm"])
    return state


def kernel_fn(data, state):
    if "packed029" not in state:
        return _incumbent_kernel029(data, state)
    x = data["x"]
    layer = data["config"]["layer"]
    config = _CHOICES029.get(f"{layer}:{x.shape[0]}")
    if config is None:
        return _incumbent_kernel029(data, state)
    backend = config["backend"]
    if backend == "router_merged":
        return _merged_call(x, state, (config["bm"], config["s"], config["swap"]))
    if backend == "vector_coalesced":
        return state["module029"].vector_project029(x, state[layer][:data["config"]["n"]], config["choice"])
    if backend in ("native_mlp", "native_sparse", "native_general", "native_router", "router_cluster"):
        packed = state["packed029"][(backend, layer)]
        features_per_fragment = 16 if backend == "native_mlp" else 4 if backend in ("native_router", "router_cluster") else 8
        packed = packed[:data["config"]["n"] // features_per_fragment]
        return state["module029"].projected029(
            x, packed, config["choice"], int(config["cg"]),
            {"native_mlp": 0, "native_sparse": 1, "native_general": 2, "native_router": 3, "router_cluster": 4}[backend],
        )
    w = state[layer][:data["config"]["n"]]
    if config.get("layout") == "column":
        w = state["columns029"][layer][:data["config"]["n"]]
    if backend == "cublaslt":
        plan = state["lt029"].get(f"{layer}:{x.shape[0]}")
        if plan is None:
            return _incumbent_kernel029(data, state)
        return state["module029"].lt_project029(x, state["lt_weights029"][f"{layer}:{x.shape[0]}"], plan)
    if backend == "torch":
        return (w @ x.T).T if config["swap"] else x @ w.T
    m, k = x.shape
    n = w.shape[0]
    s, bm, bn, bk = config["s"], config["bm"], config.get("bn", 64), config.get("bk", 64)
    out_nm = config.get("out_n_m", False)
    out = torch.empty((n,m) if out_nm else (m,n), device=x.device, dtype=torch.bfloat16)
    partial = out if s == 1 else torch.empty((s,m,n), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m,bm)*triton.cdiv(n,bn), s)
    if backend == "tma":
        xd = TensorDescriptor.from_tensor(x, [bm,bk])
        wd = TensorDescriptor.from_tensor(w, [bn,bk])
        _tma029[grid](xd,wd,partial,out,M=m,N=n,K=k,BM=bm,BN=bn,BK=bk,S=s,OUT_NM=out_nm,
                      num_warps=4,num_stages=config.get("stages",3))
    else:
        _dense029[grid](x,w,partial,out,M=m,N=n,K=k,SWN=w.stride(0),SWK=w.stride(1),
                        BM=bm,BN=bn,BK=bk,S=s,SWAP=config["swap"],ORDER=config.get("order",0),
                        num_warps=config.get("warps",4),num_stages=config.get("stages",3))
    if s > 1:
        _reduce029[(triton.cdiv(m*n,256),)](partial,out,SIZE=m*n,S=s,BLOCK=256,num_warps=4)
    return out.T if out_nm else out


# Measured lossless12 portfolio; official evaluation pending.
_LW12_CHOICES = {'o:16': 3,
 'o:8': 0,
 'pooler:1': 2,
 'pooler:16': 4,
 'pooler:8': 2,
 'qkv_gate:1': 1,
 'qkv_gate:16': 5,
 'qkv_gate:8': 1,
 'unpooler:16': 3}
_LW12_SOURCE = '// v3: v2 kernel, wide-CTA sweep without prefetch. Lossless 12-bit BF16 weight GEMV/skinny GEMM for SM90 (mma.sync m16n8k16).\n// Weight format per group (16 rows x 64 k), arranged in lane fragment order:\n//   P[group][q][lane] uint4, q=0,1: sign|mantissa byte plane (32 B/lane), q=2: exponent nibbles (16 B/lane)\n//   meta[group] = base exponent (0..240), 255 = group stored raw only (exponent span > 16)\n//   R[group][s][lane] uint4: raw BF16 in the same fragment order (read only for flagged groups or RAW variant)\n// K permutation inside a 64 chunk: lane t of a quad owns x[16t .. 16t+15], so each lane loads 32 contiguous bytes.\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n#include <stdint.h>\nnamespace cg = cooperative_groups;\n\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {\n  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0u), "r"(sel)); return r;\n}\n__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"\n                        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\n__device__ __forceinline__ uint32_t w4(const uint4& v, int i) {\n  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;\n}\n__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n// Two BF16 values from a byte pair (sign|mantissa) plus two exponent nibbles.\ntemplate <int R>\n__device__ __forceinline__ uint32_t dec(uint32_t bw, uint32_t nw, uint32_t base2) {\n  constexpr uint32_t sel = (R & 1) ? 0xB3A2u : 0x9180u;\n  uint32_t t = prmt(bw, sel) & 0x807F807Fu;\n  uint32_t sh = R == 0 ? (nw << 7) : R == 1 ? (nw << 3) : R == 2 ? (nw >> 1) : (nw >> 5);\n  return t + (sh & 0x07800780u) + base2;\n}\n\ntemplate <int NT, int U, bool RAW>\nstruct Batch { uint4 pb[U][3]; uint4 rw[U][4]; uint4 xb[U][NT][2]; uint32_t bs[U]; };\n\ntemplate <int NT, int U, bool RAW>\n__device__ __forceinline__ void load_batch(Batch<NT, U, RAW>& B, int c, const uint4* Pg, const uint4* Rg,\n                                           const unsigned char* mg, const uint4* const (&xr)[NT], const bool (&xv)[NT]) {\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n    const int ch = c + u;\n    if (!RAW) {\n      const uint4* p = Pg + (size_t)ch * 96;\n      B.pb[u][0] = ldg_stream(p); B.pb[u][1] = ldg_stream(p + 32); B.pb[u][2] = ldg_stream(p + 64);\n      B.bs[u] = __ldg(mg + ch);\n    } else {\n      const uint4* r = Rg + (size_t)ch * 128;\n#pragma unroll\n      for (int s = 0; s < 4; ++s) B.rw[u][s] = ldg_stream(r + 32 * s);\n    }\n#pragma unroll\n    for (int j = 0; j < NT; ++j) {\n      if (xv[j]) { B.xb[u][j][0] = __ldg(xr[j] + ch * 8); B.xb[u][j][1] = __ldg(xr[j] + ch * 8 + 1); }\n      else { B.xb[u][j][0] = make_uint4(0, 0, 0, 0); B.xb[u][j][1] = make_uint4(0, 0, 0, 0); }\n    }\n  }\n}\n\ntemplate <int NT, int U, bool RAW>\n__device__ __forceinline__ void compute_batch(const Batch<NT, U, RAW>& B, int c, const uint4* Rg, float (&acc)[NT][4]) {\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n    uint32_t a[4][4];\n    if (RAW) {\n#pragma unroll\n      for (int s = 0; s < 4; ++s) { a[s][0] = B.rw[u][s].x; a[s][1] = B.rw[u][s].y; a[s][2] = B.rw[u][s].z; a[s][3] = B.rw[u][s].w; }\n    } else if (B.bs[u] == 255u) {\n      const uint4* r = Rg + (size_t)(c + u) * 128;\n#pragma unroll\n      for (int s = 0; s < 4; ++s) { uint4 v = ldg_stream(r + 32 * s); a[s][0] = v.x; a[s][1] = v.y; a[s][2] = v.z; a[s][3] = v.w; }\n    } else {\n      const uint32_t base2 = B.bs[u] * 0x00800080u;\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        const uint4& bp = (s < 2) ? B.pb[u][0] : B.pb[u][1];\n        const uint32_t bw0 = w4(bp, (s & 1) * 2), bw1 = w4(bp, (s & 1) * 2 + 1);\n        const uint32_t nw = w4(B.pb[u][2], s);\n        a[s][0] = dec<0>(bw0, nw, base2); a[s][1] = dec<1>(bw0, nw, base2);\n        a[s][2] = dec<2>(bw1, nw, base2); a[s][3] = dec<3>(bw1, nw, base2);\n      }\n    }\n#pragma unroll\n    for (int s = 0; s < 4; ++s)\n#pragma unroll\n      for (int j = 0; j < NT; ++j)\n        mma16816(acc[j], a[s][0], a[s][1], a[s][2], a[s][3], w4(B.xb[u][j][s >> 1], (s & 1) * 2), w4(B.xb[u][j][s >> 1], (s & 1) * 2 + 1));\n  }\n}\n\ntemplate <int NT, int WARPS, int S, int U, bool RAW, bool PF>\n__global__ void __launch_bounds__(WARPS * 32)\nlw12_kernel(const uint4* __restrict__ P, const uint4* __restrict__ Rw, const unsigned char* __restrict__ meta,\n            const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int M, int N, int K) {\n  __shared__ float red[WARPS][16][8 * NT + 1];\n  __shared__ float tot[16 * 8 * NT];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int rank = S > 1 ? (int)(blockIdx.x % S) : 0;\n  const int rb = blockIdx.x / S;\n  const int tok0 = blockIdx.y * (8 * NT);\n  const int CH = K >> 6;\n  const int per = CH / (S * WARPS);\n  const int c0 = (rank * WARPS + warp) * per;\n  float acc[NT][4];\n#pragma unroll\n  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;\n  const uint4* Pg = P + (size_t)rb * CH * 96 + lane;\n  const uint4* Rg = Rw + (size_t)rb * CH * 128 + lane;\n  const unsigned char* mg = meta + (size_t)rb * CH;\n  const uint4* xr[NT]; bool xv[NT];\n#pragma unroll\n  for (int j = 0; j < NT; ++j) {\n    int tok = tok0 + 8 * j + g; xv[j] = tok < M;\n    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? tok : 0) * K) + 2 * t;\n  }\n  if (PF) {\n    Batch<NT, U, RAW> b0, b1;\n    load_batch(b0, c0, Pg, Rg, mg, xr, xv);\n    int c = c0;\n    for (; c + 2 * U <= c0 + per; c += 2 * U) {\n      load_batch(b1, c + U, Pg, Rg, mg, xr, xv);\n      compute_batch(b0, c, Rg, acc);\n      if (c + 2 * U < c0 + per) load_batch(b0, c + 2 * U, Pg, Rg, mg, xr, xv);\n      compute_batch(b1, c + U, Rg, acc);\n    }\n    if (c < c0 + per) compute_batch(b0, c, Rg, acc);\n  } else {\n    for (int c = c0; c < c0 + per; c += U) {\n      Batch<NT, U, RAW> b0;\n      load_batch(b0, c, Pg, Rg, mg, xr, xv);\n      compute_batch(b0, c, Rg, acc);\n    }\n  }\n#pragma unroll\n  for (int j = 0; j < NT; ++j) {\n    const int col = 8 * j + 2 * t;\n    red[warp][g][col] = acc[j][0]; red[warp][g][col + 1] = acc[j][1];\n    red[warp][g + 8][col] = acc[j][2]; red[warp][g + 8][col + 1] = acc[j][3];\n  }\n  __syncthreads();\n  constexpr int OUT = 16 * 8 * NT;\n  for (int i = threadIdx.x; i < OUT; i += WARPS * 32) {\n    const int row = i / (8 * NT), col = i % (8 * NT);\n    float v = 0.f;\n#pragma unroll\n    for (int w = 0; w < WARPS; ++w) v += red[w][row][col];\n    tot[i] = v;\n  }\n  if (S > 1) {\n    cg::cluster_group cl = cg::this_cluster();\n    cl.sync();\n    constexpr int SHARE = (OUT + S - 1) / S;\n    for (int i = rank * SHARE + threadIdx.x; i < min(OUT, (rank + 1) * SHARE); i += WARPS * 32) {\n      float v = 0.f;\n#pragma unroll\n      for (int r = 0; r < S; ++r) v += cl.map_shared_rank(tot, r)[i];\n      const int row = i / (8 * NT), col = i % (8 * NT), tok = tok0 + col;\n      if (tok < M) y[(size_t)tok * N + rb * 16 + row] = __float2bfloat16(v);\n    }\n    cl.sync();\n  } else {\n    __syncthreads();\n    for (int i = threadIdx.x; i < OUT; i += WARPS * 32) {\n      const int row = i / (8 * NT), col = i % (8 * NT), tok = tok0 + col;\n      if (tok < M) y[(size_t)tok * N + rb * 16 + row] = __float2bfloat16(tot[i]);\n    }\n  }\n}\n\ntypedef void (*kfn_t)(const uint4*, const uint4*, const unsigned char*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int);\nstruct VInfo { kfn_t fn; int nt, warps, s, u, raw, pf; };\n#define V(NT, W, S, U, RAW, PF) {lw12_kernel<NT, W, S, U, RAW, PF>, NT, W, S, U, RAW, PF},\n#define VN(NT, W, S, U) V(NT, W, S, U, false, false)\n#define VBASE(NT) \\\n  VN(NT, 8, 1, 1) VN(NT, 8, 2, 1) VN(NT, 8, 4, 1) VN(NT, 8, 8, 1) VN(NT, 8, 1, 2) VN(NT, 8, 2, 2) \\\n  VN(NT, 16, 1, 1) VN(NT, 16, 2, 1) VN(NT, 16, 4, 1) VN(NT, 16, 1, 2) VN(NT, 16, 2, 2) \\\n  VN(NT, 4, 4, 1) VN(NT, 4, 8, 1) VN(NT, 4, 2, 1) VN(NT, 4, 1, 2) VN(NT, 4, 4, 2) VN(NT, 2, 4, 1) VN(NT, 2, 8, 1)\n#define VWIDE(NT) VN(NT, 32, 1, 1) VN(NT, 32, 2, 1) VN(NT, 32, 1, 2) VN(NT, 24, 1, 1)\nstatic const VInfo VARS[] = { V(1, 8, 1, 1, false, false) V(1, 8, 4, 1, false, false) V(1, 16, 1, 1, false, false) V(2, 8, 1, 1, false, false) V(2, 16, 1, 1, false, false) V(2, 4, 4, 2, false, false) V(4, 8, 1, 2, false, false) V(4, 4, 4, 1, false, false) };\nstatic const int NVARS = sizeof(VARS) / sizeof(VARS[0]);\n\nextern "C" int lw12_nvars() { return NVARS; }\nextern "C" int lw12_info(int v, int* out) {\n  if (v < 0 || v >= NVARS) return -1;\n  out[5] = VARS[v].pf;\n  out[0] = VARS[v].nt; out[1] = VARS[v].warps; out[2] = VARS[v].s; out[3] = VARS[v].u; out[4] = VARS[v].raw; return 0;\n}\nextern "C" int lw12_launch(int v, const void* P, const void* R, const void* meta, const void* x, void* y,\n                           int M, int N, int K, void* stream) {\n  if (v < 0 || v >= NVARS) return -1;\n  const VInfo& vi = VARS[v];\n  const int CH = K / 64;\n  if (N % 16 || K % 64 || CH % (vi.s * vi.warps) || (CH / (vi.s * vi.warps)) % vi.u) return -2;\n  if (vi.pf && CH / (vi.s * vi.warps) < 2 * vi.u) return -3;\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((N / 16) * vi.s, (M + 8 * vi.nt - 1) / (8 * vi.nt), 1);\n  cfg.blockDim = dim3(vi.warps * 32, 1, 1);\n  cfg.stream = (cudaStream_t)stream;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = vi.s; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  cudaError_t e = cudaLaunchKernelEx(&cfg, vi.fn, (const uint4*)P, (const uint4*)R, (const unsigned char*)meta,\n                                     (const __nv_bfloat16*)x, (__nv_bfloat16*)y, M, N, K);\n  return e == cudaSuccess ? 0 : 1000 + (int)e;\n}\n'
_LW12_PACK = '"""Lossless 12-bit packing of a BF16 weight [N, K] into lane fragment order (see lossless12.cu)."""\nimport torch\n\n\ndef _index(device):\n    l = torch.arange(32, device=device).view(32, 1, 1, 1)\n    s = torch.arange(4, device=device).view(1, 4, 1, 1)\n    r = torch.arange(4, device=device).view(1, 1, 4, 1)\n    h = torch.arange(2, device=device).view(1, 1, 1, 2)\n    g, t = l // 4, l % 4\n    row = (g + 8 * (r & 1)).expand(32, 4, 4, 2)\n    kk = (16 * t + 4 * s + 2 * (r >> 1) + h).expand(32, 4, 4, 2)\n    return row.reshape(-1), kk.reshape(-1)  # order (lane, s, r, h)\n\n\ndef pack(w):\n    n, k = w.shape\n    assert w.dtype == torch.bfloat16 and n % 16 == 0 and k % 64 == 0\n    rb, ch = n // 16, k // 64\n    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF\n    tiles = bits.view(rb, 16, ch, 64).permute(0, 2, 1, 3)  # [rb, ch, 16, 64]\n    row, kk = _index(w.device)\n    v = tiles[:, :, row, kk].view(rb, ch, 32, 32)  # [rb, ch, lane, value v = s*8 + r*2 + h]\n    exp = (v >> 7) & 0xFF\n    mx = exp.amax(dim=(2, 3))\n    mn = exp.amin(dim=(2, 3))\n    base = (mx - 15).clamp(min=0)\n    flagged = mn < base\n    meta = torch.where(flagged, torch.full_like(base, 255), base).to(torch.uint8)\n    e = (exp - base[:, :, None, None]).clamp(0, 15)\n    byte = ((v >> 8) & 0x80) | (v & 0x7F)\n    e6 = e.view(rb, ch, 32, 4, 4, 2)  # s, r, h\n    shifts = torch.tensor([0, 4, 8, 12], device=w.device, dtype=torch.int32).view(1, 1, 1, 1, 4)\n    nib = ((e6[..., 0] << shifts) | (e6[..., 1] << (shifts + 16))).sum(dim=4)  # [rb, ch, 32, 4]\n    nib_bytes = nib.to(torch.int64).view(-1, 1) >> torch.tensor([0, 8, 16, 24], device=w.device)\n    nib_bytes = (nib_bytes & 0xFF).to(torch.uint8).view(rb, ch, 32, 16)\n    byte8 = byte.to(torch.uint8)\n    P = torch.stack((byte8[..., :16], byte8[..., 16:], nib_bytes), dim=2).contiguous()  # [rb, ch, 3, 32, 16]\n    raw16 = v.to(torch.int16).view(torch.uint8).view(rb, ch, 32, 4, 16)  # lane: 64 B = 4 uint4 by step\n    R = raw16.permute(0, 1, 3, 2, 4).contiguous()  # [rb, ch, s, lane, 16]\n    return dict(P=P, R=R, meta=meta.contiguous(), flagged_fraction=float(flagged.float().mean()))\n\n\ndef unpack_reference(packed, n, k):\n    """Pure tensor decode mirroring the CUDA bit operations; returns BF16 [N, K]."""\n    P, meta = packed["P"], packed["meta"].to(torch.int64)\n    rb, ch = n // 16, k // 64\n    byte = torch.cat((P[:, :, 0], P[:, :, 1]), dim=-1).to(torch.int64)  # [rb, ch, 32, 32]\n    nibw = P[:, :, 2].to(torch.int64).view(rb, ch, 32, 4, 4)\n    nibw = (nibw << torch.tensor([0, 8, 16, 24], device=P.device)).sum(-1)  # [rb, ch, 32, s]\n    vv = torch.arange(32, device=P.device)\n    s, r, h = vv // 8, (vv // 2) % 4, vv % 2\n    e = (nibw[:, :, :, s] >> (4 * r + 16 * h)) & 0xF\n    sign = (byte & 0x80) << 8\n    bits = sign | (byte & 0x7F) | ((e + meta[:, :, None, None]) << 7)\n    rawv = packed["R"].permute(0, 1, 3, 2, 4).contiguous().view(torch.int16).to(torch.int64).view(rb, ch, 32, 32) & 0xFFFF\n    bits = torch.where((meta == 255)[:, :, None, None], rawv, bits)\n    out = torch.empty(rb, ch, 16, 64, dtype=torch.int64, device=P.device)\n    row, kk = _index(P.device)\n    out[:, :, row, kk] = bits.view(rb, ch, -1)\n    out = out.permute(0, 2, 1, 3).reshape(n, k)\n    return out.to(torch.int32).to(torch.int16).view(torch.bfloat16)\n'
# Lossless 12-bit BF16 weight path (fragment-ordered sign/mantissa bytes + exponent nibbles, exact).
# The builder embeds _LW12_SOURCE, _LW12_PACK and _LW12_CHOICES immediately above this.
_prepare032 = prepare
_kernel032 = kernel_fn
_LW12_LIB = None
_LW12_NS = {}
exec(_LW12_PACK, _LW12_NS)


_LW12_CPP = r"""
extern "C" int lw12_launch(int v, const void* P, const void* R, const void* meta,
                           const void* x, void* y, int M, int N, int K, void* stream);

inline int64_t lw12_call(int64_t v, int64_t P, int64_t R, int64_t meta, int64_t x, int64_t y,
                         int64_t M, int64_t N, int64_t K, int64_t stream) {
    return (int64_t)lw12_launch((int)v, (const void*)P, (const void*)R, (const void*)meta,
                                (const void*)x, (void*)y, (int)M, (int)N, (int)K, (void*)stream);
}
"""


def _lw12_library():
    global _LW12_LIB
    if _LW12_LIB is not None:
        return _LW12_LIB
    from torch.utils.cpp_extension import load_inline as _li
    mod = _li(
        name="muse_lossless12_c037n", cpp_sources=_LW12_CPP, cuda_sources=_LW12_SOURCE,
        functions=["lw12_call"], extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        with_cuda=True, verbose=False,
    )
    _LW12_LIB = mod
    return mod


class _Lw12Plan:
    def __init__(self, lib, packed, n, k, m, variant):
        self.lib, self.p, self.n, self.k, self.m, self.variant = lib, packed, n, k, m, variant
        self.device = packed["P"].device

    def __call__(self, x):
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        rc = self.lib.lw12_call(self.variant, self.p["P"].data_ptr(), self.p["R"].data_ptr(),
                                self.p["meta"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                self.m, self.n, self.k, torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError("lossless12 launch failed: " + str(rc))
        return out


def _lw12_check(plan, w, generator):
    """Numerical gate on synthetic activations: relative L2 and an exact probe row."""
    a = torch.randn((plan.m, plan.k), device=w.device, dtype=torch.bfloat16, generator=generator)
    a[0].zero_()
    a[0, 7] = 16.0
    actual = plan(a).float()
    expected = (a.double() @ w.double().T).to(torch.bfloat16).float()  # BF16-rounded, as the reference is
    rel =((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    rows = (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-20)
    probe_exact = torch.equal(actual[0], (16.0 * w[:, 7].float()).to(torch.bfloat16).float())
    return rel <= 1e-3 and rows.max().item() <= 5e-3 and probe_exact


# lw12 variant per (layer, m), from the judge's own prepare-time timings (checks 47f05a78 and 3ac49120): a fixed
# table keeps the mix stable run to run instead of re-deciding near a 3% threshold. pooler 1/8/16 and qkv 8 win
# 10-20%, unpooler 16 about 8%, qkv 1 and 16 about 2%. m=32 and above stay on the 032 path, where lw12 loses.
# 053: empty. Every shape lw12 planned is served by lw14, bal14 or v18, and its build cost 80+ s of prepare time.
_LW12_TABLE = {}


def prepare(weights):
    started = time.monotonic()
    state = _prepare032(weights)
    state["lw12"] = {}
    state["lw12_unavailable"] = {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    with torch.cuda.device(device):
        try:
            if not _LW12_TABLE:
                return state
            lib = _lw12_library()
        except Exception as exc:
            state["lw12_unavailable"]["compile"] = str(exc)
            print("lw12 compile failed", str(exc)[-3000:], flush=True)
            return state
        generator = torch.Generator(device=device).manual_seed(2041)
        packed = {}
        for (layer, m), variant in _LW12_TABLE.items():
            key = f"{layer}:{m}"
            try:
                n = 1024 if layer == "unpooler" and m <= 8 else weights[layer].shape[0]
                w = weights[layer][:n].contiguous()
                if (layer, n) not in packed:
                    p = _LW12_NS["pack"](w)
                    exact = _LW12_NS["unpack_reference"](p, *w.shape)
                    if not torch.equal(exact.view(torch.int16), w.view(torch.int16)):
                        raise RuntimeError("lossless12 packing is not exact")
                    del exact
                    packed[(layer, n)] = {k2: p[k2] for k2 in ("P", "R", "meta")}
                plan = _Lw12Plan(lib, packed[(layer, n)], n, w.shape[1], m, variant)
                if not _lw12_check(plan, w, generator):
                    raise RuntimeError("numerical check failed")
                state["lw12"][(layer, m)] = plan
            except Exception as exc:
                state["lw12_unavailable"][key] = str(exc)
        torch.cuda.synchronize(device)
    print("lw12 plans", sorted(state["lw12"].keys()), "unavailable", {k: v[-400:] for k, v in state["lw12_unavailable"].items()}, "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    plan = state.get("lw12", {}).get((data["config"]["layer"], x.shape[0]))
    if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.dim() == 2 and x.shape[1] == plan.k
            and x.device == plan.device and data["config"]["n"] == plan.n):
        with torch.cuda.device(x.device):
            return plan(x)
    return _kernel032(data, state)

# torch.mm (SGLang's own path) where it beat the cuBLASLt plan on both Modal and the judge: qkv_gate at m=256.
_TORCH_MM = {("qkv_gate", 256)}
_kernel_prev = kernel_fn


def kernel_fn(data, state):
    x = data["x"]
    layer = data["config"]["layer"]
    if (layer, x.shape[0]) in _TORCH_MM and data["config"]["n"] == state[layer].shape[0]:
        return x @ state[layer].T
    return _kernel_prev(data, state)


# ---------------------------------------------------------------------------------------------------------------
# 038: lw14 small-m projections. The kernel design (12-bit weights streamed in grid step-major mma A-fragment order,
# per-warp escape lists patched in registers, compile-time launch shapes, st.async push reduction into the cluster
# leader, and the per-shape launch configurations) follows the v18s kernel of
# github.com/NathenFernandes/muse-bf16-proj (MIT License, Copyright (c) 2026 Nathen Fernandes); the code below is a
# reimplementation for this submission. Each (layer, m) in _LW14_TABLE won a paired cold-L2 CUDA-graph A/B against
# 037n on Modal H200 (1.04-1.13x); a 13th field compiles m in (044). Shapes without a verified plan fall back to 037n.
_LW14_SOURCE = r"""
// lw14: small-m BF16 projection GEMV, a reimplementation of the architecture of the "v18s" kernel in
// github.com/NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026 Nathen Fernandes), written for this project.
// Structure followed: per-CTA WR row-warps x WK k-warps, RT 16-row tiles per warp, a grid of GX x S CTAs (S splits K,
// optionally as a cluster), weights pre-arranged in grid step-major order (at step s every warp reads its unit from one
// contiguous block), ST units of weights and x fragments in flight per warp with an order point after each load batch,
// mma.sync m16n8k16 with weights as A, and partial sums reduced over WK in shared memory and over S through DSMEM.
// Formats: FMT 1 = 12-bit (low byte + 4-bit code indexing an 8-entry high-byte table, signs in the nibble bit-3
// slots; out-of-table values fixed by an epilogue correction list), FMT 0 = BF16 pre-arranged in A-fragment order.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace l14 {

__device__ __forceinline__ int4 ldw(const int4* p) {
  int4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }
__device__ __forceinline__ void order_point(int m, void* p) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
}
// decode5 packing (OPT 8): value q's 3-bit index and sign share one byte (index at bits 8q' .. 8q'+2, sign at
// bit 8q'+7, q' = q for q < 4; values 4-7 sit 4 bits higher and are rotated down), T0 = base * 0x01010101.
__device__ __forceinline__ void dec5(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t hA = (C & 0x87878787u) + T0, hB = (r & 0x87878787u) + T0;
  a[0] = prmt(L0, hA, 0x5140u); a[1] = prmt(L0, hA, 0x7362u);
  a[2] = prmt(L1, hB, 0x5140u); a[3] = prmt(L1, hB, 0x7362u);
}
__device__ __forceinline__ void dec8(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hA = prmt(T0, T1, cm), hB = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hA, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hA, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hB, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hB, 0x7362u) | (C & 0x80008000u);
}
struct Patch { const int* rp; const int* pc; const float2* pv; const uint32_t* esc; };
// Escape entry (per warp, up to 32, sorted by seq): seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of
// the high byte's exponent bits; patched into the decoded A registers before the mma.
__device__ __forceinline__ void patch16(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u, xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d;
}
__device__ __forceinline__ void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void wait_bar(uint32_t bar) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                 " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
}
__device__ __forceinline__ float fix(float v, const Patch& pt, const __nv_bfloat16* __restrict__ x, int tok, int row, int K) {
  if (!pt.rp) return v;
  const int p0 = __ldg(pt.rp + row), p1 = __ldg(pt.rp + row + 1);
  for (int p = p0; p < p1; ++p) {
    const float xv = __bfloat162float(x[(size_t)tok * K + __ldg(pt.pc + p)]);
    const float2 wr = __ldg(pt.pv + p);
    v = fmaf(-wr.x, xv, v);
    v = fmaf(wr.y, xv, v);
  }
  return v;
}

template <int FMT> struct Fmt;
template <> struct Fmt<0> { static constexpr int NL = 4; };
template <> struct Fmt<1> { static constexpr int NL = 3; };

// grid (GX, S); cluster (1, S, 1) when S > 1. KU units per warp; C = S * WK * KU chunks of 64 k.
// CKU/CS/CGX/CK: compile-time KU, S, GX, K (0 = runtime). OPT 2: x loaded at use, OPT 4: no order points.
// RED 2 (S > 1): partials pushed with st.async into the cluster leader, completion counted on an mbarrier.
// OPT 8: decode5 packing; 16: __launch_bounds__ min 2 blocks; 32 / 64: cp.async shared-memory weight ring of depth 1 / 2
// (placed after the reduction buffers).
// CM: compile-time m (0 = runtime).
template <int FMT, int MT, int RT, int ST, int WR, int WK, int CKU, int CS, int CGX, int CK, int OPT, int RED, int CM>
__global__ void __launch_bounds__(WR * WK * 32, (OPT & 16) ? 2 : 1)
kern(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m_arg, int N, int K_arg,
     int KU_arg, uint32_t T0, uint32_t T1, Patch pt) {
  const int KU = CKU ? CKU : KU_arg, K = CK ? CK : K_arg, m = CM ? CM : m_arg;
  constexpr int NL = Fmt<FMT>::NL, NW = WR * WK, NT = NW * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int GX = CGX ? CGX : gridDim.x, S = CS ? CS : gridDim.y;
  const int G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  // RED 2: every warp pushes its partials to rank 0, which reduces and stores all outputs. RED 5 (owner): each CTA sums
  // its WK warps in shared memory, then pushes every slot to the rank owning it; each rank stores 1/S of the outputs.
  constexpr bool PUSH = RED == 2 || RED == 5;
  const int TV = min(4 * MT, (m + 1) >> 1);
  const int NIc = WR * RT * TV * 8, OWN = (NIc + S - 1) / S;
  __shared__ __align__(8) uint64_t s_bar;
  const uint32_t bar = smem_u32(&s_bar);
  uint32_t rank = 0;
  if constexpr (PUSH) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if ((RED == 5 || rank == 0) && tid == 0) {
      const int owned = max(0, min(OWN, NIc - (int)rank * OWN));
      const uint32_t bytes = RED == 5 ? (uint32_t)(S * owned * 16) : (uint32_t)((S - 1) * NW * RT * TV * 128);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const bool ESC = FMT == 1 && pt.esc != nullptr;
  uint32_t my_e = ESC ? __ldg(pt.esc + (size_t)gw * 32 + lane) : 0xFFFFFFFFu;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  const int row0 = blockIdx.x * WR * RT * 16;
  constexpr int CP = (OPT & 64) ? 2 : (OPT & 32) ? 1 : 0;
  int4* ring = nullptr;
  if constexpr (CP > 0) {
    constexpr int nic = WR * RT * 4 * MT * 8;
    const int redb = RED == 2 ? S * WK * nic * 16 : RED == 5 ? (S * ((nic + S - 1) / S) + WK * nic) * 16
                              : (WK * WR * RT * MT * 32 + (S > 1 ? WR * RT * MT * 32 : 0)) * 16;
    ring = reinterpret_cast<int4*>(smem + redb);
  }
  auto stage = [&](int slot, int si) {
    if (si < KU) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = smem_u32(ring + (((slot * NW + warp) * RT + j) * NL + l) * 32 + lane);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(wq + (size_t)si * sstride + (j * NL + l) * 32) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int q = 0; q < CP; ++q) stage(q, q);
  }
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    }
    if constexpr (!(OPT & 2)) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = ldx(xp);
        xv[slot][n][1] = ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s)
    if (s < KU) load(s, s);
  if constexpr (!(OPT & 4)) order_point(m, out);
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n) acc[j][n][0] = acc[j][n][1] = acc[j][n][2] = acc[j][n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if (si >= KU) break;
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        if constexpr (OPT & 2) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          xv[s][n][0] = ldx(xp); xv[s][n][1] = ldx(xp + 8);
        }
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            int4& v = w[s][j][l];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(smem_u32(ring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane)) : "memory");
          }
        stage(si % CP, si + CP);
      }
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        if constexpr (FMT == 0) {
#pragma unroll
          for (int l = 0; l < 4; ++l) {
            A[j][4 * l] = (uint32_t)w[s][j][l].x; A[j][4 * l + 1] = (uint32_t)w[s][j][l].y;
            A[j][4 * l + 2] = (uint32_t)w[s][j][l].z; A[j][4 * l + 3] = (uint32_t)w[s][j][l].w;
          }
        } else {
          const int4* u = w[s][j];
          if constexpr (OPT & 8) {
            dec5(u[0].x, u[0].y, u[2].x, T0, A[j] + 0);
            dec5(u[0].z, u[0].w, u[2].y, T0, A[j] + 4);
            dec5(u[1].x, u[1].y, u[2].z, T0, A[j] + 8);
            dec5(u[1].z, u[1].w, u[2].w, T0, A[j] + 12);
          } else {
            dec8(u[0].x, u[0].y, u[2].x, T0, T1, A[j] + 0);
            dec8(u[0].z, u[0].w, u[2].y, T0, T1, A[j] + 4);
            dec8(u[1].x, u[1].y, u[2].z, T0, T1, A[j] + 8);
            dec8(u[1].z, u[1].w, u[2].w, T0, T1, A[j] + 12);
          }
        }
      }
      if (si + ST < KU) load(s, si + ST);
      if constexpr (!(OPT & 4)) order_point(m, out);
      if constexpr (FMT == 1) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const uint32_t useq = (uint32_t)(si * RT + j);
          while ((nxt >> 18) == useq) {
            if (lane == (int)((nxt >> 13) & 31u)) patch16(A[j], nxt);
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          }
        }
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) mma16816(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(fix(vv[c], pt, x, tok, row, K));
    }
  };
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
        emit(((wr * RT + j) * MT + n) * 32 + lane, make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]));
    return;
  }
  if constexpr (RED == 5) {
    const int t = lane & 3, g = lane >> 2;
    float4* recv = reinterpret_cast<float4*>(smem);
    float4* part = recv + S * ((WR * RT * 4 * MT * 8 + S - 1) / S);
    if (t < TV) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
          if (n * 4 + t < TV)
            part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
    }
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int idx = tid; idx < NIc; idx += NT) {
      float4 v = part[idx];
      for (int p = 1; p < WK; ++p) { const float4 u = part[(size_t)p * NIc + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int dst = idx / OWN;
      st_async4(mapa(smem_u32(recv + (size_t)rank * OWN + idx % OWN), dst), v, mapa(bar, dst));
    }
    const int owned = max(0, min(OWN, NIc - (int)rank * OWN));
    if (owned == 0) return;
    wait_bar(bar);
    for (int u = tid; u < owned; u += NT) {
      float4 v = recv[u];
      for (int r = 1; r < S; ++r) { const float4 z = recv[(size_t)r * OWN + u]; v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w; }
      const int idx = rank * OWN + u, gg = idx & 7, rest = idx >> 3, tt = rest % TV, tile = rest / TV;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 2 * tt + (c & 1), row = row0 + tile * 16 + gg + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(fix(vv[c], pt, x, tok, row, K));
      }
    }
    return;
  }
  if constexpr (PUSH) {
    const int t = lane & 3, g = lane >> 2;
    float4* recv = reinterpret_cast<float4*>(smem);
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (t < TV) {
      const uint32_t rbar = mapa(bar, 0);
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const int tn = n * 4 + t;
          if (tn < TV) {
            float4* dst = recv + (size_t)(rank * WK + wk) * NIc + ((wr * RT + j) * TV + tn) * 8 + g;
            const float4 v = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
            if (rank == 0) *dst = v;
            else st_async4(mapa(smem_u32(dst), 0), v, rbar);
          }
        }
    }
    if (rank != 0) return;
    __syncthreads();
    wait_bar(bar);
    for (int idx = tid; idx < NIc; idx += NT) {
      float4 v = recv[idx];
      for (int p = 1; p < S * WK; ++p) { const float4 u = recv[(size_t)p * NIc + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int gg = idx & 7, rest = idx >> 3, tt = rest % TV, tile = rest / TV;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 2 * tt + (c & 1), row = row0 + tile * 16 + gg + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(fix(vv[c], pt, x, tok, row, K));
      }
    }
    return;
  }
  constexpr int NI = WR * RT * MT * 32;  // float4 slots per k-warp
  float4* part = reinterpret_cast<float4*>(smem);
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[(size_t)wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
  __syncthreads();
  if (S == 1) {
    for (int idx = tid; idx < NI; idx += NT) {
      float4 v = part[idx];
      for (int p = 1; p < WK; ++p) { const float4 u = part[(size_t)p * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      emit(idx, v);
    }
    return;
  }
  float4* csum = part + (size_t)WK * NI;
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = part[idx];
    for (int p = 1; p < WK; ++p) { const float4 u = part[(size_t)p * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    csum[idx] = v;
  }
  cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
  cl.sync();
  const int rk = (int)cl.block_rank();
  const int per = (NI + S - 1) / S;
  const int e1 = min(NI, (rk + 1) * per);
  for (int idx = rk * per + tid; idx < e1; idx += NT) {
    float4 v = *cl.map_shared_rank(csum + idx, 0);
    for (int q = 1; q < S; ++q) { const float4 u = *cl.map_shared_rank(csum + idx, q); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    emit(idx, v);
  }
  cl.sync();
}

typedef void (*kfn_t)(const int4*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, uint32_t, uint32_t, Patch);
struct VInfo { kfn_t fn; int fmt, mt, rt, st, wr, wk, red, opt; };
#define V14M(FMT, MT, RT, ST, WR, WK, CKU, CS, CGX, CK, OPT, RED, CM) {kern<FMT, MT, RT, ST, WR, WK, CKU, CS, CGX, CK, OPT, RED, CM>, FMT, MT, RT, ST, WR, WK, RED, OPT},
#define V14(FMT, MT, RT, ST, WR, WK, CKU, CS, CGX, CK, OPT, RED) V14M(FMT, MT, RT, ST, WR, WK, CKU, CS, CGX, CK, OPT, RED, 0)
static const VInfo VARS[] = {
V14(1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0)
V14M(1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0, 8)
V14(1, 2, 1, 1, 2, 16, 8, 1, 128, 8192, 14, 0)
V14(1, 4, 1, 2, 1, 8, 16, 1, 256, 8192, 42, 0)
V14M(1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 1)
V14M(1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 8)
V14(1, 2, 1, 1, 2, 4, 4, 1, 256, 1024, 58, 0)
V14(1, 1, 1, 1, 1, 4, 8, 4, 144, 8192, 14, 2)
V14M(1, 1, 1, 2, 1, 16, 8, 1, 144, 8192, 58, 0, 8)
V14M(1, 2, 1, 1, 2, 16, 8, 1, 72, 8192, 14, 0, 16)
V14M(1, 1, 1, 2, 1, 16, 2, 2, 64, 4096, 10, 2, 8)
V14M(1, 4, 1, 1, 1, 4, 8, 4, 144, 8192, 10, 5, 32)
V14(1, 2, 1, 1, 4, 8, 8, 1, 128, 4096, 14, 0)
V14(1, 4, 1, 1, 2, 4, 16, 1, 256, 4096, 58, 0)
};
static const int NVARS = sizeof(VARS) / sizeof(VARS[0]);
}  // namespace l14

extern "C" int lw14_launch(int v, const void* wp, const void* x, void* out, int m, int N, int K, int KU, int S, uint32_t T0,
                           uint32_t T1, const void* rp, const void* pc, const void* pv, const void* esc, void* stream) {
  using namespace l14;
  if (v < 0 || v >= NVARS) return -1;
  const VInfo& vi = VARS[v];
  const int C = K / 64;
  if (N % (16 * vi.wr * vi.rt) || C != S * vi.wk * KU || m > 8 * vi.mt) return -2;
  const int NI = vi.wr * vi.rt * vi.mt * 32;
  const int cp = (vi.opt & 64) ? 2 : (vi.opt & 32) ? 1 : 0;
  const int nic = vi.wr * vi.rt * 4 * vi.mt * 8;
  const int smem = (vi.red == 2 ? S * vi.wk * nic * 16
                    : vi.red == 5 ? (S * ((nic + S - 1) / S) + vi.wk * nic) * 16 : (vi.wk * NI + (S > 1 ? NI : 0)) * 16)
                   + cp * vi.wr * vi.wk * vi.rt * (vi.fmt ? 3 : 4) * 512;
  if (vi.red && S == 1) return -3;
  Patch pt{(const int*)rp, (const int*)pc, (const float2*)pv, (const uint32_t*)esc};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (16 * vi.wr * vi.rt), S, 1);
  cfg.blockDim = dim3(vi.wr * vi.wk * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = S > 1 ? 1 : 0;
  if (smem > 48 * 1024 && cudaFuncSetAttribute(vi.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    cudaGetLastError(); return -4;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, vi.fn, (const int4*)wp, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, m, N, K, KU, T0, T1, pt);
  if (e != cudaSuccess) cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

"""
_LW14_CPP = r"""
#include <torch/extension.h>
extern "C" int lw14_launch(int, const void*, const void*, void*, int, int, int, int, int, uint32_t, uint32_t, const void*,
                           const void*, const void*, const void*, void*);
int64_t lw14_call(int64_t v, int64_t wp, int64_t x, int64_t y, int64_t m, int64_t N, int64_t K, int64_t KU, int64_t S,
                  int64_t T0, int64_t T1, int64_t esc, int64_t stream) {
  return lw14_launch((int)v, (const void*)wp, (const void*)x, (void*)y, (int)m, (int)N, (int)K, (int)KU, (int)S, (uint32_t)T0,
                     (uint32_t)T1, nullptr, nullptr, nullptr, (const void*)esc, (void*)stream);
}
"""
_LW14_TABLE = {('pooler', 1): ((1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0), (8, 1)), ('pooler', 8): ((1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0, 8), (8, 1)), ('pooler', 16): ((1, 2, 1, 1, 2, 16, 8, 1, 128, 8192, 14, 0), (8, 1)), ('pooler', 32): ((1, 4, 1, 2, 1, 8, 16, 1, 256, 8192, 42, 0), (16, 1)), ('o', 1): ((1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 1), (2, 1)), ('o', 8): ((1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 8), (2, 1)), ('o', 16): ((1, 2, 1, 1, 2, 4, 4, 1, 256, 1024, 58, 0), (4, 1)), ('qkv_gate', 1): ((1, 1, 1, 1, 1, 4, 8, 4, 144, 8192, 14, 2), (8, 4)), ('qkv_gate', 8): ((1, 1, 1, 2, 1, 16, 8, 1, 144, 8192, 58, 0, 8), (8, 1)), ('qkv_gate', 16): ((1, 2, 1, 1, 2, 16, 8, 1, 72, 8192, 14, 0, 16), (8, 1)), ('unpooler', 8): ((1, 1, 1, 2, 1, 16, 2, 2, 64, 4096, 10, 2, 8), (2, 2)), ('qkv_gate', 32): ((1, 4, 1, 1, 1, 4, 8, 4, 144, 8192, 10, 5, 32), (8, 4)), ('unpooler', 16): ((1, 2, 1, 1, 4, 8, 8, 1, 128, 4096, 14, 0), (8, 1)), ('unpooler', 32): ((1, 4, 1, 1, 2, 4, 16, 1, 256, 4096, 58, 0), (16, 1))}
_LW14_INSTS = [(1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0), (1, 1, 1, 2, 1, 16, 8, 1, 256, 8192, 58, 0, 8), (1, 2, 1, 1, 2, 16, 8, 1, 128, 8192, 14, 0), (1, 4, 1, 2, 1, 8, 16, 1, 256, 8192, 42, 0), (1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 1), (1, 1, 1, 2, 1, 8, 2, 1, 512, 1024, 58, 0, 8), (1, 2, 1, 1, 2, 4, 4, 1, 256, 1024, 58, 0), (1, 1, 1, 1, 1, 4, 8, 4, 144, 8192, 14, 2), (1, 1, 1, 2, 1, 16, 8, 1, 144, 8192, 58, 0, 8), (1, 2, 1, 1, 2, 16, 8, 1, 72, 8192, 14, 0, 16), (1, 1, 1, 2, 1, 16, 2, 2, 64, 4096, 10, 2, 8), (1, 4, 1, 1, 1, 4, 8, 4, 144, 8192, 10, 5, 32), (1, 2, 1, 1, 4, 8, 8, 1, 128, 4096, 14, 0), (1, 4, 1, 1, 2, 4, 16, 1, 256, 4096, 58, 0)]
_LW14_LIB = None

SIGN_SLOT = [3, 19, 7, 23, 11, 27, 15, 31]  # bit holding the sign of fragment value q (A register q // 2, half q % 2)


def _index(device, natural=False):
    l = torch.arange(32, device=device).view(32, 1, 1, 1)
    s = torch.arange(4, device=device).view(1, 4, 1, 1)
    r = torch.arange(4, device=device).view(1, 1, 4, 1)
    h = torch.arange(2, device=device).view(1, 1, 1, 2)
    g, t = l // 4, l % 4
    row = (g + 8 * (r & 1)).expand(32, 4, 4, 2)
    if natural:  # standard mma.sync A fragment order (k = 16 s + 8 (r >> 1) + 2 t + h), for wgmma register-A with B in smem
        kk = (16 * s + 8 * (r >> 1) + 2 * t + h).expand(32, 4, 4, 2)
    else:
        kk = (16 * t + 4 * s + 2 * (r >> 1) + h).expand(32, 4, 4, 2)  # lossless12's lane k order
    return row.reshape(-1), kk.reshape(-1)  # order (lane, s, q = 2r + h)


def pack(w, rt, dec5=False, natural=False):
    n, k = w.shape
    rb, ch = n // 16, k // 64
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    B = int(win.argmax())
    table = torch.arange(B, B + 8, dtype=torch.int64)
    T0 = int(sum(int(table[i]) << (8 * i) for i in range(4)))
    T1 = int(sum(int(table[4 + i]) << (8 * i) for i in range(4)))
    tiles = bits.view(rb, 16, ch, 64).permute(0, 2, 1, 3)
    row, kk = _index(dev, natural)
    v = tiles[:, :, row, kk].view(rb, ch, 32, 4, 8)  # [rb, ch, lane, s, q]
    vh = (v >> 8) & 0x7F
    inwin = (vh >= B) & (vh < B + 8)
    idx = torch.where(inwin, vh - B, torch.zeros_like(vh))
    sign = (v >> 15) & 1
    low = v & 0xFF
    qs = torch.arange(8, device=dev)
    if dec5:  # index and sign of a value share a byte; values 4-7 sit 4 bits higher (see lw14 dec5)
        nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev)
        pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev)
        C = ((idx << nib) | (sign << pos)).sum(dim=-1)
        T0 = B * 0x01010101
    else:
        C = ((idx << (4 * qs)) | (sign << torch.tensor(SIGN_SLOT, device=dev))).sum(dim=-1)  # [rb, ch, lane, s]
    L0 = (low[..., :4] << (8 * torch.arange(4, device=dev))).sum(-1)
    L1 = (low[..., 4:] << (8 * torch.arange(4, device=dev))).sum(-1)
    # planes per lane: uint4 #0 = (L0 s0, L1 s0, L0 s1, L1 s1), #1 = s2, s3, #2 = (C s0..s3)
    p0 = torch.stack((L0[..., 0], L1[..., 0], L0[..., 1], L1[..., 1]), -1)
    p1 = torch.stack((L0[..., 2], L1[..., 2], L0[..., 3], L1[..., 3]), -1)
    p2 = C
    planes = torch.stack((p0, p1, p2), dim=2)  # [rb, ch, 3, lane, 4 words]
    planes = torch.where(planes >= 2 ** 31, planes - 2 ** 32, planes).to(torch.int32)
    Wp = planes.view(rb // rt, rt, ch, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()  # [rg, ch, rt, 3, 32, 4]
    # decoded value and corrections
    dec = (sign << 15) | ((idx + B) << 8) | low
    wrong_mask = dec != v
    nz = torch.nonzero(wrong_mask)
    rbi, chi, lane, s, q = nz.unbind(1)
    r, hh = q // 2, q % 2
    g, t = lane // 4, lane % 4
    grow = rbi * 16 + g + 8 * (r & 1)
    gcol = chi * 64 + ((16 * s + 8 * (r >> 1) + 2 * t + hh) if natural else (16 * t + 4 * s + 2 * (r >> 1) + hh))
    esc_raw = (rbi, chi, lane, s, q, vh[rbi, chi, lane, s, q] ^ B)
    wrong = dec[rbi, chi, lane, s, q].to(torch.int16)
    right = v[rbi, chi, lane, s, q].to(torch.int16)
    order = torch.argsort(grow * k + gcol)
    grow, gcol = grow[order], gcol[order]
    pv = torch.stack((wrong[order].view(torch.bfloat16).float(), right[order].view(torch.bfloat16).float()), 1).contiguous()
    rp = torch.zeros(n + 1, dtype=torch.int32, device=dev)
    rp[1:] = torch.cumsum(torch.bincount(grow, minlength=n), 0).to(torch.int32)
    # exactness check: decode everything back to [n, k] and apply the corrections
    full = torch.empty(rb, ch, 16, 64, dtype=torch.int32, device=dev)
    full[:, :, row, kk] = dec.view(rb, ch, -1)
    full = full.permute(0, 2, 1, 3).reshape(n, k)
    full[grow, gcol] = pv[:, 1].to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    exact = torch.equal((full & 0xFFFF).to(torch.int16), w.view(torch.int16))
    return dict(W=Wp, units=planes.contiguous(), T0=T0, T1=T1, rp=rp, pc=gcol.to(torch.int32).contiguous(), pv=pv, exact=exact,
                patches=int(gcol.numel()), base=B, esc_raw=esc_raw)


def _lw14_units_bf16(w):
    """BF16 -> [R, C, 4 steps, 32 lanes, 4 words] in A-fragment order (FMT 0)."""
    n, k = w.shape
    rb, ch = n // 16, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    tiles = bits.view(rb, 16, ch, 64).permute(0, 2, 1, 3)
    row, kk = _index(w.device)
    v = tiles[:, :, row, kk].view(rb, ch, 32, 4, 8)
    pairs = v[..., 0::2] | (v[..., 1::2] << 16)
    pairs = torch.where(pairs >= 2 ** 31, pairs - 2 ** 32, pairs).to(torch.int32)
    return pairs.permute(0, 1, 3, 2, 4).contiguous()


def _lw14_stream(units, rt, wr, wk, ku, s):
    """Grid step-major order: stream[si][gw][j] = units[tile][chunk] for the launch geometry."""
    R, C = units.shape[:2]
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx, nw = R // (wr * rt), wr * wk
    G = gx * s * nw
    dev = units.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    tile = (bx * wr + warp % wr) * rt + j
    chunk = (by * wk + warp // wr) * ku + si
    flat = units.reshape(R * C, -1)
    return flat[(tile * C + chunk).reshape(-1)].contiguous()


def _lw14_escapes(raw, rt, wr, wk, ku, s, gx):
    """Per-warp escape lists (cap 32, sorted by seq) for the launch geometry, or None if a warp overflows."""
    rbi, chi, lane, st, q, xor7 = raw
    nw = wr * wk
    j, tw = rbi % rt, rbi // rt
    wr_, bx = tw % wr, tw // wr
    si, cw = chi % ku, chi // ku
    wk_, by = cw % wk, cw // wk
    gw = (by * gx + bx) * nw + wk_ * wr + wr_
    seq = si * rt + j
    e = (seq << 18) | (lane << 13) | ((4 * st + q // 2) << 8) | ((q % 2) << 7) | xor7
    G = gx * s * nw
    order = torch.argsort(gw * (1 << 20) + seq)
    gw, e = gw[order], e[order]
    cnt = torch.bincount(gw, minlength=G)
    if cnt.numel() and int(cnt.max()) > 32:
        return None
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(gw.numel(), device=gw.device) - start[gw]
    out = torch.full((G * 32,), -1, dtype=torch.int64, device=gw.device)
    out[gw * 32 + pos] = e
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous()


def _lw14_library():
    global _LW14_LIB
    if _LW14_LIB is None:
        from torch.utils.cpp_extension import load_inline as _li
        _LW14_LIB = _li(name="muse_lw14_c038", cpp_sources=_LW14_CPP, cuda_sources=_LW14_SOURCE, functions=["lw14_call"],
                        extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                        with_cuda=True, verbose=False)
    return _LW14_LIB


class _Lw14Plan:
    def __init__(self, lib, variant, stream, esc, t0, t1, n, k, m, ku, s):
        self.lib, self.variant, self.stream, self.esc = lib, variant, stream, esc
        self.t0, self.t1, self.n, self.k, self.m, self.ku, self.s = t0, t1, n, k, m, ku, s
        self.device = stream.device

    def __call__(self, x):
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        rc = self.lib.lw14_call(self.variant, self.stream.data_ptr(), x.data_ptr(), out.data_ptr(), self.m, self.n, self.k,
                                self.ku, self.s, self.t0, self.t1, self.esc.data_ptr() if self.esc is not None else 0,
                                torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError("lw14 launch failed: " + str(rc))
        return out


_prepare037 = prepare
_kernel037 = kernel_fn


def prepare(weights):
    state = _prepare037(weights)
    state["lw14"], state["lw14_unavailable"] = {}, {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    started = time.monotonic()
    with torch.cuda.device(device):
        try:
            lib = _lw14_library()
        except Exception as exc:
            state["lw14_unavailable"]["compile"] = str(exc)[-2000:]
            print("lw14 compile failed", str(exc)[-3000:], flush=True)
            return state
        generator = torch.Generator(device=device).manual_seed(3803)
        packs = {}
        for (layer, m), (inst, (ku, s)) in _LW14_TABLE.items():
            try:
                fmt = inst[0]
                n = 1024 if layer == "unpooler" and m <= 8 else weights[layer].shape[0]
                w = weights[layer][:n].contiguous()
                k = w.shape[1]
                key = (layer, n, fmt, bool(inst[10] & 8))
                if key not in packs:
                    if fmt == 1:
                        p = pack(w, 1, dec5=key[3])
                        if not p["exact"]:
                            raise RuntimeError("12-bit packing is not exact")
                        packs[key] = dict(units=p["units"], raw=p["esc_raw"], T0=p["T0"], T1=p["T1"])
                    else:
                        packs[key] = dict(units=_lw14_units_bf16(w), raw=None, T0=0, T1=0)
                pk = packs[key]
                wr, wk = inst[4], inst[5]
                stream = _lw14_stream(pk["units"], 1, wr, wk, ku, s)
                if stream is None:
                    raise RuntimeError("geometry")
                esc = None
                if fmt == 1:
                    esc = _lw14_escapes(pk["raw"], 1, wr, wk, ku, s, n // (16 * wr))
                    if esc is None:
                        raise RuntimeError("escape list overflow")
                plan = _Lw14Plan(lib, _LW14_INSTS.index(inst), stream, esc, pk["T0"], pk["T1"], n, k, m, ku, s)
                if not _lw12_check(plan, w, generator):
                    raise RuntimeError("numerical check failed")
                state["lw14"][(layer, m)] = plan
            except Exception as exc:
                state["lw14_unavailable"][f"{layer}:{m}"] = str(exc)[-400:]
        del packs
        torch.cuda.synchronize(device)
    print("lw14 plans", sorted(state["lw14"].keys()), "unavailable", state["lw14_unavailable"],
          "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    plan = state.get("lw14", {}).get((data["config"]["layer"], x.shape[0]))
    if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.shape[1] == plan.k and x.device == plan.device and data["config"]["n"] == plan.n):
        with torch.cuda.device(x.device):
            return plan(x)
    return _kernel037(data, state)


# ---------------------------------------------------------------------------------------------------------------
# att_rt2 (2026-10-31): every router weight load (rt14 small LDG, rt14 wide weight TMA, rgemv W) carries an L2::cache_hint evict_last
# policy so the 8.4 MB weight copies survive the harness's read-only flush between calls (evict_last allowed by the 2026-10-31 rule
# update). No state is carried across calls; x and outputs keep the default policy (evict_last on x measured slower).
# 040: rt14 router kernels (fp32 router weights as the rules-permitted BF16 hi + lo pair, fp32 accumulation). The
# designs follow the "routertail" (small m) and "routerwide" (m 128/256) kernels of
# github.com/NathenFernandes/muse-bf16-proj (MIT License, Copyright (c) 2026 Nathen Fernandes); the code below is a
# reimplementation. Each m won a paired cold-L2 CUDA-graph A/B against 038 on Modal H200 (1.06-1.19x).
_RT14_SOURCE = r"""
// rt14: router (fp32 weights [256, 8192] as a BF16 hi + lo pair, fp32 accumulation) for small m. Design follows the
// "routertail" kernel of github.com/NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026 Nathen Fernandes),
// reimplemented here: 16 row tiles x S split-K ranks (one cluster of S per row tile), WK warps per CTA, every load
// issued up front (KU = 128 / (S * WK) k-units per warp, hi and lo fragments in mma A order), mma.sync m16n8k16,
// the WK partials summed in shared memory, then each CTA's sums pushed with st.async to P owner ranks that finish
// the reduction and store fp32.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace rt14 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void push4(uint32_t d, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void wait0(uint32_t bar) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra W; }"
               ::"r"(bar) : "memory");
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// wp: int4 [KU][16 * S * WK warps][8: hi s0..s3, lo s0..s3][32 lanes]; warp gw = (rank * 16 + tile) * WK + warp
template <int MT, int S, int WK, int P>
__global__ void __launch_bounds__(WK * 32) small(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                 float* __restrict__ out, int m) {
  constexpr int KU = 128 / (S * WK), NI = MT * 32, OWN = NI / P;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv = reinterpret_cast<float4*>(sm);
  float4* part = recv + S * OWN;
  const uint32_t bar = smem_u32(part + WK * NI);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x % S, tile = blockIdx.x / S;
  const int gw = (rank * 16 + tile) * WK + warp;
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  int4 w[KU][8];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int k = 0; k < KU; ++k) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int4* p = wp + ((size_t)(k * 16 * S * WK + gw) * 8 + j) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;"
                   : "=r"(w[k][j].x), "=r"(w[k][j].y), "=r"(w[k][j].z), "=r"(w[k][j].w) : "l"(p), "l"(pol));
    }
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* p = x + (size_t)min(n * 8 + (lane >> 2), m - 1) * 8192 + ((rank * WK + warp) * KU + k) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; ++h)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(xv[k][n][h].x), "=r"(xv[k][n][h].y), "=r"(xv[k][n][h].z), "=r"(xv[k][n][h].w) : "l"(p + h * 8));
    }
  }
  if (rank < P && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(S * OWN * 16) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float c[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
#pragma unroll
  for (int k = 0; k < KU; ++k)
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const uint32_t b[8] = {xv[k][n][0].x, xv[k][n][0].y, xv[k][n][0].z, xv[k][n][0].w,
                             xv[k][n][1].x, xv[k][n][1].y, xv[k][n][1].z, xv[k][n][1].w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int4 a = w[k][j];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[2 * (j & 3)]), "r"(b[2 * (j & 3) + 1]));
      }
    }
#pragma unroll
  for (int n = 0; n < MT; ++n) part[warp * NI + n * 32 + lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < NI) {
    float4 v = part[tid];
#pragma unroll
    for (int k = 1; k < WK; ++k) add4(v, part[k * NI + tid]);
    const int dst = tid / OWN, local = tid % OWN;
    push4(mapa(smem_u32(recv + rank * OWN + local), dst), v, mapa(bar, dst));
  }
  if (rank < P && tid < OWN) {
    wait0(bar);
    float4 v = recv[tid];
#pragma unroll
    for (int k = 1; k < S; ++k) add4(v, recv[k * OWN + tid]);
    const int s = rank * OWN + tid, ln = s & 31, tok = (s >> 5) * 8 + (ln & 3) * 2, row = tile * 16 + (ln >> 2);
    if (tok < m) { out[tok * 256 + row] = v.x; out[tok * 256 + row + 8] = v.z; }
    if (tok + 1 < m) { out[(tok + 1) * 256 + row] = v.y; out[(tok + 1) * 256 + row + 8] = v.w; }
  }
}

typedef void (*sfn_t)(const int4*, const __nv_bfloat16*, float*, int);
struct SInfo { sfn_t fn; int mt, s, wk, p; };
#define RT14S(MT, S, WK, P) {small<MT, S, WK, P>, MT, S, WK, P},
static const SInfo SV[] = {
RT14S(1, 4, 16, 4)
RT14S(2, 8, 16, 8)
RT14S(4, 16, 8, 4)
};
}  // namespace rt14

namespace rt14 {

// ---- wide (m = 64..256): the "routerwide" design of the same repository, reimplemented. TMA brings, per k-chunk of
// 64, a [hi; lo] block of NR weight rows and a TM-token x tile (128B swizzle) into an ST-stage ring; one warpgroup
// runs wgmma. SW 1: weights are A (m64, both halves into one accumulator), tokens are B (n = BN). SW 0: x is A
// (64 tokens), the stacked [hi; lo] weights are B (n128), and the halves are summed after the loop. S split-K CTAs
// form a cluster; every CTA pushes each float4 of its tile to the owner rank (st.async + mbarrier), owners store.
__device__ __forceinline__ void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tm, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2dp(uint32_t dst, const void* tm, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
#define WG_ACC32(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
  "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), \
  "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
__device__ __forceinline__ void wg64(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;"
               : WG_ACC32(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wg128(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "
               "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, "
               "%56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;"
               : WG_ACC32(d), WG_ACC32((d + 32)) : "l"(a), "l"(b));
}

// weights: TMA map over [16 * 128 * 2 * 4 ... ] rows of 64 k: row ((rb * 128 + kc) * 2 + h) * 64 + r for 64-row blocks.
template <int SW, int S, int ST, int PROD>
__global__ void __launch_bounds__((PROD & 1) ? 256 : 128) wide(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                                                        float* __restrict__ out, int m) {
  constexpr int NR = 64, TM = 64, WB = NR * 128, XB = TM * 128, SB = 2 * WB + XB;
  constexpr int NACC = SW ? 32 : 64, NV = 64 * 64 / 4, OWN = NV / S, IT = 128 / S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31;
  const int rank = blockIdx.x % S, rb = blockIdx.x / S, tok = blockIdx.y * TM;
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  const uint32_t base = (smem_u32(sm) + 1023) & ~1023u;
  unsigned char* smb = sm + (base - smem_u32(sm));
  const uint32_t full = base + ST * SB, empty = full + ST * 8, rbar = empty + ST * 8, recv = rbar + 16;
  const int kb = rank * IT;
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = full + st * 8, d = base + st * SB;
    mbar_expect(b, SB);
    tma2dp(d, &tw, 0, ((rb * 128 + kb + i) * 2) * NR, b, pol);
    tma2d(d + 2 * WB, &tx, (kb + i) * 64, tok, b);
  };
  const int ptid = (PROD & 1) ? 128 : 0;
  if (tid == ptid) {
    for (int i = 0; i < ST; ++i) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, 4); }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(rbar, (S - 1) * OWN * 16);
    for (int i = 0; i < ST && i < IT; ++i) load(i);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if ((PROD & 1) && tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < IT; ++i) { mbar_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1); load(i); }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float acc[NACC];
#pragma unroll
  for (int j = 0; j < NACC; ++j) acc[j] = 0.f;
#pragma unroll 1
  for (int i = 0; i < IT; ++i) {
    const int st = i % ST;
    mbar_wait(full + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + 2 * WB;
#pragma unroll
    for (int j = 0; j < NACC; ++j) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint64_t dx = desc128(x + q * 32), dh = desc128(w + q * 32), dl = desc128(w + WB + q * 32);
      if constexpr (SW) { wg64(acc, dh, dx); wg64(acc, dl, dx); }
      else wg128(acc, dx, dh);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // LAG (PROD bit 1): keep one wgmma group in flight and release the previous stage instead of this one.
    if constexpr (PROD & 2) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < NACC; ++j) asm volatile("" : "+f"(acc[j])::"memory");
    const int rel = (PROD & 2) ? i - 1 : i;
    if (rel >= 0 && rel + ST < IT) {
      if constexpr (PROD & 1) {
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + (rel % ST) * 8) : "memory");
      } else {
        if (tid == 0) load(rel + ST);
      }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NACC; ++j) asm volatile("" : "+f"(acc[j])::"memory");
  if constexpr (!SW) {
#pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] += acc[j + 32];
  }
  auto emit = [&](int v, float4 z) {
    const int t = v & 127, j = v >> 7, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int a = ar + (c >> 1) * 8, b = bc + (c & 1);
      const int tr = tok + (SW ? b : a), wc = rb * NR + (SW ? a : b);
      if (tr < m) out[(size_t)tr * 256 + wc] = vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
    const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t addr = recv + (rank * OWN + local) * 16;
    if (dst == rank) *reinterpret_cast<float4*>(smb + (addr - base)) = val;
    else push4(mapa(addr, dst), val, mapa(rbar, dst));
  }
  if constexpr (PROD & 1) asm volatile("bar.sync 1, 128;" ::: "memory"); else __syncthreads();
  mbar_wait(rbar, 0);
  for (int t = tid; t < OWN; t += 128) {
    float4 sum = *reinterpret_cast<const float4*>(smb + (recv - base) + t * 16);
    for (int r = 1; r < S; ++r) add4(sum, *reinterpret_cast<const float4*>(smb + (recv - base) + (r * OWN + t) * 16));
    emit(rank * OWN + t, sum);
  }
}

typedef void (*wfn_t)(CUtensorMap, CUtensorMap, float*, int);
struct WInfo { const void* fn; int sw, s, st, prod; };
#define RT14W(SW, S, ST, PROD) {(const void*)wide<SW, S, ST, PROD>, SW, S, ST, PROD},
static const WInfo WV[] = {
RT14W(1, 8, 8, 3)
RT14W(0, 4, 8, 3)
};
typedef CUresult (*encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int encode(CUtensorMap* tm, const void* p, uint64_t inner, uint64_t outer, uint32_t box) {
  static encode_t enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) return -100;
  }
  cuuint64_t dims[2] = {inner, outer}, stride[1] = {inner * 2};
  cuuint32_t sz[2] = {64, box}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_64B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace rt14


extern "C" int rt14_wide(int v, const void* wp, const void* x, void* out, int m, void* stream) {
  using namespace rt14;
  if (v < 0 || v >= (int)(sizeof(WV) / sizeof(WV[0]))) return -1;
  const WInfo& w = WV[v];
  const int bytes = 1024 + w.st * (3 * 64 * 128) + w.st * 16 + 16 + 64 * 64 * 4;
  if (cudaFuncSetAttribute(w.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) { cudaGetLastError(); return -3; }
  if (w.s > 8) cudaFuncSetAttribute(w.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  CUtensorMap tw, tx;
  int e = encode(&tw, wp, 64, 16ull * 128 * 2 * 64 / 4, 128);
  if (e) return 2000 + e;
  e = encode(&tx, x, 8192, (uint64_t)m, 64);
  if (e) return 3000 + e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * w.s, (m + 63) / 64);
  cfg.blockDim = dim3((w.prod & 1) ? 256 : 128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim.x = w.s; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
  cfg.attrs = &at; cfg.numAttrs = 1;
  void* args[] = {&tw, &tx, &out, &m};
  cudaError_t err = cudaLaunchKernelExC(&cfg, w.fn, args);
  if (err != cudaSuccess) { cudaGetLastError(); return 1000 + (int)err; }
  return 0;
}

extern "C" int rt14_small(int v, const void* wp, const void* x, void* out, int m, void* stream) {
  using namespace rt14;
  if (v < 0 || v >= (int)(sizeof(SV) / sizeof(SV[0]))) return -1;
  const SInfo& s = SV[v];
  if (m > 8 * s.mt) return -2;
  const int bytes = (s.s * (s.mt * 32 / s.p) + s.wk * s.mt * 32) * 16 + 16;
  if (bytes > 48 * 1024 && cudaFuncSetAttribute(s.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
    cudaGetLastError(); return -3;
  }
  if (s.s > 8) cudaFuncSetAttribute(s.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * s.s);
  cfg.blockDim = dim3(s.wk * 32);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim.x = s.s; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
  cfg.attrs = &at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, s.fn, (const int4*)wp, (const __nv_bfloat16*)x, (float*)out, m);
  if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int)e; }
  return 0;
}

"""
_RT14_CPP = r"""
#include <torch/extension.h>
extern "C" int rt14_small(int, const void*, const void*, void*, int, void*);
extern "C" int rt14_wide(int, const void*, const void*, void*, int, void*);
int64_t rt14_call(int64_t wide, int64_t v, int64_t w, int64_t x, int64_t y, int64_t m, int64_t st) {
  return wide ? rt14_wide((int)v, (const void*)w, (const void*)x, (void*)y, (int)m, (void*)st)
              : rt14_small((int)v, (const void*)w, (const void*)x, (void*)y, (int)m, (void*)st);
}
"""
_RT14_SMALL = {8: (1, 4, 16, 4), 16: (2, 8, 16, 8), 32: (4, 16, 8, 4)}
_RT14_WIDE = {128: (1, 8, 8, 3), 256: (0, 4, 8, 3)}
_RT14_SV = [(1, 4, 16, 4), (2, 8, 16, 8), (4, 16, 8, 4)]
_RT14_WV = [(1, 8, 8, 3), (0, 4, 8, 3)]


def _rt14_stream(U, s, wk):
    ku = 128 // (s * wk)
    dev = U.device
    k = torch.arange(ku, device=dev).view(ku, 1)
    gw = torch.arange(16 * s * wk, device=dev).view(1, -1)
    warp, rest = gw % wk, gw // wk
    tile, rank = rest % 16, rest // 16
    return U[tile, (rank * wk + warp) * ku + k].contiguous()


class _Rt14Plan:
    def __init__(self, lib, wide, variant, w, m):
        self.lib, self.wide, self.variant, self.w, self.m = lib, wide, variant, w, m
        self.device = w.device

    def __call__(self, x):
        out = torch.empty((self.m, 256), device=x.device, dtype=torch.float32)
        rc = self.lib.rt14_call(self.wide, self.variant, self.w.data_ptr(), x.data_ptr(), out.data_ptr(), self.m,
                                torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError("rt14 launch failed: " + str(rc))
        return out


def _rt14_check(plan, w, generator):
    a = torch.randn((plan.m, 8192), device=w.device, dtype=torch.bfloat16, generator=generator)
    a[0].zero_()
    a[0, 7] = 16.0
    actual = plan(a).double()
    expected = a.double() @ w.double().T
    rel = ((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    rows = (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-20)
    return rel <= 1e-4 and rows.max().item() <= 1e-3


_prepare038 = prepare
_kernel038 = kernel_fn


def prepare(weights):
    state = _prepare038(weights)
    state["rt14"], state["rt14_unavailable"] = {}, {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    started = time.monotonic()
    with torch.cuda.device(device):
        try:
            from torch.utils.cpp_extension import load_inline as _li
            lib = _li(name="muse_rt14_c040", cpp_sources=_RT14_CPP, cuda_sources=_RT14_SOURCE, functions=["rt14_call"],
                      extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                      with_cuda=True, verbose=False)
        except Exception as exc:
            state["rt14_unavailable"]["compile"] = str(exc)[-2000:]
            print("rt14 compile failed", str(exc)[-3000:], flush=True)
            return state
        try:
            wr = weights["router"].float().contiguous()
            hi = wr.to(torch.bfloat16)
            lo = (wr - hi.float()).to(torch.bfloat16)
            U = torch.cat([_lw14_units_bf16(hi), _lw14_units_bf16(lo)], dim=2)
            W2 = torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                             dim=2).contiguous()
        except Exception as exc:
            state["rt14_unavailable"]["pack"] = str(exc)[-400:]
            return state
        generator = torch.Generator(device=device).manual_seed(4007)
        streams = {}
        plans = [(m, 0, _RT14_SV.index(v), v) for m, v in _RT14_SMALL.items()] + [(m, 1, _RT14_WV.index(v), v) for m, v in _RT14_WIDE.items()]
        for m, wide, vi, v in plans:
            try:
                if wide:
                    w = W2
                else:
                    if (v[1], v[2]) not in streams:
                        streams[(v[1], v[2])] = _rt14_stream(U, v[1], v[2])
                    w = streams[(v[1], v[2])]
                plan = _Rt14Plan(lib, wide, vi, w, m)
                if not _rt14_check(plan, wr, generator):
                    raise RuntimeError("numerical check failed")
                state["rt14"][m] = plan
            except Exception as exc:
                state["rt14_unavailable"][str(m)] = str(exc)[-400:]
        del U
        torch.cuda.synchronize(device)
    if state["rt14_unavailable"] or len(state["rt14"]) != len(plans):
        raise RuntimeError("rt2 strict: rt14 plans missing " + str(state["rt14_unavailable"]))
    print("rt14 plans", sorted(state["rt14"].keys()), "unavailable", state["rt14_unavailable"],
          "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    if data["config"]["layer"] == "router":
        plan = state.get("rt14", {}).get(x.shape[0])
        if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.shape[1] == 8192 and x.device == plan.device and data["config"]["n"] == 256):
            with torch.cuda.device(x.device):
                return plan(x)
    return _kernel038(data, state)


# ---------------------------------------------------------------------------------------------------------------
# 041: dw14, BF16 TMA + wgmma (m64n32k16) for qkv_gate and o at m=32. The design follows the o32 kernel of
# github.com/NathenFernandes/muse-bf16-proj (MIT License, Copyright (c) 2026 Nathen Fernandes); the code below is a
# reimplementation. qkv_gate 32 won 1.12x and o 32 1.04x over 038 in paired cold-L2 graph A/B on Modal H200.
_DW14_SOURCE = r"""
// dw14: BF16 projection with TMA + wgmma (m64nBNk16, BN = 32 / 64 / 128 tokens per CTA). Design follows the o32 "olayer" kernel of
// github.com/NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026 Nathen Fernandes), reimplemented: each CTA owns
// 64 weight rows (the wgmma A operand) and all 32 tokens (B, n = 32); a producer warp streams 64-wide k-chunks of
// weights and x through an ST-stage TMA ring (128B swizzle), one consumer warpgroup issues wgmma with one group in
// flight, and S > 1 splits K across a cluster whose ranks push partials to the owner of each output slot.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace dw14 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void push4(uint32_t d, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tm, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
#define ACC16(d, o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), \
  "+f"(d[o + 7]), "+f"(d[o + 8]), "+f"(d[o + 9]), "+f"(d[o + 10]), "+f"(d[o + 11]), "+f"(d[o + 12]), "+f"(d[o + 13]), "+f"(d[o + 14]), "+f"(d[o + 15])
__device__ __forceinline__ void wg64(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;"
               : ACC16(d, 0), ACC16(d, 16) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wg128(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "
               "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, "
               "%56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;"
               : ACC16(d, 0), ACC16(d, 16), ACC16(d, 32), ACC16(d, 48) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wg32(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a), "l"(b));
}

// BN tokens per CTA (32 / 64 / 128); grid.y covers m in BN-token tiles. SW 0: weights are A (m64nBNk16); SW 1 (BN 64 / 128):
// x is A, one m64n64k16 per 64-token half, weights are B. WG: wgmma groups kept in flight (stage i - WG is released).
// TL: weights pre-tiled as [N / 64][K / 64][64 rows][64 k], so each TMA box is one contiguous 8 KB block.
template <int ST, int S, int BN, int SW, int WG, int TL>
__global__ void __launch_bounds__(160) kern(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                                            __nv_bfloat16* __restrict__ out, int m, int N, int K) {
  constexpr int WB = 64 * 128, XB = BN * 128, SB = WB + XB, NV = 64 * BN / 4, OWN = (NV + S - 1) / S, NA = BN / 2;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31;
  const int rank = S > 1 ? (int)(blockIdx.x % S) : 0, rb = blockIdx.x / S;
  const uint32_t base = (smem_u32(sm) + 1023) & ~1023u;
  unsigned char* smb = sm + (base - smem_u32(sm));
  const uint32_t full = base + ST * SB, empty = full + ST * 8, rbar = empty + ST * 8, recv = rbar + 16;
  const int kb = (K / 64) * rank / S, IT = (K / 64) * (rank + 1) / S - kb;  // uneven split when S does not divide K / 64
  if (tid == 128) {
    for (int i = 0; i < ST; ++i) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, 4); }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (S > 1) mbar_expect(rbar, S * max(0, min(OWN, NV - rank * OWN)) * 16);
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid >= 128) {
    if (tid == 128) {
      uint64_t pw, px;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
      for (int i = 0; i < IT; ++i) {
        const int st = i % ST;
        if (i >= ST) mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        const uint32_t b = full + st * 8, d = base + st * SB;
        mbar_expect(b, SB);
        if constexpr (TL) tma2d(d, &tw, 0, (rb * (K / 64) + kb + i) * 64, b, pw);
        else tma2d(d, &tw, (kb + i) * 64, rb * 64, b, pw);
        tma2d(d + WB, &tx, (kb + i) * 64, blockIdx.y * BN, b, px);
      }
    }
    if constexpr (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
#pragma unroll 1
  for (int i = 0; i < IT; ++i) {
    const int st = i % ST;
    mbar_wait(full + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + WB;
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (SW) {
#pragma unroll
        for (int h = 0; h < BN / 64; ++h) wg64(acc + 32 * h, desc128(x + h * 64 * 128 + q * 32), desc128(w + q * 32));
      } else if constexpr (BN == 32) wg32(acc, desc128(w + q * 32), desc128(x + q * 32));
      else if constexpr (BN == 64) wg64(acc, desc128(w + q * 32), desc128(x + q * 32));
      else wg128(acc, desc128(w + q * 32), desc128(x + q * 32));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (WG == 2) asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j])::"memory");
    if (i >= WG && i - WG + ST < IT && lane == 0)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + ((i - WG) % ST) * 8) : "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j])::"memory");
  auto emit = [&](int v, float4 z) {
    const int t = v & 127, ln = t & 31, wr = t >> 5;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int tok, row;
      if constexpr (SW) {  // acc rows are tokens, columns weight rows; v = (h * 8 + j) * 128 + t
        const int j = (v >> 7) & 7, h = v >> 10;
        tok = blockIdx.y * BN + h * 64 + wr * 16 + (ln >> 2) + (c >> 1) * 8;
        row = rb * 64 + j * 8 + (ln & 3) * 2 + (c & 1);
      } else {
        const int j = v >> 7;
        tok = blockIdx.y * BN + j * 8 + (ln & 3) * 2 + (c & 1);
        row = rb * 64 + wr * 16 + (ln >> 2) + (c >> 1) * 8;
      }
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < NA / 4; ++j) emit(j * 128 + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < NA / 4; ++j) {
      const int v = j * 128 + tid, dst = v / OWN;
      push4(mapa(recv + (rank * OWN + v % OWN) * 16, dst), make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]),
            mapa(rbar, dst));
    }
    const int owned = max(0, min(OWN, NV - rank * OWN));
    if (owned == 0) return;
    mbar_wait(rbar, 0);
    for (int t = tid; t < owned; t += 128) {
      float4 s4 = *reinterpret_cast<const float4*>(smb + (recv - base) + t * 16);
      for (int r = 1; r < S; ++r) {
        const float4 u = *reinterpret_cast<const float4*>(smb + (recv - base) + (r * OWN + t) * 16);
        s4.x += u.x; s4.y += u.y; s4.z += u.z; s4.w += u.w;
      }
      emit(rank * OWN + t, s4);
    }
  }
}

struct Info { const void* fn; int st, s, bn, sw, wg, tl; };
#define DW14(ST, S, BN, SW, WG, TL) {(const void*)kern<ST, S, BN, SW, WG, TL>, ST, S, BN, SW, WG, TL},
static const Info VS[] = {
DW14(8, 1, 32, 0, 1, 0)
};
typedef CUresult (*encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int encode(CUtensorMap* tm, const void* p, uint64_t inner, uint64_t outer, uint32_t box) {
  static encode_t enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) return -100;
  }
  cuuint64_t dims[2] = {inner, outer}, stride[1] = {inner * 2};
  cuuint32_t sz[2] = {64, box}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace dw14

extern "C" int dw14_launch(int v, const void* w, const void* x, void* out, int m, int N, int K, void* stream) {
  using namespace dw14;
  if (v < 0 || v >= (int)(sizeof(VS) / sizeof(VS[0])) || N % 64 || K % 64 || K / 64 < 2 * VS[v].s) return -1;
  const Info& in = VS[v];
  const int bytes = 1024 + in.st * (64 + in.bn) * 128 + in.st * 16 + 16 + 64 * in.bn * 4;
  if (cudaFuncSetAttribute(in.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) { cudaGetLastError(); return -3; }
  CUtensorMap tw, tx;
  int e = in.tl ? encode(&tw, w, 64, (uint64_t)N * K / 64, 64) : encode(&tw, w, (uint64_t)K, (uint64_t)N, 64);
  if (e) return 2000 + e;
  e = encode(&tx, x, (uint64_t)K, (uint64_t)m, in.bn);
  if (e) return 3000 + e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64 * in.s, (m + in.bn - 1) / in.bn);
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim.x = in.s; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
  cfg.attrs = &at; cfg.numAttrs = in.s > 1 ? 1 : 0;
  __nv_bfloat16* o = (__nv_bfloat16*)out;
  void* args[] = {&tw, &tx, &o, &m, &N, &K};
  cudaError_t err = cudaLaunchKernelExC(&cfg, in.fn, args);
  if (err != cudaSuccess) { cudaGetLastError(); return 1000 + (int)err; }
  return 0;
}

"""
_DW14_CPP = r"""
#include <torch/extension.h>
extern "C" int dw14_launch(int, const void*, const void*, void*, int, int, int, void*);
int64_t dw14_call(int64_t v, int64_t w, int64_t x, int64_t y, int64_t m, int64_t N, int64_t K, int64_t st) {
  return dw14_launch((int)v, (const void*)w, (const void*)x, (void*)y, (int)m, (int)N, (int)K, (void*)st);
}
"""
_DW14_TABLE = {('o', 32): (8, 1)}
_DW14_VS = [(8, 1)]


class _Dw14Plan:
    def __init__(self, lib, variant, w, m):
        self.lib, self.variant, self.w, self.m = lib, variant, w, m
        self.n, self.k = w.shape
        self.device = w.device

    def __call__(self, x):
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        rc = self.lib.dw14_call(self.variant, self.w.data_ptr(), x.data_ptr(), out.data_ptr(), self.m, self.n, self.k,
                                torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError("dw14 launch failed: " + str(rc))
        return out


_prepare040 = prepare
_kernel040 = kernel_fn


def prepare(weights):
    state = _prepare040(weights)
    state["dw14"], state["dw14_unavailable"] = {}, {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    started = time.monotonic()
    with torch.cuda.device(device):
        try:
            from torch.utils.cpp_extension import load_inline as _li
            lib = _li(name="muse_dw14_c041", cpp_sources=_DW14_CPP, cuda_sources=_DW14_SOURCE, functions=["dw14_call"],
                      extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                      with_cuda=True, verbose=False)
        except Exception as exc:
            state["dw14_unavailable"]["compile"] = str(exc)[-2000:]
            print("dw14 compile failed", str(exc)[-3000:], flush=True)
            return state
        generator = torch.Generator(device=device).manual_seed(4111)
        for (layer, m), v in _DW14_TABLE.items():
            try:
                w = weights[layer].contiguous()
                plan = _Dw14Plan(lib, _DW14_VS.index(v), w, m)
                if not _lw12_check(plan, w, generator):
                    raise RuntimeError("numerical check failed")
                state["dw14"][(layer, m)] = plan
            except Exception as exc:
                state["dw14_unavailable"][f"{layer}:{m}"] = str(exc)[-400:]
        torch.cuda.synchronize(device)
    print("dw14 plans", sorted(state["dw14"].keys()), "unavailable", state["dw14_unavailable"],
          "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    plan = state.get("dw14", {}).get((data["config"]["layer"], x.shape[0]))
    if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.shape[1] == plan.k and x.device == plan.device and data["config"]["n"] == plan.n):
        with torch.cuda.device(x.device):
            return plan(x)
    return _kernel040(data, state)


# ---------------------------------------------------------------------------------------------------------------
# 042: lt14, cuBLASLt BF16 projections with explicit algorithm configurations at m = 128 / 256 (layout 0/1: column /
# row order on W, 2/3: the same on a stored W^T). Configurations were picked by paired cold-L2 graph A/B against 041
# on Modal H200 in the judge's image (cuBLASLt 130101). Several of them (pooler 256, qkv_gate 128 / 256, and the
# layouts) are the descriptors published by github.com/NathenFernandes/muse-bf16-proj (MIT License, Copyright (c) 2026
# Nathen Fernandes), which our own search confirmed as fastest. Each plan must pass cublasLtMatmulAlgoCheck and a
# numerical check at prepare time, otherwise the shape stays on 041's path.
_LT14_CPP = r"""

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <vector>
#include <memory>

static cublasLtHandle_t handle() { static cublasLtHandle_t h = nullptr; if (!h) cublasLtCreate(&h); return h; }

struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  int m, n, k, layout;
  std::vector<cublasLtMatmulAlgo_t> algos;
  Plan(int m_, int n_, int k_, int layout_) : m(m_), n(n_), k(k_), layout(layout_) {
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const bool row = layout & 1, packed = layout >= 2;
    cublasOperation_t ta = (!row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = (row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (row) {
      cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, m, k, k);
      cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, packed ? k : n, packed ? n : k, packed ? n : k);
      cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, n);
      cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
      for (auto l : {a, b, d}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
    } else {
      cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, packed ? n : k, packed ? k : n, packed ? n : k);
      cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k);
      cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, n, m, n);
    }
  }
  ~Plan() { cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(d); cublasLtMatmulDescDestroy(op); }
  bool check(cublasLtMatmulAlgo_t& al, size_t ws) {
    cublasLtMatmulHeuristicResult_t r;
    return cublasLtMatmulAlgoCheck(handle(), op, a, b, d, d, &al, &r) == CUBLAS_STATUS_SUCCESS && r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= ws;
  }
};

static bool setc(cublasLtMatmulAlgo_t& al, int i, int64_t v) {
  if (i >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
static std::vector<int64_t> getc(const cublasLtMatmulAlgo_t& al) {
  std::vector<int64_t> c(9, 0);
  for (int i = 0; i < 9; ++i) {
    size_t w = 0;
    if (i >= 7) { uint16_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &w); c[i] = x; }
    else { uint32_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &w); c[i] = x; }
  }
  return c;
}
[[maybe_unused]] static std::vector<uint32_t> caps(const cublasLtMatmulAlgo_t& al, cublasLtMatmulAlgoCapAttributes_t at) {
  size_t bytes = 0; cublasLtMatmulAlgoCapGetAttribute(&al, at, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / 4); cublasLtMatmulAlgoCapGetAttribute(&al, at, v.data(), bytes, &bytes); return v;
}

static std::vector<std::shared_ptr<Plan>> plans;
int64_t lt_plan(int64_t m, int64_t n, int64_t k, int64_t layout) { plans.push_back(std::make_shared<Plan>(m, n, k, layout)); return plans.size() - 1; }

// explicit config: start from AlgoInit(id), set every field
int64_t lt_add(int64_t p, std::vector<int64_t> c, int64_t ws) {
  Plan& P = *plans[p];
  cublasLtMatmulAlgo_t al;
  if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, (int)c[0], &al) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; ++i) if (!setc(al, i, c[i]) && c[i] != 0) return -2;
  if (!P.check(al, ws)) return -3;
  P.algos.push_back(al);
  return P.algos.size() - 1;
}

int64_t lt_run(int64_t p, int64_t idx, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  Plan& P = *plans[p];
  float alpha = 1.f, beta = 0.f;
  const void* A = (P.layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (P.layout & 1) ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(handle(), P.op, &alpha, A, P.a, B, P.b, &beta, out.data_ptr(), P.d, out.data_ptr(), P.d,
                                 &P.algos[idx], ws.data_ptr(), ws.numel(), c10::cuda::getCurrentCUDAStream().stream());
}
int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

"""
# 057: pooler 128 and unpooler 128 from the exhaustive search (rounds/dfs_m128_256.md; paired vs 055: unpooler 1.03-1.07x,
# pooler 1.025-1.034x over 3 rounds).
_LT14_TABLE = {'o:128': [0, [66, 18, 1, 0, 0, 3, 35, 0, 5]], 'unpooler:128': [3, [66, 18, 1, 0, 0, 0, 35, 0, 2]], 'pooler:128': [3, [66, 15, 1, 0, 0, 4, 35, 0, 5]], 'pooler:256': [3, [66, 18, 1, 0, 0, 0, 35, 0, 2]], 'qkv_gate:128': [0, [66, 92, 1, 0, 0, 0, 35, 0, 5]], 'qkv_gate:256': [0, [66, 124, 1, 0, 0, 0, 35, 0, 2]], 'unpooler:256': [3, [66, 20, 1, 0, 0, 4, 35, 0, 2]], 'o:256': [2, [66, 19, 1, 0, 0, 7, 35, 0, 2]]}
_LT14_VERSION = 130101


class _Lt14Plan:
    def __init__(self, lib, p, idx, w, m, ws, packed):
        self.lib, self.p, self.idx, self.w, self.m, self.ws = lib, p, idx, w, m, ws
        self.n = w.shape[1] if packed else w.shape[0]
        self.k = w.shape[0] if packed else w.shape[1]
        self.device = w.device

    def __call__(self, x):
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        rc = self.lib.lt_run(self.p, self.idx, x, self.w, out, self.ws)
        if rc:
            raise RuntimeError("lt14 cublasLtMatmul failed: " + str(rc))
        return out


_prepare041 = prepare
_kernel041 = kernel_fn


def prepare(weights):
    state = _prepare041(weights)
    state["lt14"], state["lt14_unavailable"] = {}, {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    started = time.monotonic()
    with torch.cuda.device(device):
        try:
            from torch.utils.cpp_extension import load_inline as _li
            lib = _li(name="muse_lt14_c042", cpp_sources=_LT14_CPP, functions=["lt_plan", "lt_add", "lt_run", "lt_version"],
                      extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublasLt"], with_cuda=True, verbose=False)
            if lib.lt_version() != _LT14_VERSION:
                raise RuntimeError("cuBLASLt version " + str(lib.lt_version()))
        except Exception as exc:
            state["lt14_unavailable"]["build"] = str(exc)[-2000:]
            print("lt14 unavailable", str(exc)[-2000:], flush=True)
            return state
        ws = torch.empty(32 << 20, device=device, dtype=torch.uint8)
        state["lt14_ws"] = ws
        transposed = {}
        generator = torch.Generator(device=device).manual_seed(4211)
        for key, (layout, cfg) in _LT14_TABLE.items():
            layer, m = key.split(":"); m = int(m)
            try:
                w = weights[layer].contiguous()
                n, k = w.shape
                if layout >= 2:
                    if layer not in transposed:
                        transposed[layer] = w.t().contiguous()
                    wl = transposed[layer]
                else:
                    wl = w
                p = lib.lt_plan(m, n, k, layout)
                idx = lib.lt_add(p, list(cfg), ws.numel())
                if idx < 0:
                    raise RuntimeError("configuration rejected: " + str(idx))
                plan = _Lt14Plan(lib, p, idx, wl, m, ws, layout >= 2)
                if not _lw12_check(plan, w, generator):
                    raise RuntimeError("numerical check failed")
                state["lt14"][(layer, m)] = plan
            except Exception as exc:
                state["lt14_unavailable"][key] = str(exc)[-400:]
        torch.cuda.synchronize(device)
    print("lt14 plans", sorted(state["lt14"].keys()), "unavailable", state["lt14_unavailable"],
          "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    plan = state.get("lt14", {}).get((data["config"]["layer"], x.shape[0]))
    if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.shape[1] == plan.k and x.device == plan.device and data["config"]["n"] == plan.n):
        with torch.cuda.device(x.device):
            return plan(x)
    return _kernel041(data, state)


# ---------------------------------------------------------------------------------------------------------------
# 043: mw14, 12-bit weights decoded in registers straight into the A operand of wgmma m64n32k16 (x through TMA), for
# unpooler at m=32. Design follows the "m32w" kernel of github.com/NathenFernandes/muse-bf16-proj (MIT License,
# Copyright (c) 2026 Nathen Fernandes); reimplemented on lw14's decode5 units, packed in the standard mma fragment k
# order, with per-(warpgroup, warp) escape lists. 1.087x over 042 in paired cold-L2 graph A/B on Modal H200.
_MW14_SOURCE = r"""
// mw14: 12-bit (or BF16) weights decoded in registers straight into the A operand of wgmma, for m = 17..32. Design
// follows the "m32w" kernel of github.com/NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026 Nathen Fernandes),
// reimplemented with lw14's units, decode5 and escape lists: a CTA owns R = 64 weight rows (4 warps x 16 rows, each
// warp's mma A fragment is the warpgroup's A rows) and BN tokens (B, through a Q-stage TMA ring per warpgroup); WK
// warpgroups split K; weight units are prefetched PF deep in registers; partials meet in shared memory and the
// epilogue writes 4 consecutive output rows per thread.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace mw14 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ void dec5(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t hA = (C & 0x87878787u) + T0, hB = (r & 0x87878787u) + T0;
  a[0] = prmt(L0, hA, 0x5140u); a[1] = prmt(L0, hA, 0x7362u);
  a[2] = prmt(L1, hB, 0x5140u); a[3] = prmt(L1, hB, 0x7362u);
}
__device__ __forceinline__ void patch16(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u, xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
__device__ __forceinline__ uint4 ldw(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" ::"r"(b), "r"(ph) : "memory");
}
// one 64-k chunk: four m64n32k16 steps, A from registers (this warp's 16 rows), B = x tile (32 tokens x 64 k, SW128)
__device__ __forceinline__ void wg32x4(float (&d)[16], const uint32_t (&a)[16], uint32_t xb) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint64_t b = desc128(xb + q * 32);
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
                 "%11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[4 * q]), "r"(a[4 * q + 1]), "r"(a[4 * q + 2]), "r"(a[4 * q + 3]), "l"(b));
  }
}

// w: units [N / 64][K / 64][4 warps][NL][32 lanes] (int4); esc: [N / 64][WK][4 warps][64] entries, seq = local chunk index
template <int FMT, int WK, int PF, int Q, int DEC5, int MINB>
__global__ void __launch_bounds__(128 * WK, MINB) kern(const __grid_constant__ CUtensorMap tx, const uint4* __restrict__ w,
                                                      const uint32_t* __restrict__ esc, __nv_bfloat16* __restrict__ out,
                                                      int m, int N, int K, uint32_t T0, uint32_t T1) {
  constexpr int BN = 32, R = 64, RP = R + 4, NL = FMT ? 3 : 4, SB = BN * 128, WS = (Q * SB + 1023) / 1024 * 1024;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const uint32_t base0 = (smem_u32(sm) + 1023) & ~1023u;
  unsigned char* smb = sm + (base0 - smem_u32(sm));
  const uint32_t base = base0 + wg * WS, full = base0 + WK * WS + wg * Q * 8;
  const int nt = blockIdx.x, KC = K / 64;
  const int kb0 = KC * wg / WK, nkb = KC * (wg + 1) / WK - kb0;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
  if ((tid & 127) == 0) {
    for (int s = 0; s < Q; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full + s * 8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  auto loadx = [&](int i) {
    if ((tid & 127) == 0 && i < nkb) {
      const int s = i % Q;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full + s * 8), "r"(SB) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(base + s * SB), "l"(&tx), "r"((kb0 + i) * 64), "r"(0), "r"(full + s * 8), "l"(px) : "memory");
    }
  };
#pragma unroll
  for (int s = 0; s < Q; ++s) loadx(s);
  uint32_t e0 = 0xffffffffu, e1 = 0xffffffffu, nxt = 0xffffffffu;
  int ep = 0;
  if (FMT && esc) {
    const uint32_t* el = esc + ((size_t)(nt * WK + wg) * 4 + warp) * 64;
    e0 = el[lane]; e1 = el[lane + 32];
    nxt = __shfl_sync(0xffffffffu, e0, 0);
  }
  uint4 raw[PF][NL];
  auto load = [&](int slot, int i) {
    if (i < nkb) {
      const uint4* src = w + ((size_t)(nt * KC + kb0 + i) * 4 + warp) * NL * 32 + lane;
#pragma unroll
      for (int l = 0; l < NL; ++l) raw[slot][l] = ldw(src + l * 32, pw);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) load(p, p);
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = 0.f;
#pragma unroll 1
  for (int ib = 0; ib < nkb; ib += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int i = ib + p;
      if (i >= nkb) break;
      uint32_t a[16];
      if constexpr (FMT) {
        if constexpr (DEC5) {
          dec5(raw[p][0].x, raw[p][0].y, raw[p][2].x, T0, a + 0); dec5(raw[p][0].z, raw[p][0].w, raw[p][2].y, T0, a + 4);
          dec5(raw[p][1].x, raw[p][1].y, raw[p][2].z, T0, a + 8); dec5(raw[p][1].z, raw[p][1].w, raw[p][2].w, T0, a + 12);
        } else {
          static_assert(DEC5, "mw14 uses the decode5 packing");
        }
      } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) { a[4 * l] = raw[p][l].x; a[4 * l + 1] = raw[p][l].y; a[4 * l + 2] = raw[p][l].z; a[4 * l + 3] = raw[p][l].w; }
      }
      load(p, i + PF);
      if constexpr (FMT) {
        while ((nxt >> 18) == (uint32_t)i) {
          if (lane == (int)((nxt >> 13) & 31u)) patch16(a, nxt);
          ++ep;
          nxt = ep < 64 ? __shfl_sync(0xffffffffu, ep < 32 ? e0 : e1, ep & 31) : 0xffffffffu;
        }
      }
      const int s = i % Q;
      mbar_wait(full + s * 8, (i / Q) & 1);
#pragma unroll
      for (int j = 0; j < 16; ++j) asm volatile("" : "+f"(acc[j])::"memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      wg32x4(acc, a, base + s * SB);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 16; ++j) asm volatile("" : "+f"(acc[j])::"memory");
      loadx(i + Q);
    }
  }
  __syncthreads();
  float* part = reinterpret_cast<float*>(smb);  // [WK][BN tokens][RP rows]; reuses the x ring
  const int row = warp * 16 + (lane >> 2), col = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      part[(wg * BN + col + 8 * j) * RP + row + 8 * h] = acc[4 * j + 2 * h];
      part[(wg * BN + col + 8 * j + 1) * RP + row + 8 * h] = acc[4 * j + 2 * h + 1];
    }
  __syncthreads();
  for (int q = tid; q < BN * (R / 4); q += 128 * WK) {
    const int token = q / (R / 4), r4 = (q % (R / 4)) * 4;
    if (token >= m) continue;
    float4 s4 = *reinterpret_cast<const float4*>(part + token * RP + r4);
    for (int p = 1; p < WK; ++p) {
      const float4 v = *reinterpret_cast<const float4*>(part + (p * BN + token) * RP + r4);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(s4.x, s4.y), hi = __floats2bfloat162_rn(s4.z, s4.w);
    *reinterpret_cast<uint2*>(out + (size_t)token * N + nt * R + r4) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
}

struct Info { const void* fn; int fmt, wk, pf, q; };
#define MW14(FMT, WK, PF, Q, DEC5, MINB) {(const void*)kern<FMT, WK, PF, Q, DEC5, MINB>, FMT, WK, PF, Q},
static const Info VS[] = {
MW14(1, 4, 2, 2, 1, 1)
};
typedef CUresult (*encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int encode(CUtensorMap* tm, const void* p, uint64_t inner, uint64_t outer, uint32_t box) {
  static encode_t enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) return -100;
  }
  cuuint64_t dims[2] = {inner, outer}, stride[1] = {inner * 2};
  cuuint32_t sz[2] = {64, box}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace mw14

extern "C" int mw14_launch(int v, const void* x, const void* w, const void* esc, void* out, int m, int N, int K, uint32_t T0,
                           uint32_t T1, void* stream) {
  using namespace mw14;
  if (v < 0 || v >= (int)(sizeof(VS) / sizeof(VS[0])) || m > 32 || N % 64 || K % 64) return -1;
  const Info& in = VS[v];
  const int ring = in.wk * ((in.q * 32 * 128 + 1023) / 1024 * 1024), epi = in.wk * 32 * 68 * 4;
  const int bytes = 1024 + (ring > epi ? ring : epi) + in.wk * in.q * 8 + 64;
  if (cudaFuncSetAttribute(in.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) { cudaGetLastError(); return -3; }
  CUtensorMap tx;
  int e = encode(&tx, x, (uint64_t)K, (uint64_t)m, 32);
  if (e) return 3000 + e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64);
  cfg.blockDim = dim3(128 * in.wk);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  const uint4* wp = (const uint4*)w;
  const uint32_t* ep = (const uint32_t*)esc;
  __nv_bfloat16* o = (__nv_bfloat16*)out;
  void* args[] = {&tx, &wp, &ep, &o, &m, &N, &K, &T0, &T1};
  cudaError_t err = cudaLaunchKernelExC(&cfg, in.fn, args);
  if (err != cudaSuccess) { cudaGetLastError(); return 1000 + (int)err; }
  return 0;
}

"""
_MW14_CPP = r"""
#include <torch/extension.h>
extern "C" int mw14_launch(int, const void*, const void*, const void*, void*, int, int, int, uint32_t, uint32_t, void*);
int64_t mw14_call(int64_t v, int64_t x, int64_t w, int64_t e, int64_t y, int64_t m, int64_t N, int64_t K, int64_t T0, int64_t T1, int64_t st) {
  return mw14_launch((int)v, (const void*)x, (const void*)w, (const void*)e, (void*)y, (int)m, (int)N, (int)K, (uint32_t)T0,
                     (uint32_t)T1, (void*)st);
}
"""
_MW14_TABLE = {('unpooler', 32): (1, 4, 2, 2, 1, 1)}
_MW14_VS = [(1, 4, 2, 2, 1, 1)]


def _mw14_escapes(raw, n, kc, wk):
    """Per-(row block, warpgroup, warp) escape lists (cap 64, sorted by local chunk), or None on overflow."""
    rbi, chi, lane, st, q, xor7 = raw
    nt, warp = rbi // 4, rbi % 4
    bounds = torch.tensor([kc * g // wk for g in range(wk + 1)], device=chi.device)
    wg = torch.bucketize(chi, bounds[1:], right=True)
    i = chi - bounds[wg]
    e = (i << 18) | (lane << 13) | ((4 * st + q // 2) << 8) | ((q % 2) << 7) | xor7
    lst = (nt * wk + wg) * 4 + warp
    L = n // 64 * wk * 4
    order = torch.argsort(lst * (1 << 20) + i)
    lst, e = lst[order], e[order]
    cnt = torch.bincount(lst, minlength=L)
    if cnt.numel() and int(cnt.max()) > 64:
        return None
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(lst.numel(), device=lst.device) - start[lst]
    out = torch.full((L * 64,), -1, dtype=torch.int64, device=lst.device)
    out[lst * 64 + pos] = e
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous()


class _Mw14Plan:
    def __init__(self, lib, variant, w, esc, t0, t1, n, k, m):
        self.lib, self.variant, self.w, self.esc, self.t0, self.t1 = lib, variant, w, esc, t0, t1
        self.n, self.k, self.m = n, k, m
        self.device = w.device

    def __call__(self, x):
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        rc = self.lib.mw14_call(self.variant, x.data_ptr(), self.w.data_ptr(), self.esc.data_ptr(), out.data_ptr(), self.m,
                                self.n, self.k, self.t0, self.t1, torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError("mw14 launch failed: " + str(rc))
        return out


_prepare042 = prepare
_kernel042 = kernel_fn


def prepare(weights):
    state = _prepare042(weights)
    state["mw14"], state["mw14_unavailable"] = {}, {}
    device = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return state
    started = time.monotonic()
    with torch.cuda.device(device):
        try:
            from torch.utils.cpp_extension import load_inline as _li
            lib = _li(name="muse_mw14_c043", cpp_sources=_MW14_CPP, cuda_sources=_MW14_SOURCE, functions=["mw14_call"],
                      extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                      with_cuda=True, verbose=False)
        except Exception as exc:
            state["mw14_unavailable"]["compile"] = str(exc)[-2000:]
            print("mw14 compile failed", str(exc)[-3000:], flush=True)
            return state
        generator = torch.Generator(device=device).manual_seed(4311)
        for (layer, m), v in _MW14_TABLE.items():
            try:
                w = weights[layer].contiguous()
                n, k = w.shape
                kc = k // 64
                p = pack(w, 1, dec5=True, natural=True)
                if not p["exact"]:
                    raise RuntimeError("12-bit packing is not exact")
                units = p["units"].view(n // 64, 4, kc, *p["units"].shape[2:]).permute(0, 2, 1, 3, 4, 5).contiguous()
                esc = _mw14_escapes(p["esc_raw"], n, kc, v[1])
                if esc is None:
                    raise RuntimeError("escape list overflow")
                plan = _Mw14Plan(lib, _MW14_VS.index(v), units, esc, p["T0"], p["T1"], n, k, m)
                del p
                if not _lw12_check(plan, w, generator):
                    raise RuntimeError("numerical check failed")
                state["mw14"][(layer, m)] = plan
            except Exception as exc:
                state["mw14_unavailable"][f"{layer}:{m}"] = str(exc)[-400:]
        torch.cuda.synchronize(device)
    print("mw14 plans", sorted(state["mw14"].keys()), "unavailable", state["mw14_unavailable"],
          "prepare_s", round(time.monotonic() - started, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    plan = state.get("mw14", {}).get((data["config"]["layer"], x.shape[0]))
    if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.shape[1] == plan.k and x.device == plan.device and data["config"]["n"] == plan.n):
        with torch.cuda.device(x.device):
            return plan(x)
    return _kernel042(data, state)


# ---------------------------------------------------------------------------------------------------------------
# 049 routing.
_V18_SOURCE = '''# okc: problem=muse_bf16_proj
"""Dense projections: small_m (12-bit lossless or BF16 register-direct GEMV) for the shapes it claims, then the
register-direct swap-AB GEMV for small m, 12-bit lossless pooler weights at m = 1, and a TMA + wgmma router for
64 < m <= 256. Shapes no kernel claims fall back to SGLang's own dispatch."""

import hashlib
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config




# ---- small_m/small_m_kernels.py ----


SM_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 sm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 sm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t sm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t sm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD void sm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMD void sm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = sm_prmt(T0, T1, cm);
  const uint32_t hhi = sm_prmt(T0, T1, cm >> 16);
  a[0] = sm_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = sm_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = sm_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = sm_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void sm_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMD void sm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) sm_never(p);
}

SMD uint32_t sm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t sm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t sm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void sm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void sm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void sm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void sm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void sm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void sm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool sm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMD uint64_t sm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMD void sm_wait_bar(uint32_t bar) {
  if (sm_mbar_try(bar)) return;
  const uint64_t t0 = sm_gtime();
  while (!sm_mbar_try(bar))
    if (sm_gtime() - t0 > 20000000ull) __trap();
}

SMD void sm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 sm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void sm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void sm_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void sm_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      sm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      sm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      sm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      sm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMD void sm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMD void sm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) sm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) sm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = sm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = sm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        sm_mbar_init(bar, 1);
        sm_mbar_expect(bar, parts * RT * TV * 128u);
        sm_fence_init();
      }
      sm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = sm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = sm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = sm_ldx(xp);
          xv[slot][n][1] = sm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    sm_order_point(m, outp);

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
          sm_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) sm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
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
          sm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) sm_patch<NA * 16>(A[j], nxt);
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
                  sm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) sm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          sm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) sm_store(out, 1.f);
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
                sm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) sm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) sm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            sm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            sm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) sm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            sm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = sm_mapa(bar, 0);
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
                    else sm_st_async4(sm_mapa(sm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            sm_wait_bar(bar);
            sm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
            sm_cl_wait();
            const uint32_t rbar = sm_mapa(bar, 0);
            sm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else sm_st_async4(sm_mapa(sm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            sm_wait_bar(bar);
            sm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int sm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int sm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = sm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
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
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = sm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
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
    lc.numAttrs = 1;
  }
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

int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""

SM_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

SM_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
SM_LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
SM_ESC_CAP = 32




def sm_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ", ".join(str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7))
        cases.append(f"    case {i}: return sm_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
                     " stream, query);")
    return SM_CUDA_TEMPLATE.replace("@@CASES@@", "\\n".join(cases))


def sm_build(instances, name="small_m_gemv", extra_cuda="", extra_cpp="", extra_funcs=()):
    return load_inline(name, SM_CPP + extra_cpp, cuda_sources=sm_cuda_source(instances) + extra_cuda,
                       functions=["sm_launch", *extra_funcs], extra_cuda_cflags=["-O3", "-lineinfo"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def sm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def _to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def _to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def sm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


def sm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(SM_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)


def sm_c12_unpack(data, base, esc):
    """Inverse of sm_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(SM_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def sm_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v


def sm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [sm_units(hi), sm_units(lo)]
    else:
        mats = [sm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([sm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = sm_c12_bytes(v)
        if not torch.equal(sm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(sm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}


def sm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk


def sm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = sm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, SM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > SM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = _to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}


def sm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.sm_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)


# ---- deliverable API ----
# Exact token counts take precedence over token-tile entries. Geometry and reduction mapping are H100-validated;
# the compressed m=16/32 configurations have not yet been measured on the H200 judge.
SM_TABLE_M = {
    ("router", 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8)),
}
SM_TABLE_MT = {
    ("pooler", 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)),
    ("qkv_gate", 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)),
    ("o", 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)),
    ("o", 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)),
    ("unpooler", 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)),
    ("router", 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8)),
}
SM_MAX_M = 32

SM_TABLE_M.update({
    ("router", 8): SM_TABLE_MT[("router", 1)],
    ("qkv_gate", 8): SM_TABLE_MT[("qkv_gate", 1)],
    ("pooler", 8): SM_TABLE_MT[("pooler", 1)],
    ("o", 8): SM_TABLE_MT[("o", 1)],
    ("unpooler", 1): SM_TABLE_MT[("unpooler", 1)],
    ("unpooler", 8): SM_TABLE_MT[("unpooler", 1)],
})
SM_TABLE_MT[('pooler', 2)] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
SM_TABLE_MT[('pooler', 4)] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
SM_TABLE_MT[('qkv_gate', 2)] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
SM_TABLE_MT[('unpooler', 2)] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))


def sm_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0


def sm_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def sm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None


def sm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if sm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))


def sm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if sm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \\
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True


def sm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows


def sm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == "m" else 8 * inst[1]
    rows = sm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = sm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = sm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = sm_verify_onehot(ext, inst_id[inst], sp, sm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and \\
            sm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


def prepare_small_m(weights, table_m=None, table_mt=None, name="small_m_gemv"):
    table_m = dict(SM_TABLE_M if table_m is None else table_m)
    table_mt = dict(SM_TABLE_MT if table_mt is None else table_mt)
    entries = [((layer, "m", m), v) for (layer, m), v in table_m.items()] + \\
              [((layer, "mt", mt), v) for (layer, mt), v in table_mt.items()]
    specialized = []
    for key, (inst, cfg) in entries:
        if len(inst) == 7:
            layer, kind, m = key
            fixed_m = m if kind == "m" else 0
            rows = sm_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
            inst = inst + (fixed_m, rows, SM_LAYER_K[layer], *cfg)
        specialized.append((key, (inst, cfg)))
    entries = specialized
    instances = []
    for _, (inst, _) in entries:
        instances.append(inst)
        if sm_bf16_twin(inst):
            instances.append(sm_bf16_twin(inst))
    instances = list(dict.fromkeys(instances))
    st = {"plans": {}}
    if not instances:
        return st
    ext = sm_build(instances, name)
    st["ext"] = ext
    inst_id = {inst: i for i, inst in enumerate(instances)}
    packs, streams = {}, {}
    for key, (inst, cfg) in sorted(entries):
        layer = key[0]
        plan = sm_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None and sm_bf16_twin(inst):
            plan = sm_plan(ext, inst_id, packs, streams, weights[layer], layer, key, sm_bf16_twin(inst), cfg)
        if plan is not None:
            st["plans"][key] = plan
    del packs
    return st


def run_small_m(x, layer, n, st):
    m = x.shape[0]
    if not 1 <= m <= SM_MAX_M:
        return None
    sp = st["plans"].get((layer, "m", m)) or st["plans"].get((layer, "mt", sm_mt(m)))
    if sp is None or n != sp["rows"] or x.dtype != torch.bfloat16 or x.shape[1] != SM_LAYER_K[layer] or not x.is_cuda:
        return None
    x = x.contiguous()
    if x.data_ptr() % 16:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    if sm_launch_raw(st["ext"], sp["inst_id"], sp, x, out, n, sp["cfg"]) != 0:
        return None
    return out




# ---- m32/m32_kernels.py ----


M32_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define M32D __device__ __forceinline__

M32D int4 m32_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint4 m32_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint32_t m32_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

M32D uint32_t m32_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

M32D void m32_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
M32D void m32_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = m32_prmt(T0, T1, cm);
  const uint32_t hhi = m32_prmt(T0, T1, cm >> 16);
  a[0] = m32_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = m32_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = m32_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = m32_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void m32_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
M32D void m32_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) m32_never(p);
}

M32D uint32_t m32_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

M32D uint32_t m32_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

M32D uint32_t m32_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

M32D void m32_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

M32D void m32_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

M32D void m32_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void m32_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void m32_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

M32D void m32_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

M32D bool m32_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

M32D uint64_t m32_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
M32D void m32_wait_bar(uint32_t bar) {
  if (m32_mbar_try(bar)) return;
  const uint64_t t0 = m32_gtime();
  while (!m32_mbar_try(bar))
    if (m32_gtime() - t0 > 20000000ull) __trap();
}

M32D void m32_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

M32D float4 m32_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

M32D void m32_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void m32_store(float* p, float v) { *p = v; }

template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
M32D void m32_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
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
      m32_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      m32_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      m32_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      m32_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
M32D void m32_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
M32D void m32_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) m32_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) m32_gemv(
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
  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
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
    const uint32_t bar = m32_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = m32_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m32_mbar_init(bar, 1);
        m32_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        m32_fence_init();
      }
      m32_cl_arrive();
    }

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = m32_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = m32_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m32_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m32_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = m32_ldx(xp);
          xv[slot][n][1] = m32_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    m32_order_point(m, outp);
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
          m32_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=m32_ldx(xp), z1=m32_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            m32_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m32_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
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
          m32_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) m32_patch<NA * 16>(A[j], nxt);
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
                  m32_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = m32_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  m32_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) m32_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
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
                  z0 = m32_ldx(xp); z1 = m32_ldx(xp + (XM >= 9 ? 32 : 8));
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
                  m32_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) m32_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          m32_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) m32_store(out, 1.f);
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
                m32_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) m32_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) m32_store(out + (size_t)tok * N + row, vv[c]);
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
            m32_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            m32_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) m32_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2 || RED == 4) {
            m32_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = m32_mapa(bar, 0);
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
                    else m32_st_async4(m32_mapa(m32_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            m32_wait_bar(bar);
            if constexpr (RED == 4) m32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else m32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
            m32_cl_wait();
            const uint32_t rbar = m32_mapa(bar, 0);
            m32_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else m32_st_async4(m32_mapa(m32_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            m32_wait_bar(bar);
            m32_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int m32_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
static int m32_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m32_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;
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
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m32_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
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
    lc.numAttrs = 1;
  }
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

int m32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""

M32_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int m32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

M32_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
M32_LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
M32_ESC_CAP = 32




def m32_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ", ".join(str(v) for v in (inst if len(inst) == 16 else inst + (0, 1) if len(inst) == 14 else inst + (0,) * 8 + (1,)))
        cases.append(f"    case {i}: return m32_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
                     " stream, query);")
    return M32_CUDA_TEMPLATE.replace("@@CASES@@", "\\n".join(cases))


def m32_build(instances, name="m32_gemv", extra_cuda="", extra_cpp="", extra_funcs=()):
    return load_inline(name, M32_CPP + extra_cpp, cuda_sources=m32_cuda_source(instances) + extra_cuda,
                       functions=["m32_launch", *extra_funcs], extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def m32_units(w, layout=0):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def m32_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def m32_to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def m32_bf16_bytes(v):
    r, c = v.shape[:2]
    words = m32_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


def m32_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(M32_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = m32_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)


def m32_c12_unpack(data, base, esc):
    """Inverse of m32_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(M32_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def m32_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v


def m32_pack_format(w, fmt, layout=0):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [m32_units(hi), m32_units(lo)]
    else:
        mats = [m32_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([m32_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = m32_c12_bytes(v)
        if not torch.equal(m32_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(m32_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}


def m32_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk


def m32_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = m32_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, M32_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > M32_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = m32_to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}


def m32_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.m32_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)


# H100-selected candidates; H200 confirmation is recorded separately.
M32_TABLE_M = {}
M32_MAX_M = 32
M32_TABLE_MT = {
    ('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)),
    ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)),
    ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)),
    ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)),
    ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
}

def m32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0


def m32_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def m32_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None


def m32_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if m32_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))


def m32_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if m32_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \\
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True


def m32_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows


def m32_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == "m" else 8 * key[2]
    rows = m32_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    layout = 9 if len(inst) == 16 and inst[14] >= 9 else 5 if len(inst) == 16 and inst[14] == 5 else 0
    pkey = (layer, rows, fmt, layout)
    if pkey not in packs:
        packs[pkey] = m32_pack_format(w[:rows].contiguous(), fmt, layout)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = m32_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        total_mt = inst[1] * (inst[15] if len(inst) == 16 else 1)
        lo = 1 if total_mt == 1 else 4 * total_mt + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * total_mt) // 2, 8 * total_mt})
        streams[vkey] = m32_verify_onehot(ext, inst_id[inst], sp, m32_exact(w_rows, fmt), cfg, fixed_m or 8 * total_mt) and \\
            m32_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


def prepare_m32(weights, table_m=None, table_mt=None, name="m32_gemv"):
    table_m = dict(M32_TABLE_M if table_m is None else table_m)
    table_mt = dict(M32_TABLE_MT if table_mt is None else table_mt)
    entries = [((layer, "m", m), v) for (layer, m), v in table_m.items()] + \\
              [((layer, "mt", mt), v) for (layer, mt), v in table_mt.items()]
    specialized = []
    for key, (inst, cfg) in entries:
        if len(inst) == 7:
            layer, kind, m = key
            fixed_m = m if kind == "m" else 0
            rows = m32_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
            inst = inst + (fixed_m, rows, M32_LAYER_K[layer], *cfg)
        specialized.append((key, (inst, cfg)))
    entries = specialized
    instances = []
    for _, (inst, _) in entries:
        instances.append(inst)
        if m32_bf16_twin(inst):
            instances.append(m32_bf16_twin(inst))
    instances = list(dict.fromkeys(instances))
    st = {"plans": {}}
    if not instances:
        return st
    ext = m32_build(instances, name)
    st["ext"] = ext
    inst_id = {inst: i for i, inst in enumerate(instances)}
    packs, streams = {}, {}
    for key, (inst, cfg) in sorted(entries):
        layer = key[0]
        plan = m32_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None and m32_bf16_twin(inst):
            plan = m32_plan(ext, inst_id, packs, streams, weights[layer], layer, key, m32_bf16_twin(inst), cfg)
        if plan is not None:
            st["plans"][key] = plan
    del packs
    st["outputs"] = {layer: torch.empty((M32_MAX_M, w.shape[0]), dtype=w.dtype, device=w.device)
                     for layer, w in weights.items() if any(key[0] == layer for key in st["plans"])}
    return st


def run_m32(x, layer, n, st):
    if x.ndim != 2:
        return None
    m = x.shape[0]
    if not 9 <= m <= M32_MAX_M:
        return None
    sp = st["plans"].get((layer, "m", m)) or st["plans"].get((layer, "mt", m32_mt(m)))
    if sp is None or n != sp["rows"] or x.dtype != torch.bfloat16 or x.shape[1] != M32_LAYER_K[layer] or not x.is_cuda:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((m, n), dtype=st["outputs"][layer].dtype, device=x.device)
    if m32_launch_raw(st["ext"], sp["inst_id"], sp, x, out, n, sp["cfg"]) != 0:
        return None
    return out


# ---- wide2/wide2_kernels.py ----











def prepare_wide2(*args, **kwargs):  # plain build: path never routed
    return {"configs": {}}


def run_wide2(x, layer, n, st):
    m = x.shape[0]
    cfg = st["configs"].get((m, layer))
    if cfg is None or m > 256 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    weight = st["weights"].get(layer)
    if weight is None or weight.shape != (n, x.shape[1]) or weight.dtype != torch.bfloat16:
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = st["ext"].launch(x, weight, out, *cfg, 0)
    if rc:
        raise RuntimeError(f"wide2 launch failed: {rc}")
    return out


# ---- router/router_kernels.py ----



def _mma(n):
    regs = ', '.join(f'%{i}' for i in range(n // 2))
    outs = ', '.join(f'"+f"(d[{i}])' for i in range(n // 2))
    return f\'\'\'__device__ __forceinline__ void rr_mma_{n}(float* d, uint64_t a, uint64_t b) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));
}}\'\'\'


ROUTER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void rr_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 rr_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rr_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rr_init(bars+i*8,1); if constexpr(PIPE&2) rr_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rr_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rr_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rr_desc(x+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
      if constexpr(SW) { @@CALL_H@@; @@CALL_L@@; }
      else { @@CALL_NH@@; @@CALL_NL@@; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rr_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,rr_pull(rr_map(base+v*16,r)));
      emit(v,sum);
    }
    rr_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rr_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rr_sync();
  }
}

typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE>
int rr_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rr_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rr_map_host(&tw,w,64,256*128*2,NR*2);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rr_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
@@SCALAR@@
"""

ROUTER_CPP = \'\'\'#include <pybind11/pybind11.h>
#include <stdint.h>
int rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
int rr_scalar(int64_t,int64_t,int64_t,int,int64_t,int);
int rr_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);
\'\'\'


def build_router(configs):
    src = ROUTER_CUDA.replace('@@MMA@@', '\\n'.join(_mma(n) for n in sorted({c[0] for c in configs})))
    for tag, a, b in [('H', 'dh', 'dx'), ('L', 'dl', 'dx'), ('NH', 'dx', 'dh'), ('NL', 'dx', 'dl')]:
        src = src.replace('@@CALL_' + tag + '@@', ' '.join(f'if constexpr(BN=={n}) rr_mma_{n}(acc,{a},{b});' for n in sorted({c[0] for c in configs})))
    cases = '\\n'.join(f'case {i}: return rr_launch_t<{",".join(map(str,c))}>(w,x,out,m,stream,query);' for i,c in enumerate(configs))
    src = src.replace('@@CASES@@',cases).replace('@@SCALAR@@', ROUTER_SCALAR + ROUTER_SMALL)
    name = 'router_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, ROUTER_CPP, cuda_sources=src, functions=['rr_launch','rr_scalar','rr_small'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,verbose=False)


def pack_router(w, nr):
    hi = w.to(torch.bfloat16)
    lo = (w-hi.float()).to(torch.bfloat16)
    return torch.stack([p.view(256//nr,nr,128,64).permute(0,2,1,3) for p in (hi,lo)],dim=2).contiguous().view(-1,64)


def prepare_candidates(weights, configs):
    w = weights['router'].contiguous()
    return {'ext':build_router(configs), 'configs':configs,'weight':w,
            'packed':{nr:pack_router(w,nr) for nr in {64 if c[3] else c[0] for c in configs}}}


def run_candidate(x, st, index):
    out = torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if index == -1:
        rc = st['ext'].rr_scalar(st['weight'].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    else:
        cfg = st['configs'][index]
        w = st['packed'][64 if cfg[3] else cfg[0]]
        rc = st['ext'].rr_launch(index,w.data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    if rc:
        raise RuntimeError(f'router launch failed: config={index}, rc={rc}')
    return out


# Configuration: WGMMA N, K splits, stages, swap operands, reduction, pipeline flags.
# Reduction 0 pulls, 1 pushes with a final barrier, 2 relies on destination byte completion.
# Pipeline bits: 1 keeps one MMA group in flight, 2 adds a producer, 4 initializes reduction first.
ROUTER_CONFIGS = [(32,16,4,1,2,1), (32,8,4,0,2,1), (64,4,8,1,2,3)]


def prepare_router(weights) -> dict:
    w = weights.get('router')
    if w is None or w.shape != (256,8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {'enabled':False}
    if torch.cuda.get_device_capability(w.device) != (9,0):
        return {'enabled':False}
    st = prepare_candidates(weights, ROUTER_CONFIGS)
    st['small'] = {(16,8):pack_small_router(w,16,8)}
    st['enabled'] = True
    for m in (1,8,16,32,128,256):
        x = torch.zeros((m,8192),dtype=torch.bfloat16,device=w.device)
        run_router(x,'router',256,st)
    torch.cuda.synchronize(w.device)
    return st


def run_router(x, layer, n, st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'router' or n != 256:
        return None
    if x.ndim != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.device != st['weight'].device or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    if not 1 <= m <= 256:
        return None
    if m == 1:
        return run_candidate(x,st,-1)
    if m <= 16:
        return run_small_candidate(x,st)
    return run_candidate(x,st,0 if m <= 32 else 1 if m <= 128 else 2)


ROUTER_SCALAR = r"""
template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
"""

ROUTER_SMALL = r"""
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return rr_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return rr_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return rr_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

"""


def pack_small_router(w, s=16, wk=8):
    hi=w.to(torch.bfloat16);lo=(w-hi.float()).to(torch.bfloat16)
    def units(v):
        v=v.view(16,2,8,128,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(16,128,32,4,8)
        return v.permute(0,1,3,2,4)
    data=torch.cat([units(hi),units(lo)],dim=2).contiguous()
    ku=128//s//wk
    return data.view(16,s,wk,ku,8,32,8).permute(3,1,0,2,4,5,6).contiguous()


def run_small_candidate(x,st,s=16,wk=8):
    out=torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    rc=st['ext'].rr_small(st['small'][s,wk].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],s,wk,torch.cuda.current_stream().cuda_stream,0)
    if rc:raise RuntimeError(f'router small launch failed: {rc}')
    return out



V9_SELECTED_ROUTES = []


# ---- qkv/qkv_kernels.py ----















# ---- qkv_sm/qkv_sm_kernels.py ----


































# H100-selected candidates; H200 confirmation is recorded separately.




















# H100 finalists. H200 routing stays disabled until the dated judge gate is used.


def prepare_qkv(*args, **kwargs):  # plain build: path never routed
    return {}


def run_qkv(*args, **kwargs):  # plain build: path never routed
    return None

# ---- router2/router2_kernels.py ----



def rt2_mma(n):
    regs = ', '.join(f'%{i}' for i in range(n // 2))
    outs = ', '.join(f'"+f"(d[{i}])' for i in range(n // 2))
    return f\'\'\'__device__ __forceinline__ void rt2_mma_{n}(float* d, uint64_t a, uint64_t b) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));
}}\'\'\'


rt2_ROUTER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define rt2_RD __device__ __forceinline__
rt2_RD uint32_t rt2_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
rt2_RD void rt2_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rt2_RD void rt2_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rt2_RD void rt2_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
rt2_RD void rt2_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
rt2_RD uint32_t rt2_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
rt2_RD void rt2_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
rt2_RD float4 rt2_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
rt2_RD void rt2_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
rt2_RD uint64_t rt2_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
rt2_RD void rt2_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rt2_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rt2_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rt2_expect(b,SB);
    rt2_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rt2_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rt2_init(bars+i*8,1); if constexpr(PIPE&2) rt2_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rt2_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rt2_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rt2_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rt2_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rt2_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rt2_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rt2_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rt2_desc(x+q*32),dh=rt2_desc(w+q*32),dl=rt2_desc(w+WB+q*32);
      if constexpr(SW) { @@CALL_H@@; @@CALL_L@@; }
      else { @@CALL_NH@@; @@CALL_NL@@; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rt2_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rt2_add(sum,rt2_pull(rt2_map(base+v*16,r)));
      emit(v,sum);
    }
    rt2_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rt2_push(rt2_map(addr,dst),val,rt2_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rt2_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rt2_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rt2_sync();
  }
}

typedef CUresult (*rt2_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rt2_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box,int promo) {
  static rt2_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,(promo==64?CU_TENSOR_MAP_L2_PROMOTION_L2_64B:promo==128?CU_TENSOR_MAP_L2_PROMOTION_L2_128B:promo==0?CU_TENSOR_MAP_L2_PROMOTION_NONE:CU_TENSOR_MAP_L2_PROMOTION_L2_256B),CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE,int WP=256,int XP=256>
int rt2_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rt2_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rt2_map_host(&tw,w,64,256*128*2,NR*2,WP);if(e)return e;
  e=rt2_map_host(&tx,x,8192,m,TM,XP);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rt2_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
@@SCALAR@@
"""

rt2_ROUTER_CPP = \'\'\'#include <pybind11/pybind11.h>
#include <stdint.h>
int rt2_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
int rt2_scalar(int64_t,int64_t,int64_t,int,int64_t,int);
int rt2_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);
\'\'\'


def rt2_build_router(configs):
    src = rt2_ROUTER_CUDA.replace('@@MMA@@', '\\n'.join(rt2_mma(n) for n in sorted({c[0] for c in configs})))
    for tag, a, b in [('H', 'dh', 'dx'), ('L', 'dl', 'dx'), ('NH', 'dx', 'dh'), ('NL', 'dx', 'dl')]:
        src = src.replace('@@CALL_' + tag + '@@', ' '.join(f'if constexpr(BN=={n}) rt2_mma_{n}(acc,{a},{b});' for n in sorted({c[0] for c in configs})))
    cases = '\\n'.join(f'case {i}: return rt2_launch_t<{",".join(map(str,c))}>(w,x,out,m,stream,query);' for i,c in enumerate(configs))
    src = src.replace('@@CASES@@',cases).replace('@@SCALAR@@', rt2_ROUTER_SCALAR + rt2_ROUTER_SMALL)
    name = 'router2_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, rt2_ROUTER_CPP, cuda_sources=src, functions=['rt2_launch','rt2_scalar','rt2_small'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,verbose=False)


def rt2_pack_router(w, nr):
    hi = w.to(torch.bfloat16)
    lo = (w-hi.float()).to(torch.bfloat16)
    return torch.stack([p.view(256//nr,nr,128,64).permute(0,2,1,3) for p in (hi,lo)],dim=2).contiguous().view(-1,64)


def rt2_prepare_candidates(weights, configs):
    w = weights['router'].contiguous()
    return {'ext':rt2_build_router(configs), 'configs':configs,'weight':w,
            'packed':{nr:rt2_pack_router(w,nr) for nr in {64 if c[3] else c[0] for c in configs}}}


def rt2_run_candidate(x, st, index):
    out = torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if index == -1:
        rc = st['ext'].rt2_scalar(st['weight'].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    else:
        cfg = st['configs'][index]
        w = st['packed'][64 if cfg[3] else cfg[0]]
        rc = st['ext'].rt2_launch(index,w.data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    if rc:
        raise RuntimeError(f'router launch failed: config={index}, rc={rc}')
    return out


# Configuration: WGMMA N, K splits, stages, swap, reduction, pipeline, W/x L2 promotion.
# Reduction 0 pulls, 1 pushes with a final barrier, 2 relies on destination byte completion.
# Pipeline bits: 1 keeps one MMA group in flight, 2 adds a producer, 4 initializes reduction first.
rt2_ROUTER_CONFIGS = [(32,16,4,1,2,1,256,256), (32,8,4,0,2,1,256,256),
                      (64,8,6,1,2,1,64,64), (64,4,8,1,2,3,256,256)]


def prepare_router2(weights) -> dict:
    w = weights.get('router')
    if w is None or w.shape != (256,8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {'enabled':False}
    if torch.cuda.get_device_capability(w.device) != (9,0):
        return {'enabled':False}
    st = rt2_prepare_candidates(weights, rt2_ROUTER_CONFIGS)
    st['small'] = {(16,8):rt2_pack_small_router(w,16,8)}
    st['enabled'] = True
    for m in (1,8,16,32,64,128,256):
        x = torch.zeros((m,8192),dtype=torch.bfloat16,device=w.device)
        run_router2(x,'router',256,st)
    torch.cuda.synchronize(w.device)
    return st


def run_router2(x, layer, n, st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'router' or n != 256:
        return None
    if x.ndim != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.device != st['weight'].device or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    if not 1 <= m <= 256:
        return None
    if m == 1:
        return rt2_run_candidate(x,st,-1)
    if m <= 16:
        return rt2_run_small_candidate(x,st)
    return rt2_run_candidate(x,st,0 if m <= 32 else 1 if m <= 64 else 2 if m <= 128 else 3)


rt2_ROUTER_SCALAR = r"""
template<int M, int NT, int ST>
__global__ void rt2_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rt2_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rt2_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
"""

rt2_ROUTER_SMALL = r"""
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rt2_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rt2_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rt2_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rt2_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rt2_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rt2_push(rt2_map(rt2_smem(recv+rank*NI+v),0),sum,rt2_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rt2_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rt2_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rt2_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=rt2_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rt2_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define rt2_RSM(S,W) if(s==S && wk==W) {if(m<=8)return rt2_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return rt2_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return rt2_small_t<4,S,W>(w,x,out,m,stream,query);}
rt2_RSM(8,8) rt2_RSM(16,8) rt2_RSM(16,4)
return -99;
}

"""


def rt2_pack_small_router(w, s=16, wk=8):
    hi=w.to(torch.bfloat16);lo=(w-hi.float()).to(torch.bfloat16)
    def units(v):
        v=v.view(16,2,8,128,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(16,128,32,4,8)
        return v.permute(0,1,3,2,4)
    data=torch.cat([units(hi),units(lo)],dim=2).contiguous()
    ku=128//s//wk
    return data.view(16,s,wk,ku,8,32,8).permute(3,1,0,2,4,5,6).contiguous()


def rt2_run_small_candidate(x,st,s=16,wk=8):
    out=torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    rc=st['ext'].rt2_small(st['small'][s,wk].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],s,wk,torch.cuda.current_stream().cuda_stream,0)
    if rc:raise RuntimeError(f'router small launch failed: {rc}')
    return out

# ---- olayer/olayer_kernels.py ----




OLAYER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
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
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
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
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
"""

OLAYER_CPP = \'\'\'#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
\'\'\'


def olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        functions.append(f\'\'\'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}\'\'\')
    cases = '\\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);' for i,c in enumerate(configs))
    calls = '\\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns)
    return OLAYER_CUDA.replace('@@MMA@@','\\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)


def build_olayer(configs):
    for cfg in configs:
        bn,bk,st,pipe,pack,hint,*groups = cfg
        tw = groups[0] if groups else 1
        if (bn<16 or bn>256 or bn%8 or bk not in (64,128,256) or st<1
                or st*((64+bn*tw)*bk*2+16)>227000 or pipe not in (0,1,2,3)
                or (pipe&1 and st<2) or pack not in (0,1,2) or hint not in (0,1)
                or tw not in (1,2) or bn*tw>256 or (tw>1 and not pipe&2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name,OLAYER_CPP,cuda_sources=source,functions=['ol_launch'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True,with_pytorch_error_handling=False)


def pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64,device=weight.device)[None,:] ^ ((torch.arange(64,device=weight.device)[:,None]&7)*8)
    tiled = weight.reshape(128,64,16,64).permute(0,2,1,3)
    return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()


# Token tile, K tile, stages, pipeline flags, packed weight, L2 hints.
OLAYER_PRIMARY_CONFIGS = [(16,256,3,3,1,1),(32,128,8,1,1,1),(64,128,4,3,1,1),
                         (128,128,4,3,1,1),(128,64,5,3,1,1,2)]
OLAYER_NEARBY_CONFIGS = {
    bn: (bn,128,4,3,1,1) if bn<=128 else (bn,64,min(8,227000//((64+bn)*128+16)),3,1,1)
    for bn in range(72,249,8)
}
OLAYER_CONFIGS = list(dict.fromkeys(OLAYER_PRIMARY_CONFIGS+list(OLAYER_NEARBY_CONFIGS.values())))


def prepare_olayer_candidates(weights,configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled':True,'ext':build_olayer(configs),'configs':configs,'weight':weight,
            'packed':pack_olayer(weight) if any(c[4]==1 for c in configs) else None,
            'tiled32':weight.reshape(256,32,16,64).permute(0,2,1,3).contiguous() if any(c[4]==2 for c in configs) else None}


def run_olayer_candidate(x,st,index) -> torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack==2 else st['packed'] if pack==1 else st['weight']
    out = torch.empty((x.shape[0],8192),device=x.device,dtype=torch.bfloat16)
    rc = st['ext'].ol_launch(index,x.data_ptr(),weight.data_ptr(),out.data_ptr(),x.shape[0],torch.cuda.current_stream().cuda_stream,0)
    if rc:
        raise RuntimeError(f'olayer launch failed: {rc}, config={st["configs"][index]}')
    return out


def prepare_olayer(weights) -> dict:
    weight = weights.get('o')
    if weight is None or weight.shape != (8192,1024) or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return {'enabled':False}
    if torch.cuda.get_device_capability(weight.device) != (9,0):
        return {'enabled':False}
    st = prepare_olayer_candidates(weights,OLAYER_CONFIGS)
    st['token_configs'] = {bn:OLAYER_CONFIGS.index(cfg) for bn,cfg in OLAYER_NEARBY_CONFIGS.items()}
    for index,cfg in enumerate(OLAYER_CONFIGS):
        m = cfg[0]*(cfg[6] if len(cfg)>6 else 1)
        run_olayer_candidate(torch.zeros((m,1024),dtype=torch.bfloat16,device=weight.device),st,index)
    torch.cuda.synchronize(weight.device)
    return st


def run_olayer(x,layer,n,st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'o' or n != 8192:
        return None
    if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.device != st['weight'].device or x.data_ptr()%16 or not 1 <= x.shape[0] <= 256:
        return None
    m = x.shape[0]
    if 65<=m<=224:
        index = st['token_configs'][((m+7)//8)*8]
        return run_olayer_candidate(x,st,index)
    return None

# ---- cpstage/cpstage_kernels.py ----


CPS32_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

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

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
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

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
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
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

M32D uint64_t cps32_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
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

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
M32D void cps32_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
M32D void cps32_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) cps32_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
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
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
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
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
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
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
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

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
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
@@CASES@@
    default: return -99;
  }
}
"""

CPS32_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int cps32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""




CPS32_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

CPS32_LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}

CPS32_ESC_CAP = 32


def cps32_units(w, layout=0):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def cps32_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def cps32_to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)

def cps32_bf16_bytes(v):
    r, c = v.shape[:2]
    words = cps32_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def cps32_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(CPS32_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = cps32_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)

def cps32_c12_unpack(data, base, esc):
    """Inverse of cps32_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(CPS32_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def cps32_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v

def cps32_pack_format(w, fmt, layout=0):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [cps32_units(hi), cps32_units(lo)]
    else:
        mats = [cps32_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([cps32_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = cps32_c12_bytes(v)
        if not torch.equal(cps32_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(cps32_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}

def cps32_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk

def cps32_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = cps32_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, CPS32_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > CPS32_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = cps32_to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}

def cps32_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.cps32_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)



CPS32_TABLE_MT = {
    ('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)),
    ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)),
    ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)),
    ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)),
    ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
}

def cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0

def cps32_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full

def cps32_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def cps32_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if cps32_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def cps32_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if cps32_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \\
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True

def cps32_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def cps32_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == "m" else 8 * key[2]
    rows = cps32_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    layout = 9 if len(inst) == 16 and inst[14] >= 9 else 5 if len(inst) == 16 and inst[14] == 5 else 0
    pkey = (layer, rows, fmt, layout)
    if pkey not in packs:
        packs[pkey] = cps32_pack_format(w[:rows].contiguous(), fmt, layout)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = cps32_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        total_mt = inst[1] * (inst[15] if len(inst) == 16 else 1)
        lo = 1 if total_mt == 1 else 4 * total_mt + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * total_mt) // 2, 8 * total_mt})
        streams[vkey] = cps32_verify_onehot(ext, inst_id[inst], sp, cps32_exact(w_rows, fmt), cfg, fixed_m or 8 * total_mt) and \\
            cps32_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)



CPSSM_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

CPSSD int4 cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint4 cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint32_t cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

CPSSD uint32_t cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

CPSSD void cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
CPSSD void cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = cpssm_prmt(T0, T1, cm);
  const uint32_t hhi = cpssm_prmt(T0, T1, cm >> 16);
  a[0] = cpssm_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = cpssm_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = cpssm_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = cpssm_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void cpssm_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
CPSSD void cpssm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) cpssm_never(p);
}

CPSSD uint32_t cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

CPSSD uint32_t cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

CPSSD void cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPSSD void cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPSSD void cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPSSD void cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPSSD bool cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

CPSSD uint64_t cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
CPSSD void cpssm_wait_bar(uint32_t bar) {
  if (cpssm_mbar_try(bar)) return;
  const uint64_t t0 = cpssm_gtime();
  while (!cpssm_mbar_try(bar))
    if (cpssm_gtime() - t0 > 20000000ull) __trap();
}

CPSSD void cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPSSD float4 cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPSSD void cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void cpssm_store(float* p, float v) { *p = v; }

template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPSSD void cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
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
      cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
CPSSD void cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
CPSSD void cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) cpssm_gemv(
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
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        cpssm_mbar_init(bar, 1);
        cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        cpssm_fence_init();
      }
      cpssm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = cpssm_lde(esc + (size_t)gw * 32 + lane);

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
              const uint32_t dst=cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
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
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = cpssm_ldx(xp);
          xv[slot][n][1] = cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    cpssm_order_point(m, outp);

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
          cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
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
          cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) cpssm_patch<NA * 16>(A[j], nxt);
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
                  cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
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
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) cpssm_store(out, 1.f);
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
                cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);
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
            cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = cpssm_mapa(bar, 0);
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
                    else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            cpssm_wait_bar(bar);
            cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
            cpssm_cl_wait();
            const uint32_t rbar = cpssm_mapa(bar, 0);
            cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            cpssm_wait_bar(bar);
            cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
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
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = cpssm_smem_optin() - (int)fa.sharedSizeBytes;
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

int cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""

CPSSM_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""




CPSSM_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

CPSSM_LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}

CPSSM_ESC_CAP = 32


def cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(CPSSM_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)

def cpssm_c12_unpack(data, base, esc):
    """Inverse of cpssm_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(CPSSM_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def cpssm_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v

def cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [cpssm_units(hi), cpssm_units(lo)]
    else:
        mats = [cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = cpssm_c12_bytes(v)
        if not torch.equal(cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}

def cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk

def cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = cpstage___to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}

def cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.cpssm_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)

CPSSM_TABLE_M = {
    ("router", 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8)),
}

CPSSM_TABLE_MT = {
    ("pooler", 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)),
    ("qkv_gate", 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)),
    ("o", 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)),
    ("o", 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)),
    ("unpooler", 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)),
    ("router", 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8)),
}


CPSSM_TABLE_M.update({
    ("router", 8): CPSSM_TABLE_MT[("router", 1)],
    ("qkv_gate", 8): CPSSM_TABLE_MT[("qkv_gate", 1)],
    ("pooler", 8): CPSSM_TABLE_MT[("pooler", 1)],
    ("o", 8): CPSSM_TABLE_MT[("o", 1)],
    ("unpooler", 1): CPSSM_TABLE_MT[("unpooler", 1)],
    ("unpooler", 8): CPSSM_TABLE_MT[("unpooler", 1)],
})

CPSSM_TABLE_MT[('pooler', 2)] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))

CPSSM_TABLE_MT[('pooler', 4)] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))

CPSSM_TABLE_MT[('qkv_gate', 2)] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))

CPSSM_TABLE_MT[('unpooler', 2)] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))


def cpssm_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full

def cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \\
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True

def cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == "m" else 8 * inst[1]
    rows = cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = cpssm_verify_onehot(ext, inst_id[inst], sp, cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and \\
            cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def cpstage___to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')


def cps_build(family, instances, depth):
    is32 = family == 'm32'
    prefix = 'cps32_' if is32 else 'cpssm_'
    template = CPS32_CUDA_TEMPLATE if is32 else CPSSM_CUDA_TEMPLATE
    cpp = CPS32_CPP if is32 else CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == (16 if is32 else 14) else inst + (0, 1) if is32 and len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix+'launch'],
                       extra_cuda_cflags=['-O3','-lineinfo','-Xptxas=-v','-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def prepare_cps(weights, depth=None, layers=CPS_LAYERS, buckets=(2,4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple(layer for layer in layers if layer in ('pooler','unpooler'))
        for bucket,selected_depth in ((2,2),(4,1)):
            if bucket in buckets and selected_layers:
                part = prepare_cps(weights,selected_depth,selected_layers,(bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0,1,2,3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm','m32'):
        table = CPSSM_TABLE_MT if family == 'sm' else CPS32_TABLE_MT
        entries = []
        for (layer, bucket), (inst, cfg) in table.items():
            is_policy = include_policy and family == 'sm' and layer in CPS_LAYERS and bucket == 1 and inst[4] in (2,3)
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and (layer,bucket) in CPS32_TABLE_MT:
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0,rows,CPSSM_LAYER_K[layer],*cfg)
            entries.append(((layer,'mt',bucket),(inst,cfg)))
        if include_policy and family == 'sm':
            for (layer,m),(inst,cfg) in CPSSM_TABLE_M.items():
                if layer not in CPS_LAYERS or layer not in weights or inst[4] not in (2,3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m,rows,CPSSM_LAYER_K[layer],*cfg)
                entries.append(((layer,'m',m),(inst,cfg)))
        if not entries:
            continue
        twin = cpssm_bf16_twin if family == 'sm' else cps32_bf16_twin
        instances = list(dict.fromkeys(inst for _,(inst,_) in entries for inst in (inst,twin(inst)) if inst is not None))
        ext = cps_build(family,instances,depth)
        ids = {inst:i for i,inst in enumerate(instances)}
        plan_fn = cpssm_plan if family == 'sm' else cps32_plan
        packs, streams = {}, {}
        for key,(inst,cfg) in entries:
            sp = plan_fn(ext,ids,packs,streams,weights[key[0]],key[0],key,inst,cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext,ids,packs,streams,weights[key[0]],key[0],key,chosen,cfg)
            if sp is not None:
                st['plans'][key] = dict(sp,ext=ext,family=family,inst=chosen,depth=depth)
    return st


def cps_launch(sp, x, out, n, policy=0, query=0):
    fn = cps32_launch_raw if sp['family'] == 'm32' else cpssm_launch_raw
    return fn(sp['ext'],sp['inst_id'],sp,x,out,n,sp['cfg'],query+policy*100)


def run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        return None
    m = x.shape[0]
    sp = st['plans'].get((layer,'m',m)) or st['plans'].get((layer,'mt',cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or x.shape[1] != CPS32_LAYER_K[layer] or not x.is_cuda:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        return None
    out = torch.empty((m,n),dtype=torch.float32 if layer == 'router' else torch.bfloat16,device=x.device)
    rc = cps_launch(sp,x,out,n,st.get('policy',0))
    if rc:
        raise RuntimeError(f'cpstage launch failed: {rc}')
    return out





"""BF16 cuBLASLt projections with offline descriptors and a cold-L2 tuning probe."""
import statistics
import time
import torch
from torch.utils.cpp_extension import load_inline
tt_lt__LT_CPP = r"""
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
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
                                      is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
    }
    cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (epi) {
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
    // Algo 66 reports INPUT_16F even for CUDA_R_16BF descriptors in cuBLASLt 13.
    // The descriptors fix BF16 storage; reject TF32 and require FP32 accumulators.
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
        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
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
      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids.size(), ids.data(), &id_count));
    for (int i = 0; i < id_count; ++i) {
      cublasLtMatmulAlgo_t a{};
      if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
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
"""
tt_lt__LT_EXT = None
tt_lt__LT_WORKSPACE_BYTES = 128 << 20
tt_lt__LT_LAYERS = ('qkv_gate', 'o', 'pooler', 'unpooler')
tt_lt__LT_H200_FIXED = {(256, 'o'): (2, 0, [66, 17, 1, 0, 0, 0, 35, 0, 2]), (128, 'unpooler'): (2, 0, [66, 18, 1, 0, 0, 3, 35, 0, 5]), (256, 'unpooler'): (3, 0, [66, 20, 1, 0, 0, 4, 35, 0, 2]), (128, 'qkv_gate'): (0, 0, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (256, 'qkv_gate'): (0, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (128, 'pooler'): (2, 0, [66, 15, 1, 0, 0, 4, 35, 0, 2]), (256, 'pooler'): (3, 0, [66, 18, 1, 0, 0, 0, 35, 0, 2])}
tt_lt__LT_H200_VERSION = 130101

def tt_lt__lt_build():
    global tt_lt__LT_EXT
    if tt_lt__LT_EXT is None:
        tt_lt__LT_EXT = load_inline(name='muse_cublaslt_v1', cpp_sources=tt_lt__LT_CPP, with_cuda=True, extra_cflags=['-O3', '-std=c++20'], extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)
    return tt_lt__LT_EXT

def tt_lt__lt_state(weights: dict) -> dict:
    ext = tt_lt__lt_build()
    device = weights['qkv_gate'].device
    workspace = torch.empty(tt_lt__LT_WORKSPACE_BYTES, device=device, dtype=torch.uint8)
    return {'ext': ext, 'version': ext.version(), 'context': ext.Context(workspace), 'configs': {}, 'weights': {name: weights[name].contiguous() for name in tt_lt__LT_LAYERS}, 'packed': {}, 'workspace': workspace}

def tt_lt__lt_plan(st: dict, layer: str, m: int, layout: int, epilogue: int):
    w = st['weights'][layer]
    n, k = w.shape
    if layout >= 2:
        if layer not in st['packed']:
            st['packed'][layer] = w.t().contiguous()
        w = st['packed'][layer]
    return st['ext'].Plan(st['context'], w, m, n, k, layout, epilogue)

def tt_lt_prepare_cublaslt(weights: dict) -> dict:
    device = weights['qkv_gate'].device
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (9, 0) or not tt_lt__LT_H200_FIXED:
        return {'configs': {}}
    st = tt_lt__lt_state(weights)
    if tt_lt__LT_H200_VERSION is not None and st['version'] != tt_lt__LT_H200_VERSION:
        return {'configs': {}}
    for key, descriptor in tt_lt__LT_H200_FIXED.items():
        m, layer = key
        layout, epilogue, config = descriptor
        plan = tt_lt__lt_plan(st, layer, m, layout, epilogue)
        index = plan.restore(list(config))
        if index < 0 or plan.metadata()[index][:9] != list(config):
            continue
        x = torch.zeros((m, st['weights'][layer].shape[1]), device=device, dtype=torch.bfloat16)
        out = torch.empty((m, st['weights'][layer].shape[0]), device=device, dtype=torch.bfloat16)
        if plan.run(x, out, index) == 0:
            st['configs'][key] = (plan, index)
    torch.cuda.synchronize(device)
    return st

def tt_lt_run_cublaslt(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    entry = st['configs'].get((x.shape[0], layer))
    if entry is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    w = st['weights'][layer]
    if x.device != w.device or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, x.shape[1]) or x.data_ptr() % 256:
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = entry[0].run(x, out, entry[1])
    if rc:
        raise RuntimeError(f'cuBLASLt launch failed: status {rc}')
    return out

"""Experimental lossless BF16 register-A WGMMA projections, one launch per call."""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline













def tt_mw_prepare_m32w(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_mw_run_m32w(*args, **kwargs):  # plain build: path never routed
    return None

V9_SELECTED_ROUTES = [{'m': 32, 'layer': 'o', 'name': 'ol_1', 'module': 'ol_v8', 'config': [32, 128, 8, 1, 1, 1]}, {'m': 32, 'layer': 'pooler', 'name': 'cps', 'module': 'cps_v8'}, {'m': 32, 'layer': 'unpooler', 'name': 'mw', 'module': 'mw'}, {'m': 128, 'layer': 'pooler', 'name': 'lt', 'module': 'lt'}, {'m': 128, 'layer': 'unpooler', 'name': 'lt', 'module': 'lt'}, {'m': 256, 'layer': 'pooler', 'name': 'lt', 'module': 'lt'}, {'m': 256, 'layer': 'qkv_gate', 'name': 'lt', 'module': 'lt'}]


def prepare_v9(weights: Weights) -> dict:
    state = {name: w.contiguous() for name, w in weights.items()}
    hi = weights['router'].to(torch.bfloat16)
    state['router_hi_t'] = hi.t().contiguous()
    state['router_lo_t'] = (weights['router']-hi.float()).to(torch.bfloat16).t().contiguous()
    state['router_weight'] = weights['router']
    state['sm'] = prepare_small_m(weights)
    state['m32'] = prepare_m32(weights)
    state['wide2'] = prepare_wide2(weights)
    state['router'] = prepare_router(weights)
    state['qkv'] = prepare_qkv(weights)
    if state['qkv'].get('large') is not None:
        state['qkv']['is_enabled'] = True
    state['router2'] = prepare_router2(weights)
    state['olayer'] = prepare_olayer(weights)
    state['cps'] = prepare_cps(weights)
    state['new_lt'] = tt_lt_prepare_cublaslt(weights)
    state['new_mw'] = tt_mw_prepare_m32w(weights)
    for row in V9_SELECTED_ROUTES:
        m, layer = row['m'], row['layer']
        weight = weights[layer]
        n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
        x = torch.zeros((m, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
        candidate_v9({'x': x, 'config': {'m': m, 'n': n, 'k': weight.shape[1], 'layer': layer}}, state)
    torch.cuda.synchronize(weights['qkv_gate'].device)
    return state





def candidate_sglang(x: torch.Tensor, layer: str, n: int, state: dict) -> torch.Tensor:
    if layer != 'router':
        return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)
    if x.shape[0] <= 8:
        return F.linear(x.float(), state['router_weight'])
    output = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
    output += torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
    return output


def candidate_v8(data: Inputs, state: dict) -> torch.Tensor:
    x, layer, n = data['x'], data['config']['layer'], data['config']['n']
    m = x.shape[0]
    output = None
    if layer == 'router':
        if 2 <= m <= 8:
            output = run_small_m(x, layer, n, state['sm'])
        elif 65 <= m <= 192:
            output = run_router2(x, layer, n, state['router2'])
        if output is None:
            output = run_router(x, layer, n, state['router'])
    elif layer == 'qkv_gate' and m == 128:
        output = run_qkv(x, layer, n, state['qkv'])
    elif layer == 'o' and 65 <= m <= 224:
        output = run_olayer(x, layer, n, state['olayer'])
    elif layer in ('pooler', 'unpooler') and 9 <= m <= 16:
        output = run_cps(x, layer, n, state['cps'])
    if output is None and 9 <= m <= 32:
        output = run_m32(x, layer, n, state['m32'])
    if output is None and m <= 32:
        output = run_small_m(x, layer, n, state['sm'])
    if output is None and 64 < m <= 256:
        output = run_wide2(x, layer, n, state['wide2'])
    return candidate_sglang(x, layer, n, state) if output is None else output





def candidate_base(data: Inputs, state: dict) -> torch.Tensor:
    x, layer, n = data['x'], data['config']['layer'], data['config']['n']
    if layer == 'router' and x.shape[0] <= 16:
        output = run_router(x, layer, n, state['router'])
        return candidate_sglang(x, layer, n, state) if output is None else output
    return candidate_v8(data, state)



def candidate_v9(data: Inputs, state: dict) -> torch.Tensor:
    x, layer, n = data['x'], data['config']['layer'], data['config']['n']
    m = x.shape[0]
    if layer == 'o' and m == 32 and n == 8192 and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        output = run_olayer_candidate(x, state['olayer'], OLAYER_CONFIGS.index((32, 128, 8, 1, 1, 1)))
        if output is not None:
            return output
    if layer == 'pooler' and m == 32:
        output = run_cps(x, layer, n, state['cps'])
        if output is not None:
            return output
    if layer == 'unpooler' and m == 32:
        output = tt_mw_run_m32w(x, layer, n, state['new_mw'])
        if output is not None:
            return output
    if layer == 'pooler' and m == 128:
        output = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
        if output is not None:
            return output
    if layer == 'unpooler' and m == 128:
        output = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
        if output is not None:
            return output
    if layer == 'pooler' and m == 256:
        output = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
        if output is not None:
            return output
    if layer == 'qkv_gate' and m == 256:
        output = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
        if output is not None:
            return output
    return candidate_base(data, state)



"""H200 small-m table refinements. Unclaimed shapes return None."""
import torch
from torch.utils.cpp_extension import load_inline





















tt_v10_sm2_SMALLM2_ROUTES = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1)), ('pooler', 8): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1))}

def tt_v10_sm2_prepare_smallm2(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v10_sm2_run_smallm2(*args, **kwargs):  # plain build: path never routed
    return None
tt_v10_sm2_SMALLM2_ROUTES = {key: value for key, value in tt_v10_sm2_SMALLM2_ROUTES.items() if key == ('pooler', 8)}

"""Hopper BF16 projections tuned with cold-L2 H200 graph replays."""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline









"""Lossless BF16 projection refinements; only confirmed exact shapes are claimed."""
import torch
from torch.utils.cpp_extension import load_inline













def tt_v10_warps_prepare_warps(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v10_warps_run_warps(*args, **kwargs):  # plain build: path never routed
    return None

"""Lossless m32 pooler and qkv projections, with an optional unpooler route."""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline

































def tt_v10_m32x_prepare_m32x(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v10_m32x_run_m32x(*args, **kwargs):  # plain build: path never routed
    return None

V10_ROUTES = [{'m': 8, 'layer': 'pooler', 'name': 'smallm2', 'module': 'v10_sm2'}, {'m': 16, 'layer': 'qkv_gate', 'name': 'warps', 'module': 'v10_warps'}, {'m': 256, 'layer': 'o', 'name': 'm256tune', 'module': 'v10_tune', 'config': [256, 64, 5, 7, 1, 1, 1]}, {'m': 32, 'layer': 'qkv_gate', 'name': 'm32x', 'module': 'v10_m32x'}, {'m': 32, 'layer': 'pooler', 'name': 'm32x', 'module': 'v10_m32x'}]
V10_SELECTED_ROUTES = [r for r in V9_SELECTED_ROUTES if (r["m"], r["layer"]) not in {(v["m"], v["layer"]) for v in V10_ROUTES}] + V10_ROUTES



def prepare_v10_tune(*args, **kwargs):  # plain build: path never routed
    return {}


def run_v10_tune(*args, **kwargs):  # plain build: path never routed
    return None


def prepare_v10(weights: Weights) -> dict:
    state = prepare_v9(weights)
    state['v10_sm2'] = tt_v10_sm2_prepare_smallm2(weights)
    state['v10_warps'] = tt_v10_warps_prepare_warps(weights)
    state['v10_tune'] = prepare_v10_tune(weights)
    state['v10_m32x'] = tt_v10_m32x_prepare_m32x(weights, include_unpooler=False)
    for route in V10_ROUTES:
        m, layer = route['m'], route['layer']
        weight = weights[layer]
        data = {'x': torch.zeros((m, weight.shape[1]), dtype=torch.bfloat16, device=weight.device),
                'config': {'m': m, 'n': weight.shape[0], 'k': weight.shape[1], 'layer': layer}}
        candidate_v10(data, state)
    torch.cuda.synchronize(weights['qkv_gate'].device)
    return state


def candidate_v10(data: Inputs, state: dict) -> torch.Tensor:
    x, layer, n = data['x'], data['config']['layer'], data['config']['n']
    m = x.shape[0]
    output = None
    if layer == 'pooler' and m == 8:
        output = tt_v10_sm2_run_smallm2(x, layer, n, state['v10_sm2'])
    elif layer == 'qkv_gate' and m == 16:
        output = tt_v10_warps_run_warps(x, layer, n, state['v10_warps'])
    elif layer == 'o' and m == 256:
        output = run_v10_tune(x, layer, n, state['v10_tune'])
    elif layer in ('qkv_gate', 'pooler') and m == 32:
        output = tt_v10_m32x_run_m32x(x, layer, n, state['v10_m32x'])
    return candidate_v9(data, state) if output is None else output


V11_ROUTES = [{'m': 32, 'layer': 'unpooler', 'name': 'm32x_unpooler', 'module': 'v11_m32x'}]
V11_SELECTED_ROUTES = [r for r in V10_SELECTED_ROUTES if (r['m'],r['layer']) != (32,'unpooler')] + V11_ROUTES


def prepare_v11(weights: Weights) -> dict:
    state = prepare_v10(weights)
    state['v11_m32x'] = tt_v10_m32x_prepare_m32x({'unpooler':weights['unpooler']}, include_unpooler=True)
    weight = weights['unpooler']
    data = {'x': torch.zeros((32,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
            'config': {'m': 32,'n': weight.shape[0],'k':weight.shape[1],'layer':'unpooler'}}
    candidate_v11(data,state)
    torch.cuda.synchronize(weight.device)
    return state


def candidate_v11(data: Inputs, state: dict) -> torch.Tensor:
    x,layer,n = data['x'],data['config']['layer'],data['config']['n']
    if layer == 'unpooler' and x.shape[0] == 32:
        output = tt_v10_m32x_run_m32x(x,layer,n,state['v11_m32x'])
        if output is not None:
            return output
    return candidate_v10(data,state)


"""Lossless BF16 small-token projection routes validated on H200."""
import torch
from torch.utils.cpp_extension import load_inline














tt_v12_smtrace1_SMTRACE_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
tt_v12_smtrace1_SMTRACE_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
tt_v12_smtrace1_SMTRACE_TABLE_M.update({('router', 8): tt_v12_smtrace1_SMTRACE_TABLE_MT['router', 1], ('qkv_gate', 8): tt_v12_smtrace1_SMTRACE_TABLE_MT['qkv_gate', 1], ('pooler', 8): tt_v12_smtrace1_SMTRACE_TABLE_MT['pooler', 1], ('o', 8): tt_v12_smtrace1_SMTRACE_TABLE_MT['o', 1], ('unpooler', 1): tt_v12_smtrace1_SMTRACE_TABLE_MT['unpooler', 1], ('unpooler', 8): tt_v12_smtrace1_SMTRACE_TABLE_MT['unpooler', 1]})
tt_v12_smtrace1_SMTRACE_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
tt_v12_smtrace1_SMTRACE_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
tt_v12_smtrace1_SMTRACE_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
tt_v12_smtrace1_SMTRACE_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))










def tt_v12_smtrace1_prepare_smtrace(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v12_smtrace1_run_smtrace(*args, **kwargs):  # plain build: path never routed
    return None


def prepare_v12_o1(*args, **kwargs):  # plain build: path never routed
    return {}

V12_ROUTES = [{'m': 1, 'layer': 'unpooler', 'name': 'smtrace1', 'module': 'v12_smtrace1'}, {'m': 1, 'layer': 'o', 'name': 'smallm2_o1', 'module': 'v12_o1'}]
V12_SELECTED_ROUTES = [r for r in V11_SELECTED_ROUTES if (r['m'],r['layer']) not in {(n['m'],n['layer']) for n in V12_ROUTES}] + V12_ROUTES


def prepare_v12(weights: Weights) -> dict:
    state = prepare_v11(weights)
    state['v12_smtrace1'] = tt_v12_smtrace1_prepare_smtrace(weights)
    state['v12_o1'] = prepare_v12_o1(weights)
    for route in V12_ROUTES:
        m,layer = route['m'],route['layer']
        weight = weights[layer]
        n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
        data = {'x': torch.zeros((m,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
                'config': {'m': m,'n': n,'k':weight.shape[1],'layer':layer}}
        candidate_v12(data,state)
    torch.cuda.synchronize()
    return state


def candidate_v12(data: Inputs, state: dict) -> torch.Tensor:
    x,layer,n = data['x'],data['config']['layer'],data['config']['n']
    if layer == 'unpooler' and x.shape[0] == 1:
        output = tt_v12_smtrace1_run_smtrace(x,layer,n,state['v12_smtrace1'])
        if output is not None:
            return output
    if layer == 'o' and x.shape[0] == 1:
        output = tt_v10_sm2_run_smallm2(x,layer,n,state['v12_o1'])
        if output is not None:
            return output
    return candidate_v11(data,state)


"""Lossless BF16 small-token projection routes validated on H200."""
import torch
from torch.utils.cpp_extension import load_inline














tt_v13_smtrace8_SMTRACE_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
tt_v13_smtrace8_SMTRACE_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
tt_v13_smtrace8_SMTRACE_TABLE_M.update({('router', 8): tt_v13_smtrace8_SMTRACE_TABLE_MT['router', 1], ('qkv_gate', 8): tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate', 1], ('pooler', 8): tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 1], ('o', 8): tt_v13_smtrace8_SMTRACE_TABLE_MT['o', 1], ('unpooler', 1): tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 1], ('unpooler', 8): tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 1]})
tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))










def tt_v13_smtrace8_prepare_smtrace(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v13_smtrace8_run_smtrace(*args, **kwargs):  # plain build: path never routed
    return None

V13_ROUTES = [{'m': 8, 'layer': 'unpooler', 'name': 'smtrace8', 'module': 'v13_smtrace8'}]
V13_SELECTED_ROUTES = [r for r in V12_SELECTED_ROUTES if (r['m'],r['layer']) not in {(n['m'],n['layer']) for n in V13_ROUTES}] + V13_ROUTES


def prepare_v13(weights: Weights) -> dict:
    state = prepare_v12(weights)
    state['v13_smtrace8'] = tt_v13_smtrace8_prepare_smtrace(weights)
    for route in V13_ROUTES:
        m,layer = route['m'],route['layer']
        weight = weights[layer]
        n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
        data = {'x': torch.zeros((m,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
                'config': {'m': m,'n': n,'k':weight.shape[1],'layer':layer}}
        candidate_v13(data,state)
    torch.cuda.synchronize()
    return state


def candidate_v13(data: Inputs, state: dict) -> torch.Tensor:
    x,layer,n = data['x'],data['config']['layer'],data['config']['n']
    if layer == 'unpooler' and x.shape[0] == 8:
        output = tt_v13_smtrace8_run_smtrace(x,layer,n,state['v13_smtrace8'])
        if output is not None:
            return output
    return candidate_v12(data,state)


"""QKV candidates. Production routes are enabled only after measured validation."""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline






def tt_v14_qkv_prepare_qkvbig(*args, **kwargs):  # plain build: path never routed
    return {}

def tt_v14_qkv_run_qkvbig(*args, **kwargs):  # plain build: path never routed
    return None

V14_ROUTES = [{'m': 128, 'layer': 'qkv_gate', 'name': 'qkvbig', 'module': 'v14_qkv'}]
V14_SELECTED_ROUTES = [r for r in V13_SELECTED_ROUTES if (r['m'],r['layer']) not in {(n['m'],n['layer']) for n in V14_ROUTES}] + V14_ROUTES


def prepare_v14(weights: Weights) -> dict:
    state = prepare_v13(weights)
    state['v14_qkv'] = tt_v14_qkv_prepare_qkvbig(weights)
    for route in V14_ROUTES:
        m,layer = route['m'],route['layer']
        weight = weights[layer]
        n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
        data = {'x': torch.zeros((m,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
                'config': {'m': m,'n': n,'k':weight.shape[1],'layer':layer}}
        candidate_v14(data,state)
    torch.cuda.synchronize()
    return state


def candidate_v14(data: Inputs, state: dict) -> torch.Tensor:
    x,layer,n = data['x'],data['config']['layer'],data['config']['n']
    if layer == 'qkv_gate' and x.shape[0] == 128:
        output = tt_v14_qkv_run_qkvbig(x,layer,n,state['v14_qkv'])
        if output is not None:
            return output
    return candidate_v13(data,state)

V15_ROUTES = [{'m': 256, 'layer': 'unpooler', 'name': 'ltsearch_transposed', 'module': 'lt', 'descriptor': [66, 20, 1, 0, 0, 4, 35, 0, 2], 'layout': 3, 'epilogue': 0, 'algorithm_workspace_bytes': 0}]
V15_SELECTED_ROUTES = [r for r in V14_SELECTED_ROUTES if (r['m'],r['layer']) not in {(n['m'],n['layer']) for n in V15_ROUTES}] + V15_ROUTES


def prepare_v15(weights: Weights) -> dict:
    state = prepare_v14(weights)
    
    for route in V15_ROUTES:
        m,layer = route['m'],route['layer']
        weight = weights[layer]
        n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
        data = {'x': torch.zeros((m,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
                'config': {'m': m,'n': n,'k':weight.shape[1],'layer':layer}}
        candidate_v15(data,state)
    torch.cuda.synchronize()
    return state


def candidate_v15(data: Inputs, state: dict) -> torch.Tensor:
    x,layer,n = data['x'],data['config']['layer'],data['config']['n']
    if layer == 'unpooler' and x.shape[0] == 256:
        output = tt_lt_run_cublaslt(x,layer,n,state['new_lt'])
        if output is not None:
            return output
    return candidate_v14(data,state)


_bundle_base_prepare = prepare_v15
_bundle_base_kernel = candidate_v15
'Experimental lossless nine-instruction BF16 decode. No route is promoted. See FINDINGS.txt.'
import hashlib
import torch
from torch.utils.cpp_extension import load_inline












































dd_decodediet_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}











dd_decodediet_CPS32_TABLE_MT = {('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)), ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)), ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)), ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)), ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1))}

def dd_decodediet_dd_cap2_b_cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0






dd_decodediet_CPSSM_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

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

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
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

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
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
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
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

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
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
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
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
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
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
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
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
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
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

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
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
@@CASES@@
    default: return -99;
  }
}
"""
dd_decodediet_CPSSM_CPP = '\\n#include <pybind11/pybind11.h>\\n#include <stdint.h>\\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\\n'
dd_decodediet_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
dd_decodediet_CPSSM_ESC_CAP = 32

def dd_decodediet_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = dd_decodediet_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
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
    code = dd_decodediet_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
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

def dd_decodediet_dd_cap2_b_cpssm_table(base):
    return base * 16843009

def dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(hi), dd_decodediet_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def dd_decodediet_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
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
    esc = torch.full((G, dd_decodediet_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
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
        if int(counts.max()) > dd_decodediet_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = dd_decodediet_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
dd_decodediet_CPSSM_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
dd_decodediet_CPSSM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
dd_decodediet_CPSSM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
dd_decodediet_CPSSM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
dd_decodediet_CPSSM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
dd_decodediet_CPSSM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def dd_decodediet_dd_cap2_b_cpssm_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def dd_decodediet_dd_cap2_b_cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def dd_decodediet_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = dd_decodediet_dd_cap2_b_cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = dd_decodediet_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = dd_decodediet_dd_cap2_b_cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def dd_decodediet_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def dd_decodediet_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
dd_decodediet_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')

def dd_decodediet_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = dd_decodediet_CPSSM_CUDA_TEMPLATE
    cpp = dd_decodediet_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def dd_decodediet_prepare_cps(weights, depth=None, layers=dd_decodediet_CPS_LAYERS, buckets=(2, 4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
        for bucket, selected_depth in ((2, 2), (4, 1)):
            if bucket in buckets and selected_layers:
                part = dd_decodediet_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0, 1, 2, 3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm',):
        table = dd_decodediet_CPSSM_TABLE_MT
        entries = []
        for (layer, bucket), (inst, cfg) in table.items():
            is_policy = include_policy and family == 'sm' and (layer in dd_decodediet_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and ((layer, bucket) in dd_decodediet_CPS32_TABLE_MT):
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0, rows, dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
            entries.append(((layer, 'mt', bucket), (inst, cfg)))
        if include_policy and family == 'sm':
            for (layer, m), (inst, cfg) in dd_decodediet_CPSSM_TABLE_M.items():
                if layer not in dd_decodediet_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m, rows, dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
                entries.append(((layer, 'm', m), (inst, cfg)))
        if not entries:
            continue
        twin = dd_decodediet_dd_cap2_b_cpssm_bf16_twin
        instances = list(dict.fromkeys((inst for _, (inst, _) in entries for inst in (inst, twin(inst)) if inst is not None)))
        ext = dd_decodediet_cps_build(family, instances, depth)
        ids = {inst: i for i, inst in enumerate(instances)}
        plan_fn = dd_decodediet_dd_cap2_b_cpssm_plan
        packs, streams = ({}, {})
        for key, (inst, cfg) in entries:
            sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
            if sp is not None:
                st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
    return st

def dd_decodediet_cps_launch(sp, x, out, n, policy=0, query=0):
    fn = dd_decodediet_dd_cap2_b_cpssm_launch_raw
    return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)

def dd_decodediet_run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        return None
    m = x.shape[0]
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', dd_decodediet_dd_cap2_b_cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != dd_decodediet_CPS32_LAYER_K[layer]) or (not x.is_cuda):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    rc = dd_decodediet_cps_launch(sp, x, out, n, st.get('policy', 0))
    if rc:
        raise RuntimeError(f'cpstage launch failed: {rc}')
    return out
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline














def dd_decodediet_tt_mw_run_m32w(*args, **kwargs):  # plain build: path never routed
    return None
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


































dd_DECODEDIET_ROUTES = (('pooler',16),('unpooler',16))

def dd_prepare_decodediet(weights) -> dict:
    routes = dd_DECODEDIET_ROUTES
    state = {'routes': frozenset(routes)}
    if not routes:
        return state
    if any((m == 16 and layer in ('pooler', 'unpooler') for layer, m in routes)):
        layers = tuple((layer for layer, m in routes if m == 16 and layer in ('pooler', 'unpooler')))
        state['cps'] = dd_decodediet_prepare_cps(weights, layers=layers, buckets=(2,))
    return state

def dd_run_decodediet(x, layer, n, state) -> torch.Tensor | None:
    m = x.shape[0] if x.ndim == 2 else 0
    if (layer, m) not in state.get('routes', ()):
        return None
    return dd_decodediet_run_cps(x, layer, n, state['cps'])
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline



def rw_prepare_routerwide_candidates(*args, **kwargs):  # plain build: path never routed
    return None

def rw_run_routerwide_candidate(*args, **kwargs):  # plain build: path never routed
    return None

'Router completion experiment. No route passed H200 confirmation.'
import hashlib


def rt_prepare_routertail_candidates(*args, **kwargs):  # plain build: path never routed
    return None

def rt_run_routertail_candidate(*args, **kwargs):  # plain build: path never routed
    return None


'Lossless BF16 projection refinements; only confirmed exact shapes are claimed.'
import torch
from torch.utils.cpp_extension import load_inline
mt_W0_DC2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
mt_W0_DC2_ESC_CAP = 32

def mt_wp0_units(w, layout=0):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def mt_wp0_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def mt_wp0_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def mt_wp0_bf16_bytes(v):
    r, c = v.shape[:2]
    words = mt_wp0_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def mt_wp0_c12_bytes(v, decode=0):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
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
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else mt_W0_DC2_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = mt_wp0_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def mt_wp0_c12_unpack(data, base, esc, decode=0):
    """Inverse of wp0_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else mt_W0_DC2_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def mt_wp0_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def mt_wp0_pack_format(w, fmt, layout=0, decode=2):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [mt_wp0_units(hi), mt_wp0_units(lo)]
    else:
        mats = [mt_wp0_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([mt_wp0_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = mt_wp0_c12_bytes(v, decode)
        if not torch.equal(mt_wp0_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base << 8 | base << 24)
        else:
            tabs.append(mt_wp0_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def mt_wp0_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def mt_wp0_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = mt_wp0_geometry(R, C, rt, wr, wk, ku, s)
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
    esc = torch.full((G, mt_W0_DC2_ESC_CAP), -1, dtype=torch.int32, device=dev)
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
        if int(counts.max()) > mt_W0_DC2_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = mt_wp0_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}
mt_M16TRACE_ROUTES = {'o': {'cfg': (2, 4, 4, 1), 'inst': (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), 'decode': 0, 'rows': 8192, 'k': 1024, 'variant': 'next_early'}}
mt_M16TRACE_SOURCES = {'o': ('\\n#include <pybind11/pybind11.h>\\n#include <stdint.h>\\nint m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\\n', r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define M32D __device__ __forceinline__

M32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint4 m16trace_59fcb5b72994_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint32_t m16trace_59fcb5b72994_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

M32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

M32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
M32D void m16trace_59fcb5b72994_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = m16trace_59fcb5b72994_prmt(T0, T1, cm);
  const uint32_t hhi = m16trace_59fcb5b72994_prmt(T0, T1, cm >> 16);
  a[0] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void m16trace_59fcb5b72994_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
M32D void m16trace_59fcb5b72994_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) m16trace_59fcb5b72994_never(p);
}

M32D uint32_t m16trace_59fcb5b72994_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

M32D uint32_t m16trace_59fcb5b72994_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

M32D uint32_t m16trace_59fcb5b72994_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

M32D void m16trace_59fcb5b72994_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

M32D void m16trace_59fcb5b72994_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

M32D void m16trace_59fcb5b72994_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

M32D void m16trace_59fcb5b72994_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

M32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

M32D uint64_t m16trace_59fcb5b72994_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
M32D void m16trace_59fcb5b72994_wait_bar(uint32_t bar) {
  if (m16trace_59fcb5b72994_mbar_try(bar)) return;
  const uint64_t t0 = m16trace_59fcb5b72994_gtime();
  while (!m16trace_59fcb5b72994_mbar_try(bar))
    if (m16trace_59fcb5b72994_gtime() - t0 > 20000000ull) __trap();
}

M32D void m16trace_59fcb5b72994_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

M32D float4 m16trace_59fcb5b72994_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

M32D void m16trace_59fcb5b72994_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void m16trace_59fcb5b72994_store(float* p, float v) { *p = v; }

template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
M32D void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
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
      m16trace_59fcb5b72994_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      m16trace_59fcb5b72994_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      m16trace_59fcb5b72994_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      m16trace_59fcb5b72994_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
M32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
M32D void m16trace_59fcb5b72994_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) m16trace_59fcb5b72994_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) m16trace_59fcb5b72994_gemv(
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
  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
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
    const uint32_t bar = m16trace_59fcb5b72994_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = m16trace_59fcb5b72994_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m16trace_59fcb5b72994_mbar_init(bar, 1);
        m16trace_59fcb5b72994_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        m16trace_59fcb5b72994_fence_init();
      }
      m16trace_59fcb5b72994_cl_arrive();
    }

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = m16trace_59fcb5b72994_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = m16trace_59fcb5b72994_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m16trace_59fcb5b72994_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m16trace_59fcb5b72994_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = m16trace_59fcb5b72994_ldx(xp);
          xv[slot][n][1] = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    m16trace_59fcb5b72994_order_point(m, outp);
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
          m16trace_59fcb5b72994_order_point(m, outp);
        } else {
          int4 current[RT][NL];
#pragma unroll
          for(int j=0;j<RT;++j)
#pragma unroll
            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
          if(si+ST<KU)load(s,si+ST);
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=m16trace_59fcb5b72994_ldx(xp), z1=m16trace_59fcb5b72994_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            m16trace_59fcb5b72994_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m16trace_59fcb5b72994_decode<FMT>(current[j], A[j], T0, T1, U0, U1);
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

          m16trace_59fcb5b72994_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) m16trace_59fcb5b72994_patch<NA * 16>(A[j], nxt);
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
                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = m16trace_59fcb5b72994_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  m16trace_59fcb5b72994_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) m16trace_59fcb5b72994_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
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
                  z0 = m16trace_59fcb5b72994_ldx(xp); z1 = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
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
                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) m16trace_59fcb5b72994_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          m16trace_59fcb5b72994_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) m16trace_59fcb5b72994_store(out, 1.f);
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
                m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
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
            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) m16trace_59fcb5b72994_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2 || RED == 4) {
            m16trace_59fcb5b72994_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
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
                    else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            if constexpr (RED == 4) m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
            m16trace_59fcb5b72994_cl_wait();
            const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
            m16trace_59fcb5b72994_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            m16trace_59fcb5b72994_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int m16trace_59fcb5b72994_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
static int m16trace_59fcb5b72994_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m16trace_59fcb5b72994_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;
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
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m16trace_59fcb5b72994_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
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
    lc.numAttrs = 1;
  }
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

int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return m16trace_59fcb5b72994_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return m16trace_59fcb5b72994_launch_t<0,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
""", 'm16trace_59fcb5b72994_launch')}

def mt__launch(fn, index, plan, x, out, query=0) -> int:
    return fn(index, plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), x.shape[0], plan['rows'], plan['k'], *plan['cfg'], plan['t01'], plan['u01'], torch.cuda.current_stream().cuda_stream, query)

def mt__onehot(fn, index, plan, weight) -> bool:
    x = torch.zeros((16, plan['k']), device=weight.device, dtype=torch.bfloat16)
    out = torch.empty((16, plan['rows']), device=weight.device, dtype=torch.bfloat16)
    ids = torch.arange(16, device=weight.device)
    for column in range(0, plan['k'], 16):
        x.zero_()
        x[ids, column + ids] = 1
        if mt__launch(fn, index, plan, x, out):
            return False
        if not torch.equal(out, weight[:, column:column + 16].t()):
            return False
    return True

def mt_prepare_m16trace(weights) -> dict:
    state = {'plans': {}}
    for layer, route in mt_M16TRACE_ROUTES.items():
        weight = weights.get(layer)
        if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16:
            continue
        if weight.ndim != 2 or tuple(weight.shape) != (route['rows'], route['k']):
            continue
        if torch.cuda.get_device_capability(weight.device) != (9, 0):
            continue
        cpp, cuda, name = mt_M16TRACE_SOURCES[layer]
        ext = load_inline(name, cpp, cuda_sources=cuda, functions=[name], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
        fn = getattr(ext, name)
        for index, fmt in enumerate((1, 0)):
            pk = mt_wp0_pack_format(weight, fmt, decode=route['decode'])
            if pk is None:
                continue
            sp = mt_wp0_stream(pk, 1, *route['cfg'])
            if sp is None:
                continue
            plan = dict(sp, **route, fn=fn, index=index)
            x = torch.empty((16, route['k']), device=weight.device, dtype=torch.bfloat16)
            out = torch.empty((16, route['rows']), device=weight.device, dtype=torch.bfloat16)
            attr = mt__launch(fn, index, plan, x, out, 2)
            if attr < 0 or attr % 1000:
                continue
            if not mt__onehot(fn, index, plan, weight):
                continue
            state['plans'][layer] = plan
            break
    return state

def mt_run_m16trace(x, layer, n, state) -> torch.Tensor | None:
    if x.ndim != 2 or x.shape[0] != 16 or (not x.is_cuda) or (x.dtype != torch.bfloat16) or (not x.is_contiguous()):
        return None
    plan = state['plans'].get(layer)
    if plan is None or n != plan['rows'] or x.shape[1] != plan['k']:
        return None
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        return None
    out = torch.empty((16, n), device=x.device, dtype=torch.bfloat16)
    rc = mt__launch(plan['fn'], plan['index'], plan, x, out)
    if rc:
        raise RuntimeError(f'm16trace launch failed: {rc}')
    return out
dd_DECODEDIET_ROUTES = (('pooler',16),('unpooler',16))

def prepare_bundle(weights) -> dict:
    state = {'dd': dd_prepare_decodediet(weights), 'rw': rw_prepare_routerwide_candidates(weights), 'rt': rt_prepare_routertail_candidates(weights), 'mt': mt_prepare_m16trace(weights)}
    state['qkv'] = None  # plain build: the bundle's qkv_gate m=8 path is never routed (vjh sk2e serves it)
    return state

def run_bundle(x, layer, n, st) -> torch.Tensor | None:
    if x.ndim != 2:
        return None
    m = x.shape[0]
    if layer in ('pooler', 'unpooler') and m == 16:
        return dd_run_decodediet(x, layer, n, st['dd'])
    if layer == 'router' and m in (128, 256):
        if n != 256 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()):
            return None
        if not st['rw'].get('enabled') or x.device != st['rw']['weight'].device or x.data_ptr() % 16:
            return None
        return rw_run_routerwide_candidate(x, st['rw'], m)
    if layer == 'router' and m in (8, 16):
        return rt_run_routertail_candidate(x, st['rt']) if n == 256 else None
    if layer == 'o' and m == 16:
        return mt_run_m16trace(x, layer, n, st['mt'])
    if layer == 'qkv_gate' and m == 8:
        sp = st['qkv']
        if sp is None or n != 2304 or x.shape[1] != 8192 or (x.dtype != torch.bfloat16) or (not x.is_cuda) or (not x.is_contiguous()):
            return None
        if x.device != sp['wp'].device or x.data_ptr() % 16:
            return None
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        rc = sp['fn'](1, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, 8192, 1, 4, 8, 4, sp['t01'], sp['u01'], torch.cuda.current_stream(x.device).cuda_stream, 0)
        if rc:
            raise RuntimeError(f'bundle qkv launch failed: {rc}')
        return out
    return None

def prepare(weights: Weights) -> dict:
    state = _bundle_base_prepare(weights)
    state['bundle'] = prepare_bundle(weights)
    return state

def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    output = None
    if 'bundle' in state:
        output = run_bundle(data['x'], data['config']['layer'], data['config']['n'], state['bundle'])
    return _bundle_base_kernel(data, state) if output is None else output

V16_ROUTES = [{'m': 128, 'layer': 'router', 'name': 'router128', 'module': 'v16_bundle', 'owner_family': 'routerwide'}, {'m': 256, 'layer': 'router', 'name': 'router256', 'module': 'v16_bundle', 'owner_family': 'routerwide'}, {'m': 8, 'layer': 'qkv_gate', 'name': 'qkv8', 'module': 'v16_bundle', 'owner_family': 'owner5_decode5'}, {'m': 8, 'layer': 'router', 'name': 'router8', 'module': 'v16_bundle', 'owner_family': 'routertail_local4'}, {'m': 16, 'layer': 'router', 'name': 'router16', 'module': 'v16_bundle', 'owner_family': 'routertail_local4'}, {'m': 16, 'layer': 'o', 'name': 'o16', 'module': 'v16_bundle', 'owner_family': 'm16trace_early'}, {'m': 16, 'layer': 'pooler', 'name': 'pooler16', 'module': 'v16_bundle', 'owner_family': 'decodediet'}, {'m': 16, 'layer': 'unpooler', 'name': 'unpooler16', 'module': 'v16_bundle', 'owner_family': 'm32x_round3_decoder9'}]
SELECTED_ROUTES = [r for r in V15_SELECTED_ROUTES if (r['m'],r['layer']) not in {(q['m'],q['layer']) for q in V16_ROUTES}] + V16_ROUTES


_b2_base_prepare = prepare
_b2_base_kernel = kernel_fn



































def b2p_tt_v10_m32x_run_m32x(*args, **kwargs):  # plain build: path never routed
    return None















































def b2q_tt_v10_m32x__q_launch_raw(*args, **kwargs):  # plain build: path never routed
    return None









def b2o_run_olayer_candidate(*args, **kwargs):  # plain build: path never routed
    return None
















def prepare_bundle2(*args, **kwargs):  # plain build: path never routed
    return {}

def run_bundle2(x, layer, n, st) -> torch.Tensor | None:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return None
    m, k = x.shape
    if layer == 'qkv_gate' and m == 16 and (n == 2304) and (k == 8192):
        p = st['qkv']
        if not p or x.device != p['wp'].device:
            return None
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        rc = b2q_tt_v10_m32x__q_launch_raw(p['ext'], p['idx'], p, x, out, n, p['cfg'])
        if rc:
            raise RuntimeError(f'bundle2 qkv launch failed: {rc}')
        return out
    if layer == 'pooler' and m == 32:
        return b2p_tt_v10_m32x_run_m32x(x, layer, n, st['pooler'])
    if layer == 'o' and m == 32 and (n == 8192) and (k == 1024) and (x.device == st['o']['weight'].device):
        return b2o_run_olayer_candidate(x, st['o'], 0)
    if layer == 'unpooler' and m == 32:
        return dd_decodediet_tt_mw_run_m32w(x, layer, n, st['diet'])
    return None

def prepare(weights: Weights) -> dict:
    state = _b2_base_prepare(weights)
    state['bundle2'] = prepare_bundle2(weights)
    return state

def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    out = None
    if 'bundle2' in state:
        out = run_bundle2(data['x'], data['config']['layer'], data['config']['n'], state['bundle2'])
    return _b2_base_kernel(data, state) if out is None else out

V17_ROUTES = [{'name': 'qkv16', 'm': 16, 'layer': 'qkv_gate', 'module': 'v17_bundle2', 'owner_variant': 'push_d9_cap6'}, {'name': 'o32', 'm': 32, 'layer': 'o', 'module': 'v17_bundle2', 'owner_variant': 'direct'}, {'name': 'pooler32', 'm': 32, 'layer': 'pooler', 'module': 'v17_bundle2', 'owner_variant': 'd9_cap2'}, {'name': 'unpooler32', 'm': 32, 'layer': 'unpooler', 'module': 'v17_bundle2', 'owner_variant': 'decodediet'}]
SELECTED_ROUTES = [r for r in SELECTED_ROUTES if (r['m'],r['layer']) not in {(q['m'],q['layer']) for q in V17_ROUTES}] + V17_ROUTES


from concurrent.futures import ThreadPoolExecutor as _PreparePool

def prepare(weights: Weights) -> dict:
    state = {name: w.contiguous() for name, w in weights.items()}
    device = weights['qkv_gate'].device
    hi = weights['router'].to(torch.bfloat16)
    state['router_hi_t'] = hi.t().contiguous()
    state['router_lo_t'] = (weights['router']-hi.float()).to(torch.bfloat16).t().contiguous()
    state['router_weight'] = weights['router']
    torch.cuda.synchronize(device)
    jobs = [
        ('sm', prepare_small_m, weights, {}),
        ('m32', prepare_m32, weights, {}),
        ('wide2', prepare_wide2, weights, {}),
        ('router', prepare_router, weights, {}),
        ('qkv', prepare_qkv, weights, {}),
        ('router2', prepare_router2, weights, {}),
        ('olayer', prepare_olayer, weights, {}),
        ('cps', prepare_cps, weights, {}),
        ('new_lt', tt_lt_prepare_cublaslt, weights, {}),
        ('new_mw', tt_mw_prepare_m32w, weights, {}),
        ('v10_sm2', tt_v10_sm2_prepare_smallm2, weights, {}),
        ('v10_warps', tt_v10_warps_prepare_warps, weights, {}),
        ('v10_tune', prepare_v10_tune, weights, {}),
        ('v10_m32x', tt_v10_m32x_prepare_m32x, weights, {'include_unpooler':False}),
        ('v11_m32x', tt_v10_m32x_prepare_m32x, {'unpooler':weights['unpooler']}, {'include_unpooler':True}),
        ('v12_smtrace1', tt_v12_smtrace1_prepare_smtrace, weights, {}),
        ('v12_o1', prepare_v12_o1, weights, {}),
        ('v13_smtrace8', tt_v13_smtrace8_prepare_smtrace, weights, {}),
        ('v14_qkv', tt_v14_qkv_prepare_qkvbig, weights, {}),
        ('bundle', prepare_bundle, weights, {}),
        ('bundle2', prepare_bundle2, weights, {}),
    ]
    def run_job(fn, selected_weights, options):
        with torch.cuda.device(device):
            return fn(selected_weights, **options)
    with _PreparePool(max_workers=4) as pool:
        pending = [(name, pool.submit(run_job, fn, selected_weights, options))
                   for name, fn, selected_weights, options in jobs]
        for name, future in pending:
            state[name] = future.result()
    if state['qkv'].get('large') is not None:
        state['qkv']['is_enabled'] = True
    for routes, fn in ((V9_SELECTED_ROUTES,candidate_v9),(V10_ROUTES,candidate_v10),
                       (V11_ROUTES,candidate_v11),(V12_ROUTES,candidate_v12),
                       (V13_ROUTES,candidate_v13),(V14_ROUTES,candidate_v14),
                       (V15_ROUTES,candidate_v15)):
        for route in routes:
            m, layer = route['m'], route['layer']
            weight = weights[layer]
            n = 1024 if layer == 'unpooler' and m <= 8 else weight.shape[0]
            data = {'x':torch.zeros((m,weight.shape[1]),dtype=torch.bfloat16,device=weight.device),
                    'config':{'m':m,'n':n,'k':weight.shape[1],'layer':layer}}
            fn(data, state)
    torch.cuda.synchronize(device)
    return state



















v18d_SM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}


v18d_SM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))

v18d_SM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))

v18d_SM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))

v18d_SM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))








def v18d_prepare_small_m(*args, **kwargs):  # plain build: path never routed
    return None

def v18d_run_small_m(*args, **kwargs):  # plain build: path never routed
    return None

V18S_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

SM3D int4 v18s_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint4 v18s_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint32_t v18s_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = v18s_prmt(T0, T1, cm);
  const uint32_t hhi = v18s_prmt(T0, T1, cm >> 16);
  a[0] = v18s_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = v18s_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = v18s_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = v18s_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SM3D void v18s_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);
}

SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SM3D uint32_t v18s_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SM3D void v18s_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SM3D bool v18s_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SM3D uint64_t v18s_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a wrong result instead of a hang.
SM3D void v18s_wait_bar(uint32_t bar) {
  if (v18s_mbar_try(bar)) return;
  const uint64_t t0 = v18s_gtime();
  while (!v18s_mbar_try(bar))
    if (v18s_gtime() - t0 > 20000000ull) __trap();
}

SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SM3D float4 v18s_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = v18s_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = v18s_ldx(xp);
          xv[slot][n][1] = v18s_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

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
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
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
                  v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) v18s_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          v18s_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) v18s_store(out, 1.f);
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
                v18s_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            v18s_cl_wait();
            if (t < TV) {
              const uint32_t rbar = v18s_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            v18s_cl_wait();
            const uint32_t rbar = v18s_mapa(bar, 0);
            v18s_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int v18s_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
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
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = v18s_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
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
    lc.numAttrs = 1;
  }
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

int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template<int M, int NT, int ST>
__global__ void v18s_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int v18s_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=v18s_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
"""

V18S_CPP = r"""
int v18s_router_launch(long,long,long,int,long,int);
#include <pybind11/pybind11.h>
#include <stdint.h>
int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

V18S_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

V18S_ESC_CAP = 32

def v18s_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ", ".join(str(v) for v in (inst + (0,) * (15 - len(inst))))
        cases.append(f"    case {i}: return v18s_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
                     " stream, query);")
    return V18S_CUDA_TEMPLATE.replace("@@CASES@@", "\\n".join(cases))

def v18s_build(instances, name="v18s_gemv", extra_cuda="", extra_cpp="", extra_funcs=()):
    return load_inline(name, V18S_CPP + extra_cpp, cuda_sources=v18s_cuda_source(instances) + extra_cuda,
                       functions=["v18s_launch", "v18s_router_launch", *extra_funcs], extra_cuda_cflags=["-O3", "-lineinfo"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def v18s_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def v18s_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def v18s_to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)

def v18s_bf16_bytes(v):
    r, c = v.shape[:2]
    words = v18s_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def v18s_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = v18s_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)

def v18s_c12_unpack(data, base, esc):
    """Inverse of v18s_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def v18s_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v

def v18s_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [v18s_units(hi), v18s_units(lo)]
    else:
        mats = [v18s_units(w)]
    if fmt in (0, 2):
        data = torch.cat([v18s_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = v18s_c12_bytes(v)
        if not torch.equal(v18s_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(v18s_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}

def v18s_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk

def v18s_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = v18s_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, V18S_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > V18S_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = v18s_to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}

def v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    if sp["fmt"] == 4:
        return ext.v18s_router_launch(sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                                     torch.cuda.current_stream().cuda_stream, query)
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.v18s_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)

def v18s_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full

def v18s_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def v18s_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if v18s_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def v18s_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \\
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True

def v18s_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def v18s_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == "m" else 8 * inst[1]
    rows = v18s_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = v18s_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = v18s_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = v18s_verify_onehot(ext, inst_id[inst], sp, v18s_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and \\
            v18s_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


V18_ROUTES = [
    {'m':1,'layer':'qkv_gate','name':'decodediet_qkv1','module':'v18'},
    {'m':1,'layer':'pooler','name':'p32_s1_o6','module':'v18'},
    {'m':8,'layer':'o','name':'warps_finalist_o8','module':'v18'},
]
V18_SMALL = {
    ('pooler',1):((1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1,6),(2,16,8,1)),
    ('o',8):((1,1,1,2,0,0,256,0,8192,1024,1,8,2,1,6),(1,8,2,1)),
}

def prepare_v18_extra(weights):
    qkv = v18d_prepare_small_m({'qkv_gate':weights['qkv_gate']},table_m={},
        table_mt={('qkv_gate',1):v18d_SM_TABLE_MT['qkv_gate',1]},name='v18_decoder_qkv1')
    instances=list(dict.fromkeys(inst for original,cfg in V18_SMALL.values()
                                 for inst in (original,v18s_bf16_twin(original))))
    ext=v18s_build(instances,'v18_small_selected')
    ids={inst:i for i,inst in enumerate(instances)}
    packs,streams,plans={},{},{}
    for (layer,m),(inst,cfg) in V18_SMALL.items():
        key=(layer,'m',m)
        plan=v18s_plan(ext,ids,packs,streams,weights[layer],layer,key,inst,cfg)
        if plan is None:
            plan=v18s_plan(ext,ids,packs,streams,weights[layer],layer,key,v18s_bf16_twin(inst),cfg)
        if plan is not None:plans[layer,m]=plan
    return {'qkv':qkv,'ext':ext,'plans':plans}

def run_v18(x,layer,n,st):
    if x.ndim!=2 or x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr()%16:
        return None
    m,k=x.shape
    if (layer,m)==('qkv_gate',1):
        return v18d_run_small_m(x,layer,n,st['qkv'])
    plan=st['plans'].get((layer,m))
    if plan is None or n!=plan['rows'] or k!=(8192 if layer=='pooler' else 1024) or x.device!=plan['wp'].device:
        return None
    out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    rc=v18s_launch_raw(st['ext'],plan['inst_id'],plan,x,out,n,plan['cfg'])
    if rc:raise RuntimeError(f'v18 selected launch failed: {rc}')
    return out

_v18_base_prepare=prepare
_v18_base_kernel=kernel_fn

def prepare(weights: Weights) -> dict:
    state=_v18_base_prepare(weights)
    state['v18']=prepare_v18_extra(weights)
    torch.cuda.synchronize(weights['qkv_gate'].device)
    return state

def kernel_fn(data: Inputs,state: dict) -> torch.Tensor:
    out=run_v18(data['x'],data['config']['layer'],data['config']['n'],state['v18'])
    return _v18_base_kernel(data,state) if out is None else out

SELECTED_ROUTES=[r for r in SELECTED_ROUTES if (r['m'],r['layer']) not in {(x['m'],x['layer']) for x in V18_ROUTES}]+V18_ROUTES
'''
_V18 = {"__name__": "nathen_v18", "__builtins__": __builtins__}
exec(compile(_V18_SOURCE, "nathen_v18_submission.py", "exec"), _V18)
# Shapes where v18's published judge run (results/v18_shapes.csv) beats the median of our judge runs by >= 2%.
# 051: qkv_gate 128 and o 128 stay on our paths (cuBLASLt / 037n): with no keep-in-L2 hint on x the v18 kernels lose
# there (judge, 2 checks: 18.11 vs 15.86 µs and 9.41 vs 7.46 µs).
_V18_SHAPES = {("qkv_gate", 1), ("qkv_gate", 8), ("qkv_gate", 16), ("qkv_gate", 32),
               ("o", 1), ("o", 16), ("o", 32), ("pooler", 32), ("unpooler", 8), ("unpooler", 16),
               ("o", 8), ("qkv_gate", 256), ("pooler", 1)}  # 061: judge A/B (060/059) found v18 slightly faster here
_SCORED_M = (1, 8, 16, 32, 128, 256)
_prepare046 = prepare
_kernel046 = kernel_fn


def prepare(weights):
    t0 = time.monotonic()
    state = {"v18": _V18["prepare"](weights)}
    t1 = time.monotonic()
    state["ours"] = _prepare046(weights)
    print("049 prepare v18_s", round(t1 - t0, 1), "ours_s", round(time.monotonic() - t1, 1), flush=True)
    return state


def kernel_fn(data, state):
    if "ours" not in state:  # 029's prepare times the module-level kernel_fn with its own inner state
        return _kernel046(data, state)
    if (data["config"]["layer"], data["x"].shape[0]) in _V18_SHAPES or data["x"].shape[0] not in _SCORED_M:
        # 053: unscored m (nearby shapes) use v18's bucketed paths instead of our older fallbacks.
        return _V18["kernel_fn"](data, state["v18"])
    return _kernel046(data, state["ours"])


# ---------------------------------------------------------------------------------------------------------------
# 052: (josemiguel) removed. The bal14 qkv_gate m=1/8 kernel combined split tiles with a self-resetting last-arriver
# counter that carried state across calls; it was already disabled in vjhE and its CUDA source, launcher and binding
# are now gone. qkv_gate m=1/8 run the paths below (see the att_bfimp section at the end of the file).


# ---------------------------------------------------------------------------------------------------------------
# 054: the judge clones the prepared state (plain dict / list / tuple trees of tensors) into fresh allocations before
# timing. Our plan objects are class instances, so they would keep using the original allocations. Here every plan's
# tensors (and dicts of tensors) move into a plain dict tree under state["_plan_tensors"]; each kernel_fn call (which
# under CUDA graphs runs at capture time) rebinds the plans to the tensors of the state it was given, so the captured
# kernels read the cloned copies. Host-side only; nothing derived from inputs is kept.
_PLAN_TYPES = tuple(t for t in (globals().get(n) for n in ("_Lw12Plan", "_Lw14Plan", "_Rt14Plan", "_Dw14Plan", "_Lt14Plan",
                                                          "_Mw14Plan")) if isinstance(t, type))
_PLANS = []


def _collect_plans(obj, seen):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, _PLAN_TYPES):
        _PLANS.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_plans(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_plans(v, seen)


def _plan_tensors(plan):
    out = {}
    for a, v in vars(plan).items():
        if isinstance(v, torch.Tensor):
            out[a] = v
        elif isinstance(v, dict) and any(isinstance(u, torch.Tensor) for u in v.values()):
            out[a] = dict(v)
    return out


def _rebind_plans(state):
    trees = state.get("_plan_tensors")
    if trees is None:
        return
    for i, plan in enumerate(_PLANS):
        for a, v in trees[i].items():
            setattr(plan, a, dict(v) if isinstance(v, dict) else v)
            if a in ("w", "stream", "units", "wp") and isinstance(v, torch.Tensor):
                plan.device = v.device


_prepare053 = prepare
_kernel053 = kernel_fn


def prepare(weights):
    state = _prepare053(weights)
    _PLANS.clear()
    _collect_plans(state, set())
    state["_plan_tensors"] = [_plan_tensors(p) for p in _PLANS]
    print("054 plans rebound per call:", len(_PLANS), flush=True)
    return state


def kernel_fn(data, state):
    _rebind_plans(state)
    return _kernel053(data, state)



# ---------------------------------------------------------------------------------------------------------------
# 055: compile our CUDA extensions in parallel at the start of prepare (overlapping the v18 module's own preparation);
# each section's later load_inline call with the same name and sources then loads the cached build.
def _prebuild_extensions():
    from concurrent.futures import ThreadPoolExecutor
    from torch.utils.cpp_extension import load_inline as _li
    cu = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
    jobs = [
        dict(name="muse_lw14_c038", cpp_sources=_LW14_CPP, cuda_sources=_LW14_SOURCE, functions=["lw14_call"],
             extra_cflags=["-O3"], extra_cuda_cflags=cu),
        dict(name="muse_rt14_c040", cpp_sources=_RT14_CPP, cuda_sources=_RT14_SOURCE, functions=["rt14_call"],
             extra_cflags=["-O3"], extra_cuda_cflags=cu),
        dict(name="muse_dw14_c041", cpp_sources=_DW14_CPP, cuda_sources=_DW14_SOURCE, functions=["dw14_call"],
             extra_cflags=["-O3"], extra_cuda_cflags=cu),
        dict(name="muse_lt14_c042", cpp_sources=_LT14_CPP, functions=["lt_plan", "lt_add", "lt_run", "lt_version"],
             extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublasLt"]),
        dict(name="muse_mw14_c043", cpp_sources=_MW14_CPP, cuda_sources=_MW14_SOURCE, functions=["mw14_call"],
             extra_cflags=["-O3"], extra_cuda_cflags=cu),
    ]  # josemiguel: bal14 prebuild removed

    def build(kw):
        try:
            _li(with_cuda=True, verbose=False, **kw)
        except Exception as exc:  # the section's own build call reports and falls back
            print("prebuild failed", kw["name"], str(exc)[-300:], flush=True)

    pool = ThreadPoolExecutor(max_workers=len(jobs))
    for kw in jobs:
        pool.submit(build, kw)
    return pool


_prepare054 = prepare


def prepare(weights):
    t0 = time.monotonic()
    pool = _prebuild_extensions()
    state = _prepare054(weights)
    pool.shutdown(wait=True)
    print("055 prepare_s", round(time.monotonic() - t0, 1), flush=True)
    return state



# ---------------------------------------------------------------------------------------------------------------
# 056: pure-FP32 router for 2 <= m <= 8, as SGLang runs it up to 8 tokens (TASK.md allows the BF16 hi + lo split only
# "as SGLang does above 8 tokens"). rf3: the original FP32 weights and FP32 FMA, 16 row tiles x 4-way split-K in a
# cluster of 4, 16 warps, x staged per warp in FP32 shared memory, deterministic, one-hot probe rows exact. m = 1 already
# runs a pure-FP32 GEMV. Design: rounds/dfs_router_fp32.md (Modal, paired vs 055: m2 1.02x, m5 0.91x, m8 0.84x).
_RF3_SOURCE = r"""
// rf3: exact-FP32 router for m = 1..8. out[m, 256] = x[m, 8192] (BF16) @ W[256, 8192]^T, with W the original FP32
// weights in their natural row-major layout (no repack, no hi/lo split, no tensor cores) and FP32 FMA throughout.
// Design: rounds/dfs_router_fp32.md.
//
//  * 16 row tiles x S split-K ranks; the S ranks of a tile form one thread-block cluster (as rt14 / rf2).
//  * Warp w of rank r owns k range [r*KS + w*KW, +KW) for all 16 rows of the tile. Lane = (rg = lane / LK, lk = lane % LK):
//    rows rg + RG*rr (rr < RT), float4 columns 4*lk + 4*LK*jj (jj < NJ). Each weight LDG.128 of a warp reads RG rows x
//    LK*16 B contiguous (LK = 8: 4 full 128 B lines), so the natural layout is fully coalesced.
//  * x: the warp's own slice (M tokens x KW, BF16) is loaded FIRST, before any weight load, converted once to FP32 and
//    stored in the warp's private smem region; only __syncwarp, no CTA barrier before the FMAs.
//  * FMA loop in weight-issue order: per (jj, t) one broadcast LDS.128 of x (LK distinct float4 = 1 wavefront for
//    LK <= 8) feeds RT x 4 FMA.
//  * Reduction over the LK lanes of a row segment by shuffle reduce-scatter (V/2 + V/4 + ... shuffles, not V*log2 LK),
//    then the NW warps in smem (fixed order), then the S ranks via st.async to owner ranks + mbarrier (rt14 tail),
//    summed in fixed rank order. Deterministic. One-hot power-of-two probe rows: every partial is 0 or exactly
//    2^p * w, so the output column is reproduced bit-exactly.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace rf3 {

constexpr int K = 8192, N = 256, TR = 16;  // 16 rows per tile -> 16 tiles
constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }
constexpr int pow2ceil(int v) { return v <= 1 ? 1 : 2 * pow2ceil((v + 1) / 2); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ float4 ldw(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldx(const __nv_bfloat16* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// 8 BF16 -> 8 FP32 (exact: bits << 16) -> two st.shared.v4, in one volatile block so that neither the convert nor the
// store can be scheduled above the (volatile) weight loads and stall their issue on the x round trip.
__device__ __forceinline__ void stx(uint32_t a, const uint4& u) {
  asm volatile("{\n\t.reg .b32 f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
               "shl.b32 f0, %1, 16;\n\tand.b32 f1, %1, 0xffff0000;\n\t"
               "shl.b32 f2, %2, 16;\n\tand.b32 f3, %2, 0xffff0000;\n\t"
               "shl.b32 f4, %3, 16;\n\tand.b32 f5, %3, 0xffff0000;\n\t"
               "shl.b32 f6, %4, 16;\n\tand.b32 f7, %4, 0xffff0000;\n\t"
               "st.shared.v4.b32 [%0], {f0, f1, f2, f3};\n\t"
               "st.shared.v4.b32 [%0+16], {f4, f5, f6, f7};\n\t}"
               ::"r"(a), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w) : "memory");
}

template <int M, int S, int NW, int LK>
struct Geo {
  static constexpr int RG = 32 / LK, RT = TR / RG, KS = K / S, KW = KS / NW, NJ = KW / (4 * LK);
  static constexpr int MP = pow2ceil(M), V = RT * MP, LL = ilog2(LK), LV = ilog2(V);
  static constexpr int NSC = LV < LL ? LV : LL, CF = V >> NSC;                // scatter steps, values kept per lane
  static constexpr int XU = M * KW / 8, XPL = (XU + 31) / 32;                 // x uint4 per warp, per lane
  static constexpr int OWN = TR * 8 / S;                                       // (row, token-slot) outputs per owner rank
  static constexpr int SMEM_FLOATS = NW * M * KW + NW * TR * 8 + S * OWN;
  static constexpr int SMEM_BYTES = SMEM_FLOATS * 4 + 16;
  static_assert(RG * LK == 32 && RT * RG == TR, "lane mapping");
  static_assert(KW * NW == KS && NJ >= 1 && NJ * 4 * LK == KW, "k split");
  static_assert((TR * 8) % S == 0 && NW * 32 >= TR * 8, "owner split");
};

// XF 1: x loads issued before the weight loads (0: after them; diagnostic only). SK 1: skeleton, no FMA / no x LDS
// (timing floor of loads + reduction tail; output is NOT correct).
template <int M, int S, int NW, int LK, int XF, int SK>
__global__ void __launch_bounds__(NW * 32, (S >= 16 ? 2 : 1))
kern(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out) {
  using G = Geo<M, S, NW, LK>;
  constexpr int RG = G::RG, RT = G::RT, KS = G::KS, KW = G::KW, NJ = G::NJ, MP = G::MP, V = G::V, LL = G::LL;
  constexpr int NSC = G::NSC, CF = G::CF, XU = G::XU, XPL = G::XPL, OWN = G::OWN;
  extern __shared__ __align__(16) float sm[];
  float* part = sm + NW * M * KW;          // [NW][TR * 8]   slot = row * 8 + token
  float* recv = part + NW * TR * 8;        // [S][OWN]
  const uint32_t bar = (smem_u32(recv + S * OWN) + 7u) & ~7u;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x % S, tile = blockIdx.x / S;
  const int lk = lane % LK, rg = lane / LK;
  const int kw0 = rank * KS + warp * KW;   // first k of this warp
  float* xw = sm + warp * (M * KW);        // this warp's x slice, FP32 [M][KW]

  uint4 xr[XPL];
  float4 wv[NJ][RT];
  const float* wb = w + (size_t)(tile * TR + rg) * K + kw0 + 4 * lk;
  if constexpr (XF) {
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int q = lane + 32 * i;
      if (q < XU) xr[i] = ldx(x + (size_t)(q / (KW / 8)) * K + kw0 + (q % (KW / 8)) * 8);
    }
  }
#pragma unroll
  for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
    for (int rr = 0; rr < RT; ++rr) wv[jj][rr] = ldw(wb + (size_t)rr * RG * K + jj * 4 * LK);
  if constexpr (!XF) {
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int q = lane + 32 * i;
      if (q < XU) xr[i] = ldx(x + (size_t)(q / (KW / 8)) * K + kw0 + (q % (KW / 8)) * 8);
    }
  }
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(S * OWN * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < XPL; ++i) {
    const int q = lane + 32 * i;
    if (q < XU) stx(smem_u32(xw + (q / (KW / 8)) * KW + (q % (KW / 8)) * 8), xr[i]);
  }
  __syncwarp();

  float a[V];  // a[rr * MP + t]
#pragma unroll
  for (int v = 0; v < V; ++v) a[v] = 0.f;
#pragma unroll
  for (int jj = 0; jj < NJ; ++jj) {
    if constexpr (SK) {
#pragma unroll
      for (int rr = 0; rr < RT; ++rr) a[rr * MP] += wv[jj][rr].x;
    } else {
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(xw + t * KW + jj * 4 * LK + 4 * lk);
#pragma unroll
        for (int rr = 0; rr < RT; ++rr) {
          float s = a[rr * MP + t];
          s = fmaf(wv[jj][rr].x, xv.x, s); s = fmaf(wv[jj][rr].y, xv.y, s);
          s = fmaf(wv[jj][rr].z, xv.z, s); s = fmaf(wv[jj][rr].w, xv.w, s);
          a[rr * MP + t] = s;
        }
      }
    }
  }

  // reduce over the LK lanes of a row segment (lane bits 0..LL-1): NSC reduce-scatter steps from the high bit, then
  // plain butterflies on the remaining low bits (only when V < LK). Lane then holds a[0..CF) = values base..base+CF.
#pragma unroll
  for (int s = 0; s < LL; ++s) {
    const int b = LL - 1 - s;
    if (s < NSC) {
      const int h = V >> (s + 1);
      const bool up = (lane >> b) & 1;
#pragma unroll
      for (int i = 0; i < V / 2; ++i) {
        if (i < h) {
          const float keep = up ? a[i + h] : a[i], send = up ? a[i] : a[i + h];
          a[i] = keep + __shfl_xor_sync(0xffffffffu, send, 1 << b);
        }
      }
    } else {
      a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1 << b);
    }
  }
  {
    const int base = (lk >> (LL - NSC)) * CF;
    if ((lk & ((1 << (LL - NSC)) - 1)) == 0) {
#pragma unroll
      for (int c = 0; c < CF; ++c) {
        const int v = base + c, rr = v / MP, t = v % MP;
        if (t < M) part[warp * TR * 8 + (rg + RG * rr) * 8 + t] = a[c];
      }
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < TR * 8) {  // slot = row * 8 + token: sum the NW warps in fixed order, push to owner rank slot / OWN
    const int t = tid & 7;
    float v = 0.f;
    if (t < M) {
      v = part[tid];
#pragma unroll
      for (int q = 1; q < NW; ++q) v += part[q * TR * 8 + tid];
    }
    const int dst = tid / OWN;
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 ::"r"(mapa(smem_u32(recv + rank * OWN + tid % OWN), dst)), "r"(__float_as_uint(v)), "r"(mapa(bar, dst))
                 : "memory");
  }
  if (tid < OWN) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra W; }"
                 ::"r"(bar) : "memory");
    float v = recv[tid];
#pragma unroll
    for (int q = 1; q < S; ++q) v += recv[q * OWN + tid];
    const int slot = rank * OWN + tid, row = slot >> 3, t = slot & 7;
    if (t < M) out[(size_t)t * N + tile * TR + row] = v;
  }
}

typedef void (*fn_t)(const float*, const __nv_bfloat16*, float*);
struct Info { fn_t fn; int m, s, nw, lk, xf, sk, smem; };
#define RF3(M, S, NW, LK, XF, SK) {kern<M, S, NW, LK, XF, SK>, M, S, NW, LK, XF, SK, Geo<M, S, NW, LK>::SMEM_BYTES},
static const Info VS[] = {
RF3(2, 4, 16, 8, 1, 0)
RF3(3, 4, 16, 8, 1, 0)
RF3(4, 4, 16, 8, 1, 0)
RF3(5, 4, 16, 8, 1, 0)
RF3(6, 4, 16, 8, 1, 0)
RF3(7, 4, 16, 8, 1, 0)
RF3(8, 4, 16, 8, 1, 0)
};
}  // namespace rf3

// v: variant index; m must equal the variant's M (compile-time token count). Returns 0 on success.
extern "C" int rf3_launch(int v, const void* w, const void* x, void* out, int m, void* stream) {
  using namespace rf3;
  if (v < 0 || v >= (int)(sizeof(VS) / sizeof(VS[0])) || m != VS[v].m) return -1;
  const Info& in = VS[v];
  if (in.s > 8) cudaFuncSetAttribute(in.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (in.smem > 48 * 1024) cudaFuncSetAttribute(in.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, in.smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * in.s);
  cfg.blockDim = dim3(in.nw * 32);
  cfg.dynamicSmemBytes = in.smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = in.s; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  cfg.attrs = at; cfg.numAttrs = 2;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, in.fn, (const float*)w, (const __nv_bfloat16*)x, (float*)out);
  if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int)e; }
  return 0;
}

"""
_RF3_CPP = r"""
#include <torch/extension.h>
extern "C" int rf3_launch(int, const void*, const void*, void*, int, void*);
int64_t rf3_call(int64_t v, int64_t w, int64_t x, int64_t y, int64_t m, int64_t st) {
  return rf3_launch((int)v, (const void*)w, (const void*)x, (void*)y, (int)m, (void*)st);
}
"""
_RF3_LIB = []
# 058: off. TASK.md: the BF16 hi + lo split "passes at any m"; router m <= 8 goes back to the hi + lo paths (m = 1 stays
# on its pure-FP32 GEMV). rf3 remains built and checked so it can be switched back on.
_RF3_ENABLED = False


def _rf3_build():
    from torch.utils.cpp_extension import load_inline as _li
    _RF3_LIB.append(_li(name="muse_rf3_c056", cpp_sources=_RF3_CPP, cuda_sources=_RF3_SOURCE, functions=["rf3_call"],
                        extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                        with_cuda=True, verbose=False))


_prepare055 = prepare
_kernel055 = kernel_fn


def prepare(weights):
    import threading
    th = threading.Thread(target=_rf3_build)
    th.start()
    state = _prepare055(weights)
    th.join()
    ok = False
    if _RF3_LIB:
        try:
            w = weights["router"].float().contiguous()
            gen = torch.Generator(device=w.device).manual_seed(5611)
            ok = True
            for m in range(2, 9):
                a = torch.randn((m, 8192), device=w.device, dtype=torch.bfloat16, generator=gen)
                a[0].zero_(); a[0, 77] = 8.0
                y = torch.empty((m, 256), device=w.device, dtype=torch.float32)
                if _RF3_LIB[0].rf3_call(m - 2, w.data_ptr(), a.data_ptr(), y.data_ptr(), m, torch.cuda.current_stream().cuda_stream):
                    ok = False; break
                ref = a.double() @ w.double().T
                rel = ((y.double() - ref).norm() / ref.norm()).item()
                if rel > 1e-6 or not torch.equal(y[0], 8.0 * w[:, 77]):
                    ok = False; break
        except Exception as exc:
            print("rf3 unavailable", str(exc)[-300:], flush=True)
            ok = False
    state["rf3_ok"] = ok
    print("056 rf3 FP32 router for m=2..8:", ok, flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    m = x.shape[0]
    if (_RF3_ENABLED and state.get("rf3_ok") and data["config"]["layer"] == "router" and 2 <= m <= 8 and x.is_cuda
            and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and x.shape[1] == 8192
            and x.data_ptr() % 16 == 0 and data["config"]["n"] == 256):
        w = state["ours"]["router"]  # FP32 weight from the (cloned) state
        if w.dtype == torch.float32 and w.is_contiguous() and tuple(w.shape) == (256, 8192):
            out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
            rc = _RF3_LIB[0].rf3_call(m - 2, w.data_ptr(), x.data_ptr(), out.data_ptr(), m,
                                      torch.cuda.current_stream(x.device).cuda_stream)
            if rc:
                raise RuntimeError("rf3 launch failed: " + str(rc))
            return out
    return _kernel055(data, state)



# ---------------------------------------------------------------------------------------------------------------
# loop r1 (fixed_cost): the unpooler slice (first 1024 rows of the BF16 8192x4096 weight) at m in [1] runs a
# plain BF16 CUDA-core GEMV: one or more warps per output row, every weight load (16 B per lane, L1::no_allocate) issued
# at kernel entry, x read through L1 (m1) or staged once per CTA in shared memory by cp.async (m8), FP32 accumulation in
# a fixed order (lane-sequential, then xor-shuffle tree, then warps in index order), BF16 out. One kernel node, no
# cluster, no cross-CTA reduction, no L2 cache-policy hints. The weight pointer is read from the (cloned) state at
# every call. Measured in loop/work/fixed_cost/anat.py; see rounds/loop_r1_fixed_cost.md.
_FC_SOURCE = r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ float dot8(int4 a, int4 b, float acc) {
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float2 fa = __bfloat1622float2(pa[j]);
    float2 fb = __bfloat1622float2(pb[j]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

// y[t][row] = sum_k W[row][k] x[t][k], K = 4096, BF16 in, FP32 accumulate, BF16 out.
// WPR warps per row (each a contiguous 1/WPR of K, 16 B per lane per step), WPC warps per CTA, all weight loads
// issued at entry; x either staged in smem by cp.async (XS) or read per step through L1. LW = 0 drops the weight loads.
template <int M, int WPC, int WPR, int XS, int LW>
__global__ void __launch_bounds__(WPC * 32, 1)
fc_ug(const int4* __restrict__ W, const int4* __restrict__ X, __nv_bfloat16* __restrict__ Y, int n) {
  constexpr int K16 = 512;
  constexpr int PL = K16 / 32 / WPR;
  constexpr int RPC = WPC / WPR;
  extern __shared__ int4 xs[];
  __shared__ float red[WPC][M];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wk = warp % WPR;
  const int row = blockIdx.x * RPC + warp / WPR;
  const int4* wr = W + (long)row * K16 + wk * PL * 32 + lane;
  int4 w[PL];
#pragma unroll
  for (int i = 0; i < PL; i++) w[i] = LW ? ldw(wr + i * 32) : make_int4(lane, i, row, 0x3f803f80);
  float acc[M];
#pragma unroll
  for (int t = 0; t < M; t++) acc[t] = 0.f;
  if constexpr (XS != 0) {
    for (int i = threadIdx.x; i < M * K16; i += WPC * 32) {
      unsigned s = (unsigned)__cvta_generic_to_shared(xs + i);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(X + i));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PL; i++) {
      const int c = (wk * PL + i) * 32 + lane;
#pragma unroll
      for (int t = 0; t < M; t++) acc[t] = dot8(w[i], xs[t * K16 + c], acc[t]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < PL; i++) {
      const int c = (wk * PL + i) * 32 + lane;
#pragma unroll
      for (int t = 0; t < M; t++) acc[t] = dot8(w[i], __ldg(X + t * K16 + c), acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < M; t++) {
    float v = acc[t];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    acc[t] = v;
  }
  if constexpr (WPR == 1) {
    if (lane < M) {
      float v = acc[0];
#pragma unroll
      for (int t = 1; t < M; t++) if (lane == t) v = acc[t];
      Y[(long)lane * n + row] = __float2bfloat16(v);
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < M; t++) red[warp][t] = acc[t];
    }
    __syncthreads();
    if (wk == 0 && lane < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < WPR; q++) v += red[warp + q][lane];
      Y[(long)lane * n + row] = __float2bfloat16(v);
    }
  }
}

template <int M, int WPC, int WPR, int XS, int LW>
static int ug_launch(const void* W, const void* X, void* Y, int n, cudaStream_t st) {
  constexpr int RPC = WPC / WPR;
  if (n % RPC) return -2;
  const int smem = XS ? M * 8192 : 0;
  auto k = fc_ug<M, WPC, WPR, XS, LW>;
  static bool attr = false;
  if (!attr && smem > 48 * 1024) {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e) return (int)e;
  }
  attr = true;
  k<<<n / RPC, WPC * 32, smem, st>>>((const int4*)W, (const int4*)X, (__nv_bfloat16*)Y, n);
  return (int)cudaGetLastError();
}

// BF16 tensor-core GEMV for an 8-row tile with full K per CTA (no cluster, no cross-CTA reduction).
// mma.m16n8k16 with A = x (tokens as rows, rows 8..15 zero), B = W (8 weight rows as n8). Lane (g, t) loads 16 B of
// x[token g] and 16 B of W[row g] at the same k offset 8t within each 32-wide k chunk, which is a valid lane-local k
// order for both fragments (step s uses the lane's k 8t+4s..8t+4s+3). WPC warps split K; fixed-order smem reduce.
template <int M, int WPC>
__global__ void __launch_bounds__(WPC * 32, 1)
fc_tc(const int4* __restrict__ W, const int4* __restrict__ X, __nv_bfloat16* __restrict__ Y, int n) {
  constexpr int K16 = 512;
  constexpr int CH = K16 / 4;
  constexpr int CPW = CH / WPC;
  __shared__ float red[WPC][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 8;
  const int4* wp = W + (long)(row0 + g) * K16 + warp * CPW * 4 + t;
  const int tok = g < M ? g : M - 1;
  const int4* xp = X + (long)tok * K16 + warp * CPW * 4 + t;
  int4 w[CPW], xv[CPW];
#pragma unroll
  for (int i = 0; i < CPW; i++) w[i] = ldw(wp + i * 4);
#pragma unroll
  for (int i = 0; i < CPW; i++) xv[i] = __ldg(xp + i * 4);
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  const unsigned z = 0u;
#pragma unroll
  for (int i = 0; i < CPW; i++) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(xv[i].x), "r"(z), "r"(xv[i].y), "r"(z), "r"(w[i].x), "r"(w[i].y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(xv[i].z), "r"(z), "r"(xv[i].w), "r"(z), "r"(w[i].z), "r"(w[i].w));
  }
  red[warp][g * 8 + 2 * t] = c0;
  red[warp][g * 8 + 2 * t + 1] = c1;
  __syncthreads();
  if (threadIdx.x < 8 * M) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < WPC; q++) v += red[q][threadIdx.x];
    Y[(long)(threadIdx.x >> 3) * n + row0 + (threadIdx.x & 7)] = __float2bfloat16(v);
  }
}

template <int M, int WPC>
static int tc_launch(const void* W, const void* X, void* Y, int n, cudaStream_t st) {
  if (n % 8) return -2;
  fc_tc<M, WPC><<<n / 8, WPC * 32, 0, st>>>((const int4*)W, (const int4*)X, (__nv_bfloat16*)Y, n);
  return (int)cudaGetLastError();
}

extern "C" int fc_ug_call(int v, const void* W, const void* X, void* Y, int n, cudaStream_t st) {
  switch (v) {
    case 32: return ug_launch<1, 16, 8, 0, 1>(W, X, Y, n, st);
  }
  return -1;
}
"""
_FC_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
extern "C" int fc_ug_call(int, const void*, const void*, void*, int, cudaStream_t);
int fc_call(int v, torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  return fc_ug_call(v, w.data_ptr(), x.data_ptr(), y.data_ptr(), 1024, at::cuda::getCurrentCUDAStream().stream());
}
"""
_FC_ROUTES = {1: 32}  # m -> fc_ug instance
_FC_LIB = []
_prepare062 = prepare
_kernel062 = kernel_fn


def _fc_build():
    try:
        from torch.utils.cpp_extension import load_inline as _li
        if not _FC_LIB:
            _FC_LIB.append(_li(name="muse_fc_r1_v1", cpp_sources=_FC_CPP, cuda_sources=_FC_SOURCE, functions=["fc_call"],
                               extra_cflags=["-O3"],
                               extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                               with_cuda=True, verbose=False))
    except Exception as exc:
        print("fc_ug build failed:", str(exc)[-600:], flush=True)


def prepare(weights):
    import threading
    th = threading.Thread(target=_fc_build)  # compile while the base prepares
    th.start()
    state = _prepare062(weights)
    th.join()
    state["fc_ok"] = {}
    try:
        if not _FC_LIB:
            raise RuntimeError("extension not built")
        w = weights["unpooler"]
        if w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (8192, 4096) and w.data_ptr() % 16 == 0:
            gen = torch.Generator(device=w.device).manual_seed(6101)
            ref_w = w[:1024].double()
            for m, v in _FC_ROUTES.items():
                a = torch.randn((m, 4096), device=w.device, dtype=torch.bfloat16, generator=gen)
                a[0].zero_()
                a[0, 77] = 4.0
                y = torch.empty((m, 1024), device=w.device, dtype=torch.bfloat16)
                y2 = torch.empty_like(y)
                if _FC_LIB[0].fc_call(v, w, a, y) or _FC_LIB[0].fc_call(v, w, a, y2):
                    raise RuntimeError(f"launch failed at m={m}")
                torch.cuda.synchronize(w.device)
                ref = a.double() @ ref_w.T
                rel = ((y.double() - ref).norm() / ref.norm()).item()
                if not (rel <= 4e-3 and torch.equal(y[0], (4.0 * w[:1024, 77].float()).to(torch.bfloat16))
                        and torch.equal(y, y2)):
                    raise RuntimeError(f"check failed at m={m} rel={rel}")
                state["fc_ok"][m] = v
    except Exception as exc:
        state["fc_ok"] = {}
        print("fc_ug unavailable:", str(exc)[-600:], flush=True)
    print("loop r1 fc_ug unpooler routes:", state["fc_ok"], flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    v = state.get("fc_ok", {}).get(x.shape[0]) if isinstance(state, dict) else None
    if (v is not None and data["config"]["layer"] == "unpooler" and data["config"]["n"] == 1024 and x.is_cuda
            and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and x.shape[1] == 4096
            and x.data_ptr() % 16 == 0):
        w = state["ours"]["unpooler"]  # BF16 weight from the (cloned) state
        if (w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (8192, 4096) and w.data_ptr() % 16 == 0
                and w.device == x.device):
            out = torch.empty((x.shape[0], 1024), device=x.device, dtype=torch.bfloat16)
            with torch.cuda.device(x.device):
                rc = _FC_LIB[0].fc_call(v, w, x, out)
            if rc:
                raise RuntimeError("fc_ug launch failed: " + str(rc))
            return out
    return _kernel062(data, state)



# ---------------------------------------------------------------------------------------------------------------
# vjh (josemiguel): team vjeux's public bf16 projection kernels on a static route table, on top of candidate 063.
#
# License. The code in _VJH_SOURCE below (CUDA sources and the weight-layout helpers) is taken from
# github.com/vjeux/okc-2026 (muse_bf16_proj submission, file vjeux_bf16.py), used under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0):
#   Copyright (c) 2026 the authors of github.com/vjeux/okc-2026 (team vjeux).
#   Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
#   with the License. Unless required by applicable law or agreed to in writing, software distributed under the
#   License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#   implied. See the License for the specific language governing permissions and limitations under the License.
#
# Changes made to that code (Apache 2.0 section 4(b)), all by josemiguel:
#   - only the routes listed in _VJ_ROUTES are kept: sk2, cgemv, rgemv and rk kernels (sgemv is compiled with
#     them, unused), their shared helpers and the layout builders they need; every other route (skinny TMA, wide,
#     gemm90, gq, gqx, CUTLASS, torchT) and its prepare-time layouts are removed;
#   - routes are static: _static_choice, _candidates, _nearby_choice and _autotune (prepare-time timing of
#     candidates) are removed and the route tuples, with their configs, are hard-coded in _VJ_ROUTES;
#   - the SK2_DELAY_ESC environment read (a debug delay) and its compile flag are removed;
#   - the one evict-last L2 policy helper (unused here) is changed to evict_normal; no keep-in-L2 hint remains;
#   - fresh extension name (muse_vjh_*), one translation unit with only the needed kernels;
#   - new prepare / selftest / dispatch glue (marked josemiguel:).
# The CUDA kernels themselves, their tile sizes and launch configs, are otherwise verbatim.
#
# Prepare-time numeric checks never choose a plan. Each route in _VJ_ROUTES runs once (twice for determinism)
# on random inputs against an FP64 reference, plus an exact power-of-two single-entry row; a route that fails its
# check, or whose build fails, is dropped and that shape falls back to candidate 063. Nothing is timed in prepare.
# kernel_fn consults _VJ_ROUTES first, keyed by (layer, m) with n/k/dtype guards; every other call runs 063.

# josemiguel: static route table, (layer, m) -> vjeux route tuple. Picked from fleet A/B ab1 (vjeux's whole file vs
# 063, 2 seeds x 20 reps; kept only cases faster than |A/A| + 1% with the CI excluding 0) and hard-coded from the
# choices vjeux's own autotuner made on two H200s (identical on both; att_hybrid/probe1.log). Configs as in vjeux's
# tables: sk2 = SK2_CONFIGS row (name, tokr); cgemv = CG_CONFIGS (rows per CTA, threads); rk = K splits from
# RK_SPLITS capped at 132 SMs; torch = F.linear (cuBLAS). Δµs = vjeux - 063 in ab1.
# Dropped after the hybrid A/B (att_hybrid/ab_hyb1.log): qkv_gate m=128 on gqx (+18% once its x box is evict_normal
# instead of evict-last), router m=128 on rk and o m=128 on the big_m cuBLASLt plan (both inside the A/A band).
# Every shape not listed here runs candidate_063 unchanged.
_VJ_ROUTES = {
    ("pooler", 1): ("cgemv", 2, 512),                 # d1 pooler    -0.24 us
    ("unpooler", 1): ("cgemv", 2, 128),               # d1 unpooler  -0.30 us (n = 1024 slice)
    ("router", 1): ("rgemv",),                        # d1 router    -0.18 us (FP32 weights as given)
    ("qkv_gate", 16): ("sk2e", "qkv8t_r144", 16),     # tour_S1: d16 qkv on the qkv8t_r144 row (ring cap 144 KB) in the escape-warp flavour (was sk2 qkv16t_r200)
    ("qkv_gate", 32): ("sk2", "qkv32_r208", 32),      # d32 qkv      -1.03 us
    ("o", 32): ("sk2", "o32h_r100", 32),              # d32 o        -0.96 us
    ("pooler", 32): ("sk2", "pooler32_r144", 32),     # d32 pooler   -1.50 us
    ("unpooler", 32): ("sk2", "u32_r96", 32),         # alyggport: d32 unpooler on alygg u32_r96 geometry
    # top80: ("o", 128) moved from the "torch" route to an lt14 pin (see _LT14_TABLE)
    ("qkv_gate", 1): ("cgemv", 2, 512),           # alyggport: d1 qkv (alygg iv_cg cfg 0 = 2 x 512)
    ("o", 1): ("cgemv", 2, 64),                       # alyggport: d1 o (vjeux cgemv as in alygg)
    ("qkv_gate", 8): ("sk2e", "qkv8t_r144", 8),       # alyggport: v1 qkv, alygg escape-warp sk2 variant
    ("router", 128): ("rk", 16),                      # tour_S1: v16 router on the same rk kernel at K splits 16 (grid 4 x 2 x 16 = 128 CTAs)
    ("router", 256): ("rk", 8),                       # att_climbB: v32 router on alygg's rk (K splits 8, grid 4 x 4 x 8 = 128 CTAs); h2h -0.82 us
    # (the earlier removal of this route was undone by the user ruling of 2026-11-02; see the RK_SRC note)
}

_VJH_SOURCE = r'''# vjeux bf16 projection kernels (subset), from github.com/vjeux/okc-2026, Apache License 2.0.
# Copyright (c) 2026 the authors of github.com/vjeux/okc-2026 (team vjeux). Modified by josemiguel (see the notice in the outer file).
import re
import sys
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

WEIGHT_ROWS = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
UNPOOLER_SLICE_ROWS = 1024

EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
# Packing is rejected when more than this share of weights escapes the window.
MAX_ESCAPE_DENOMINATOR = 200
# base4 packs one window base byte into each byte of a uint32 (see decode8).
BASE4_REPLICATE = 0x01010101
# Stage-count clamps for the TMA skinny kernel's pipeline.
TMA_MIN_STAGES = 2
TMA_MAX_STAGES = 8
# sm_90 / sm_80 shared-memory budgets (bytes) for that pipeline.
SM90_SMEM_BUDGET_BYTES = 112 * 1024
SM80_SMEM_BUDGET_BYTES = 40 * 1024
# Stage-count clamps for the sk2 kernel's ring.
SK2_MIN_STAGES = 2
SK2_MAX_STAGES = 16
# Failure seeds keep selftest / autotune reproducible across runs.
SELFTEST_SEED = 1234
AUTOTUNE_SEED = 4321
AUTOTUNE_REPS = 24
# Autotune replays from a cold L2: this read sweep is larger than L2.
L2_FLUSH_ROWS = 65_536  # 65_536 x 1024 float32 = 256 MiB
# sk2 ring sizing: a config name ending in _rNNN caps the ring at NNN KiB,
# otherwise the default applies; the ring also never exceeds the smem budget
# left after the rest of the kernel's shared-memory layout.
SK2_DEFAULT_RING_CAP_KB = 200
SK2_RING_SMEM_BUDGET_BYTES = 232_448

CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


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
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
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

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
"""

MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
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
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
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
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_normal (josemiguel: was the keep-in-L2 policy)
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""

MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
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

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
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

"""

SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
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

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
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

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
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
      if (dgv & 16) {
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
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

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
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
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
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
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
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
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""


RGEMV_SRC = r"""
// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every
// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
__device__ __forceinline__ float4 ldw_el(const float4* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.nc.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
  return v;
}
template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = ldw_el(p, pol); w[r][2 * j + 1] = ldw_el(p + 1, pol);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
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


// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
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
  constexpr bool HINT = (K == 1024 && 1) || (K == 4096 && 1);  // att_re: keep these planes in L2 across calls (evict_last)
  uint64_t pol = 0;
  if constexpr (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      if constexpr (HINT) {
        asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(lw[r][j].x), "=r"(lw[r][j].y), "=r"(lw[r][j].z), "=r"(lw[r][j].w) : "l"(L + e0), "l"(pol));
        asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(cw[r][j].x), "=r"(cw[r][j].y) : "l"(C + e0 / 2), "l"(pol));
      } else {
        lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
        cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
      }
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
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
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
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

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns
// k = 8i (one 16 B load per row and one of x), fixed-order reductions.
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / NTH / 8;
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint4 w[ROWS][PER], xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);
      float v = acc[r];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][NWARP];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {
  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");
  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {
  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");
  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,
      (int)W.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

# att_climbB rk (josemiguel, 2026-11-02): the rk router kernel below is alygg77's public muse_bf16_proj submission's RK_SRC
# (github alygg77, Apache License 2.0, notice in this file's header; its own design: router-only split-K wgmma GEMM over
# [hi | lo] with an in-kernel clear gated by a per-grid-size arrival counter), verbatim EXCEPT the counter protocol: alygg's
# monotonic generation counter is replaced by an arrive counter that its LAST ARRIVER resets to 0 inside the launch (pollers accept
# 0 as completion); zero at rest, our standing carry-over rule (KILLS B8). Routed for the router at
# m = 256 only (user ruling 2026-11-02: order-dependent fp32 red.add sums within the reference tolerance are acceptable; the
# counters are carry-over state (rk_zc, 16 int32 words, zero at rest, declared in safety). The m = 128 router stays on rt14.
RK_SRC = r"""
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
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
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zc_) {
  // att_climbB v3 (zero-at-rest form, user ruling 2026-11-02): zc_ is the 16-word carry region; arrive word zc_[ntt], reset to 0 by
  // its last arriver inside the launch (no generation math, no departure phase).
  int* const zcnt = zc_ + ntt;
  // (v3: no departure word; the arrive word is reset by its last arriver)
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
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
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    const int target = (int)gridDim.x;   // att_climbB: the counter is 0 at rest, so the wait is for the whole grid's arrivals
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      // att_climbB v3 (zero at rest, no tail work): the arrive ticket; the LAST arriver has acquired every CTA's out-clear and resets
      // the word at once (release); the others poll and accept v >= grid OR v == 0 (0 after their own arrival can only be that reset)
      int old_a;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old_a) : "l"(zcnt) : "memory");
      if (old_a == target - 1) {
        asm volatile("st.release.gpu.global.s32 [%0], 0;" :: "l"(zcnt) : "memory");
      } else {
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (;;) {
          int v;
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
          if (v == 0 || v - target >= 0) break;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
          __nanosleep(128);
        }
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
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
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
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
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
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
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  TORCH_CHECK(zc.numel() >= 16 && zc.scalar_type() == at::kInt, "rk: zc region (16 int32 words)");
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>());
  C10_CUDA_CHECK(cudaGetLastError());
}
"""


def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


SK2_CONFIGS = [  # (name, layer, n_rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL); a name ending in _rNNN caps the ring at NNN KB
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    # okc_tune (14173ac4) retimed winners, Oct 25 12:30 (search-harness ratios vs production in brackets); pair.py both
    # orders: pooler16 -0.43, unpooler16 -0.60, o16 -0.15, qkv8 -0.12, qkv16 -0.08 us (pooler32 r160 / o32 r88: no gain)
    ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1),      # tokr16 [0.973 vs 1.0]
    ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),   # tokr16 [0.961 vs 0.969]
    ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),         # tokr8 [0.969 vs 0.979]
    ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),        # tokr16 [0.985 vs 0.994]
    ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1),                  # tokr16 [0.937 vs 0.957]
    ('u32_r96', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),            # alyggport: alygg77 _U_CFG (d32 unpooler)
]
SK2_PICK = {  # (layer, tokr) -> config name
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o16t_r68',
    ('o', 32): 'o32h_r100',
    ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler16t_r192',
    ('pooler', 32): 'pooler32_r144',
    ('qkv_gate', 8): 'qkv8t_r144',
    ('qkv_gate', 16): 'qkv16t_r200',
    ('qkv_gate', 32): 'qkv32_r208',
    ('router', 8): 'router',
    ('router', 16): 'router',
    ('router', 32): 'router',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16t_r72',
    ('unpooler', 32): 'unpooler32_r144',
}
SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
USE_SK2 = True
WIDE_BF16 = False  # the wide (RS-wgmma) kernel never beats cuBLAS for BF16 m 33..256


def _sk2_name(layer, m):
    return SK2_PICK[(layer, _sk2_tokr(m))]


def _sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(SK2_K[layer] // (ups * 64)) // CL)   # (the largest rank's stages)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1   # (3 when the ring has 3 stages; sized for 4 here)
    rp = R + ((40 - (R % 32)) % 32)
    # everything but the ring: alignment pad, barriers, corrections, peer sums, escape table (<= 64 entries), zero row
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap_kb = SK2_DEFAULT_RING_CAP_KB
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap_kb = int(tail[1])
    ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
    nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
    return hl, nstage


def _sk2_src(sm90):
    lines = []
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if SK2_PICK.get((layer, tokr)) != name:
                continue
            hl, nstage = _sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
                         f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
    return SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()   # the original BF16 weights
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


CG_CONFIGS = {"qkv_gate": (2, 256), "o": (2, 64), "unpooler": (2, 128), "pooler": (2, 512)}   # layer -> (rows per CTA, threads); m = 1
# (v137: pooler m=1 cgemv 2x512 measured -0.34 us vs sk2; 2x256 ties sk2, 4/8 rows or 1 row lose)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()


SK2_BALANCE = True   # v135: deal 4-row groups to sk2 row blocks so every block carries ~the same number of escapes
SK2_BALANCE_LAYERS = {"qkv_gate"}   # v136: only where it measured a gain (qkv m=8/16 -0.5 us; o/unpooler m=32 lost)


def sk2_balance_perm(w, n_rows, R):
    """Row order for R-row sk2 blocks over the first n_rows rows of w: rows sorted by escape count and snake-dealt, so
    every block holds ~the same number of escapes (the escape warps' work sets the CTA tail). perm[p] = original row."""
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    cnt = _escapes(e71, base).sum(1)
    # 4-row groups are dealt (keeps 4-column output groups contiguous: vector stores in the epilogue)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4                                   # groups per block
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = i // nb, i % nb
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)


def sk2_table_add_perm(tab, pmax, perm, R):
    """Append each CTA's row map (R int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return out.contiguous(), pm2


def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())   # per CTA in k order (the kernel walks K once)
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax


def sk2_prepare(weights, state):
    state["sk2"] = {}
    dev = weights["o"].device
    shared = {}
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                             sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
            stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            perm = None
            if SK2_BALANCE and CL == 1 and layer in SK2_BALANCE_LAYERS:
                pkey = (layer, n_rows, R)
                bal = state.setdefault("sk2_bal", {})
                if pkey not in bal:
                    pr = sk2_balance_perm(w, n_rows, R)
                    bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                perm, comp = bal[pkey]
                if comp is None:
                    perm = None
            if perm is None:
                comp = state.setdefault("sk2_comp", {}).get(layer)
                if comp is None:
                    comp = sk2_compress(w.contiguous())
                    state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)   # configs differing only in NACC / ring depth share a stream
            if lkey not in shared:
                tab, pmax = sk2_table(comp, n_rows, R)
                if perm is not None:
                    tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                shared[lkey] = (sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)
    state.pop("sk2_bal", None)

# ---------------------------------------------------------------------------------------------------------------
# josemiguel: glue for the static routes. ROUTES ((layer, m) -> route tuple) is injected by the outer file before
# this source is executed. Only the sk2 configs the routes name are compiled and laid out.
_SK2_NEED = {(r[1], r[2]) for r in ROUTES.values() if r[0] in ("sk2", "sk2e")}
# keep SK2_CONFIGS order (the dispatch index ci is the position in this list; _sk2_src and sk2_prepare both use it)
SK2_CONFIGS = [c for c in SK2_CONFIGS if any(c[0] == nm for nm, _ in _SK2_NEED)]
SK2_PICK = {(c[1], t): c[0] for c in SK2_CONFIGS for nm, t in _SK2_NEED if nm == c[0]}
_KINDS = {r[0] for r in ROUTES.values()}
_ext = None


def _get_ext():
    """josemiguel: one translation unit with only the routed kernels; fixed extension name, no env-dependent flags."""
    global _ext
    if _ext is None:
        src = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", "") + MAP_SRC  # no wgmma route kept
        decl, funcs = [], []
        if "sk2" in _KINDS:
            src += _sk2_src(True)
            decl.append("void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, "
                        "int64_t base4, int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);")
            funcs.append("sk2")
        if _KINDS & {"cgemv", "rgemv", "sgemv"}:
            src += RGEMV_SRC
            decl += ["void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);",
                     "void sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);",
                     "void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, "
                     "torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);"]
            funcs += ["rgemv", "sgemv", "cgemv"]
        if "rk" in _KINDS:
            src += RK_SRC
            decl.append("void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);")
            funcs.append("rk")
        _ext = load_inline(
            name="muse_vjh_s1both",
            cpp_sources="#include <torch/extension.h>\n" + "\n".join(decl) + "\n",
            cuda_sources=src,
            functions=funcs,
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],  # josemiguel: C++20 as our other extensions
            no_implicit_headers=True,
            verbose=False,
        )
    return _ext


_ext_esc = None
ESC_WARPS = 4   # alyggport: alygg77's escape-warp sk2 variant (independent exact escape corrections, per-warp scratch)


def _get_ext_esc():
    """alyggport (from alygg77, Apache 2.0): the sk2 kernel with its escape warps off the ring's empty barriers; each
    of ESC_WARPS warps walks every ESC_WARPS-th escape entry of the CTA's k range and reads x from global memory.
    Built only for the sk2e routes (same SK2_CONFIGS index, same weights stream and escape table as sk2)."""
    global _ext_esc
    if _ext_esc is None:
        want = {r[1] for r in ROUTES.values() if r[0] == "sk2e"}
        source = _sk2_src(True)
        keep = []
        for line in source.split("\n"):
            mm = re.match(r"\s*if \(cfg == (\d+) && tokr == \d+\)", line)
            if mm and SK2_CONFIGS[int(mm.group(1))][0] not in want:
                continue
            keep.append(line)
        source = "\n".join(keep)
        source = source.replace('(NSTAGE >= 4 ? 4 : NSTAGE)', str(ESC_WARPS))
        source = source.replace('NW + (COMP ? NESC : 0)', 'NW')
        source = source.replace('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', '')
        start = source.index('      int pe = 1;')
        end = source.index('\n    }\n    mbar_arrive(cbar);', start)
        source = source[:start] + """
      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (lane < M && kk >= gs0 * KST && kk < (gs0 + nst) * KST) {
          const float v = __bfloat162float(x[(size_t)lane * K + kk]);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * v;
        }
      }
""" + source[end:]
        # distinct kernel symbols from the main extension's sk2 instantiations (same template arguments)
        source = source.replace("sk2_kernel", "sk2e_kernel").replace("launch_sk2", "launch_sk2e")
        src = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", "") + MAP_SRC + source
        _ext_esc = load_inline(
            name="muse_vjh_esc_s1both",
            cpp_sources="#include <torch/extension.h>\nvoid sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, "
                        "torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t cfg, "
                        "int64_t tokr, int64_t dg, torch::Tensor dbgt);\n",
            cuda_sources=src,
            functions=["sk2"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            no_implicit_headers=True,
            verbose=False,
        )
    return _ext_esc


def _n_rows(layer, m):
    return UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else WEIGHT_ROWS[layer]


def vj_prepare(weights):
    """josemiguel: layouts for the routed shapes only (no timing). Returns the vjeux state dict."""
    dev = weights["qkv_gate"].device
    state = {"dummy": torch.zeros(2, dtype=torch.int32, device=dev), "raw": {}, "cg": {}}
    for (layer, m), r in ROUTES.items():
        w = weights[layer]
        if r[0] == "cgemv" and layer not in state["cg"]:
            wc = w[:_n_rows(layer, m)].contiguous()
            cg = cg_compress(wc, r[1])
            if cg is None:
                raise RuntimeError(f"cgemv packing rejected for {layer}")
            state["cg"][layer] = cg
        elif r[0] == "rgemv":
            state["router_f32"] = w.float().contiguous()
        elif r[0] == "torch":
            state["raw"][layer] = w.contiguous()
        elif r[0] == "rk" and "router_cat" not in state:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()
            state["rk_zc"] = torch.zeros(16, dtype=torch.int32, device=dev)   # att_climbB: arrive words [1..4], departure words [9..12]; 0 at rest
    if SK2_CONFIGS:
        sk2_prepare(weights, state)
    return state


def vj_run(route, x, layer, m, n, k, state):
    """josemiguel: one projection on a static route; fresh output on every call."""
    kind = route[0]
    if kind in ("sk2", "sk2e"):
        ci, stream, tab, pmax, b4, n_rows = state["sk2"][route[1]]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        (_get_ext_esc() if kind == "sk2e" else _get_ext()).sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, route[2], 0,
                                                              state["dummy"])
        return out
    if kind == "cgemv":
        cg = state["cg"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], route[1], route[2])
        return out
    if kind == "rgemv":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rgemv(state["router_f32"], x, out, m)
        return out
    if kind == "rk":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rk(state["router_cat"], x, out, route[1], state["rk_zc"])
        return out
    if kind == "torch":
        return F.linear(x, state["raw"][layer][:n])
    raise RuntimeError("vjh: unknown route " + str(route))


def vj_selftest(weights, state, seed=7311):
    """josemiguel: correctness gate only (never a timing or a choice between plans). Returns the routes that pass."""
    ok = {}
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(seed)
    for (layer, m), r in ROUTES.items():
        w = weights[layer]
        n, k = _n_rows(layer, m), w.shape[1]
        try:
            good = True
            for trial in range(2):
                x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
                if trial == 1:
                    x = x * torch.randint(0, 2, (m, 1), device=w.device, generator=g).to(torch.bfloat16) * 64
                x[0].zero_()
                x[0, 77] = 4.0
                y1 = vj_run(r, x, layer, m, n, k, state)
                y2 = vj_run(r, x, layer, m, n, k, state)
                torch.cuda.synchronize()
                ref = x.double() @ w[:n].double().T
                if layer != "router":
                    ref = ref.to(torch.bfloat16).double()
                tol = 2e-5 if layer == "router" else 5e-3
                rel = ((y1.double() - ref).norm() / ref.norm()).item()
                col = (4.0 * w[:n, 77].double())
                if layer != "router":
                    col_ok = torch.equal(y1[0], col.to(torch.bfloat16))
                else:
                    col_ok = ((y1[0].double() - col).norm() / col.norm()).item() < (1e-12 if r[0] == "rgemv" else 1e-4)
                same = torch.equal(y1, y2) if r[0] != "rk" else ((y1 - y2).abs().max().item() <= 1e-4 * y1.abs().max().item())
                fin = bool(torch.isfinite(y1).all())
                if not (rel < tol and col_ok and same and fin and tuple(y1.shape) == (m, n)):
                    good = False
                    print(f"vjh selftest {layer} m={m} {r[0]}: rel {rel:.2e} col {col_ok} same {same} finite {fin} -> off",
                          file=sys.stderr, flush=True)
                    break
            if good:
                ok[(layer, m)] = r
        except Exception as e:  # noqa: BLE001 - a failing route only falls back to 063
            print(f"vjh selftest {layer} m={m} {r[0]}: {type(e).__name__}: {str(e)[:300]} -> off", file=sys.stderr, flush=True)
    return ok
'''
_VJH = {"__name__": "vjh_c064c", "__builtins__": __builtins__, "ROUTES": dict(_VJ_ROUTES)}
exec(compile(_VJH_SOURCE, "vjh_c064c.py", "exec"), _VJH)
_VJH_BUILD = []
_prepare063 = prepare
_kernel063 = kernel_fn


def _vjh_build():
    try:
        _VJH["_get_ext"]()
        if any(r[0] == "sk2e" for r in _VJ_ROUTES.values()):
            _VJH["_get_ext_esc"]()
        _VJH_BUILD.append(True)
    except Exception as exc:  # noqa: BLE001 - a failed build drops every vjh route (all shapes run 063)
        print("vjh build failed:", str(exc)[-1500:], flush=True)


def prepare(weights):
    # josemiguel: compile the vjh extension while 063 prepares; then lay out the routed weights and gate each route on
    # correctness. No timing: a route either passes its check and runs, or is dropped (that shape falls back to 063).
    import threading
    t0 = time.monotonic()
    th = threading.Thread(target=_vjh_build)
    th.start()
    state = _prepare063(weights)
    t1 = time.monotonic()
    th.join()
    t2 = time.monotonic()
    routes = {}
    if _VJH_BUILD:
        try:
            with torch.cuda.device(weights["o"].device):
                vst = _VJH["vj_prepare"](weights)
                routes = _VJH["vj_selftest"](weights, vst)
                torch.cuda.synchronize()
            if routes:
                state["vjh"] = vst
        except Exception as exc:  # noqa: BLE001
            routes = {}
            print("vjh unavailable:", str(exc)[-800:], flush=True)
    state["vjh_routes"] = {f"{layer}:{m}": r for (layer, m), r in routes.items()}
    torch.cuda.empty_cache()
    print("vjh routes", sorted(state["vjh_routes"]), "off", sorted(f"{a}:{b}" for a, b in _VJ_ROUTES if (a, b) not in routes),
          "063_s", round(t1 - t0, 1), "build_wait_s", round(t2 - t1, 1), "vjh_s", round(time.monotonic() - t2, 1),
          "total_s", round(time.monotonic() - t0, 1), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m = cfg["layer"], x.shape[0]
    r = state.get("vjh_routes", {}).get(f"{layer}:{m}") if isinstance(state, dict) else None
    if (r is not None and "vjh" in state and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and cfg["m"] == m
            and cfg["n"] == _VJH["_n_rows"](layer, m) and x.shape[1] == cfg["k"]):
        with torch.cuda.device(x.device):
            return _VJH["vj_run"](r, x, layer, m, cfg["n"], cfg["k"], state["vjh"])
    return _kernel063(data, state)



# ---------------------------------------------------------------------------------------------------------------
# att_bfimp (josemiguel): loop r2 small_occ variant 2's unpooler m8 route (RED 3 + OPT 6), ported unchanged onto vjhE;
# fleet ab vs vjhE (ab-dd44): case 18 -0.14 us (-2.8% [-4.25, -0.68]).
# loop r2 (small_occ): unpooler m8: as v1 (RED 3) plus OPT 6 (x loaded per step in the loop, no order point; escape list first). o m1:
# v18s 256 CTAs x 512 threads (WR 2, WK 8, KU 2, all weight loads at entry, OPT 7) instead of smallm2's 128 x
# 1024.
# Measured in loop/work/small_occ/occ.py (judge conventions); see rounds/loop_r2_small_occ.md. Same lossless 12-bit
# units, escape lists and FP32 mma.sync accumulation as v18; the reduction order is fixed, so results are deterministic.
# No L2 cache-policy hints, no PDL. The packed weights live in state["small_occ"] and are read from the (cloned) state
# at every call; only the exact (layer, m) keys below are routed, everything else falls through to 063.
# josemiguel (vjhG): o m1 dropped; fleet ab 20261028-180331-ab-dd44 measured it +0.14 us (+2.4%, outside A/A + 1%).
_SO_ROUTES = {('unpooler', 8): ((1, 1, 1, 2, 3, 0, 512, 8, 1024, 4096, 1, 16, 2, 2, 6), (1, 16, 2, 2))}
_SO_EXT = "muse_bfimp_so_g1"  # josemiguel: fresh extension name
_SO_LIB = []
_prepare_vjhF_so = prepare
_kernel_vjhF_so = kernel_fn


def _so_source():
    cases = "\n".join(
        f"    case {i}: return v18s_launch_t<{', '.join(str(v) for v in inst)}>(wp, x, out, esc, m, N, K, WR, WK, KU, S,"
        " t01, u01, stream, query);" for i, (inst, _) in enumerate(_SO_ROUTES.values()))
    ldw_old = ('  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n'
               '               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n')
    ldw_new = ('  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));  // att_re: keep the 6.3 MB slice in L2 across calls\n'
               '  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;"\n'
               '               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));\n')
    tmpl = _V18["V18S_CUDA_TEMPLATE"]
    assert tmpl.count(ldw_old) == 1, "att_re: v18s_ldw text not found"
    return tmpl.replace(ldw_old, ldw_new).replace("@@CASES@@", cases).replace("v18s_", "v18sso_")


def _so_build():
    try:
        from torch.utils.cpp_extension import load_inline as _li
        if not _SO_LIB:
            _SO_LIB.append(_li(_SO_EXT, _V18["V18S_CPP"].replace("v18s_", "v18sso_"), cuda_sources=_so_source(),
                               functions=["v18sso_launch"],
                               extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                               no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False))
    except Exception as exc:
        print("small_occ build failed:", str(exc)[-1500:], flush=True)


class _SoShim:
    """v18's plan/verify helpers call ext.v18s_launch; this extension's symbol is renamed."""
    def __init__(self, lib):
        self.v18s_launch = lib.v18sso_launch


def prepare(weights):
    import threading
    th = threading.Thread(target=_so_build)  # compile while the base prepares
    th.start()
    state = _prepare_vjhF_so(weights)
    th.join()
    plans = {}
    try:
        if not _SO_LIB:
            raise RuntimeError("extension not built")
        shim = _SoShim(_SO_LIB[0])
        ids = {inst: i for i, (inst, _) in enumerate(_SO_ROUTES.values())}
        packs, streams = {}, {}
        for (layer, m), (inst, cfg) in _SO_ROUTES.items():
            w = weights[layer]
            if w.dtype != torch.bfloat16 or not w.is_cuda or torch.cuda.get_device_capability(w.device) != (9, 0):
                continue
            with torch.cuda.device(w.device):
                plan = _V18["v18s_plan"](shim, ids, packs, streams, w.contiguous(), layer, (layer, "m", m), inst, cfg)
                torch.cuda.synchronize(w.device)
            if plan is None:
                print(f"small_occ: plan/verify failed for {layer} m={m}", flush=True)
                continue
            plans[(layer, m)] = {"wp": plan["wp"], "esc": plan["esc"], "t01": int(plan["t01"]), "u01": int(plan["u01"]),
                                 "inst_id": plan["inst_id"], "cfg": tuple(plan["cfg"]), "rows": int(plan["rows"]),
                                 "k": int(w.shape[1])}
    except Exception as exc:
        plans = {}
        print("small_occ unavailable:", str(exc)[-600:], flush=True)
    state["small_occ"] = plans
    print("loop r2 small_occ routes:", sorted(plans), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    so = state.get("small_occ") if isinstance(state, dict) else None
    if so and _SO_LIB and x.dim() == 2:
        plan = so.get((data["config"]["layer"], x.shape[0]))
        if (plan is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
                and data["config"]["n"] == plan["rows"] and x.shape[1] == plan["k"] and x.device == plan["wp"].device):
            out = torch.empty((x.shape[0], plan["rows"]), device=x.device, dtype=torch.bfloat16)
            wr, wk, ku, s = plan["cfg"]
            with torch.cuda.device(x.device):
                rc = _SO_LIB[0].v18sso_launch(plan["inst_id"], plan["wp"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                              plan["esc"].data_ptr(), x.shape[0], plan["rows"], plan["k"], wr, wk, ku, s,
                                              plan["t01"], plan["u01"], torch.cuda.current_stream().cuda_stream, 0)
            if rc:
                raise RuntimeError("small_occ launch failed: " + str(rc))
            return out
    return _kernel_vjhF_so(data, state)  # josemiguel: every other shape runs vjhE unchanged


# ---------------------------------------------------------------------------------------------------------------
# alyggport (josemiguel): routes ported from alygg77's public muse_bf16_proj file (Apache 2.0; notice in the header),
# chosen per (layer, m) from fleet head-to-head 20261030-070105-ab-68d9 (alygg file vs vjhG, 4 seeds, padded):
#   pooler m=16  Nathen Fernandes' cps "decodediet" kernel (MIT), ring depth 2, inst (1,2,1,2,0,0,256): -0.32 us
# alygg77's qbig (qkv_gate m=128) and olayer (o m=128) wgmma kernels were tried and dropped: with their activation
# tiles on evict_normal instead of evict_last (our rule) they measured +19.5% and +35.6% (fleet ab 20261030-071330-ab-f3ac).
# The cps kernel and its packers are verbatim except the fixed extension name.
# Nothing is timed in prepare: each route runs a correctness selftest (random + one-hot spike rows against an FP64
# reference, twice for determinism); a failing route is dropped and that shape falls back to vjhG. No scratch tensors:
# every call writes a fresh output; the cluster reductions live in shared memory.
ALY_CPS_NAME = "muse_alyp_cps_a2"
_ALY_ROUTES = {('pooler', 16): 'cps'}
_ALY_INST_P16 = ((1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1), (1, 8, 16, 1))   # alygg _NDD_CPSSM_TABLE_MT[pooler, 2]
_ALY_LIB = {}

import hashlib



_NDD_CPSSM_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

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

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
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

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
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

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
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

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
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
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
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
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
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
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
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

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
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
@@CASES@@
    default: return -99;
  }
}
"""


_NDD_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'


_NDD_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}


_NDD_CPSSM_ESC_CAP = 32


def _NDD_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def _NDD_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _NDD_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


def _NDD_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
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
    code = _NDD_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))


def _NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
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


def _NDD_dd_cap2_b_cpssm_table(base):
    return base * 16843009


def _NDD_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_NDD_dd_cap2_b_cpssm_units(hi), _NDD_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [_NDD_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_NDD_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _NDD_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(_NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_NDD_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}


def _NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)


def _NDD_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = _NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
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
    esc = torch.full((G, _NDD_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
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
        if int(counts.max()) > _NDD_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _NDD_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}


def _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)


def _NDD_dd_cap2_b_cpssm_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full


def _NDD_dd_cap2_b_cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None


def _NDD_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))


def _NDD_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True


def _NDD_dd_cap2_b_cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows


def _NDD_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _NDD_dd_cap2_b_cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _NDD_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _NDD_dd_cap2_b_cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _NDD_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, _NDD_dd_cap2_b_cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _NDD_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


def _NDD_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def _NDD_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _NDD_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = _NDD_CPSSM_CUDA_TEMPLATE
    cpp = _NDD_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = ALY_CPS_NAME
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _aly_build():
    for kind in sorted(set(_ALY_ROUTES.values())):
        try:
            if kind == "cps":
                inst, cfg = _ALY_INST_P16
                _ALY_LIB["cps_inst"] = [inst, _NDD_dd_cap2_b_cpssm_bf16_twin(inst)]
                _ALY_LIB["cps"] = _NDD_cps_build("sm", _ALY_LIB["cps_inst"], 2)
        except Exception as exc:  # noqa: BLE001 - a failed build drops that route
            print(f"alyggport build {kind} failed:", str(exc)[-1500:], flush=True)


def _aly_launch(kind, plan, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    sp = plan   # kind == "cps" (the only kind)
    rc = _ALY_LIB["cps"].dd_cap2_b_cpssm_launch(sp["inst_id"], sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                               sp["esc"].data_ptr(), m, n, x.shape[1], *sp["cfg"], sp["t01"], sp["u01"],
                                               stream, 0)
    if rc:
        raise RuntimeError(f"alyggport {kind} launch failed: {rc}")
    return out


def _aly_selftest(kind, plan, w, m, seed=5309):
    """Correctness only (never a timing): random rows, a one-hot spike row (exact), scaled rows; twice, bitwise equal."""
    g = torch.Generator(device=w.device)
    g.manual_seed(seed)
    n, k = w.shape
    for trial in range(2):
        x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
        if trial == 1:
            x = x * torch.randint(0, 2, (m, 1), device=w.device, generator=g).to(torch.bfloat16) * 64
        x[0].zero_()
        x[0, 77] = 4.0
        y1 = _aly_launch(kind, plan, x, n)
        y2 = _aly_launch(kind, plan, x, n)
        torch.cuda.synchronize()
        ref = (x.double() @ w.double().T).to(torch.bfloat16).double()
        rel = ((y1.double() - ref).norm() / ref.norm()).item()
        col_ok = torch.equal(y1[0], (4.0 * w[:, 77].double()).to(torch.bfloat16))
        if not (rel < 5e-3 and col_ok and torch.equal(y1, y2) and bool(torch.isfinite(y1).all())):
            print(f"alyggport selftest {kind} m={m}: rel {rel:.2e} col {col_ok} same {torch.equal(y1, y2)} -> off",
                  flush=True)
            return False
    return True


_prepare_alyp = prepare
_kernel_alyp = kernel_fn


def prepare(weights):
    import threading
    th = threading.Thread(target=_aly_build)  # compile while vjhG prepares
    th.start()
    state = _prepare_alyp(weights)
    th.join()
    plans = {}
    for (layer, m), kind in _ALY_ROUTES.items():
        if kind not in _ALY_LIB:
            continue
        w = weights[layer]
        try:
            with torch.cuda.device(w.device):
                if kind == "cps":
                    inst, cfg = _ALY_INST_P16
                    ids = {v: i for i, v in enumerate(_ALY_LIB["cps_inst"])}
                    packs, streams = {}, {}
                    sp = _NDD_dd_cap2_b_cpssm_plan(_ALY_LIB["cps"], ids, packs, streams, w, layer, (layer, "mt", 2), inst, cfg)
                    if sp is None:
                        inst = _NDD_dd_cap2_b_cpssm_bf16_twin(inst)
                        sp = _NDD_dd_cap2_b_cpssm_plan(_ALY_LIB["cps"], ids, packs, streams, w, layer, (layer, "mt", 2),
                                                       inst, cfg)
                    plan = None if sp is None else {"wp": sp["wp"], "esc": sp["esc"], "t01": int(sp["t01"]),
                                                    "u01": int(sp["u01"]), "inst_id": int(sp["inst_id"]),
                                                    "cfg": tuple(sp["cfg"]), "rows": int(sp["rows"])}
                ok = plan is not None and _aly_selftest(kind, plan, w, m)
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"alyggport {layer} m={m} {kind}: {type(exc).__name__}: {str(exc)[:400]} -> off", flush=True)
        if ok:
            plans[f"{layer}:{m}"] = dict(plan, kind=kind)
    state["alyp"] = plans
    torch.cuda.empty_cache()
    print("alyggport routes:", sorted(plans), "off:", sorted(f"{a}:{b}" for a, b in _ALY_ROUTES if f"{a}:{b}" not in plans),
          flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    p = state.get("alyp", {}).get(f"{cfg['layer']}:{x.shape[0]}") if isinstance(state, dict) else None
    if (p is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and cfg["m"] == x.shape[0] and cfg["n"] == p["rows"] and x.shape[1] == cfg["k"]):
        with torch.cuda.device(x.device):
            return _aly_launch(p["kind"], p, x, cfg["n"])
    return _kernel_alyp(data, state)


# ---------------------------------------------------------------------------------------------------------------
# bigm: RS128 (chenwainuo/okc, Apache-2.0) routes, see the header. Namespace _RQ holds their code.
_RQ_SRC = r'''# Extracted from chenwainuo/okc muse_bf16_proj/submission.py (Apache-2.0, https://github.com/chenwainuo/okc) for the
# att_bigm RS128 experiments: 12-bit pack (_c12), RS128 kernel source (RQCU), variant table (RQV), host helpers.
import torch, time
from torch.utils.cpp_extension import load_inline
_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))
def _c12(fr, dv=1):
    """bf16 fragments [T, KC, 4, 32, 8] -> (uint8 [T, KC, 3, 32, 16], table, escapes [E, 6] (tile, ch, j, lane, v, xor)) or None"""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = ((d << torch.tensor(_OS[dv], device=dev)) | (sg.long() << torch.tensor(_SS[dv], device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
    if not torch.equal(_unc12(data, tab, esc, dv), b):
        return None
    return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc


def _unc12(data, tab, esc, dv):
    """independent decoder (mirrors the kernel's byte permutes) for the exactness proof"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_OS[dv], device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_SS[dv], device=dev)) & 1
    tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()


RQV = [  # (name, NT, ST, GS, PRB, WM, INS, FL): the two instances this file builds
    ("d2s5hzwP", 128, 5, 1, 0, 0, 0, 42999939),
    ("s4s5hzw", 128, 5, 1, 0, 0, 0, 9437187),
]
RQMS = {nm: 2 for nm in ("m2s3m1hz", "m2s4m1hz", "m2s3m1h", "m2s4m1h", "m2s3m1hze", "m2s4m1hze", "m2s3m2hz", "m2s4m2hz",
                        "m2s3m1z", "m2s4m1z", "m2s3m1zEH", "m2s4m1zEH", "m2s3m1hzEH", "m2s4m1hzEH",
                        "m2s3m1hzi", "m2s4m1hzi")}
RQI = {v[0]: i for i, v in enumerate(RQV)}
RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)
  const uint32_t* esc2;              // FL bit 20: per-(warp,lane) sub-lists [KS][NB][8][32][4], sentinel-terminated
  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load
  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)
  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches
  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
// wf_rq128b: relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter
// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just
// issued (P4: 95 clk) -- is not needed.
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
// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
// wf_dilp DILP (FL bit 12): the same 36 ALU ops, written as four independent 3-deep chains: every (hl, hh) pair is
// computed first (8 words, 20 ops, all independent), then the 16 PRMTs (all independent). rq_unit's per-dec form makes the
// compiler walk the four sub-blocks in order (each PRMT waits on its own LDS->LOP3->IADD chain); here the four chains'
// latencies overlap. Same values, same order of A[] writes.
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
// wf_rq128b WK: apply one patch-table word (bit 15 valid, 11:8 reg, 7 half, 6:0 xor7) to a decoded A fragment. The
// predicate is per-lane but the *instruction count* is warp-uniform, so the wgmma.fence no longer waits for a walker.
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
// wf_rq128b FX2: the same walk with a fixed iteration count (warp-uniform instruction count, so the wgmma.fence of the
// warpgroup no longer waits for the warp that happens to walk the longest list). K must be >= the max hits per stage.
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
// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within
// the CTA's range. The warp's list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read
// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).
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
// wf_dilp WPF (FL bit 13): the same walk with the next entry's shfl issued before the current entry's 16 predicated XORs,
// so the shfl latency (the only dependent chain in the walk) hides under the apply instead of stalling the wgmma.fence.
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
// FL bit 20: per-thread staged cursor.  E holds this thread's own escape entries sorted by stage (head = E.x),
// hs = E.x >> 17 kept pre-shifted so the common path is one compare + one branch; no shfl, no cross-lane dependency.
// The apply needs a runtime register index, so it is either 16 predicated XORs (if-converted -> 32 instrs EVERY stage,
// measured: loop body 2120 vs 1120 no-escape) or a real branch around them.  asm volatile cannot be if-converted, so
// rq_xor16 keeps the branch: common path = ISETP + BRA.  FL bit 22 = the __any_sync (warp-uniform branch) flavour.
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
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {  // if-convertible 16-way select
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 20: real branch
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 22: warp-uniform
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
// bit 23: warp-uniform branch (__any_sync) around the asm apply -> the apply is neither if-converted nor hoisted out of
// the loop (micro: loop body 107 vs 101 no-escape, 115 vote+select, 199 asm alone), so wgmma.fence has nothing to wait for
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
// FL bit 25 (wf_escur3 H2b, ported): patch the 8 hi-byte registers instead of the 16 A registers.
// rq_unit_ilp builds A[4g+0]=PRMT(q0,hl_g,0x5140) A[4g+1]=PRMT(q0,hl_g,0x7362) A[4g+2]=PRMT(q0,hh_g,0x5140)
// A[4g+3]=PRMT(q0,hh_g,0x7362), so entry (reg, half) -> H[reg>>1], byte (reg&1)*2 + half => 8 predicated XORs
// instead of 16 (half the apply block, so the taken branch over it is cheap).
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
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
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
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA
  static constexpr int XBS = MS * XB, WBS = MS * WB;  // MS k64 stages per ring slot (MS = 2: merged k128 slot)
  static constexpr int PTW = 68;  // u32 per (slot, warp): hdr, u0 mask, u1 mask, 2 patch words per lane
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);  // WK patch table
};

// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier
// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier
// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after
// the wait_group that retires the slot's wgmmas). The W lane may refill a slot before the x lane: its next arrive on the
// slot's full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),
// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,
// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool MRG = (FL & 64) != 0;    // one empty barrier per slot: the x release is folded into the W release
  constexpr bool RLAX = (FL & 128) != 0;  // relaxed (non-release) empty arrive
  constexpr bool NOE = (FL & 512) != 0;   // PROBE: no escape walk (wrong output, times the floor)
  constexpr bool FX2 = (FL & 16384) != 0;  // fixed-iteration uniform escape loop (bit 14: bit 10 is pw47's H2)
  constexpr bool WK = (FL & 32768) != 0;   // patch-table walker (warp PW+3) instead of the per-warp escape list walk (bit 15: bit 11 is pw47's F2)
  constexpr bool DILP = (FL & 4096) != 0; // wf_dilp: 4 independent decode chains (rq_unit_ilp)
  constexpr bool WPF = (FL & 8192) != 0;  // wf_dilp: escape walk with the next-entry shfl prefetched
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)
  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed
  constexpr bool WON = PRB != 7 && !RES;                               // W streamed
  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)
  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a
  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps
  constexpr bool HALF = (FL & 16) != 0;
  // NOTE (josemiguel): 'approved' in the message below is chenwainuo's upstream wording (the variants the original author
  // validated for the EH epilogue backport), NOT a user ruling; the rulings that govern this file are quoted in the Python header.
  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  // wf_rq32b: 2 CTAs per SM. FL bit 10 (H2): 256-thread CTA = 4 math warps + W lane + x lane + 2 zeroing warps, HALF
  // (64 W rows) only, launch cap 128 regs, math 216 / producer 40. FL bit 11 (F2): 384 threads, full 128 rows, launch
  // cap 84 regs, math 104 / producer 40 (KS must double so the grid still fills 2 x 132 SMs).
  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;                       // first producer warp (W lane = PW, x lane = PW+1, zero = PW+2..)
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);     // math-warp setmaxnreg target (H2 pool = 256*128, F2 = 384*80)
  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x
  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  // MS (k64 stages per ring slot): one full/empty barrier pair, one MS*12 KB W bulk and MS x tiles per slot; the consumer
  // round must cover a whole slot (GS == MS) so a slot is released exactly once per round
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;  // WK patch table: [slot][warp][hdr + 2 words per lane]
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
                 VASM = (FL & 8388608) != 0;
  constexpr bool CURP = (FL & 33554432) != 0;  // wf_escur3 H2b: cursor + 8-way hi-byte apply (rq_hi8/rq_fixp8/rq_prmtA)
  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  // wf_rq32 FL bit 8 (ESPLIT): the entry x tiles are issued by the x lane (warp 9) in parallel with the W lane's bulks
  // (one bar.sync 6,64 after the init fence); bit 9 (EFENCE): the epilogue's fence.proxy.async.global is dropped (the
  // zeroing warp already fenced its own stores before publishing zflag).  Both measured within noise (batch 3):
  // ESPLIT -0.06..+0.11 us, EFENCE -0.22..+0.05 us on qkv m=32/16 -> no RQV entry uses them (dead code, kept for the
  // record; FL 35 is unchanged).
  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait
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
        rq_expect(full + 8 * slot, n * WB);  // two arrivals (count 2), as the W and x lanes would make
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
  auto walk = [&]() {  // WK patch-table walker (warp PW+3): lane l walks math warp l's escape list and publishes
    // (hdr, 2 words per lane) into the slot's table before arriving on the slot's full barrier
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {  // clear the words this slot's previous fill set (the consumer is done with them: xempty)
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
  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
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
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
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
    } else if (ZI && warp >= PW + 2) {  // in-kernel zeroing: this CTA's 1/KS token slice of its row block's 128 out columns,
      // then a release increment of the block's counter; every reduce-add into the block first acquires counter == KS
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it
        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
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
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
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
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds
  // round G = stages GS*G .. GS*G + GS - 1 (the last round may be partial)
  auto ldr = [&](int G) {  // full waits, LDS of this warp's 48 B per lane per stage, W slots released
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
    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work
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
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {  // NSC: compile-time stage count of this round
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
    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)
    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once
    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under
    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)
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
    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GS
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
      if (GS > 1 && NGT > NGF) {  // partial last round (KCS % GS stages; GS = 2: one stage), buffer parity by G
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
  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half's reduce-add issued before the second
    // half's stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map's box is NT / 2 tokens.
    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.
    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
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
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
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
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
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
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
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
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written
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
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {  // wf_rq32b: CTAs per SM at this launch geometry (regs + smem)
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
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
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}
"""


def _rqwg(n):
    """rq_wgmma<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a
    register (0 on the CTA's first k16: no accumulator zero-fill), scale-a = scale-b = 1, trans-b = 0"""
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    a = ", ".join("%%%d" % (nd + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
             "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
            % (n, nd, nd + 5, n, d, a, nd + 4, outs))


def _rqss(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
             "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
            % (n, nd, nd + 2, n, d, nd, nd + 1, outs))


def _rqsrc(vs):
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8] + (RQMS.get(v[0], 1),)))
                      for i, v in enumerate(vs))
    return RQCU.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace("@@CASES@@", cases)


RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
_rqmod = [None, None]
_rqmod2 = [None, None]  # rs32: the m = 16 / 32 instances, a second extension built on its own thread


def _rqext(vs=None, verbose=False, slot=None):
    vs = RQV if vs is None else vs
    src = _rqsrc(vs)
    slot = _rqmod if slot is None else slot
    if slot[0] is None or slot[1] != src:
        import os
        import hashlib
        tag = "okc_rs128_" + hashlib.sha256(src.encode()).hexdigest()[:10]
        flags = RQFLAGS + (["-Xptxas=-v"] if verbose else [])
        slot[0] = load_inline(tag + ("v" if verbose else ""), cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=flags, verbose=verbose)
        slot[1] = src
    return slot[0]


def _pack_nat(w):
    """pw10 _pack_nat: bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] in natural k order (wgmma B = x
    in natural k): step q, lane g*4+t, value v = (kh, half, e) holds W[16T + 8*half + g][64c + 16q + 8*kh + 2t + e]"""
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)  # T, half, g, c, q, kh, t, e
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()


def _rqpack(w):
    """12-bit pack re-blocked to 128-row blocks: [N/128][K/64][8 tiles][1536 B] (one 12,288 B bulk copy per stage),
    the decode table word, and the escape rows (tile, chunk, step, lane, value, xor); None if the pack is not exact"""
    N, K = w.shape
    c = _c12(_pack_nat(w), 1)
    if c is None or N % 128:
        return None
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return lay, tab, esc


def _rqunpack(lay, tab, esc, N, K):
    """independent check of the re-blocking: unpack [NB][KC][8][1536] with _unc12 and undo _pack_nat -> bf16 [N, K]"""
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _unc12(data, tab, esc, 1)  # [T, KC, 4, 32, 8] int32 bf16 bits
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)  # int32 bf16 bits (compare with w.view(int16) & 0xffff)


def _rqesc(esc6, NB, KC, KS, dev):
    """escape lists for grid (NB, KS): one fixed-stride slot of CAP entries per (ks, nb, warp) (CAP a multiple of 32,
    > the longest list, so every list ends in a sentinel), + 32 trailing sentinels; int32 [KS*NB*8*CAP + 32]"""
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = tile // 8, tile % 8
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = gw[o], ent[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    else:
        cap = 32
    arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)


def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
    """FL bit 20 lists: one fixed slot of CAPT entries per (ks, nb, warp, lane), sorted by stage, sentinel-terminated
    -> int32 [KS*NB*8*32*CAPT].  Returns (arr, max entries in any slot); arr is None if a slot overflows CAPT."""
    G = KS * NB * 8
    if not len(esc6):
        return torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.int32, device=dev), 0
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return None, mx
    arr = torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx




_EYE = {}


def _rqval(fn, w, m, n, gen, tol):
    """exactness proof, no timing: one-hot x8 rows must reproduce W's columns bit-exactly over every K column (a single nonzero
    K slice, so the bf16 split-K reduce-add is exact), random and outlier rows within tol (judge: 1e-2, rows 5x)."""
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
            return False, "launch error"
        got = out[: min(m, K - start)]
        want = exact[start:start + got.shape[0]] * 8.0
        if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
            return False, "one-hot mismatch at column %d" % start
    for dist in (1.0, 30.0):
        x = torch.randn((m, K), generator=gen, device=w.device)
        if dist != 1.0:
            x[:, torch.randperm(K, generator=gen, device=w.device)[: K // 100]] *= dist
        x = x.to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        if fn(x, o) != 0:
            return False, "launch error"
        ref = x.double() @ w[:n].double().t()
        err = float((o.double() - ref).norm() / ref.norm())
        row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
            return False, "random rel L2 %.2e row %.2e > %.0e" % (err, row, tol)
    return True, "ok %.1e" % err
'''
_RQ = {"__name__": "chenwainuo_rs128", "__builtins__": __builtins__}
exec(compile(_RQ_SRC, "chenwainuo_rs128.py", "exec"), _RQ)
_RQ_ROUTES = {('qkv_gate', 128): 'd2s5hzwP', ('pooler', 128): 'd2s5hzwP', ('unpooler', 128): 'd2s5hzwP'}   # (layer, m) -> variant, static; KS one-wave grid: N/128 x KS <= 132
_RQ_KS = {"pooler": 4, "unpooler": 2, "qkv_gate": 7}
_RQ_TOL = {7: 8e-3, 4: 6e-3, 2: 5e-3}
_RQ_LIB = []
_prepare_rq = prepare
_kernel_rq = kernel_fn


def _rq_build():
    if not _RQ_ROUTES:
        return
    try:
        _RQ_LIB.append(_RQ["_rqext"]([_RQ["RQV"][_RQ["RQI"][v]] for v in sorted(set(_RQ_ROUTES.values()))]))
    except Exception as exc:  # noqa: BLE001
        print("rq build failed:", str(exc)[-600:], flush=True)


def prepare(weights):
    import threading
    th = threading.Thread(target=_rq_build)  # compile while the base prepares
    th.start()
    state = _prepare_rq(weights)
    th.join()
    plans = {}
    names = sorted(set(_RQ_ROUTES.values()))
    for (layer, m), vname in _RQ_ROUTES.items():
        w = weights[layer]
        try:
            if not _RQ_LIB or w.dtype != torch.bfloat16 or not w.is_cuda or torch.cuda.get_device_capability(w.device) != (9, 0):
                raise RuntimeError("extension or device unavailable")
            with torch.cuda.device(w.device):
                n, K = w.shape
                pk = _RQ["_rqpack"](w)
                if pk is None or not torch.equal(_RQ["_rqunpack"](*pk, n, K), w.view(torch.int16).int() & 0xffff):
                    raise RuntimeError("pack not exact")
                lay, tab, esc6 = pk
                KS = _RQ_KS[layer]
                dev = w.device
                esc = _RQ["_rqesc"](esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                spec = _RQ["RQV"][_RQ["RQI"][vname]]
                esc2 = torch.empty(0, dtype=torch.int32, device=dev)
                if spec[7] & 1048576:  # cursor variants read per-(warp, lane) escape sub-lists
                    esc2, mx2 = _RQ["_rqesc2"](esc6, lay.shape[0], lay.shape[1], KS, dev)
                    if esc2 is None:
                        raise RuntimeError("escape cursor overflow %d" % mx2)
                plan = {"i": names.index(vname), "lay": lay, "tab": int(tab), "esc": esc, "esc2": esc2, "KS": KS,
                        "carry": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev),
                        "e": torch.empty(0, dtype=torch.int64, device=dev), "sink": torch.zeros(4, dtype=torch.int32, device=dev),
                        "n": int(n), "K": int(K)}
                gen = torch.Generator(device=dev).manual_seed(12828)
                ok, msg = _RQ["_rqval"](lambda xx, oo: _rq_call(plan, xx, oo), w, m, n, gen, _RQ_TOL[KS])
                torch.cuda.synchronize(dev)
                if not ok:
                    raise RuntimeError(msg)
                plans[f"{layer}:{m}"] = plan
        except Exception as exc:  # noqa: BLE001
            print(f"rq {layer} m={m}: {type(exc).__name__}: {str(exc)[:300]} -> off", flush=True)
    state["rq"] = plans
    torch.cuda.empty_cache()
    print("bigm rq routes:", sorted(plans), "off:", sorted(f"{a}:{b}" for a, b in _RQ_ROUTES if f"{a}:{b}" not in plans), flush=True)
    return state


def _rq_call(p, x, out):
    return _RQ_LIB[0].rqrun(p["i"], p["lay"], x, out, p["esc"], p["esc2"], p["carry"], p["KS"], p["tab"], 0, p["e"], p["sink"], 0)


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    p = state.get("rq", {}).get(f"{cfg['layer']}:{x.shape[0]}") if isinstance(state, dict) else None
    if (p is not None and _RQ_LIB and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and cfg["m"] == x.shape[0] and cfg["n"] == p["n"] and x.shape[1] == cfg["k"] == p["K"]):
        out = torch.empty((x.shape[0], p["n"]), device=x.device, dtype=torch.bfloat16)
        with torch.cuda.device(x.device):
            rc = _rq_call(p, x, out)
        if rc:
            raise RuntimeError("rq launch failed: %d" % rc)
        return out
    return _kernel_rq(data, state)



# ---------------------------------------------------------------------------------------------------------------
# att_code11 (josemiguel, 2026-10-30): "c11m1" -- the m = 1 GEMV of vjeux's cgemv (Apache 2.0, notice in the vjh
# section of the file this is embedded in) on a lossless 11-bit weight code with exact escape corrections.
#
# Code (per BF16 weight: sign, exponent e = 8 bits, 7 mantissa bits; e71 = e >> 1):
#   L plane: the low byte (e & 1, 7 mantissa bits) of every weight, row-major (as cgemv).
#   O plane: 2-bit offset o = e71 - bn, clamped to [0, 3]; bn = start of the 4-wide e71 window with the most weights.
#   S plane: the sign.
#   Thread t of CTA c (rows 2c, 2c + 1) owns k = j * 16 * NTH + 16 * t + rr (rr = 0..15) of both rows, as cgemv.
#   Its O word for row r: byte b, bits 2g..2g+1 = weight rr = 4g + b; its S word: bit 8b + 4r + g.
#   -> 11 bits per weight; decode of 4 weights: hi = ((O >> 2g) & 0x03030303) + bn * 0x01010101, sign bit 7, two prmt.
# Escapes: weights with e71 outside [bn, bn + 3] (1.35% at K = 8192) decode to the clamped value wd; a per-CTA list of
# u32 entries (k | r << 13 | original BF16 bits << 16; unused slots 0xFFFFFFFF) is loaded with the weights, one or more
# entries per thread, and after the main loop each entry adds x[k] * w - x[k] * wd (two FMAs, original operands) to its
# row. Rows are permuted in prepare (fewest-escape row paired with most-escape row) so every CTA's list is ~the same
# length (less padding); out[perm[row]]. Same thread/k mapping, same reduction order every call: deterministic.

C11M1_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

template <int NTH, int K, int EPT, bool PERM>
__global__ void __launch_bounds__(NTH) c11m1_kernel(const uint8_t* __restrict__ L, const uint2* __restrict__ O,
    const uint32_t* __restrict__ S, const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ etab, int pmax,
    const int* __restrict__ perm, __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int ROWS = 2;
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "c11m1: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP];
  uint4 lw[ROWS][PER]; uint2 ow[PER]; uint32_t sw[PER]; uint4 xq[PER][2];
  uint32_t en[EPT];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j)
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid));
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const size_t ci = ((size_t)blockIdx.x * PER + j) * NTH + tid;
    ow[j] = __ldg(O + ci);
    sw[j] = __ldg(S + ci);
  }
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int idx = tid + NTH * i;
    en[i] = idx < pmax ? __ldg(etab + (size_t)blockIdx.x * pmax + idx) : 0xFFFFFFFFu;
  }
  int orow = r0 + tid;
  if (PERM && tid < ROWS) orow = __ldg(perm + r0 + tid);
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xq[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xq[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xq[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t Ow = r ? ow[j].y : ow[j].x;
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t hi = (((Ow >> (2 * g)) & 0x03030303u) + base4) | ((sw[j] << (7 - (4 * r + g))) & 0x80808080u);
        const uint32_t p01 = __byte_perm(lws[g], hi, 0x5140), p23 = __byte_perm(lws[g], hi, 0x7362);
        const float* xg = xf + 4 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
      }
      acc[r] = v;
    }
  }
  const uint32_t bq = base4 & 0xFFu;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const uint32_t e = en[i];
    if (e != 0xFFFFFFFFu) {
      const uint32_t t = e >> 16, hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
      const uint32_t ec = e71 < bq ? bq : (e71 > bq + 3u ? bq + 3u : e71);
      const float wd = __uint_as_float(((((hi & 0x80u) | ec) << 8) | (t & 0xFFu)) << 16);
      const float xv = __bfloat162float(__ldg(x + (e & 0x1FFFu)));
      const float c = fmaf(-xv, wd, xv * __uint_as_float(t << 16));
      if ((e >> 13) & 1u) acc[1] += c; else acc[0] += c;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[orow] = __float2bfloat16_rn(v);
  }
}

void c11m1(torch::Tensor L, torch::Tensor O, torch::Tensor S, torch::Tensor x, torch::Tensor etab, int64_t pmax,
           torch::Tensor perm, torch::Tensor out, int64_t base4, int64_t nth) {
  const int N = out.size(1), K = x.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % 2 == 0 && L.numel() >= (int64_t)N * K, "c11m1: shapes");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>();
  auto a1 = reinterpret_cast<const uint2*>(O.data_ptr());
  auto a2 = reinterpret_cast<const uint32_t*>(S.data_ptr());
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const uint32_t*>(etab.data_ptr());
  auto pp = perm.numel() ? perm.data_ptr<int>() : nullptr;
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int pm = (int)pmax;
  const int ept = (pm + (int)nth - 1) / (int)nth;
  const uint32_t b4 = (uint32_t)base4;
  @@DISPATCH@@
  TORCH_CHECK(false, "c11m1: no instantiation for K=", K, " nth=", nth, " ept=", ept);
}
"""

C11M1_CFGS = [(512, 8192)]


def c11m1_source(cfgs=C11M1_CFGS):
    lines = []
    for nth, k in cfgs:
        for e in (1, 2):
            for pr in ("true", "false"):
                lines.append(f"if (K == {k} && nth == {nth} && ept <= {e} && perm.numel() {'>' if pr == 'true' else '=='} 0) {{ c11m1_kernel<{nth}, {k}, {e}, {pr}><<<N / 2, {nth}, 0, st>>>"
                             f"(a0, a1, a2, xp, tp, pm, pp, op, b4); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }}")
    return C11M1_SRC.replace("@@DISPATCH@@", "\n  ".join(lines))


C11M1_CPP = ("#include <torch/extension.h>\nvoid c11m1(torch::Tensor L, torch::Tensor O, torch::Tensor S, torch::Tensor x, "
             "torch::Tensor etab, int64_t pmax, torch::Tensor perm, torch::Tensor out, int64_t base4, int64_t nth);")


def c11m1_build(name):
    from torch.utils.cpp_extension import load_inline
    return load_inline(name, C11M1_CPP, cuda_sources=c11m1_source(), functions=["c11m1"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _c11m1_u32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def c11m1_pack(w, nth, balance=True):
    """W [N, K] BF16 -> the c11m1 planes, escape table and row permutation. Lossless: every weight is decoded back
    from the stored planes with the kernel's bit operations (escaped weights from their table entry) and compared with
    the original bits; any mismatch raises."""
    N, K = w.shape
    PER = K // (16 * nth)
    assert N % 2 == 0 and PER >= 1 and PER * 16 * nth == K and K <= 8192
    bits0 = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e710 = (bits0 >> 8) & 0x7F
    hist = torch.bincount(e710.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 4].sum() for b in range(125)])
    bn = int(win.argmax())
    if balance:
        cnt = ((e710 < bn) | (e710 > bn + 3)).sum(1)
        order = torch.argsort(cnt, stable=True)
        perm = torch.stack([order[: N // 2], order.flip(0)[: N // 2]], dim=1).reshape(-1)
    else:
        perm = torch.arange(N, device=w.device)
    t = bits0[perm].view(N // 2, 2, PER, nth, 16)                                # [p, r, j, tid, rr]
    hi, low = t >> 8, t & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    o = (e71 - bn).clamp(0, 3)
    esc = (e71 < bn) | (e71 > bn + 3)
    rr = torch.arange(16, device=w.device)
    osh = 8 * (rr % 4) + 2 * (rr // 4)
    ssh = (8 * (rr % 4) + rr // 4).view(1, 16) + 4 * torch.arange(2, device=w.device).view(2, 1)
    Ow = (o << osh).sum(-1)                                                     # [p, r, j, tid]
    Sw = (sign << ssh.view(1, 2, 1, 1, 16)).sum((-1, 1))                        # [p, j, tid]
    O = _c11m1_u32(Ow.permute(0, 2, 3, 1).contiguous()).contiguous()           # [p, j, tid, 2] (uint2)
    S = _c11m1_u32(Sw).contiguous()
    L = low.reshape(N, K).to(torch.uint8).contiguous()
    # escape table
    p_i, r_i, j_i, t_i, q_i = esc.nonzero(as_tuple=True)
    kk = j_i * 16 * nth + 16 * t_i + q_i
    ent = kk | (r_i << 13) | (t[p_i, r_i, j_i, t_i, q_i] << 16)
    order = torch.argsort(p_i * 16384 + kk)
    ent, p_s = ent[order], p_i[order]
    cnt = torch.bincount(p_s, minlength=N // 2)
    pmax = max(1, int(cnt.max()))
    pmax += (-pmax) % 4
    start = torch.cumsum(cnt, 0) - cnt
    slot = torch.arange(ent.numel(), device=w.device) - start[p_s]
    tab = torch.full((N // 2, pmax), 2 ** 32 - 1, dtype=torch.int64, device=w.device)
    tab[p_s, slot] = ent
    if bool((ent == 2 ** 32 - 1).any()) or pmax > 2 * nth:
        raise RuntimeError("c11m1: escape table")
    # lossless proof: decode every weight from the stored tensors (the kernel's bit operations), escapes from the table
    Lt = L.view(N // 2, 2, PER, nth, 16).to(torch.int64)
    Ot = O.to(torch.int64) & 0xFFFFFFFF                                         # [p, j, tid, 2]
    St = (S.to(torch.int64) & 0xFFFFFFFF).view(N // 2, 1, PER, nth, 1)
    od = (Ot.permute(0, 3, 1, 2).unsqueeze(-1) >> osh) & 3
    sd = (St >> ssh.view(1, 2, 1, 1, 16)) & 1
    dec = (((sd << 7) | (bn + od)) << 8) | Lt
    tb = tab[tab != 2 ** 32 - 1]
    rows_e = torch.nonzero(tab != 2 ** 32 - 1, as_tuple=True)[0]
    k_e, r_e = tb & 0x1FFF, (tb >> 13) & 1
    dec_flat = dec.reshape(N // 2, 2, K)
    dec_flat[rows_e, r_e, k_e] = tb >> 16
    if not torch.equal(dec_flat.reshape(N, K), t.reshape(N, K)) or int(esc.sum()) != tb.numel():
        raise RuntimeError("c11m1: decode mismatch")
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(N, device=w.device)
    if not torch.equal(dec_flat.reshape(N, K)[inv], bits0):
        raise RuntimeError("c11m1: permutation")
    permt = perm.to(torch.int32).contiguous() if balance else torch.zeros(0, dtype=torch.int32, device=w.device)
    return {"L": L, "O": O, "S": S, "tab": _c11m1_u32(tab).contiguous(), "pmax": pmax, "perm": permt,
            "base4": bn * 0x01010101, "nth": nth, "nesc": int(esc.sum()),
            "bytes": L.numel() + O.numel() * 4 + S.numel() * 4 + tab.numel() * 4 + N * 4}


def c11m1_run(lib, pk, x, n):
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    lib.c11m1(pk["L"], pk["O"], pk["S"], x, pk["tab"], pk["pmax"], pk["perm"], out, pk["base4"], pk["nth"])
    return out


# josemiguel (att_code11): static routes; prepare() packs (lossless proof inside c11m1_pack), then gates each route on
# correctness only (random and outlier-scaled rows against an FP64 reference, one-hot probe rows exact, two runs bitwise
# equal). Nothing is timed. A route that fails falls back to the file above unchanged.
_C11M1_ROUTES = {('qkv_gate', 1), ('pooler', 1)}
_C11M1_NTH = 512
_C11M1_EXT = "muse_c11m1_re1"
_C11M1_LIB = []
_prepare_c11m1_base = prepare
_kernel_c11m1_base = kernel_fn


def _c11m1_build_bg():
    try:
        if not _C11M1_LIB:
            _C11M1_LIB.append(c11m1_build(_C11M1_EXT))
    except Exception as exc:  # noqa: BLE001 - a failed build drops the c11m1 routes
        print("c11m1 build failed:", str(exc)[-1500:], flush=True)


def _c11m1_selftest(pk, w, n, seed=9157):
    g = torch.Generator(device=w.device)
    g.manual_seed(seed)
    k = w.shape[1]
    for trial in range(3):
        x = torch.randn(1, k, device=w.device, generator=g)
        if trial == 1:
            x = x * 64
        if trial == 2:
            idx = torch.randperm(k, device=w.device, generator=g)[: k // 100]
            x[:, idx] *= 30
        x = x.to(torch.bfloat16)
        y1 = c11m1_run(_C11M1_LIB[0], pk, x, n)
        y2 = c11m1_run(_C11M1_LIB[0], pk, x, n)
        ref = x.double() @ w[:n].double().T
        rel = ((y1.double() - ref).norm() / ref.norm()).item()
        if not (rel < 5e-3 and torch.equal(y1, y2) and bool(torch.isfinite(y1).all())):
            print(f"c11m1 selftest: rel {rel:.2e} same {torch.equal(y1, y2)} -> off", flush=True)
            return False
    for col in (0, 77, k - 1):
        xp = torch.zeros(1, k, device=w.device, dtype=torch.bfloat16)
        xp[0, col] = -16.0
        if not torch.equal(c11m1_run(_C11M1_LIB[0], pk, xp, n), (-16.0 * w[:n, col].double()).to(torch.bfloat16).view(1, -1)):
            print("c11m1 selftest: probe column mismatch -> off", flush=True)
            return False
    return True


def prepare(weights):
    import threading
    th = threading.Thread(target=_c11m1_build_bg)
    th.start()
    state = _prepare_c11m1_base(weights)
    th.join()
    plans = {}
    for (layer, m) in _C11M1_ROUTES:
        w = weights[layer]
        if not _C11M1_LIB or w.dtype != torch.bfloat16 or not w.is_cuda:
            continue
        try:
            with torch.cuda.device(w.device):
                pk = c11m1_pack(w.contiguous(), _C11M1_NTH, balance=False)
                ok = _c11m1_selftest(pk, w, w.shape[0])
                torch.cuda.synchronize()
            if ok:
                plans[f"{layer}:{m}"] = {key: pk[key] for key in ("L", "O", "S", "tab", "pmax", "perm", "base4", "nth")}
                plans[f"{layer}:{m}"]["rows"] = int(w.shape[0])
                plans[f"{layer}:{m}"]["k"] = int(w.shape[1])
        except Exception as exc:  # noqa: BLE001
            print(f"c11m1 {layer} m={m}: {type(exc).__name__}: {str(exc)[:300]} -> off", flush=True)
    state["c11m1"] = plans
    torch.cuda.empty_cache()
    print("c11m1 routes:", sorted(plans), flush=True)
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    p = state.get("c11m1", {}).get(f"{cfg['layer']}:{x.shape[0]}") if isinstance(state, dict) else None
    if (p is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == 1 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and cfg["n"] == p["rows"] and x.shape[1] == p["k"] and x.device == p["L"].device):
        with torch.cuda.device(x.device):
            return c11m1_run(_C11M1_LIB[0], p, x, cfg["n"])
    return _kernel_c11m1_base(data, state)


# ---------------------------------------------------------------------------------------------------------------
# att_re2 (josemiguel, 2026-10-31): "rs32" routes = the RS128 kernel above (chenwainuo/okc, Apache-2.0, see the bigm header)
# instantiated at NT = m for m = 16 / 32 (chenwainuo's variants t32s6hzw / t16s5hzw: ST 6 / 5 ring, L2 hints (h: evict_first
# W, evict_last x), self-zeroed output (z), EARLY issue (e) and the per-(warp, lane) escape cursor (w); h32s5hze2 = the
# HALF 64-row 2-CTA/SM twin for o). 128 (or 64) W rows x all m tokens per CTA, K split over KS CTAs on a one-wave grid,
# fp32 accumulation, partials summed by cp.reduce.async.bulk.tensor bf16 add into the output (allowed 2026-10-31).
# Carried state (allowed 2026-10-31, as for the m = 128 routes): per plan an int32 "carry" tensor of 8 * NB words (two
# counters per row block: release/acquire zero handshake and the arrival ticket); the last arriver resets both to zero,
# so the region is all-zero between calls. Exactness is proved in prepare (one-hot x8 rows bit-exact over every K column,
# random and outlier rows within the KS tolerance); a failed proof drops the route (the shape then runs as in re1).
_RS32_SPECS = {"t32s6hzw": (32, 6, 1, 0, 0, 0, 9437187), "t16s5hzw": (16, 5, 1, 0, 0, 0, 9437187),
               "h32s5hze2": (32, 5, 1, 0, 0, 0, 1075), "t32s5hzw": (32, 5, 1, 0, 0, 0, 9437187),
               "t32s6hzwE": (32, 6, 1, 0, 0, 0, 9437219), "t32s6hze": (32, 6, 1, 0, 0, 0, 35),
               "t32s5hzwE": (32, 5, 1, 0, 0, 0, 9437219)}
_RS32_ROUTES = {('qkv_gate', 32): ('t32s5hzwE', 7)}   # (layer, m) -> (variant, KS); static
_RS32_TOL = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3, 8: 8e-3}   # chenwainuo RQTOL (judge 1e-2, rows 5x)
_RS32_MOD = _RQ["_rqmod2"]   # the second extension (own thread), as in chenwainuo's prepare
_RS32_ERR = []
_prepare_rs32_base = prepare
_kernel_rs32_base = kernel_fn


def _rs32_build():
    if not _RS32_ROUTES:
        return
    try:
        names = sorted(set(v for v, _ in _RS32_ROUTES.values()))
        _RQ["_rqext"]([(nm,) + _RS32_SPECS[nm] for nm in names], slot=_RS32_MOD)
    except Exception as exc:  # noqa: BLE001
        _RS32_ERR.append(str(exc)[-600:])
        print("rs32 build failed:", str(exc)[-600:], flush=True)


def prepare(weights):
    import threading
    t0 = time.monotonic()
    th = threading.Thread(target=_rs32_build)   # compiles while the base prepares
    th.start()
    state = _prepare_rs32_base(weights)
    th.join()
    names = sorted(set(v for v, _ in _RS32_ROUTES.values()))
    plans, packs = {}, {}
    for (layer, m), (vname, KS) in sorted(_RS32_ROUTES.items()):
        w = weights[layer]
        try:
            if _RS32_MOD[0] is None or w.dtype != torch.bfloat16 or not w.is_cuda or torch.cuda.get_device_capability(w.device) != (9, 0):
                raise RuntimeError("extension or device unavailable")
            with torch.cuda.device(w.device):
                n, K = w.shape
                dev = w.device
                if layer not in packs:
                    pk = _RQ["_rqpack"](w)
                    if pk is None or not torch.equal(_RQ["_rqunpack"](*pk, n, K), w.view(torch.int16).int() & 0xffff):
                        raise RuntimeError("pack not exact")
                    packs[layer] = pk
                lay, tab, esc6 = packs[layer]
                esc = _RQ["_rqesc"](esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                spec = _RS32_SPECS[vname]
                esc2 = torch.empty(0, dtype=torch.int32, device=dev)
                if spec[6] & 1048576:  # cursor variants read per-(warp, lane) escape sub-lists
                    esc2, mx2 = _RQ["_rqesc2"](esc6, lay.shape[0], lay.shape[1], KS, dev)
                    if esc2 is None:
                        raise RuntimeError("escape cursor overflow %d" % mx2)
                plan = {"i": names.index(vname), "lay": lay, "tab": int(tab), "esc": esc, "esc2": esc2, "KS": KS,
                        "carry": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev),
                        "e": torch.empty(0, dtype=torch.int64, device=dev), "sink": torch.zeros(4, dtype=torch.int32, device=dev),
                        "n": int(n), "K": int(K), "m": int(m)}
                if spec[6] & 1024:  # H2 (2 CTAs per SM) twin: only where the geometry really fits 2 CTAs/SM
                    e0 = plan["e"]
                    occ = _RS32_MOD[0].rqrun(plan["i"], e0, e0, e0, e0, e0, e0, 0, 0, 0, e0, e0, 4)
                    if occ < 2:
                        raise RuntimeError("occupancy %d < 2" % occ)
                gen = torch.Generator(device=dev).manual_seed(12829 + m)
                ok, msg = _RQ["_rqval"](lambda xx, oo: _rs32_call(plan, xx, oo), w, m, n, gen, _RS32_TOL[KS])
                torch.cuda.synchronize(dev)
                if int(plan["carry"].abs().sum().item()) != 0:
                    ok, msg = False, "counters not reset"
                if not ok:
                    raise RuntimeError(msg)
                plans[f"{layer}:{m}"] = plan
        except Exception as exc:  # noqa: BLE001
            print(f"rs32 {layer} m={m}: {type(exc).__name__}: {str(exc)[:300]} -> off", flush=True)
    state["rs32"] = plans
    del packs
    torch.cuda.empty_cache()
    print("att_re2 rs32 routes:", sorted(plans), "off:", sorted(f"{a}:{b}" for a, b in _RS32_ROUTES if f"{a}:{b}" not in plans),
          "layer_s", round(time.monotonic() - t0, 1), flush=True)
    return state


def _rs32_call(p, x, out):
    return _RS32_MOD[0].rqrun(p["i"], p["lay"], x, out, p["esc"], p["esc2"], p["carry"], p["KS"], p["tab"], 0, p["e"], p["sink"], 0)


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    p = state.get("rs32", {}).get(f"{cfg['layer']}:{x.shape[0]}") if isinstance(state, dict) else None
    if (p is not None and _RS32_MOD[0] is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and cfg["m"] == x.shape[0] == p["m"] and cfg["n"] == p["n"] and x.shape[1] == cfg["k"] == p["K"]
            and x.device == p["lay"].device):
        out = torch.empty((x.shape[0], p["n"]), device=x.device, dtype=torch.bfloat16)
        with torch.cuda.device(x.device):
            rc = _rs32_call(p, x, out)
        if rc:
            raise RuntimeError("rs32 launch failed: %d" % rc)
        return out
    return _kernel_rs32_base(data, state)
