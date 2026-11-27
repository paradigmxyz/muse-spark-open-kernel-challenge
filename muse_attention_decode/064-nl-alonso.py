# okc: problem=muse_attention_decode
# checkpoint 211
# ---- NOTICE (Apache-2.0, upstream) ----
# Portions of this file (the CUDA source PUB_CUDA_SRC / PUB_CPP_SRC and the launch plan of the full-attention routes, the
# pub_ / PUB_ identifiers) are muse_attention_decode.py of https://github.com/vjeux/okc-2026 (commit
# f35a41ee1c13e316dabbf772830d47b23b453393, Copyright (c) 2026 vjeux, licensed under the Apache License, Version 2.0,
# http://www.apache.org/licenses/LICENSE-2.0) as carried, with Madhavan113's TMA bulk-reduction merge on the per-request
# kernels (Madhavan113/ParadigmKernelChallenge c0f3460 / dab77b3 / 012d92b), by kernels/muse_attention_decode.py of
# https://github.com/keell0renz/muse-open-kernel-challenge at commit 890809cee421500b00126d084e81b338ef9181ab (the file md5
# 86058fd8f70886b96e9280e6f9129d21), Copyright 2026 team keell0renz (Bohdan Agarkov), licensed under the Apache License,
# Version 2.0. The licensed source text is reproduced without modification except the pub_ / PUB_ prefix on its Python
# identifiers, its build call, and this file's own warm-up and per-row sliding-route set beside it; its build flags are the
# upstream's (-O3, sm_90a, --expt-relaxed-constexpr: no fast-math, no approximation define). MODIFICATIONS to the upstream
# pieces as used here: (1) the per-request full-attention kernels' merge is that file's TMA bulk-reduction merge in place of
# vjeux f35a41e's atomic merge; (2) this file's own edits to the licensed CUDA text: the one-tile per-request prologue loads its
# first tiles' page indices by __ldg into registers in place of the cp.async staging and its barrier, and the finishing sigmoid
# is one tanh.approx MUFU (sigm); no other upstream route is used (the ZhimaoL kernels of that file are not in this file); every
# other route of this file is its own. The upstream file's attribution follows verbatim:
# This file is kernels/muse_attention_decode.py of https://github.com/keell0renz/muse-open-kernel-challenge at commit
# 890809cee421500b00126d084e81b338ef9181ab (the file written at commit 34352903efb5f394b6fb2fb0ba7848afc39162f0;
# md5 86058fd8f70886b96e9280e6f9129d21), Copyright 2026 team keell0renz (Bohdan Agarkov), licensed under the Apache
# License, Version 2.0 (the repository's LICENSE; http://www.apache.org/licenses/LICENSE-2.0). Submitted by nl-alonso
# under the Apache License 2.0 with the upstream file's own attribution lines kept in place below and the repository's
# NOTICE file reproduced here; the code is unchanged.
# ---- repository NOTICE, verbatim ----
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
# ---- END NOTICE ----
import math
import os
import tempfile
import time
from typing import TypedDict
import torch
import triton
import triton.language as tl
try:
    from triton.language.extra import libdevice
except ImportError:  
    from triton.language.extra.cuda import libdevice
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
from torch.utils.cpp_extension import load_inline  
import threading  
_BUILD_THREADS = {}
_BUILD_RESULTS = {}
def _build_async(key, fn):
    def run():
        try:
            _BUILD_RESULTS[key] = fn()
        except BaseException as exc:  
            _BUILD_RESULTS[key] = exc
    th = threading.Thread(target=run, name=f"okc-build-{key}", daemon=True)
    th.start()
    _BUILD_THREADS[key] = th


def _build_join(key):
    _BUILD_THREADS[key].join()
    res = _BUILD_RESULTS[key]
    if isinstance(res, BaseException):
        raise res
    return res


class Config(TypedDict):
    batch: int            
    q_len: int            
    num_q_heads: int      
    num_kv_heads: int     
    head_dim: int         
    page_size: int        
    window: int           
    rope_theta: float     
    qk_scale_factor: float
    sm_scale: float       
    kv_scale: float       


class Inputs(TypedDict):
    qkv: torch.Tensor          
                               
    positions: torch.Tensor    
    cache_loc: torch.Tensor    
    cache_seqlens: torch.Tensor  
    cu_seqlens_q: torch.Tensor   
    scheduler_metadata: torch.Tensor | None  
    k_cache: torch.Tensor     
    v_cache: torch.Tensor     
    k_scale: torch.Tensor     
    v_scale: torch.Tensor     
    page_table: torch.Tensor  
    seq_lens: torch.Tensor    
    config: Config


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
_NORMS = {}
_ROPE = {}
_INV_FREQ = {}
_COUNTERS = {}
_CUDA_COUNTERS = {}
_CF_TICKETS = {}
ROPE_POSITIONS = 1 << 21
MAX_COUNTERS = 1 << 14
C_SKEYS = 128        
C_STAGES = 3         
C_GROUP = 16         
C_MAXG = 32          
C_MAXB = 256         
CUDA_L8_SLIDING = True   
                          
CUDA_L8_SLIDING_MAX_B = 32  
CUDA_L8_FULL = False      
CUDA_L1_FULL_CF = True    
CUDA_L1_CF_MAX_B = 8     
CF_TICKETS = 1 << 16      
CF_B1_MODE = 1            
def _recf(length: int) -> int:
    return 2 * 8 * (1 if length == 1 else 8) * 66
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

namespace {

constexpr int NT = 256;
constexpr int SKEYS = 128;
constexpr int ROWB = 128;                      
constexpr int POOL_BYTES = SKEYS * ROWB;       
constexpr int STAGE_BYTES = 2 * POOL_BYTES;    
constexpr int GROUP1 = 32;                     
constexpr int GROUP8 = 16;                     
constexpr int MAXG = 32;
constexpr int MAXB = 256;
constexpr int NTS = 6;                         
constexpr int TLA = 3;                         
__device__ __forceinline__ int ldg_pred_s32(const int* ptr, int pred) {
  int v = 0;
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p ld.global.nc.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(ptr), "r"(pred));
  return v;
}

struct Params {
  const uint16_t* __restrict__ qkv;
  const int* __restrict__ seq_lens;
  const int64_t* __restrict__ cache_loc;
  const int* __restrict__ table;
  uint8_t* __restrict__ kc;
  uint8_t* __restrict__ vc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  const float* __restrict__ inv_freq;
  uint16_t* __restrict__ out;
  float* __restrict__ rec;
  float* __restrict__ grec;
  int* __restrict__ cnt;
  int B, L, G, Hq, Hkv, npairs, qkv_stride, table_stride, row_bytes, page_shift, window, rope, cs, group;
  float scale_base, eps;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p)); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cp_async_wait_dyn(int n) {
  switch (n) {
    case 0: cp_async_wait<0>(); break;
    case 1: cp_async_wait<1>(); break;
    case 2: cp_async_wait<2>(); break;
    case 3: cp_async_wait<3>(); break;
    default: cp_async_wait<4>(); break;
  }
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t movm_t(uint32_t a) {   
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(d) : "r"(a), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  unsigned short s = (unsigned short)v; uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo, float hi) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo)); return (uint32_t)d;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void mma_e4m3_r8(float& c0, float& c1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
               : "+f"(c0), "+f"(c1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void mma_e4m3_r8z(float& d0, float& d1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ uint32_t prmt_ab(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  return prmt_ab(pack_e4m3x2(a, b), pack_e4m3x2(c, d), 0x5410u);
}
__device__ __forceinline__ uint32_t f16x2_to_e4m3x2(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(d) : "r"(h)); return (uint32_t)d;
}
__device__ __forceinline__ uint32_t sub_f16x2(uint32_t a, uint32_t b) {
  uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void split_e4m3x4(float a, float b, float c, float d, uint32_t& hi, uint32_t& lo) {
  const uint32_t h01 = pack_f16x2(a, b), h23 = pack_f16x2(c, d);
  const uint32_t e01 = f16x2_to_e4m3x2(h01), e23 = f16x2_to_e4m3x2(h23);
  const uint32_t r01 = sub_f16x2(h01, e4m3x2_to_f16x2(e01)), r23 = sub_f16x2(h23, e4m3x2_to_f16x2(e23));
  hi = prmt_ab(e01, e23, 0x5410u);
  lo = prmt_ab(f16x2_to_e4m3x2(r01), f16x2_to_e4m3x2(r23), 0x5410u);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acq() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr, int rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(saddr), "r"(rank)); return d;
}
__device__ __forceinline__ float ld_dsm_f32(uint32_t a) {
  float v; asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ void st_dsm_f32(uint32_t a, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void st_dsm_f32x4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_dsm_f32x4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\nLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity_u(uint32_t a, uint32_t parity) {   
  asm volatile("{\n.reg .pred p;\nA4W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra A4W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc_w(uint32_t a) {   
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void st_async_f32x4(uint32_t a, float4 v, uint32_t mbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_f32x2(uint32_t a, float x, float y, uint32_t mbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"
               :: "r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ unsigned atom_inc_acqrel(unsigned* p, unsigned wrap) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.inc.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(wrap) : "memory");
  return old;
}
__device__ __forceinline__ void mma_e4m3_z(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));
}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __noinline__ void rms_rope8(float* x, int d8, bool rope, int pos, float4 invf, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
  if (rope) {
    const float fpos = (float)pos;
    const float fr[4] = {invf.x, invf.y, invf.z, invf.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float ang = fpos * fr[i];
      float sn, cs;
      sincosf(ang, &sn, &cs);
      const float x0 = x[2 * i], x1 = x[2 * i + 1];
      x[2 * i] = x0 * cs - x1 * sn;
      x[2 * i + 1] = x0 * sn + x1 * cs;
    }
  }
}
__device__ __forceinline__ void rms8(float* x, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
}
__device__ __forceinline__ void rope_angles(int pos, float4 invf, float* sn, float* cn) {
  const float fpos = (float)pos;
  const float fr[4] = {invf.x, invf.y, invf.z, invf.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) sincosf(fpos * fr[i], &sn[i], &cn[i]);
}
__device__ __forceinline__ void rope8(float* x, const float* sn, const float* cn) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x0 = x[2 * i], x1 = x[2 * i + 1];
    x[2 * i] = x0 * cn[i] - x1 * sn[i];
    x[2 * i + 1] = x0 * sn[i] + x1 * cn[i];
  }
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float* x) {
  uint2 r;
  r.x = pack_e4m3x2(x[0], x[1]) | (pack_e4m3x2(x[2], x[3]) << 16);
  r.y = pack_e4m3x2(x[4], x[5]) | (pack_e4m3x2(x[6], x[7]) << 16);
  return r;
}
template <int RT>
__device__ __forceinline__ void merge_records(const Params& p, const float* __restrict__ src, size_t rstride, int n,
                                              float* __restrict__ dst, int b, int pair, float vscale) {
  constexpr int ROWS = RT / 2, LP = ROWS / 8;
  const int tid = threadIdx.x;
  for (int qd = tid; qd < RT * 16; qd += NT) {
    const int r = qd >> 4, c = qd & 15;
    float M = -1e30f;
#pragma unroll 4
    for (int k = 0; k < n; ++k) M = fmaxf(M, __ldcg(src + (size_t)k * rstride + RT * 64 + r));
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll 4
    for (int k = 0; k < n; ++k) {
      const float* rk = src + (size_t)k * rstride;
      const float f = ex2(__ldcg(rk + RT * 64 + r) - M);
      const float4 o = __ldcg(reinterpret_cast<const float4*>(rk + r * 64 + c * 4));
      acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
      l += __ldcg(rk + RT * 65 + r) * f;
    }
    if (dst != nullptr) {
      *reinterpret_cast<float4*>(dst + r * 64 + c * 4) = acc;
      if (c == 0) { dst[RT * 64 + r] = M; dst[RT * 65 + r] = l; }
    } else {
      const float inv = vscale / l;
      float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
      const int hh = r / ROWS, rr = r % ROWS, hq = rr / LP, j = rr % LP;
      if (j >= p.L) continue;   
      const int qh = pair * 16 + hh * 8 + hq;
      const size_t tok = (size_t)b * p.L + j;
      const uint16_t* gate = p.qkv + tok * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh) * 64 + c * 4;
      const uint2 graw = *reinterpret_cast<const uint2*>(gate);
      float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                     __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * (1.0f / (1.0f + expf(-gt[i])));
      uint2 ov;
      ov.x = f32x2_to_bf16x2(v[0], v[1]);
      ov.y = f32x2_to_bf16x2(v[2], v[3]);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)(p.Hq * 64) + (size_t)qh * 64 + c * 4) = ov;
    }
  }
}
template <int LMAX, int STAGES>
__device__ __forceinline__ void attend_range(const Params& p, uint8_t* smem, int b, int klo, int khi, int pair,
                                             float* __restrict__ rec, float kscale, float vscale) {
  constexpr int ROWS = 8 * LMAX;      
  constexpr int RT = 2 * ROWS;        
  constexpr int NSUB = (LMAX == 1) ? 2 : 8;
  uint8_t* stages = smem;
  uint8_t* q8 = smem + STAGES * STAGE_BYTES;              
  uint8_t* stashK = q8 + RT * 64;                         
  uint8_t* stashV = stashK + LMAX * 128;                  
  int* tring = reinterpret_cast<int*>(stashV + LMAX * 128) + (MAXB + 1);   
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int L = p.L, window = p.window;
  const float scale2 = p.scale_base * kscale;
  const int ps = p.page_shift;
  const int pmask = (1 << ps) - 1;
  const int h = warp >> 2;                        
  const int kb = (LMAX == 1) ? (warp & 3) : 0;    
  const int mt = (LMAX == 1) ? 0 : (warp & 3);    
  const int g = lane >> 2, t4 = lane & 3;
  const int d8 = (tid & 7) * 8;
  const float4 invf = *reinterpret_cast<const float4*>(p.inv_freq + (d8 >> 1));
  const int seq = p.seq_lens[b];
  const int kcached = min(khi, seq);                
  const int nst = (khi - klo + SKEYS - 1) / SKEYS;
  const int* tab = p.table + (size_t)b * p.table_stride;
  __syncthreads();
  auto issue_table = [&](int s) {
    if (s < nst) {
      const int t0 = klo + s * SKEYS;
      const int e0 = t0 >> ps;
      const int tl = min(t0 + SKEYS, kcached) - 1;      
      const int nent = (tl >= t0) ? ((tl >> ps) - e0 + 1) : 0;
      if (tid < nent) cp_async_4(smem_u32(tring + (s % NTS) * SKEYS + tid), tab + e0 + tid);
    }
  };
  auto issue = [&](int s) {
    if (s < nst) {
      uint8_t* kst = stages + (s % STAGES) * STAGE_BYTES;
      const int t0 = klo + s * SKEYS;
      const int e0 = t0 >> ps;
      const int* ts = tring + (s % NTS) * SKEYS;
      const int ch = tid & 7;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kk = (tid >> 3) + 32 * u;
        const int t = t0 + kk;
        const bool valid = t < kcached;
        int64_t rowi = 0;
        if (valid) rowi = (ps == 0) ? (int64_t)ts[kk] : (((int64_t)ts[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
        const uint32_t dst = smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4));
        cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
        cp_async_16(dst + POOL_BYTES, p.vc + goff, valid ? 16 : 0);
      }
      issue_table(s + TLA);
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < TLA; ++s) issue_table(s);
  cp_async_commit();
  const int r_q = tid >> 3;                         
  uint4 qraw = make_uint4(0u, 0u, 0u, 0u);
  bool q_ok = false;
  if (r_q < RT) {
    const int hh = r_q / ROWS, rr = r_q % ROWS, hq = rr / LMAX, j = rr % LMAX;
    if (j < L) {
      q_ok = true;
      qraw = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride
                                             + (size_t)(pair * 16 + hh * 8 + hq) * 64 + d8);
    }
  }
  const bool kv_own = (r_q < 2 * L) && (seq + (r_q % L) >= klo) && (seq + (r_q % L) < khi);
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t kv_loc = 0;
  if (kv_own) {
    const int hk = r_q / L, j = r_q % L;
    const uint16_t* row = p.qkv + ((size_t)b * L + j) * p.qkv_stride;
    kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hk) * 64 + d8);
    vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hk) * 64 + d8);
    kv_loc = p.cache_loc[(size_t)b * L + j];
  }
  if (tid < 16 * L) {   
    const int j = tid >> 4, line = tid & 15;
    prefetch_l2(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + pair * 16) * 64 + line * 64);
  }
  cp_async_wait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);
  if (q_ok) {
    const int hh = r_q / ROWS, rr = r_q % ROWS, hq = rr / LMAX, j = rr % LMAX;
    (void)hh; (void)hq;
    float x[8];
    bf16x8_to_f32(qraw, x);
    rms_rope8(x, d8, p.rope != 0, seq + j, invf, p.eps);
    *reinterpret_cast<uint2*>(q8 + r_q * 64 + d8) = pack_e4m3x8(x);
  } else if (r_q < RT) {
    *reinterpret_cast<uint2*>(q8 + r_q * 64 + d8) = make_uint2(0u, 0u);
  }
  for (int r = r_q + NT / 8; r < RT; r += NT / 8) {   
    const int hh = r / ROWS, rr = r % ROWS, hq = rr / LMAX, j = rr % LMAX;
    uint2 packed = make_uint2(0u, 0u);
    if (j < L) {
      const uint16_t* src = p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(pair * 16 + hh * 8 + hq) * 64 + d8;
      float x[8];
      bf16x8_to_f32(*reinterpret_cast<const uint4*>(src), x);
      rms_rope8(x, d8, p.rope != 0, seq + j, invf, p.eps);
      packed = pack_e4m3x8(x);
    }
    *reinterpret_cast<uint2*>(q8 + r * 64 + d8) = packed;
  }
  if (kv_own) {
    const int hk = r_q / L, j = r_q % L;
    const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)pair * 128 + hk * 64 + d8;
    float x[8];
    bf16x8_to_f32(kraw, x);
    rms_rope8(x, d8, p.rope != 0, seq + j, invf, p.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = x[i] / kscale;
    const uint2 kq = pack_e4m3x8(x);
    *reinterpret_cast<uint2*>(p.kc + goff) = kq;
    *reinterpret_cast<uint2*>(stashK + j * 128 + hk * 64 + d8) = kq;
    bf16x8_to_f32(vraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = x[i] / vscale;
    const uint2 vq = pack_e4m3x8(x);
    *reinterpret_cast<uint2*>(p.vc + goff) = vq;
    *reinterpret_cast<uint2*>(stashV + j * 128 + hk * 64 + d8) = vq;
  }
  __syncthreads();
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* qr = q8 + (h * ROWS + mt * 16 + g) * 64 + ks * 32 + t4 * 4;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(qr);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(qr + 16);
    if constexpr (LMAX == 1) {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    } else {
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64 + 16);
    }
  }
  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { O[i][0] = 0.f; O[i][1] = 0.f; O[i][2] = 0.f; O[i][3] = 0.f; }
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  const int pos_hi = seq + g;
  const int pos_lo = window ? pos_hi - window + 1 : 0;
  const bool row_ok = (LMAX == 1) || (g < L);
  for (int s = 0; s < nst; ++s) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    issue(s + STAGES - 1);
    const int t0 = klo + s * SKEYS;
    uint8_t* kst = stages + (s % STAGES) * STAGE_BYTES;
    uint8_t* vst = kst + POOL_BYTES;
    const int nlo = max(t0, seq), nhi = min(t0 + SKEYS, khi);
    if (nhi > nlo) {   
      if (tid < (nhi - nlo) * 16) {
        const int kk = tid >> 4, piece = tid & 15, ch = piece & 7;
        const int tkey = nlo + kk, j = tkey - seq, kkst = tkey - t0;
        const uint8_t* src = (piece & 8 ? stashV : stashK) + j * 128 + ch * 16;
        uint8_t* dst = (piece & 8 ? vst : kst) + kkst * ROWB + ((ch ^ (kkst & 7)) << 4);
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
      __syncthreads();
    }
#pragma unroll
    for (int sub = 0; sub < NSUB; ++sub) {
      const int ks0 = kb * 32 + sub * 16;
      float S[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
        const int kk = ks0 + nt * 8 + (lane & 7);
        const int ch = 4 * h + (lane >> 3);
        uint32_t k0, k1, k2, k3;
        ldsm_x4(k0, k1, k2, k3, smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4)));
        mma_e4m3(S[nt], qa[0], k0, k1);
        mma_e4m3(S[nt], qa[1], k2, k3);
      }
      float sv[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = t0 + ks0 + nt * 8 + 2 * t4 + e;
          bool ok = key < khi;
          if constexpr (LMAX > 1) ok = ok && row_ok && key <= pos_hi && key >= pos_lo;
          sv[0][nt * 2 + e] = ok ? S[nt][e] * scale2 : -INFINITY;
          sv[1][nt * 2 + e] = ok ? S[nt][2 + e] * scale2 : -INFINITY;
        }
      }
      float pr[2][4];
      float alpha[2];
#pragma unroll
      for (int q = 0; q < (LMAX == 1 ? 1 : 2); ++q) {
        float mx = fmaxf(fmaxf(sv[q][0], sv[q][1]), fmaxf(sv[q][2], sv[q][3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r[q], mx);
        alpha[q] = ex2(m_r[q] - m_new);
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[q][i] = ex2(sv[q][i] - m_new);
        l_r[q] = l_r[q] * alpha[q] + (pr[q][0] + pr[q][1]) + (pr[q][2] + pr[q][3]);
        m_r[q] = m_new;
      }
      uint32_t pa[4];
      pa[0] = pack_f16x2(pr[0][0], pr[0][1]);
      pa[2] = pack_f16x2(pr[0][2], pr[0][3]);
      if constexpr (LMAX == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; }
        pa[1] = 0u; pa[3] = 0u;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; O[i][2] *= alpha[1]; O[i][3] *= alpha[1]; }
        pa[1] = pack_f16x2(pr[1][0], pr[1][1]);
        pa[3] = pack_f16x2(pr[1][2], pr[1][3]);
      }
#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + rr + 8 * (mi & 1);
        const int ch = 4 * h + cp * 2 + (mi >> 1);
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(vst + kk * ROWB + ((ch ^ (kk & 7)) << 4)));
        const int c = cp * 2;
        mma_f16(O[2 * c], pa, e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
        mma_f16(O[2 * c + 1], pa, e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
        mma_f16(O[2 * c + 2], pa, e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
        mma_f16(O[2 * c + 3], pa, e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  if constexpr (LMAX == 1) {
    constexpr int SCR = 72;
    float* scratch = reinterpret_cast<float*>(stages);   
    {
      float lsum = l_r[0];
      lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
      lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
      float* wr = scratch + (warp * 8 + g) * SCR;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(wr + c * 16 + t4 * 4) = make_float4(O[2 * c][0], O[2 * c + 1][0], O[2 * c][1], O[2 * c + 1][1]);
      if (t4 == 0) { wr[64] = m_r[0]; wr[65] = lsum; }
    }
    __syncthreads();
    if ((warp & 3) == 0) {   
      const int r = lane >> 2, cc = lane & 3;
      float mw[4], M = -1e30f;
#pragma unroll
      for (int w = 0; w < 4; ++w) { mw[w] = scratch[((h * 4 + w) * 8 + r) * SCR + 64]; M = fmaxf(M, mw[w]); }
      float l = 0.f, o[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = scratch + ((h * 4 + w) * 8 + r) * SCR;
        l += wr[65] * f;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] += wr[cc * 16 + i] * f;
      }
      const int rr = h * ROWS + r;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        *reinterpret_cast<float4*>(rec + rr * 64 + cc * 16 + i * 4) = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
      if (cc == 0) { rec[RT * 64 + rr] = M; rec[RT * 65 + rr] = l; }
    }
  } else {
    float ls[2] = {l_r[0], l_r[1]};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 1);
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 2);
    }
    const int rr0 = h * ROWS + mt * 16 + g, rr1 = rr0 + 8;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float4*>(rec + rr0 * 64 + c * 16 + t4 * 4) = make_float4(O[2 * c][0], O[2 * c + 1][0], O[2 * c][1], O[2 * c + 1][1]);
      *reinterpret_cast<float4*>(rec + rr1 * 64 + c * 16 + t4 * 4) = make_float4(O[2 * c][2], O[2 * c + 1][2], O[2 * c][3], O[2 * c + 1][3]);
    }
    if (t4 == 0) {
      rec[RT * 64 + rr0] = m_r[0]; rec[RT * 65 + rr0] = ls[0];
      rec[RT * 64 + rr1] = m_r[1]; rec[RT * 65 + rr1] = ls[1];
    }
  }
}
template <int LMAX, int STAGES>
__global__ void __launch_bounds__(NT, 2) attn_kernel(const Params p) {
  static_assert(LMAX == 1 || LMAX == 8, "LMAX in {1, 8}");
  constexpr int ROWS = 8 * LMAX;
  constexpr int RT = 2 * ROWS;
  constexpr int RECF = RT * 66;
  extern __shared__ __align__(128) uint8_t smem[];
  int* Ps = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + RT * 64 + 2 * LMAX * 128);  
  __shared__ int s_wsum[8];
  __shared__ int s_flag;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int L = p.L, window = p.window, B = p.B;
  const int ci = blockIdx.x, pair = blockIdx.y, npairs = p.npairs;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const int GROUP = p.group;
  int base = 0;
  for (int c0 = 0; c0 < B; c0 += NT) {
    const int b = c0 + tid;
    int len = 0;
    if (b < B) {
      const int nb = p.seq_lens[b] + L;
      const int lo = window ? max(0, nb - L - window + 1) : 0;
      len = nb - lo;
    }
    int x = len;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_wsum[warp] = x;
    __syncthreads();
    int woff = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { const int v = s_wsum[w]; tot += v; if (w < warp) woff += v; }
    if (b < B) Ps[b] = base + woff + x - len;
    base += tot;
    __syncthreads();
  }
  const int T = base;
  if (tid == 0) Ps[B] = T;
  __syncthreads();
  const int Gd = min(p.G, T);
  if (ci >= Gd) return;
  const int kbeg = (int)(((int64_t)ci * T) / Gd);
  const int kend = (int)(((int64_t)(ci + 1) * T) / Gd);
  int b;
  {
    int lo = 0, hi = B;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (Ps[mid] <= kbeg) lo = mid; else hi = mid; }
    b = lo;
  }
  for (; b < B && Ps[b] < kend; ++b) {
    const int seq = p.seq_lens[b];
    const int nb = seq + L;
    const int wlo = window ? max(0, nb - L - window + 1) : 0;
    const int Pb = Ps[b], Pb1 = Ps[b + 1];
    const int klo = max(kbeg, Pb) - Pb + wlo;        
    const int khi = min(kend, Pb1) - Pb + wlo;
    float* rec = p.rec + ((size_t)(ci + b) * npairs + pair) * RECF;
    attend_range<LMAX, STAGES>(p, smem, b, klo, khi, pair, rec, kscale, vscale);
    __threadfence();
    __syncthreads();
    const int i_lo = (int)(((int64_t)(Pb + 1) * Gd - 1) / T);
    const int i_hi = (int)(((int64_t)Pb1 * Gd - 1) / T);
    const int Gb = i_hi - i_lo + 1;
    const int rank = ci - i_lo;
    const int grp = rank / GROUP;
    const int ngroups = (Gb + GROUP - 1) / GROUP;
    const int gsize = min(GROUP, Gb - grp * GROUP);
    int* cnt_b = p.cnt + ((size_t)b * (MAXG + 1)) * npairs;
    if (tid == 0) s_flag = (atomicAdd(cnt_b + grp * npairs + pair, 1) == gsize - 1);
    __syncthreads();
    if (!s_flag) continue;
    __threadfence();
    const float* src = p.rec + ((size_t)(i_lo + grp * GROUP + b) * npairs + pair) * RECF;
    float* gdst = p.grec + ((size_t)b * MAXG + grp) * npairs * RECF + (size_t)pair * RECF;
    if (ngroups == 1) {
      merge_records<RT>(p, src, (size_t)npairs * RECF, gsize, nullptr, b, pair, vscale);
      if (tid == 0) cnt_b[grp * npairs + pair] = 0;
      continue;
    }
    merge_records<RT>(p, src, (size_t)npairs * RECF, gsize, gdst, b, pair, vscale);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      cnt_b[grp * npairs + pair] = 0;
      s_flag = (atomicAdd(cnt_b + MAXG * npairs + pair, 1) == ngroups - 1);
    }
    __syncthreads();
    if (!s_flag) continue;
    __threadfence();
    const float* gsrc = p.grec + ((size_t)b * MAXG) * npairs * RECF + (size_t)pair * RECF;
    merge_records<RT>(p, gsrc, (size_t)npairs * RECF, ngroups, nullptr, b, pair, vscale);
    if (tid == 0) cnt_b[MAXG * npairs + pair] = 0;
  }
}
template <int LMAX> constexpr int wrows() { return LMAX == 1 ? 256 : 288; }
constexpr int XS = 68;            
constexpr int SCR = 72;           
template <int LMAX> constexpr int mrows() { return LMAX == 1 ? 8 : 16; }          
template <int LMAX, int NMT> constexpr int rt_cta() { return NMT * mrows<LMAX>(); } 
template <int LMAX, int NMT> constexpr bool sep_inbox() { return rt_cta<LMAX, NMT>() <= 64; }
template <int LMAX, int NMT> constexpr bool half_rows() { return LMAX == 8 ? NMT <= 4 : NMT == 1; }   
template <int LMAX, int NMT> constexpr int wrows2() { return half_rows<LMAX, NMT>() ? (LMAX == 1 ? 256 : (NMT == 1 ? 288 : 576)) : wrows<LMAX>(); }
template <int LMAX, int NMT> constexpr int inbox_rows() { return rt_cta<LMAX, NMT>() < 16 ? 16 : ((LMAX == 8 && NMT == 1) ? 32 : rt_cta<LMAX, NMT>()); }   
template <int LMAX, int NMT> constexpr int rowb2() { return half_rows<LMAX, NMT>() ? 64 : ROWB; }
template <int LMAX, int NMT>
constexpr int64_t window_smem_bytes() {
  return (int64_t)2 * wrows2<LMAX, NMT>() * rowb2<LMAX, NMT>() + (16 * LMAX) * 64 + 2 * LMAX * 128
         + wrows2<LMAX, NMT>() * 4 + (sep_inbox<LMAX, NMT>() ? inbox_rows<LMAX, NMT>() * XS * 4 : 0);
}
constexpr int WIN_TICKET_BASE = 32768;   
constexpr int GM_SMEM_PAD = 116 * 1024;  
template <int LMAX, int OCC, int NMT, int NTW = NT, int GM = 0>
__global__ void __launch_bounds__(NTW, OCC) window_kernel(const Params p) {
  static_assert(LMAX == 1 || LMAX == 8, "LMAX in {1, 8}");
  static_assert(LMAX == 1 ? (NMT == 2 || NMT == 1) : (NMT == 1 || NMT == 2 || NMT == 4 || NMT == 8), "NMT");
  constexpr int ROWS = 8 * LMAX;                 
  constexpr int RT = 2 * ROWS;                   
  constexpr int LP = ROWS / 8;                   
  constexpr int MR = mrows<LMAX>();              
  constexpr int MSP = (LMAX == 1) ? (NMT == 1 ? 2 : 1) : 8 / NMT; 
  constexpr int RTC = rt_cta<LMAX, NMT>();       
  constexpr int LRTC = (RTC == 8) ? 3 : (RTC == 16) ? 4 : (RTC == 32) ? 5 : (RTC == 64) ? 6 : 7;
  constexpr int NWARP = NTW / 32;                
  static_assert(!GM || (LMAX == 8 && (NMT == 4 || NMT == 8)) || (LMAX == 1 && NMT == 2),
                "the global merge is built for the NMT-4 / NMT-8 q_len-8 kernels and the q_len-1 NMT-2 singleton form");
  constexpr int GCS = (NMT == 8 || LMAX == 1) ? 8 : 4;   
  constexpr int NIT = (RTC * 16) / NTW;          
  constexpr bool GPRE = GM && (NIT <= 4);        
  __shared__ int s_last;
  __shared__ __align__(8) uint64_t s_mbar;   
  __shared__ __align__(8) uint64_t s_sl[8];   
  constexpr bool A4ON = (GM != 0) && (LMAX == 1) && (NMT == 2);   
  constexpr int WPM = NWARP / NMT;               
  constexpr int LWPM = (WPM == 1) ? 0 : (WPM == 2) ? 1 : (WPM == 4) ? 2 : (WPM == 8) ? 3 : 4;
  static_assert(WPM * NMT == NWARP && WPM >= 1 && WPM <= 16, "warps per m-tile");
  constexpr int NP = (RTC >= 16) ? RTC / 16 : 1; 
  constexpr bool SEP = sep_inbox<LMAX, NMT>();   
  constexpr bool HALF = half_rows<LMAX, NMT>();  
  constexpr int RB = rowb2<LMAX, NMT>();         
  constexpr int WR = wrows2<LMAX, NMT>();
  auto swz = [](int kk, int ch) { return HALF ? (ch ^ ((kk >> 1) & 3)) : (ch ^ (kk & 7)); };
  constexpr bool FP8PV = (LMAX == 1) || (NMT == 1);   
  constexpr bool PSPLIT = false;                  
  constexpr bool PIPE = (OCC == 2);                   
  constexpr bool TPV = (LMAX == 1 && NMT == 2);                 
  constexpr int NDS = WR / 32;
  constexpr int NDW = (NDS + WPM - 1) / WPM;     
  constexpr int RPW = (LMAX == 1) ? 1 : 2;       
  static_assert(NWARP * MR * SCR * 4 <= 2 * WR * RB, "scratch fits sK + sV");
  static_assert(RTC * 16 <= 8 * NTW, "merge items");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sK = smem;                                   
  uint8_t* sV = smem + WR * RB;                         
  uint8_t* q8 = sV + WR * RB;                           
  uint8_t* stashK = q8 + RT * 64;                       
  uint8_t* stashV = stashK + LMAX * 128;                
  int* pid = reinterpret_cast<int*>(stashV + LMAX * 128);   
  float* inbox = SEP ? reinterpret_cast<float*>(pid + WR) : reinterpret_cast<float*>(sV);
  float* sxch = reinterpret_cast<float*>(sK);
  float* scratch = reinterpret_cast<float*>(sK);        
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cs = p.cs;
  const int lcs = (cs == 16) ? 4 : (cs == 8) ? 3 : 2;
  constexpr bool GENERIC = (NMT == 1);
  constexpr bool GEN16 = (LMAX == 1 && NMT == 1);   
  constexpr bool LM8 = (LMAX == 1 && NMT == 2 && OCC == 2) && false;   
  constexpr bool EWP2 = LM8 && false;                                 
  constexpr bool R16 = true;                                           
  constexpr int XSR = (GM && LMAX == 1 && R16) ? 34 : XS;                  
  const int rpc = GENERIC ? (RTC + cs - 1) / cs : RTC / cs;   
  const int lrpc = GENERIC ? ((rpc == 1) ? 0 : (rpc == 2) ? 1 : (rpc == 4) ? 2 : (rpc == 8) ? 3 : 4) : LRTC - lcs;
  const int nfin = GENERIC ? RTC / rpc : cs;     
  const int b = blockIdx.x / (cs * MSP);
  const int rem = blockIdx.x - b * cs * MSP;
  const int msp = rem / cs, r = rem - msp * cs;
  const int pair = blockIdx.y;
  if constexpr (SEP && !GM && GENERIC) {
    if (tid == 0) {
      mbar_init(smem_u32(&s_mbar), 1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar), GENERIC ? (uint32_t)((r < nfin) ? cs * rpc * 264 : 0) : (uint32_t)(RTC * 264));
    }
    cluster_arrive_relaxed();
  }
  const int mt0 = msp * NMT;               
  const int L = p.L, window = p.window;
  const int ps = p.page_shift;
  const int pmask = (1 << ps) - 1;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float scale2 = p.scale_base * kscale;
  const int mtl = warp >> LWPM;                   
  const int kb = warp & (WPM - 1);                
  const int gm = mt0 + mtl;                       
  const int h = (LMAX == 1) ? gm : (gm >> 2);     
  const int h_cta = (LMAX == 1) ? (HALF ? mt0 : 0) : (mt0 >> 2); 
  const int g = lane >> 2, t4 = lane & 3;
  const int d8 = (tid & 7) * 8;
  const float4 invf = *reinterpret_cast<const float4*>(p.inv_freq + (d8 >> 1));
  const int r_q0 = (tid & 127) >> 3;
  const int j_t = (LMAX == 1) ? 0 : (r_q0 & 7);
  const bool math_warp = tid >= 128 && tid < 256;   
  const bool q_ok = !(LMAX == 1 && HALF) || (r_q0 < 8);   
  uint4 qraw = make_uint4(0u, 0u, 0u, 0u);
  if (math_warp && j_t < L && q_ok) {
    const int R0 = mt0 * MR + r_q0;
    qraw = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j_t) * p.qkv_stride
                                           + (size_t)(pair * 16 + R0 / LP) * 64 + d8);
  }
  const bool kv_row = math_warp && (r_q0 < 2 * L);
  int hk = 0, j_kv = 0;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t kv_loc = 0;
  if (kv_row) {
    hk = r_q0 / L; j_kv = r_q0 - hk * L;
    const uint16_t* row = p.qkv + ((size_t)b * L + j_kv) * p.qkv_stride;
    kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hk) * 64 + d8);
    vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hk) * 64 + d8);
    kv_loc = p.cache_loc[(size_t)b * L + j_kv];
  }
  const int items = (GENERIC && r >= nfin) ? 0 : rpc * 16;   
  const bool m_ok = tid < items;
  const int m_rr = r * rpc + ((m_ok ? tid : 0) >> 4), m_c = tid & 15;   
  const int m_R = mt0 * MR + m_rr;                                     
  const int m_qh = pair * 16 + m_R / LP, m_j = m_R % LP;
  const size_t m_tok = (size_t)b * L + m_j;
  uint2 graw_g[GPRE ? NIT : 1];
  if constexpr (GPRE) {
#pragma unroll
    for (int u = 0; u < NIT; ++u) {
      const int it_g = tid + u * NTW, lr_g = it_g >> 4, cc_g = it_g & 15;
      const int R_g = mt0 * MR + lr_g, qh_g = pair * 16 + R_g / LP, j_g = R_g % LP;
      graw_g[u] = make_uint2(0u, 0u);
      if (j_g < L)
        graw_g[u] = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j_g) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh_g) * 64 + cc_g * 4);
    }
  } else { graw_g[0] = make_uint2(0u, 0u); }
  uint2 graw = make_uint2(0u, 0u);
  if (m_ok && m_j < L)
    graw = *reinterpret_cast<const uint2*>(p.qkv + m_tok * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + m_qh) * 64 + m_c * 4);
  constexpr int NPU = (WR + NTW - 1) / NTW;
  int pg[NPU];
  int seq_g = 0;
  if constexpr (GENERIC) {
    seq_g = (p.table_stride << ps) - L;
    const int nb_g = seq_g + L;
    const int wlo_g = window ? max(0, nb_g - L - window + 1) : 0;
    const int per_g = (nb_g - wlo_g + cs - 1) / cs;
    const int klo_g = wlo_g + r * per_g;
    const int khi_g = min(klo_g + per_g, nb_g);
    const int ncached_g = max(min(khi_g, seq_g) - klo_g, 0);
    const int e0_g = klo_g >> ps;
    const int nent_g = ncached_g > 0 ? (((klo_g + ncached_g - 1) >> ps) - e0_g + 1) : 0;
    const int* tab_g = p.table + (size_t)b * p.table_stride;
#pragma unroll
    for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; pg[u] = ldg_pred_s32(tab_g + e0_g + min(i, nent_g > 0 ? nent_g - 1 : 0), i < nent_g); }
  }
  const int seq = p.seq_lens[b];
  const int nb = seq + L;
  const int wlo = window ? max(0, nb - L - window + 1) : 0;
  const int per = (nb - wlo + cs - 1) / cs;
  const int klo = wlo + r * per;
  const int khi = min(klo + per, nb);
  const int cnt = max(khi - klo, 0);                          
  const int ncached = max(min(khi, seq) - klo, 0);            
  const int* tab = p.table + (size_t)b * p.table_stride;
  const int e0 = klo >> ps;
  const int nent = ncached > 0 ? (((klo + ncached - 1) >> ps) - e0 + 1) : 0;
  if (GENERIC && seq == seq_g) {   
#pragma unroll
    for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = pg[u]; }
  } else {
#pragma unroll
    for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = tab[e0 + i]; }
  }
  const bool kv_own = kv_row && (seq + j_kv >= klo) && (seq + j_kv < khi);
  if constexpr (A4ON) {
    if (tid == 0) {
#pragma unroll
      for (int s_ = 0; s_ < 8; ++s_) mbar_init(smem_u32(&s_sl[s_]), 128u);   
      fence_mbar_init_cluster();
    }
  }
  __syncthreads();   
  const int cnt_pad = min(WR, (cnt + 31) & ~31);
  if (HALF || (!math_warp && tid < 256)) {   
    constexpr int LPR = HALF ? 4 : 8;      
    constexpr int BT = HALF ? NTW : 128;   
    const int chl = HALF ? (tid & 3) : (tid & 7);      
    const int ch = HALF ? (4 * h_cta + chl) : chl;      
#pragma unroll 2
    for (int kk = tid / LPR; kk < cnt_pad; kk += BT / LPR) {
      const int t = klo + kk;
      const bool valid = kk < ncached;
      int64_t rowi = 0;
      if (valid) rowi = (ps == 0) ? (int64_t)pid[kk] : (((int64_t)pid[(t >> ps) - e0] << ps) | (t & pmask));
      const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
      const uint32_t dst = smem_u32(sK + kk * RB + (swz(kk, chl) << 4));
      cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
      cp_async_16(dst + WR * RB, p.vc + goff, valid ? 16 : 0);
      if constexpr (A4ON) {   
        if ((((kk - tid / LPR) / (BT / LPR)) & 1) != 0) cp_async_mbar_arrive_noinc_w(smem_u32(&s_sl[kk >> 5]));
      }
    }
  }
  cp_async_commit();
  float sn[4] = {0.f, 0.f, 0.f, 0.f}, cn[4] = {1.f, 1.f, 1.f, 1.f};
  if (p.rope) rope_angles(seq + j_t, invf, sn, cn);
  const int p_lo = math_warp ? 0 : (tid < 256 ? max(NP / 2, 1) : NP), p_hi = math_warp ? max(NP / 2, 1) : NP;   
  uint4 qr[NP];
  qr[0] = qraw;
#pragma unroll
  for (int pp = 1; pp < NP; ++pp) {   
    qr[pp] = make_uint4(0u, 0u, 0u, 0u);
    if (pp >= p_lo && pp < p_hi && j_t < L && q_ok) {
      const int R = mt0 * MR + pp * 16 + r_q0;
      qr[pp] = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j_t) * p.qkv_stride + (size_t)(pair * 16 + R / LP) * 64 + d8);
    }
  }
#pragma unroll
  for (int pp = 0; pp < NP; ++pp) {
    if (pp < p_lo || pp >= p_hi) continue;
    const int R = mt0 * MR + pp * 16 + r_q0;
    uint2 packed = make_uint2(0u, 0u);
    if (j_t < L) {
      float x[8];
      bf16x8_to_f32(qr[pp], x);
      rms8(x, p.eps);
      if (p.rope) rope8(x, sn, cn);
      packed = pack_e4m3x8(x);
    }
    if (q_ok) *reinterpret_cast<uint2*>(q8 + R * 64 + d8) = packed;
  }
  if (kv_own) {
    const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)pair * 128 + hk * 64 + d8;
    const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
    float x[8];
    bf16x8_to_f32(kraw, x);
    rms8(x, p.eps);
    if (p.rope) {
      if (j_kv == j_t) rope8(x, sn, cn);
      else { float s2[4], c2[4]; rope_angles(seq + j_kv, invf, s2, c2); rope8(x, s2, c2); }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rk;
    const uint2 kq = pack_e4m3x8(x);
    if (msp == 0) *reinterpret_cast<uint2*>(p.kc + goff) = kq;   
    *reinterpret_cast<uint2*>(stashK + j_kv * 128 + hk * 64 + d8) = kq;
    bf16x8_to_f32(vraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rv;
    const uint2 vq = pack_e4m3x8(x);
    if (msp == 0) *reinterpret_cast<uint2*>(p.vc + goff) = vq;
    *reinterpret_cast<uint2*>(stashV + j_kv * 128 + hk * 64 + d8) = vq;
  }
  if constexpr (SEP && !GM && !GENERIC) {
    if (tid == 0) {
      mbar_init(smem_u32(&s_mbar), 1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar), GENERIC ? (uint32_t)((r < nfin) ? cs * rpc * 264 : 0) : (uint32_t)(RTC * 264));
    }
    cluster_arrive_rel();
  }
  if constexpr (SEP && !GM && GEN16) { if (warp < 4) cluster_wait_acq(); }
  if constexpr (SEP && !GM && EWP2) cluster_wait_acq();
  if constexpr (!A4ON) cp_async_wait<0>();
  __syncthreads();   
  if (!A4ON && cnt > ncached) {   
    constexpr int PPR = HALF ? 8 : 16;    
    if (tid < (cnt - ncached) * PPR) {
      const int kk = ncached + tid / PPR, piece = tid % PPR, chl = piece & (PPR / 2 - 1);
      const int j = klo + kk - seq;
      const bool isv = piece >= PPR / 2;
      const uint8_t* src = (isv ? stashV : stashK) + j * 128 + (HALF ? h_cta * 64 : 0) + chl * 16;
      uint8_t* dst = (isv ? sV : sK) + kk * RB + (swz(kk, chl) << 4);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
    __syncthreads();
  }
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* qr = q8 + (gm * MR + g) * 64 + ks * 32 + t4 * 4;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(qr);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(qr + 16);
    if constexpr (LMAX == 1) {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    } else {
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64 + 16);
    }
  }
  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { O[i][0] = 0.f; O[i][1] = 0.f; O[i][2] = 0.f; O[i][3] = 0.f; }
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  const int pos_hi = seq + g;
  const int pos_lo = window ? pos_hi - window + 1 : 0;
  const bool row_ok = (LMAX == 1) || (g < L);
  const int in_lo = window ? max(seq + 8 - window, 0) : 0;
  const int in_hi = min(khi, seq + 1);
  if constexpr (TPV) {
    constexpr bool R8 = false;                    
    constexpr int SW = R8 ? 2 : 4;
    auto qk = [&](float (&S)[4][SW], int ks0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kk = ks0 + nt * 8 + (lane & 7);
        const int ch = (HALF ? 0 : 4 * h) + (lane >> 3);
        uint32_t k0, k1, k2, k3;
        ldsm_x4(k0, k1, k2, k3, smem_u32(sK + kk * RB + (swz(kk, ch) << 4)));
        if constexpr (R8) {
          mma_e4m3_r8z(S[nt][0], S[nt][1], qa[0], k0, k1);
          mma_e4m3_r8(S[nt][0], S[nt][1], qa[1], k2, k3);
        } else {
          S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
          mma_e4m3(S[nt], qa[0], k0, k1);
          mma_e4m3(S[nt], qa[1], k2, k3);
        }
      }
    };
    auto spv = [&](float (&S)[4][SW], int ks0) {
      if (klo + ks0 + 32 > khi) {   
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = klo + ks0 + nt * 8 + 2 * t4 + e;
            if (key >= khi) S[nt][e] = -INFINITY;
          }
        }
      }
      float mx = fmaxf(fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1])),
                       fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx *= scale2;
      const float m_new = fmaxf(m_r[0], mx);
      const float alpha = ex2(m_r[0] - m_new);
      const float mo = 8.0f - m_new;
      float pr[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) pr[nt * 2 + e] = ex2(fmaf(S[nt][e], scale2, mo));
      }
      l_r[0] = l_r[0] * alpha + ((pr[0] + pr[1]) + (pr[2] + pr[3])) + ((pr[4] + pr[5]) + (pr[6] + pr[7]));
      m_r[0] = m_new;
      const uint32_t pe0 = pack_e4m3x4(pr[0], pr[1], pr[2], pr[3]);
      const uint32_t pe1 = pack_e4m3x4(pr[4], pr[5], pr[6], pr[7]);
      const float a0 = __shfl_sync(0xffffffffu, alpha, 8 * t4), a1 = __shfl_sync(0xffffffffu, alpha, 8 * t4 + 4);
#pragma unroll
      for (int c = 0; c < 4; ++c) { O[c][0] *= a0; O[c][1] *= a1; O[c][2] *= a0; O[c][3] *= a1; }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + 8 * mi + rr;
        const int ch = (HALF ? 0 : 4 * h) + c;
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        uint32_t va[4];
        va[0] = prmt_ab(v0, v1, 0x6420u); va[1] = prmt_ab(v0, v1, 0x7531u);
        va[2] = prmt_ab(v2, v3, 0x6420u); va[3] = prmt_ab(v2, v3, 0x7531u);
        mma_e4m3(O[c], va, pe0, pe1);
      }
    };
    auto a4_land = [&](int ks0) {   
      mbar_wait_parity_u(smem_u32(&s_sl[ks0 >> 5]), 0u);
      if (cnt > ncached && ks0 + 32 > ncached) {
        const int lo_ = max(ncached, ks0), hi_ = min(cnt, ks0 + 32);
        if (lane < (hi_ - lo_) * 8) {   
          const int kk = lo_ + (lane >> 3), piece = lane & 7, chl = piece & 3;
          const int j = klo + kk - seq;
          const bool isv = piece >= 4;
          const uint8_t* src = (isv ? stashV : stashK) + j * 128 + h * 64 + chl * 16;
          uint8_t* dst = (isv ? sV : sK) + kk * RB + (swz(kk, 4 * h + chl) << 4);
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }
        __syncwarp();
      }
    };
    const int ksa = kb * 32;
    if (ksa < cnt) {   
      float Sa[4][SW];
      if constexpr (A4ON) a4_land(ksa);
      qk(Sa, ksa);
      if constexpr (NDW == 1) {
        spv(Sa, ksa);
      } else {
        const int ksb = (kb + WPM) * 32;
        if constexpr (PIPE && !A4ON) {
          float Sb[4][SW];
          qk(Sb, ksb);   
          spv(Sa, ksa);
          if (ksb < cnt) spv(Sb, ksb);
        } else {
          spv(Sa, ksa);
          if (ksb < cnt) { if constexpr (A4ON) a4_land(ksb); float Sb[4][SW]; qk(Sb, ksb); spv(Sb, ksb); }
        }
      }
    }
  } else {
#pragma unroll 2
  for (int i = 0; i < NDW; ++i) {
    const int ds = kb + WPM * i;
    const int ks0 = ds * 32;
    if (ks0 >= cnt) break;   
    float S[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
      const int kk = ks0 + nt * 8 + (lane & 7);
      const int ch = (HALF ? 0 : 4 * h) + (lane >> 3);
      uint32_t k0, k1, k2, k3;
      ldsm_x4(k0, k1, k2, k3, smem_u32(sK + kk * RB + (swz(kk, ch) << 4)));
      mma_e4m3(S[nt], qa[0], k0, k1);
      mma_e4m3(S[nt], qa[1], k2, k3);
    }
    const bool interior = (LMAX > 1) && (klo + ks0 >= in_lo) && (klo + ks0 + 32 <= in_hi);
    if (!interior) {   
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = klo + ks0 + nt * 8 + 2 * t4 + e;
          bool ok = key < khi;
          if constexpr (LMAX > 1) ok = ok && row_ok && key <= pos_hi && key >= pos_lo;
          if (!ok) { S[nt][e] = -INFINITY; S[nt][2 + e] = -INFINITY; }
        }
      }
    }
    float pr[2][8];
    float alpha[2];
#pragma unroll
    for (int q = 0; q < (LMAX == 1 ? 1 : 2); ++q) {
      float mx = fmaxf(fmaxf(fmaxf(S[0][2 * q], S[0][2 * q + 1]), fmaxf(S[1][2 * q], S[1][2 * q + 1])),
                       fmaxf(fmaxf(S[2][2 * q], S[2][2 * q + 1]), fmaxf(S[3][2 * q], S[3][2 * q + 1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx *= scale2;
      const float m_new = fmaxf(m_r[q], mx);
      alpha[q] = ex2(m_r[q] - m_new);
      const float mo = FP8PV ? (8.0f - m_new) : -m_new;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) pr[q][nt * 2 + e] = ex2(fmaf(S[nt][2 * q + e], scale2, mo));
      }
      l_r[q] = l_r[q] * alpha[q] + ((pr[q][0] + pr[q][1]) + (pr[q][2] + pr[q][3]))
                                 + ((pr[q][4] + pr[q][5]) + (pr[q][6] + pr[q][7]));
      m_r[q] = m_new;
    }
    uint32_t pa[2][4];
    uint32_t pe[4], pl[4];   
    if constexpr (!FP8PV) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      pa[hf][0] = pack_f16x2(pr[0][hf * 4 + 0], pr[0][hf * 4 + 1]);
      pa[hf][2] = pack_f16x2(pr[0][hf * 4 + 2], pr[0][hf * 4 + 3]);
      if constexpr (LMAX == 1) {
        pa[hf][1] = 0u; pa[hf][3] = 0u;
      } else {
        pa[hf][1] = pack_f16x2(pr[1][hf * 4 + 0], pr[1][hf * 4 + 1]);
        pa[hf][3] = pack_f16x2(pr[1][hf * 4 + 2], pr[1][hf * 4 + 3]);
      }
    }
    } else if constexpr (!PSPLIT) {
      pe[0] = pack_e4m3x4(pr[0][0], pr[0][1], pr[0][2], pr[0][3]);
      pe[2] = pack_e4m3x4(pr[0][4], pr[0][5], pr[0][6], pr[0][7]);
      if constexpr (LMAX == 1) { pe[1] = 0u; pe[3] = 0u; }
      else { pe[1] = pack_e4m3x4(pr[1][0], pr[1][1], pr[1][2], pr[1][3]); pe[3] = pack_e4m3x4(pr[1][4], pr[1][5], pr[1][6], pr[1][7]); }
      pl[0] = 0u; pl[1] = 0u; pl[2] = 0u; pl[3] = 0u;
    } else {
      split_e4m3x4(pr[0][0], pr[0][1], pr[0][2], pr[0][3], pe[0], pl[0]);
      split_e4m3x4(pr[0][4], pr[0][5], pr[0][6], pr[0][7], pe[2], pl[2]);
      if constexpr (LMAX == 1) { pe[1] = 0u; pe[3] = 0u; pl[1] = 0u; pl[3] = 0u; }
      else { split_e4m3x4(pr[1][0], pr[1][1], pr[1][2], pr[1][3], pe[1], pl[1]); split_e4m3x4(pr[1][4], pr[1][5], pr[1][6], pr[1][7], pe[3], pl[3]); }
    }
    if constexpr (LMAX == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; }
    } else {
      if (__any_sync(0xffffffffu, (alpha[0] != 1.0f) || (alpha[1] != 1.0f))) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; O[i][2] *= alpha[1]; O[i][3] *= alpha[1]; }
      }
    }
    if constexpr (!FP8PV) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + hf * 16 + rr + 8 * (mi & 1);
        const int ch = (HALF ? 0 : 4 * h) + cp * 2 + (mi >> 1);
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        const int c = cp * 2;
        mma_f16(O[2 * c], pa[hf], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
        mma_f16(O[2 * c + 1], pa[hf], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
        mma_f16(O[2 * c + 2], pa[hf], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
        mma_f16(O[2 * c + 3], pa[hf], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
      }
    }
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + 8 * mi + rr;
        const int ch = (HALF ? 0 : 4 * h) + c;
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        const uint32_t be0 = prmt_ab(v0, v1, 0x6420u), be1 = prmt_ab(v2, v3, 0x6420u);
        const uint32_t bo0 = prmt_ab(v0, v1, 0x7531u), bo1 = prmt_ab(v2, v3, 0x7531u);
        mma_e4m3(O[2 * c], pe, be0, be1);
        mma_e4m3(O[2 * c + 1], pe, bo0, bo1);
        if constexpr (PSPLIT) {
          mma_e4m3(O[2 * c], pl, be0, be1);
          mma_e4m3(O[2 * c + 1], pl, bo0, bo1);
        }
      }
    }
  }
  }
  __syncthreads();   
  if constexpr (TPV) {
    float ls = l_r[0];
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    float* w0 = scratch + (warp * MR + 2 * t4) * SCR + 2 * g;
    float* w1 = w0 + SCR;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(w0 + c * 16) = make_float2(O[c][0], O[c][2]);
      *reinterpret_cast<float2*>(w1 + c * 16) = make_float2(O[c][1], O[c][3]);
    }
    if (t4 == 0) { float* wg = scratch + (warp * MR + g) * SCR; wg[64] = m_r[0]; wg[65] = ls; }
  } else {
    float ls[2] = {l_r[0], l_r[1]};
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 1);
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 2);
      float* wr = scratch + (warp * MR + g + 8 * q) * SCR;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(wr + c * 16 + t4 * 4) =
            make_float4(O[2 * c][2 * q], O[2 * c + 1][2 * q], O[2 * c][2 * q + 1], O[2 * c + 1][2 * q + 1]);
      if (t4 == 0) { wr[64] = m_r[q]; wr[65] = ls[q]; }
    }
  }
  __syncthreads();
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
  if constexpr (!GM) {
  cg::cluster_group cluster = cg::this_cluster();
  const uint32_t inbox_s = smem_u32(inbox);
  if constexpr (!SEP) cluster.sync();   
  else if constexpr (!GEN16 && !EWP2) cluster_wait_acq();   
  {
#pragma unroll
    for (int it = tid; it < RTC * 16; it += NTW) {
      const int lr = it >> 4, cc = it & 15;
      const int ml = lr / MR, rr = lr - ml * MR;
      const float* base = scratch + ((ml * WPM) * MR + rr) * SCR;
      float mw[WPM], M = -1e30f;
#pragma unroll
      for (int w = 0; w < WPM; ++w) { mw[w] = base[w * MR * SCR + 64]; M = fmaxf(M, mw[w]); }
      float l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WPM; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = base + w * MR * SCR;
        l += wr[65] * f;
        const float4 v = *reinterpret_cast<const float4*>(wr + cc * 4);
        o.x += v.x * f; o.y += v.y * f; o.z += v.z * f; o.w += v.w * f;
      }
      const int dst = lr >> lrpc, slot = lr & (rpc - 1);
      const uint32_t base_s = mapa_u32(inbox_s + (uint32_t)((r * rpc + slot) * XS) * 4u, dst);
      if constexpr (SEP) {
        const uint32_t mb = mapa_u32(smem_u32(&s_mbar), dst);
        st_async_f32x4(base_s + cc * 16, o, mb);
        if (cc == 0) st_async_f32x2(base_s + 64 * 4, M, l, mb);
      } else {
        st_dsm_f32x4(base_s + cc * 16, o);
        if (cc == 0) { st_dsm_f32(base_s + 64 * 4, M); st_dsm_f32(base_s + 65 * 4, l); }
      }
    }
  }
  if constexpr (GENERIC) { if (r >= nfin) return; }   
  if constexpr (SEP) {
    mbar_wait_parity(smem_u32(&s_mbar), 0u);   
    __syncthreads();                            
  } else {
    cluster.sync();   
  }
  if constexpr (GEN16) {
    if (tid < 32) {
      const int it = tid & 15, hf = tid >> 4;
      const float* row0 = inbox;   
      const int cc4 = it * 4;
      float mk[8];
      float M = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { mk[j] = row0[(hf * 8 + j) * rpc * XS + 64]; M = fmaxf(M, mk[j]); }
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
      float4 w[8];
      float wl[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = ex2(mk[j] - M);
        const float* src = row0 + (hf * 8 + j) * rpc * XS;
        const float4 o = *reinterpret_cast<const float4*>(src + cc4);
        w[j] = make_float4(__fmul_rn(o.x, f), __fmul_rn(o.y, f), __fmul_rn(o.z, f), __fmul_rn(o.w, f));
        wl[j] = __fmul_rn(src[65], f);
      }
#pragma unroll
      for (int s = 1; s < 8; s <<= 1) {   
#pragma unroll
        for (int j = 0; j < 8; j += 2 * s) {
          w[j].x = __fadd_rn(w[j].x, w[j + s].x); w[j].y = __fadd_rn(w[j].y, w[j + s].y);
          w[j].z = __fadd_rn(w[j].z, w[j + s].z); w[j].w = __fadd_rn(w[j].w, w[j + s].w);
          wl[j] = __fadd_rn(wl[j], wl[j + s]);
        }
      }
      acc = make_float4(__fadd_rn(w[0].x, __shfl_xor_sync(0xffffffffu, w[0].x, 16)), __fadd_rn(w[0].y, __shfl_xor_sync(0xffffffffu, w[0].y, 16)),
                        __fadd_rn(w[0].z, __shfl_xor_sync(0xffffffffu, w[0].z, 16)), __fadd_rn(w[0].w, __shfl_xor_sync(0xffffffffu, w[0].w, 16)));   
      l = __fadd_rn(wl[0], __shfl_xor_sync(0xffffffffu, wl[0], 16));
    }
  } else {
  if (cs == 4) {
    const int it = m_ok ? tid : 0;
    const float* row0 = inbox + (it >> 4) * XS;
    float mk[4];
    float M = -1e30f;
#pragma unroll
    for (int kr = 0; kr < 4; ++kr) { mk[kr] = row0[kr * rpc * XS + 64]; M = fmaxf(M, mk[kr]); }
#pragma unroll
    for (int kr = 0; kr < 4; ++kr) {
      const float f = ex2(mk[kr] - M);
      const float* src = row0 + kr * rpc * XS;
      const float4 o = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
      l += src[65] * f;
    }
  } else if (cs == 9) {   
    const int it = m_ok ? tid : 0;
    const float* row0 = inbox + (it >> 4) * XS;
    float mk[9];
    float M = -1e30f;
#pragma unroll
    for (int kr = 0; kr < 9; ++kr) { mk[kr] = row0[kr * rpc * XS + 64]; M = fmaxf(M, mk[kr]); }
#pragma unroll
    for (int kr = 0; kr < 9; ++kr) {
      const float f = ex2(mk[kr] - M);
      const float* src = row0 + kr * rpc * XS;
      const float4 o = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
      l += src[65] * f;
    }
  } else if (LM8 && cs == 8) {
    if (tid < 32) {
      const float* row0 = inbox + (tid >> 4) * XS;   
      const int cc4 = (tid & 15) * 4;
      float mk[8];
      float M = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { mk[j] = row0[j * rpc * XS + 64]; M = fmaxf(M, mk[j]); }
      float4 w[8];
      float wl[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = ex2(mk[j] - M);
        const float* src = row0 + j * rpc * XS;
        const float4 o = *reinterpret_cast<const float4*>(src + cc4);
        w[j] = make_float4(__fmul_rn(o.x, f), __fmul_rn(o.y, f), __fmul_rn(o.z, f), __fmul_rn(o.w, f));
        wl[j] = __fmul_rn(src[65], f);
      }
#pragma unroll
      for (int s = 1; s < 8; s <<= 1) {   
#pragma unroll
        for (int j = 0; j < 8; j += 2 * s) {
          w[j].x = __fadd_rn(w[j].x, w[j + s].x); w[j].y = __fadd_rn(w[j].y, w[j + s].y);
          w[j].z = __fadd_rn(w[j].z, w[j + s].z); w[j].w = __fadd_rn(w[j].w, w[j + s].w);
          wl[j] = __fadd_rn(wl[j], wl[j + s]);
        }
      }
      acc = w[0];
      l = wl[0];
    }
  } else {
    const int kr = tid & (cs - 1);
#pragma unroll 2
    for (int it = tid >> lcs; it < items; it += NTW >> lcs) {
      const float* src = inbox + (kr * rpc + (it >> 4)) * XS;
      const float mk = src[64];
      const float lk = src[65];
      const float4 ok = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      float M = mk;
#pragma unroll
      for (int s = 1; s < 16; s <<= 1) if (s < cs) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, s));
      const float f = ex2(mk - M);
      float ax = ok.x * f, ay = ok.y * f, az = ok.z * f, aw = ok.w * f, al = lk * f;
#pragma unroll
      for (int s = 1; s < 16; s <<= 1) {
        if (s < cs) {
          ax += __shfl_xor_sync(0xffffffffu, ax, s); ay += __shfl_xor_sync(0xffffffffu, ay, s);
          az += __shfl_xor_sync(0xffffffffu, az, s); aw += __shfl_xor_sync(0xffffffffu, aw, s);
          al += __shfl_xor_sync(0xffffffffu, al, s);
        }
      }
      if (kr == 0) {
        float* dst = sxch + it * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(ax, ay, az, aw);
        dst[4] = al;
      }
    }
    __syncthreads();
    acc = *reinterpret_cast<const float4*>(sxch + (m_ok ? tid : 0) * 8);
    l = sxch[(m_ok ? tid : 0) * 8 + 4];
  }
  }
  } else {
    float* wrec = p.rec + ((size_t)((b * p.npairs + pair) * MSP + msp) * GCS + r) * (size_t)(RTC * XSR);
#pragma unroll
    for (int it = tid; it < RTC * 16; it += NTW) {
      const int lr = it >> 4, cc = it & 15;
      const int ml = lr / MR, rr = lr - ml * MR;
      const float* base = scratch + ((ml * WPM) * MR + rr) * SCR;
      float mw[WPM], M = -1e30f;
#pragma unroll
      for (int w = 0; w < WPM; ++w) { mw[w] = base[w * MR * SCR + 64]; M = fmaxf(M, mw[w]); }
      float lw = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WPM; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = base + w * MR * SCR;
        lw += wr[65] * f;
        const float4 v = *reinterpret_cast<const float4*>(wr + cc * 4);
        o.x += v.x * f; o.y += v.y * f; o.z += v.z * f; o.w += v.w * f;
      }
      if constexpr (GM && LMAX == 1 && R16) {
        const float rl = (lw > 0.f) ? __fdividef(1.0f, lw) : 0.f;
        uint2 oh;
        oh.x = pack_f16x2(o.x * rl, o.y * rl);
        oh.y = pack_f16x2(o.z * rl, o.w * rl);
        *reinterpret_cast<uint2*>(wrec + lr * XSR + cc * 2) = oh;
        if (cc == 0) { wrec[lr * XSR + 32] = M; wrec[lr * XSR + 33] = lw; }
      } else {
        *reinterpret_cast<float4*>(wrec + lr * XS + cc * 4) = o;
        if (cc == 0) { wrec[lr * XS + 64] = M; wrec[lr * XS + 65] = lw; }
      }
    }
    __syncthreads();   
    if (tid == 0) {
      unsigned* tk = reinterpret_cast<unsigned*>(p.cnt) + WIN_TICKET_BASE + (size_t)(b * p.npairs + pair) * MSP + msp;
      unsigned old;
      if constexpr (LMAX == 1) {
        asm volatile("atom.acq_rel.gpu.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(tk), "r"((unsigned)(GCS - 1)) : "memory");
      } else {
        __threadfence();   
        old = atomicInc(tk, (unsigned)(GCS - 1));
      }
      s_last = (old == (unsigned)(GCS - 1));
    }
    __syncthreads();
    if (!s_last) return;   
    if constexpr (LMAX != 1) __threadfence();
    const float* w0 = p.rec + ((size_t)((b * p.npairs + pair) * MSP + msp) * GCS) * (size_t)(RTC * XSR);
#pragma unroll 2
    for (int u = 0; u < NIT; ++u) {
      const int it = tid + u * NTW, lr = it >> 4, cc = it & 15;
      float mk[GCS], lk[GCS];
      float4 ok[GCS];
      uint2 oh[GCS];
#pragma unroll
      for (int q = 0; q < GCS; ++q) {
        if constexpr (GM && LMAX == 1 && R16) {
          const float* srcq = w0 + ((size_t)q * RTC + lr) * XSR;
          mk[q] = __ldcg(srcq + 32);
          lk[q] = __ldcg(srcq + 33);
          oh[q] = __ldcg(reinterpret_cast<const uint2*>(srcq + cc * 2));
        } else {
          const float* srcq = w0 + ((size_t)q * RTC + lr) * XS;
          mk[q] = __ldcg(srcq + 64);
          lk[q] = __ldcg(srcq + 65);
          ok[q] = __ldcg(reinterpret_cast<const float4*>(srcq + cc * 4));
        }
      }
      float M = mk[0];
#pragma unroll
      for (int q = 1; q < GCS; ++q) M = fmaxf(M, mk[q]);
      float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
      float la = 0.f;
#pragma unroll
      for (int q = 0; q < GCS; ++q) {
        const float f = ex2(mk[q] - M);
        if constexpr (GM && LMAX == 1 && R16) {
          const float wq = lk[q] * f;   
          const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&oh[q].x));
          const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&oh[q].y));
          a4.x += o01.x * wq; a4.y += o01.y * wq; a4.z += o23.x * wq; a4.w += o23.y * wq;
          la += wq;
        } else {
          a4.x += ok[q].x * f; a4.y += ok[q].y * f; a4.z += ok[q].z * f; a4.w += ok[q].w * f;
          la += lk[q] * f;
        }
      }
      const int R = mt0 * MR + lr;
      const int qh = pair * 16 + R / LP, j = R % LP;
      const float inv = __fdividef(vscale, la);
      float v[4] = {a4.x * inv, a4.y * inv, a4.z * inv, a4.w * inv};
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
      if (j < L) {
        uint2 gg;
        if constexpr (GPRE) gg = graw_g[u];
        else gg = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh) * 64 + cc * 4);
        float gt[4] = {__uint_as_float(gg.x << 16), __uint_as_float(gg.x & 0xffff0000u),
                       __uint_as_float(gg.y << 16), __uint_as_float(gg.y & 0xffff0000u)};
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
        uint2 ov;
        ov.x = f32x2_to_bf16x2(v[0], v[1]);
        ov.y = f32x2_to_bf16x2(v[2], v[3]);
        *reinterpret_cast<uint2*>(p.out + ((size_t)b * L + j) * (size_t)(p.Hq * 64) + (size_t)qh * 64 + cc * 4) = ov;
      }
    }
    return;
  }
  {
    const float inv = __fdividef(vscale, l);
    float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
    if (m_ok && m_j < L) {
      float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                     __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
      uint2 ov;
      ov.x = f32x2_to_bf16x2(v[0], v[1]);
      ov.y = f32x2_to_bf16x2(v[2], v[3]);
      *reinterpret_cast<uint2*>(p.out + m_tok * (size_t)(p.Hq * 64) + (size_t)m_qh * 64 + m_c * 4) = ov;
    }
  }
}
#define CF_VREPACK 0
#if 0
#define CF_VREPACK 0   
#endif
constexpr float CF_TAU = 8.0f;
constexpr int CF_STAGES8 = 2;                 
constexpr int VT_ROWB = 256;                   
template <int LMAX, int STAGES>
constexpr int64_t cfull_smem_bytes() {
  return (int64_t)STAGES * STAGE_BYTES + ((LMAX == 8 && !CF_VREPACK) ? SKEYS * VT_ROWB : 0) + (16 * LMAX) * 64 + 2 * LMAX * 128
         + NTS * SKEYS * 4 + (LMAX == 1 ? 16 * 68 * 4 : 0);   
}
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cf_epilogue(const Params& p, float4 acc, float l, float vscale, uint2 graw,
                                            bool store, size_t tok, int qh, int c) {
  const float inv = __fdividef(vscale, l);
  float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
  if (store) {
    float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                   __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
    uint2 ov;
    ov.x = f32x2_to_bf16x2(v[0], v[1]);
    ov.y = f32x2_to_bf16x2(v[2], v[3]);
    *reinterpret_cast<uint2*>(p.out + tok * (size_t)(p.Hq * 64) + (size_t)qh * 64 + c * 4) = ov;
  }
}
template <int LMAX, int STAGES, int CF_CS, int OCC>
__global__ void __launch_bounds__(NT, OCC) cfull_kernel(const Params p) {
  static_assert(LMAX == 1 || LMAX == 8, "cfull_kernel: LMAX in {1, 8}");
  static_assert(STAGES >= 2, "ring depth");
  static_assert(CF_CS == 4 || CF_CS == 8, "cluster size");
  constexpr int ROWS = 8 * LMAX;                 
  constexpr int RT = 2 * ROWS;                   
  constexpr int RECF = RT * 66;                  
  constexpr int RPC = RT / CF_CS;                
  constexpr int ITEMS = RPC * 16;                
  constexpr int NI = (ITEMS + NT - 1) / NT;      
  constexpr int NG = (ITEMS < NT) ? NT / ITEMS : 1;   
  constexpr int NQP = (RT + 31) / 32;            
  static_assert(ITEMS >= NT ? (NI * NT == ITEMS) : (NG * ITEMS == NT), "items per thread");
  static_assert(RECF * 4 <= STAGES * STAGE_BYTES, "the record aliases the ring");
  static_assert(LMAX == 8 || (2048 + NG * ITEMS * 8) * 4 <= STAGE_BYTES, "LMAX 1: the record + the group exchange fit stage 1");
  static_assert(LMAX == 8 || STAGES >= 2, "LMAX 1: scratch (stage 0), record + group exchange (stage 1)");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* vt = smem + STAGES * STAGE_BYTES;                      
  uint8_t* q8 = vt + ((LMAX == 8 && !CF_VREPACK) ? SKEYS * VT_ROWB : 0);   
  uint8_t* stashK = q8 + RT * 64;                                 
  uint8_t* stashV = stashK + LMAX * 128;                          
  int* tring = reinterpret_cast<int*>(stashV + LMAX * 128);       
  float* inbox = reinterpret_cast<float*>(tring + NTS * SKEYS);   
  float* rec = reinterpret_cast<float*>(stages + (LMAX == 1 ? STAGE_BYTES : 0));   
  float* xg = rec + 2048;                                                           
  __shared__ int s_last;
  __shared__ __align__(8) uint64_t s_mbar;   
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if constexpr (LMAX == 1) {
    if (tid == 0) {
      mbar_init(smem_u32(&s_mbar), 1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar), (uint32_t)(RT * 264));
    }
    cluster_arrive_release();
  }
  const int L = p.L, window = p.window;
  const int k = p.G;                                              
  const int b = blockIdx.x / (CF_CS * k);
  const int c = blockIdx.x - b * CF_CS * k;                       
  const int kc = c / CF_CS, rank = c - kc * CF_CS;
  const int pair = blockIdx.y, npairs = p.npairs;
  const int ps = p.page_shift;
  const int pmask = (1 << ps) - 1;
  const int h = warp >> 2;                                        
  const int mt = (LMAX == 8) ? (warp & 3) : 0;                    
  const int kb = (LMAX == 1) ? (warp & 3) : 0;                    
  const int g = lane >> 2, t4 = lane & 3;
  const int d8 = (tid & 7) * 8;
  const float4 invf = *reinterpret_cast<const float4*>(p.inv_freq + (d8 >> 1));
  const int seq = p.seq_lens[b];                                  
  constexpr bool ROOM = (LMAX == 1 && CF_CS == 8);
  const bool room = ROOM && (ps == 0) && (window == 0);
  int per_r = 0, klo_r = 0;
  if (room) {
    const int nkeys_r = p.table_stride;   
    per_r = (((nkeys_r + CF_CS * k - 1) / (CF_CS * k)) + 15) & ~15;
    klo_r = c * per_r;
    const int* tab_r = p.table + (size_t)b * p.table_stride;
#pragma unroll
    for (int s = 0; s < TLA; ++s) {
      const int t0 = klo_r + s * SKEYS;
      const int nent = min(t0 + SKEYS, nkeys_r) - t0;   
      if (tid < nent) cp_async_4(smem_u32(tring + (s % NTS) * SKEYS + tid), tab_r + t0 + tid);
    }
    cp_async_commit();
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float scale2 = p.scale_base * kscale;
  const int r_q0 = tid >> 3;
  const int j_t = r_q0 % LMAX;
  uint4 qr[NQP];
#pragma unroll
  for (int pp = 0; pp < NQP; ++pp) {
    qr[pp] = make_uint4(0u, 0u, 0u, 0u);
    const int R = pp * 32 + r_q0;
    if (R < RT && j_t < L) {
      const int hh = R / ROWS, hq = (R % ROWS) / LMAX;
      qr[pp] = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j_t) * p.qkv_stride
                                               + (size_t)(pair * 16 + hh * 8 + hq) * 64 + d8);
    }
  }
  const bool kv_row = r_q0 < 2 * L;
  int hk = 0, j_kv = 0;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t kv_loc = 0;
  if (kv_row) {
    hk = r_q0 / L; j_kv = r_q0 - hk * L;
    const uint16_t* row = p.qkv + ((size_t)b * L + j_kv) * p.qkv_stride;
    kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hk) * 64 + d8);
    vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hk) * 64 + d8);
    kv_loc = p.cache_loc[(size_t)b * L + j_kv];
  }
  const int it = (ITEMS < NT) ? (tid % ITEMS) : tid;
  const int grp = (ITEMS < NT) ? (tid / ITEMS) : 0;
  const int m_rr0 = rank * RPC + (it >> 4), m_c = it & 15;
  uint2 graw[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int rr = m_rr0 + 16 * i;
    const int hh = rr / ROWS, hq = (rr % ROWS) / LMAX, j = rr % LMAX;
    graw[i] = make_uint2(0u, 0u);
    if (j < L)
      graw[i] = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride
                                                + (size_t)(p.Hq + 2 * p.Hkv + pair * 16 + hh * 8 + hq) * 64 + m_c * 4);
  }
  const int nb = seq + L;
  const int lo = window ? max(0, nb - L - window + 1) : 0;
  const int nkeys = nb - lo;
  const int per = room ? per_r : ((((nkeys + CF_CS * k - 1) / (CF_CS * k)) + 15) & ~15);   
  const int klo = room ? klo_r : (lo + c * per);
  const int khi = min(klo + per, nb);
  const int kcached = min(khi, seq);                              
  const int nst = (khi > klo) ? (khi - klo + SKEYS - 1) / SKEYS : 0;
  const int* tab = p.table + (size_t)b * p.table_stride;
  auto issue_table = [&](int s) {
    if (s < nst) {
      const int t0 = klo + s * SKEYS;
      const int e0 = t0 >> ps;
      const int tl = min(t0 + SKEYS, kcached) - 1;
      const int nent = (tl >= t0) ? ((tl >> ps) - e0 + 1) : 0;
      if (tid < nent) cp_async_4(smem_u32(tring + (s % NTS) * SKEYS + tid), tab + e0 + tid);
    }
  };
  auto issue = [&](int s) {
    if (s < nst) {
      uint8_t* kst = stages + (s % STAGES) * STAGE_BYTES;
      const int t0 = klo + s * SKEYS;
      const int e0 = t0 >> ps;
      const int* ts = tring + (s % NTS) * SKEYS;
      const int ch = tid & 7;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kk = (tid >> 3) + 32 * u;
        const int t = t0 + kk;
        const bool valid = t < kcached;
        int64_t rowi = 0;
        if (valid) rowi = (ps == 0) ? (int64_t)ts[kk] : (((int64_t)ts[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
        const uint32_t dst = smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4));
        cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
        cp_async_16(dst + POOL_BYTES, p.vc + goff, valid ? 16 : 0);
      }
      issue_table(s + TLA);
    }
    cp_async_commit();
  };
  auto issue_half = [&](int s, int hf) {
    if (s < nst) {
      uint8_t* kst = stages + (s % STAGES) * STAGE_BYTES;
      const int t0 = klo + s * SKEYS;
      const int e0 = t0 >> ps;
      const int* ts = tring + (s % NTS) * SKEYS;
      const int ch = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int kk = (tid >> 3) + 32 * (2 * hf + i);
        const int t = t0 + kk;
        const bool valid = t < kcached;
        int64_t rowi = 0;
        if (valid) rowi = (ps == 0) ? (int64_t)ts[kk] : (((int64_t)ts[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
        const uint32_t dst = smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4));
        cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
        cp_async_16(dst + POOL_BYTES, p.vc + goff, valid ? 16 : 0);
      }
      if (hf) issue_table(s + TLA);
    }
    cp_async_commit();
  };
  if (!room) {   
#pragma unroll
    for (int s = 0; s < TLA; ++s) issue_table(s);
    cp_async_commit();
  }
  cp_async_wait<0>();
  __syncthreads();
  const bool prefill_all = nst <= STAGES;   
  const bool sliced = (LMAX == 1) && prefill_all;
  if (sliced) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) { issue_half(s, 0); issue_half(s, 1); }
  } else {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue(s);
    if (prefill_all) issue(STAGES - 1);
  }
  float sn[4] = {0.f, 0.f, 0.f, 0.f}, cn[4] = {1.f, 1.f, 1.f, 1.f};
  if (p.rope) rope_angles(seq + j_t, invf, sn, cn);
#pragma unroll
  for (int pp = 0; pp < NQP; ++pp) {
    const int R = pp * 32 + r_q0;
    if (R < RT) {
      uint2 packed = make_uint2(0u, 0u);
      if (j_t < L) {
        float x[8];
        bf16x8_to_f32(qr[pp], x);
        rms8(x, p.eps);
        if (p.rope) rope8(x, sn, cn);
        packed = pack_e4m3x8(x);
      }
      *reinterpret_cast<uint2*>(q8 + R * 64 + d8) = packed;
    }
  }
  const bool kv_own = kv_row && (seq + j_kv >= klo) && (seq + j_kv < khi);
  if (kv_own) {
    const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)pair * 128 + hk * 64 + d8;
    const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
    float x[8];
    bf16x8_to_f32(kraw, x);
    rms8(x, p.eps);
    if (p.rope) {
      if (j_kv == j_t) rope8(x, sn, cn);
      else { float s2[4], c2[4]; rope_angles(seq + j_kv, invf, s2, c2); rope8(x, s2, c2); }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rk;
    const uint2 kq = pack_e4m3x8(x);
    *reinterpret_cast<uint2*>(p.kc + goff) = kq;
    *reinterpret_cast<uint2*>(stashK + j_kv * 128 + hk * 64 + d8) = kq;
    bf16x8_to_f32(vraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rv;
    const uint2 vq = pack_e4m3x8(x);
    *reinterpret_cast<uint2*>(p.vc + goff) = vq;
    *reinterpret_cast<uint2*>(stashV + j_kv * 128 + hk * 64 + d8) = vq;
  }
  __syncthreads();   
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* qrow = q8 + (h * ROWS + mt * 16 + g) * 64 + ks * 32 + t4 * 4;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(qrow);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(qrow + 16);
    if constexpr (LMAX == 1) {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    } else {
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qrow + 8 * 64);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qrow + 8 * 64 + 16);
    }
  }
  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { O[i][0] = 0.f; O[i][1] = 0.f; O[i][2] = 0.f; O[i][3] = 0.f; }
  float OT[4][4];   
#pragma unroll
  for (int i = 0; i < 4; ++i) { OT[i][0] = 0.f; OT[i][1] = 0.f; OT[i][2] = 0.f; OT[i][3] = 0.f; }
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  const int pos_hi = seq + g;
  const int pos_lo = window ? pos_hi - window + 1 : 0;
  const bool row_ok = (LMAX == 1) || (g < L);
  const int in_lo = window ? max(seq + 8 - window, 0) : 0;      
  const int in_hi = min(khi, seq + 1);                           
  const int pp = tid >> 2, pu = tid & 3;
  const int px = ((pp & 3) << 1) | ((pp >> 2) & 1);
  const int lpair = ((lane & 7) >> 1) + 4 * (lane & 1);
  const int lmat = lane >> 3;
  for (int s = 0; s < nst; ++s) {
    if (!sliced) {
      if (prefill_all) cp_async_wait<0>(); else cp_async_wait<STAGES - 2>();
      __syncthreads();                     
      if (!prefill_all) issue(s + STAGES - 1);
    }
    const int t0 = klo + s * SKEYS;
    uint8_t* kst = stages + (s % STAGES) * STAGE_BYTES;
    uint8_t* vst = kst + POOL_BYTES;
    auto stash_rows = [&](int ulo, int uhi) {
      const int nlo = max(ulo, seq), nhi = min(uhi, khi);
      if (nhi > nlo) {
        if (tid < (nhi - nlo) * 16) {
          const int kk = tid >> 4, piece = tid & 15, ch = piece & 7;
          const int tkey = nlo + kk, j = tkey - seq, kkst = tkey - t0;
          const uint8_t* src = (piece & 8 ? stashV : stashK) + j * 128 + ch * 16;
          uint8_t* dst = (piece & 8 ? vst : kst) + kkst * ROWB + ((ch ^ (kkst & 7)) << 4);
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }
        __syncthreads();
      }
    };
    if constexpr (LMAX == 1) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        if (sliced) {
          cp_async_commit();                 
          cp_async_wait<2 * STAGES>();
          __syncthreads();                   
          stash_rows(t0 + 64 * sub, t0 + 64 * sub + 64);
        } else if (sub == 0) {
          stash_rows(t0, t0 + SKEYS);
        }
        const int ks0 = sliced ? (64 * sub + 16 * kb) : (kb * 32 + sub * 16);
        float ST[4] = {0.f, 0.f, 0.f, 0.f};
        {
          const int kk = ks0 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int ch = 4 * h + 2 * ks + (lane >> 4);
            uint32_t ka[4];
            ldsm_x4(ka[0], ka[1], ka[2], ka[3], smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4)));
            mma_e4m3(ST, ka, qa[ks][0], qa[ks][2]);
          }
        }
        float sv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int key = t0 + ks0 + g + 8 * (i >> 1);
          sv[i] = (key < khi) ? ST[i] * scale2 : -INFINITY;
        }
        float alpha[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float mx = fmaxf(sv[e], sv[2 + e]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          const float m_new = fmaxf(m_r[e], mx);
          alpha[e] = ex2(m_r[e] - m_new);
          m_r[e] = m_new;
        }
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = ex2(sv[i] - m_r[i & 1]);
        l_r[0] = l_r[0] * alpha[0] + (pr[0] + pr[2]);
        l_r[1] = l_r[1] * alpha[1] + (pr[1] + pr[3]);
        const uint32_t pb0 = movm_t(pack_f16x2(pr[0], pr[1]));
        const uint32_t pb1 = movm_t(pack_f16x2(pr[2], pr[3]));
#pragma unroll
        for (int i = 0; i < 4; ++i) { OT[i][0] *= alpha[0]; OT[i][1] *= alpha[1]; OT[i][2] *= alpha[0]; OT[i][3] *= alpha[1]; }
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int mi = lane >> 3, rr = lane & 7;
          const int kk = ks0 + rr + 8 * (mi & 1);
          const int ch = 4 * h + cp * 2 + (mi >> 1);
          uint32_t v0, v1, v2, v3;
          ldsm_x4_t(v0, v1, v2, v3, smem_u32(vst + kk * ROWB + ((ch ^ (kk & 7)) << 4)));
          uint32_t va[4], vb[4];
          va[0] = e4m3x2_to_f16x2(prmt(v0, 0x3320u)); va[1] = e4m3x2_to_f16x2(prmt(v0, 0x3331u));
          va[2] = e4m3x2_to_f16x2(prmt(v1, 0x3320u)); va[3] = e4m3x2_to_f16x2(prmt(v1, 0x3331u));
          vb[0] = e4m3x2_to_f16x2(prmt(v2, 0x3320u)); vb[1] = e4m3x2_to_f16x2(prmt(v2, 0x3331u));
          vb[2] = e4m3x2_to_f16x2(prmt(v3, 0x3320u)); vb[3] = e4m3x2_to_f16x2(prmt(v3, 0x3331u));
          mma_f16(OT[2 * cp], va, pb0, pb1);
          mma_f16(OT[2 * cp + 1], vb, pb0, pb1);
        }
      }
    } else {
    stash_rows(t0, t0 + SKEYS);
    if constexpr (CF_VREPACK) {   
      const int r0 = 2 * pp, r1 = r0 + 1;
      const uint8_t* s0 = vst + r0 * ROWB + (pu & 1) * 8;
      const uint8_t* s1 = vst + r1 * ROWB + (pu & 1) * 8;
      uint2 a[4], bb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int cc = (pu >> 1) + 2 * i;
        a[i] = *reinterpret_cast<const uint2*>(s0 + ((cc ^ (r0 & 7)) << 4));
        bb[i] = *reinterpret_cast<const uint2*>(s1 + ((cc ^ (r1 & 7)) << 4));
      }
      __syncwarp();
      uint8_t* dst = vst + pp * (2 * ROWB);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        *reinterpret_cast<uint4*>(dst + (((pu + 4 * i) ^ px) << 4)) =
            make_uint4(prmt2(a[i].x, bb[i].x, 0x5140u), prmt2(a[i].x, bb[i].x, 0x7362u),
                       prmt2(a[i].y, bb[i].y, 0x5140u), prmt2(a[i].y, bb[i].y, 0x7362u));
    } else {
      const int kk = tid & 127, half = tid >> 7;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ch = 4 * half + i;
        const uint4 v = *reinterpret_cast<const uint4*>(vst + kk * ROWB + ((ch ^ (kk & 7)) << 4));
        uint4 f0, f1;
        f0.x = e4m3x2_to_f16x2(v.x); f0.y = e4m3x2_to_f16x2(v.x >> 16);
        f0.z = e4m3x2_to_f16x2(v.y); f0.w = e4m3x2_to_f16x2(v.y >> 16);
        f1.x = e4m3x2_to_f16x2(v.z); f1.y = e4m3x2_to_f16x2(v.z >> 16);
        f1.z = e4m3x2_to_f16x2(v.w); f1.w = e4m3x2_to_f16x2(v.w >> 16);
        const int lc = 2 * ch;
        *reinterpret_cast<uint4*>(vt + kk * VT_ROWB + ((lc ^ (kk & 7)) << 4)) = f0;
        *reinterpret_cast<uint4*>(vt + kk * VT_ROWB + (((lc + 1) ^ (kk & 7)) << 4)) = f1;
      }
    }
    __syncthreads();   
    auto qk = [&](float (&S)[4][4], int ks0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
        const int kk = ks0 + nt * 8 + (lane & 7);
        const int ch = 4 * h + (lane >> 3);
        uint32_t k0, k1, k2, k3;
        ldsm_x4(k0, k1, k2, k3, smem_u32(kst + kk * ROWB + ((ch ^ (kk & 7)) << 4)));
        mma_e4m3(S[nt], qa[0], k0, k1);
        mma_e4m3(S[nt], qa[1], k2, k3);
      }
    };
    float Sb[2][4][4];
    qk(Sb[0], 0);
#pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
      const int ks0 = ds * 32;
      const int kbeg = t0 + ks0;
      if (kbeg >= khi) break;              
      float (&S)[4][4] = Sb[ds & 1];
      if (ds + 1 < 4) qk(Sb[(ds + 1) & 1], ks0 + 32);
      const bool interior = (kbeg >= in_lo) && (kbeg + 32 <= in_hi);
      if (!interior) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = kbeg + nt * 8 + 2 * t4 + e;
            const bool ok = row_ok && (key < khi) && (key <= pos_hi) && (key >= pos_lo);
            if (!ok) { S[nt][e] = -INFINITY; S[nt][2 + e] = -INFINITY; }
          }
        }
      }
      float pr[2][8];
      float mx0 = fmaxf(fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1])),
                        fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
      float mx1 = fmaxf(fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3])),
                        fmaxf(fmaxf(S[2][2], S[2][3]), fmaxf(S[3][2], S[3][3])));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx0 *= scale2; mx1 *= scale2;
      const bool up0 = mx0 > m_r[0] + CF_TAU, up1 = mx1 > m_r[1] + CF_TAU;
      if (__any_sync(0xffffffffu, up0 || up1)) {
        const float a0 = up0 ? ex2(m_r[0] - mx0) : 1.0f;
        const float a1 = up1 ? ex2(m_r[1] - mx1) : 1.0f;
        m_r[0] = up0 ? mx0 : m_r[0];
        m_r[1] = up1 ? mx1 : m_r[1];
        l_r[0] *= a0; l_r[1] *= a1;
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= a0; O[i][1] *= a0; O[i][2] *= a1; O[i][3] *= a1; }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          pr[0][nt * 2 + e] = ex2(fmaf(S[nt][e], scale2, -m_r[0]));
          pr[1][nt * 2 + e] = ex2(fmaf(S[nt][2 + e], scale2, -m_r[1]));
        }
      }
      l_r[0] += ((pr[0][0] + pr[0][1]) + (pr[0][2] + pr[0][3])) + ((pr[0][4] + pr[0][5]) + (pr[0][6] + pr[0][7]));
      l_r[1] += ((pr[1][0] + pr[1][1]) + (pr[1][2] + pr[1][3])) + ((pr[1][4] + pr[1][5]) + (pr[1][6] + pr[1][7]));
      uint32_t pa[2][4];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        pa[hf][0] = pack_f16x2(pr[0][hf * 4 + 0], pr[0][hf * 4 + 1]);
        pa[hf][2] = pack_f16x2(pr[0][hf * 4 + 2], pr[0][hf * 4 + 3]);
        pa[hf][1] = pack_f16x2(pr[1][hf * 4 + 0], pr[1][hf * 4 + 1]);
        pa[hf][3] = pack_f16x2(pr[1][hf * 4 + 2], pr[1][hf * 4 + 3]);
      }
      if constexpr (CF_VREPACK) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int prow = (ks0 >> 1) + hf * 8 + lpair;
          const int pxr = ((prow & 3) << 1) | ((prow >> 2) & 1);
          const uint8_t* vrow = vst + prow * (2 * ROWB);
#pragma unroll
          for (int hv = 0; hv < 2; ++hv) {
            const int ch = 8 * h + 4 * hv + lmat;
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(v0, v1, v2, v3, smem_u32(vrow + ((ch ^ pxr) << 4)));
            mma_f16(O[4 * hv + 0], pa[hf], e4m3x2_to_f16x2(v0), e4m3x2_to_f16x2(v0 >> 16));
            mma_f16(O[4 * hv + 1], pa[hf], e4m3x2_to_f16x2(v1), e4m3x2_to_f16x2(v1 >> 16));
            mma_f16(O[4 * hv + 2], pa[hf], e4m3x2_to_f16x2(v2), e4m3x2_to_f16x2(v2 >> 16));
            mma_f16(O[4 * hv + 3], pa[hf], e4m3x2_to_f16x2(v3), e4m3x2_to_f16x2(v3 >> 16));
          }
        }
      } else {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int key = ks0 + hf * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
          for (int dc = 0; dc < 4; ++dc) {
            const int lc = 8 * h + 2 * dc + (lane >> 4);
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(v0, v1, v2, v3, smem_u32(vt + key * VT_ROWB + ((lc ^ (key & 7)) << 4)));
            mma_f16(O[2 * dc], pa[hf], v0, v1);
            mma_f16(O[2 * dc + 1], pa[hf], v2, v3);
          }
        }
      }
    }
    }   
  }
  cp_async_wait<0>();
  __syncthreads();   
  if constexpr (LMAX == 1) {
    constexpr int SCR = 72;
    float* scratch = reinterpret_cast<float*>(stages);   
    {   
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float lsum = l_r[e];
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        float* wr = scratch + (warp * 8 + 2 * t4 + e) * SCR;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          *reinterpret_cast<float2*>(wr + cc * 16 + 2 * g) = make_float2(OT[cc][e], OT[cc][2 + e]);
        if (g == 0) { wr[64] = m_r[e]; wr[65] = lsum; }
      }
    }
    __syncthreads();
    cluster_wait_acquire();   
    {   
      const int rr = tid >> 4, cc = tid & 15;
      const int hh = rr >> 3, r = rr & 7;
      const float* base = scratch + ((hh * 4) * 8 + r) * SCR;
      float mw[4], M = -1e30f;
#pragma unroll
      for (int w = 0; w < 4; ++w) { mw[w] = base[w * 8 * SCR + 64]; M = fmaxf(M, mw[w]); }
      float l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = base + w * 8 * SCR;
        l += wr[65] * f;
        const float4 v = *reinterpret_cast<const float4*>(wr + cc * 4);
        o.x += v.x * f; o.y += v.y * f; o.z += v.z * f; o.w += v.w * f;
      }
      const int dst = rr / RPC, slot = rr - dst * RPC;
      const uint32_t base_s = mapa_u32(smem_u32(inbox) + (uint32_t)((rank * RPC + slot) * 68) * 4u, dst);
      const uint32_t mb = mapa_u32(smem_u32(&s_mbar), dst);
      st_async_f32x4(base_s + cc * 16, o, mb);
      if (cc == 0) st_async_f32x2(base_s + 64 * 4, M, l, mb);
    }
  } else {
    float ls0 = l_r[0], ls1 = l_r[1];
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1); ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2); ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
    const int rr0 = h * ROWS + mt * 16 + g, rr1 = rr0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      *reinterpret_cast<float2*>(rec + rr0 * 64 + n * 8 + 2 * t4) = make_float2(O[n][0], O[n][1]);
      *reinterpret_cast<float2*>(rec + rr1 * 64 + n * 8 + 2 * t4) = make_float2(O[n][2], O[n][3]);
    }
    if (t4 == 0) {
      rec[RT * 64 + rr0] = m_r[0]; rec[RT * 65 + rr0] = ls0;
      rec[RT * 64 + rr1] = m_r[1]; rec[RT * 65 + rr1] = ls1;
    }
  }
  if constexpr (LMAX == 8) cluster_sync();   
  float4 acc[NI];
  float M[NI], l[NI];
  const bool lvl1 = (ITEMS >= NT) || (tid < ITEMS);
  if (lvl1) {
    const uint32_t rec_s = smem_u32(rec);
    float mq[NI][CF_CS], lq[NI][CF_CS];
    float4 oq[NI][CF_CS];
    if constexpr (LMAX == 1) {
      mbar_wait_parity(smem_u32(&s_mbar), 0u);   
#pragma unroll
      for (int q = 0; q < CF_CS; ++q) {
        const float* srcq = inbox + (q * RPC + (it >> 4)) * 68;
        mq[0][q] = srcq[64];
        lq[0][q] = srcq[65];
        oq[0][q] = *reinterpret_cast<const float4*>(srcq + m_c * 4);
      }
    } else {
#pragma unroll
    for (int q = 0; q < CF_CS; ++q) {
      const uint32_t a = mapa_u32(rec_s, q);
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int rr = m_rr0 + 16 * i;
        mq[i][q] = ld_dsm_f32(a + (uint32_t)(RT * 64 + rr) * 4u);
        lq[i][q] = ld_dsm_f32(a + (uint32_t)(RT * 65 + rr) * 4u);
        oq[i][q] = ld_dsm_f32x4(a + (uint32_t)(rr * 64 + m_c * 4) * 4u);
      }
    }
    }
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      M[i] = mq[i][0];
#pragma unroll
      for (int q = 1; q < CF_CS; ++q) M[i] = fmaxf(M[i], mq[i][q]);
      acc[i] = make_float4(0.f, 0.f, 0.f, 0.f); l[i] = 0.f;
#pragma unroll
      for (int q = 0; q < CF_CS; ++q) {
        const float f = ex2(mq[i][q] - M[i]);
        l[i] += lq[i][q] * f;
        acc[i].x += oq[i][q].x * f; acc[i].y += oq[i][q].y * f; acc[i].z += oq[i][q].z * f; acc[i].w += oq[i][q].w * f;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < NI; ++i) { acc[i] = make_float4(0.f, 0.f, 0.f, 0.f); M[i] = -1e30f; l[i] = 0.f; }
  }
  if constexpr (LMAX == 8) cluster_arrive_release();
  if (k == 1) {
    if (lvl1) {
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int rr = m_rr0 + 16 * i;
        const int hh = rr / ROWS, hq = (rr % ROWS) / LMAX, j = rr % LMAX;
        cf_epilogue(p, acc[i], l[i], vscale, graw[i], j < L, (size_t)b * L + j, pair * 16 + hh * 8 + hq, m_c);
      }
    }
  } else {
    float* wsl = p.rec + ((size_t)(b * npairs + pair) * k + kc) * RECF;
    if (lvl1) {
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int rr = m_rr0 + 16 * i;
        *reinterpret_cast<float4*>(wsl + rr * 64 + m_c * 4) = acc[i];
        if (m_c == 0) { wsl[RT * 64 + rr] = M[i]; wsl[RT * 65 + rr] = l[i]; }
      }
    }
    __syncthreads();   
    if (tid == 0) {
      unsigned* tk = reinterpret_cast<unsigned*>(p.cnt) + ((size_t)(b * npairs + pair) * CF_CS + rank);
      const unsigned old = atom_inc_acqrel(tk, (unsigned)(k - 1));
      s_last = (old == (unsigned)(k - 1));
    }
    __syncthreads();
    if (s_last) {
      const float* w0 = p.rec + (size_t)(b * npairs + pair) * k * RECF;
      if constexpr (NG == 1) {
        float Mg[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int rr = m_rr0 + 16 * i;
          float mg = -1e30f;
          for (int q = m_c; q < k; q += 16) mg = fmaxf(mg, __ldcg(w0 + (size_t)q * RECF + RT * 64 + rr));
          mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 1));
          mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 2));
          mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 4));
          mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 8));
          Mg[i] = mg;
          acc[i] = make_float4(0.f, 0.f, 0.f, 0.f); l[i] = 0.f;
        }
        for (int q0 = 0; q0 < k; q0 += 8) {
          float mm[NI][8], ll[NI][8];
          float4 oo[NI][8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int q = q0 + j;
            const bool valid = q < k;
            const float* rk = w0 + (size_t)(valid ? q : 0) * RECF;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int rr = m_rr0 + 16 * i;
              mm[i][j] = valid ? __ldcg(rk + RT * 64 + rr) : -1e30f;
              ll[i][j] = valid ? __ldcg(rk + RT * 65 + rr) : 0.f;
              oo[i][j] = valid ? __ldcg(reinterpret_cast<const float4*>(rk + rr * 64 + m_c * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
#pragma unroll
          for (int i = 0; i < NI; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float f = ex2(mm[i][j] - Mg[i]);
              l[i] += ll[i][j] * f;
              acc[i].x += oo[i][j].x * f; acc[i].y += oo[i][j].y * f; acc[i].z += oo[i][j].z * f; acc[i].w += oo[i][j].w * f;
            }
          }
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int rr = m_rr0 + 16 * i;
          const int hh = rr / ROWS, hq = (rr % ROWS) / LMAX, j = rr % LMAX;
          cf_epilogue(p, acc[i], l[i], vscale, graw[i], j < L, (size_t)b * L + j, pair * 16 + hh * 8 + hq, m_c);
        }
      } else {
        const int rr = m_rr0;
        float Mx = -1e30f, lx = 0.f;
        float4 ax = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int FB = ROOM ? 4 : 8;   
        for (int q0 = grp; q0 < k; q0 += FB * NG) {
          float mm[FB], ll[FB];
          float4 oo[FB];
#pragma unroll
          for (int j = 0; j < FB; ++j) {
            const int q = q0 + NG * j;
            const bool valid = q < k;
            const float* rk = w0 + (size_t)(valid ? q : 0) * RECF;
            mm[j] = valid ? __ldcg(rk + RT * 64 + rr) : -1e30f;
            ll[j] = valid ? __ldcg(rk + RT * 65 + rr) : 0.f;
            oo[j] = valid ? __ldcg(reinterpret_cast<const float4*>(rk + rr * 64 + m_c * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
          float mb = mm[0];
#pragma unroll
          for (int j = 1; j < FB; ++j) mb = fmaxf(mb, mm[j]);
          const float Mn = fmaxf(Mx, mb);
          const float f0 = ex2(Mx - Mn);
          lx *= f0; ax.x *= f0; ax.y *= f0; ax.z *= f0; ax.w *= f0;
          Mx = Mn;
#pragma unroll
          for (int j = 0; j < FB; ++j) {
            const float f = ex2(mm[j] - Mx);
            lx += ll[j] * f;
            ax.x += oo[j].x * f; ax.y += oo[j].y * f; ax.z += oo[j].z * f; ax.w += oo[j].w * f;
          }
        }
        float* xe = xg + (grp * ITEMS + it) * 8;
        xe[0] = Mx; xe[1] = lx;
        *reinterpret_cast<float4*>(xe + 4) = ax;
        __syncthreads();
        if (grp == 0) {
          float Mg = -1e30f;
#pragma unroll
          for (int gq = 0; gq < NG; ++gq) Mg = fmaxf(Mg, xg[(gq * ITEMS + it) * 8]);
          float lt = 0.f;
          float4 at = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int gq = 0; gq < NG; ++gq) {
            const float* xr = xg + (gq * ITEMS + it) * 8;
            const float f = ex2(xr[0] - Mg);
            const float4 o4 = *reinterpret_cast<const float4*>(xr + 4);
            lt += xr[1] * f;
            at.x += o4.x * f; at.y += o4.y * f; at.z += o4.z * f; at.w += o4.w * f;
          }
          const int hh = rr / ROWS, hq = (rr % ROWS) / LMAX, j = rr % LMAX;
          cf_epilogue(p, at, lt, vscale, graw[0], j < L, (size_t)b * L + j, pair * 16 + hh * 8 + hq, m_c);
        }
      }
    }
  }
  if constexpr (LMAX == 8) cluster_wait_acquire();   
}
template <int LMAX, int STAGES, int CS, int OCC>
void cfull_attrs_t() {
  const size_t smem = (size_t)cfull_smem_bytes<LMAX, STAGES>();
  TORCH_CHECK(cudaFuncSetAttribute(cfull_kernel<LMAX, STAGES, CS, OCC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
              "cudaFuncSetAttribute (cfull, smem) failed");
}
template <int LMAX, int STAGES, int CS, int OCC>
void launch_cfull_t(const Params& p, cudaStream_t stream) {
  const size_t smem = (size_t)cfull_smem_bytes<LMAX, STAGES>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(p.B * p.G * CS), (unsigned)p.npairs, 1u);
  cfg.blockDim = dim3(NT, 1u, 1u);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)CS; attr[0].val.clusterDim.y = 1u; attr[0].val.clusterDim.z = 1u;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, cfull_kernel<LMAX, STAGES, CS, OCC>, p);
  TORCH_CHECK(e == cudaSuccess, "cfull_kernel launch failed: ", cudaGetErrorString(e));
}
template <int LMAX>
constexpr int64_t smem_bytes() {
  return (int64_t)3 * STAGE_BYTES + (2 * 8 * LMAX) * 64 + 2 * LMAX * 128 + (MAXB + 1) * 4 + NTS * SKEYS * 4;
}
template <int LMAX>
void launch_t(const Params& p, cudaStream_t stream) {
  const size_t smem = (size_t)smem_bytes<LMAX>();
  static bool attr_done = false;
  if (!attr_done) {
    TORCH_CHECK(cudaFuncSetAttribute(attn_kernel<LMAX, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
                "cudaFuncSetAttribute failed");
    attr_done = true;
  }
  dim3 grid((unsigned)p.G, (unsigned)p.npairs);
  attn_kernel<LMAX, 3><<<grid, NT, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_kernel launch failed");
}
template <int LMAX, int OCC, int NMT, int NTW = NT, int GM = 0, bool PAD = false>
void window_attrs_t() {
  const size_t smem = PAD ? (size_t)GM_SMEM_PAD : (size_t)window_smem_bytes<LMAX, NMT>();
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX, OCC, NMT, NTW, GM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
              "cudaFuncSetAttribute (window, smem) failed");
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX, OCC, NMT, NTW, GM>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
              "cudaFuncSetAttribute (window, non-portable) failed");
}
template <int LMAX, int OCC, int NMT, int NTW, bool PAD>
void launch_gm_t(const Params& p, cudaStream_t stream) {
  constexpr int MSP = (LMAX == 1) ? (NMT == 1 ? 2 : 1) : 8 / NMT;
  TORCH_CHECK(p.cs == ((NMT == 8 || LMAX == 1) ? 8 : 4), "the global-merge window kernel takes cs 4 (NMT 4) or 8 (NMT 8; q_len-1 singletons)");
  const size_t smem = PAD ? (size_t)GM_SMEM_PAD : (size_t)window_smem_bytes<LMAX, NMT>();
  dim3 grid((unsigned)(p.B * p.cs * MSP), (unsigned)p.npairs);
  window_kernel<LMAX, OCC, NMT, NTW, 1><<<grid, NTW, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "window_kernel (global merge) launch failed");
}
template <int LMAX, int OCC, int NMT, int NTW = NT>
void launch_cluster_t(const Params& p, cudaStream_t stream) {
  constexpr int MSP = (LMAX == 1) ? (NMT == 1 ? 2 : 1) : 8 / NMT;
  const size_t smem = (size_t)window_smem_bytes<LMAX, NMT>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(p.B * p.cs * MSP), (unsigned)p.npairs, 1u);
  cfg.blockDim = dim3(NTW, 1u, 1u);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)p.cs; attr[0].val.clusterDim.y = 1u; attr[0].val.clusterDim.z = 1u;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, window_kernel<LMAX, OCC, NMT, NTW>, p);
  TORCH_CHECK(e == cudaSuccess, "window_kernel launch failed: ", cudaGetErrorString(e));
}
struct MergeParams {
  const float* __restrict__ wm;
  const float* __restrict__ wl;
  const float* __restrict__ wacc;
  const uint16_t* __restrict__ qkv;
  uint16_t* __restrict__ out;
  const float* __restrict__ v_scale;
  int nsplit, hkv, hq, qkv_stride;
  float eps;
};
constexpr int GLM_RPB8_MAX = 16;   
template <int RPB>
__global__ void __launch_bounds__(NT) gl_merge_kernel(const MergeParams p) {
  static_assert(RPB == 1 || RPB == 8, "rows per CTA");
  constexpr int WPR = 8 / RPB;                   
  constexpr int LWPR = (WPR == 8) ? 3 : 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rw = warp >> LWPR;                   
  const int wq = warp & (WPR - 1);               
  const int bh = blockIdx.x / (64 / RPB), rg = blockIdx.x - bh * (64 / RPB);
  const int row = rg * RPB + rw;
  const int b = bh / p.hkv, h = bh - b * p.hkv;
  const int qh = h * 8 + (row >> 3), j = row & 7;
  const size_t tok = (size_t)b * 8 + j;
  const uint32_t graw = *reinterpret_cast<const uint32_t*>(p.qkv + tok * p.qkv_stride + (size_t)(p.hq + 2 * p.hkv + qh) * 64 + 2 * lane);
  const float vscale = *p.v_scale;
  const int spw = (p.nsplit + WPR - 1) / WPR;
  const int s0 = wq * spw, s1 = min(s0 + spw, p.nsplit);
  const size_t base = (size_t)bh * p.nsplit;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float M = -1e30f, l = 0.f, ox = 0.f, oy = 0.f;
  constexpr int GLB = 16;   
  for (int q0 = s0; q0 < s1; q0 += GLB) {
    float mm[GLB], ll[GLB];
    float2 oo[GLB];
#pragma unroll
    for (int i = 0; i < GLB; ++i) {
      const int q = q0 + i;
      const bool ok = q < s1;
      const size_t slot = base + (ok ? q : s0);
      mm[i] = ok ? __ldcg(p.wm + slot * 64 + row) : -1e30f;
      ll[i] = ok ? __ldcg(p.wl + slot * 64 + row) : 0.f;
      oo[i] = ok ? __ldcg(reinterpret_cast<const float2*>(p.wacc + slot * 4096 + row * 64 + 2 * lane)) : make_float2(0.f, 0.f);
    }
    float mb = mm[0];
#pragma unroll
    for (int i = 1; i < GLB; ++i) mb = fmaxf(mb, mm[i]);
    const float Mn = fmaxf(M, mb);
    const float f0 = ex2(M - Mn);
    l *= f0; ox *= f0; oy *= f0; M = Mn;
#pragma unroll
    for (int i = 0; i < GLB; ++i) {
      const float f = ex2(mm[i] - M);
      l += ll[i] * f; ox += oo[i].x * f; oy += oo[i].y * f;
    }
  }
  if constexpr (WPR > 1) {
    __shared__ float sm[8], sl[8];
    __shared__ float2 so[8][32];
    if (lane == 0) { sm[warp] = M; sl[warp] = l; }
    so[warp][lane] = make_float2(ox, oy);
    __syncthreads();
    if (warp != 0) return;
    M = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, sm[w]);
    l = 0.f; ox = 0.f; oy = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float f = ex2(sm[w] - M);
      const float2 v = so[w][lane];
      l += sl[w] * f; ox += v.x * f; oy += v.y * f;
    }
  }
  const float inv = __fdividef(vscale, l);
  float v0 = ox * inv, v1 = oy * inv;
  float ss = v0 * v0 + v1 * v1;
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  ss += __shfl_xor_sync(0xffffffffu, ss, 16);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
  const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
  v0 = v0 * rstd * __fdividef(1.0f, 1.0f + ex2(-g0 * 1.4426950408889634f));
  v1 = v1 * rstd * __fdividef(1.0f, 1.0f + ex2(-g1 * 1.4426950408889634f));
  *reinterpret_cast<uint32_t*>(p.out + tok * (size_t)(p.hq * 64) + (size_t)qh * 64 + 2 * lane) = f32x2_to_bf16x2(v0, v1);
}
}  
void gl_merge(torch::Tensor wm, torch::Tensor wl, torch::Tensor wacc, torch::Tensor qkv, torch::Tensor out,
              torch::Tensor v_scale, int64_t nsplit, int64_t hkv, int64_t hq, double eps) {
  MergeParams p;
  p.wm = wm.data_ptr<float>();
  p.wl = wl.data_ptr<float>();
  p.wacc = wacc.data_ptr<float>();
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.v_scale = v_scale.data_ptr<float>();
  p.nsplit = (int)nsplit; p.hkv = (int)hkv; p.hq = (int)hq;
  p.qkv_stride = (int)qkv.stride(0);
  p.eps = (float)eps;
  const int B = (int)out.size(0);
  TORCH_CHECK(out.size(1) == 8 && hq == 8 * hkv && nsplit >= 1, "gl_merge: q_len 8, 8 q heads per kv head");
  TORCH_CHECK(wm.size(0) == B * hkv * nsplit && wacc.size(1) == 64 && wacc.size(2) == 64, "gl_merge: record shapes");
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(NT, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t e;
  if (nsplit <= GLM_RPB8_MAX) { cfg.gridDim = dim3((unsigned)(B * hkv * 8), 1u, 1u); e = cudaLaunchKernelEx(&cfg, gl_merge_kernel<8>, p); }
  else { cfg.gridDim = dim3((unsigned)(B * hkv * 64), 1u, 1u); e = cudaLaunchKernelEx(&cfg, gl_merge_kernel<1>, p); }
  TORCH_CHECK(e == cudaSuccess, "gl_merge launch failed: ", cudaGetErrorString(e));
}
int64_t record_floats(int64_t L) { return (L == 1 ? 16 : 128) * 66; }
void init_attrs() { window_attrs_t<1, 2, 2>(); window_attrs_t<1, 2, 2, 256, 1>(); window_attrs_t<1, 3, 2>(); window_attrs_t<1, 2, 1>(); window_attrs_t<8, 2, 1>(); window_attrs_t<8, 2, 4>();
                    window_attrs_t<8, 1, 4, 512>(); window_attrs_t<8, 1, 2, 512>();
                    window_attrs_t<8, 1, 4, 256, 1, true>(); window_attrs_t<8, 1, 4, 512, 1>(); window_attrs_t<8, 2, 4, 256, 1>();
                    window_attrs_t<8, 1, 8, 512, 1>(); window_attrs_t<8, 2, 8, 256, 1>();
                    cfull_attrs_t<1, 3, 4, 2>(); cfull_attrs_t<1, 2, 8, 3>(); cfull_attrs_t<1, 3, 8, 2>(); cfull_attrs_t<8, CF_STAGES8, 4, 2>(); cfull_attrs_t<8, CF_STAGES8, 8, 2>(); }
void launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor table,
            torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
            int64_t G, int64_t cs, int64_t group, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift,
            int64_t window, int64_t rope, double scale_base, double eps, int64_t nmt, int64_t cfull) {
  Params p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.table = table.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.cnt = cnt.data_ptr<int>();
  p.B = (int)seq_lens.size(0);
  p.L = (int)L;
  p.G = (int)G;
  p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.npairs = (int)(Hkv / 2);
  p.qkv_stride = (int)qkv.stride(0);
  p.table_stride = (int)table.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  p.page_shift = (int)page_shift;
  p.window = (int)window;
  p.rope = (int)rope;
  p.cs = (int)cs;
  p.group = (int)group;
  p.scale_base = (float)scale_base;
  p.eps = (float)eps;
  const int64_t RECF = record_floats(L);
  p.rec = ws.data_ptr<float>();
  p.grec = p.rec + (size_t)(G + p.B) * p.npairs * RECF;
  TORCH_CHECK(p.B <= MAXB, "batch too large for the CUDA path");
  TORCH_CHECK(L >= 1 && L <= 8, "q_len out of range for the CUDA path");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (cfull) {
    TORCH_CHECK(G >= 1 && G <= 66, "cfull: clusters per request in 1..66");
    TORCH_CHECK(cs == 4 || cs == 8, "cfull: cluster size 4 or 8");
    if (L == 1) {
      if (cs == 8) { if (cfull == 2) launch_cfull_t<1, 3, 8, 2>(p, stream); else launch_cfull_t<1, 2, 8, 3>(p, stream); }
      else launch_cfull_t<1, 3, 4, 2>(p, stream);
    }
    else if (cs == 4) launch_cfull_t<8, CF_STAGES8, 4, 2>(p, stream);
    else launch_cfull_t<8, CF_STAGES8, 8, 2>(p, stream);
    return;
  }
  if (cs > 0) {
    TORCH_CHECK(cs == 4 || cs == 8 || cs == 16 || (cs == 9 && L > 1 && nmt == 1), "cluster size must be 4, 8 or 16 (9 on the q_len-8 NMT-1 cluster kernel)");
    TORCH_CHECK((window + L - 1 + cs - 1) / cs <= (L == 1 ? 256 : ((nmt == 1 || nmt == 58 || nmt == 68) ? 288 : 576)), "window too large for the window kernel");
    const bool occ3 = (L == 1) && (p.B * p.cs * p.npairs > 240);
    if (L == 1) {
      if (nmt == 22) { TORCH_CHECK(cs == 8, "the q_len-1 singleton window kernel takes cs 8"); launch_gm_t<1, 2, 2, 256, false>(p, stream); return; }
      if (nmt == 1) { TORCH_CHECK(cs == 16, "the HALF q_len-1 window kernel takes cs 16"); launch_cluster_t<1, 2, 1>(p, stream); }   
      else if (occ3) launch_cluster_t<1, 3, 2>(p, stream); else launch_cluster_t<1, 2, 2>(p, stream);
    }
    else {
      TORCH_CHECK(nmt == 1 || nmt == 4 || nmt == 14 || nmt == 12 || nmt == 24 || nmt == 34 || nmt == 44 || nmt == 58 || nmt == 68, "nmt code at q_len 8");
      if (nmt == 68) { launch_gm_t<8, 1, 8, 512, false>(p, stream); return; }   
      if (nmt == 58) { launch_gm_t<8, 2, 8, 256, false>(p, stream); return; }   
      if (nmt == 24) { launch_gm_t<8, 1, 4, 256, true>(p, stream); return; }    
      if (nmt == 34) { launch_gm_t<8, 1, 4, 512, false>(p, stream); return; }   
      if (nmt == 44) { launch_gm_t<8, 2, 4, 256, false>(p, stream); return; }   
      if (nmt == 1) launch_cluster_t<8, 2, 1>(p, stream);
      else if (nmt == 4) launch_cluster_t<8, 2, 4>(p, stream);
      else if (nmt == 14) launch_cluster_t<8, 1, 4, 512>(p, stream);   
      else launch_cluster_t<8, 1, 2, 512>(p, stream);                    
    }
  } else {
    if (L == 1) launch_t<1>(p, stream); else launch_t<8>(p, stream);
  }
}
std::vector<int64_t> kernel_attrs(int64_t L, int64_t cluster) {
  cudaFuncAttributes a;
  int nb = 0;
  int smem = (int)(L == 1 ? smem_bytes<1>() : smem_bytes<8>());
  if (cluster) {
    if (L == 1) { smem = (int)window_smem_bytes<1, 2>();
                  TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<1, 3, 2>) == cudaSuccess, "attrs");
                  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<1, 3, 2>, NT, smem); }
    else if (cluster == 1) { smem = (int)window_smem_bytes<8, 1>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 2, 1>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 2, 1>, NT, smem); }
    else if (cluster == 3) { smem = (int)cfull_smem_bytes<8, CF_STAGES8>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, cfull_kernel<8, CF_STAGES8, 4, 2>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, cfull_kernel<8, CF_STAGES8, 4, 2>, NT, smem); }
    else if (cluster == 4) { smem = (int)cfull_smem_bytes<1, 3>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, cfull_kernel<1, 3, 4, 2>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, cfull_kernel<1, 3, 4, 2>, NT, smem); }
    else if (cluster == 5) { smem = (int)cfull_smem_bytes<1, 2>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, cfull_kernel<1, 2, 8, 3>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, cfull_kernel<1, 2, 8, 3>, NT, smem); }
    else if (cluster == 6) { smem = (int)window_smem_bytes<8, 4>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 1, 4, 512>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 1, 4, 512>, 512, smem); }
    else if (cluster == 8) { smem = (int)GM_SMEM_PAD;
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 1, 4, 256, 1>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 1, 4, 256, 1>, 256, smem); }
    else if (cluster == 9) { smem = (int)window_smem_bytes<8, 4>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 1, 4, 512, 1>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 1, 4, 512, 1>, 512, smem); }
    else if (cluster == 10) { smem = (int)window_smem_bytes<8, 4>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 2, 4, 256, 1>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 2, 4, 256, 1>, 256, smem); }
    else if (cluster == 7) { smem = (int)window_smem_bytes<8, 2>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 1, 2, 512>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 1, 2, 512>, 512, smem); }
    else { smem = (int)window_smem_bytes<8, 4>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 2, 4>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8, 2, 4>, NT, smem); }
  } else {
    if (L == 1) { TORCH_CHECK(cudaFuncGetAttributes(&a, attn_kernel<1, 3>) == cudaSuccess, "attrs");
                  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, attn_kernel<1, 3>, NT, smem); }
    else { TORCH_CHECK(cudaFuncGetAttributes(&a, attn_kernel<8, 3>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, attn_kernel<8, 3>, NT, smem); }
  }
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)a.maxThreadsPerBlock,
          (int64_t)smem, (int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch);
  m.def("gl_merge", &gl_merge);
  m.def("init_attrs", &init_attrs);
  m.def("record_floats", &record_floats);
  m.def("kernel_attrs", &kernel_attrs);
}
"""
def _build_c3cs():
    _t0 = time.time()
    ext = load_inline(
        name="okc_attn_c3cs_c66f_r11", cpp_sources="", cuda_sources=CUDA_SRC, functions=None, with_cuda=True,
        verbose=True, build_directory=tempfile.mkdtemp(prefix="okc_attn_"),
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode", "arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", "-DNDEBUG", "-Xptxas", "-v"],
    )
    return ext
_build_async('c3cs', _build_c3cs)
_SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132
G_CAP = 2 * _SM_COUNT
CUDA_SLIDING = True
CUDA_L1_SINGLETON = True   
CUDA_L1_SINGLETON_B32 = True   
CUDA_L1_SINGLETON_B16 = True   
CUDA_L1_HALF_MAX_BP = 4   
CUDA_B1_L8_CS = 9   
CUDA_B1_L8_CS8 = True   
CUDA_L8_NMT1_MAX = 4   
CUDA_L8_NT512 = False      
CUDA_L8_B1_NMT2 = False   
CUDA_L8_NMT2_MAX_BP = 2
CUDA_L8_GM_SMALL = 34   
CUDA_L8_GM_MIN_CTAS = 120  
CUDA_L8_GM_LARGE = 0   
def _inv_freq(theta: float, d: int, device) -> torch.Tensor:
    key = (theta, d, str(device))
    if key not in _INV_FREQ:
        
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _INV_FREQ[key]


def _cuda_counters(device) -> torch.Tensor:
    key = str(device)
    if key not in _CUDA_COUNTERS:
        _CUDA_COUNTERS[key] = torch.zeros(C_MAXB * (C_MAXG + 1) * 8, dtype=torch.int32, device=device)
    return _CUDA_COUNTERS[key]


def _cf_tickets(device) -> torch.Tensor:
    key = str(device)
    if key not in _CF_TICKETS:
        _CF_TICKETS[key] = torch.zeros(CF_TICKETS, dtype=torch.int32, device=device)
    return _CF_TICKETS[key]
def _cf_clusters(batch: int, t_max: int, length: int) -> tuple[int, int]:
    if batch == 1 and length == 1:
        if CF_B1_MODE == 1:
            return max(1, min(30, -(-t_max // 2672))), 8
        return max(1, min(49, -(-t_max // 2048))), 8
    cs = 4
    if batch == 1:
        return max(1, min(66, -(-t_max // 1216))), cs
    if batch <= 16:
        
        return max(1, min(62, 248 // (cs * batch))), cs
    n = 512 if batch <= 32 else 528
    return max(1, min(64, round(n / (cs * batch)))), cs

def _cuda_ok(cfg) -> bool:
    page, length = cfg["page_size"], cfg["q_len"]
    l8_ok = (CUDA_L8_SLIDING and cfg["batch"] <= CUDA_L8_SLIDING_MAX_B) if cfg["window"] else CUDA_L8_FULL
    return (1 <= length <= 8 and (length == 1 or l8_ok) and cfg["head_dim"] == 64
            and cfg["num_kv_heads"] % 2 == 0 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and cfg["num_kv_heads"] <= 16 and page >= 1 and (page & (page - 1)) == 0
            and cfg["batch"] <= C_MAXB
            and (cfg["window"] == 0 or (CUDA_SLIDING and cfg["window"] + length - 1 <= (8 * 256 if length == 1 else 4 * 576))))


def _cuda_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page, window = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"],
                                cfg["window"])
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    table = data["page_table"]
    max_keys = table.shape[1] * page
    if window:
        max_keys = min(max_keys, window + length - 1)
    t_max = batch * max_keys
    npairs = hkv // 2
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    if not window and ((length == 1 and CUDA_L1_FULL_CF and batch <= CUDA_L1_CF_MAX_B) or (length > 1 and CUDA_L8_FULL)):
        
        k, cs = _cf_clusters(batch, t_max, length)
        ws = torch.empty(batch * npairs * k * _recf(length), dtype=torch.float32, device=device)
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
        _ext.launch(
            qkv, data["seq_lens"], data["cache_loc"], table, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], invf, out, ws, _cf_tickets(device),
            k, cs, 0, length, hq, hkv, page.bit_length() - 1, window, 1 if theta else 0,
            cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS, 2,
            2 if (batch == 1 and length == 1 and CF_B1_MODE == 1) else 1,
        )
        return out
    if window:
        
        
        
        if length == 1:
            cs = 16 if batch * npairs <= 8 else 8
            nmt = 2
            if batch * npairs <= CUDA_L1_HALF_MAX_BP:
                nmt, cs = 1, 16   
            elif CUDA_L1_SINGLETON and cs == 8 and ((CUDA_L1_SINGLETON_B16 and batch * npairs > 15 and batch * cs * npairs <= _SM_COUNT)
                                                    or 240 < batch * cs * npairs <= 2 * _SM_COUNT):
                nmt = 22   
                           
        else:
            
            
            nmt = 1 if batch * npairs <= CUDA_L8_NMT1_MAX else 4
            
            
            cs = ((CUDA_B1_L8_CS if (CUDA_B1_L8_CS8 and batch == 1) else 16) if batch * npairs * 8 <= 8 else 8) if nmt == 1 else 4
            if nmt == 4 and CUDA_L8_NT512 and batch * cs * 2 * npairs <= _SM_COUNT:
                nmt = 14   
            if CUDA_L8_B1_NMT2 and batch * npairs <= CUDA_L8_NMT2_MAX_BP:
                nmt, cs = 12, 16   
            if nmt == 4:
                ncta = batch * cs * 2 * npairs
                gm = (CUDA_L8_GM_SMALL if ncta >= CUDA_L8_GM_MIN_CTAS else 0) if ncta <= _SM_COUNT else CUDA_L8_GM_LARGE
                if gm:
                    nmt = gm
                    if gm in (58, 68):
                        cs = 8   
        g, group = 0, 0
        if length > 1 and nmt >= 20:
            
            ws = torch.empty(batch * npairs * cs * 128 * 68, dtype=torch.float32, device=device)   
        elif length == 1 and nmt == 22:
            
            ws = torch.empty(batch * npairs * 8 * 16 * 68, dtype=torch.float32, device=device)
        else:
            ws = torch.empty(16, dtype=torch.float32, device=device)
    else:
        cs, nmt = 0, 2
        g = max(1, min(G_CAP, -(-t_max // C_SKEYS)))
        
        
        group = 16 if (length > 1 or batch <= 4) else 32
        ws = torch.empty(((g + batch) + batch * C_MAXG) * npairs * _recf(length), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _ext.launch(
        qkv, data["seq_lens"], data["cache_loc"], table, data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], invf, out, ws,
        _cf_tickets(device) if (window and ((length > 1 and nmt >= 20) or (length == 1 and nmt == 22))) else _cuda_counters(device),
        g, cs, group, length, hq, hkv, page.bit_length() - 1, window, 1 if theta else 0,
        cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS, nmt, 0,
    )
    return out
def _warm_cuda():
    
    if not torch.cuda.is_available():
        return
    _ext.init_attrs()   
    device = torch.device("cuda")
    for bsz, length, window, theta, seq in ((1, 1, 0, 0.0, 64), (1, 1, 2048, 500000.0, 64), (1, 8, 0, 0.0, 64), (1, 8, 2048, 500000.0, 64),
                                            (1, 1, 0, 0.0, 4096), (2, 1, 0, 0.0, 64), (1, 8, 0, 0.0, 4096), (1, 3, 0, 0.0, 300)):
        hq, hkv, d = 16, 2, 64
        rows = seq + 8
        qkv = torch.randn((bsz, length, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        table = torch.arange(bsz * rows, dtype=torch.int32, device=device).view(bsz, rows)
        pos = torch.arange(seq, seq + length, dtype=torch.int64, device=device).repeat(bsz)
        cache_loc = (torch.arange(bsz, dtype=torch.int64, device=device).repeat_interleave(length) * rows + pos)
        data = {
            "qkv": qkv, "positions": pos, "cache_loc": cache_loc,
            "cache_seqlens": torch.full((bsz,), seq + length, dtype=torch.int32, device=device),
            "cu_seqlens_q": torch.arange(0, bsz * length + 1, length, dtype=torch.int32, device=device), "scheduler_metadata": None,
            "k_cache": kc, "v_cache": vc, "k_scale": torch.tensor(1.0, device=device),
            "v_scale": torch.tensor(1.0, device=device), "page_table": table,
            "seq_lens": torch.full((bsz,), seq, dtype=torch.int32, device=device),
            "config": {"batch": bsz, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                       "page_size": 1, "window": window, "rope_theta": theta,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
        }
        _cuda_forward(data, data["config"])
    for nsplit in (4, 128):   
        slots = 2 * nsplit
        wm = torch.zeros((slots, 64), device=device)
        wl = torch.ones((slots, 64), device=device)
        wacc = torch.randn((slots, 64, 64), device=device)
        qkv = torch.randn((8, (2 * 16 + 2 * 2) * 64), device=device).to(torch.bfloat16)
        out = torch.empty((1, 8, 16 * 64), dtype=torch.bfloat16, device=device)
        _ext.gl_merge(wm, wl, wacc, qkv, out, torch.tensor(1.0, device=device), nsplit, 2, 16, RMS_EPS)
    torch.cuda.synchronize()
    
    





C4_L1 = True
C4_L1_MIN_BATCH = 9
C4_L1_MAXB = 256
_C4_TICKETS = {}

C4_L1_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>
#define L1_NCW 4
#define L1_SUBUNROLL 2
#define L1_MERGE2 1
#define L1_PDLMERGE 1













#include <type_traits>
#ifndef L1_SETMAXNREG
#define L1_SETMAXNREG 0      
#endif
#ifndef L1_SUBUNROLL
#define L1_SUBUNROLL 2       
#endif
#ifndef L1_QA_RELOAD
#define L1_QA_RELOAD 0       
#endif
#ifndef L1_STAMP
#define L1_STAMP 0           
#endif
#ifndef L1_NOMERGE
#define L1_NOMERGE 0         
#endif
#ifndef L1_NOCONS
#define L1_NOCONS 0          
#endif
#ifndef L1_MERGE2
#define L1_MERGE2 0          
#endif
#ifndef L1_MB
#define L1_MB 8
#endif
#ifndef L1_STAGEWISE
#define L1_STAGEWISE 0       
#endif
#ifndef L1_REC2
#define L1_REC2 0            
#endif
#ifndef L1_CB
#define L1_CB 0              
#endif
#ifndef L1_GATEPRE
#define L1_GATEPRE 0         
#endif
#ifndef L1_EDGESPLIT
#define L1_EDGESPLIT 0       
#endif
#ifndef L1_PAIRSM
#define L1_PAIRSM 0          
#endif
#ifndef L1_PDLMERGE
#define L1_PDLMERGE 0        
#endif
#ifndef L1_PMB
#define L1_PMB 20            
#endif
#ifndef L1_NCW
#define L1_NCW 8             
#endif
namespace c4 {
#if L1_STAMP
__device__ long long* g_dbg = nullptr;
constexpr int DBG_PER_CTA = 384;   
constexpr int DBG_NST = 48;
constexpr int DBG_NRQ = 4;
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(idx, val) do { if (g_dbg != nullptr) g_dbg[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * DBG_PER_CTA + (idx)] = (long long)(val); } while (0)
#else
#define STAMP(idx, val) do {} while (0)
#endif
constexpr int SKEYS = 128;
constexpr int ROWB = 128;
constexpr int POOL_BYTES = SKEYS * ROWB;
constexpr int STAGE_BYTES = 2 * POOL_BYTES;
constexpr int MAXB = 256;
constexpr int NPW = 4;
constexpr int NCW = L1_NCW;
constexpr int NT = 32 * (NPW + NCW);     
constexpr int NCT = 32 * NCW;            
constexpr int STAGES = 3;
constexpr int PLA = 2;
constexpr int RPW = SKEYS / NPW;         
constexpr int NI = RPW / 4;              
constexpr int WPH = NCW / 2;             
constexpr int KPW = SKEYS / WPH;         
constexpr int NSUB = KPW / 16;           
constexpr int RT = 16;                   
constexpr int RECF = RT * 66;
constexpr int SCR = 68;                  
constexpr int BAR_CONS = 1;              
constexpr int NSCR = L1_REC2 ? NCW : WPH;  
struct L1Params {
  const uint16_t* __restrict__ qkv;
  const int* __restrict__ seq_lens;
  const int64_t* __restrict__ cache_loc;
  const int* __restrict__ table;
  uint8_t* __restrict__ kc;
  uint8_t* __restrict__ vc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  uint16_t* __restrict__ out;
  float* __restrict__ rec;
  int* __restrict__ cnt;
  int B, G, Hq, Hkv, npairs, qkv_stride, table_stride, row_bytes, page_shift;
  float scale_base, eps;
};
constexpr int64_t smem_bytes() {
  return (int64_t)STAGES * STAGE_BYTES + RT * 64 + 2 * 128 + NSCR * 8 * SCR * 4 + (MAXB + 1) * 4 + 16 * 4 + 4 + 16 + 2 * STAGES * 8 + 16;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t mbar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nC4W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra C4W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t movm_t(uint32_t a) {   
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3_top(float& c0, float& c1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
               : "+f"(c0), "+f"(c1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void mma_f16_top(float& c0, float& c1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
               : "+f"(c0), "+f"(c1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(d) : "r"(a), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  unsigned short s = (unsigned short)v; uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo, float hi) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo)); return (uint32_t)d;
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float* x) {
  uint2 r;
  r.x = pack_e4m3x2(x[0], x[1]) | (pack_e4m3x2(x[2], x[3]) << 16);
  r.y = pack_e4m3x2(x[4], x[5]) | (pack_e4m3x2(x[6], x[7]) << 16);
  return r;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ void rms8(float* x, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
}
__global__ void __launch_bounds__(NT, 2) l1_kernel(const L1Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* q8 = smem + STAGES * STAGE_BYTES;                       
  uint8_t* stashK = q8 + RT * 64;                                  
  uint8_t* stashV = stashK + 128;                                  
  float* scratch = reinterpret_cast<float*>(stashV + 128);         
  int* Ps = reinterpret_cast<int*>(scratch + NSCR * 8 * SCR);      
  int* s_wsum = Ps + (MAXB + 1);                                   
  volatile int* s_flag = s_wsum + 16;
  const uint32_t mbar0 = (smem_u32(s_wsum + 17) + 15u) & ~15u;     
  auto MB_FULL = [&](int slot) { return mbar0 + 8u * (uint32_t)slot; };
  auto MB_EMPTY = [&](int slot) { return mbar0 + 8u * (uint32_t)(STAGES + slot); };
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int B = p.B;
  const int ci = blockIdx.x, pair = blockIdx.y, npairs = p.npairs;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float scale2 = p.scale_base * kscale;
  const int ps = p.page_shift, pmask = (1 << ps) - 1;
  if (tid == 0) {
    STAMP(0, gtimer());
    for (int s = 0; s < STAGES; ++s) { mbar_init(MB_FULL(s), 32u * NPW); mbar_init(MB_EMPTY(s), (uint32_t)NCW); }
    fence_mbar_init();
  }
  int base = 0;
  for (int c0 = 0; c0 < B; c0 += NT) {
    const int b = c0 + tid;
    int len = 0;
    if (b < B) len = p.seq_lens[b] + 1;
    int x = len;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_wsum[warp] = x;
    __syncthreads();
    int woff = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < NT / 32; ++w) { const int v = s_wsum[w]; tot += v; if (w < warp) woff += v; }
    if (b < B) Ps[b] = base + woff + x - len;
    base += tot;
    __syncthreads();
  }
  const int T = base;
  if (tid == 0) Ps[B] = T;
  __syncthreads();
  const int Gd = min(p.G, T);
  if (ci >= Gd) return;
#if L1_CB
  const int64_t Qt = (int64_t)T + (int64_t)L1_CB * B;
  auto key_of = [&](int64_t x) -> int {
    int lo = 0, hi = B;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((int64_t)Ps[mid] + (int64_t)L1_CB * mid <= x) lo = mid; else hi = mid; }
    const int64_t off = x - ((int64_t)Ps[lo] + (int64_t)L1_CB * lo);
    const int len = Ps[lo + 1] - Ps[lo];
    return Ps[lo] + (int)min(off, (int64_t)len);
  };
  const int kbeg = key_of(((int64_t)ci * Qt) / Gd);
  const int kend = (ci + 1 == Gd) ? T : key_of(((int64_t)(ci + 1) * Qt) / Gd);
  if (kbeg >= kend) return;   
  int b0;
  {
    int lo = 0, hi = B;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (Ps[mid] <= kbeg) lo = mid; else hi = mid; }
    b0 = lo;
  }
#else
  const int kbeg = (int)(((int64_t)ci * T) / Gd);
  const int kend = (int)(((int64_t)(ci + 1) * T) / Gd);
  int b0;
  {
    int lo = 0, hi = B;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (Ps[mid] <= kbeg) lo = mid; else hi = mid; }
    b0 = lo;
  }
#endif
  if (tid == 0) STAMP(1, gtimer());
#if L1_PDLMERGE
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   
#endif
  int gs = 0;   
  if (warp < NPW) {
#if L1_SETMAXNREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
#endif
    const int pw = warp;
    const int ch = lane & 7, r0 = lane >> 3;
    const uint32_t wbase = (uint32_t)pw * RPW * ROWB;
    const uint32_t dst_e = (uint32_t)(r0 * ROWB + ((ch ^ r0) << 4));
    const uint32_t dst_o = (uint32_t)((r0 + 4) * ROWB + ((ch ^ (r0 + 4)) << 4));
    const uint8_t* kc = p.kc + (size_t)pair * 128;
    const uint8_t* vc = p.vc + (size_t)pair * 128;
    const int tmax = p.table_stride - 1;
    for (int b = b0; b < B && Ps[b] < kend; ++b) {
      const int seq = p.seq_lens[b];
      const int Pb = Ps[b], Pb1 = Ps[b + 1];
      const int klo = max(kbeg, Pb) - Pb;
      const int khi = min(kend, Pb1) - Pb;
      const int kcached = min(khi, seq);
      const int nst = (khi - klo + SKEYS - 1) / SKEYS;
      const int* tab = p.table + (size_t)b * p.table_stride;
      int pq[PLA];
      auto load_pid = [&](int s) -> int {
        const int t = min(klo + s * SKEYS + pw * RPW + lane, kcached - 1);
        return __ldg(tab + min(max(t, 0) >> ps, tmax));
      };
#pragma unroll
      for (int k = 0; k < PLA; ++k) pq[k] = load_pid(k);
      for (int s = 0; s < nst; ++s, ++gs) {
        const int slot = gs % STAGES;
#if L1_STAMP
        const bool stp = (pw == 0) && (lane == 0) && (gs < DBG_NST);
        if (stp) STAMP(8 + 3 * gs, clock64());
#endif
        if (gs >= STAGES) mbar_wait(MB_EMPTY(slot), (uint32_t)((gs / STAGES) - 1) & 1u);
#if L1_STAMP
        if (stp) STAMP(9 + 3 * gs, clock64());
#endif
        const uint32_t sbase = smem_u32(stages + slot * STAGE_BYTES);
        const int t0 = klo + s * SKEYS + pw * RPW;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int j = r0 + 4 * i;
          const int pid = __shfl_sync(0xffffffffu, pq[0], j);
          const int t = t0 + j;
          const bool valid = t < kcached;
          const int64_t rowi = valid ? ((ps == 0) ? (int64_t)pid : (((int64_t)pid << ps) | (t & pmask))) : 0;
          const size_t goff = (size_t)rowi * p.row_bytes + ch * 16;
          const uint32_t dst = sbase + wbase + ((i & 1) ? dst_o : dst_e) + (uint32_t)(i >> 1) * (8 * ROWB);
          cp_async_16(dst, kc + goff, valid ? 16 : 0);
          cp_async_16(dst + POOL_BYTES, vc + goff, valid ? 16 : 0);
        }
        cp_async_mbar_arrive_noinc(MB_FULL(slot));
#if L1_STAMP
        if (stp) STAMP(10 + 3 * gs, clock64());
#endif
#pragma unroll
        for (int k = 0; k + 1 < PLA; ++k) pq[k] = pq[k + 1];
        pq[PLA - 1] = load_pid(s + PLA);
      }
    }
    cp_async_wait_all();
    if (pw == 0 && lane == 0) STAMP(2, gtimer());
    return;
  }
#if L1_SETMAXNREG
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(L1_SETMAXNREG) : "memory");
#endif
  const int ct = tid - 32 * NPW;          
  const int cw = warp - NPW;              
  const int h = cw / WPH;                 
  const int kb = cw % WPH;                
  const int g = lane >> 2, t4 = lane & 3;
  const int d8 = (ct & 7) * 8;
  const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
#if L1_STAMP
  const bool stc = (cw == 0) && (lane == 0);
  int rq = 0;
#endif
  for (int b = b0; b < B && Ps[b] < kend; ++b) {
#if L1_STAMP
    const bool str = stc && (rq < DBG_NRQ);
    const int rqb = 296 + 8 * rq;
    if (str) STAMP(rqb + 0, clock64());
#endif
    const int seq = p.seq_lens[b];
    const int Pb = Ps[b], Pb1 = Ps[b + 1];
    const int klo = max(kbeg, Pb) - Pb;
    const int khi = min(kend, Pb1) - Pb;
    const int nst = (khi - klo + SKEYS - 1) / SKEYS;
    const bool own_new = (seq >= klo) && (seq < khi);     
    const int t_stash = own_new ? seq : -1;
    static_assert(NCT >= 128, "consumer threads");
    if (ct < 128) {
      const int r = ct >> 3, hh = r >> 3, hq = r & 7;
      const uint4 qraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)b * p.qkv_stride + (size_t)(pair * 16 + hh * 8 + hq) * 64 + d8);
      float x[8];
      bf16x8_to_f32(qraw, x);
      rms8(x, p.eps);
      *reinterpret_cast<uint2*>(q8 + r * 64 + d8) = pack_e4m3x8(x);
    }
    if (ct >= NCT - 16) {   
      const int hk = (ct - (NCT - 16)) >> 3;
      if (own_new) {
        const uint16_t* row = p.qkv + (size_t)b * p.qkv_stride;
        const uint4 kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hk) * 64 + d8);
        const uint4 vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hk) * 64 + d8);
        const int64_t loc = p.cache_loc[b];
        const size_t goff = (size_t)loc * p.row_bytes + (size_t)pair * 128 + hk * 64 + d8;
        float x[8];
        bf16x8_to_f32(kraw, x);
        rms8(x, p.eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= rk;
        const uint2 kq = pack_e4m3x8(x);
        *reinterpret_cast<uint2*>(p.kc + goff) = kq;
        *reinterpret_cast<uint2*>(stashK + hk * 64 + d8) = kq;
        bf16x8_to_f32(vraw, x);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= rv;
        const uint2 vq = pack_e4m3x8(x);
        *reinterpret_cast<uint2*>(p.vc + goff) = vq;
        *reinterpret_cast<uint2*>(stashV + hk * 64 + d8) = vq;
      }
    }
    bar_sync(BAR_CONS, NCT);
#if L1_STAMP
    if (str) STAMP(rqb + 1, clock64());
#endif
    const uint8_t* qrow = q8 + (h * 8 + g) * 64 + t4 * 4;
    auto load_qa = [&](uint32_t (&qa)[2][4]) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(qrow + ks * 32);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(qrow + ks * 32 + 16);
        qa[ks][1] = 0u; qa[ks][3] = 0u;
      }
    };
#if !L1_QA_RELOAD
    uint32_t qa[2][4];
    load_qa(qa);
#endif
    bar_sync(BAR_CONS, NCT);   
#if L1_STAMP
    if (str) STAMP(rqb + 2, clock64());
#endif
    float OT[4][4];   
#pragma unroll
    for (int i = 0; i < 4; ++i) { OT[i][0] = 0.f; OT[i][1] = 0.f; OT[i][2] = 0.f; OT[i][3] = 0.f; }
    float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
    const uint32_t stk = smem_u32(stashK), stv = smem_u32(stashV);
    for (int s = 0; s < nst; ++s, ++gs) {
      const int slot = gs % STAGES;
#if L1_STAMP
      const bool sts = stc && (gs < DBG_NST);
      if (sts) STAMP(152 + 3 * gs, clock64());
#endif
      mbar_wait(MB_FULL(slot), (uint32_t)(gs / STAGES) & 1u);
#if L1_STAMP
      if (sts) STAMP(153 + 3 * gs, clock64());
#endif
      const uint32_t kst = smem_u32(stages + slot * STAGE_BYTES);
      const uint32_t vst = kst + POOL_BYTES;
      const int t0 = klo + s * SKEYS;
      const int kst_local = (t_stash >= t0 && t_stash < t0 + SKEYS) ? (t_stash - t0) : -1;
#if L1_QA_RELOAD
      uint32_t qa[2][4];
      load_qa(qa);
#endif
#if L1_STAGEWISE
      {
        auto stage_body = [&](auto edge_tag) {
          constexpr bool EDGE = decltype(edge_tag)::value;
          const int l7 = lane & 7;
          float S[NSUB][2][2];
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub) {
            const int ks0 = kb * KPW + sub * 16;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              S[sub][nt][0] = 0.f; S[sub][nt][1] = 0.f;
              const int kk = ks0 + nt * 8 + l7;
              const int ch = 4 * h + (lane >> 3);
              uint32_t addr = kst + kk * ROWB + ((ch ^ l7) << 4);
              if constexpr (EDGE) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
              uint32_t k0, k1, k2, k3;
              ldsm_x4(k0, k1, k2, k3, addr);
              mma_e4m3_top(S[sub][nt][0], S[sub][nt][1], qa[0], k0, k1);
              mma_e4m3_top(S[sub][nt][0], S[sub][nt][1], qa[1], k2, k3);
            }
          }
          float mx = -INFINITY;
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                if constexpr (EDGE) {
                  const int key = t0 + kb * KPW + sub * 16 + nt * 8 + 2 * t4 + e;
                  S[sub][nt][e] = (key < khi) ? S[sub][nt][e] : -INFINITY;
                }
                mx = fmaxf(mx, S[sub][nt][e]);
              }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float m_new = fmaxf(m_r, mx * scale2);
          const float alpha = ex2(m_r - m_new);
          const float nm = -m_new;
          float lsum = 0.f;
          uint32_t pa[NSUB][4];
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub) {
            float pr[4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                pr[nt * 2 + e] = ex2(fmaf(S[sub][nt][e], scale2, nm));
                lsum += pr[nt * 2 + e];
              }
            pa[sub][0] = pack_f16x2(pr[0], pr[1]);
            pa[sub][2] = pack_f16x2(pr[2], pr[3]);
            pa[sub][1] = 0u; pa[sub][3] = 0u;
          }
          l_r = l_r * alpha + lsum;
          m_r = m_new;
#pragma unroll
          for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub) {
            const int ks0 = kb * KPW + sub * 16;
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
              const int mi = lane >> 3;
              const int kk = ks0 + l7 + 8 * (mi & 1);
              const int ch = 4 * h + cp * 2 + (mi >> 1);
              uint32_t addr = vst + kk * ROWB + ((ch ^ l7) << 4);
              if constexpr (EDGE) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
              uint32_t v0, v1, v2, v3;
              ldsm_x4_t(v0, v1, v2, v3, addr);
              const int c = cp * 2;
              mma_f16_top(O[2 * c][0], O[2 * c][1], pa[sub], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
              mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa[sub], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
              mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa[sub], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
              mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa[sub], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
            }
          }
        };
        const bool edge = (s == nst - 1) || (kst_local >= 0);
        if (edge) stage_body(std::true_type{}); else stage_body(std::false_type{});
      }
      if (false)
#endif
#if L1_NOCONS
      {
        const uint32_t ka = kst + (kb * KPW + lane) * ROWB + h * 64, va = vst + (kb * KPW + lane) * ROWB + h * 64;
        uint32_t kw, vw;
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kw) : "r"(ka) : "memory");
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vw) : "r"(va) : "memory");
        O[0][0] += __uint_as_float(kw & 0x007f0000u) * 1e-30f + __uint_as_float(vw & 0x007f0000u) * 1e-30f;
      }
      if (false)
#endif
#if L1_EDGESPLIT
      if ((s == nst - 1) || (kst_local >= 0))
      {
        constexpr bool kEdge = true;
#if L1_PAIRSM
      static_assert(NSUB % 2 == 0, "pair softmax needs an even sub-block count");
#pragma unroll 1
      for (int sp = 0; sp < NSUB / 2; ++sp) {
        float S[2][2][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            S[u][nt][0] = 0.f; S[u][nt][1] = 0.f;
            const int kk = ks0 + nt * 8 + (lane & 7);
            const int ch = 4 * h + (lane >> 3);
            uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
            uint32_t k0, k1, k2, k3;
            ldsm_x4(k0, k1, k2, k3, addr);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[0], k0, k1);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[1], k2, k3);
          }
        }
        float sv[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float x = S[u][nt][e] * scale2;
              if (kEdge) { const int key = t0 + kb * KPW + (2 * sp + u) * 16 + nt * 8 + 2 * t4 + e; sv[u][nt * 2 + e] = (key < khi) ? x : -INFINITY; }
              else sv[u][nt * 2 + e] = x;
            }
        float mx = fmaxf(fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[0][2], sv[0][3])),
                         fmaxf(fmaxf(sv[1][0], sv[1][1]), fmaxf(sv[1][2], sv[1][3])));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r, mx);
        const float alpha = ex2(m_r - m_new);
        float pr[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int i = 0; i < 4; ++i) pr[u][i] = ex2(sv[u][i] - m_new);
        l_r = l_r * alpha + (((pr[0][0] + pr[0][1]) + (pr[0][2] + pr[0][3])) + ((pr[1][0] + pr[1][1]) + (pr[1][2] + pr[1][3])));
        m_r = m_new;
        uint32_t pa[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          pa[u][0] = pack_f16x2(pr[u][0], pr[u][1]);
          pa[u][2] = pack_f16x2(pr[u][2], pr[u][3]);
          pa[u][1] = 0u; pa[u][3] = 0u;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int cp = 0; cp < 2; ++cp) {
            const int mi = lane >> 3, rr = lane & 7;
            const int kk = ks0 + rr + 8 * (mi & 1);
            const int ch = 4 * h + cp * 2 + (mi >> 1);
            uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(v0, v1, v2, v3, addr);
            const int c = cp * 2;
            mma_f16_top(O[2 * c][0], O[2 * c][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
            mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
            mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
            mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
          }
        }
      }
#else
#if L1_SUBUNROLL == 1
#pragma unroll 1
#elif L1_SUBUNROLL == 2
#pragma unroll 2
#else
#pragma unroll
#endif
      for (int sub = 0; sub < NSUB; ++sub) {
        const int ks0 = kb * KPW + sub * 16;
        float S[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          S[nt][0] = 0.f; S[nt][1] = 0.f;
          const int kk = ks0 + nt * 8 + (lane & 7);
          const int ch = 4 * h + (lane >> 3);
          uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
          if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
          uint32_t k0, k1, k2, k3;
          ldsm_x4(k0, k1, k2, k3, addr);
          mma_e4m3_top(S[nt][0], S[nt][1], qa[0], k0, k1);
          mma_e4m3_top(S[nt][0], S[nt][1], qa[1], k2, k3);
        }
        float sv[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float x = S[nt][e] * scale2;
            if (kEdge) { const int key = t0 + ks0 + nt * 8 + 2 * t4 + e; sv[nt * 2 + e] = (key < khi) ? x : -INFINITY; }
            else sv[nt * 2 + e] = x;
          }
        }
        float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r, mx);
        const float alpha = ex2(m_r - m_new);
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = ex2(sv[i] - m_new);
        l_r = l_r * alpha + (pr[0] + pr[1]) + (pr[2] + pr[3]);
        m_r = m_new;
        uint32_t pa[4];
        pa[0] = pack_f16x2(pr[0], pr[1]);
        pa[2] = pack_f16x2(pr[2], pr[3]);
        pa[1] = 0u; pa[3] = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int mi = lane >> 3, rr = lane & 7;
          const int kk = ks0 + rr + 8 * (mi & 1);
          const int ch = 4 * h + cp * 2 + (mi >> 1);
          uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
          if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
          uint32_t v0, v1, v2, v3;
          ldsm_x4_t(v0, v1, v2, v3, addr);
          const int c = cp * 2;
          mma_f16_top(O[2 * c][0], O[2 * c][1], pa, e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
          mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa, e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
          mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa, e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
          mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa, e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
        }
      }
#endif
      }
      else
      {
        constexpr bool kEdge = false;
#if L1_PAIRSM
      static_assert(NSUB % 2 == 0, "pair softmax needs an even sub-block count");
#pragma unroll 1
      for (int sp = 0; sp < NSUB / 2; ++sp) {
        float S[2][2][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            S[u][nt][0] = 0.f; S[u][nt][1] = 0.f;
            const int kk = ks0 + nt * 8 + (lane & 7);
            const int ch = 4 * h + (lane >> 3);
            uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
            uint32_t k0, k1, k2, k3;
            ldsm_x4(k0, k1, k2, k3, addr);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[0], k0, k1);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[1], k2, k3);
          }
        }
        float sv[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float x = S[u][nt][e] * scale2;
              if (kEdge) { const int key = t0 + kb * KPW + (2 * sp + u) * 16 + nt * 8 + 2 * t4 + e; sv[u][nt * 2 + e] = (key < khi) ? x : -INFINITY; }
              else sv[u][nt * 2 + e] = x;
            }
        float mx = fmaxf(fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[0][2], sv[0][3])),
                         fmaxf(fmaxf(sv[1][0], sv[1][1]), fmaxf(sv[1][2], sv[1][3])));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r, mx);
        const float alpha = ex2(m_r - m_new);
        float pr[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int i = 0; i < 4; ++i) pr[u][i] = ex2(sv[u][i] - m_new);
        l_r = l_r * alpha + (((pr[0][0] + pr[0][1]) + (pr[0][2] + pr[0][3])) + ((pr[1][0] + pr[1][1]) + (pr[1][2] + pr[1][3])));
        m_r = m_new;
        uint32_t pa[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          pa[u][0] = pack_f16x2(pr[u][0], pr[u][1]);
          pa[u][2] = pack_f16x2(pr[u][2], pr[u][3]);
          pa[u][1] = 0u; pa[u][3] = 0u;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int cp = 0; cp < 2; ++cp) {
            const int mi = lane >> 3, rr = lane & 7;
            const int kk = ks0 + rr + 8 * (mi & 1);
            const int ch = 4 * h + cp * 2 + (mi >> 1);
            uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(v0, v1, v2, v3, addr);
            const int c = cp * 2;
            mma_f16_top(O[2 * c][0], O[2 * c][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
            mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
            mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
            mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
          }
        }
      }
#else
#if L1_SUBUNROLL == 1
#pragma unroll 1
#elif L1_SUBUNROLL == 2
#pragma unroll 2
#else
#pragma unroll
#endif
      for (int sub = 0; sub < NSUB; ++sub) {
        const int ks0 = kb * KPW + sub * 16;
        float S[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          S[nt][0] = 0.f; S[nt][1] = 0.f;
          const int kk = ks0 + nt * 8 + (lane & 7);
          const int ch = 4 * h + (lane >> 3);
          uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
          if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
          uint32_t k0, k1, k2, k3;
          ldsm_x4(k0, k1, k2, k3, addr);
          mma_e4m3_top(S[nt][0], S[nt][1], qa[0], k0, k1);
          mma_e4m3_top(S[nt][0], S[nt][1], qa[1], k2, k3);
        }
        float sv[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float x = S[nt][e] * scale2;
            if (kEdge) { const int key = t0 + ks0 + nt * 8 + 2 * t4 + e; sv[nt * 2 + e] = (key < khi) ? x : -INFINITY; }
            else sv[nt * 2 + e] = x;
          }
        }
        float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r, mx);
        const float alpha = ex2(m_r - m_new);
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = ex2(sv[i] - m_new);
        l_r = l_r * alpha + (pr[0] + pr[1]) + (pr[2] + pr[3]);
        m_r = m_new;
        uint32_t pa[4];
        pa[0] = pack_f16x2(pr[0], pr[1]);
        pa[2] = pack_f16x2(pr[2], pr[3]);
        pa[1] = 0u; pa[3] = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int mi = lane >> 3, rr = lane & 7;
          const int kk = ks0 + rr + 8 * (mi & 1);
          const int ch = 4 * h + cp * 2 + (mi >> 1);
          uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
          if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
          uint32_t v0, v1, v2, v3;
          ldsm_x4_t(v0, v1, v2, v3, addr);
          const int c = cp * 2;
          mma_f16_top(O[2 * c][0], O[2 * c][1], pa, e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
          mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa, e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
          mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa, e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
          mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa, e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
        }
      }
#endif
      }
#else
      {
        constexpr bool kEdge = true;
#if L1_PAIRSM
      static_assert(NSUB % 2 == 0, "pair softmax needs an even sub-block count");
#pragma unroll 1
      for (int sp = 0; sp < NSUB / 2; ++sp) {
        float S[2][2][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            S[u][nt][0] = 0.f; S[u][nt][1] = 0.f;
            const int kk = ks0 + nt * 8 + (lane & 7);
            const int ch = 4 * h + (lane >> 3);
            uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
            uint32_t k0, k1, k2, k3;
            ldsm_x4(k0, k1, k2, k3, addr);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[0], k0, k1);
            mma_e4m3_top(S[u][nt][0], S[u][nt][1], qa[1], k2, k3);
          }
        }
        float sv[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float x = S[u][nt][e] * scale2;
              if (kEdge) { const int key = t0 + kb * KPW + (2 * sp + u) * 16 + nt * 8 + 2 * t4 + e; sv[u][nt * 2 + e] = (key < khi) ? x : -INFINITY; }
              else sv[u][nt * 2 + e] = x;
            }
        float mx = fmaxf(fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[0][2], sv[0][3])),
                         fmaxf(fmaxf(sv[1][0], sv[1][1]), fmaxf(sv[1][2], sv[1][3])));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_r, mx);
        const float alpha = ex2(m_r - m_new);
        float pr[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int i = 0; i < 4; ++i) pr[u][i] = ex2(sv[u][i] - m_new);
        l_r = l_r * alpha + (((pr[0][0] + pr[0][1]) + (pr[0][2] + pr[0][3])) + ((pr[1][0] + pr[1][1]) + (pr[1][2] + pr[1][3])));
        m_r = m_new;
        uint32_t pa[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          pa[u][0] = pack_f16x2(pr[u][0], pr[u][1]);
          pa[u][2] = pack_f16x2(pr[u][2], pr[u][3]);
          pa[u][1] = 0u; pa[u][3] = 0u;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha; O[i][1] *= alpha; }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ks0 = kb * KPW + (2 * sp + u) * 16;
#pragma unroll
          for (int cp = 0; cp < 2; ++cp) {
            const int mi = lane >> 3, rr = lane & 7;
            const int kk = ks0 + rr + 8 * (mi & 1);
            const int ch = 4 * h + cp * 2 + (mi >> 1);
            uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(v0, v1, v2, v3, addr);
            const int c = cp * 2;
            mma_f16_top(O[2 * c][0], O[2 * c][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
            mma_f16_top(O[2 * c + 1][0], O[2 * c + 1][1], pa[u], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
            mma_f16_top(O[2 * c + 2][0], O[2 * c + 2][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
            mma_f16_top(O[2 * c + 3][0], O[2 * c + 3][1], pa[u], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
          }
        }
      }
#else
#if L1_SUBUNROLL == 1
#pragma unroll 1
#elif L1_SUBUNROLL == 2
#pragma unroll 2
#else
#pragma unroll
#endif
      for (int sub = 0; sub < NSUB; ++sub) {
        const int ks0 = kb * KPW + sub * 16;
        float ST[4] = {0.f, 0.f, 0.f, 0.f};
        {
          const int kk = ks0 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int ch = 4 * h + 2 * ks + (lane >> 4);
            uint32_t addr = kst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
            if (kEdge) addr = (kk == kst_local) ? (stk + ch * 16) : addr;
            uint32_t ka[4];
            ldsm_x4(ka[0], ka[1], ka[2], ka[3], addr);
            mma_e4m3(ST, ka, qa[ks][0], qa[ks][2]);
          }
        }
        float sv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float x = ST[i] * scale2;
          if (kEdge) { const int key = t0 + ks0 + g + 8 * (i >> 1); sv[i] = (key < khi) ? x : -INFINITY; }
          else sv[i] = x;
        }
        float alpha[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float mx = fmaxf(sv[e], sv[2 + e]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          const float m_new = fmaxf(m_r[e], mx);
          alpha[e] = ex2(m_r[e] - m_new);
          m_r[e] = m_new;
        }
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = ex2(sv[i] - m_r[i & 1]);
        l_r[0] = l_r[0] * alpha[0] + (pr[0] + pr[2]);
        l_r[1] = l_r[1] * alpha[1] + (pr[1] + pr[3]);
        const uint32_t pb0 = movm_t(pack_f16x2(pr[0], pr[1]));
        const uint32_t pb1 = movm_t(pack_f16x2(pr[2], pr[3]));
#pragma unroll
        for (int i = 0; i < 4; ++i) { OT[i][0] *= alpha[0]; OT[i][1] *= alpha[1]; OT[i][2] *= alpha[0]; OT[i][3] *= alpha[1]; }
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int mi = lane >> 3, rr = lane & 7;
          const int kk = ks0 + rr + 8 * (mi & 1);
          const int ch = 4 * h + cp * 2 + (mi >> 1);
          uint32_t addr = vst + kk * ROWB + ((ch ^ (kk & 7)) << 4);
          if (kEdge) addr = (kk == kst_local) ? (stv + ch * 16) : addr;
          uint32_t v0, v1, v2, v3;
          ldsm_x4_t(v0, v1, v2, v3, addr);
          uint32_t va[4], vb[4];
          va[0] = e4m3x2_to_f16x2(prmt(v0, 0x3320u)); va[1] = e4m3x2_to_f16x2(prmt(v0, 0x3331u));
          va[2] = e4m3x2_to_f16x2(prmt(v1, 0x3320u)); va[3] = e4m3x2_to_f16x2(prmt(v1, 0x3331u));
          vb[0] = e4m3x2_to_f16x2(prmt(v2, 0x3320u)); vb[1] = e4m3x2_to_f16x2(prmt(v2, 0x3331u));
          vb[2] = e4m3x2_to_f16x2(prmt(v3, 0x3320u)); vb[3] = e4m3x2_to_f16x2(prmt(v3, 0x3331u));
          mma_f16(OT[2 * cp], va, pb0, pb1);
          mma_f16(OT[2 * cp + 1], vb, pb0, pb1);
        }
      }
#endif
      }
#endif
#if L1_STAMP
      if (sts) { asm volatile("" :: "f"(OT[0][0]), "f"(OT[3][3]) : "memory"); STAMP(154 + 3 * gs, clock64()); }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(MB_EMPTY(slot));
    }
#if L1_STAMP
    if (str) STAMP(rqb + 3, clock64());
#endif
    float* rec = p.rec + ((size_t)(ci + b) * npairs + pair) * RECF;
    float lsum[2];   
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      lsum[e] = l_r[e];
      lsum[e] += __shfl_xor_sync(0xffffffffu, lsum[e], 4);
      lsum[e] += __shfl_xor_sync(0xffffffffu, lsum[e], 8);
      lsum[e] += __shfl_xor_sync(0xffffffffu, lsum[e], 16);
    }
#if L1_REC2
    {
      float* wr = scratch + (cw * 8 + g) * SCR;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(wr + c * 16 + t4 * 4) = make_float4(O[2 * c][0], O[2 * c + 1][0], O[2 * c][1], O[2 * c + 1][1]);
      if (t4 == 0) { wr[64] = m_r; wr[65] = lsum; }
      bar_sync(BAR_CONS, NCT);
      static_assert(NCT >= 128, "rec2 items");
      if (ct < 128) {
        const int hh = ct >> 6, r = (ct >> 3) & 7, c8 = ct & 7;
        float mw[WPH], M = -1e30f;
#pragma unroll
        for (int w = 0; w < WPH; ++w) { mw[w] = scratch[((hh * WPH + w) * 8 + r) * SCR + 64]; M = fmaxf(M, mw[w]); }
        float l = 0.f, o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
        for (int w = 0; w < WPH; ++w) {
          const float f = ex2(mw[w] - M);
          const float* ws = scratch + ((hh * WPH + w) * 8 + r) * SCR;
          l += ws[65] * f;
          const float4 a = *reinterpret_cast<const float4*>(ws + c8 * 8);
          const float4 bq = *reinterpret_cast<const float4*>(ws + c8 * 8 + 4);
          o[0] += a.x * f; o[1] += a.y * f; o[2] += a.z * f; o[3] += a.w * f;
          o[4] += bq.x * f; o[5] += bq.y * f; o[6] += bq.z * f; o[7] += bq.w * f;
        }
        const int rr = hh * 8 + r;
        *reinterpret_cast<float4*>(rec + rr * 64 + c8 * 8) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(rec + rr * 64 + c8 * 8 + 4) = make_float4(o[4], o[5], o[6], o[7]);
        if (c8 == 0) { rec[RT * 64 + rr] = M; rec[RT * 65 + rr] = l; }
      }
      bar_sync(BAR_CONS, NCT);   
    }
    if (false)
#endif
#pragma unroll 1
    for (int hh = 0; hh < 2; ++hh) {
      if (h == hh) {   
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float* wr = scratch + (kb * 8 + 2 * t4 + e) * SCR;
#pragma unroll
          for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float2*>(wr + c * 16 + 2 * g) = make_float2(OT[c][e], OT[c][2 + e]);
          if (g == 0) { wr[64] = m_r[e]; wr[65] = lsum[e]; }
        }
      }
      bar_sync(BAR_CONS, NCT);
      if (cw == WPH * hh) {
        const int r = lane >> 2, cc = lane & 3;
        float mw[WPH], M = -1e30f;
#pragma unroll
        for (int w = 0; w < WPH; ++w) { mw[w] = scratch[(w * 8 + r) * SCR + 64]; M = fmaxf(M, mw[w]); }
        float l = 0.f, o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
        for (int w = 0; w < WPH; ++w) {
          const float f = ex2(mw[w] - M);
          const float* wr = scratch + (w * 8 + r) * SCR;
          l += wr[65] * f;
#pragma unroll
          for (int i = 0; i < 16; ++i) o[i] += wr[cc * 16 + i] * f;
        }
        const int rr = hh * 8 + r;
        unsigned long long rpol;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(rpol));
#pragma unroll
        for (int i = 0; i < 4; ++i)
          asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
                       :: "l"(rec + rr * 64 + cc * 16 + i * 4), "f"(o[4 * i]), "f"(o[4 * i + 1]), "f"(o[4 * i + 2]), "f"(o[4 * i + 3]), "l"(rpol)
                       : "memory");
        if (cc == 0) {
          asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(rec + RT * 64 + rr), "f"(M), "l"(rpol) : "memory");
          asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(rec + RT * 65 + rr), "f"(l), "l"(rpol) : "memory");
        }
      }
      bar_sync(BAR_CONS, NCT);
    }
#if L1_STAMP
    if (str) STAMP(rqb + 4, clock64());
#endif
#if L1_PDLMERGE
    continue;   
#endif
#if L1_CB
    const int i_lo = (int)((((int64_t)Pb + (int64_t)L1_CB * b + 1) * Gd - 1) / Qt);
    const int i_hi = (int)((((int64_t)Pb1 + (int64_t)L1_CB * b) * Gd - 1) / Qt);
#else
    const int i_lo = (int)(((int64_t)(Pb + 1) * Gd - 1) / T);
    const int i_hi = (int)(((int64_t)Pb1 * Gd - 1) / T);
#endif
    const int Gb = i_hi - i_lo + 1;
    int* cnt_b = p.cnt + (size_t)b * npairs + pair;
    if (ct == 0) {
      __threadfence();
      const int old = atomicAdd(cnt_b, 1);
      *s_flag = (old == Gb - 1);
    }
    bar_sync(BAR_CONS, NCT);
    const bool last = *s_flag != 0;
#if !L1_REC2
    bar_sync(BAR_CONS, NCT);
#endif
#if L1_STAMP
    if (str) { STAMP(rqb + 5, clock64()); STAMP(rqb + 7, Gb * 1000 + nst); }
    ++rq;
#endif
#if L1_NOMERGE
    if (ct == 0 && last) *cnt_b = 0;
    continue;
#endif
    if (!last) continue;
    __threadfence();
    for (int item = ct; item < RT * 16; item += NCT) {
      const int r = item >> 4, c = item & 15;
#if L1_GATEPRE
      const int hh_g = r >> 3, hq_g = r & 7;
      const int qh_g = pair * 16 + hh_g * 8 + hq_g;
      const uint2 graw_pre = *reinterpret_cast<const uint2*>(p.qkv + (size_t)b * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh_g) * 64 + c * 4);
#endif
      const float* src0 = p.rec + ((size_t)(i_lo + b) * npairs + pair) * RECF;
      const size_t rstride = (size_t)npairs * RECF;
      float M = -1e30f;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      float l = 0.f;
#if L1_MERGE2
      for (int k0 = 0; k0 < Gb; k0 += L1_MB) {
        float mk[L1_MB], lk[L1_MB];
        float4 ok[L1_MB];
#pragma unroll
        for (int j = 0; j < L1_MB; ++j) {
          const float* rk = src0 + (size_t)min(k0 + j, Gb - 1) * rstride;
          mk[j] = __ldcg(rk + RT * 64 + r);
          lk[j] = __ldcg(rk + RT * 65 + r);
          ok[j] = __ldcg(reinterpret_cast<const float4*>(rk + r * 64 + c * 4));
        }
        float Mb = M;
#pragma unroll
        for (int j = 0; j < L1_MB; ++j) Mb = (k0 + j < Gb) ? fmaxf(Mb, mk[j]) : Mb;
        const float a = ex2(M - Mb);
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a; l *= a;
#pragma unroll
        for (int j = 0; j < L1_MB; ++j) {
          const float f = (k0 + j < Gb) ? ex2(mk[j] - Mb) : 0.f;
          acc.x += ok[j].x * f; acc.y += ok[j].y * f; acc.z += ok[j].z * f; acc.w += ok[j].w * f;
          l += lk[j] * f;
        }
        M = Mb;
      }
#else
#pragma unroll 4
      for (int k = 0; k < Gb; ++k) M = fmaxf(M, __ldcg(src0 + (size_t)k * rstride + RT * 64 + r));
#pragma unroll 4
      for (int k = 0; k < Gb; ++k) {
        const float* rk = src0 + (size_t)k * rstride;
        const float f = ex2(__ldcg(rk + RT * 64 + r) - M);
        const float4 o = __ldcg(reinterpret_cast<const float4*>(rk + r * 64 + c * 4));
        acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
        l += __ldcg(rk + RT * 65 + r) * f;
      }
#endif
      const float inv = __fdividef(vscale, l);
      float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
      const int hh = r >> 3, hq = r & 7;
      const int qh = pair * 16 + hh * 8 + hq;
#if L1_GATEPRE
      const uint2 graw = graw_pre;
#else
      const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (size_t)b * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh) * 64 + c * 4);
#endif
      float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                     __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
      uint2 ov;
      ov.x = f32x2_to_bf16x2(v[0], v[1]);
      ov.y = f32x2_to_bf16x2(v[2], v[3]);
      *reinterpret_cast<uint2*>(p.out + (size_t)b * (size_t)(p.Hq * 64) + (size_t)qh * 64 + c * 4) = ov;
    }
    if (ct == 0) *cnt_b = 0;   
#if L1_STAMP
    if (stc && (rq - 1 < DBG_NRQ)) STAMP(296 + 8 * (rq - 1) + 6, clock64());
#endif
  }
#if L1_STAMP
  if (stc) STAMP(3, gtimer());
#endif
}
#if L1_PDLMERGE
template <int PMB>
__device__ __forceinline__ void l1_merge_fold(const float* __restrict__ src0, size_t rstride, int Gb, int r, int c,
                                              float& M, float& l, float4& acc) {
  for (int k0 = 0; k0 < Gb; k0 += PMB) {
    float mk[PMB], lk[PMB];
    float4 ok[PMB];
#pragma unroll
    for (int j = 0; j < PMB; ++j) {
      const float* rk = src0 + (size_t)min(k0 + j, Gb - 1) * rstride;
      mk[j] = __ldcg(rk + RT * 64 + r);
      lk[j] = __ldcg(rk + RT * 65 + r);
      ok[j] = __ldcg(reinterpret_cast<const float4*>(rk + r * 64 + c * 4));
    }
    float Mb = M;
#pragma unroll
    for (int j = 0; j < PMB; ++j) Mb = (k0 + j < Gb) ? fmaxf(Mb, mk[j]) : Mb;
    const float a = ex2(M - Mb);
    acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a; l *= a;
#pragma unroll
    for (int j = 0; j < PMB; ++j) {
      const float f = (k0 + j < Gb) ? ex2(mk[j] - Mb) : 0.f;
      acc.x += ok[j].x * f; acc.y += ok[j].y * f; acc.z += ok[j].z * f; acc.w += ok[j].w * f;
      l += lk[j] * f;
    }
    M = Mb;
  }
}
__global__ void __launch_bounds__(128) l1_merge_kernel(const L1Params p) {
  __shared__ int s_red[8];   
  const int B = p.B, npairs = p.npairs;
  const int bid = blockIdx.x;
  const int hh = bid & 1, pair = (bid >> 1) % npairs, b = (bid >> 1) / npairs;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r8 = tid >> 4, c = tid & 15, r = hh * 8 + r8;
  const int hq = pair * 16 + hh * 8 + r8;
  const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (size_t)b * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + hq) * 64 + c * 4);
  int pb = 0, tt = 0;
  for (int j = tid; j < B; j += 128) { const int len = p.seq_lens[j] + 1; tt += len; if (j < b) pb += len; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { pb += __shfl_xor_sync(0xffffffffu, pb, o); tt += __shfl_xor_sync(0xffffffffu, tt, o); }
  if (lane == 0) { s_red[warp] = pb; s_red[4 + warp] = tt; }
  __syncthreads();
  const int Pb = s_red[0] + s_red[1] + s_red[2] + s_red[3], T = s_red[4] + s_red[5] + s_red[6] + s_red[7];
  const int Pb1 = Pb + p.seq_lens[b] + 1;
  const int Gd = min(p.G, T);
#if L1_CB
  const int64_t Qt = (int64_t)T + (int64_t)L1_CB * B;
  const int i_lo = (int)((((int64_t)Pb + (int64_t)L1_CB * b + 1) * Gd - 1) / Qt);
  const int i_hi = (int)((((int64_t)Pb1 + (int64_t)L1_CB * b) * Gd - 1) / Qt);
#else
  const int i_lo = (int)(((int64_t)(Pb + 1) * Gd - 1) / T);
  const int i_hi = (int)(((int64_t)Pb1 * Gd - 1) / T);
#endif
  const int Gb = i_hi - i_lo + 1;
  const float* src0 = p.rec + ((size_t)(i_lo + b) * npairs + pair) * RECF;
  const size_t rstride = (size_t)npairs * RECF;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float M = -1e30f, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (Gb <= L1_PMB / 2) l1_merge_fold<L1_PMB / 2>(src0, rstride, Gb, r, c, M, l, acc);   
  else l1_merge_fold<L1_PMB>(src0, rstride, Gb, r, c, M, l, acc);
  const float vscale = *p.v_scale;
  const float inv = __fdividef(vscale, l);
  float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
  float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                 __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
  uint2 ov;
  ov.x = f32x2_to_bf16x2(v[0], v[1]);
  ov.y = f32x2_to_bf16x2(v[2], v[3]);
  *reinterpret_cast<uint2*>(p.out + (size_t)b * (size_t)(p.Hq * 64) + (size_t)hq * 64 + c * 4) = ov;
}
#endif
}  
void c4_l1_launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor table,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                  int64_t G, int64_t Hq, int64_t Hkv, int64_t page_shift, double scale_base, double eps) {
  c4::L1Params p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc.data_ptr());
  p.table = table.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.rec = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.B = (int)seq_lens.size(0);
  p.G = (int)G;
  p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.npairs = (int)(Hkv / 2);
  p.qkv_stride = (int)qkv.stride(0);
  p.table_stride = (int)table.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  p.page_shift = (int)page_shift;
  p.scale_base = (float)scale_base;
  p.eps = (float)eps;
  TORCH_CHECK(p.B <= c4::MAXB, "c4 l1: batch too large");
  TORCH_CHECK(ws.numel() >= (int64_t)(G + p.B) * p.npairs * c4::RECF, "c4 l1: workspace too small");
  const int smem = (int)c4::smem_bytes();
  static bool set = false;
  if (!set) {
    TORCH_CHECK(cudaFuncSetAttribute(c4::l1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "c4 l1: smem attr");
    TORCH_CHECK(cudaFuncSetAttribute(c4::l1_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "c4 l1: carveout");
    set = true;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)G, (unsigned)p.npairs);
  c4::l1_kernel<<<grid, c4::NT, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "c4 l1: launch");
#if L1_PDLMERGE
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(p.B * p.npairs * 2), 1u, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, c4::l1_merge_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "c4 l1: merge launch ", cudaGetErrorString(e));
  }
#endif
}
#if L1_STAMP
void c4_l1_set_dbg(torch::Tensor t) {
  long long* ptr = reinterpret_cast<long long*>(t.data_ptr());
  TORCH_CHECK(cudaMemcpyToSymbol(c4::g_dbg, &ptr, sizeof(ptr)) == cudaSuccess, "c4 l1: set_dbg");
}
#endif
std::vector<int64_t> c4_l1_attrs() {
  cudaFuncAttributes a;
  TORCH_CHECK(cudaFuncGetAttributes(&a, c4::l1_kernel) == cudaSuccess, "c4 l1: attrs");
  int nb = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, c4::l1_kernel, c4::NT, (int)c4::smem_bytes());
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)c4::smem_bytes(), (int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &c4_l1_launch);
  m.def("attrs", &c4_l1_attrs);
#if L1_STAMP
  m.def("set_dbg", &c4_l1_set_dbg);
#endif
}
"""
def _build_c4l1():
    _t0 = time.time()
    ext = load_inline(
        name="okc_attn_c4fg_l1_c66f_r11", cpp_sources="", cuda_sources=C4_L1_SRC, functions=None, with_cuda=True,
        verbose=True, build_directory=tempfile.mkdtemp(prefix="okc_attn_c4_"),
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode", "arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", "-DNDEBUG", "-Xptxas", "-v"],
    )
    return ext
PUB_HEAD_DIM = 64            
PUB_Q_HEADS_PER_PAIR = 16    
PUB_SUPPORTED_Q_LENS = (1, 8)
PUB_MAX_BATCH = 512
PUB_MAX_REQUEST_PAIRS = 4096  
PUB_TILE_KEYS = 64            
PUB_INDEX_LIMIT = 1 << 31    
PUB_WORKSPACE_MIN_ROWS = 1 << 15  
PUB_WS_ROW = 72  
PUB_COOP_BIT = 1   
PUB_PDL_BIT = 16   
PUB_PLAN_HEADROOM_NUM = 21
PUB_PLAN_HEADROOM_DEN = 22
class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float

class Inputs(TypedDict):
    
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


PUB_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   
#define SPIN_T0 unsigned _spin_n = 0    
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)    
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   
  
  
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   
  static constexpr int NTX = NT + NP;                     
  static constexpr int MINB = 2;   
  
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  
  
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  
  
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    
constexpr int STAGE_BYTES = TILE * ROWB;     
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               
constexpr int MAXSEG = 64;              

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      
  int cs, ncl;          
  int ld_qkv, row_bytes;
  float scale_log2;   
  int coop;             
  int lp;               
  int lrb;              
  int off32;            
  unsigned ns_magic;    
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
    __device__ __forceinline__ void bulk_red_add_f32(float* dst, const void* src, int bytes) {
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
                   ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
    __device__ __forceinline__ void bulk_wait_all() {   
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void fence_proxy_async_global() {   
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    __device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {   
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}
template <bool PW>
    struct WSR {   
      static constexpr int STR = PW ? 72 : 64;   
    };
    constexpr int WSL = 64;                      
    #define WSL_AT(PW, row) ((PW) ? (p.ws_acc + (long long)(row) * 72 + WSL) : (p.ws_l + row))
    template <int L, bool F>
    struct Smem {
      uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   
  uint64_t pbar[4];   
  int pgc;            
  int dbgn;           
  int vidx;           
  alignas(128) int pidx[4][80];   
  uint64_t full[8];   
  uint64_t empty[8];  
  uint64_t vtf[2];    
  uint64_t vte[2];    
  uint64_t qdone;     
  int claim[2];       
  int nxt[4][2];      
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   
  __nv_bfloat16 gst[L * 4 * 64];    
  uint8_t kn[L * ROWB];        
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          
  float scl[4];             
  long long cloc[L];        
  int flag;
  int sense;          
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(WSL_AT(false, (bp * p.nc + copy) * L * 16 + row0 + e), RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = WSL_AT(false, (bp * p.nc + c) * L * 16 + row0 + e);
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   
  cl_sync(p, 1);
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
      } else
  {
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  cl_sync(p, 2);   
  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {   
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
  }
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}
template <int L, bool PW>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
    }
    return;
  }
  if (p.nc == 8) {   
    if (act) {                   
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh));
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh) = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh) = 0.f;
      }
    }
  }
}
template <int L, bool PW, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool PADWS = L == 1 && !FLAT && !ONE;   
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   
  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            
    constexpr int PK = TILE / PR;         
    if (!skip_init_) {   
      if (ROLE == 2 && tid == 0) {   
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      constexpr bool TMAPG_ON = (L == 1);
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   
      if constexpr (TMAPG_ON) {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {   
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      PROF_DUMP;
        cp_wait<0>();
        __syncthreads();   
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   
  auto issue_kv = [&](int x, bool with_new, const int* preg = nullptr) {   
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {   
          const uint32_t off = ((((uint32_t)(preg ? preg[k] : idxs[r]) << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)(preg ? preg[k] : idxs[r]) << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  auto ws_patch = [&](int i, int st) {   
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  int tidL = tid, partL = part;   
  constexpr int QPASS = L * 16 / RPP;            
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; 
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  int pgr[STAGES - 1][TILE / RPP];   
  if constexpr (!WS && ONE) {   
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y)
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int pos = start + y * TILE + crow0 + RPP * k;
        pgr[y][k] = (y < ntiles && pos < end && pos < seq) ? __ldg(pt_row + (pos >> p.lp)) : 0;
      }
  } else if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();   
  if (!WS && (MODE & 8)) {   
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }
  pdl_wait();   
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)   
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  
    tfor<L * 16, NT>(tidL, [&](int e) {   
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }
  cp_wait<IDXF ? 1 : 0>();
  if constexpr (WS || !ONE) csync<WS, NT>();   
  if constexpr (!FLAT && (MODE & 8) != 0) {
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   
    bool one = false;
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)pgr[0][k] << p.lrb) + col;   
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   
      if (k < PRE && k < ntiles) issue_kv(k, false, ONE ? pgr[k] : (const int*)nullptr);   
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }
  if constexpr (IDXF) {   
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   
      float sv, cv;
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();
  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;
  if constexpr (QDIR) {
    constexpr int RP4 = NT / 4;                    
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   
    if constexpr (WS) {   
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   
  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   
      } else {                          
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   
  }
  constexpr int MT = 1;                    
  constexpr int NROW = (L == 1) ? 1 : 2;   
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    
  const int wgi = hk;          
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  if constexpr (L == 1) {
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {   
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];   
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   
  }
  float cr[2] = {0.f, 0.f};   
  const float ssc = sl2;   
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
    float* oz = &o[0][0][0];   
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  const int ckey = tid >> 2, cq = tid & 3;   
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  constexpr bool STSM_ON = !FLAT;
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   
  uint32_t i_lo = 0, i_span = 0;
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  int i_cur = 0, cnt2 = 0;   
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   
      if constexpr (WS) {
      bool patched;
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();   
      __syncthreads();       
    }
    const int st = st_c;
    float s[32];
    wgmma_fence();
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    wgmma_commit();
    if constexpr (!WS) {   
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;   
    uint8_t* vtb = vtb_c;
      if (jj == 0) {   
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();   
      if (LSYNC || LSYNCN) {   
    } else wgsync(wgi);   
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    if constexpr (WS) {   
      mbar_arrive(&S.empty[st]);
    }
    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    if (!chk) {
      mlo *= ssc;   
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
         mlo = quad_max(mlo); mhi = quad_max(mhi);    
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
      }
    }
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {   
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {   
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   
#pragma unroll 1
        for (;;) {   
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {   
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }   
#undef EXQ
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          wgmma_commit();
      }
      float* od = &o[0][0][0];
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    PROF_TILE;
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   
  l_r[1] = 0.25f * lacc[2];
  }
  bool do_red = true;
  if (L == 1) {
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
      constexpr bool BULKRED = PADWS;
      constexpr int PSTR = WSR<PADWS>::STR;                        
      float* pbuf = reinterpret_cast<float*>(S.v);
      if (do_red) {   
    #pragma unroll
      for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * WSR<PADWS>::STR;
        if constexpr (BULKRED) {   
    #pragma unroll
          for (int c = 0; c < 2; ++c)
    #pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(pbuf + hh * PSTR + 16 * tig + 8 * c + t4) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
          if (tig == 0) {   
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL) = make_float4(lsum * f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          continue;
        } else if constexpr (L == 1) {
    #pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(WSL_AT(PADWS, ((bp * p.nc + copy) * L + j) * 16 + hh), lsum * f);
      }
      }
      if constexpr (BULKRED) {
        fence_proxy_async();   
        csync<WS, NT>();
        if (tid == 0) {
          bulk_red_add_f32(p.ws_acc + ((ix_t)((bp * p.nc + copy) * L) * 16) * WSR<PADWS>::STR, pbuf,
                           L * 16 * WSR<PADWS>::STR * 4);
          bulk_commit();
          bulk_wait_all();
          fence_proxy_async_global();   
        }
      }
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
  } else if (!FLAT && M_COOP) {
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    
    int R = fdiv_i(L * 16 + nact - 1, nact);          
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L, PADWS>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  if (p.nc == 1) {
    fin_nc1<L, PADWS, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, PADWS>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
   __syncthreads();                   
  }
  return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();   
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  csync<WS, NT>();
  if (tid == 0) {
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else   if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L, false>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   
        pdl_wait();     
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  constexpr bool fpart = L == 1;   
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {   
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   
  int vc = c;
  if (!fpart) {   
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {   
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}
}  
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   
  typedef void (*KernFn)(const Params);
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (cl || pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;   
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  const bool pdl = ((tma >> 16) & 1);   
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""
PUB_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""
PUB_MOD = None
PUB_INV_FREQ = {}
PUB_WS = {}
PUB_NUM_SMS = {}
def pub_cached(cache, key, make):
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value
PUB_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}
def pub_build():
    _t0 = time.time()
    ext = load_inline(
        name="okc_attn_pubk_890809c_90a", cpp_sources=PUB_CPP_SRC, cuda_sources=PUB_CUDA_SRC, functions=["run"],
        build_directory=tempfile.mkdtemp(prefix="okc_attn_pubk_"),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
        verbose=False,
    )
    
    return ext


def pub_module():
    return PUB_MOD


def pub_inv_freq(theta, device, n_pairs=PUB_HEAD_DIM // 2):
    

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return pub_cached(PUB_INV_FREQ, (float(theta), str(device), n_pairs), make)

def pub_workspace(n_rows, device):
    
    key = str(device)
    ws = PUB_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * PUB_WS_ROW:
        n = max(n_rows, PUB_WORKSPACE_MIN_ROWS)
        ws = (torch.zeros(n * PUB_WS_ROW, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        PUB_WS[key] = ws
    return ws


def pub_num_sms(device):
    return pub_cached(PUB_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def pub_splits(tiles, quota):
    
    return max(1, min(tiles, quota))


def pub_copies(n, cap):
    
    return max(1, min(n, cap))


def pub_headroom(target):
    
    return (target * PUB_PLAN_HEADROOM_NUM) // PUB_PLAN_HEADROOM_DEN


def pub_plan(B, pairs, L, window, max_pages, P, device):
    sms = pub_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= PUB_MAX_BATCH:
        
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + PUB_TILE_KEYS - 1) // PUB_TILE_KEYS)
    reqs = B * pairs
    if not window:
        
        if L == 8:
            n = pub_splits(tiles, pub_headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=pub_copies(n, 8))
        n = pub_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=pub_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        
        n = pub_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        
        
        n = pub_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        
        n = pub_splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        n = pub_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    
    
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = pub_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=pub_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=pub_copies(ncl, 4))


def pub_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = pub_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = PUB_TUNED.get((B, L, bool(window), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            plan["flat"] = 0
            if "ncl" not in override:
                plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
            plan["n_splits"] = plan["cs"] * plan["ncl"]
            if "nc" not in override:
                plan["nc"] = pub_copies(plan["ncl"], 4)
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else pub_copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    
    if flat:   
        coop = int(plan.get("coop", int(L == 8 and
                                        n_splits * pairs <= 2 * pub_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * pub_num_sms(device))))
    use_pdl = bool(pdl)
    
    tma = int(plan.get("tma", 0)) | (coop << PUB_COOP_BIT) | (int(use_pdl) << PUB_PDL_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = pub_workspace(B * pairs * nc * L * PUB_Q_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    (_mod or pub_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], pub_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma)
    return out


def pub_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == PUB_HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in PUB_SUPPORTED_Q_LENS and cfg["batch"] <= PUB_MAX_BATCH and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= PUB_MAX_REQUEST_PAIRS)


def _rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = pub_inv_freq(theta, x.device, d // 2)
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)



def pub_fits(data):
    
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < PUB_INDEX_LIMIT and data["page_table"].numel() < PUB_INDEX_LIMIT
            and out_elems < PUB_INDEX_LIMIT)



def pub_warm():
    
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    for bsz, length, seqs in ((1, 1, [300]), (1, 8, [300]), (2, 1, [300, 500]), (2, 8, [300, 500]), (2, 8, [4000, 4000])):
        hq, hkv, d = 16, 2, 64
        rows_each = [sq + length for sq in seqs]
        total = sum(rows_each)
        qkv = torch.randn((bsz, length, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((total, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((total, 1, hkv, d), device=device).to(FP8)
        maxrows = max(rows_each)
        table = torch.full((bsz, maxrows), -1, dtype=torch.int32, device=device)
        locs = []
        base = 0
        for i, r in enumerate(rows_each):
            table[i, :r] = torch.arange(base, base + r, dtype=torch.int32, device=device)
            locs.append(torch.arange(base + r - length, base + r, dtype=torch.int64, device=device))
            base += r
        seq_t = torch.tensor(seqs, dtype=torch.int32, device=device)
        data = {"qkv": qkv, "positions": torch.repeat_interleave(seq_t.to(torch.int64), length) + torch.arange(length, device=device).repeat(bsz),
                "cache_loc": torch.cat(locs), "k_cache": kc, "v_cache": vc, "k_scale": torch.tensor(1.0, device=device),
                "v_scale": torch.tensor(1.0, device=device), "page_table": table, "seq_lens": seq_t,
                "config": {"batch": bsz, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                           "page_size": 1, "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875,
                           "sm_scale": 0.125, "kv_scale": 1.0}}
        o = pub_launch(data)
        torch.cuda.synchronize()
        


PUB_SLIDING_ROUTES = {(1, 1), (16, 1), (32, 1)}   


_build_async('pub', pub_build)
_build_async('c4l1', _build_c4l1)

def _c4_tickets(device) -> torch.Tensor:
    key = str(device)
    if key not in _C4_TICKETS:
        _C4_TICKETS[key] = torch.zeros(C4_L1_MAXB * 8, dtype=torch.int32, device=device)
    return _C4_TICKETS[key]


def _c4_l1_ok(cfg) -> bool:
    page = cfg["page_size"]
    return (C4_L1 and cfg["window"] == 0 and cfg["q_len"] == 1 and C4_L1_MIN_BATCH <= cfg["batch"] <= C4_L1_MAXB
            and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0 and cfg["num_kv_heads"] <= 16
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and page >= 1 and (page & (page - 1)) == 0)


def _c4_l1_forward(data, cfg) -> torch.Tensor:
    batch = cfg["batch"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"].view(batch, -1)
    device = qkv.device
    npairs = hkv // 2
    G = 2 * _SM_COUNT
    ws = torch.empty((G + batch) * npairs * (16 * 66), dtype=torch.float32, device=device)
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=device)
    _ext_c4.launch(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
                   data["k_scale"], data["v_scale"], out, ws, _c4_tickets(device),
                   G, hq, hkv, page.bit_length() - 1, cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS)
    return out


def _c4_warm():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    for bsz, seq, hkv in ((9, 300, 2), (16, 64, 2), (9, 5000, 2)):
        hq, d = 8 * hkv, 64
        rows = seq + 8
        qkv = torch.randn((bsz, 1, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        table = torch.arange(bsz * rows, dtype=torch.int32, device=device).view(bsz, rows)
        pos = torch.full((bsz,), seq, dtype=torch.int64, device=device)
        cache_loc = torch.arange(bsz, dtype=torch.int64, device=device) * rows + pos
        data = {"qkv": qkv, "positions": pos, "cache_loc": cache_loc, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, device=device), "v_scale": torch.tensor(1.0, device=device),
                "page_table": table, "seq_lens": torch.full((bsz,), seq, dtype=torch.int32, device=device),
                "config": {"batch": bsz, "q_len": 1, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                           "page_size": 1, "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875,
                           "sm_scale": 0.125, "kv_scale": 1.0}}
        _c4_l1_forward(data, data["config"])
    torch.cuda.synchronize()
    








C4_L8 = True
C4_L8_MIN_BATCH = 17   
C4_L8_MAXB = 256

C4_L8_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>
#define L8_PP 1
#define L8_H1 1
#define L8_UNI 1
#define L8_TWH 10000000
#define L8_QSS 1
#define L8_NPW 4






















#include <type_traits>
#ifndef L8_NOCONS
#define L8_NOCONS 0
#endif
#ifndef L8_ONEHEAD
#define L8_ONEHEAD 0
#endif
#ifndef L8_STAGES
#define L8_STAGES 4
#endif
#ifndef L8_PMB
#define L8_PMB 10             
#endif
#ifndef L8_PLA
#define L8_PLA 3
#endif
#ifndef L8_NPW
#define L8_NPW 8             
#endif
#ifndef L8_NCWG
#define L8_NCWG 2            
#endif
#ifndef L8_SETMAXNREG
#define L8_SETMAXNREG 0      
#endif
#ifndef L8_PDEC
#define L8_PDEC 40
#endif
#ifndef L8_PP
#define L8_PP 0              
#endif
#ifndef L8_PVW
#define L8_PVW 0             
#endif
#ifndef L8_H1
#define L8_H1 0              
#endif
#ifndef L8_UNI
#define L8_UNI 0             
#endif
#ifndef L8_TWH
#define L8_TWH 0             
#endif
#ifndef L8_QPAD
#define L8_QPAD 0            
#endif
#ifndef L8_QSS
#define L8_QSS 0             
#endif
#ifndef L8_TMAX
#define L8_TMAX 0            
#endif
#ifndef L8_CVH
#define L8_CVH 0             
#endif
#ifndef L8_CVL
#define L8_CVL 0             
#endif
#ifndef L8_FLAG
#define L8_FLAG 0            
#endif
#ifndef L8_POLY
#define L8_POLY 0            
#endif
#ifndef L8_ABL
#define L8_ABL 0             
#endif
namespace c4l8 {
constexpr int SKEYS = 128;
constexpr int ROWB = 128;
constexpr int POOL_BYTES = SKEYS * ROWB;
constexpr int STAGE_BYTES = 2 * POOL_BYTES;      
constexpr int MAXB = 256;
constexpr int NPW = L8_NPW;                      
constexpr int NCWG = L8_NCWG;                    
constexpr int GPW = 1;                             
static_assert(L8_NCWG == 2, "WIDE: two warpgroups, one kv head each");
constexpr int NSUBREC = NCWG / 2;                  
constexpr int NCT = 128 * NCWG;                  
constexpr int NPT = 32 * NPW;                    
constexpr int NT = NPT + NCT;                    
constexpr int STAGES = L8_STAGES;
constexpr int PLA = L8_PLA;
constexpr int RPW = SKEYS / NPW;                 
constexpr int NI = RPW / 4;                      
constexpr int LMAX = 8;
constexpr int GK = 128;                          
constexpr int RT = 128;                          
constexpr int RECF = RT * 66;                    
constexpr int RECF2 = NSUBREC * RECF;             
constexpr int BAR_CONS = 1;                      
constexpr int BAR_PROD = 2;
constexpr int BAR_WG = 3;
constexpr int BAR_PP = 5;                        
constexpr int NVT = L8_PVW ? 2 : 1;              
constexpr int QS = L8_QPAD ? 80 : 64;            
static_assert(!(L8_PP && L8_ONEHEAD), "ping-pong needs both warpgroups in the loop");
constexpr float TAU = 8.0f;                      
struct L8Params {
  const uint16_t* __restrict__ qkv;
  const int* __restrict__ seq_lens;
  const int64_t* __restrict__ cache_loc;
  const int* __restrict__ table;
  uint8_t* __restrict__ kc;
  uint8_t* __restrict__ vc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  uint16_t* __restrict__ out;
  float* __restrict__ rec;
  int* __restrict__ flags;                 
  int B, L, G, Hq, Hkv, npairs, qkv_stride, table_stride, row_bytes, page_shift;
  float scale_base, eps;
};
constexpr int64_t smem_bytes() {
  return 1024 + (int64_t)STAGES * STAGE_BYTES + NCWG * NVT * GK * 128 + 2 * 64 * QS + 2 * 2 * LMAX * 64 + (MAXB + 1) * 4 + 16 * 4 + 16
         + 8 * (2 * STAGES) + 64;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t mbar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
#if L8_TWH > 0
  asm volatile("{\n.reg .pred p;\nL8W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra L8W_%=;\n}\n"
               :: "r"(a), "r"(parity), "r"((uint32_t)L8_TWH) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nL8W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L8W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int count) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void sts128(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -126.0f);
  const float t = x + 12582912.0f;                       
  const float xi = t - 12582912.0f;
  const float f = x - xi;                                 
  float p = fmaf(0.009618129f, f, 0.055504109f);
  p = fmaf(p, f, 0.240226507f);
  p = fmaf(p, f, 0.693147181f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));   
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo, float hi) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo)); return (uint32_t)d;
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float* x) {
  uint2 r;
  r.x = pack_e4m3x2(x[0], x[1]) | (pack_e4m3x2(x[2], x[3]) << 16);
  r.y = pack_e4m3x2(x[4], x[5]) | (pack_e4m3x2(x[6], x[7]) << 16);
  return r;
}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ void rms8(float* x, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_operand(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1u << 16;
  d |= (uint64_t)(1024u >> 4) << 32;
  d |= (uint64_t)1u << 62;
  return d;
}
__device__ __forceinline__ void wgmma_e4m3_rs_n64(float* d, const uint32_t* a, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_nosw(uint32_t smem_addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)(lbo >> 4) << 16;
  d |= (uint64_t)(sbo >> 4) << 32;
  return d;                                     
}
__device__ __forceinline__ void wgmma_e4m3_ss_n128(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
               "%64, %65, p, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_e4m3_rs_n128(float* d, const uint32_t* a, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
               "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
               "{%64,%65,%66,%67}, %68, p, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_f16_rs_n64_tB(float* d, const uint32_t* a, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  unsigned short s = (unsigned short)v; uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ void e4m3x4_to_f16x2x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__global__ void __launch_bounds__(NT, 1) l8_kernel(const L8Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   
  uint8_t* stages = smem;
  uint8_t* sV16 = stages + STAGES * STAGE_BYTES;                   
  uint8_t* q8 = sV16 + NCWG * NVT * GK * 128;                      
  uint8_t* stashK = q8 + 2 * 64 * QS;                              
  uint8_t* stashV = stashK + 2 * LMAX * 64;                        
  int* Ps = reinterpret_cast<int*>(stashV + 2 * LMAX * 64);        
  int* s_wsum = Ps + (MAXB + 1);                                   
  const uint32_t mbar0 = (smem_u32(s_wsum + 16) + 15u) & ~15u;     
  auto MB_FULL = [&](int slot) { return mbar0 + 8u * (uint32_t)slot; };
  auto MB_EMPTY = [&](int slot) { return mbar0 + 8u * (uint32_t)(STAGES + slot); };
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int B = p.B, L = p.L;
  const int ci = blockIdx.x, pair = blockIdx.y, npairs = p.npairs;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float scale2 = p.scale_base * kscale;
  const int ps = p.page_shift, pmask = (1 << ps) - 1;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(MB_FULL(s), (uint32_t)(NPT + NPW)); mbar_init(MB_EMPTY(s), (uint32_t)(4 * NCWG)); }
    fence_mbar_init();
  }
  int base = 0;
  for (int c0 = 0; c0 < B; c0 += NT) {
    const int b = c0 + tid;
    int len = 0;
    if (b < B) len = p.seq_lens[b] + L;
    int x = len;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_wsum[warp] = x;
    __syncthreads();
    int woff = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < NT / 32; ++w) { const int v = s_wsum[w]; tot += v; if (w < warp) woff += v; }
    if (b < B) Ps[b] = base + woff + x - len;
    base += tot;
    __syncthreads();
  }
  const int T = base;
  if (tid == 0) Ps[B] = T;
  __syncthreads();
  const int Gd = min(p.G, T);
  if (ci >= Gd) return;
  const int kbeg = (int)(((int64_t)ci * T) / Gd);
  const int kend = (int)(((int64_t)(ci + 1) * T) / Gd);
  int b0;
  {
    int lo = 0, hi = B;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (Ps[mid] <= kbeg) lo = mid; else hi = mid; }
    b0 = lo;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   
  int gs = 0;   
  if (warp < NPW) {
#if L8_SETMAXNREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(L8_PDEC) : "memory");
#endif
    const int pw = warp;
    const int ch = lane & 7, r0 = lane >> 3;
    const uint32_t wbase = (uint32_t)pw * RPW * ROWB;
    const uint32_t dst_e = (uint32_t)(r0 * ROWB + ((ch ^ r0) << 4));
    const uint32_t dst_o = (uint32_t)((r0 + 4) * ROWB + ((ch ^ (r0 + 4)) << 4));
    const uint8_t* kc = p.kc + (size_t)pair * 128;
    const uint8_t* vc = p.vc + (size_t)pair * 128;
    const int tmax = p.table_stride - 1;
    const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
    const int pd8 = (tid & 7) * 8;
    for (int b = b0; b < B && Ps[b] < kend; ++b) {
      const int seq = p.seq_lens[b];
      const int Pb = Ps[b], Pb1 = Ps[b + 1];
      const int klo = max(kbeg, Pb) - Pb;
      const int khi = min(kend, Pb1) - Pb;
      const int kcached = min(khi, seq);
      const int nst = (khi - klo + SKEYS - 1) / SKEYS;
      const bool has_own = khi > kcached;                 
      if (has_own) {
        bar_sync(BAR_PROD, NPT);                            
        if (tid < 128) {
          const int hh = tid >> 6, j = (tid >> 3) & 7;
          const int t = seq + j;
          if (t >= klo && t < khi) {
            const uint16_t* row = p.qkv + ((size_t)b * L + j) * p.qkv_stride;
            const uint4 kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hh) * 64 + pd8);
            const uint4 vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hh) * 64 + pd8);
            const int64_t loc = p.cache_loc[(size_t)b * L + j];
            const size_t goff = (size_t)loc * p.row_bytes + (size_t)pair * 128 + hh * 64 + pd8;
            float x[8];
            bf16x8_to_f32(kraw, x);
            rms8(x, p.eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= rk;
            const uint2 kq = pack_e4m3x8(x);
            *reinterpret_cast<uint2*>(p.kc + goff) = kq;
            *reinterpret_cast<uint2*>(stashK + (hh * LMAX + j) * 64 + pd8) = kq;
            bf16x8_to_f32(vraw, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= rv;
            const uint2 vq = pack_e4m3x8(x);
            *reinterpret_cast<uint2*>(p.vc + goff) = vq;
            *reinterpret_cast<uint2*>(stashV + (hh * LMAX + j) * 64 + pd8) = vq;
          }
        }
        bar_sync(BAR_PROD, NPT);                            
      }
      const int* tab = p.table + (size_t)b * p.table_stride;
      int pq[PLA];
      auto load_pid = [&](int s) -> int {
        const int t = min(klo + s * SKEYS + pw * RPW + lane, kcached - 1);
        return __ldg(tab + min(max(t, 0) >> ps, tmax));
      };
#pragma unroll
      for (int k = 0; k < PLA; ++k) pq[k] = load_pid(k);
      for (int s = 0; s < nst; ++s, ++gs) {
        const int slot = gs % STAGES;
        if (gs >= STAGES) mbar_wait(MB_EMPTY(slot), (uint32_t)((gs / STAGES) - 1) & 1u);
        const uint32_t sbase = smem_u32(stages + slot * STAGE_BYTES);
        const int t0 = klo + s * SKEYS + pw * RPW;
        const bool any_own = (t0 + RPW > kcached) && (t0 < khi);   
        if (!any_own) {
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int j = r0 + 4 * i;
            const int pid = __shfl_sync(0xffffffffu, pq[0], j);
            const int t = t0 + j;
            const bool valid = t < kcached;
            const int64_t rowi = valid ? ((ps == 0) ? (int64_t)pid : (((int64_t)pid << ps) | (t & pmask))) : 0;
            const size_t goff = (size_t)rowi * p.row_bytes + ch * 16;
            const uint32_t dst = sbase + wbase + ((i & 1) ? dst_o : dst_e) + (uint32_t)(i >> 1) * (8 * ROWB);
            cp_async_16(dst, kc + goff, valid ? 16 : 0);
            cp_async_16(dst + POOL_BYTES, vc + goff, valid ? 16 : 0);
          }
        } else {
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int j = r0 + 4 * i;
            const int pid = __shfl_sync(0xffffffffu, pq[0], j);
            const int t = t0 + j;
            const bool valid = t < kcached;
            const bool own = (t >= kcached) && (t < khi);
            const uint32_t dst = sbase + wbase + ((i & 1) ? dst_o : dst_e) + (uint32_t)(i >> 1) * (8 * ROWB);
            if (!own) {
              const int64_t rowi = valid ? ((ps == 0) ? (int64_t)pid : (((int64_t)pid << ps) | (t & pmask))) : 0;
              const size_t goff = (size_t)rowi * p.row_bytes + ch * 16;
              cp_async_16(dst, kc + goff, valid ? 16 : 0);
              cp_async_16(dst + POOL_BYTES, vc + goff, valid ? 16 : 0);
            } else {
              const int jt = t - seq;                                           
              const int so = ((ch >> 2) * LMAX + jt) * 64 + (ch & 3) * 16;     
              sts128(dst, *reinterpret_cast<const uint4*>(stashK + so));
              sts128(dst + POOL_BYTES, *reinterpret_cast<const uint4*>(stashV + so));
            }
          }
          fence_proxy_async();                                      
        }
        cp_async_mbar_arrive_noinc(MB_FULL(slot));
        __syncwarp();
        if (lane == 0) mbar_arrive(MB_FULL(slot));                  
#pragma unroll
        for (int k = 0; k + 1 < PLA; ++k) pq[k] = pq[k + 1];
        pq[PLA - 1] = load_pid(s + PLA);
      }
    }
    cp_async_wait_all();
    return;
  }
#if L8_SETMAXNREG
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(L8_SETMAXNREG) : "memory");
#endif
  const int ct = tid - NPT;                
#if L8_UNI
  const int wg = __shfl_sync(0xffffffffu, ct >> 7, 0);   
#else
  const int wg = ct >> 7;                  
#endif
  const int ctid = ct & 127;
  const int wq = ctid >> 5, g_row = lane >> 2, t4 = lane & 3;
  const int h = wg & 1;                    
  const int gp = wg >> 1;                  
  const int d8 = (ct & 7) * 8;
  uint8_t* mytile = sV16 + wg * (NVT * GK * 128);
  const int cv_kk = ctid;                  
#if L8_CVL
  const int cvl_j = ctid & 7, cvl_c = (ctid >> 3) & 3, cvl_g = ctid >> 5;
  const int cvl_src = (cvl_j + 32 * cvl_g) * ROWB + (((4 * h + cvl_c) ^ cvl_j) << 4);
  const int cvl_d0 = (cvl_j + 32 * cvl_g) * 128 + (((2 * cvl_c) ^ cvl_j) << 4);
  const int cvl_d1 = (cvl_j + 32 * cvl_g) * 128 + (((2 * cvl_c + 1) ^ cvl_j) << 4);
#endif
  const int j_tok = g_row;
#if L8_ONEHEAD
  const bool skip_math = (h == 1);
#else
  constexpr bool skip_math = false;
#endif
#if L8_PP
  if (wg == 1) bar_arrive(BAR_PP + 0, 256);                       
#endif
  for (int b = b0; b < B && Ps[b] < kend; ++b) {
    const int seq = p.seq_lens[b];
    const int Pb = Ps[b], Pb1 = Ps[b + 1];
    const int klo = max(kbeg, Pb) - Pb;
    const int khi = min(kend, Pb1) - Pb;
    const int nst = (khi - klo + SKEYS - 1) / SKEYS;
    const int vis_hi = seq + j_tok;
    const int vis_all = min(khi, seq + 1);                  
#pragma unroll
    for (int k = 0; k < 1024 / NCT; ++k) {
      const int i = ct + NCT * k;
      const int rr = i >> 3, hh = rr >> 6, row = rr & 63, qh = row >> 3, j = row & 7;
      const uint4 qraw = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride
                                                         + (size_t)(pair * 16 + hh * 8 + qh) * 64 + d8);
      float x[8];
      bf16x8_to_f32(qraw, x);
      rms8(x, p.eps);
#if L8_QSS
      *reinterpret_cast<uint2*>(q8 + hh * 4096 + (((row >> 3) * 4 + (d8 >> 4)) << 7) + ((row & 7) << 4) + (d8 & 8)) = pack_e4m3x8(x);
#else
      *reinterpret_cast<uint2*>(q8 + rr * QS + d8) = pack_e4m3x8(x);
#endif
    }
#if L8_QSS
    fence_proxy_async();                                            
#endif
    bar_sync(BAR_CONS, NCT);
    float S[64], O[32];
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) O[i] = 0.f;
    uint32_t qa[2][4];
    uint32_t pa[8][4];
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, a0 = 1.f, a1 = 1.f;
    bool pending = false;
    const uint8_t* qtile = q8 + h * (64 * QS);
    const uint32_t qsa = smem_u32(q8) + (uint32_t)h * 4096u;          
    (void)qtile; (void)qsa;
    for (int s = 0; s < nst; ++s, ++gs) {
      const int slot = gs % STAGES;
      mbar_wait(MB_FULL(slot), (uint32_t)(gs / STAGES) & 1u);
      fence_proxy_async();
      const uint32_t kst = smem_u32(stages + slot * STAGE_BYTES);
      const uint8_t* slotV = stages + slot * STAGE_BYTES + POOL_BYTES;
      const int tbase = klo + s * SKEYS;
      uint8_t* tbuf = mytile + (L8_PVW ? (s & 1) * (GK * 128) : 0);   
      const uint32_t tvb = smem_u32(tbuf);
#if L8_NOCONS
      {
        uint32_t kw, vw;
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kw) : "r"(kst + (uint32_t)(ctid * ROWB) + h * 64) : "memory");
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vw) : "r"(kst + POOL_BYTES + (uint32_t)(ctid * ROWB) + h * 64) : "memory");
        O[0] += __uint_as_float(kw & 0x007f0000u) * 1e-30f + __uint_as_float(vw & 0x007f0000u) * 1e-30f;
      }
      if (false)
#endif
      if (!skip_math) {
#pragma unroll 1
      for (int uu = 0; uu < GPW; ++uu) {
        const int t0 = tbase;
        const uint32_t slotK = kst + (uint32_t)(h * 64);
#if L8_CVH && L8_ABL != 1
        uint4 vv[4];
#pragma unroll
        for (int i4 = 0; i4 < 4; ++i4) {
#if L8_CVL
          vv[i4] = *reinterpret_cast<const uint4*>(slotV + cvl_src + i4 * 1024);
#else
          vv[i4] = *reinterpret_cast<const uint4*>(slotV + cv_kk * ROWB + (((4 * h + i4) ^ (cv_kk & 7)) << 4));
#endif
        }
#endif
#if L8_QSS
        wgmma_fence();
#if L8_ABL != 4
        wgmma_e4m3_ss_n128(S, desc_nosw(qsa, 128u, 512u), desc_sw128(slotK), 0u);           
        wgmma_e4m3_ss_n128(S, desc_nosw(qsa + 256u, 128u, 512u), desc_sw128(slotK + 32u), 1u);   
#else
        S[0] += 1e-30f;
#endif
        wgmma_commit();
#else
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const uint8_t* qrow = qtile + (wq * 16 + g_row) * QS + ks * 32 + t4 * 4;
          qa[ks][0] = *reinterpret_cast<const volatile uint32_t*>(qrow);
          qa[ks][1] = *reinterpret_cast<const volatile uint32_t*>(qrow + 8 * QS);
          qa[ks][2] = *reinterpret_cast<const volatile uint32_t*>(qrow + 16);
          qa[ks][3] = *reinterpret_cast<const volatile uint32_t*>(qrow + 8 * QS + 16);
        }
        wgmma_fence();
#if L8_ABL != 4
        wgmma_e4m3_rs_n128(S, qa[0], desc_sw128(slotK), 0u);
        wgmma_e4m3_rs_n128(S, qa[1], desc_sw128(slotK + 32u), 1u);
#else
        S[0] += __uint_as_float(qa[0][0] & 0x007f0000u) * 1e-30f;
#endif
        wgmma_commit();
#endif
#if L8_ABL != 1
#pragma unroll
        for (int i4 = 0; i4 < 4; ++i4) {
#if L8_CVH
          const uint4 v = vv[i4];
#elif L8_CVL
          const uint4 v = *reinterpret_cast<const uint4*>(slotV + cvl_src + i4 * 1024);
#else
          const uint4 v = *reinterpret_cast<const uint4*>(slotV + cv_kk * ROWB + (((4 * h + i4) ^ (cv_kk & 7)) << 4));
#endif
          uint4 f0, f1;
#if L8_H1
          e4m3x4_to_f16x2x2(v.x, f0.x, f0.y); e4m3x4_to_f16x2x2(v.y, f0.z, f0.w);
          e4m3x4_to_f16x2x2(v.z, f1.x, f1.y); e4m3x4_to_f16x2x2(v.w, f1.z, f1.w);
#else
          f0.x = e4m3x2_to_f16x2(v.x); f0.y = e4m3x2_to_f16x2(v.x >> 16);
          f0.z = e4m3x2_to_f16x2(v.y); f0.w = e4m3x2_to_f16x2(v.y >> 16);
          f1.x = e4m3x2_to_f16x2(v.z); f1.y = e4m3x2_to_f16x2(v.z >> 16);
          f1.z = e4m3x2_to_f16x2(v.w); f1.w = e4m3x2_to_f16x2(v.w >> 16);
#endif
#if L8_CVL
          *reinterpret_cast<uint4*>(tbuf + cvl_d0 + i4 * 1024) = f0;             
          *reinterpret_cast<uint4*>(tbuf + cvl_d1 + i4 * 1024) = f1;             
#else
          uint8_t* row = tbuf + cv_kk * 128;
          const int lc = 2 * i4;
          *reinterpret_cast<uint4*>(row + ((lc ^ (cv_kk & 7)) << 4)) = f0;
          *reinterpret_cast<uint4*>(row + (((lc + 1) ^ (cv_kk & 7)) << 4)) = f1;
#endif
        }
#endif
        fence_proxy_async();
        bar_sync(BAR_WG + wg, 128);                                
        wgmma_wait<0>();
#pragma unroll
        for (int i = 0; i < 64; ++i) fence_operand(S[i]);
#if L8_PP
        bar_sync(BAR_PP + wg, 256);                                
#endif
#if L8_ABL != 2
        {
        const bool interior = (t0 + GK <= vis_all);
        if (!interior) {
#pragma unroll
          for (int i = 0; i < 64; ++i) {
            const int key = t0 + 8 * (i >> 2) + 2 * t4 + (i & 1);
            const bool ok = (key < khi) && (key <= vis_hi);
            if (!ok) S[i] = -INFINITY;
          }
        }
#if L8_TMAX
        float mx0 = fmaxf(fmaxf(fmaxf(fmaxf(fmaxf(S[0], S[1]), fmaxf(S[4], S[5])), fmaxf(fmaxf(S[8], S[9]), fmaxf(S[12], S[13]))), fmaxf(fmaxf(fmaxf(S[16], S[17]), fmaxf(S[20], S[21])), fmaxf(fmaxf(S[24], S[25]), fmaxf(S[28], S[29])))), fmaxf(fmaxf(fmaxf(fmaxf(S[32], S[33]), fmaxf(S[36], S[37])), fmaxf(fmaxf(S[40], S[41]), fmaxf(S[44], S[45]))), fmaxf(fmaxf(fmaxf(S[48], S[49]), fmaxf(S[52], S[53])), fmaxf(fmaxf(S[56], S[57]), fmaxf(S[60], S[61])))));
        float mx1 = fmaxf(fmaxf(fmaxf(fmaxf(fmaxf(S[2], S[3]), fmaxf(S[6], S[7])), fmaxf(fmaxf(S[10], S[11]), fmaxf(S[14], S[15]))), fmaxf(fmaxf(fmaxf(S[18], S[19]), fmaxf(S[22], S[23])), fmaxf(fmaxf(S[26], S[27]), fmaxf(S[30], S[31])))), fmaxf(fmaxf(fmaxf(fmaxf(S[34], S[35]), fmaxf(S[38], S[39])), fmaxf(fmaxf(S[42], S[43]), fmaxf(S[46], S[47]))), fmaxf(fmaxf(fmaxf(S[50], S[51]), fmaxf(S[54], S[55])), fmaxf(fmaxf(S[58], S[59]), fmaxf(S[62], S[63])))));
#else
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
          mx0 = fmaxf(mx0, fmaxf(S[i], S[i + 1]));
          mx1 = fmaxf(mx1, fmaxf(S[i + 2], S[i + 3]));
        }
#endif
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        mx0 *= scale2; mx1 *= scale2;
        const bool up0 = mx0 > m0 + TAU, up1 = mx1 > m1 + TAU;
        if (__any_sync(0xffffffffu, up0 || up1)) {
          a0 = up0 ? ex2(m0 - mx0) : 1.0f;
          a1 = up1 ? ex2(m1 - mx1) : 1.0f;
          m0 = up0 ? mx0 : m0;
          m1 = up1 ? mx1 : m1;
          l0 *= a0; l1 *= a1;
          pending = true;
        } else {
          pending = false;
        }
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
          float p0, p1, p2, p3;
          if ((i >> 2) < L8_POLY) {
            p0 = ex2_poly(fmaf(S[i], scale2, -m0)); p1 = ex2_poly(fmaf(S[i + 1], scale2, -m0));
            p2 = ex2_poly(fmaf(S[i + 2], scale2, -m1)); p3 = ex2_poly(fmaf(S[i + 3], scale2, -m1));
          } else {
            p0 = ex2(fmaf(S[i], scale2, -m0)); p1 = ex2(fmaf(S[i + 1], scale2, -m0));
            p2 = ex2(fmaf(S[i + 2], scale2, -m1)); p3 = ex2(fmaf(S[i + 3], scale2, -m1));
          }
          l0 += p0 + p1; l1 += p2 + p3;
          S[i] = p0; S[i + 1] = p1; S[i + 2] = p2; S[i + 3] = p3;
        }
        }
#else
        pending = false;
#endif
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
          const int k = i >> 3, hi = (i >> 2) & 1;
          pa[k][2 * hi] = pack_f16x2(S[i], S[i + 1]);
          pa[k][2 * hi + 1] = pack_f16x2(S[i + 2], S[i + 3]);
        }
#if L8_PP
        bar_arrive(BAR_PP + (wg ^ 1), 256);                       
#endif
#if L8_PVW
        if (pending) {
          wgmma_wait<0>();                                          
#pragma unroll
          for (int i = 0; i < 32; ++i) fence_operand(O[i]);
#else
#pragma unroll
        for (int i = 0; i < 32; ++i) fence_operand(O[i]);
        if (pending) {
#endif
#pragma unroll
          for (int n = 0; n < 8; ++n) { O[4 * n] *= a0; O[4 * n + 1] *= a0; O[4 * n + 2] *= a1; O[4 * n + 3] *= a1; }
        }
        wgmma_fence();
#if L8_ABL != 3
#pragma unroll
#if L8_UNI
        {
          const uint64_t dV = desc_sw128(tvb);                      
#pragma unroll
          for (int k = 0; k < 8; ++k) wgmma_f16_rs_n64_tB(O, pa[k], dV + (uint64_t)(k * 128), 1u);
        }
#else
        for (int k = 0; k < 8; ++k) wgmma_f16_rs_n64_tB(O, pa[k], desc_sw128(tvb + (uint32_t)k * 2048u), 1u);
#endif
#else
        O[0] += __uint_as_float(pa[0][0] & 0x007f0000u) * 1e-30f + __uint_as_float(pa[7][3] & 0x007f0000u) * 1e-30f;
#endif
        wgmma_commit();
#if L8_PVW
        wgmma_wait<1>();                                            
#else
        wgmma_wait<0>();
#pragma unroll
        for (int i = 0; i < 32; ++i) fence_operand(O[i]);
        bar_sync(BAR_WG + wg, 128);                                
#endif
      }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(MB_EMPTY(slot));                  
    }
#if L8_PVW
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < 32; ++i) fence_operand(O[i]);
#endif
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    {
      float* rec = p.rec + ((size_t)(ci + b) * npairs + pair) * RECF2 + (size_t)gp * RECF;
      const int row0 = h * 64 + wq * 16 + g_row, row1 = row0 + 8;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(rec + row0 * 64 + 8 * n + 2 * t4) = make_float2(O[4 * n], O[4 * n + 1]);
        *reinterpret_cast<float2*>(rec + row1 * 64 + 8 * n + 2 * t4) = make_float2(O[4 * n + 2], O[4 * n + 3]);
      }
      if (t4 == 0) {
        rec[RT * 64 + row0] = m0; rec[RT * 65 + row0] = l0;
        rec[RT * 64 + row1] = m1; rec[RT * 65 + row1] = l1;
      }
    }
#if L8_FLAG == 1
    __threadfence();                                              
#endif
    bar_sync(BAR_CONS, NCT);   
#if L8_FLAG
    if (ct == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(p.flags + b) : "memory");   
#endif
  }
#if L8_PP
  if (wg == 0) bar_sync(BAR_PP + 0, 256);                         
#endif
}
__global__ void __launch_bounds__(128) l8_merge_kernel(const L8Params p) {
  __shared__ int s_red[8];   
  const int B = p.B, L = p.L, npairs = p.npairs;
  const int bid = blockIdx.x;
  const int qh = bid & 7, hh = (bid >> 3) & 1, pair = (bid >> 4) % npairs, b = (bid >> 4) / npairs;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int j = tid >> 4, c = tid & 15;
  const int r = hh * 64 + qh * 8 + j;                                 
  const int hq = pair * 16 + hh * 8 + qh;
  const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + hq) * 64 + c * 4);
  int pb = 0, tt = 0;
  for (int i = tid; i < B; i += 128) { const int len = p.seq_lens[i] + L; tt += len; if (i < b) pb += len; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { pb += __shfl_xor_sync(0xffffffffu, pb, o); tt += __shfl_xor_sync(0xffffffffu, tt, o); }
  if (lane == 0) { s_red[warp] = pb; s_red[4 + warp] = tt; }
  __syncthreads();
  const int Pb = s_red[0] + s_red[1] + s_red[2] + s_red[3], T = s_red[4] + s_red[5] + s_red[6] + s_red[7];
  const int Pb1 = Pb + p.seq_lens[b] + L;
  const int Gd = min(p.G, T);
  const int i_lo = (int)(((int64_t)(Pb + 1) * Gd - 1) / T);
  const int i_hi = (int)(((int64_t)Pb1 * Gd - 1) / T);
  const int Gb = (i_hi - i_lo + 1) * NSUBREC;                      
#if L8_FLAG
  if (tid == 0) {
    const int need = i_hi - i_lo + 1;
    int got;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(got) : "l"(p.flags + b) : "memory");
      if (got >= need) break;
      __nanosleep(128);
    }
  }
  __syncthreads();
#endif
  const float* src0 = p.rec + ((size_t)(i_lo + b) * npairs + pair) * RECF2;
  const size_t rstride = (size_t)npairs * RECF2;
#if !L8_FLAG
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  float M = -1e30f, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k0 = 0; k0 < Gb; k0 += L8_PMB) {
    float mk[L8_PMB], lk[L8_PMB];
    float4 ok[L8_PMB];
#pragma unroll
    for (int q = 0; q < L8_PMB; ++q) {
      const int idx = min(k0 + q, Gb - 1);
      const float* rk = src0 + (size_t)(idx / NSUBREC) * rstride + (size_t)(idx % NSUBREC) * RECF;
      mk[q] = __ldcg(rk + RT * 64 + r);
      lk[q] = __ldcg(rk + RT * 65 + r);
      ok[q] = __ldcg(reinterpret_cast<const float4*>(rk + r * 64 + c * 4));
    }
    float Mb = M;
#pragma unroll
    for (int q = 0; q < L8_PMB; ++q) Mb = (k0 + q < Gb) ? fmaxf(Mb, mk[q]) : Mb;
    const float a = ex2(M - Mb);
    acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a; l *= a;
#pragma unroll
    for (int q = 0; q < L8_PMB; ++q) {
      const float f = (k0 + q < Gb) ? ex2(mk[q] - Mb) : 0.f;
      acc.x += ok[q].x * f; acc.y += ok[q].y * f; acc.z += ok[q].z * f; acc.w += ok[q].w * f;
      l += lk[q] * f;
    }
    M = Mb;
  }
  const float vscale = *p.v_scale;
  const float inv = __fdividef(vscale, l);
  float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
  float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                 __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
  uint2 ov;
  ov.x = f32x2_to_bf16x2(v[0], v[1]);
  ov.y = f32x2_to_bf16x2(v[2], v[3]);
  *reinterpret_cast<uint2*>(p.out + ((size_t)b * L + j) * (size_t)(p.Hq * 64) + (size_t)hq * 64 + c * 4) = ov;
#if L8_FLAG
  __syncthreads();                                                  
  if (tid == 0) {
    int* done = p.flags + (MAXB + 1) + b;
    const int d = atomicAdd(done, 1);
    if (d == npairs * 16 - 1) { p.flags[b] = 0; *done = 0; }       
  }
#endif
}
}  
void c4_l8_launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor table,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor out, torch::Tensor ws, torch::Tensor flags,
                  int64_t G, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, double scale_base, double eps) {
  c4l8::L8Params p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc.data_ptr());
  p.table = table.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.rec = ws.data_ptr<float>();
  p.flags = flags.data_ptr<int>();
  p.B = (int)seq_lens.size(0);
  p.L = (int)L;
  p.G = (int)G;
  p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.npairs = (int)(Hkv / 2);
  p.qkv_stride = (int)qkv.stride(0);
  p.table_stride = (int)table.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  p.page_shift = (int)page_shift;
  p.scale_base = (float)scale_base;
  p.eps = (float)eps;
  TORCH_CHECK(p.B <= c4l8::MAXB, "c4 l8: batch too large");
  TORCH_CHECK(L == c4l8::LMAX, "c4 l8: q_len must be 8");
  TORCH_CHECK(ws.numel() >= (int64_t)(G + p.B) * p.npairs * c4l8::RECF2, "c4 l8: workspace too small");
  TORCH_CHECK(flags.numel() >= 2 * (c4l8::MAXB + 1), "c4 l8: flags too small");
  TORCH_CHECK(cache_loc.numel() >= (int64_t)p.B * L, "c4 l8: cache_loc");
  const int smem = (int)c4l8::smem_bytes();
  static bool set = false;
  if (!set) {
    TORCH_CHECK(cudaFuncSetAttribute(c4l8::l8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "c4 l8: smem attr");
    TORCH_CHECK(cudaFuncSetAttribute(c4l8::l8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "c4 l8: carveout");
    set = true;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)G, (unsigned)p.npairs);
  c4l8::l8_kernel<<<grid, c4l8::NT, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "c4 l8: launch");
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(p.B * p.npairs * 16), 1u, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, c4l8::l8_merge_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "c4 l8: merge launch ", cudaGetErrorString(e));
  }
}
std::vector<int64_t> c4_l8_attrs() {
  cudaFuncAttributes a;
  TORCH_CHECK(cudaFuncGetAttributes(&a, c4l8::l8_kernel) == cudaSuccess, "c4 l8: attrs");
  int nb = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, c4l8::l8_kernel, c4l8::NT, (int)c4l8::smem_bytes());
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)c4l8::smem_bytes(), (int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &c4_l8_launch);
  m.def("attrs", &c4_l8_attrs);
}
"""
def _build_c4l8():
    _t0 = time.time()
    ext = load_inline(
        name="okc_attn_c4fg_l8_v11npw4_c6r_pb4_sf_dw_pmb10", cpp_sources="", cuda_sources=C4_L8_SRC, functions=None, with_cuda=True,
        verbose=True, build_directory=tempfile.mkdtemp(prefix="okc_attn_c4l8_"),
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode", "arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", "-DNDEBUG", "-Xptxas", "-v"],
    )
    return ext
_build_async('c4l8', _build_c4l8)
def _c4_l8_ok(cfg) -> bool:
    page = cfg["page_size"]
    return (C4_L8 and cfg["window"] == 0 and cfg["q_len"] == 8 and C4_L8_MIN_BATCH <= cfg["batch"] <= C4_L8_MAXB
            and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0 and cfg["num_kv_heads"] <= 16
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and page >= 1 and (page & (page - 1)) == 0)
_C4_L8_FLAGS = {}
def _c4_l8_flags(device) -> torch.Tensor:
    key = str(device)
    if key not in _C4_L8_FLAGS:
        _C4_L8_FLAGS[key] = torch.zeros(2 * (C4_L8_MAXB + 1), dtype=torch.int32, device=device)
    return _C4_L8_FLAGS[key]
def _c4_l8_forward(data, cfg) -> torch.Tensor:
    batch, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"].reshape(batch * L, -1)
    device = qkv.device
    npairs = hkv // 2
    G = _SM_COUNT
    ws = torch.empty((G + batch) * npairs * (128 * 66) * 1, dtype=torch.float32, device=device)
    out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=device)
    _ext_c4l8.launch(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
                     data["k_scale"], data["v_scale"], out, ws, _c4_l8_flags(device),
                     G, L, hq, hkv, page.bit_length() - 1, cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS)
    return out


def _c4_l8_warm():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    L = 8
    for bsz, seq, hkv in ((9, 300, 2), (16, 64, 2), (9, 5000, 2), (12, 0, 2), (10, 3, 2)):
        hq, d = 8 * hkv, 64
        rows = seq + L
        qkv = torch.randn((bsz, L, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        table = torch.arange(bsz * rows, dtype=torch.int32, device=device).view(bsz, rows)
        pos = (seq + torch.arange(L, dtype=torch.int64, device=device)).repeat(bsz)
        cache_loc = (torch.arange(bsz, dtype=torch.int64, device=device).view(bsz, 1) * rows + seq
                     + torch.arange(L, dtype=torch.int64, device=device).view(1, L)).reshape(-1)
        data = {"qkv": qkv, "positions": pos, "cache_loc": cache_loc, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, device=device), "v_scale": torch.tensor(1.0, device=device),
                "page_table": table, "seq_lens": torch.full((bsz,), seq, dtype=torch.int32, device=device),
                "config": {"batch": bsz, "q_len": L, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                           "page_size": 1, "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875,
                           "sm_scale": 0.125, "kv_scale": 1.0}}
        _c4_l8_forward(data, data["config"])
    torch.cuda.synchronize()
    





@triton.jit
def _fence_gpu(x):
    
    return tl.inline_asm_elementwise("fence.acq_rel.gpu;\nmov.b32 $0, $1;", "=r,r", [x],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _sliding_attn_kernel(
    qkv_ptr, seq_lens_ptr, cache_loc_ptr, table_ptr, kc_ptr, vc_ptr, kscale_ptr, vscale_ptr,
    invf_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, cnt_ptr,
    qkv_stride, table_stride,
    scale_base, qk_factor, eps,
    L: tl.constexpr, NBQ: tl.constexpr, R: tl.constexpr, NB: tl.constexpr, HQ: tl.constexpr,
    HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
    HAS_ROPE: tl.constexpr, NSPLIT: tl.constexpr, CHUNK: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % NSPLIT
    bh = pid // NSPLIT
    b = bh // HKV
    h = bh % HKV
    seq = tl.load(seq_lens_ptr + b)
    kscale = tl.load(kscale_ptr)
    vscale = tl.load(vscale_ptr)
    scale = scale_base * kscale  

    
    r = tl.arange(0, R)
    g = r // NBQ
    j = r % NBQ
    rmask = j < L
    d = tl.arange(0, D)
    dp = d ^ 1
    even = (d % 2) == 0
    wlo = seq + j - (WINDOW - 1)   

    
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    rs = lo + s * CHUNK
    re = tl.minimum(rs + CHUNK, seq)
    t0 = rs + tl.arange(0, BLOCK_N)
    kmask0 = t0 < re
    pg0 = tl.load(table_ptr + b * table_stride + t0 // PAGE, mask=kmask0, other=0)
    row0 = pg0.to(tl.int64) * PAGE + (t0 % PAGE).to(tl.int64)
    koff0 = row0[:, None] * (HKV * D) + h * D + d[None, :]
    k80 = tl.load(kc_ptr + koff0, mask=kmask0[:, None], other=0)
    v80 = tl.load(vc_ptr + koff0, mask=kmask0[:, None], other=0)

    
    tok = b * L + j
    qoff = tok[:, None] * qkv_stride + ((h * GROUP + g) * D)[:, None]
    x = tl.load(qkv_ptr + qoff + d[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps) * qk_factor
    x = x * rstd[:, None]
    if HAS_ROPE:
        
        jj = tl.arange(0, NBQ)
        invf = tl.load(invf_ptr + d // 2)
        angj = (seq + jj).to(tl.float32)[:, None] * invf[None, :]
        csj = libdevice.cos(angj)
        snj = libdevice.sin(angj)
        cs = tl.reshape(tl.broadcast_to(csj[None, :, :], [GROUP, NBQ, D]), [R, D])
        sn = tl.reshape(tl.broadcast_to(snj[None, :, :], [GROUP, NBQ, D]), [R, D])
        xp = tl.load(qkv_ptr + qoff + dp[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        xp = xp * rstd[:, None]
        x = tl.where(even[None, :], x * cs - xp * sn, xp * sn + x * cs)
    q = tl.where(rmask[:, None], x, 0.0).to(tl.bfloat16)

    m_i = tl.full([R], -1e30, tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)

    kb = k80.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    vb = v80.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    sc = tl.dot(q, tl.trans(kb)) * scale
    valid = kmask0[None, :] & (t0[None, :] >= wlo[:, None])
    sc = tl.where(valid, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(sc - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vb)
    m_i = m_new
    
    
    tn = rs + BLOCK_N + tl.arange(0, BLOCK_N)
    pgn = tl.load(table_ptr + b * table_stride + tn // PAGE, mask=tn < re, other=0)
    for start in range(rs + BLOCK_N, re, BLOCK_N):
        t = start + tl.arange(0, BLOCK_N)
        kmask = t < re
        pg = pgn
        row = pg.to(tl.int64) * PAGE + (t % PAGE).to(tl.int64)
        koff = row[:, None] * (HKV * D) + h * D + d[None, :]
        k8 = tl.load(kc_ptr + koff, mask=kmask[:, None], other=0)
        v8 = tl.load(vc_ptr + koff, mask=kmask[:, None], other=0)
        tn = t + BLOCK_N
        pgn = tl.load(table_ptr + b * table_stride + tn // PAGE, mask=tn < re, other=0)
        kb = k8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        vb = v8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(kb)) * scale
        valid = kmask[None, :] & (t[None, :] >= wlo[:, None])
        sc = tl.where(valid, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vb)
        m_i = m_new

    
    if s == NSPLIT - 1:
        i = tl.arange(0, NB)
        imask = i < L
        toki = b * L + i
        koffn = toki[:, None] * qkv_stride + (HQ + h) * D
        kx = tl.load(qkv_ptr + koffn + d[None, :], mask=imask[:, None], other=0.0).to(tl.float32)
        krstd = tl.rsqrt(tl.sum(kx * kx, 1) / D + eps)
        kx = kx * krstd[:, None]
        if HAS_ROPE:
            
            csk = tl.reshape(tl.broadcast_to(csj[None, :, :], [NB // NBQ, NBQ, D]), [NB, D])
            snk = tl.reshape(tl.broadcast_to(snj[None, :, :], [NB // NBQ, NBQ, D]), [NB, D])
            kxp = tl.load(qkv_ptr + koffn + dp[None, :], mask=imask[:, None], other=0.0).to(tl.float32)
            kxp = kxp * krstd[:, None]
            kx = tl.where(even[None, :], kx * csk - kxp * snk, kxp * snk + kx * csk)
        kq = (kx / kscale).to(tl.float8e4nv)
        voffn = toki[:, None] * qkv_stride + (HQ + HKV + h) * D + d[None, :]
        vx = tl.load(qkv_ptr + voffn, mask=imask[:, None], other=0.0).to(tl.float32)
        vq = (vx / vscale).to(tl.float8e4nv)
        loc = tl.load(cache_loc_ptr + toki, mask=imask, other=0).to(tl.int64)
        coff = loc[:, None] * (HKV * D) + h * D + d[None, :]
        tl.store(kc_ptr + coff, kq.to(tl.uint8, bitcast=True), mask=imask[:, None])
        tl.store(vc_ptr + coff, vq.to(tl.uint8, bitcast=True), mask=imask[:, None])
        knb = kq.to(tl.bfloat16)
        vnb = vq.to(tl.bfloat16)
        scn = tl.dot(q, tl.trans(knb)) * scale
        validn = imask[None, :] & (i[None, :] <= j[:, None])
        scn = tl.where(validn, scn, float("-inf"))
        m_newn = tl.maximum(m_i, tl.max(scn, 1))
        alphan = tl.exp2(m_i - m_newn)
        pn = tl.exp2(scn - m_newn[:, None])
        l_i = l_i * alphan + tl.sum(pn, 1)
        acc = acc * alphan[:, None] + tl.dot(pn.to(tl.bfloat16), vnb)
        m_i = m_newn

    
    slot = bh * NSPLIT + s
    tl.store(wm_ptr + slot * R + r, m_i, mask=rmask)
    tl.store(wl_ptr + slot * R + r, l_i, mask=rmask)
    tl.store(wacc_ptr + slot * R * D + r[:, None] * D + d[None, :], acc, mask=rmask[:, None])
    _fence_gpu(s)
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
    if old == NSPLIT - 1:
        _fence_gpu(old)
        tl.debug_barrier()
        m_t = tl.full([R], -1e30, tl.float32)
        for ss in tl.static_range(NSPLIT):
            ms = tl.load(wm_ptr + (bh * NSPLIT + ss) * R + r, mask=rmask, other=-1e30, cache_modifier=".cg")
            m_t = tl.maximum(m_t, ms)
        l_t = tl.zeros([R], tl.float32)
        o = tl.zeros([R, D], tl.float32)
        for ss in tl.static_range(NSPLIT):
            base = bh * NSPLIT + ss
            ms = tl.load(wm_ptr + base * R + r, mask=rmask, other=-1e30, cache_modifier=".cg")
            ls = tl.load(wl_ptr + base * R + r, mask=rmask, other=0.0, cache_modifier=".cg")
            os_ = tl.load(wacc_ptr + base * R * D + r[:, None] * D + d[None, :], mask=rmask[:, None],
                          other=0.0, cache_modifier=".cg")
            f = tl.exp2(ms - m_t)
            l_t += ls * f
            o += os_ * f[:, None]
        o = o / l_t[:, None] * vscale
        orstd = tl.rsqrt(tl.sum(o * o, 1) / D + eps)
        o = o * orstd[:, None]
        goff = tok[:, None] * qkv_stride + ((HQ + 2 * HKV + h * GROUP + g) * D)[:, None] + d[None, :]
        gate = tl.load(qkv_ptr + goff, mask=rmask[:, None], other=0.0).to(tl.float32)
        o = o * tl.sigmoid(gate)
        ooff = tok[:, None] * (HQ * D) + ((h * GROUP + g) * D)[:, None] + d[None, :]
        tl.store(out_ptr + ooff, o.to(tl.bfloat16), mask=rmask[:, None])
        tl.atomic_xchg(cnt_ptr + bh, 0)


def _next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _sliding_launch_cfg(batch: int, length: int) -> tuple[int, int, int, int]:
    
    bucket = 0 if batch <= 2 else (1 if batch <= 16 else 2)
    table = {
        1: [(16, 128, 8, 2), (8, 128, 8, 3), (4, 128, 8, 3)],
        8: [(16, 128, 8, 1), (8, 64, 8, 2), (4, 64, 8, 2)],
    }
    return table[1 if length == 1 else 8][bucket]


def _counters(device) -> torch.Tensor:
    key = str(device)
    if key not in _COUNTERS:
        _COUNTERS[key] = torch.zeros(MAX_COUNTERS, dtype=torch.int32, device=device)
    return _COUNTERS[key]


def _sliding_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page, window = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"],
                                cfg["window"])
    group = hq // hkv
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    kc = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
    vc = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
    table = data["page_table"]
    nsplit, block_n, num_warps, num_stages = _sliding_launch_cfg(batch, length)
    
    chunk = math.ceil(math.ceil((window - 1) / nsplit) / block_n) * block_n
    nbq = max(_next_pow2(length), -(-16 // group))   
    rows = group * nbq
    nb = max(16, nbq)                                 
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    slots = batch * hkv * nsplit
    assert batch * hkv <= MAX_COUNTERS
    ws_m = torch.empty((slots, rows), dtype=torch.float32, device=device)
    ws_l = torch.empty((slots, rows), dtype=torch.float32, device=device)
    ws_acc = torch.empty((slots, rows, d), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _sliding_attn_kernel[(slots,)](
        qkv, data["seq_lens"], data["cache_loc"], table, kc, vc, data["k_scale"], data["v_scale"],
        invf, out, ws_m, ws_l, ws_acc, _counters(device),
        qkv.stride(0), table.stride(0),
        cfg["sm_scale"] * LOG2E, cfg["qk_scale_factor"], RMS_EPS,
        L=length, NBQ=nbq, R=rows, NB=nb, HQ=hq, HKV=hkv, GROUP=group, D=d, PAGE=page, WINDOW=window,
        HAS_ROPE=bool(theta), NSPLIT=nsplit, CHUNK=chunk, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out






def _qk_norm(hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _NORMS:
        _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    return _NORMS[key]


def _cos_sin(theta, d, device):
    
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _baseline_forward(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    if cfg["rope_theta"]:
        q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]

    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)

    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)








FA3_PACK = True            
FA3_PACK_MIN_BATCH = 2     
FA3_PACK_MAX_ROWS = 128    


@triton.jit
def _pre_kernel(qkv_ptr, qo_ptr, kc_ptr, vc_ptr, cache_loc_ptr, pos_ptr, invf_ptr, kscale_ptr, vscale_ptr,
                qkv_stride, eps,
                HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, GROUP: tl.constexpr,
                BLOCK_H: tl.constexpr, HAS_ROPE: tl.constexpr, PACK: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    NH: tl.constexpr = HQ + 2 * HKV
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < NH
    d = tl.arange(0, D)
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & hmask
    src = t.to(tl.int64) * qkv_stride + h * D
    x = tl.load(qkv_ptr + src[:, None] + d[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    rstd = tl.where(is_v, 1.0, rstd)            
    y = x * rstd[:, None]
    if HAS_ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        invf = tl.load(invf_ptr + d // 2)
        ang = pos * invf
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xp = tl.load(qkv_ptr + src[:, None] + (d ^ 1)[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
        xp = xp * rstd[:, None]
        even = (d % 2) == 0
        rot = tl.where(even[None, :], y * cs[None, :] - xp * sn[None, :], xp * sn[None, :] + y * cs[None, :])
        y = tl.where(is_v[:, None], y, rot)
    
    
    q8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    if PACK:
        slot = (h // GROUP) % 2                  
        qbase = (t.to(tl.int64) * HQ + h) * (2 * D)
        tl.store(qo_ptr + qbase[:, None] + (slot * D)[:, None] + d[None, :], q8, mask=is_q[:, None])
        zero = tl.zeros([BLOCK_H, D], dtype=tl.uint8)
        tl.store(qo_ptr + qbase[:, None] + ((1 - slot) * D)[:, None] + d[None, :], zero, mask=is_q[:, None])
    else:
        qbase = (t.to(tl.int64) * HQ + h) * D
        tl.store(qo_ptr + qbase[:, None] + d[None, :], q8, mask=is_q[:, None])
    kscale = tl.load(kscale_ptr)
    vscale = tl.load(vscale_ptr)
    scale = tl.where(is_k, kscale, vscale)
    kv8 = (y / scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    loc = tl.load(cache_loc_ptr + t).to(tl.int64)
    kvh = tl.where(is_k, h - HQ, h - HQ - HKV)
    dst = loc * (HKV * D) + kvh * D
    tl.store(kc_ptr + dst[:, None] + d[None, :], kv8, mask=is_k[:, None])
    tl.store(vc_ptr + dst[:, None] + d[None, :], kv8, mask=is_v[:, None])
@triton.jit
def _post_kernel(att_ptr, qkv_ptr, out_ptr, qkv_stride, eps,
                 HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, GROUP: tl.constexpr,
                 BLOCK_H: tl.constexpr, ATT_HD: tl.constexpr, PACK: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < HQ
    d = tl.arange(0, D)
    if PACK:
        off = ((h // GROUP) % 2) * D
    else:
        off = h * 0
    abase = (t.to(tl.int64) * HQ + h) * ATT_HD + off
    x = tl.load(att_ptr + abase[:, None] + d[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    gbase = t.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + h * D
    g = tl.load(qkv_ptr + gbase[:, None] + d[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
    o = x * rstd[:, None] * tl.sigmoid(g)
    obase = (t.to(tl.int64) * HQ + h) * D
    tl.store(out_ptr + obase[:, None] + d[None, :], o.to(tl.bfloat16), mask=hmask[:, None])


def _fused_fa3_forward(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    group = hq // hkv
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    kc = k_cache.view(torch.uint8).view(-1, hkv * d)
    vc = v_cache.view(torch.uint8).view(-1, hkv * d)
    pack = (bool(FA3_PACK) and hkv % 2 == 0 and batch >= FA3_PACK_MIN_BATCH
            and 2 * group * length <= FA3_PACK_MAX_ROWS)
    hk = hkv // 2 if pack else hkv          
    hd = 2 * d if pack else d               
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    block_h = 32
    q8 = torch.empty((tokens, hq, hd), dtype=torch.uint8, device=device)
    _pre_kernel[(tokens, triton.cdiv(hq + 2 * hkv, block_h))](
        qkv, q8, kc, vc, data["cache_loc"], data["positions"], invf, data["k_scale"], data["v_scale"],
        qkv.stride(0), RMS_EPS,
        HQ=hq, HKV=hkv, D=d, GROUP=group, BLOCK_H=block_h, HAS_ROPE=bool(theta), PACK=pack,
        num_warps=4, launch_pdl=True)
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hk),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hk))
    pages = k_cache.shape[0]
    att = flash_attn_with_kvcache(
        q=q8.view(FP8),
        k_cache=k_cache.view(pages, page, hk, hd),
        v_cache=v_cache.view(pages, page, hk, hd),
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        
        scheduler_metadata=None if pack else data["scheduler_metadata"],
        **descale,
    )
    if isinstance(att, tuple):
        att = att[0]
    att = att.view(tokens, hq, hd)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _post_kernel[(tokens, triton.cdiv(hq, block_h))](
        att, qkv, out, qkv.stride(0), RMS_EPS,
        HQ=hq, HKV=hkv, D=d, GROUP=group, BLOCK_H=block_h, ATT_HD=hd, PACK=pack,
        num_warps=4, launch_pdl=True)
    return out


CNT2_OFF = MAX_COUNTERS // 2

@triton.jit
def _merge(wm_ptr, wl_ptr, wacc_ptr, base, count, r2, d, rmask2, RR: tl.constexpr, D: tl.constexpr,
           UNR: tl.constexpr):
    
    m_t = tl.full([RR], -1e30, tl.float32)
    for i0 in range(0, count, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < count)
            ms = tl.load(wm_ptr + (base + i) * RR + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            m_t = tl.maximum(m_t, ms)
    l_t = tl.zeros([RR], tl.float32)
    o = tl.zeros([RR, D], tl.float32)
    for i0 in range(0, count, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < count)
            slot = base + i
            ms = tl.load(wm_ptr + slot * RR + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            ls = tl.load(wl_ptr + slot * RR + r2, mask=ok, other=0.0, cache_modifier=".cg")
            os_ = tl.load(wacc_ptr + slot * RR * D + r2[:, None] * D + d[None, :], mask=ok[:, None],
                          other=0.0, cache_modifier=".cg")
            f = tl.exp2(ms - m_t)
            l_t += ls * f
            o += os_ * f[:, None]
    return m_t, l_t, o


@triton.jit
def _epilogue(qkv_ptr, out_ptr, o, l_t, r2, d, rmask2, b, hbase, vscale, eps, qkv_stride,
              L: tl.constexpr, NBQ: tl.constexpr, R: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
              GROUP: tl.constexpr, D: tl.constexpr):
    
    hh2 = r2 // R
    rr = r2 % R
    g2 = rr // NBQ
    j2 = rr % NBQ
    tok2 = b * L + j2
    qh = hbase + hh2 * GROUP + g2
    l_s = tl.where(rmask2, l_t, 1.0)
    o = o / l_s[:, None] * vscale
    orstd = tl.rsqrt(tl.sum(o * o, 1) / D + eps)
    o = o * orstd[:, None]
    goff = tok2[:, None] * qkv_stride + ((HQ + 2 * HKV) * D + qh * D)[:, None] + d[None, :]
    gate = tl.load(qkv_ptr + goff, mask=rmask2[:, None], other=0.0).to(tl.float32)
    o = o * tl.sigmoid(gate)
    ooff = tok2[:, None] * (HQ * D) + (qh * D)[:, None] + d[None, :]
    tl.store(out_ptr + ooff, o.to(tl.bfloat16), mask=rmask2[:, None])


@triton.jit
def _finish(qkv_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, gm_ptr, gl_ptr, gacc_ptr, cnt_ptr, s, bp, b, hbase,
            d, vscale, eps, qkv_stride,
            L: tl.constexpr, NBQ: tl.constexpr, R: tl.constexpr, RR: tl.constexpr, HQ: tl.constexpr,
            HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr, GS: tl.constexpr,
            NG: tl.constexpr, CNT2: tl.constexpr, UNR: tl.constexpr):
    
    _fence_gpu(s)
    tl.debug_barrier()
    grp = s // GS
    c1 = bp * NG + grp
    old = tl.atomic_add(cnt_ptr + c1, 1, sem="acq_rel", scope="gpu")
    gcount = tl.minimum(GS, NSPLIT - grp * GS)
    if old == gcount - 1:
        _fence_gpu(old)
        tl.debug_barrier()
        r2 = tl.arange(0, RR)
        rmask2 = ((r2 % R) % NBQ) < L
        m_t, l_t, o = _merge(wm_ptr, wl_ptr, wacc_ptr, bp * NSPLIT + grp * GS, gcount, r2, d, rmask2, RR, D, UNR)
        if NG == 1:
            _epilogue(qkv_ptr, out_ptr, o, l_t, r2, d, rmask2, b, hbase, vscale, eps, qkv_stride,
                      L, NBQ, R, HQ, HKV, GROUP, D)
            tl.atomic_xchg(cnt_ptr + c1, 0)
        else:
            gslot = bp * NG + grp
            tl.store(gm_ptr + gslot * RR + r2, m_t, mask=rmask2)
            tl.store(gl_ptr + gslot * RR + r2, l_t, mask=rmask2)
            tl.store(gacc_ptr + gslot * RR * D + r2[:, None] * D + d[None, :], o, mask=rmask2[:, None])
            _fence_gpu(old)
            tl.debug_barrier()
            old2 = tl.atomic_add(cnt_ptr + CNT2 + bp, 1, sem="acq_rel", scope="gpu")
            tl.atomic_xchg(cnt_ptr + c1, 0)
            if old2 == NG - 1:
                _fence_gpu(old2)
                tl.debug_barrier()
                m_g, l_g, o_g = _merge(gm_ptr, gl_ptr, gacc_ptr, bp * NG, NG, r2, d, rmask2, RR, D, UNR)
                _epilogue(qkv_ptr, out_ptr, o_g, l_g, r2, d, rmask2, b, hbase, vscale, eps, qkv_stride,
                          L, NBQ, R, HQ, HKV, GROUP, D)
                tl.atomic_xchg(cnt_ptr + CNT2 + bp, 0)


@triton.jit
def _attend_bd(q, k8, v8, valid, scale, m_i, l_i, acc, FP8Q: tl.constexpr):
    
    if FP8Q:
        sc = tl.dot(q, tl.trans(k8)) * scale
    else:
        sc = tl.dot(q, tl.trans(k8.to(tl.float16))) * scale
    sc = tl.where(valid, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(sc - m_new[:, None])
    l_new = l_i * alpha + tl.sum(p, 1)
    acc_new = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
    return m_new, l_new, acc_new




@triton.jit
def _attn_bd_kernel(
    qkv_ptr, seq_lens_ptr, cache_loc_ptr, table_ptr, kc_ptr, vc_ptr, kscale_ptr, vscale_ptr,
    invf_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, gm_ptr, gl_ptr, gacc_ptr, cnt_ptr,
    qkv_stride, table_stride,
    scale_base, qk_factor, eps,
    L: tl.constexpr, NBQ: tl.constexpr, NB: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, NPAIR: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, HAS_ROPE: tl.constexpr,
    NSPLIT: tl.constexpr, GS: tl.constexpr, NG: tl.constexpr, BLOCK_N: tl.constexpr,
    CNT2: tl.constexpr, IDX: tl.constexpr, FP8Q: tl.constexpr, UNR: tl.constexpr, PRO: tl.constexpr,
    HPP: tl.constexpr, DW: tl.constexpr,
):
    RH: tl.constexpr = GROUP * NBQ   
    R: tl.constexpr = HPP * RH       
    D2: tl.constexpr = DW            
    pid = tl.program_id(0)
    s = pid % NSPLIT
    bp = pid // NSPLIT
    if HPP == 2:
        b = bp // NPAIR
        pair = bp % NPAIR
        h0 = pair * 2                
        hsel = pair * 0              
    else:
        b = bp // HKV
        hcur = bp % HKV
        h0 = (hcur // 2) * 2
        hsel = hcur % 2              
    hbase = (h0 + hsel) * GROUP      
    seq = tl.load(seq_lens_ptr + b)
    kscale = tl.load(kscale_ptr)
    vscale = tl.load(vscale_ptr)
    scale = scale_base * kscale  
    r = tl.arange(0, R)
    hh = r // RH + hsel              
    rr = r % RH
    g = rr // NBQ
    j = rr % NBQ
    rmask = j < L
    c = tl.arange(0, D2)
    if DW == 2 * D:
        ch = c // D                  
        cbase = h0 * D               
    else:
        ch = c // D + hsel           
        cbase = (h0 + hsel) * D
    cd = c % D
    even = (c % 2) == 0
    d = tl.arange(0, D)
    if HPP == 1 and DW == 2 * D:
        wm = ch == hsel              
    else:
        wm = ch == ch

    
    if WINDOW > 0:
        lo = tl.maximum(seq - (WINDOW - 1), 0)
        wlo = seq + j - (WINDOW - 1)   
    else:
        lo = seq * 0
    n = seq - lo
    chunk = (n + NSPLIT - 1) // NSPLIT
    rs = lo + s * chunk
    re = tl.minimum(rs + chunk, seq)
    
    t_c = rs + tl.arange(0, BLOCK_N)
    km_c = t_c < re
    if PRO:
        pg_c = tl.load(table_ptr + b * table_stride + t_c // PAGE, mask=km_c, other=0)
        t_n = t_c + BLOCK_N
        km_n = t_n < re
        pg_n = tl.load(table_ptr + b * table_stride + t_n // PAGE, mask=km_n, other=0)
        row_c = pg_c.to(IDX) * PAGE + (t_c % PAGE).to(IDX)
        base_c = row_c[:, None] * (HKV * D) + cbase + c[None, :]
        k8c = tl.load(kc_ptr + base_c, mask=km_c[:, None], other=0.0)
        v8c = tl.load(vc_ptr + base_c, mask=km_c[:, None], other=0.0)
    else:
        pg_n = tl.load(table_ptr + b * table_stride + t_c // PAGE, mask=km_c, other=0)

    
    tok = b * L + j
    qh = (h0 + hh) * GROUP + g
    qm = (ch[None, :] == hh[:, None]) & rmask[:, None]
    qoff = tok[:, None] * qkv_stride + qh[:, None] * D
    x = tl.load(qkv_ptr + qoff + cd[None, :], mask=qm, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps) * qk_factor
    x = x * rstd[:, None]
    if HAS_ROPE:
        invf = tl.load(invf_ptr + cd // 2)                     
        jj = tl.arange(0, NBQ)
        angj = (seq + jj).to(tl.float32)[:, None] * invf[None, :]   
        csj = libdevice.cos(angj)
        snj = libdevice.sin(angj)
        cs = tl.reshape(tl.broadcast_to(csj[None, :, :], [HPP * GROUP, NBQ, D2]), [R, D2])
        sn = tl.reshape(tl.broadcast_to(snj[None, :, :], [HPP * GROUP, NBQ, D2]), [R, D2])
        xp = tl.load(qkv_ptr + qoff + (cd ^ 1)[None, :], mask=qm, other=0.0).to(tl.float32)
        xp = xp * rstd[:, None]
        x = tl.where(even[None, :], x * cs - xp * sn, xp * sn + x * cs)
    qb = tl.where(qm, x, 0.0).to(tl.bfloat16)
    if FP8Q:
        q = qb.to(tl.float8e4nv)
    else:
        q = qb.to(tl.float16)

    m_i = tl.full([R], -1e30, tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D2], tl.float32)
    if PRO:
        if WINDOW > 0 and L > 1:
            valid0 = km_c[None, :] & (t_c[None, :] >= wlo[:, None])
        else:
            valid0 = km_c[None, :]
        m_i, l_i, acc = _attend_bd(q, k8c, v8c, valid0, scale, m_i, l_i, acc, FP8Q)
        first = rs + BLOCK_N
    else:
        first = rs
    
    
    for start in range(first, re, BLOCK_N):
        t = start + tl.arange(0, BLOCK_N)
        kmask = t < re
        row = pg_n.to(IDX) * PAGE + (t % PAGE).to(IDX)
        base = row[:, None] * (HKV * D) + cbase + c[None, :]
        k8 = tl.load(kc_ptr + base, mask=kmask[:, None], other=0.0)
        v8 = tl.load(vc_ptr + base, mask=kmask[:, None], other=0.0)
        t_nn = t + BLOCK_N
        pg_n = tl.load(table_ptr + b * table_stride + t_nn // PAGE, mask=t_nn < re, other=0)
        if WINDOW > 0 and L > 1:
            valid = kmask[None, :] & (t[None, :] >= wlo[:, None])
        else:
            valid = kmask[None, :]
        m_i, l_i, acc = _attend_bd(q, k8, v8, valid, scale, m_i, l_i, acc, FP8Q)

    
    
    if s == NSPLIT - 1:
        if L == 1:
            loc = tl.load(cache_loc_ptr + b).to(tl.int64)
            kbase = b * qkv_stride + HQ * D + cbase
            kx = tl.load(qkv_ptr + kbase + c).to(tl.float32)
            ss0 = tl.sum(tl.where(ch == 0, kx * kx, 0.0), 0)
            ss1 = tl.sum(tl.where(ch == 1, kx * kx, 0.0), 0)
            krstd = tl.where(ch == 0, tl.rsqrt(ss0 / D + eps), tl.rsqrt(ss1 / D + eps))
            kx = kx * krstd
            if HAS_ROPE:
                kxp = tl.load(qkv_ptr + kbase + (c ^ 1)).to(tl.float32) * krstd
                ang1 = seq.to(tl.float32) * invf
                cs1 = libdevice.cos(ang1)
                sn1 = libdevice.sin(ang1)
                kx = tl.where(even, kx * cs1 - kxp * sn1, kxp * sn1 + kx * cs1)
            kq = (kx / kscale).to(tl.float8e4nv)
            vx = tl.load(qkv_ptr + b * qkv_stride + (HQ + HKV) * D + cbase + c).to(tl.float32)
            vq = (vx / vscale).to(tl.float8e4nv)
            coff = loc * (HKV * D) + cbase + c
            tl.store(kc_ptr + coff, kq, mask=wm)
            tl.store(vc_ptr + coff, vq, mask=wm)
            kf = kq.to(tl.float32)
            vf = vq.to(tl.float32)
            q32 = q.to(tl.float32)
            scn = tl.sum(q32 * kf[None, :], 1) * scale
            m_new = tl.maximum(m_i, scn)
            alpha = tl.exp2(m_i - m_new)
            pn = tl.exp2(scn - m_new)
            l_i = l_i * alpha + pn
            acc = acc * alpha[:, None] + pn[:, None] * vf[None, :]
            m_i = m_new
        else:
            i = tl.arange(0, NB)
            imask = i < L
            toki = b * L + i
            koffn = toki[:, None] * qkv_stride + HQ * D + cbase
            kx = tl.load(qkv_ptr + koffn + c[None, :], mask=imask[:, None], other=0.0).to(tl.float32)
            ss0 = tl.sum(tl.where(ch[None, :] == 0, kx * kx, 0.0), 1)
            ss1 = tl.sum(tl.where(ch[None, :] == 1, kx * kx, 0.0), 1)
            krstd = tl.where(ch[None, :] == 0, tl.rsqrt(ss0 / D + eps)[:, None], tl.rsqrt(ss1 / D + eps)[:, None])
            kx = kx * krstd
            if HAS_ROPE:
                angi = (seq + i).to(tl.float32)[:, None] * invf[None, :]
                csk = libdevice.cos(angi)
                snk = libdevice.sin(angi)
                kxp = tl.load(qkv_ptr + koffn + (c ^ 1)[None, :], mask=imask[:, None], other=0.0).to(tl.float32)
                kxp = kxp * krstd
                kx = tl.where(even[None, :], kx * csk - kxp * snk, kxp * snk + kx * csk)
            kq = (kx / kscale).to(tl.float8e4nv)
            voffn = toki[:, None] * qkv_stride + (HQ + HKV) * D + cbase + c[None, :]
            vx = tl.load(qkv_ptr + voffn, mask=imask[:, None], other=0.0).to(tl.float32)
            vq = (vx / vscale).to(tl.float8e4nv)
            loc = tl.load(cache_loc_ptr + toki, mask=imask, other=0).to(tl.int64)
            coff = loc[:, None] * (HKV * D) + cbase + c[None, :]
            tl.store(kc_ptr + coff, kq, mask=imask[:, None] & wm[None, :])
            tl.store(vc_ptr + coff, vq, mask=imask[:, None] & wm[None, :])
            validn = imask[None, :] & (i[None, :] <= j[:, None])
            m_i, l_i, acc = _attend_bd(q, kq, vq, validn, scale, m_i, l_i, acc, FP8Q)

    
    if DW == 2 * D:
        sel = (hh[:, None] == tl.arange(0, 2)[None, :]).to(tl.float32)
        o = tl.sum(tl.reshape(acc, [R, 2, D]) * sel[:, :, None], 1)
    else:
        o = acc
    slot = pid
    tl.store(wm_ptr + slot * R + r, m_i, mask=rmask)
    tl.store(wl_ptr + slot * R + r, l_i, mask=rmask)
    tl.store(wacc_ptr + slot * R * D + r[:, None] * D + d[None, :], o, mask=rmask[:, None])
    _finish(qkv_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, gm_ptr, gl_ptr, gacc_ptr, cnt_ptr, s, bp, b, hbase,
            d, vscale, eps, qkv_stride, L, NBQ, RH, R, HQ, HKV, GROUP, D, NSPLIT, GS, NG, CNT2, UNR)





L8_DW = 64
L8_GRID = 256          
L8_WARPS = 4
L8_STAGES = 3
L8_GS = 16
L8_UNR = 4             


def _full_launch_cfg(batch: int, length: int, npair: int, hkv: int) -> tuple[int, int, int, int, int, int, int]:
    
    if length == 1:
        return max(8, min(256, -(-(384 // npair) // batch))), 64, 4, 3, 16, 2, 128
    return max(8, min(128, -(-(L8_GRID // hkv) // batch))), 128, L8_WARPS, L8_STAGES, L8_GS, 1, L8_DW


def _window_launch_cfg(batch: int, length: int, npair: int) -> tuple[int, int, int, int, int, int, int]:
    
    bucket = 0 if batch <= 2 else (1 if batch <= 16 else 2)
    table = {
        1: [(16, 64, 4, 2, 16, 2, 128), (8, 128, 4, 3, 8, 2, 128), (4, 128, 4, 3, 4, 2, 128)],
        8: [(16, 128, 4, 2, 16, 1, 64), (8, 128, 4, 3, 8, 1, 64), (4, 128, 4, 3, 4, 1, 64)],
    }
    return table[1 if length == 1 else 8][bucket]





SLIDING_BD_MIN_BATCH = {1: 3, 8: 3}
BD_PROLOGUE = False     
                        



FP8Q = {1: False, 8: True}
MAXNREG = {1: 168, 8: None}    
                               
MAXNREG_WIN = {1: None, 8: None}  

_PTX_SEEN = set()
DIAG = False   


def _diag(handle, key) -> None:
    
    if not DIAG or key in _PTX_SEEN:
        return
    _PTX_SEEN.add(key)
    try:
        import re as _re
        ptx = handle.asm["ptx"]
        hist = {}
        for m in _re.findall(r"\b(ld\.global[\.\w]*|st\.global[\.\w]*|cp\.async[\.\w]*|ld\.local[\.\w]*|"
                             r"st\.local[\.\w]*|wgmma[\.\w]*|mma\.sync[\.\w]*)", ptx):
            hist[m] = hist.get(m, 0) + 1
        smem = getattr(getattr(handle, "metadata", None), "shared", None)
        
    except Exception as e:  
        pass


def _fused_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page, window = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"],
                                cfg["window"])
    group = hq // hkv
    npair = hkv // 2
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    kc = data["k_cache"].view(-1, hkv * d)   
    vc = data["v_cache"].view(-1, hkv * d)
    table = data["page_table"]
    if window:
        nsplit, block_n, num_warps, num_stages, gs, hpp, dw = _window_launch_cfg(batch, length, npair)
    else:
        nsplit, block_n, num_warps, num_stages, gs, hpp, dw = _full_launch_cfg(batch, length, npair, hkv)
    ng = -(-nsplit // gs)
    theta = cfg["rope_theta"]
    bps = batch * (npair if hpp == 2 else hkv)
    slots = bps * nsplit
    gslots = bps * ng
    assert gslots <= CNT2_OFF and bps <= CNT2_OFF
    idx = tl.int32 if kc.numel() < (1 << 31) else tl.int64
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    lk = 1 if length == 1 else 8
    fp8q = FP8Q[lk]
    extra = {}
    cap = MAXNREG_WIN[lk] if window else MAXNREG[lk]
    if cap:
        extra["maxnreg"] = cap
    nbq = max(_next_pow2(length), -(-(16 // hpp) // group))   
    rr = hpp * group * nbq
    unr = (4 if rr <= 32 else 2) if length == 1 else L8_UNR
    ws_m = torch.empty((slots, rr), dtype=torch.float32, device=device)
    ws_l = torch.empty((slots, rr), dtype=torch.float32, device=device)
    ws_acc = torch.empty((slots, rr, d), dtype=torch.float32, device=device)
    g_m = torch.empty((gslots, rr), dtype=torch.float32, device=device)
    g_l = torch.empty((gslots, rr), dtype=torch.float32, device=device)
    g_acc = torch.empty((gslots, rr, d), dtype=torch.float32, device=device)
    invf = _inv_freq(theta if theta else 1.0, d, device)
    handle = _attn_bd_kernel[(slots,)](
        qkv, data["seq_lens"], data["cache_loc"], table, kc, vc, data["k_scale"], data["v_scale"],
        invf, out, ws_m, ws_l, ws_acc, g_m, g_l, g_acc, _counters(device),
        qkv.stride(0), table.stride(0),
        cfg["sm_scale"] * LOG2E, cfg["qk_scale_factor"], RMS_EPS,
        L=length, NBQ=nbq, NB=16, HQ=hq, HKV=hkv, NPAIR=npair, GROUP=group, D=d, PAGE=page,
        WINDOW=window, HAS_ROPE=bool(theta),
        NSPLIT=nsplit, GS=gs, NG=ng, BLOCK_N=block_n, CNT2=CNT2_OFF, IDX=idx, FP8Q=fp8q, UNR=unr,
        PRO=bool(BD_PROLOGUE), HPP=hpp, DW=dw, num_warps=num_warps, num_stages=num_stages, **extra,
    )
    _diag(handle, ("bd", length, batch, bool(window), nsplit, block_n, num_warps, num_stages, extra.get("maxnreg"), hpp, dw))
    return out








from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import hopper as ghop
_gl_async = ghop.async_copy

GL_BN = 128            
GL_STAGES = 4          
GL_GRID = 256          
GL_WARPS = 4           
GL_MAXNREG = None      
GL_L8_MIN_BATCH = 1    
GL_WIN = 0             
GL_WIN_MIN_BATCH = 1
GL_WIN_SPLITS = (16, 8, 4)   
GL_MERGE_CUDA = True   
GL_MERGE_UNR = 4       
GL_MERGE_GS = 8        
GL_MERGE_MAX1 = 16     
GL_EXP16 = 0           
GL_S16 = 0             
GL_SASS = 0            
GL_POLY = 0            
GL_LSUM_TC = 0         
GL_MASKFREE = 0        
GL_UNROLL = 1          
                       
GL_UNROLL_MIN_BATCH = 4   


@gluon.jit
def _membar_gl(x):
    
    return gl.inline_asm_elementwise("membar.gl;\n\tmov.b32 $0, $1;", "=r,r", [x], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _gdc_launch_dependents(x):
    
    return gl.inline_asm_elementwise("griddepcontrol.launch_dependents;\n\tmov.b32 $0, $1;", "=r,r", [x], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _ex2_f16x2(x):
    
    return gl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x], dtype=gl.float16, is_pure=True, pack=2)


@gluon.jit
def _exp2_poly(x):
    x = gl.maximum(x, -126.0)
    t = x + 12582912.0
    f = x - (t - 12582912.0)
    q = (0.0550886838 * f + 0.242604051) * f + 0.693276242
    q = q * f + 0.99992894
    return (q.to(gl.int32, bitcast=True) + t.to(gl.int32, bitcast=True) * 8388608).to(gl.float32, bitcast=True)


@gluon.jit
def _l8_step(i, nblk, rs, re, s, pg_n, s_cur, acc, m_i, l_i, tbase, kc_ptr, vc_ptr, q_s, k_s, v_s, v16_s,
             tt, cc, cbase, cmask, kcol, jlim, scale, neg_inf, ones_s, lacc,
             ST_I, ST_C, ST_N, VB,
             BN: gl.constexpr, STAGES: gl.constexpr, PAGE: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
             R: gl.constexpr, WINDOW: gl.constexpr, POLY: gl.constexpr, LSUM_TC: gl.constexpr, MASKFREE: gl.constexpr,
             BLK: gl.constexpr, MMA8: gl.constexpr, MMA16: gl.constexpr, PL: gl.constexpr, MMAL: gl.constexpr,
             PLL: gl.constexpr):
    zero_s = gl.zeros([R, BN], gl.float32, MMA8)
    ib = i + STAGES - 1
    t = rs + ib * BN + tt
    km = t < re
    row = pg_n * PAGE + t % PAGE
    off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
    if MASKFREE:
        if rs + (ib + 1) * BN <= re:                      
            _gl_async.async_copy_global_to_shared(k_s.index(ST_I), kc_ptr + off)
            _gl_async.async_copy_global_to_shared(v_s.index(ST_I), vc_ptr + off)
        else:
            m2 = gl.expand_dims(km, 1) & cmask
            _gl_async.async_copy_global_to_shared(k_s.index(ST_I), kc_ptr + off, m2)
            _gl_async.async_copy_global_to_shared(v_s.index(ST_I), vc_ptr + off, m2)
    else:
        m2 = gl.expand_dims(km, 1) & cmask
        _gl_async.async_copy_global_to_shared(k_s.index(ST_I), kc_ptr + off, m2)
        _gl_async.async_copy_global_to_shared(v_s.index(ST_I), vc_ptr + off, m2)
    _gl_async.commit_group()
    tn = t + BN
    pg_n = gl.load(tbase + tn // PAGE, mask=tn < re, other=0)
    v8 = v_s.index(ST_C).load(BLK)
    v16_s.index(VB).store(v8.to(gl.float16))
    _gl_async.wait_group(STAGES - 2)      
    ghop.fence_async_shared()             
    gl.barrier()                           
    s_next = ghop.warpgroup_mma(q_s, k_s.index(ST_N).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    if LSUM_TC:
        s_cur = ghop.warpgroup_mma_wait(3, deps=[s_cur])  
    else:
        s_cur = ghop.warpgroup_mma_wait(2, deps=[s_cur])  
    if i >= nblk - 2:                                     
        tcur = rs + i * BN + kcol
        valid = (gl.expand_dims(tcur, 0) < gl.expand_dims(jlim, 1)) & gl.expand_dims(tcur < re, 0)
        s_cur = gl.where(valid, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
    if WINDOW > 0:
        if (s == 0) & (i == 0):                           
            tcur0 = rs + kcol
            vlo = gl.expand_dims(tcur0, 0) >= gl.expand_dims(jlim - WINDOW, 1)
            s_cur = gl.where(vlo, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
    m_new = gl.maximum(m_i, gl.max(s_cur, axis=1) * scale)
    alpha = gl.exp2(m_i - m_new)
    x = s_cur * scale - gl.expand_dims(m_new, 1)
    if POLY == 1:
        p = _exp2_poly(x)
    elif POLY == 2:
        if i % 2 == 0:
            p = _exp2_poly(x)
        else:
            p = gl.exp2(x)
    else:
        p = gl.exp2(x)
    if not LSUM_TC:
        l_i = l_i * alpha + gl.sum(p, axis=1)
    m_i = m_new
    p16 = p.to(gl.float16)
    if LSUM_TC:
        acc = ghop.warpgroup_mma_wait(2, deps=[acc])      
    else:
        acc = ghop.warpgroup_mma_wait(1, deps=[acc])      
    alpha16 = gl.convert_layout(alpha, gl.SliceLayout(1, MMA16))
    acc = acc * gl.expand_dims(alpha16, 1)
    acc = ghop.warpgroup_mma(gl.convert_layout(p16, PL), v16_s.index(VB), acc, use_acc=True, is_async=True)
    if LSUM_TC:
        lacc = ghop.warpgroup_mma_wait(1, deps=[lacc])    
        alphal = gl.convert_layout(alpha, gl.SliceLayout(1, MMAL))
        lacc = lacc * gl.expand_dims(alphal, 1)
        lacc = ghop.warpgroup_mma(gl.convert_layout(p16, PLL), ones_s.permute((1, 0)), lacc, use_acc=True, is_async=True)
    return s_next, acc, m_i, l_i, pg_n, lacc


@gluon.jit
def _gl_l8_kernel(q8_ptr, seq_lens_ptr, table_ptr, kc_ptr, vc_ptr, kscale_ptr, wm_ptr, wl_ptr, wacc_ptr,
                  table_stride, scale_base,
                  HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, PAGE: gl.constexpr, NSPLIT: gl.constexpr,
                  BN: gl.constexpr, STAGES: gl.constexpr, EXP16: gl.constexpr, S16: gl.constexpr,
                  WINDOW: gl.constexpr, POLY: gl.constexpr, UNROLL: gl.constexpr, LSUM_TC: gl.constexpr,
                  MASKFREE: gl.constexpr, num_warps: gl.constexpr):
    L: gl.constexpr = 8
    GROUP: gl.constexpr = 8
    R: gl.constexpr = 64
    BLK: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 16], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])
    BLKQ: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[4, 1], order=[1, 0])
    MMA8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    MMA16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    PL: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA16, k_width=2)
    SL8: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    SL16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [R, D], SL8)
    k_s = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, D], SL8)
    v_s = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, D], SL8)
    v16_s = gl.allocate_shared_memory(gl.float16, [2, BN, D], SL16)
    MMAL: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    PLL: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMAL, k_width=2)
    BLKO: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[2, 16], warps_per_cta=[4, 1], order=[1, 0])
    ones_s = gl.allocate_shared_memory(gl.float16, [8, BN], SL16)   
    lacc = gl.zeros([R, 8], gl.float32, MMAL)
    if LSUM_TC:
        ones_s.store(gl.full([8, BN], 1.0, gl.float16, BLKO))

    pid = gl.program_id(0)
    s = pid % NSPLIT
    bh = pid // NSPLIT
    b = bh // HKV
    h = bh % HKV
    seq = gl.load(seq_lens_ptr + b)
    scale = scale_base * gl.load(kscale_ptr)
    nkeys = seq + L                                  
    if WINDOW > 0:
        lo = gl.maximum(seq - (WINDOW - 1), 0)       
    else:
        lo = seq * 0
    chunk = (nkeys - lo + NSPLIT - 1) // NSPLIT
    rs = lo + s * chunk
    re = gl.minimum(rs + chunk, nkeys)
    nblk = gl.maximum((re - rs + BN - 1) // BN, 0)
    
    r = gl.arange(0, R, layout=gl.SliceLayout(1, BLKQ))
    cq = gl.arange(0, D, layout=gl.SliceLayout(0, BLKQ))
    qrow = (b * L + r % L) * HQ + h * GROUP + r // L
    q8 = gl.load(q8_ptr + gl.expand_dims(qrow * D, 1) + gl.expand_dims(cq, 0))
    q_s.store(q8)
    v16_s.index(1).store(gl.zeros([BN, D], gl.float16, BLK))
    ghop.fence_async_shared()
    gl.barrier()

    
    tt = gl.arange(0, BN, layout=gl.SliceLayout(1, BLK))
    cc = gl.arange(0, D, layout=gl.SliceLayout(0, BLK))
    cbase = h * D
    cmask = gl.expand_dims(cc >= 0, 0)
    tbase = table_ptr + b * table_stride
    for i in gl.static_range(STAGES - 1):
        t = rs + i * BN + tt
        km = t < re
        pg = gl.load(tbase + t // PAGE, mask=km, other=0)
        row = pg * PAGE + t % PAGE
        off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
        m2 = gl.expand_dims(km, 1) & cmask
        _gl_async.async_copy_global_to_shared(k_s.index(i), kc_ptr + off, m2)
        _gl_async.async_copy_global_to_shared(v_s.index(i), vc_ptr + off, m2)
        _gl_async.commit_group()
    tn = rs + (STAGES - 1) * BN + tt
    pg_n = gl.load(tbase + tn // PAGE, mask=tn < re, other=0)

    _gl_async.wait_group(STAGES - 2)
    ghop.fence_async_shared()
    gl.barrier()
    if S16:
        zero_s = gl.zeros([R, BN], gl.float16, MMA8)
    else:
        zero_s = gl.zeros([R, BN], gl.float32, MMA8)
    s_cur = ghop.warpgroup_mma(q_s, k_s.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    acc = gl.zeros([R, D], gl.float32, MMA16)
    p_zero = gl.zeros([R, BN], gl.float16, PL)
    acc = ghop.warpgroup_mma(p_zero, v16_s.index(1), acc, use_acc=True, is_async=True)   
    if LSUM_TC:                                        
        lacc = ghop.warpgroup_mma(gl.zeros([R, BN], gl.float16, PLL), ones_s.permute((1, 0)), lacc, use_acc=True,
                                  is_async=True)

    m_i = gl.full([R], -1e30, gl.float32, gl.SliceLayout(1, MMA8))          
    mr16 = gl.full([R], -30000.0, gl.float16, gl.SliceLayout(1, MMA8))        
    scale16 = scale.to(gl.float16)
    l_i = gl.zeros([R], gl.float32, gl.SliceLayout(1, MMA8))
    kcol = gl.arange(0, BN, layout=gl.SliceLayout(0, MMA8))
    rrow = gl.arange(0, R, layout=gl.SliceLayout(1, MMA8))
    jlim = seq + 1 + rrow % L                        
    neg_inf = float("-inf")

    if UNROLL == 1:
        for i in range(nblk):
            ib = i + STAGES - 1
            st_i = ib % STAGES
            t = rs + ib * BN + tt
            km = t < re
            row = pg_n * PAGE + t % PAGE
            off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
            m2 = gl.expand_dims(km, 1) & cmask
            _gl_async.async_copy_global_to_shared(k_s.index(st_i), kc_ptr + off, m2)
            _gl_async.async_copy_global_to_shared(v_s.index(st_i), vc_ptr + off, m2)
            _gl_async.commit_group()
            tn = t + BN
            pg_n = gl.load(tbase + tn // PAGE, mask=tn < re, other=0)
            st_c = i % STAGES                      
            v8 = v_s.index(st_c).load(BLK)
            v16_s.index(i % 2).store(v8.to(gl.float16))
            _gl_async.wait_group(STAGES - 2)      
            ghop.fence_async_shared()             
            gl.barrier()                           
            st_n = (i + 1) % STAGES
            s_next = ghop.warpgroup_mma(q_s, k_s.index(st_n).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            if LSUM_TC:
                s_cur = ghop.warpgroup_mma_wait(3, deps=[s_cur])  
            else:
                s_cur = ghop.warpgroup_mma_wait(2, deps=[s_cur])  
            if i >= nblk - 2:                                     
                tcur = rs + i * BN + kcol
                valid = (gl.expand_dims(tcur, 0) < gl.expand_dims(jlim, 1)) & gl.expand_dims(tcur < re, 0)
                s_cur = gl.where(valid, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
            if WINDOW > 0:
                if (s == 0) & (i == 0):                           
                    tcur0 = rs + kcol
                    vlo = gl.expand_dims(tcur0, 0) >= gl.expand_dims(jlim - WINDOW, 1)
                    s_cur = gl.where(vlo, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
            if S16:
                mr_new = gl.maximum(mr16, gl.max(s_cur, axis=1))                        
                alpha = gl.exp2((mr16 - mr_new).to(gl.float32) * scale)
                x16 = (s_cur - gl.expand_dims(mr_new, 1)) * scale16                     
                p16 = _ex2_f16x2(x16)
                l_i = l_i * alpha + gl.sum(p16, axis=1).to(gl.float32)
                mr16 = mr_new
            elif EXP16:
                m_new = gl.maximum(m_i, gl.max(s_cur, axis=1) * scale)
                alpha = gl.exp2(m_i - m_new)
                x16 = (s_cur * scale - gl.expand_dims(m_new, 1)).to(gl.float16)
                p16 = _ex2_f16x2(x16)
                l_i = l_i * alpha + gl.sum(p16, axis=1).to(gl.float32)
                m_i = m_new
            else:
                m_new = gl.maximum(m_i, gl.max(s_cur, axis=1) * scale)
                alpha = gl.exp2(m_i - m_new)
                x = s_cur * scale - gl.expand_dims(m_new, 1)
                if POLY == 1:
                    p = _exp2_poly(x)
                elif POLY == 2:
                    if i % 2 == 0:
                        p = _exp2_poly(x)
                    else:
                        p = gl.exp2(x)
                else:
                    p = gl.exp2(x)
                if not LSUM_TC:
                    l_i = l_i * alpha + gl.sum(p, axis=1)
                m_i = m_new
                p16 = p.to(gl.float16)
            if LSUM_TC:
                acc = ghop.warpgroup_mma_wait(2, deps=[acc])      
            else:
                acc = ghop.warpgroup_mma_wait(1, deps=[acc])      
            alpha16 = gl.convert_layout(alpha, gl.SliceLayout(1, MMA16))
            acc = acc * gl.expand_dims(alpha16, 1)
            acc = ghop.warpgroup_mma(gl.convert_layout(p16, PL), v16_s.index(i % 2), acc, use_acc=True, is_async=True)
            if LSUM_TC:
                lacc = ghop.warpgroup_mma_wait(1, deps=[lacc])    
                alphal = gl.convert_layout(alpha, gl.SliceLayout(1, MMAL))
                lacc = lacc * gl.expand_dims(alphal, 1)
                lacc = ghop.warpgroup_mma(gl.convert_layout(p16, PLL), ones_s.permute((1, 0)), lacc, use_acc=True,
                                          is_async=True)
            s_cur = s_next
    else:
        for i0 in range(0, nblk, UNROLL):
            for u in gl.static_range(UNROLL):
                s_cur, acc, m_i, l_i, pg_n, lacc = _l8_step(
                    i0 + u, nblk, rs, re, s, pg_n, s_cur, acc, m_i, l_i, tbase, kc_ptr, vc_ptr, q_s, k_s, v_s, v16_s,
                    tt, cc, cbase, cmask, kcol, jlim, scale, neg_inf, ones_s, lacc,
                    (i0 + u + STAGES - 1) % STAGES, (i0 + u) % STAGES, (i0 + u + 1) % STAGES, (i0 + u) % 2,
                    BN, STAGES, PAGE, HKV, D, R, WINDOW, POLY, LSUM_TC, MASKFREE, BLK, MMA8, MMA16, PL, MMAL, PLL)
    acc = ghop.warpgroup_mma_wait(0, deps=[acc])
    if LSUM_TC:
        lacc = ghop.warpgroup_mma_wait(0, deps=[lacc])
        l_i = gl.convert_layout(gl.sum(lacc, axis=1) * 0.125, gl.SliceLayout(1, MMA8))   

    if S16:
        m_i = mr16.to(gl.float32) * scale
    gl.store(wm_ptr + pid * R + rrow, m_i)
    gl.store(wl_ptr + pid * R + rrow, l_i)
    rr2 = gl.arange(0, R, layout=gl.SliceLayout(1, MMA16))
    dd = gl.arange(0, D, layout=gl.SliceLayout(0, MMA16))
    gl.store(wacc_ptr + pid * R * D + gl.expand_dims(rr2, 1) * D + gl.expand_dims(dd, 0), acc)


@triton.jit
def _gl_l8_merge_kernel(qkv_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, vscale_ptr, qkv_stride, eps,
                        HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
                        NSPLIT: tl.constexpr, UNR: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    bp = tl.program_id(0)
    b = bp // HKV
    h = bp % HKV
    hbase = h * GROUP
    r2 = tl.arange(0, 64)
    d = tl.arange(0, D)
    rmask2 = r2 >= 0
    vscale = tl.load(vscale_ptr)
    m_t, l_t, o = _merge(wm_ptr, wl_ptr, wacc_ptr, bp * NSPLIT, NSPLIT, r2, d, rmask2, 64, D, UNR)
    _epilogue(qkv_ptr, out_ptr, o, l_t, r2, d, rmask2, b, hbase, vscale, eps, qkv_stride,
              8, 8, 64, HQ, HKV, GROUP, D)


@triton.jit
def _gl_l8_merge1_kernel(wm_ptr, wl_ptr, wacc_ptr, gm_ptr, gl_ptr, gacc_ptr,
                         D: tl.constexpr, NSPLIT: tl.constexpr, GS: tl.constexpr, NG: tl.constexpr, UNR: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    bp = pid // NG
    g = pid % NG
    r2 = tl.arange(0, 64)
    d = tl.arange(0, D)
    rmask2 = r2 >= 0
    count = tl.minimum(GS, NSPLIT - g * GS)
    m_t, l_t, o = _merge(wm_ptr, wl_ptr, wacc_ptr, bp * NSPLIT + g * GS, count, r2, d, rmask2, 64, D, UNR)
    tl.store(gm_ptr + pid * 64 + r2, m_t)
    tl.store(gl_ptr + pid * 64 + r2, l_t)
    tl.store(gacc_ptr + pid * 64 * D + r2[:, None] * D + d[None, :], o)


def _diag_ptx_hist(handle, key) -> None:
    
    if not DIAG or key in _PTX_SEEN:
        return
    _PTX_SEEN.add(key)
    try:
        import re as _re
        ptx = handle.asm["ptx"]
        ops = {}
        for line in ptx.split("\n"):
            t = line.strip()
            if t.startswith("@"):                      
                parts = t.split(None, 1)
                t = parts[1] if len(parts) > 1 else ""
            if not t or t.startswith((".", "//", "{", "}")) or t.endswith(":"):
                continue
            m = _re.match(r"([a-z][\w]*(?:\.[\w]+)*)", t)
            if not m:
                continue
            op = m.group(1)
            ops[op] = ops.get(op, 0) + 1
        total = sum(ops.values())
        top = sorted(ops.items(), key=lambda kv: -kv[1])[:48]
        
    except Exception as e:  
        pass

GL_SLOTS = 2 * _SM_COUNT   
GL_WAVE_EFF = 0.85         


def _gluon_nsplit(pairs: int) -> int:
    
    def waves_eff(n):
        programs = pairs * n
        waves = -(-programs // GL_SLOTS)
        return waves, programs / (waves * GL_SLOTS)

    n0 = max(4, min(128, -(-GL_GRID // pairs)))
    if waves_eff(n0)[1] >= GL_WAVE_EFF:
        return n0
    good = [(waves_eff(n)[0], n) for n in range(4, 129) if waves_eff(n)[1] >= GL_WAVE_EFF]
    if good:
        return min(good)[1]
    return max(range(4, 129), key=lambda n: waves_eff(n)[1])


@gluon.jit
def _gl_l8f_kernel(qkv_ptr, cache_loc_ptr, vscale_ptr, seq_lens_ptr, table_ptr, kc_ptr, vc_ptr, kscale_ptr, wm_ptr, wl_ptr, wacc_ptr,
                   table_stride, qkv_stride, eps, scale_base,
                  HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, PAGE: gl.constexpr, NSPLIT: gl.constexpr,
                  BN: gl.constexpr, STAGES: gl.constexpr, EXP16: gl.constexpr, S16: gl.constexpr,
                  WINDOW: gl.constexpr, POLY: gl.constexpr, UNROLL: gl.constexpr, LSUM_TC: gl.constexpr,
                  MASKFREE: gl.constexpr, ROOM: gl.constexpr, num_warps: gl.constexpr):
    L: gl.constexpr = 8
    GROUP: gl.constexpr = 8
    R: gl.constexpr = 64
    BLK: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 16], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])
    BLKQ: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[4, 1], order=[1, 0])
    MMA8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    MMA16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    PL: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA16, k_width=2)
    SL8: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    SL16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [R, D], SL8)
    k_s = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, D], SL8)
    v_s = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, D], SL8)
    v16_s = gl.allocate_shared_memory(gl.float16, [2, BN, D], SL16)
    MMAL: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    PLL: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMAL, k_width=2)
    BLKO: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[2, 16], warps_per_cta=[4, 1], order=[1, 0])
    ones_s = gl.allocate_shared_memory(gl.float16, [8, BN], SL16)   
    lacc = gl.zeros([R, 8], gl.float32, MMAL)
    if LSUM_TC:
        ones_s.store(gl.full([8, BN], 1.0, gl.float16, BLKO))

    pid = gl.program_id(0)
    _trig = _gdc_launch_dependents(pid)   
    s = pid % NSPLIT
    bh = pid // NSPLIT
    b = bh // HKV
    h = bh % HKV
    if ROOM:
        
        chunk = (table_stride + NSPLIT - 1) // NSPLIT
        rs = s * chunk
        tt0 = gl.arange(0, BN, layout=gl.SliceLayout(1, BLK))
        tb0 = table_ptr + b * table_stride
        t0_ = rs + tt0
        pg0 = gl.load(tb0 + t0_ // PAGE, mask=t0_ < table_stride, other=0)
        t1_ = t0_ + BN
        pg1 = gl.load(tb0 + t1_ // PAGE, mask=t1_ < table_stride, other=0)
        t2_ = t1_ + BN
        pg2 = gl.load(tb0 + t2_ // PAGE, mask=t2_ < table_stride, other=0)
        t3_ = t2_ + BN
        pg_n = gl.load(tb0 + t3_ // PAGE, mask=t3_ < table_stride, other=0)
    seq = gl.load(seq_lens_ptr + b)
    scale = scale_base * gl.load(kscale_ptr)
    if ROOM:
        
        
        
        rq_ = gl.arange(0, R, layout=gl.SliceLayout(1, BLKQ))
        cq_ = gl.arange(0, D, layout=gl.SliceLayout(0, BLKQ))
        qsrc_ = (b * L + rq_ % L).to(gl.int64) * qkv_stride + (h * GROUP + rq_ // L) * D
        xq_ = gl.load(qkv_ptr + gl.expand_dims(qsrc_, 1) + gl.expand_dims(cq_, 0))
        j8_ = gl.arange(0, 8, layout=gl.SliceLayout(1, BLKQ))
        tok8_ = (b * L + j8_).to(gl.int64)
        kx_ = gl.load(qkv_ptr + gl.expand_dims(tok8_ * qkv_stride + (HQ + h) * D, 1) + gl.expand_dims(cq_, 0))
        vx_ = gl.load(qkv_ptr + gl.expand_dims(tok8_ * qkv_stride + (HQ + HKV + h) * D, 1) + gl.expand_dims(cq_, 0))
        loc8_ = gl.load(cache_loc_ptr + tok8_)
        ks_ = gl.load(kscale_ptr)
        vs_ = gl.load(vscale_ptr)
    nkeys = seq + L                                  
    if WINDOW > 0:
        lo = gl.maximum(seq - (WINDOW - 1), 0)       
    else:
        lo = seq * 0
    if not ROOM:
        chunk = (nkeys - lo + NSPLIT - 1) // NSPLIT
        rs = lo + s * chunk
    re = gl.minimum(rs + chunk, nkeys)
    nblk = gl.maximum((re - rs + BN - 1) // BN, 0)
    if ROOM:
        
        
        
        
        early = (re <= seq) | ((seq - rs) >= (STAGES - 1) * BN)
        if early:
            tt = gl.arange(0, BN, layout=gl.SliceLayout(1, BLK))
            cc = gl.arange(0, D, layout=gl.SliceLayout(0, BLK))
            cbase = h * D
            cmask = gl.expand_dims(cc >= 0, 0)
            for i in gl.static_range(STAGES - 1):
                t = rs + i * BN + tt
                km = t < re
                if i == 0:
                    pg = pg0
                elif i == 1:
                    pg = pg1
                else:
                    pg = pg2
                row = pg * PAGE + t % PAGE
                off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
                m2 = gl.expand_dims(km, 1) & cmask
                _gl_async.async_copy_global_to_shared(k_s.index(i), kc_ptr + off, m2)
                _gl_async.async_copy_global_to_shared(v_s.index(i), vc_ptr + off, m2)
                _gl_async.commit_group()

    
    r = gl.arange(0, R, layout=gl.SliceLayout(1, BLKQ))
    cq = gl.arange(0, D, layout=gl.SliceLayout(0, BLKQ))
    qsrc = (b * L + r % L).to(gl.int64) * qkv_stride + (h * GROUP + r // L) * D
    if ROOM:
        xq = xq_.to(gl.float32)
    else:
        xq = gl.load(qkv_ptr + gl.expand_dims(qsrc, 1) + gl.expand_dims(cq, 0)).to(gl.float32)
    rstd_q = gl.rsqrt(gl.sum(xq * xq, 1) / D + eps)
    q8 = (xq * gl.expand_dims(rstd_q, 1)).to(gl.float8e4nv)
    q_s.store(q8)
    v16_s.index(1).store(gl.zeros([BN, D], gl.float16, BLK))
    
    
    j8 = gl.arange(0, 8, layout=gl.SliceLayout(1, BLKQ))
    tok8 = (b * L + j8).to(gl.int64)
    if ROOM:
        kx = kx_.to(gl.float32)
        vx = vx_.to(gl.float32)
    else:
        kx = gl.load(qkv_ptr + gl.expand_dims(tok8 * qkv_stride + (HQ + h) * D, 1) + gl.expand_dims(cq, 0)).to(gl.float32)
        vx = gl.load(qkv_ptr + gl.expand_dims(tok8 * qkv_stride + (HQ + HKV + h) * D, 1) + gl.expand_dims(cq, 0)).to(gl.float32)
    rstd_k = gl.rsqrt(gl.sum(kx * kx, 1) / D + eps)
    if ROOM:
        kn8 = ((kx * gl.expand_dims(rstd_k, 1)) / ks_).to(gl.float8e4nv)
        vn8 = (vx / vs_).to(gl.float8e4nv)
        loc8 = loc8_.to(gl.int64)
    else:
        kn8 = ((kx * gl.expand_dims(rstd_k, 1)) / gl.load(kscale_ptr)).to(gl.float8e4nv)
        vn8 = (vx / gl.load(vscale_ptr)).to(gl.float8e4nv)
        loc8 = gl.load(cache_loc_ptr + tok8).to(gl.int64)
    pos8 = seq + j8
    own = (pos8 >= rs) & (pos8 < re)
    kvdst = gl.expand_dims(loc8 * (HKV * D) + h * D, 1) + gl.expand_dims(cq, 0)
    if re > seq:
        gl.store(kc_ptr + kvdst, kn8, mask=gl.expand_dims(own, 1))
        gl.store(vc_ptr + kvdst, vn8, mask=gl.expand_dims(own, 1))
        _membar_gl(seq)
    ghop.fence_async_shared()
    gl.barrier()

    
    tt = gl.arange(0, BN, layout=gl.SliceLayout(1, BLK))
    cc = gl.arange(0, D, layout=gl.SliceLayout(0, BLK))
    cbase = h * D
    cmask = gl.expand_dims(cc >= 0, 0)
    tbase = table_ptr + b * table_stride
    if ROOM:
        if (re > seq) & ((seq - rs) < (STAGES - 1) * BN):
            for i in gl.static_range(STAGES - 1):
                t = rs + i * BN + tt
                km = t < re
                if ROOM:
                    if i == 0:
                        pg = pg0
                    elif i == 1:
                        pg = pg1
                    else:
                        pg = pg2
                else:
                    pg = gl.load(tbase + t // PAGE, mask=km, other=0)
                row = pg * PAGE + t % PAGE
                off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
                m2 = gl.expand_dims(km, 1) & cmask
                _gl_async.async_copy_global_to_shared(k_s.index(i), kc_ptr + off, m2)
                _gl_async.async_copy_global_to_shared(v_s.index(i), vc_ptr + off, m2)
                _gl_async.commit_group()
    else:
        for i in gl.static_range(STAGES - 1):
            t = rs + i * BN + tt
            km = t < re
            if ROOM:
                if i == 0:
                    pg = pg0
                elif i == 1:
                    pg = pg1
                else:
                    pg = pg2
            else:
                pg = gl.load(tbase + t // PAGE, mask=km, other=0)
            row = pg * PAGE + t % PAGE
            off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
            m2 = gl.expand_dims(km, 1) & cmask
            _gl_async.async_copy_global_to_shared(k_s.index(i), kc_ptr + off, m2)
            _gl_async.async_copy_global_to_shared(v_s.index(i), vc_ptr + off, m2)
            _gl_async.commit_group()
    tn = rs + (STAGES - 1) * BN + tt
    if not ROOM:
        pg_n = gl.load(tbase + tn // PAGE, mask=tn < re, other=0)

    _gl_async.wait_group(STAGES - 2)
    ghop.fence_async_shared()
    gl.barrier()
    if S16:
        zero_s = gl.zeros([R, BN], gl.float16, MMA8)
    else:
        zero_s = gl.zeros([R, BN], gl.float32, MMA8)
    s_cur = ghop.warpgroup_mma(q_s, k_s.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    acc = gl.zeros([R, D], gl.float32, MMA16)
    p_zero = gl.zeros([R, BN], gl.float16, PL)
    acc = ghop.warpgroup_mma(p_zero, v16_s.index(1), acc, use_acc=True, is_async=True)   
    if LSUM_TC:                                        
        lacc = ghop.warpgroup_mma(gl.zeros([R, BN], gl.float16, PLL), ones_s.permute((1, 0)), lacc, use_acc=True,
                                  is_async=True)

    m_i = gl.full([R], -1e30, gl.float32, gl.SliceLayout(1, MMA8))          
    mr16 = gl.full([R], -30000.0, gl.float16, gl.SliceLayout(1, MMA8))        
    scale16 = scale.to(gl.float16)
    l_i = gl.zeros([R], gl.float32, gl.SliceLayout(1, MMA8))
    kcol = gl.arange(0, BN, layout=gl.SliceLayout(0, MMA8))
    rrow = gl.arange(0, R, layout=gl.SliceLayout(1, MMA8))
    jlim = seq + 1 + rrow % L                        
    neg_inf = float("-inf")

    if UNROLL == 1:
        for i in range(nblk):
            ib = i + STAGES - 1
            st_i = ib % STAGES
            t = rs + ib * BN + tt
            km = t < re
            row = pg_n * PAGE + t % PAGE
            off = gl.expand_dims(row * (HKV * D) + cbase, 1) + gl.expand_dims(cc, 0)
            m2 = gl.expand_dims(km, 1) & cmask
            _gl_async.async_copy_global_to_shared(k_s.index(st_i), kc_ptr + off, m2)
            _gl_async.async_copy_global_to_shared(v_s.index(st_i), vc_ptr + off, m2)
            _gl_async.commit_group()
            tn = t + BN
            pg_n = gl.load(tbase + tn // PAGE, mask=tn < re, other=0)
            st_c = i % STAGES                      
            v8 = v_s.index(st_c).load(BLK)
            v16_s.index(i % 2).store(v8.to(gl.float16))
            _gl_async.wait_group(STAGES - 2)      
            ghop.fence_async_shared()             
            gl.barrier()                           
            st_n = (i + 1) % STAGES
            s_next = ghop.warpgroup_mma(q_s, k_s.index(st_n).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            if LSUM_TC:
                s_cur = ghop.warpgroup_mma_wait(3, deps=[s_cur])  
            else:
                s_cur = ghop.warpgroup_mma_wait(2, deps=[s_cur])  
            if i >= nblk - 2:                                     
                tcur = rs + i * BN + kcol
                valid = (gl.expand_dims(tcur, 0) < gl.expand_dims(jlim, 1)) & gl.expand_dims(tcur < re, 0)
                s_cur = gl.where(valid, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
            if WINDOW > 0:
                if (s == 0) & (i == 0):                           
                    tcur0 = rs + kcol
                    vlo = gl.expand_dims(tcur0, 0) >= gl.expand_dims(jlim - WINDOW, 1)
                    s_cur = gl.where(vlo, s_cur, gl.full([R, BN], neg_inf, s_cur.dtype, MMA8))
            if S16:
                mr_new = gl.maximum(mr16, gl.max(s_cur, axis=1))                        
                alpha = gl.exp2((mr16 - mr_new).to(gl.float32) * scale)
                x16 = (s_cur - gl.expand_dims(mr_new, 1)) * scale16                     
                p16 = _ex2_f16x2(x16)
                l_i = l_i * alpha + gl.sum(p16, axis=1).to(gl.float32)
                mr16 = mr_new
            elif EXP16:
                m_new = gl.maximum(m_i, gl.max(s_cur, axis=1) * scale)
                alpha = gl.exp2(m_i - m_new)
                x16 = (s_cur * scale - gl.expand_dims(m_new, 1)).to(gl.float16)
                p16 = _ex2_f16x2(x16)
                l_i = l_i * alpha + gl.sum(p16, axis=1).to(gl.float32)
                m_i = m_new
            else:
                m_new = gl.maximum(m_i, gl.max(s_cur, axis=1) * scale)
                alpha = gl.exp2(m_i - m_new)
                x = s_cur * scale - gl.expand_dims(m_new, 1)
                if POLY == 1:
                    p = _exp2_poly(x)
                elif POLY == 2:
                    if i % 2 == 0:
                        p = _exp2_poly(x)
                    else:
                        p = gl.exp2(x)
                else:
                    p = gl.exp2(x)
                if not LSUM_TC:
                    l_i = l_i * alpha + gl.sum(p, axis=1)
                m_i = m_new
                p16 = p.to(gl.float16)
            if LSUM_TC:
                acc = ghop.warpgroup_mma_wait(2, deps=[acc])      
            else:
                acc = ghop.warpgroup_mma_wait(1, deps=[acc])      
            alpha16 = gl.convert_layout(alpha, gl.SliceLayout(1, MMA16))
            acc = acc * gl.expand_dims(alpha16, 1)
            acc = ghop.warpgroup_mma(gl.convert_layout(p16, PL), v16_s.index(i % 2), acc, use_acc=True, is_async=True)
            if LSUM_TC:
                lacc = ghop.warpgroup_mma_wait(1, deps=[lacc])    
                alphal = gl.convert_layout(alpha, gl.SliceLayout(1, MMAL))
                lacc = lacc * gl.expand_dims(alphal, 1)
                lacc = ghop.warpgroup_mma(gl.convert_layout(p16, PLL), ones_s.permute((1, 0)), lacc, use_acc=True,
                                          is_async=True)
            s_cur = s_next
    else:
        for i0 in range(0, nblk, UNROLL):
            for u in gl.static_range(UNROLL):
                s_cur, acc, m_i, l_i, pg_n, lacc = _l8_step(
                    i0 + u, nblk, rs, re, s, pg_n, s_cur, acc, m_i, l_i, tbase, kc_ptr, vc_ptr, q_s, k_s, v_s, v16_s,
                    tt, cc, cbase, cmask, kcol, jlim, scale, neg_inf, ones_s, lacc,
                    (i0 + u + STAGES - 1) % STAGES, (i0 + u) % STAGES, (i0 + u + 1) % STAGES, (i0 + u) % 2,
                    BN, STAGES, PAGE, HKV, D, R, WINDOW, POLY, LSUM_TC, MASKFREE, BLK, MMA8, MMA16, PL, MMAL, PLL)
    acc = ghop.warpgroup_mma_wait(0, deps=[acc])
    if LSUM_TC:
        lacc = ghop.warpgroup_mma_wait(0, deps=[lacc])
        l_i = gl.convert_layout(gl.sum(lacc, axis=1) * 0.125, gl.SliceLayout(1, MMA8))   

    if S16:
        m_i = mr16.to(gl.float32) * scale
    gl.store(wm_ptr + pid * R + rrow, m_i)
    gl.store(wl_ptr + pid * R + rrow, l_i)
    rr2 = gl.arange(0, R, layout=gl.SliceLayout(1, MMA16))
    dd = gl.arange(0, D, layout=gl.SliceLayout(0, MMA16))
    gl.store(wacc_ptr + pid * R * D + gl.expand_dims(rr2, 1) * D + gl.expand_dims(dd, 0), acc)

GL_B1 = {'bn': 64, 'stages': 4, 'grid': 256, 'maxnreg': 168, 'unroll': 0}   
GL_BIG = {'bn': 64, 'stages': 4, 'mult': 2, 'maxnreg': None}   
GL_BIG_MIN_BATCH = 2   
GL_FOLD_MAX_BATCH = 4096   


def _gluon_l8_ok(cfg, data) -> bool:
    if not (cfg["q_len"] == 8 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and data["k_cache"].numel() < (1 << 31)):
        return False
    if cfg["window"]:
        return bool(GL_WIN) and cfg["batch"] >= GL_WIN_MIN_BATCH
    return cfg["batch"] >= GL_L8_MIN_BATCH


def _gluon_l8_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    group = hq // hkv
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    kc8 = k_cache.view(torch.uint8).view(-1, hkv * d)
    vc8 = v_cache.view(torch.uint8).view(-1, hkv * d)
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    window = cfg["window"]
    fold = (not window) and (not theta) and batch <= GL_FOLD_MAX_BATCH   
    if not fold:
        block_h = 32
        q8 = torch.empty((tokens, hq, d), dtype=torch.uint8, device=device)
        _pre_kernel[(tokens, triton.cdiv(hq + 2 * hkv, block_h))](
            qkv, q8, kc8, vc8, data["cache_loc"], data["positions"], invf, data["k_scale"], data["v_scale"],
            qkv.stride(0), RMS_EPS,
            HQ=hq, HKV=hkv, D=d, GROUP=group, BLOCK_H=block_h, HAS_ROPE=bool(theta), PACK=False,
            num_warps=4, launch_pdl=True)
    if window:
        nsplit = GL_WIN_SPLITS[0 if batch <= 2 else (1 if batch <= 16 else 2)]
    else:
        nsplit = _gluon_nsplit(batch * hkv)
    bn, stages, maxnreg = GL_BN, GL_STAGES, GL_MAXNREG
    if GL_B1 is not None and batch == 1 and not window:   
        bn, stages, maxnreg = GL_B1['bn'], GL_B1['stages'], GL_B1['maxnreg']
        nsplit = GL_B1['grid'] // hkv
    if GL_BIG is not None and batch >= GL_BIG_MIN_BATCH and not window:   
        bn, stages, maxnreg = GL_BIG['bn'], GL_BIG['stages'], GL_BIG['maxnreg']   
        nsplit = nsplit * GL_BIG['mult']
    unroll = GL_B1['unroll'] if (GL_B1 is not None and batch == 1 and not window and GL_B1.get('unroll')) else (GL_UNROLL if batch >= GL_UNROLL_MIN_BATCH else 1)
    slots = batch * hkv * nsplit
    ws_m = torch.empty((slots, 64), dtype=torch.float32, device=device)
    ws_l = torch.empty((slots, 64), dtype=torch.float32, device=device)
    ws_acc = torch.empty((slots, 64, d), dtype=torch.float32, device=device)
    kc = k_cache.view(-1, hkv * d)
    vc = v_cache.view(-1, hkv * d)
    table = data["page_table"]
    extra = {"maxnreg": maxnreg} if maxnreg else {}
    if fold:
        handle = _gl_l8f_kernel[(slots,)](
            qkv, data["cache_loc"], data["v_scale"], data["seq_lens"], table, kc, vc, data["k_scale"], ws_m, ws_l, ws_acc,
            table.stride(0), qkv.stride(0), RMS_EPS, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
            HQ=hq, HKV=hkv, D=d, PAGE=page, NSPLIT=nsplit, BN=bn, STAGES=stages, EXP16=GL_EXP16, S16=GL_S16,
            WINDOW=window, POLY=GL_POLY, UNROLL=unroll, LSUM_TC=GL_LSUM_TC,
            MASKFREE=GL_MASKFREE, ROOM=bool(batch == 1 and page == 1 and not window and stages == 4),   
            num_warps=GL_WARPS, **extra)
    else:
        handle = _gl_l8_kernel[(slots,)](
            q8.view(FP8), data["seq_lens"], table, kc, vc, data["k_scale"], ws_m, ws_l, ws_acc,
            table.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
            HQ=hq, HKV=hkv, D=d, PAGE=page, NSPLIT=nsplit, BN=GL_BN, STAGES=GL_STAGES, EXP16=GL_EXP16, S16=GL_S16,
            WINDOW=window, POLY=GL_POLY, UNROLL=(GL_UNROLL if batch >= GL_UNROLL_MIN_BATCH else 1), LSUM_TC=GL_LSUM_TC,
            MASKFREE=GL_MASKFREE,
            num_warps=GL_WARPS, **extra)
    _diag(handle, ("gluon-l8", batch, nsplit, GL_BN, GL_STAGES, GL_WARPS, GL_MAXNREG, GL_EXP16, GL_S16, GL_POLY, window,
                   GL_UNROLL if batch >= GL_UNROLL_MIN_BATCH else 1, GL_LSUM_TC, GL_MASKFREE))
    _diag_ptx_hist(handle, ("gluon-l8-ptx", GL_BN, GL_STAGES, GL_WARPS, GL_MAXNREG, GL_EXP16, GL_S16, GL_POLY, window,
                            GL_UNROLL if batch >= GL_UNROLL_MIN_BATCH else 1, GL_LSUM_TC, GL_MASKFREE))
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    if GL_MERGE_CUDA:
        _ext.gl_merge(ws_m, ws_l, ws_acc, qkv, out, data["v_scale"], nsplit, hkv, hq, RMS_EPS)
        return out
    if nsplit > GL_MERGE_MAX1:
        ng = -(-nsplit // GL_MERGE_GS)
        g_m = torch.empty((batch * hkv * ng, 64), dtype=torch.float32, device=device)
        g_l = torch.empty((batch * hkv * ng, 64), dtype=torch.float32, device=device)
        g_acc = torch.empty((batch * hkv * ng, 64, d), dtype=torch.float32, device=device)
        _gl_l8_merge1_kernel[(batch * hkv * ng,)](
            ws_m, ws_l, ws_acc, g_m, g_l, g_acc,
            D=d, NSPLIT=nsplit, GS=GL_MERGE_GS, NG=ng, UNR=GL_MERGE_GS, num_warps=4, launch_pdl=True)
        ws_m, ws_l, ws_acc, nsplit = g_m, g_l, g_acc, ng
    _gl_l8_merge_kernel[(batch * hkv,)](
        qkv, out, ws_m, ws_l, ws_acc, data["v_scale"], qkv.stride(0), RMS_EPS,
        HQ=hq, HKV=hkv, GROUP=group, D=d, NSPLIT=nsplit, UNR=GL_MERGE_UNR, num_warps=4, launch_pdl=True)
    return out













TRITON_L8_WINDOW_MIN_BATCH = 33 if CUDA_L8_GM_LARGE else 17  
                                   
                                   
TRITON_L8_FULL_MAX_BATCH = 1


def _triton_l8_ok(cfg) -> bool:
    return (2 <= cfg["q_len"] <= 8 and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and cfg["num_q_heads"] % cfg["num_kv_heads"] == 0
            and cfg["batch"] * cfg["num_kv_heads"] <= CNT2_OFF)   


WL8_CFG = {'NST': 8, 'MERGE': 1, 'PROLOGUE': 1, 'CONSUME': 1, 'QRELOAD': 1, 'PW': 4, 'TRACK': 1, 'STAMP': 0, 'HALF': 1, 'TD': 2, 'TKB32': 0, 'NCW': 3, 'FASTMAX': 0, 'TKF': 0, 'DBG': 0, 'PCV': 0, 'PDLM': 0, 'OCC': 1, 'ABL': 0, 'TKS': 0, 'TKE': 1, 'MLB': 1, 'TMA': 0, 'OWN': 2, 'SMR': 0, 'SMRC': 128, 'MRG8': 2, 'TDT': 0, 'H1': 0, 'CMB': 1, 'DSM': 1}
WL8_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>

#define WL_NST 8
#define WL_MERGE 1
#define WL_PROLOGUE 1
#define WL_CONSUME 1
#define WL_DBG 0
#define WL_QRELOAD 1
#define WL_PWARPS 4
#define WL_TRACK 1
#define WL_STAMP 0
#define WL_HALF 1
#define WL_TD 2
#define WL_TKB32 0
#define WL_NCW_K 3
#define WL_FASTMAX 0
#define WL_TKF 0
#define WL_PCV 0
#define WL_PDLM 0
#define WL_OCC 1
#define WL_ABL 0
#define WL_TKE 1
#define WL_TMA 0
#define WL_OWN 2
#if WL_OWN == 2 && !1
#error "OWN 2 needs PROLOGUE 1"
#endif
#define WL_MLB 1
#define WL_TKS 0
#define WL_SMR 0
#define WL_SMRC 128
#define WL_MRG8 2
#define WL_CMB 1
#define WL_DSM 1
#if WL_DSM && !(WL_CMB && WL_MRG8)
#error "DSM needs CMB 1 and MRG8 1"
#endif
#define WL_TDT 0
#define WL_H1 0
namespace {
constexpr int WL_PT = 32 * WL_PWARPS;      
constexpr int WL_NCW = WL_NCW_K;           
constexpr int WL_CT = 128 * WL_NCW;        
constexpr int WL_NV16 = WL_PCV ? WL_NST : WL_NCW;   
constexpr int WL_NT = WL_CT + WL_PT;       
#if WL_SMR
static_assert(WL_PWARPS % 4 == 0, "SMR: whole producer warpgroups");
constexpr int WL_SMR_L = (65536 / WL_NT) / 8 * 8;                                   
constexpr int WL_SMR_P = ((WL_SMR_L * WL_NT - WL_SMRC * WL_CT) / WL_PT) / 8 * 8;     
static_assert(WL_SMR_P >= 24 && WL_SMRC <= 256 && WL_SMRC % 8 == 0 && WL_SMRC > WL_SMR_L, "setmaxnreg split");
#endif
constexpr int WL_GK = 64;                  
constexpr int WL_RT = 64;                  
constexpr int WL_XS = 72;                  
constexpr int WL_LMAX = 8;
constexpr int WL_RB = WL_HALF ? 64 : 128;  
constexpr int WL_SLOT = 2 * WL_GK * WL_RB;  
constexpr int WL_TDE = WL_TD ? WL_TD : WL_NST - 1;   
__device__ __forceinline__ int wl_swz(int row, int chunk) { return WL_HALF ? (chunk ^ ((row >> 1) & 3)) : (chunk ^ (row & 7)); }
template <int CS> constexpr int wl_per() { return (2047 + WL_LMAX + CS - 1) / CS; }                 
template <int CS> constexpr int wl_wr() { return ((wl_per<CS>() + WL_GK - 1) / WL_GK) * WL_GK; }     
template <int CS> constexpr int wl_ng() { return wl_wr<CS>() / WL_GK; }
template <int CS> constexpr int wl_rpc() { return (WL_RT + CS - 1) / CS; }                           
struct WParams {
  const uint16_t* __restrict__ qkv;
  const int* __restrict__ seq_lens;
  const int64_t* __restrict__ cache_loc;
  const int* __restrict__ table;
  uint8_t* __restrict__ kc;
  uint8_t* __restrict__ vc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  const float* __restrict__ inv_freq;
  uint16_t* __restrict__ out;
  float* __restrict__ ws;
  unsigned* __restrict__ tk;
  int pdl;
  int B, L, Hq, Hkv, qkv_stride, table_stride, row_bytes, page_shift, window, rope;
  float scale_base, eps;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cp_async_wait_dyn(int n) {
  switch (n) {
    case 7: cp_async_wait<7>(); break; case 6: cp_async_wait<6>(); break; case 5: cp_async_wait<5>(); break;
    case 4: cp_async_wait<4>(); break; case 3: cp_async_wait<3>(); break; case 2: cp_async_wait<2>(); break;
    case 1: cp_async_wait<1>(); break; default: cp_async_wait<0>(); break;
  }
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWLW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WLW_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr, int rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(saddr), "r"(rank)); return d;
}
__device__ __forceinline__ void st_dsm_f32(uint32_t a, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void st_dsm_f32x2(uint32_t a, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\n" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t mbar_cluster) {   
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(mbar_cluster) : "memory");
}
__device__ __forceinline__ void st_dsm_f32x4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo, float hi) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo)); return (uint32_t)d;
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float* x) {
  uint2 r;
  r.x = pack_e4m3x2(x[0], x[1]) | (pack_e4m3x2(x[2], x[3]) << 16);
  r.y = pack_e4m3x2(x[4], x[5]) | (pack_e4m3x2(x[6], x[7]) << 16);
  return r;
}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ void rms8(float* x, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
}
__device__ __forceinline__ void rope8_tab(float* x, const float* sn, const float* cn) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x0 = x[2 * i], x1 = x[2 * i + 1];
    x[2 * i] = x0 * cn[i] - x1 * sn[i];
    x[2 * i + 1] = x0 * sn[i] + x1 * cn[i];
  }
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_operand(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1u << 16;
  d |= (uint64_t)(1024u >> 4) << 32;
  d |= (uint64_t)1u << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1u << 16;
  d |= (uint64_t)(512u >> 4) << 32;
  d |= (uint64_t)2u << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k(uint32_t smem_addr) { return WL_HALF ? desc_sw64(smem_addr) : desc_sw128(smem_addr); }
__device__ __forceinline__ void wgmma_e4m3_rs_n64(float* d, const uint32_t* a, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_f16_rs_n64_tB(float* d, const uint32_t* a, uint64_t db, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  unsigned short s = (unsigned short)v; uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define WL_NSTAMP 16
constexpr float WL_TAU = 0.0f;   
constexpr float WL_POFF = 8.0f;  
template <int CS, bool TK = false>
constexpr int64_t wl_smem_bytes() {
  return 1024 + (int64_t)WL_NST * WL_SLOT + WL_NV16 * WL_GK * 128 + (WL_NCW - 1) * 36 * 128 * 4 + WL_RT * 64 + 2 * WL_LMAX * 64 + 2 * WL_LMAX * 32 * 4
         + ((WL_DSM && !TK) ? CS * wl_rpc<CS>() * WL_XS * 4 : 0) + wl_wr<CS>() * 4 + 8 * (2 * WL_NST + 2) + 64;
}
constexpr int WL_TB = 16;                  
__device__ __forceinline__ int wl_ldg_pred_s32(const int* ptr, bool pred) {
  int v = 0;
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p ld.global.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(ptr), "r"((int)pred));
  return v;
}
template <int CS, bool TK>
__global__ void __launch_bounds__(WL_NT, WL_OCC) wl8r_kernel(const WParams p) {
  static_assert(WL_OCC == 1 || (WL_PDLM == 1 && WL_NCW == 1), "OCC 2 needs PDLM (no clusters) and one consumer warpgroup");
  static_assert(CS == 2 || CS == 3 || CS == 4 || CS == 8 || CS == 16, "cluster size 2, 3, 4, 8 or 16");
  constexpr int WR = wl_wr<CS>();
  constexpr int RPC = wl_rpc<CS>();
  constexpr bool RAGGED = (CS * RPC != WL_RT);                      
  __shared__ int s_last;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   
  uint8_t* ring = smem;                                             
  uint8_t* sV16 = ring + WL_NST * WL_SLOT;                          
  float* xchg = reinterpret_cast<float*>(sV16 + WL_NV16 * WL_GK * 128);   
  uint8_t* q8 = reinterpret_cast<uint8_t*>(xchg + (WL_NCW - 1) * 36 * 128);   
  uint8_t* stashK = q8 + WL_RT * 64;                                
  uint8_t* stashV = stashK + WL_LMAX * 64;                          
  float* s_sin = reinterpret_cast<float*>(stashV + WL_LMAX * 64);   
  float* s_cos = s_sin + WL_LMAX * 32;                              
#if WL_DSM
  float* xrec = s_cos + WL_LMAX * 32;                               
  int* pid = reinterpret_cast<int*>(xrec + (TK ? 0 : CS * RPC * WL_XS));   
#else
  int* pid = reinterpret_cast<int*>(s_cos + WL_LMAX * 32);          
#endif
  const uint32_t mbar0 = (smem_u32(pid + WR) + 15u) & ~15u;
  auto MB_FULL = [&](int s) { return mbar0 + 8u * (uint32_t)s; };
  auto MB_EMPTY = [&](int s) { return mbar0 + 8u * (uint32_t)(WL_NST + s); };
  const uint32_t MB_ANG = mbar0 + 8u * (uint32_t)(2 * WL_NST);
  const uint32_t MB_STASH = mbar0 + 8u * (uint32_t)(2 * WL_NST + 1);
  const uint32_t MB_INBOX = mbar0 + 8u * (uint32_t)(2 * WL_NST + 2);   
  const int tid = threadIdx.x, lane = tid & 31;
  const bool producer = tid >= WL_CT;
  const int ptid = tid - WL_CT;
  const int wg = tid >> 7;                                          
  const int ctid = tid & 127;                                       
  const int L = p.L, window = p.window;
  const int b = blockIdx.x / CS, r = blockIdx.x - b * CS;
  const int hk = blockIdx.y;                                        
  const int ps = p.page_shift;
  const int pmask = (1 << ps) - 1;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
#if WL_STAMP == 1
  unsigned long long* stamps = reinterpret_cast<unsigned long long*>(p.ws + (size_t)p.B * p.Hkv * CS * (WL_RT * WL_XS));
  const bool stamp_cta = (blockIdx.x == 0 && blockIdx.y == 0);
#define STAMP(i) do { if (stamp_cta && (tid == 0 || tid == WL_CT)) stamps[(tid == 0 ? 0 : WL_NSTAMP) + (i)] = gtimer(); } while (0)
#else
#define STAMP(i) do {} while (0)
#endif
#if WL_STAMP == 2
  long long* census = reinterpret_cast<long long*>(p.ws + (size_t)p.B * p.Hkv * CS * (WL_RT * WL_XS))
                      + 16 * (blockIdx.y * gridDim.x + blockIdx.x);
  if (tid == 0) { unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); census[0] = smid_; census[1] = (long long)gtimer();
                  census[12] = 0; census[13] = 0; census[14] = 0; census[15] = 0; }
  long long ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  long long tprev = 0;
  const bool phw = tid < 32;
#define PH_BEGIN() do { if (phw) tprev = clock64(); } while (0)
#define PH_MARK(i) do { if (phw) { const long long t_ = clock64(); ph[i] += t_ - tprev; tprev = t_; } } while (0)
#else
#define PH_BEGIN() do {} while (0)
#define PH_MARK(i) do {} while (0)
#endif
  STAMP(0);
#if WL_PDLM
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   
#endif
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < WL_NST; ++s) { mbar_init(MB_FULL(s), WL_TMA ? (uint32_t)WL_PT : 2u * WL_PT); mbar_init(MB_EMPTY(s), 128u); }
    mbar_init(MB_ANG, (uint32_t)WL_CT);
    mbar_init(MB_STASH, 128u);
#if WL_DSM
    if constexpr (!TK) {                                            
      mbar_init(MB_INBOX, 1u);
      mbar_arrive_expect_tx(MB_INBOX, (uint32_t)((CS - 1) * (RAGGED ? min(RPC, WL_RT - RPC * r) : RPC) * (WL_XS * 4)));
    }
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#if WL_MERGE && WL_PDLM != 1
#if WL_MRG8
  constexpr int ITEMS = TK ? WL_RT * 8 : RPC * 8;
  static_assert(ITEMS <= WL_NT, "MRG8: one merge item per thread");
  constexpr int ROW0 = TK ? 0 : RPC;                                
  uint4 graw = make_uint4(0u, 0u, 0u, 0u);
  if (tid < ITEMS) {
    const int row = ROW0 * r + (tid >> 3), c = tid & 7;
    const int qh = row >> 3, j = row & 7;
    if (j < L && (!RAGGED || row < WL_RT)) {
      const uint16_t* gp = p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + hk * 8 + qh) * 64;
#if WL_MRG8 == 2
      const uint2 g0 = *reinterpret_cast<const uint2*>(gp + c * 4), g1 = *reinterpret_cast<const uint2*>(gp + 32 + c * 4);
      graw = make_uint4(g0.x, g0.y, g1.x, g1.y);
#else
      graw = *reinterpret_cast<const uint4*>(gp + c * 8);
#endif
    }
  }
  asm volatile("" : "+r"(graw.x), "+r"(graw.y), "+r"(graw.z), "+r"(graw.w) :: "memory");   
#else
  constexpr int ITEMS = TK ? WL_RT * 16 : RPC * 16;
  constexpr int NIT = (ITEMS + WL_NT - 1) / WL_NT;
  constexpr int ROW0 = TK ? 0 : RPC;                                
  uint2 graw[NIT];
#pragma unroll
  for (int k = 0; k < NIT; ++k) {
    const int it = tid + WL_NT * k;
    graw[k] = make_uint2(0u, 0u);
    if (it < ITEMS) {
      const int row = ROW0 * r + (it >> 4), c = it & 15;
      const int qh = row >> 3, j = row & 7;
      if (j < L && (!RAGGED || row < WL_RT))
        graw[k] = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride
                                                  + (size_t)(p.Hq + 2 * p.Hkv + hk * 8 + qh) * 64 + c * 4);
    }
    asm volatile("" : "+r"(graw[k].x), "+r"(graw[k].y) :: "memory");   
  }
#endif
#endif
  const int d8 = (tid & 7) * 8;
#if WL_PROLOGUE
  constexpr int WL_QK = (WL_RT * 8 + WL_CT - 1) / WL_CT;
  uint4 qraw[WL_QK];
  if (!producer) {
#pragma unroll
    for (int k = 0; k < WL_QK; ++k) {
      const int i = tid + WL_CT * k;                                
      const int rr = i >> 3, qh = rr >> 3, j = rr & 7;
      qraw[k] = make_uint4(0u, 0u, 0u, 0u);
      if (i < WL_RT * 8 && j < L)
        qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(hk * 8 + qh) * 64 + d8);
    }
  }
#endif
  const int seq = p.seq_lens[b];
  const int nb = seq + L;
  const int wlo = window ? max(0, nb - L - window + 1) : 0;
  const int per = (nb - wlo + CS - 1) / CS;
  const int klo = wlo + r * per;
  const int khi = min(klo + per, nb);
  const int cnt = max(khi - klo, 0);
  const int ncached = max(min(khi, seq) - klo, 0);
  const int ng = (cnt + WL_GK - 1) / WL_GK;
  __syncthreads();                                                  
#if WL_DSM
  if constexpr (!TK) cluster_arrive_relaxed();                       
#endif
  if (producer) {
#if WL_SMR
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WL_SMR_P));
#endif
    const int* tab = p.table + (size_t)b * p.table_stride;
    const int e0 = klo >> ps;
    const int nent = ncached > 0 ? (((klo + ncached - 1) >> ps) - e0 + 1) : 0;
    STAMP(1);                                                       
    for (int i0 = 0; i0 < nent; i0 += WL_TB * WL_PT) {
      int tv[WL_TB];
#pragma unroll
      for (int u = 0; u < WL_TB; ++u) { const int i = i0 + ptid + u * WL_PT; tv[u] = wl_ldg_pred_s32(tab + e0 + i, i < nent); }
#pragma unroll
      for (int u = 0; u < WL_TB; ++u) { const int i = i0 + ptid + u * WL_PT; if (i < nent) pid[i] = tv[u]; }
    }
    bar_sync(1, WL_PT);
    STAMP(2);                                                       
    constexpr int CPR = WL_RB / 16;                                  
    const int chl = ptid % CPR;
#if WL_PCV
    auto pcv_convert = [&](int s) {
      bar_sync(1, WL_PT);
      const uint8_t* slotV = ring + s * WL_SLOT + WL_GK * WL_RB;
      uint8_t* tile = sV16 + s * (WL_GK * 128);
      const int kk = ptid & 63;
#pragma unroll
      for (int i = 0; i < 4 / (WL_PT >> 6); ++i) {
        const int i4 = (ptid >> 6) + (WL_PT >> 6) * i;
        const uint4 v = *reinterpret_cast<const uint4*>(slotV + kk * WL_RB + (wl_swz(kk, WL_HALF ? i4 : 4 * (hk & 1) + i4) << 4));
        uint4 f0, f1;
        f0.x = e4m3x2_to_f16x2(v.x); f0.y = e4m3x2_to_f16x2(v.x >> 16);
        f0.z = e4m3x2_to_f16x2(v.y); f0.w = e4m3x2_to_f16x2(v.y >> 16);
        f1.x = e4m3x2_to_f16x2(v.z); f1.y = e4m3x2_to_f16x2(v.z >> 16);
        f1.z = e4m3x2_to_f16x2(v.w); f1.w = e4m3x2_to_f16x2(v.w >> 16);
        uint8_t* row = tile + kk * 128;
        const int lc = 2 * i4;
        *reinterpret_cast<uint4*>(row + ((lc ^ (kk & 7)) << 4)) = f0;
        *reinterpret_cast<uint4*>(row + (((lc + 1) ^ (kk & 7)) << 4)) = f1;
      }
      fence_proxy_async();
    };
#else
    auto pcv_convert = [&](int) {};
#endif
    const int nown = cnt - ncached;
    const int g_lo = nown > 0 ? ncached / WL_GK : 1 << 30;
    const int g_hi = nown > 0 ? (cnt - 1) / WL_GK : -1;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
      const int s = g % WL_NST;
      if (g >= WL_NST) mbar_wait(MB_EMPTY(s), (uint32_t)(((g / WL_NST) - 1) & 1));
      const uint32_t slotK = smem_u32(ring + s * WL_SLOT), slotV = slotK + WL_GK * WL_RB;
#if WL_TMA
      static_assert(WL_HALF == 1 && WL_PT == 128 && WL_PROLOGUE == 0 && WL_TRACK == 1, "TMA probe: half rows, 4 producer warps, loads only");
      {
        const int kl = ptid & 63, kk = g * WL_GK + kl, t = klo + kk;
        const bool cached = kk < ncached;
        int64_t rowi = 0;
        if (cached) rowi = (ps == 0) ? (int64_t)pid[kk] : (((int64_t)pid[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (size_t)hk * 64;
        const uint8_t* gsrc = ((ptid >> 6) ? p.vc : p.kc) + goff;
        const uint32_t dst = ((ptid >> 6) ? slotV : slotK) + (uint32_t)(kl * WL_RB);
        mbar_arrive_expect_tx(MB_FULL(s), cached ? 64u : 0u);          
        if (cached) {
#if WL_TMA == 1
          bulk_g2s(dst, gsrc, 64u, MB_FULL(s));
#else
#pragma unroll
          for (int c = 0; c < 4; ++c) bulk_g2s(dst + (uint32_t)(wl_swz(kl, c) << 4), gsrc + c * 16, 16u, MB_FULL(s));
#endif
        }
      }
#else
#pragma unroll
      for (int u = 0; u < (WL_GK * CPR) / WL_PT; ++u) {             
        const int kl = (ptid / CPR) + (WL_PT / CPR) * u;             
        const int kk = g * WL_GK + kl;
        const int t = klo + kk;
        const bool cached = kk < ncached;
        const bool own = (kk >= ncached) && (kk < cnt);
        int64_t rowi = 0;
        if (cached) rowi = (ps == 0) ? (int64_t)pid[kk] : (((int64_t)pid[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (WL_HALF ? (size_t)hk * 64 : (size_t)(hk >> 1) * 128) + chl * 16;
        const uint32_t dst = (uint32_t)(kl * WL_RB + (wl_swz(kl, chl) << 4));
        if (!own) {
          cp_async_16(slotK + dst, p.kc + goff, cached ? 16 : 0);
          cp_async_16(slotV + dst, p.vc + goff, cached ? 16 : 0);
        }
      }
#if WL_TRACK == 0
      static_assert(WL_PCV == 0, "PCV needs TRACK 1 (wait_group publication)");
      cp_async_mbar_arrive_noinc(MB_FULL(s));                       
#else
      cp_async_commit();                                            
#endif
#endif
      if (g == 0) STAMP(3);                                         
#if WL_PROLOGUE
#if WL_OWN == 2
      if (g == g_lo && nown > 0) mbar_wait(MB_STASH, 0u);           
#else
      if (g == (WL_OWN == 1 ? g_lo : 0) && nown > 0) {
        const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
        if (p.rope) mbar_wait(MB_ANG, 0u);                          
        for (int it = ptid; it < 64; it += WL_PT) {
        const int j = it >> 3, pd8 = (it & 7) * 8;
        const int t = seq + j;
        if ((j < L) && (t >= klo) && (t < khi)) {
          const uint16_t* row = p.qkv + ((size_t)b * L + j) * p.qkv_stride;
          const uint4 kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + hk) * 64 + pd8);
          const uint4 vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + hk) * 64 + pd8);
          const int64_t kv_loc = p.cache_loc[(size_t)b * L + j];
          const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)hk * 64 + pd8;
          float x[8];
          bf16x8_to_f32(kraw, x);
          rms8(x, p.eps);
          if (p.rope) rope8_tab(x, s_sin + j * 32 + (pd8 >> 1), s_cos + j * 32 + (pd8 >> 1));
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= rk;
          const uint2 kq = pack_e4m3x8(x);
          *reinterpret_cast<uint2*>(p.kc + goff) = kq;
          *reinterpret_cast<uint2*>(stashK + j * 64 + pd8) = kq;
          bf16x8_to_f32(vraw, x);
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= rv;
          const uint2 vq = pack_e4m3x8(x);
          *reinterpret_cast<uint2*>(p.vc + goff) = vq;
          *reinterpret_cast<uint2*>(stashV + j * 64 + pd8) = vq;
        }
        }
        bar_sync(1, WL_PT);                                         
      }
#endif
      if (g >= g_lo && g <= g_hi) {
        const int k0 = max(ncached, g * WL_GK), k1 = min(cnt, g * WL_GK + WL_GK);
        for (int it = ptid; it < (k1 - k0) * 2 * CPR; it += WL_PT) {
          const int kk = k0 + it / (2 * CPR), piece = it % (2 * CPR), cch = piece % CPR;
          const int kl = kk - g * WL_GK;
          const int j = klo + kk - seq;
          const bool isv = piece >= CPR;
          const uint8_t* src = (isv ? stashV : stashK) + j * 64;
          uint8_t* dstp = ring + s * WL_SLOT + (isv ? WL_GK * WL_RB : 0) + kl * WL_RB + (wl_swz(kl, cch) << 4);
          const int ch_lo = WL_HALF ? 0 : 4 * (hk & 1);
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (cch >= ch_lo && cch < ch_lo + 4) v = *reinterpret_cast<const uint4*>(src + (cch - ch_lo) * 16);
          *reinterpret_cast<uint4*>(dstp) = v;
        }
        fence_proxy_async();                                        
      }
#endif
#if WL_TRACK == 0
      mbar_arrive(MB_FULL(s));                                      
#else
#if !WL_TMA
      if (g >= WL_TDE) { cp_async_wait<WL_TDE>(); pcv_convert((g - WL_TDE) % WL_NST); mbar_arrive(MB_FULL((g - WL_TDE) % WL_NST)); mbar_arrive(MB_FULL((g - WL_TDE) % WL_NST)); }
#endif
#endif
    }
#if WL_TRACK == 1
#if !WL_TMA
    for (int g = max(ng - WL_TDE, 0); g < ng; ++g) {
#if WL_TDT
      cp_async_wait_dyn(ng - 1 - g);                                
#else
      cp_async_wait<0>();
#endif
      pcv_convert(g % WL_NST);
      mbar_arrive(MB_FULL(g % WL_NST)); mbar_arrive(MB_FULL(g % WL_NST));
    }
#endif
#endif
    STAMP(4);                                                       
#if WL_DSM
    if constexpr (!TK) cluster_wait_acq();                           
#endif
#if WL_SMR
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WL_SMR_L));   
#endif
  } else {
#if WL_SMR
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WL_SMRC));
#endif
    const int wq = ctid >> 5, g_row = lane >> 2, t4 = lane & 3;
    const int h = hk & 1;                                           
#if WL_PROLOGUE
    if (p.rope) {
      for (int i = tid; i < 256; i += WL_CT) {                      
        const int j = i >> 5, f = i & 31;
        float sn, cn;
        sincosf((float)(seq + j) * p.inv_freq[f], &sn, &cn);
        s_sin[j * 32 + f] = sn; s_cos[j * 32 + f] = cn;
      }
    }
    mbar_arrive(MB_ANG);
    bar_sync(2 + WL_NCW, WL_CT);
#pragma unroll
    for (int k = 0; k < WL_QK; ++k) {
      const int i = tid + WL_CT * k;
      const int rr = i >> 3, j = rr & 7;
      if (i >= WL_RT * 8) break;
      uint2 packed = make_uint2(0u, 0u);
      if (j < L) {
        float x[8];
        bf16x8_to_f32(qraw[k], x);
        rms8(x, p.eps);
        if (p.rope) rope8_tab(x, s_sin + j * 32 + (d8 >> 1), s_cos + j * 32 + (d8 >> 1));
        packed = pack_e4m3x8(x);
      }
      *reinterpret_cast<uint2*>(q8 + rr * 64 + d8) = packed;
    }
    bar_sync(2 + WL_NCW, WL_CT);
#if WL_OWN == 2
    if (wg == WL_NCW - 1) {
      const int nown = cnt - ncached;
      if (nown > 0) {
        const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
        for (int it = ctid; it < 64; it += 128) {
          const int j = it >> 3, pd8 = (it & 7) * 8;
          const int t = seq + j;
          if ((j < L) && (t >= klo) && (t < khi)) {
            const uint16_t* row = p.qkv + ((size_t)b * L + j) * p.qkv_stride;
            const uint4 kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + hk) * 64 + pd8);
            const uint4 vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + hk) * 64 + pd8);
            const int64_t kv_loc = p.cache_loc[(size_t)b * L + j];
            const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)hk * 64 + pd8;
            float x[8];
            bf16x8_to_f32(kraw, x);
            rms8(x, p.eps);
            if (p.rope) rope8_tab(x, s_sin + j * 32 + (pd8 >> 1), s_cos + j * 32 + (pd8 >> 1));
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= rk;
            const uint2 kq = pack_e4m3x8(x);
            *reinterpret_cast<uint2*>(p.kc + goff) = kq;
            *reinterpret_cast<uint2*>(stashK + j * 64 + pd8) = kq;
            bf16x8_to_f32(vraw, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= rv;
            const uint2 vq = pack_e4m3x8(x);
            *reinterpret_cast<uint2*>(p.vc + goff) = vq;
            *reinterpret_cast<uint2*>(stashV + j * 64 + pd8) = vq;
          }
        }
      }
      mbar_arrive(MB_STASH);                                       
    }
#endif
#endif
    uint32_t acc = 0u;
#if WL_CONSUME == 0
#pragma unroll 1
    for (int g = wg; g < ng; g += WL_NCW) {
      const int s = g % WL_NST;
      mbar_wait(MB_FULL(s), (uint32_t)((g / WL_NST) & 1));
      if (g == 0) STAMP(5);
      const uint8_t* slot = ring + s * WL_SLOT;
#pragma unroll
      for (int u = 0; u < WL_SLOT / 16 / 128; ++u) {               
        const int piece = ctid + 128 * u;
        constexpr int CPR2 = WL_RB / 16;
        const int kl = (piece / CPR2) & 63, ch = piece % CPR2;
        const uint4 v = *reinterpret_cast<const uint4*>(slot + (piece >= WL_GK * CPR2 ? WL_GK * WL_RB : 0) + kl * WL_RB + (wl_swz(kl, ch) << 4));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
      mbar_arrive(MB_EMPTY(s));
    }
    STAMP(6);
    if (acc == 0x9E3779B9u) p.out[tid] = (uint16_t)acc;
#else
    const float scale2 = p.scale_base * kscale;
    uint32_t qa[2][4];
    float S[32], O[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { S[i] = 0.f; O[i] = 0.f; }
    uint32_t pa[2][4];                                              
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, a0 = 1.f, a1 = 1.f;
    bool pending = false;
    const int j_tok = g_row;
    const int vis_hi = seq + j_tok;
    const int vis_lo = window ? vis_hi - window + 1 : 0;
    const int in_lo = window ? max(seq + L - window, 0) : 0;
    uint8_t* mytile = sV16 + wg * (WL_GK * 128);
    const uint32_t vbase = smem_u32(mytile);
    const int cv_kk = ctid & 63;
#pragma unroll 1
    for (int g = wg; g < ng; g += WL_NCW) {
      const int s = g % WL_NST;
      PH_BEGIN();
      mbar_wait(MB_FULL(s), (uint32_t)((g / WL_NST) & 1));
      PH_MARK(1);
      if (g == 0) STAMP(5);                                         
#if !(WL_ABL & 64)
      fence_proxy_async();
#endif
      const int t0 = klo + g * WL_GK;
      const uint32_t slotK = smem_u32(ring + s * WL_SLOT) + (WL_HALF ? 0 : h * 64);
      const uint8_t* slotV = ring + s * WL_SLOT + WL_GK * WL_RB;
#if WL_QRELOAD && !(WL_ABL & 2)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint8_t* qrow = q8 + (wq * 16 + g_row) * 64 + ks * 32 + t4 * 4;
        qa[ks][0] = *reinterpret_cast<const volatile uint32_t*>(qrow);
        qa[ks][1] = *reinterpret_cast<const volatile uint32_t*>(qrow + 8 * 64);
        qa[ks][2] = *reinterpret_cast<const volatile uint32_t*>(qrow + 16);
        qa[ks][3] = *reinterpret_cast<const volatile uint32_t*>(qrow + 8 * 64 + 16);
      }
#else
      if (g == wg) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const uint8_t* qrow = q8 + (wq * 16 + g_row) * 64 + ks * 32 + t4 * 4;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(qrow);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(qrow + 8 * 64);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(qrow + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(qrow + 8 * 64 + 16);
        }
      }
#endif
#if WL_ABL & 4
#pragma unroll
      for (int i = 0; i < 32; ++i) S[i] = (float)(qa[(i >> 2) & 1][i & 3] & 0xffu) * 0.01f + (float)(g & 7);
      (void)slotK;
#else
      wgmma_fence();
      wgmma_e4m3_rs_n64(S, qa[0], desc_k(slotK), 0u);
      wgmma_e4m3_rs_n64(S, qa[1], desc_k(slotK + 32u), 1u);
      wgmma_commit();
#endif
      PH_MARK(2);
#if WL_PCV
      (void)slotV; (void)cv_kk;
      PH_MARK(4);
      PH_MARK(5);
      wgmma_wait<0>();
#else
#if !(WL_ABL & 1)
      static_assert(WL_HALF == 1 && WL_PCV == 0, "e4m3 PV: the consumer-side V^T tile on half rows");
      (void)cv_kk; (void)mytile;
      {
        const int l8 = lane & 7, m4 = lane >> 3;
        const int key = wq * 16 + 8 * (m4 & 1) + l8;                   
        const uint32_t sv = smem_u32(slotV);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c = 2 * u + (m4 >> 1);                               
          const uint32_t srow = sv + (uint32_t)(key * WL_RB + (wl_swz(key, c) << 4));
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(srow) : "memory");
          uint32_t e0, o0, e1, o1;
          asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(e0) : "r"(r0), "r"(r1));
          asm("prmt.b32 %0, %1, %2, 0x7531;\n" : "=r"(o0) : "r"(r0), "r"(r1));
          asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(e1) : "r"(r2), "r"(r3));
          asm("prmt.b32 %0, %1, %2, 0x7531;\n" : "=r"(o1) : "r"(r2), "r"(r3));
          const int d = 16 * (2 * u + (m4 >> 1)) + 2 * l8 + (m4 & 1);    
          const uint32_t drow = vbase + (uint32_t)(d * 64 + ((wq ^ (l8 & 3)) << 4));   
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(drow), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      }
#if !(WL_ABL & 64)
      fence_proxy_async();
#endif
#endif
      PH_MARK(4);
      bar_sync(2 + wg, 128);                                        
      PH_MARK(5);
      wgmma_wait<0>();
      mbar_arrive(MB_EMPTY(s));                                     
#endif
#pragma unroll
      for (int i = 0; i < 32; ++i) fence_operand(S[i]);
      PH_MARK(6);
#if WL_ABL & 8
      { l0 += S[0]; l1 += S[2]; pending = false; (void)in_lo; (void)vis_lo; (void)vis_hi; }
#else
      {
      const bool interior = (t0 >= in_lo) && (t0 + WL_GK <= min(khi, seq + 1));
      if (!interior) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int key = t0 + 8 * (i >> 2) + 2 * t4 + (i & 1);
          const bool ok = (key < khi) && (key <= vis_hi) && (key >= vis_lo);
          if (!ok) S[i] = -INFINITY;
        }
      }
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < 32; i += 4) {
        mx0 = fmaxf(mx0, fmaxf(S[i], S[i + 1]));
        mx1 = fmaxf(mx1, fmaxf(S[i + 2], S[i + 3]));
      }
#if WL_FASTMAX
      if (__any_sync(0xffffffffu, (mx0 * scale2 > m0 + WL_TAU) || (mx1 * scale2 > m1 + WL_TAU))) {
#endif
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx0 *= scale2; mx1 *= scale2;
      const bool up0 = mx0 > m0 + WL_TAU, up1 = mx1 > m1 + WL_TAU;
      if (__any_sync(0xffffffffu, up0 || up1)) {
        a0 = up0 ? ex2(m0 - mx0) : 1.0f;
        a1 = up1 ? ex2(m1 - mx1) : 1.0f;
        m0 = up0 ? mx0 : m0;
        m1 = up1 ? mx1 : m1;
        l0 *= a0; l1 *= a1;
        pending = true;
      } else {
        pending = false;
      }
#if WL_FASTMAX
      } else {
        pending = false;
      }
#endif
      const float off0 = WL_POFF - m0, off1 = WL_POFF - m1;         
#pragma unroll
      for (int i = 0; i < 32; i += 4) {
        const float p0 = ex2(fmaf(S[i], scale2, off0)), p1 = ex2(fmaf(S[i + 1], scale2, off0));
        const float p2 = ex2(fmaf(S[i + 2], scale2, off1)), p3 = ex2(fmaf(S[i + 3], scale2, off1));
        l0 += p0 + p1; l1 += p2 + p3;
        S[i] = p0; S[i + 1] = p1; S[i + 2] = p2; S[i + 3] = p3;
      }
      }
#endif
#if WL_ABL & 16
      {
        float z[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] = S[j];
#pragma unroll
        for (int i = 0; i < 64; ++i) z[i & 7] = fmaf(z[i & 7], 1.0001f, S[(i * 5) & 31]);
        asm volatile("" :: "f"(z[0]), "f"(z[1]), "f"(z[2]), "f"(z[3]), "f"(z[4]), "f"(z[5]), "f"(z[6]), "f"(z[7]));
      }
#endif
#if WL_ABL & 32
      {
        const uint8_t* kslot = ring + s * WL_SLOT;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          uint32_t v0, v1, v2, v3;
          asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(smem_u32(kslot + ((ctid + 128 * u) & 511) * 16)));
          acc ^= v0 ^ v1 ^ v2 ^ v3;
        }
      }
#endif
#if WL_ABL & 128
      {
        float z[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] = S[j];
#pragma unroll
        for (int i = 0; i < 32; ++i) z[i & 7] = ex2(z[i & 7] * 0.999f);
        asm volatile("" :: "f"(z[0]), "f"(z[1]), "f"(z[2]), "f"(z[3]), "f"(z[4]), "f"(z[5]), "f"(z[6]), "f"(z[7]));
      }
#endif
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int bq = 16 * kk + 8 * (i >> 1) + 2 * (i & 1);        
          pa[kk][i] = pack_e4m3x2(S[bq], S[bq + 1]) | (pack_e4m3x2(S[bq + 4], S[bq + 5]) << 16);
        }
      }
      PH_MARK(0);
#pragma unroll
      for (int i = 0; i < 32; ++i) fence_operand(O[i]);
      if (pending) {
#pragma unroll
        for (int n = 0; n < 8; ++n) { O[4 * n] *= a0; O[4 * n + 1] *= a0; O[4 * n + 2] *= a1; O[4 * n + 3] *= a1; }
      }
#if WL_ABL & 4
#pragma unroll
      for (int i = 0; i < 32; ++i) O[i] += (float)(pa[i >> 3][i & 3] & 0xffffu) * 1e-6f;
      (void)vbase;
#else
      wgmma_fence();
      wgmma_e4m3_rs_n64(O, pa[0], desc_sw64(vbase), 1u);                
      wgmma_e4m3_rs_n64(O, pa[1], desc_sw64(vbase + 32u), 1u);          
      wgmma_commit();
      wgmma_wait<0>();
#endif
#pragma unroll
      for (int i = 0; i < 32; ++i) fence_operand(O[i]);
      PH_MARK(3);
#if WL_PCV
      mbar_arrive(MB_EMPTY(s));                                     
#else
      bar_sync(2 + wg, 128);                                        
#endif
      PH_MARK(7);
    }
    STAMP(6);                                                       
#if WL_STAMP == 2 && WL_TKS
    if (tid == 0) census[15] = (long long)gtimer();
#endif
#if WL_TKE
    if constexpr (TK) {                                            
      if (tid == 0) {
        const unsigned old = atomicInc(p.tk + 2u * (unsigned)(b * p.Hkv + hk), (unsigned)(CS - 1));
        s_last = (old == (unsigned)(CS - 1)) ? 1 : 0;
      }
    }
#endif
#if WL_CMB
    static_assert(WL_NCW == 3, "CMB: three consumer warpgroups");
    const int wl = ng > 0 ? (ng - 1) % 3 : 0;
    const int wm = ng > 1 ? (ng - 2) % 3 : (wl + 1) % 3;
    const int wf = 3 - wl - wm;
    auto xw_write = [&](float* xw) {
      xw[0 * 128 + ctid] = m0; xw[1 * 128 + ctid] = l0; xw[2 * 128 + ctid] = m1; xw[3 * 128 + ctid] = l1;
#pragma unroll
      for (int i = 0; i < 32; ++i) xw[(4 + i) * 128 + ctid] = O[i];
    };
    auto xw_fold = [&](const float* xw) {
      const float m0b = xw[0 * 128 + ctid], l0b = xw[1 * 128 + ctid], m1b = xw[2 * 128 + ctid], l1b = xw[3 * 128 + ctid];
      const float M0 = fmaxf(m0, m0b), M1 = fmaxf(m1, m1b);
      const float f0 = ex2(m0 - M0), f0b = ex2(m0b - M0), f1 = ex2(m1 - M1), f1b = ex2(m1b - M1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        O[4 * n] = O[4 * n] * f0 + xw[(4 + 4 * n) * 128 + ctid] * f0b;
        O[4 * n + 1] = O[4 * n + 1] * f0 + xw[(5 + 4 * n) * 128 + ctid] * f0b;
        O[4 * n + 2] = O[4 * n + 2] * f1 + xw[(6 + 4 * n) * 128 + ctid] * f1b;
        O[4 * n + 3] = O[4 * n + 3] * f1 + xw[(7 + 4 * n) * 128 + ctid] * f1b;
      }
      l0 = l0 * f0 + l0b * f0b; l1 = l1 * f1 + l1b * f1b;
      m0 = M0; m1 = M1;
    };
    if (wg == wf) xw_write(xchg);
    if (wg != wl) bar_sync(6, 256);                                 
    if (wg == wm) { xw_fold(xchg); xw_write(xchg + 36 * 128); }
    bar_sync(2 + WL_NCW, WL_CT);                                    
#if WL_DSM
    if constexpr (!TK) cluster_wait_acq();                           
#endif
    if (wg == wl) {
      xw_fold(xchg + 36 * 128);
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#if WL_MERGE
      const int row0 = wq * 16 + g_row, row1 = row0 + 8;
#if WL_DSM
      if constexpr (!TK) {
        const int d0 = row0 / RPC, d1 = row1 / RPC;
        float* stage = reinterpret_cast<float*>(ring);                 
        float* s0 = (d0 == r ? xrec + (size_t)(r * RPC) * WL_XS : stage + (size_t)(d0 * RPC) * WL_XS) + (size_t)(row0 % RPC) * WL_XS;
        float* s1 = (d1 == r ? xrec + (size_t)(r * RPC) * WL_XS : stage + (size_t)(d1 * RPC) * WL_XS) + (size_t)(row1 % RPC) * WL_XS;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          *reinterpret_cast<float2*>(s0 + 8 * n + 2 * t4) = make_float2(O[4 * n], O[4 * n + 1]);
          *reinterpret_cast<float2*>(s1 + 8 * n + 2 * t4) = make_float2(O[4 * n + 2], O[4 * n + 3]);
        }
        if (t4 == 0) { *reinterpret_cast<float2*>(s0 + 64) = make_float2(m0, l0); *reinterpret_cast<float2*>(s1 + 64) = make_float2(m1, l1); }
        fence_proxy_async();                                            
        bar_sync(2 + wg, 128);                                          
        if (ctid < CS && ctid != r) {                                   
          const int d = ctid;
          const uint32_t rows_d = (uint32_t)(RAGGED ? min(RPC, WL_RT - RPC * d) : RPC);
          bulk_s2c(mapa_u32(smem_u32(xrec + (size_t)(r * RPC) * WL_XS), d), smem_u32(stage + (size_t)(d * RPC) * WL_XS),
                   rows_d * (uint32_t)(WL_XS * 4), mapa_u32(MB_INBOX, d));
        }
      } else {
#endif
      float* rec = p.ws + ((size_t)((b * p.Hkv + hk) * CS + r)) * (WL_RT * WL_XS);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(rec + row0 * WL_XS + 8 * n + 2 * t4) = make_float2(O[4 * n], O[4 * n + 1]);
        *reinterpret_cast<float2*>(rec + row1 * WL_XS + 8 * n + 2 * t4) = make_float2(O[4 * n + 2], O[4 * n + 3]);
      }
      if (t4 == 0) {
        *reinterpret_cast<float2*>(rec + row0 * WL_XS + 64) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(rec + row1 * WL_XS + 64) = make_float2(m1, l1);
      }
#if WL_DSM
      }
#endif
#else
      if (m0 == 12345.f) p.out[tid] = (uint16_t)__float_as_uint(O[tid & 31] + l0 + l1 + m1);   
#endif
    }
#else
    if (wg >= 1) {
      float* xw = xchg + (wg - 1) * (36 * 128);
      xw[0 * 128 + ctid] = m0; xw[1 * 128 + ctid] = l0; xw[2 * 128 + ctid] = m1; xw[3 * 128 + ctid] = l1;
#pragma unroll
      for (int i = 0; i < 32; ++i) xw[(4 + i) * 128 + ctid] = O[i];
    }
    bar_sync(2 + WL_NCW, WL_CT);
    if (wg == 0) {
#pragma unroll
      for (int q = 1; q < WL_NCW; ++q) {
        const float* xw = xchg + (q - 1) * (36 * 128);
        const float m0b = xw[0 * 128 + ctid], l0b = xw[1 * 128 + ctid], m1b = xw[2 * 128 + ctid], l1b = xw[3 * 128 + ctid];
        const float M0 = fmaxf(m0, m0b), M1 = fmaxf(m1, m1b);
        const float f0 = ex2(m0 - M0), f0b = ex2(m0b - M0), f1 = ex2(m1 - M1), f1b = ex2(m1b - M1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          O[4 * n] = O[4 * n] * f0 + xw[(4 + 4 * n) * 128 + ctid] * f0b;
          O[4 * n + 1] = O[4 * n + 1] * f0 + xw[(5 + 4 * n) * 128 + ctid] * f0b;
          O[4 * n + 2] = O[4 * n + 2] * f1 + xw[(6 + 4 * n) * 128 + ctid] * f1b;
          O[4 * n + 3] = O[4 * n + 3] * f1 + xw[(7 + 4 * n) * 128 + ctid] * f1b;
        }
        l0 = l0 * f0 + l0b * f0b; l1 = l1 * f1 + l1b * f1b;
        m0 = M0; m1 = M1;
      }
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#if WL_MERGE
      const int row0 = wq * 16 + g_row, row1 = row0 + 8;
      float* rec = p.ws + ((size_t)((b * p.Hkv + hk) * CS + r)) * (WL_RT * WL_XS);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(rec + row0 * WL_XS + 8 * n + 2 * t4) = make_float2(O[4 * n], O[4 * n + 1]);
        *reinterpret_cast<float2*>(rec + row1 * WL_XS + 8 * n + 2 * t4) = make_float2(O[4 * n + 2], O[4 * n + 3]);
      }
      if (t4 == 0) {
        *reinterpret_cast<float2*>(rec + row0 * WL_XS + 64) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(rec + row1 * WL_XS + 64) = make_float2(m1, l1);
      }
#else
      if (m0 == 12345.f) p.out[tid] = (uint16_t)__float_as_uint(O[tid & 31] + l0 + l1 + m1);   
#endif
    }
#endif
#endif
#if WL_MERGE && WL_CONSUME == 0
    if (wg == 0) {
      float* rec = p.ws + ((size_t)((b * p.Hkv + hk) * CS + r)) * (WL_RT * WL_XS);
      const float fa = (float)(acc & 0xFFu) * 1e-3f;
#pragma unroll 2
      for (int it = ctid; it < WL_RT * 16; it += 128) {
        const int row = it >> 4, c = it & 15;
        *reinterpret_cast<float4*>(rec + row * WL_XS + c * 4) = make_float4(fa, fa + 1.f, fa + 2.f, fa + 3.f);
        if (c == 0) *reinterpret_cast<float2*>(rec + row * WL_XS + 64) = make_float2(fa * (float)r, 1.0f + fa);
      }
    }
#endif
    (void)acc;
#if WL_SMR
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WL_SMR_L));   
#endif
  }
#if WL_MERGE
  STAMP(7);                                                         
#if WL_PDLM == 1
#else
#if WL_PDLM == 2
  if (p.pdl) {                                                      
#if WL_STAMP == 2
    if (tid == 0) { census[2] = (long long)gtimer(); for (int i = 0; i < 8; ++i) census[3 + i] = ph[i]; census[11] = ng; }
#endif
    return;
  }
#endif
  if constexpr (TK) {
    __syncthreads();
#if WL_STAMP == 2 && WL_TKS
    if (tid == 0) census[12] = (long long)gtimer();
#endif
#if WL_TKE
    if (!s_last) {                                                  
      if (tid == 0) { __threadfence(); atomicAdd(p.tk + 2u * (unsigned)(b * p.Hkv + hk) + 1u, 1u); }
#if WL_STAMP == 2 && WL_TKS
      if (tid == 0) census[13] = (long long)gtimer();
#endif
#if WL_STAMP == 2
      if (tid == 0) { census[2] = (long long)gtimer(); for (int i = 0; i < 8; ++i) census[3 + i] = ph[i]; census[11] = ng; }
#endif
      return;
    }
    if (tid == 0) {                                                 
      unsigned* done = p.tk + 2u * (unsigned)(b * p.Hkv + hk) + 1u;
      while (ld_acquire_gpu(done) < (unsigned)(CS - 1)) { }
      *done = 0u;                                                   
    }
    __syncthreads();
#if WL_STAMP == 2 && WL_TKS
    if (tid == 0) census[13] = (long long)gtimer();
#endif
#else
    if (tid == 0) {
#if WL_TKF
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");             
#else
      __threadfence();
#endif
      unsigned* tk = p.tk + (size_t)(b * p.Hkv + hk);
      const unsigned old = atomicInc(tk, (unsigned)(CS - 1));
      s_last = (old == (unsigned)(CS - 1)) ? 1 : 0;
#if WL_TKF
      if (s_last) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");   
#endif
    }
    __syncthreads();
#if WL_STAMP == 2 && WL_TKS
    if (tid == 0) census[13] = (long long)gtimer();
#endif
    if (!s_last) {                                                  
#if WL_STAMP == 2
      if (tid == 0) { census[2] = (long long)gtimer(); for (int i = 0; i < 8; ++i) census[3 + i] = ph[i]; census[11] = ng; }
#endif
      return;
    }
#if !WL_TKF
    __threadfence();
#endif
#endif
  } else {
    __syncthreads();                                                
    mbar_wait(MB_INBOX, 0u);                                        
  }
  STAMP(8);                                                         
#if WL_MRG8
  {
#if WL_DSM
    const float* mbase = TK ? p.ws + ((size_t)((b * p.Hkv + hk) * CS)) * (WL_RT * WL_XS) + (size_t)(ROW0 * r) * WL_XS : xrec;
    constexpr size_t QSTRIDE = TK ? (size_t)WL_RT * WL_XS : (size_t)RPC * WL_XS;   
#else
    const float* mbase = p.ws + ((size_t)((b * p.Hkv + hk) * CS)) * (WL_RT * WL_XS) + (size_t)(ROW0 * r) * WL_XS;
    constexpr size_t QSTRIDE = (size_t)WL_RT * WL_XS;               
#endif
    const int it = tid < ITEMS ? tid : 0;
    const int slot = it >> 3, c = it & 7;
    const float* rowp = mbase + (size_t)slot * WL_XS;
    float mk[CS], lk[CS];
    float4 oa[CS], ob[CS];
#pragma unroll
    for (int q = 0; q < CS; ++q) {                                   
      const float* srcp = rowp + (size_t)q * QSTRIDE;
#if WL_DSM
      if constexpr (!TK) {
        float2 ml = make_float2(0.f, 0.f);
        if (c == 0 || !WL_MLB) ml = *reinterpret_cast<const float2*>(srcp + 64);
        mk[q] = ml.x; lk[q] = ml.y;
        oa[q] = *reinterpret_cast<const float4*>(srcp + (WL_MRG8 == 2 ? c * 4 : c * 8));
        ob[q] = *reinterpret_cast<const float4*>(srcp + (WL_MRG8 == 2 ? 32 + c * 4 : c * 8 + 4));
      } else {
#endif
#if WL_MLB
      float2 ml = make_float2(0.f, 0.f);
      if (c == 0) ml = __ldcg(reinterpret_cast<const float2*>(srcp + 64));
#else
      const float2 ml = __ldcg(reinterpret_cast<const float2*>(srcp + 64));
#endif
      mk[q] = ml.x; lk[q] = ml.y;
      oa[q] = __ldcg(reinterpret_cast<const float4*>(srcp + (WL_MRG8 == 2 ? c * 4 : c * 8)));
      ob[q] = __ldcg(reinterpret_cast<const float4*>(srcp + (WL_MRG8 == 2 ? 32 + c * 4 : c * 8 + 4)));
#if WL_DSM
      }
#endif
    }
#if WL_MLB
#pragma unroll
    for (int q = 0; q < CS; ++q) {                                   
      mk[q] = __shfl_sync(0xffffffffu, mk[q], lane & 24, 32);
      lk[q] = __shfl_sync(0xffffffffu, lk[q], lane & 24, 32);
    }
#endif
    float M = mk[0];
#pragma unroll
    for (int q = 1; q < CS; ++q) M = fmaxf(M, mk[q]);
    { fence_operand(M); STAMP(9);
#if WL_STAMP == 2 && WL_TKS
      if (tid == 0) census[14] = (long long)gtimer();
#endif
    }                                                               
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float l = 0.f;
#pragma unroll
    for (int q = 0; q < CS; ++q) {
      const float f = ex2(mk[q] - M);
      acc[0] += oa[q].x * f; acc[1] += oa[q].y * f; acc[2] += oa[q].z * f; acc[3] += oa[q].w * f;
      acc[4] += ob[q].x * f; acc[5] += ob[q].y * f; acc[6] += ob[q].z * f; acc[7] += ob[q].w * f;
      l += lk[q] * f;
    }
    const int row = ROW0 * r + slot;
    const int qh = row >> 3, j = row & 7;
    const size_t tok = (size_t)b * L + j;
    const float inv = __fdividef(vscale, l);
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = acc[i] * inv; ss += v[i] * v[i]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
    if (tid < ITEMS && j < L && (!RAGGED || row < WL_RT)) {
      float gt[8];
      bf16x8_to_f32(graw, gt);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
      uint4 ov;
      ov.x = f32x2_to_bf16x2(v[0], v[1]); ov.y = f32x2_to_bf16x2(v[2], v[3]);
      ov.z = f32x2_to_bf16x2(v[4], v[5]); ov.w = f32x2_to_bf16x2(v[6], v[7]);
#if WL_MRG8 == 2
      uint16_t* op = p.out + tok * (size_t)(p.Hq * 64) + (size_t)(hk * 8 + qh) * 64;
      *reinterpret_cast<uint2*>(op + c * 4) = make_uint2(ov.x, ov.y);
      *reinterpret_cast<uint2*>(op + 32 + c * 4) = make_uint2(ov.z, ov.w);
#else
      *reinterpret_cast<uint4*>(p.out + tok * (size_t)(p.Hq * 64) + (size_t)(hk * 8 + qh) * 64 + c * 8) = ov;
#endif
    }
  }
#else
  {
    const float* mbase = p.ws + ((size_t)((b * p.Hkv + hk) * CS)) * (WL_RT * WL_XS) + (size_t)(ROW0 * r) * WL_XS;
    constexpr size_t QSTRIDE = (size_t)WL_RT * WL_XS;               
    float mk[NIT][CS];
    float4 ok[NIT][CS];
    float lk[NIT][CS];
#pragma unroll
    for (int k = 0; k < NIT; ++k) {                                 
      const int it0 = tid + WL_NT * k;
      const int it = it0 < ITEMS ? it0 : 0;
      const int slot = it >> 4, c = it & 15;
      const float* base = mbase + (size_t)slot * WL_XS;
#pragma unroll
      for (int q = 0; q < CS; ++q) {
        const float* src = base + (size_t)q * QSTRIDE;
#if WL_MLB
        float2 ml = make_float2(0.f, 0.f);
        if (c == 0) ml = __ldcg(reinterpret_cast<const float2*>(src + 64));
#else
        const float2 ml = __ldcg(reinterpret_cast<const float2*>(src + 64));
#endif
        mk[k][q] = ml.x; lk[k][q] = ml.y;
        ok[k][q] = __ldcg(reinterpret_cast<const float4*>(src + c * 4));
      }
    }
#pragma unroll
    for (int k = 0; k < NIT; ++k) {
      const int it0 = tid + WL_NT * k;
      const int it = it0 < ITEMS ? it0 : 0;
      const int slot = it >> 4, c = it & 15;
      const int row = ROW0 * r + slot;
#if WL_MLB
#pragma unroll
      for (int q = 0; q < CS; ++q) {                                 
        mk[k][q] = __shfl_sync(0xffffffffu, mk[k][q], lane & 16, 32);
        lk[k][q] = __shfl_sync(0xffffffffu, lk[k][q], lane & 16, 32);
      }
#endif
      float M = mk[k][0];
#pragma unroll
      for (int q = 1; q < CS; ++q) M = fmaxf(M, mk[k][q]);
      if (k == 0) { fence_operand(M); STAMP(9);
#if WL_STAMP == 2 && WL_TKS
        if (tid == 0) census[14] = (long long)gtimer();
#endif
      }                     
      float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
      float l = 0.f;
#pragma unroll
      for (int q = 0; q < CS; ++q) {
        const float f = ex2(mk[k][q] - M);
        acc4.x += ok[k][q].x * f; acc4.y += ok[k][q].y * f; acc4.z += ok[k][q].z * f; acc4.w += ok[k][q].w * f;
        l += lk[k][q] * f;
      }
      const int qh = row >> 3, j = row & 7;
      const size_t tok = (size_t)b * L + j;
      const float inv = __fdividef(vscale, l);
      float v[4] = {acc4.x * inv, acc4.y * inv, acc4.z * inv, acc4.w * inv};
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
      if (it0 < ITEMS && j < L && (!RAGGED || row < WL_RT)) {
        float gt[4] = {__uint_as_float(graw[k].x << 16), __uint_as_float(graw[k].x & 0xffff0000u),
                       __uint_as_float(graw[k].y << 16), __uint_as_float(graw[k].y & 0xffff0000u)};
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
        uint2 ov;
        ov.x = f32x2_to_bf16x2(v[0], v[1]);
        ov.y = f32x2_to_bf16x2(v[2], v[3]);
        *reinterpret_cast<uint2*>(p.out + tok * (size_t)(p.Hq * 64) + (size_t)(hk * 8 + qh) * 64 + c * 4) = ov;
      }
    }
  }
#endif
  STAMP(10);                                                        
#endif  
#endif
#if WL_STAMP == 2
  if (tid == 0) { census[2] = (long long)gtimer(); for (int i = 0; i < 8; ++i) census[3 + i] = ph[i]; census[11] = ng; }
#endif
}
#if WL_PDLM
template <int CS>
__global__ void __launch_bounds__(128) wl8m_kernel(const WParams p) {
  const int bid = blockIdx.x;
  const int rblk = bid & 7, hk = (bid >> 3) % p.Hkv, b = (bid >> 3) / p.Hkv;
  const int tid = threadIdx.x;
  const int row = rblk * 8 + (tid >> 4), c = tid & 15;
  const int qh = row >> 3, j = row & 7;
  const int L = p.L;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");             
  const float vscale = *p.v_scale;
  uint2 graw = make_uint2(0u, 0u);
  if (j < L)
    graw = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + hk * 8 + qh) * 64 + c * 4);
  const float* base = p.ws + ((size_t)((b * p.Hkv + hk) * CS)) * (WL_RT * WL_XS) + (size_t)row * WL_XS;
  constexpr size_t QSTRIDE = (size_t)WL_RT * WL_XS;
  float mk[CS], lk[CS];
  float4 ok[CS];
#pragma unroll
  for (int q = 0; q < CS; ++q) {
    const float* src = base + (size_t)q * QSTRIDE;
    const float2 ml = __ldcg(reinterpret_cast<const float2*>(src + 64));
    mk[q] = ml.x; lk[q] = ml.y;
    ok[q] = __ldcg(reinterpret_cast<const float4*>(src + c * 4));
  }
  float M = mk[0];
#pragma unroll
  for (int q = 1; q < CS; ++q) M = fmaxf(M, mk[q]);
  float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
#pragma unroll
  for (int q = 0; q < CS; ++q) {
    const float f = ex2(mk[q] - M);
    acc4.x += ok[q].x * f; acc4.y += ok[q].y * f; acc4.z += ok[q].z * f; acc4.w += ok[q].w * f;
    l += lk[q] * f;
  }
  const float inv = __fdividef(vscale, l);
  float v[4] = {acc4.x * inv, acc4.y * inv, acc4.z * inv, acc4.w * inv};
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
  if (j < L) {
    float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                   __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
    uint2 ov;
    ov.x = f32x2_to_bf16x2(v[0], v[1]);
    ov.y = f32x2_to_bf16x2(v[2], v[3]);
    const size_t tok = (size_t)b * L + j;
    *reinterpret_cast<uint2*>(p.out + tok * (size_t)(p.Hq * 64) + (size_t)(hk * 8 + qh) * 64 + c * 4) = ov;
  }
}
template <int CS>
void wl8m_launch_t(const WParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(p.B * p.Hkv * 8), 1u, 1u);
  cfg.blockDim = dim3(128u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, wl8m_kernel<CS>, p);
  TORCH_CHECK(e == cudaSuccess, "wl8m_kernel launch failed: ", cudaGetErrorString(e));
}
#endif
template <int CS, bool TK>
void wl8r_attrs_t() {
  const size_t smem = (size_t)wl_smem_bytes<CS, TK>();
  TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS, TK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
              "cudaFuncSetAttribute (wl8r, smem) failed");
  if (!TK)
    TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS, TK>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
                "cudaFuncSetAttribute (wl8r, non-portable) failed");
  TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS, TK>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess,
              "cudaFuncSetAttribute (wl8r, carveout) failed");
#if WL_SMR
  cudaFuncAttributes fa;
  TORCH_CHECK(cudaFuncGetAttributes(&fa, wl8r_kernel<CS, TK>) == cudaSuccess, "attrs");
  TORCH_CHECK(fa.numRegs == WL_SMR_L, "setmaxnreg: launch register count ", fa.numRegs, " != ", WL_SMR_L);
#endif
}
template <int CS, bool TK>
void wl8r_launch_t(const WParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(p.B * CS), (unsigned)(WL_H1 ? 1 : p.Hkv), 1u);
  cfg.blockDim = dim3(WL_NT, 1u, 1u);
  cfg.dynamicSmemBytes = (size_t)wl_smem_bytes<CS, TK>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)CS; attr[0].val.clusterDim.y = 1u; attr[0].val.clusterDim.z = 1u;
  cfg.attrs = attr; cfg.numAttrs = (TK || WL_PDLM == 1 || p.pdl) ? 0 : 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, wl8r_kernel<CS, TK>, p);
  TORCH_CHECK(e == cudaSuccess, "wl8r_kernel launch failed: ", cudaGetErrorString(e));
#if WL_PDLM
  if (WL_PDLM == 1 || p.pdl) wl8m_launch_t<CS>(p, stream);
#endif
}
}  
void wl8_init_attrs() {
  wl8r_attrs_t<2, false>(); wl8r_attrs_t<3, false>();                
}
void wl8_launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor table,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
                int64_t cs, int64_t ticket, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
                double scale_base, double eps) {
  WParams p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc.data_ptr<int64_t>());
  p.table = table.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.ws = ws.data_ptr<float>();
  p.tk = reinterpret_cast<unsigned*>(tickets.data_ptr<int>());
  p.pdl = (ticket == 2) ? 1 : 0;
  p.B = (int)seq_lens.size(0);
  p.L = (int)L;
  p.Hq = (int)Hq; p.Hkv = (int)Hkv;
  p.qkv_stride = (int)qkv.stride(0);
  p.table_stride = (int)table.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  p.page_shift = (int)page_shift;
  p.window = (int)window;
  p.rope = (int)rope;
  p.scale_base = (float)scale_base;
  p.eps = (float)eps;
  TORCH_CHECK(L >= 1 && L <= 8, "q_len out of range");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(WL_PDLM == 2 || ticket != 2, "the runtime PDL merge needs PDLM 2");
  TORCH_CHECK(ticket != 1, "the ticket geometry is not compiled: B16 runs the cs-3 cluster reduce");
  if (cs == 2) wl8r_launch_t<2, false>(p, stream);
  else if (cs == 3) wl8r_launch_t<3, false>(p, stream);
  else TORCH_CHECK(false, "cluster size 2 or 3");
}
std::vector<int64_t> wl8_attrs(int64_t cs, int64_t ticket) {
  cudaFuncAttributes a;
  int nb = 0;
  TORCH_CHECK(!ticket, "the ticket geometry is not compiled");
  int smem = (int)(cs == 2 ? wl_smem_bytes<2>() : wl_smem_bytes<3>());
#define WL_ATTRS(N, T) { TORCH_CHECK(cudaFuncGetAttributes(&a, wl8r_kernel<N, T>) == cudaSuccess, "attrs"); \
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, wl8r_kernel<N, T>, WL_NT, smem); }
  if (cs == 2) { WL_ATTRS(2, false) }
  else { TORCH_CHECK(cs == 3, "cluster geometry: cs 2 or 3"); WL_ATTRS(3, false) }
#undef WL_ATTRS
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)a.maxThreadsPerBlock,
          (int64_t)smem, (int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wl8_launch", &wl8_launch);
  m.def("wl8_init_attrs", &wl8_init_attrs);
  m.def("wl8_attrs", &wl8_attrs);
}
"""
def _build_wl8():
    _t0 = time.time()
    ext = load_inline(
        name="okc_c4w_wl8_c73_r16_tab", cpp_sources="", cuda_sources=WL8_CUDA_SRC,
        functions=None, with_cuda=True, verbose=True, build_directory=tempfile.mkdtemp(prefix="okc_c4w_"),
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode", "arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", "-DNDEBUG", "-Xptxas", "-v"],
    )
    return ext
_build_async('wl8', _build_wl8)
WL8_ON = True
WL8_QLEN_MIN = 8
WL8_BATCHES = [(16, 33)]
def _wl8_route(cfg) -> bool:
    return any(lo <= cfg["batch"] <= hi for lo, hi in WL8_BATCHES)
WL_WR = {2: 1088, 3: 704, 4: 576, 8: 320, 16: 192}
WL_RT, WL_XS = 64, 72
_WL8_TICKETS = {}
def _wl8_tickets(device) -> torch.Tensor:
    key = str(device)
    if key not in _WL8_TICKETS:
        _WL8_TICKETS[key] = torch.zeros(4096, dtype=torch.int32, device=device)
    return _WL8_TICKETS[key]
def _wl8_mode(cfg):
    units = cfg["batch"] * cfg["num_kv_heads"]
    pdl = 2 if WL8_CFG["PDLM"] else 0            
    if WL8_CFG["OCC"] == 2:                      
        if units <= 6:
            return 16, pdl
        if units <= 32:
            return 8, pdl
        if units <= 66:
            return 4, pdl
        return None
    if WL8_CFG["PDLM"] == 1:
        if units <= 6:
            return 16, 2
        if units <= 14:
            return 8, 2
        if units <= 32:
            return 4, 2
        if units <= 66:
            return 2, 2
        return None
    if units <= 6:
        return 16, 0
    if units <= 14:
        return 8, 0
    if units <= 30:
        return 4, 0
    if units <= 32:
        return 3, 0                       
    if units <= 66:
        return 2, 1 if WL8_CFG["TKB32"] else 0
    return None


def _wl8_ok(cfg) -> bool:
    length = cfg["q_len"]
    mode = _wl8_mode(cfg)
    if mode is None:
        return False
    if tuple(mode) not in ((3, 0), (2, 0)):                      
        return False
    cs = mode[0]
    return (2 <= length <= 8 and cfg["window"] > 0 and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["page_size"] >= 1
            and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0
            and -(-(cfg["window"] + length - 1) // cs) <= WL_WR[cs])


def _wl8_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"].view(batch * length, -1)
    device = qkv.device
    cs, tk = _wl8_mode(cfg)
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    ws = torch.empty(batch * hkv * cs * WL_RT * WL_XS + (64 if WL8_CFG["STAMP"] == 1 else 0)
                     + (batch * hkv * cs * 32 if WL8_CFG["STAMP"] == 2 else 0), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _wl8_ext.wl8_launch(
        qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], invf, out, ws, _wl8_tickets(device),
        cs, int(tk), length, hq, hkv, page.bit_length() - 1, window, 1 if theta else 0,
        cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS,
    )
    return out

def _wl8_warm():
    if not torch.cuda.is_available():
        return
    _wl8_ext.wl8_init_attrs()
    device = torch.device("cuda")
    for bsz, seq in ((16, 2047), (31, 300), (16, 64), (33, 3000)):               
        hq, hkv, d, length = 16, 2, 64, 8
        rows = seq + 8
        qkv = torch.randn((bsz, length, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((bsz * rows, 1, hkv, d), device=device).to(FP8)
        table = torch.arange(bsz * rows, dtype=torch.int32, device=device).view(bsz, rows)
        pos = torch.arange(seq, seq + length, dtype=torch.int64, device=device).repeat(bsz)
        cache_loc = (torch.arange(bsz, dtype=torch.int64, device=device).repeat_interleave(length) * rows + pos)
        data = {
            "qkv": qkv, "positions": pos, "cache_loc": cache_loc,
            "cache_seqlens": torch.full((bsz,), seq + length, dtype=torch.int32, device=device),
            "cu_seqlens_q": torch.arange(0, bsz * length + 1, length, dtype=torch.int32, device=device),
            "scheduler_metadata": None,
            "k_cache": kc, "v_cache": vc, "k_scale": torch.tensor(1.0, device=device),
            "v_scale": torch.tensor(1.0, device=device), "page_table": table,
            "seq_lens": torch.full((bsz,), seq, dtype=torch.int32, device=device),
            "config": {"batch": bsz, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                       "page_size": 1, "window": 2048, "rope_theta": 500000.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
        }
        _wl8_forward(data, data["config"])
    torch.cuda.synchronize()
    










ALTB1P_SRC = r"""







#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cooperative_groups.h>

#ifndef ALTB1P_STAMP
#define ALTB1P_STAMP 0
#endif

namespace cg = cooperative_groups;

namespace altb1p {

constexpr int NT = 256;
constexpr int ROWB = 128;                      
constexpr int DBG_PER_CTA = 32;


__device__ __forceinline__ int ldg_pred_s32(const int* ptr, int pred) {
  int v = 0;
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p ld.global.nc.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(ptr), "r"(pred));
  return v;
}

struct Params {
  int L, window, page_shift, cs, table_stride;   
  const int* __restrict__ table;           
  const uint16_t* __restrict__ qkv;
  const int* __restrict__ seq_lens;
  const int64_t* __restrict__ cache_loc;
  uint8_t* __restrict__ kc;
  uint8_t* __restrict__ vc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  const float* __restrict__ inv_freq;
  uint16_t* __restrict__ out;
  int B, G, Hq, Hkv, npairs, qkv_stride, row_bytes, rope, group;
  float scale_base, eps;
  float* __restrict__ rec;    
  float* __restrict__ grec;
  int* __restrict__ cnt;
#if ALTB1P_STAMP
  long long* dbg;             
#endif
};

#if ALTB1P_STAMP
static long long* g_dbg_host = nullptr;
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ long long ctimer() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned smid_u32() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
#define STAMP(idx) do { if (p.dbg != nullptr) { long long* _d = p.dbg + (size_t)blockIdx.x * DBG_PER_CTA; _d[(idx)] = gtimer(); _d[16 + (idx)] = ctimer(); } } while (0)
#define STAMP_SMID() do { if (p.dbg != nullptr) p.dbg[(size_t)blockIdx.x * DBG_PER_CTA + 29] = (long long)smid_u32(); } while (0)
#else
#define STAMP(idx) do {} while (0)
#define STAMP_SMID() do {} while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p)); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cp_async_wait_dyn(int n) {
  switch (n) {
    case 0: cp_async_wait<0>(); break;
    case 1: cp_async_wait<1>(); break;
    case 2: cp_async_wait<2>(); break;
    case 3: cp_async_wait<3>(); break;
    default: cp_async_wait<4>(); break;
  }
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t movm_t(uint32_t a) {   
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(d) : "r"(a), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  unsigned short s = (unsigned short)v; uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo, float hi) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo)); return (uint32_t)d;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void mma_e4m3_r8(float& c0, float& c1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
               : "+f"(c0), "+f"(c1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void mma_e4m3_r8z(float& d0, float& d1, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d2, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ uint32_t prmt_ab(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  return prmt_ab(pack_e4m3x2(a, b), pack_e4m3x2(c, d), 0x5410u);
}
__device__ __forceinline__ uint32_t f16x2_to_e4m3x2(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(d) : "r"(h)); return (uint32_t)d;
}
__device__ __forceinline__ uint32_t sub_f16x2(uint32_t a, uint32_t b) {
  uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void split_e4m3x4(float a, float b, float c, float d, uint32_t& hi, uint32_t& lo) {
  const uint32_t h01 = pack_f16x2(a, b), h23 = pack_f16x2(c, d);
  const uint32_t e01 = f16x2_to_e4m3x2(h01), e23 = f16x2_to_e4m3x2(h23);
  const uint32_t r01 = sub_f16x2(h01, e4m3x2_to_f16x2(e01)), r23 = sub_f16x2(h23, e4m3x2_to_f16x2(e23));
  hi = prmt_ab(e01, e23, 0x5410u);
  lo = prmt_ab(f16x2_to_e4m3x2(r01), f16x2_to_e4m3x2(r23), 0x5410u);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acq() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr, int rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(saddr), "r"(rank)); return d;
}
__device__ __forceinline__ float ld_dsm_f32(uint32_t a) {
  float v; asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ void st_dsm_f32(uint32_t a, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void st_dsm_f32x4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_dsm_f32x4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\nLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void st_async_f32x4(uint32_t a, float4 v, uint32_t mbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_f32x2(uint32_t a, float x, float y, uint32_t mbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"
               :: "r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ unsigned atom_inc_acqrel(unsigned* p, unsigned wrap) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.inc.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(wrap) : "memory");
  return old;
}
__device__ __forceinline__ void mma_e4m3_z(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));
}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __noinline__ void rms_rope8(float* x, int d8, bool rope, int pos, float4 invf, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
  if (rope) {
    const float fpos = (float)pos;
    const float fr[4] = {invf.x, invf.y, invf.z, invf.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float ang = fpos * fr[i];
      float sn, cs;
      sincosf(ang, &sn, &cs);
      const float x0 = x[2 * i], x1 = x[2 * i + 1];
      x[2 * i] = x0 * cs - x1 * sn;
      x[2 * i + 1] = x0 * sn + x1 * cs;
    }
  }
}
__device__ __forceinline__ void rms8(float* x, float eps) {
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  ss += __shfl_xor_sync(mask, ss, 4);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= rstd;
}
__device__ __forceinline__ void rope_angles(int pos, float4 invf, float* sn, float* cn) {
  const float fpos = (float)pos;
  const float fr[4] = {invf.x, invf.y, invf.z, invf.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) sincosf(fpos * fr[i], &sn[i], &cn[i]);
}
__device__ __forceinline__ void rope8(float* x, const float* sn, const float* cn) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x0 = x[2 * i], x1 = x[2 * i + 1];
    x[2 * i] = x0 * cn[i] - x1 * sn[i];
    x[2 * i + 1] = x0 * sn[i] + x1 * cn[i];
  }
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float* x) {
  uint2 r;
  r.x = pack_e4m3x2(x[0], x[1]) | (pack_e4m3x2(x[2], x[3]) << 16);
  r.y = pack_e4m3x2(x[4], x[5]) | (pack_e4m3x2(x[6], x[7]) << 16);
  return r;
}
template <int LMAX> constexpr int wrows() { return LMAX == 1 ? 256 : 288; }
constexpr int XS = 68;            
constexpr int SCR = 72;           
template <int LMAX> constexpr int mrows() { return LMAX == 1 ? 8 : 16; }          
template <int LMAX, int NMT> constexpr int rt_cta() { return NMT * mrows<LMAX>(); } 
template <int LMAX, int NMT> constexpr bool sep_inbox() { return rt_cta<LMAX, NMT>() <= 64; }
template <int LMAX, int NMT> constexpr bool half_rows() { return LMAX == 8 ? NMT <= 4 : NMT == 1; }   
template <int LMAX, int NMT> constexpr int wrows2() { return half_rows<LMAX, NMT>() ? (LMAX == 1 ? 256 : (NMT == 1 ? 288 : 576)) : wrows<LMAX>(); }
template <int LMAX, int NMT> constexpr int inbox_rows() { return rt_cta<LMAX, NMT>() < 16 ? 16 : ((LMAX == 8 && NMT == 1) ? 32 : rt_cta<LMAX, NMT>()); }   
template <int LMAX, int NMT> constexpr int rowb2() { return half_rows<LMAX, NMT>() ? 64 : ROWB; }
template <int LMAX, int NMT>
constexpr int64_t window_smem_bytes() {
  return (int64_t)2 * wrows2<LMAX, NMT>() * rowb2<LMAX, NMT>() + (16 * LMAX) * 64 + 2 * LMAX * 128
         + wrows2<LMAX, NMT>() * 4 + (sep_inbox<LMAX, NMT>() ? inbox_rows<LMAX, NMT>() * XS * 4 : 0);
}
constexpr int WIN_TICKET_BASE = 32768;   
constexpr int GM_SMEM_PAD = 116 * 1024;  
template <int LMAX>
__global__ void __launch_bounds__(256, 2) window_kernel(const Params p) {
  constexpr int OCC = 2, NMT = 1, NTW = 256, GM = 0;   
  constexpr int HUNKS = 54;   
  static_assert(LMAX == 1 || LMAX == 8, "LMAX in {1, 8}");
  static_assert(LMAX == 1 ? (NMT == 2 || NMT == 1) : (NMT == 1 || NMT == 2 || NMT == 4 || NMT == 8), "NMT");
  constexpr int ROWS = 8 * LMAX;                 
  constexpr int RT = 2 * ROWS;                   
  constexpr int LP = ROWS / 8;                   
  constexpr int MR = mrows<LMAX>();              
  constexpr int MSP = (LMAX == 1) ? (NMT == 1 ? 2 : 1) : 8 / NMT; 
  constexpr int RTC = rt_cta<LMAX, NMT>();       
  constexpr int LRTC = (RTC == 8) ? 3 : (RTC == 16) ? 4 : (RTC == 32) ? 5 : (RTC == 64) ? 6 : 7;
  constexpr int NWARP = NTW / 32;                
  static_assert(!GM || (LMAX == 8 && (NMT == 4 || NMT == 8)) || (LMAX == 1 && NMT == 2),
                "the global merge is built for the NMT-4 / NMT-8 q_len-8 kernels and the q_len-1 NMT-2 singleton form");
  constexpr int GCS = (NMT == 8 || LMAX == 1) ? 8 : 4;   
  constexpr int NIT = (RTC * 16) / NTW;          
  constexpr bool GPRE = GM && (NIT <= 4);        
  __shared__ int s_last;
  __shared__ __align__(8) uint64_t s_mbar;   
  constexpr int WPM = NWARP / NMT;               
  constexpr int LWPM = (WPM == 1) ? 0 : (WPM == 2) ? 1 : (WPM == 4) ? 2 : (WPM == 8) ? 3 : 4;
  static_assert(WPM * NMT == NWARP && WPM >= 1 && WPM <= 16, "warps per m-tile");
  constexpr int NP = (RTC >= 16) ? RTC / 16 : 1; 
  constexpr bool SEP = sep_inbox<LMAX, NMT>();   
  constexpr bool HALF = half_rows<LMAX, NMT>();  
  constexpr int RB = rowb2<LMAX, NMT>();         
  constexpr int WR = wrows2<LMAX, NMT>();
  auto swz = [](int kk, int ch) { return HALF ? (ch ^ ((kk >> 1) & 3)) : (ch ^ (kk & 7)); };
  constexpr bool FP8PV = (LMAX == 1) || (NMT == 1);   
  constexpr bool PSPLIT = false;                  
  constexpr bool PIPE = (OCC == 2);                   
  constexpr bool TPV = (LMAX == 1 && NMT == 2);                 
  constexpr int NDS = WR / 32;
  constexpr int NDW = (NDS + WPM - 1) / WPM;     
  constexpr int RPW = (LMAX == 1) ? 1 : 2;       
  static_assert(NWARP * MR * SCR * 4 <= 2 * WR * RB, "scratch fits sK + sV");
  static_assert(RTC * 16 <= 8 * NTW, "merge items");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sK = smem;                                   
  uint8_t* sV = smem + WR * RB;                         
  uint8_t* q8 = sV + WR * RB;                           
  uint8_t* stashK = q8 + RT * 64;                       
  uint8_t* stashV = stashK + LMAX * 128;                
  int* pid = reinterpret_cast<int*>(stashV + LMAX * 128);   
  float* inbox = SEP ? reinterpret_cast<float*>(pid + WR) : reinterpret_cast<float*>(sV);
  float* sxch = reinterpret_cast<float*>(sK);
  float* scratch = reinterpret_cast<float*>(sK);        
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int cs = (LMAX == 1) ? 16 : 9;   
  const int lcs = (cs == 16) ? 4 : (cs == 8) ? 3 : 2;
  constexpr bool GENERIC = (NMT == 1);
  constexpr bool GEN16 = (LMAX == 1 && NMT == 1);   
  constexpr int NCW = (GEN16 && (HUNKS & 1)) ? 4 : WPM;   
  constexpr bool H5 = (HUNKS & 2) != 0 && (LMAX == 8);        
  auto scr_row = [](int rr) { return H5 ? ((rr & ~3) | ((rr & 1) << 1) | ((rr >> 1) & 1)) : rr; };
  constexpr bool H7A = ((HUNKS & 4) != 0) && (LMAX == 8);    
  constexpr bool H7B = ((HUNKS & 8) != 0) && (LMAX == 8);    
  constexpr bool H8 = ((HUNKS & 32) != 0) && H7A;            
  constexpr bool H9 = ((HUNKS & 64) != 0) && (LMAX == 8) && (NMT == 1);   
  constexpr bool LM8 = (LMAX == 1 && NMT == 2 && OCC == 2) && false;   
  constexpr bool EWP2 = LM8 && false;                                 
  constexpr bool R16 = true;                                           
  constexpr int XSR = (GM && LMAX == 1 && R16) ? 34 : XS;                  
  const int rpc = GENERIC ? (RTC + cs - 1) / cs : RTC / cs;   
  const int lrpc = GENERIC ? ((rpc == 1) ? 0 : (rpc == 2) ? 1 : (rpc == 4) ? 2 : (rpc == 8) ? 3 : 4) : LRTC - lcs;
  const int nfin = GENERIC ? RTC / rpc : cs;     
  const int b = blockIdx.x / (cs * MSP);
  const int rem = blockIdx.x - b * cs * MSP;
  const int msp = rem / cs, r = rem - msp * cs;
  const int pair = blockIdx.y;
  const int mt0 = msp * NMT;               
  const int L = p.L, window = p.window;
  const int ps = p.page_shift;
  const int pmask = (1 << ps) - 1;
  constexpr int NPU = (WR + NTW - 1) / NTW;
  constexpr int NPG = H8 ? (WR + 63) / 64 : NPU;   
  int pg[NPG];
  int seq_g = 0;
  int nb_g = 0, wlo_g = 0, per_g = 0, klo_g = 0, khi_g = 0, cnt_g = 0, ncached_g = 0, e0_g = 0, nent_g = 0;   
  if constexpr (GENERIC) {
    seq_g = (p.table_stride << ps) - L;
    nb_g = seq_g + L;
    wlo_g = window ? max(0, nb_g - L - window + 1) : 0;
    per_g = (nb_g - wlo_g + cs - 1) / cs;
    klo_g = wlo_g + r * per_g;
    khi_g = min(klo_g + per_g, nb_g);
    cnt_g = max(khi_g - klo_g, 0);
    ncached_g = max(min(khi_g, seq_g) - klo_g, 0);
    e0_g = klo_g >> ps;
    nent_g = ncached_g > 0 ? (((klo_g + ncached_g - 1) >> ps) - e0_g + 1) : 0;
    const int* tab_g = p.table + (size_t)b * p.table_stride;
    if constexpr (H8) {   
#pragma unroll
      for (int j = 0; j < NPG; ++j) { const int i = tid / 4 + 64 * j; pg[j] = ldg_pred_s32(tab_g + e0_g + min(i, nent_g > 0 ? nent_g - 1 : 0), i < nent_g); }
    } else {
#pragma unroll
      for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; pg[u] = ldg_pred_s32(tab_g + e0_g + min(i, nent_g > 0 ? nent_g - 1 : 0), i < nent_g); }
    }
  }
  const int seq = H7B ? ldg_pred_s32(p.seq_lens + b, 1) : p.seq_lens[b];   
  if constexpr (SEP && !GM && GENERIC) {
    if (tid == 0) {
      mbar_init(smem_u32(&s_mbar), 1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar), GENERIC ? (uint32_t)((r < nfin) ? cs * rpc * 264 : 0) : (uint32_t)(RTC * 264));
    }
    cluster_arrive_relaxed();
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float scale2 = p.scale_base * kscale;
  const int mtl = warp >> LWPM;                   
  const int kb = warp & (WPM - 1);                
  const int gm = mt0 + mtl;                       
  const int h = (LMAX == 1) ? gm : (gm >> 2);     
  const int h_cta = (LMAX == 1) ? (HALF ? mt0 : 0) : (mt0 >> 2); 
  const int g = lane >> 2, t4 = lane & 3;
  const int d8 = (tid & 7) * 8;
  const float4 invf = *reinterpret_cast<const float4*>(p.inv_freq + (d8 >> 1));
  const int r_q0 = (tid & 127) >> 3;
  const int j_t = (LMAX == 1) ? 0 : (r_q0 & 7);
  const bool math_warp = tid >= 128 && tid < 256;   
  const bool q_ok = !(LMAX == 1 && HALF) || (r_q0 < 8);   
  uint4 qraw = make_uint4(0u, 0u, 0u, 0u);
  if (math_warp && j_t < L && q_ok) {
    const int R0 = mt0 * MR + r_q0;
    qraw = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j_t) * p.qkv_stride
                                           + (size_t)(pair * 16 + R0 / LP) * 64 + d8);
  }
  const bool kv_row = math_warp && (r_q0 < 2 * L);
  int hk = 0, j_kv = 0;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t kv_loc = 0;
  if (kv_row) {
    hk = r_q0 / L; j_kv = r_q0 - hk * L;
    const uint16_t* row = p.qkv + ((size_t)b * L + j_kv) * p.qkv_stride;
    kraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + pair * 2 + hk) * 64 + d8);
    vraw = *reinterpret_cast<const uint4*>(row + (size_t)(p.Hq + p.Hkv + pair * 2 + hk) * 64 + d8);
    kv_loc = p.cache_loc[(size_t)b * L + j_kv];
  }
  const int items = (GENERIC && r >= nfin) ? 0 : rpc * 16;   
  const bool m_ok = tid < items;
  const int m_rr = r * rpc + ((m_ok ? tid : 0) >> 4), m_c = tid & 15;   
  const int m_R = mt0 * MR + m_rr;                                     
  const int m_qh = pair * 16 + m_R / LP, m_j = m_R % LP;
  const size_t m_tok = (size_t)b * L + m_j;
  uint2 graw_g[GPRE ? NIT : 1];
  if constexpr (GPRE) {
#pragma unroll
    for (int u = 0; u < NIT; ++u) {
      const int it_g = tid + u * NTW, lr_g = it_g >> 4, cc_g = it_g & 15;
      const int R_g = mt0 * MR + lr_g, qh_g = pair * 16 + R_g / LP, j_g = R_g % LP;
      graw_g[u] = make_uint2(0u, 0u);
      if (j_g < L)
        graw_g[u] = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j_g) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh_g) * 64 + cc_g * 4);
    }
  } else { graw_g[0] = make_uint2(0u, 0u); }
  uint2 graw = make_uint2(0u, 0u);
  if (m_ok && m_j < L)
    graw = *reinterpret_cast<const uint2*>(p.qkv + m_tok * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + m_qh) * 64 + m_c * 4);
  int nb, wlo, per, klo, khi, cnt, ncached, e0, nent;   
  const int* tab = p.table + (size_t)b * p.table_stride;
  if constexpr (H7A) {
    nb = nb_g; wlo = wlo_g; per = per_g; klo = klo_g; khi = khi_g; cnt = cnt_g; ncached = ncached_g; e0 = e0_g; nent = nent_g;
    if (GENERIC && seq == seq_g) {   
      if constexpr (H8) {   
        if (ps != 0) {
#pragma unroll
          for (int j = 0; j < NPG; ++j) { const int i = tid / 4 + 64 * j; if ((tid & 3) == 0 && i < nent) pid[i] = pg[j]; }
          __syncthreads();   
        }
      } else {
#pragma unroll
        for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = pg[u]; }
      }
    } else {                         
      nb = seq + L;
      wlo = window ? max(0, nb - L - window + 1) : 0;
      per = (nb - wlo + cs - 1) / cs;
      klo = wlo + r * per;
      khi = min(klo + per, nb);
      cnt = max(khi - klo, 0);
      ncached = max(min(khi, seq) - klo, 0);
      e0 = klo >> ps;
      nent = ncached > 0 ? (((klo + ncached - 1) >> ps) - e0 + 1) : 0;
#pragma unroll
      for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = tab[e0 + i]; }
      if constexpr (H8) __syncthreads();   
    }
  } else {
    nb = seq + L;
    wlo = window ? max(0, nb - L - window + 1) : 0;
    per = (nb - wlo + cs - 1) / cs;
    klo = wlo + r * per;
    khi = min(klo + per, nb);
    cnt = max(khi - klo, 0);                          
    ncached = max(min(khi, seq) - klo, 0);            
    e0 = klo >> ps;
    nent = ncached > 0 ? (((klo + ncached - 1) >> ps) - e0 + 1) : 0;
    if (GENERIC && seq == seq_g) {   
#pragma unroll
      for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = pg[u]; }
    } else {
#pragma unroll
      for (int u = 0; u < NPU; ++u) { const int i = tid + u * NTW; if (i < nent) pid[i] = tab[e0 + i]; }
    }
  }
  const bool kv_own = kv_row && (seq + j_kv >= klo) && (seq + j_kv < khi);
  if constexpr (!H8) __syncthreads();   
  const int cnt_pad = min(WR, (cnt + 31) & ~31);
  if (HALF || (!math_warp && tid < 256)) {   
    constexpr int LPR = HALF ? 4 : 8;      
    constexpr int BT = HALF ? NTW : 128;   
    const int chl = HALF ? (tid & 3) : (tid & 7);      
    const int ch = HALF ? (4 * h_cta + chl) : chl;      
    static_assert(!H8 || (HALF && LPR == 4 && BT == NTW), "POOL6 H8 takes the HALF burst (4 lanes per 64-B row, 64 rows per iteration)");
    if constexpr (H8) {
      if (GENERIC && seq == seq_g && ps == 0) {   
#pragma unroll
        for (int j = 0; j < NPG; ++j) {
          const int kk = tid / 4 + 64 * j;
          if (kk >= cnt_pad) break;
          const bool valid = kk < ncached;
          const bool fresh = (kk >= ncached) && (kk < cnt);   
          const int64_t rowi = valid ? (int64_t)pg[j] : 0;
          const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
          const uint32_t dst = smem_u32(sK + kk * RB + (swz(kk, chl) << 4));
          if (!fresh) {
            cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
            cp_async_16(dst + WR * RB, p.vc + goff, valid ? 16 : 0);
          }
        }
      } else {
#pragma unroll 2
      for (int kk = tid / LPR; kk < cnt_pad; kk += BT / LPR) {
        const int t = klo + kk;
        const bool valid = kk < ncached;
        const bool fresh = HALF && (kk >= ncached) && (kk < cnt);   
        int64_t rowi = 0;
        if (valid) rowi = (ps == 0) ? (int64_t)pid[kk] : (((int64_t)pid[(t >> ps) - e0] << ps) | (t & pmask));
        const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
        const uint32_t dst = smem_u32(sK + kk * RB + (swz(kk, chl) << 4));
        if (!fresh) {
          cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
          cp_async_16(dst + WR * RB, p.vc + goff, valid ? 16 : 0);
        }
      }
      }
    } else {
#pragma unroll 2
    for (int kk = tid / LPR; kk < cnt_pad; kk += BT / LPR) {
      const int t = klo + kk;
      const bool valid = kk < ncached;
      int64_t rowi = 0;
      if (valid) rowi = (ps == 0) ? (int64_t)pid[kk] : (((int64_t)pid[(t >> ps) - e0] << ps) | (t & pmask));
      const size_t goff = (size_t)rowi * p.row_bytes + (size_t)pair * 128 + ch * 16;
      const uint32_t dst = smem_u32(sK + kk * RB + (swz(kk, chl) << 4));
      cp_async_16(dst, p.kc + goff, valid ? 16 : 0);
      cp_async_16(dst + WR * RB, p.vc + goff, valid ? 16 : 0);
    }
    }
  }
  cp_async_commit();
  float sn[4] = {0.f, 0.f, 0.f, 0.f}, cn[4] = {1.f, 1.f, 1.f, 1.f};
  if (p.rope) rope_angles(seq + j_t, invf, sn, cn);
  const int p_lo = math_warp ? 0 : (tid < 256 ? max(NP / 2, 1) : NP), p_hi = math_warp ? max(NP / 2, 1) : NP;   
  uint4 qr[NP];
  qr[0] = qraw;
#pragma unroll
  for (int pp = 1; pp < NP; ++pp) {   
    qr[pp] = make_uint4(0u, 0u, 0u, 0u);
    if (pp >= p_lo && pp < p_hi && j_t < L && q_ok) {
      const int R = mt0 * MR + pp * 16 + r_q0;
      qr[pp] = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j_t) * p.qkv_stride + (size_t)(pair * 16 + R / LP) * 64 + d8);
    }
  }
#pragma unroll
  for (int pp = 0; pp < NP; ++pp) {
    if (pp < p_lo || pp >= p_hi) continue;
    const int R = mt0 * MR + pp * 16 + r_q0;
    uint2 packed = make_uint2(0u, 0u);
    if (j_t < L) {
      float x[8];
      bf16x8_to_f32(qr[pp], x);
      rms8(x, p.eps);
      if (p.rope) rope8(x, sn, cn);
      packed = pack_e4m3x8(x);
    }
    if (q_ok) *reinterpret_cast<uint2*>(q8 + R * 64 + d8) = packed;
  }
  if (kv_own) {
    const size_t goff = (size_t)kv_loc * p.row_bytes + (size_t)pair * 128 + hk * 64 + d8;
    const float rk = __frcp_rn(kscale), rv = __frcp_rn(vscale);
    float x[8];
    bf16x8_to_f32(kraw, x);
    rms8(x, p.eps);
    if (p.rope) {
      if (j_kv == j_t) rope8(x, sn, cn);
      else { float s2[4], c2[4]; rope_angles(seq + j_kv, invf, s2, c2); rope8(x, s2, c2); }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rk;
    const uint2 kq = pack_e4m3x8(x);
    if (msp == 0) *reinterpret_cast<uint2*>(p.kc + goff) = kq;   
    const int kkn_ = seq + j_kv - klo;   
    const uint32_t goff_s = (uint32_t)(kkn_ * RB + (swz(kkn_, d8 >> 4) << 4) + (d8 & 15));
    if constexpr (HALF) { if (hk == h_cta) *reinterpret_cast<uint2*>(sK + goff_s) = kq; }   
    else *reinterpret_cast<uint2*>(stashK + j_kv * 128 + hk * 64 + d8) = kq;
    bf16x8_to_f32(vraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rv;
    const uint2 vq = pack_e4m3x8(x);
    if (msp == 0) *reinterpret_cast<uint2*>(p.vc + goff) = vq;
    if constexpr (HALF) { if (hk == h_cta) *reinterpret_cast<uint2*>(sV + goff_s) = vq; }   
    else *reinterpret_cast<uint2*>(stashV + j_kv * 128 + hk * 64 + d8) = vq;
  }
  if constexpr (SEP && !GM && !GENERIC) {
    if (tid == 0) {
      mbar_init(smem_u32(&s_mbar), 1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar), GENERIC ? (uint32_t)((r < nfin) ? cs * rpc * 264 : 0) : (uint32_t)(RTC * 264));
    }
    cluster_arrive_rel();
  }
  if constexpr (SEP && !GM && GENERIC && LMAX == 8) { if (warp < 4) cluster_wait_acq(); }
  if constexpr (SEP && !GM && EWP2) cluster_wait_acq();
  cp_async_wait<0>();
  __syncthreads();   
  if constexpr (SEP && !GM && GEN16) { if (warp >= 4) cluster_wait_acq(); }
  if (!HALF && cnt > ncached) {   
    constexpr int PPR = HALF ? 8 : 16;    
    if (tid < (cnt - ncached) * PPR) {
      const int kk = ncached + tid / PPR, piece = tid % PPR, chl = piece & (PPR / 2 - 1);
      const int j = klo + kk - seq;
      const bool isv = piece >= PPR / 2;
      const uint8_t* src = (isv ? stashV : stashK) + j * 128 + (HALF ? h_cta * 64 : 0) + chl * 16;
      uint8_t* dst = (isv ? sV : sK) + kk * RB + (swz(kk, chl) << 4);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
    __syncthreads();
  }
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* qr = q8 + (gm * MR + g) * 64 + ks * 32 + t4 * 4;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(qr);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(qr + 16);
    if constexpr (LMAX == 1) {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    } else {
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qr + 8 * 64 + 16);
    }
  }
  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { O[i][0] = 0.f; O[i][1] = 0.f; O[i][2] = 0.f; O[i][3] = 0.f; }
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  const int pos_hi = seq + g;
  const int pos_lo = window ? pos_hi - window + 1 : 0;
  const bool row_ok = (LMAX == 1) || (g < L);
  const int in_lo = window ? max(seq + 8 - window, 0) : 0;
  const int in_hi = min(khi, seq + 1);
  if constexpr (TPV) {
    constexpr bool R8 = false;                    
    constexpr int SW = R8 ? 2 : 4;
    auto qk = [&](float (&S)[4][SW], int ks0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kk = ks0 + nt * 8 + (lane & 7);
        const int ch = (HALF ? 0 : 4 * h) + (lane >> 3);
        uint32_t k0, k1, k2, k3;
        ldsm_x4(k0, k1, k2, k3, smem_u32(sK + kk * RB + (swz(kk, ch) << 4)));
        if constexpr (R8) {
          mma_e4m3_r8z(S[nt][0], S[nt][1], qa[0], k0, k1);
          mma_e4m3_r8(S[nt][0], S[nt][1], qa[1], k2, k3);
        } else {
          S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
          mma_e4m3(S[nt], qa[0], k0, k1);
          mma_e4m3(S[nt], qa[1], k2, k3);
        }
      }
    };
    auto spv = [&](float (&S)[4][SW], int ks0) {
      if (klo + ks0 + 32 > khi) {   
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = klo + ks0 + nt * 8 + 2 * t4 + e;
            if (key >= khi) S[nt][e] = -INFINITY;
          }
        }
      }
      float mx = fmaxf(fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1])),
                       fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx *= scale2;
      const float m_new = fmaxf(m_r[0], mx);
      const float alpha = ex2(m_r[0] - m_new);
      const float mo = 8.0f - m_new;
      float pr[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) pr[nt * 2 + e] = ex2(fmaf(S[nt][e], scale2, mo));
      }
      l_r[0] = l_r[0] * alpha + ((pr[0] + pr[1]) + (pr[2] + pr[3])) + ((pr[4] + pr[5]) + (pr[6] + pr[7]));
      m_r[0] = m_new;
      const uint32_t pe0 = pack_e4m3x4(pr[0], pr[1], pr[2], pr[3]);
      const uint32_t pe1 = pack_e4m3x4(pr[4], pr[5], pr[6], pr[7]);
      const float a0 = __shfl_sync(0xffffffffu, alpha, 8 * t4), a1 = __shfl_sync(0xffffffffu, alpha, 8 * t4 + 4);
#pragma unroll
      for (int c = 0; c < 4; ++c) { O[c][0] *= a0; O[c][1] *= a1; O[c][2] *= a0; O[c][3] *= a1; }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + 8 * mi + rr;
        const int ch = (HALF ? 0 : 4 * h) + c;
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        uint32_t va[4];
        va[0] = prmt_ab(v0, v1, 0x6420u); va[1] = prmt_ab(v0, v1, 0x7531u);
        va[2] = prmt_ab(v2, v3, 0x6420u); va[3] = prmt_ab(v2, v3, 0x7531u);
        mma_e4m3(O[c], va, pe0, pe1);
      }
    };
    const int ksa = kb * 32;
    if (ksa < cnt) {   
      float Sa[4][SW];
      qk(Sa, ksa);
      if constexpr (NDW == 1) {
        spv(Sa, ksa);
      } else {
        const int ksb = (kb + WPM) * 32;
        if constexpr (PIPE) {
          float Sb[4][SW];
          qk(Sb, ksb);   
          spv(Sa, ksa);
          if (ksb < cnt) spv(Sb, ksb);
        } else {
          spv(Sa, ksa);
          if (ksb < cnt) { float Sb[4][SW]; qk(Sb, ksb); spv(Sb, ksb); }
        }
      }
    }
  } else {
#pragma unroll 2
  for (int i = 0; i < NDW; ++i) {
    const int ds = kb + WPM * i;
    const int ks0 = ds * 32;
    if (ks0 >= cnt) break;   
    float S[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
      const int kk = ks0 + nt * 8 + (lane & 7);
      const int ch = (HALF ? 0 : 4 * h) + (lane >> 3);
      uint32_t k0, k1, k2, k3;
      ldsm_x4(k0, k1, k2, k3, smem_u32(sK + kk * RB + (swz(kk, ch) << 4)));
      mma_e4m3(S[nt], qa[0], k0, k1);
      mma_e4m3(S[nt], qa[1], k2, k3);
    }
    const bool interior = (LMAX > 1) && (klo + ks0 >= in_lo) && (klo + ks0 + 32 <= in_hi);
    if (!interior) {   
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = klo + ks0 + nt * 8 + 2 * t4 + e;
          bool ok = key < khi;
          if constexpr (LMAX > 1) ok = ok && row_ok && key <= pos_hi && key >= pos_lo;
          if (!ok) { S[nt][e] = -INFINITY; S[nt][2 + e] = -INFINITY; }
        }
      }
    }
    float pr[2][8];
    float alpha[2];
#pragma unroll
    for (int q = 0; q < (LMAX == 1 ? 1 : 2); ++q) {
      float mx = fmaxf(fmaxf(fmaxf(S[0][2 * q], S[0][2 * q + 1]), fmaxf(S[1][2 * q], S[1][2 * q + 1])),
                       fmaxf(fmaxf(S[2][2 * q], S[2][2 * q + 1]), fmaxf(S[3][2 * q], S[3][2 * q + 1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx *= scale2;
      const float m_new = fmaxf(m_r[q], mx);
      alpha[q] = (i == 0) ? 0.f : ex2(m_r[q] - m_new);   
      const float mo = FP8PV ? (8.0f - m_new) : -m_new;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) pr[q][nt * 2 + e] = ex2(fmaf(S[nt][2 * q + e], scale2, mo));
      }
      l_r[q] = (i == 0 ? 0.f : l_r[q] * alpha[q]) + ((pr[q][0] + pr[q][1]) + (pr[q][2] + pr[q][3]))
                                 + ((pr[q][4] + pr[q][5]) + (pr[q][6] + pr[q][7]));
      m_r[q] = m_new;
    }
    uint32_t pa[2][4];
    uint32_t pe[4], pl[4];   
    if constexpr (!FP8PV) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      pa[hf][0] = pack_f16x2(pr[0][hf * 4 + 0], pr[0][hf * 4 + 1]);
      pa[hf][2] = pack_f16x2(pr[0][hf * 4 + 2], pr[0][hf * 4 + 3]);
      if constexpr (LMAX == 1) {
        pa[hf][1] = 0u; pa[hf][3] = 0u;
      } else {
        pa[hf][1] = pack_f16x2(pr[1][hf * 4 + 0], pr[1][hf * 4 + 1]);
        pa[hf][3] = pack_f16x2(pr[1][hf * 4 + 2], pr[1][hf * 4 + 3]);
      }
    }
    } else if constexpr (!PSPLIT) {
      pe[0] = pack_e4m3x4(pr[0][0], pr[0][1], pr[0][2], pr[0][3]);
      pe[2] = pack_e4m3x4(pr[0][4], pr[0][5], pr[0][6], pr[0][7]);
      if constexpr (LMAX == 1) { pe[1] = 0u; pe[3] = 0u; }
      else { pe[1] = pack_e4m3x4(pr[1][0], pr[1][1], pr[1][2], pr[1][3]); pe[3] = pack_e4m3x4(pr[1][4], pr[1][5], pr[1][6], pr[1][7]); }
      pl[0] = 0u; pl[1] = 0u; pl[2] = 0u; pl[3] = 0u;
    } else {
      split_e4m3x4(pr[0][0], pr[0][1], pr[0][2], pr[0][3], pe[0], pl[0]);
      split_e4m3x4(pr[0][4], pr[0][5], pr[0][6], pr[0][7], pe[2], pl[2]);
      if constexpr (LMAX == 1) { pe[1] = 0u; pe[3] = 0u; pl[1] = 0u; pl[3] = 0u; }
      else { split_e4m3x4(pr[1][0], pr[1][1], pr[1][2], pr[1][3], pe[1], pl[1]); split_e4m3x4(pr[1][4], pr[1][5], pr[1][6], pr[1][7], pe[3], pl[3]); }
    }
    if constexpr (LMAX == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; }
    } else {
      if (i > 0 && __any_sync(0xffffffffu, (alpha[0] != 1.0f) || (alpha[1] != 1.0f))) {   
#pragma unroll
        for (int i = 0; i < 8; ++i) { O[i][0] *= alpha[0]; O[i][1] *= alpha[0]; O[i][2] *= alpha[1]; O[i][3] *= alpha[1]; }
      }
    }
    if constexpr (!FP8PV) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + hf * 16 + rr + 8 * (mi & 1);
        const int ch = (HALF ? 0 : 4 * h) + cp * 2 + (mi >> 1);
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        const int c = cp * 2;
        mma_f16(O[2 * c], pa[hf], e4m3x2_to_f16x2(prmt(v0, 0x3320u)), e4m3x2_to_f16x2(prmt(v1, 0x3320u)));
        mma_f16(O[2 * c + 1], pa[hf], e4m3x2_to_f16x2(prmt(v0, 0x3331u)), e4m3x2_to_f16x2(prmt(v1, 0x3331u)));
        mma_f16(O[2 * c + 2], pa[hf], e4m3x2_to_f16x2(prmt(v2, 0x3320u)), e4m3x2_to_f16x2(prmt(v3, 0x3320u)));
        mma_f16(O[2 * c + 3], pa[hf], e4m3x2_to_f16x2(prmt(v2, 0x3331u)), e4m3x2_to_f16x2(prmt(v3, 0x3331u)));
      }
    }
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int mi = lane >> 3, rr = lane & 7;
        const int kk = ks0 + 8 * mi + rr;
        const int ch = (HALF ? 0 : 4 * h) + c;
        uint32_t v0, v1, v2, v3;
        ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + kk * RB + (swz(kk, ch) << 4)));
        const uint32_t be0 = prmt_ab(v0, v1, 0x6420u), be1 = prmt_ab(v2, v3, 0x6420u);
        const uint32_t bo0 = prmt_ab(v0, v1, 0x7531u), bo1 = prmt_ab(v2, v3, 0x7531u);
        mma_e4m3(O[2 * c], pe, be0, be1);
        mma_e4m3(O[2 * c + 1], pe, bo0, bo1);
        if constexpr (PSPLIT) {
          mma_e4m3(O[2 * c], pl, be0, be1);
          mma_e4m3(O[2 * c + 1], pl, bo0, bo1);
        }
      }
    }
  }
  }
  __syncthreads();   
  if (warp < NCW) {   
  if constexpr (TPV) {
    float ls = l_r[0];
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    float* w0 = scratch + (warp * MR + scr_row(2 * t4)) * SCR + 2 * g;   
    float* w1 = w0 + (H5 ? 2 : 1) * SCR;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(w0 + c * 16) = make_float2(O[c][0], O[c][2]);
      *reinterpret_cast<float2*>(w1 + c * 16) = make_float2(O[c][1], O[c][3]);
    }
    if (t4 == 0) { float* wg = scratch + (warp * MR + scr_row(g)) * SCR; wg[64] = m_r[0]; wg[65] = ls; }
  } else {
    float ls[2] = {l_r[0], l_r[1]};
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 1);
      ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], 2);
      float* wr = scratch + (warp * MR + scr_row(g + 8 * q)) * SCR;   
#pragma unroll
      for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(wr + c * 16 + t4 * 4) =
            make_float4(O[2 * c][2 * q], O[2 * c + 1][2 * q], O[2 * c][2 * q + 1], O[2 * c + 1][2 * q + 1]);
      if (t4 == 0) { wr[64] = m_r[q]; wr[65] = ls[q]; }
    }
  }
  }   
  __syncthreads();
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
  float sgm_[4] = {1.f, 1.f, 1.f, 1.f};   
  if constexpr (!GM) {
  cg::cluster_group cluster = cg::this_cluster();
  const uint32_t inbox_s = smem_u32(inbox);
  if constexpr (!SEP) cluster.sync();   
  else if constexpr (!GENERIC && !EWP2) cluster_wait_acq();   
  {
#pragma unroll
    for (int it = (GEN16 ? tid - 128 : tid); it >= 0 && it < RTC * 16; it += NTW) {   
      const int lr = it >> 4, cc = it & 15;
      const int ml = lr / MR, rr = lr - ml * MR;
      const float* base = scratch + ((ml * WPM) * MR + scr_row(rr)) * SCR;   
      float mw[NCW], M = -1e30f;   
#pragma unroll
      for (int w = 0; w < NCW; ++w) { mw[w] = base[w * MR * SCR + 64]; M = fmaxf(M, mw[w]); }
      float l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NCW; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = base + w * MR * SCR;
        l += wr[65] * f;
        const float4 v = *reinterpret_cast<const float4*>(wr + cc * 4);
        o.x += v.x * f; o.y += v.y * f; o.z += v.z * f; o.w += v.w * f;
      }
      const int dst = lr >> lrpc, slot = lr & (rpc - 1);
      const uint32_t base_s = mapa_u32(inbox_s + (uint32_t)((r * rpc + slot) * XS) * 4u, dst);
      if constexpr (SEP) {
        const uint32_t mb = mapa_u32(smem_u32(&s_mbar), dst);
        st_async_f32x4(base_s + cc * 16, o, mb);
        if (cc == 0) st_async_f32x2(base_s + 64 * 4, M, l, mb);
      } else {
        st_dsm_f32x4(base_s + cc * 16, o);
        if (cc == 0) { st_dsm_f32(base_s + 64 * 4, M); st_dsm_f32(base_s + 65 * 4, l); }
      }
    }
  }
  if constexpr (GENERIC) { if (r >= nfin) return; }   
  if (m_ok && m_j < L) {   
    const float gt_[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u), __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sgm_[i] = __fdividef(1.0f, 1.0f + ex2(-gt_[i] * 1.4426950408889634f));
  }
  if constexpr (SEP) {
    mbar_wait_parity(smem_u32(&s_mbar), 0u);   
  } else {
    cluster.sync();   
  }
  if constexpr (GEN16) {
    if (tid < 32) {
      const int it = tid & 15, hf = tid >> 4;
      const float* row0 = inbox;   
      const int cc4 = it * 4;
      float mk[8];
      float M = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { mk[j] = row0[(hf * 8 + j) * rpc * XS + 64]; M = fmaxf(M, mk[j]); }
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
      float4 w[8];
      float wl[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = ex2(mk[j] - M);
        const float* src = row0 + (hf * 8 + j) * rpc * XS;
        const float4 o = *reinterpret_cast<const float4*>(src + cc4);
        w[j] = make_float4(__fmul_rn(o.x, f), __fmul_rn(o.y, f), __fmul_rn(o.z, f), __fmul_rn(o.w, f));
        wl[j] = __fmul_rn(src[65], f);
      }
#pragma unroll
      for (int s = 1; s < 8; s <<= 1) {   
#pragma unroll
        for (int j = 0; j < 8; j += 2 * s) {
          w[j].x = __fadd_rn(w[j].x, w[j + s].x); w[j].y = __fadd_rn(w[j].y, w[j + s].y);
          w[j].z = __fadd_rn(w[j].z, w[j + s].z); w[j].w = __fadd_rn(w[j].w, w[j + s].w);
          wl[j] = __fadd_rn(wl[j], wl[j + s]);
        }
      }
      acc = make_float4(__fadd_rn(w[0].x, __shfl_xor_sync(0xffffffffu, w[0].x, 16)), __fadd_rn(w[0].y, __shfl_xor_sync(0xffffffffu, w[0].y, 16)),
                        __fadd_rn(w[0].z, __shfl_xor_sync(0xffffffffu, w[0].z, 16)), __fadd_rn(w[0].w, __shfl_xor_sync(0xffffffffu, w[0].w, 16)));   
      l = __fadd_rn(wl[0], __shfl_xor_sync(0xffffffffu, wl[0], 16));
    }
  } else {
  if (cs == 4) {
    const int it = m_ok ? tid : 0;
    const float* row0 = inbox + (it >> 4) * XS;
    float mk[4];
    float M = -1e30f;
#pragma unroll
    for (int kr = 0; kr < 4; ++kr) { mk[kr] = row0[kr * rpc * XS + 64]; M = fmaxf(M, mk[kr]); }
#pragma unroll
    for (int kr = 0; kr < 4; ++kr) {
      const float f = ex2(mk[kr] - M);
      const float* src = row0 + kr * rpc * XS;
      const float4 o = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
      l += src[65] * f;
    }
  } else if (cs == 9) {   
    if (!m_ok) return;   
    const int it = m_ok ? tid : 0;
    const float* row0 = inbox + (it >> 4) * XS;
    float mk[9];
    float M = -1e30f;
#pragma unroll
    for (int kr = 0; kr < 9; ++kr) { mk[kr] = row0[kr * rpc * XS + 64]; M = fmaxf(M, mk[kr]); }
#pragma unroll
    for (int kr = 0; kr < 9; ++kr) {
      const float f = ex2(mk[kr] - M);
      const float* src = row0 + kr * rpc * XS;
      const float4 o = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      acc.x += o.x * f; acc.y += o.y * f; acc.z += o.z * f; acc.w += o.w * f;
      l += src[65] * f;
    }
  } else if (LM8 && cs == 8) {
    if (tid < 32) {
      const float* row0 = inbox + (tid >> 4) * XS;   
      const int cc4 = (tid & 15) * 4;
      float mk[8];
      float M = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { mk[j] = row0[j * rpc * XS + 64]; M = fmaxf(M, mk[j]); }
      float4 w[8];
      float wl[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = ex2(mk[j] - M);
        const float* src = row0 + j * rpc * XS;
        const float4 o = *reinterpret_cast<const float4*>(src + cc4);
        w[j] = make_float4(__fmul_rn(o.x, f), __fmul_rn(o.y, f), __fmul_rn(o.z, f), __fmul_rn(o.w, f));
        wl[j] = __fmul_rn(src[65], f);
      }
#pragma unroll
      for (int s = 1; s < 8; s <<= 1) {   
#pragma unroll
        for (int j = 0; j < 8; j += 2 * s) {
          w[j].x = __fadd_rn(w[j].x, w[j + s].x); w[j].y = __fadd_rn(w[j].y, w[j + s].y);
          w[j].z = __fadd_rn(w[j].z, w[j + s].z); w[j].w = __fadd_rn(w[j].w, w[j + s].w);
          wl[j] = __fadd_rn(wl[j], wl[j + s]);
        }
      }
      acc = w[0];
      l = wl[0];
    }
  } else {
    const int kr = tid & (cs - 1);
#pragma unroll 2
    for (int it = tid >> lcs; it < items; it += NTW >> lcs) {
      const float* src = inbox + (kr * rpc + (it >> 4)) * XS;
      const float mk = src[64];
      const float lk = src[65];
      const float4 ok = *reinterpret_cast<const float4*>(src + (it & 15) * 4);
      float M = mk;
#pragma unroll
      for (int s = 1; s < 16; s <<= 1) if (s < cs) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, s));
      const float f = ex2(mk - M);
      float ax = ok.x * f, ay = ok.y * f, az = ok.z * f, aw = ok.w * f, al = lk * f;
#pragma unroll
      for (int s = 1; s < 16; s <<= 1) {
        if (s < cs) {
          ax += __shfl_xor_sync(0xffffffffu, ax, s); ay += __shfl_xor_sync(0xffffffffu, ay, s);
          az += __shfl_xor_sync(0xffffffffu, az, s); aw += __shfl_xor_sync(0xffffffffu, aw, s);
          al += __shfl_xor_sync(0xffffffffu, al, s);
        }
      }
      if (kr == 0) {
        float* dst = sxch + it * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(ax, ay, az, aw);
        dst[4] = al;
      }
    }
    __syncthreads();
    acc = *reinterpret_cast<const float4*>(sxch + (m_ok ? tid : 0) * 8);
    l = sxch[(m_ok ? tid : 0) * 8 + 4];
  }
  }
  } else {
    float* wrec = p.rec + ((size_t)((b * p.npairs + pair) * MSP + msp) * GCS + r) * (size_t)(RTC * XSR);
#pragma unroll
    for (int it = tid; it < RTC * 16; it += NTW) {
      const int lr = it >> 4, cc = it & 15;
      const int ml = lr / MR, rr = lr - ml * MR;
      const float* base = scratch + ((ml * WPM) * MR + scr_row(rr)) * SCR;   
      float mw[WPM], M = -1e30f;
#pragma unroll
      for (int w = 0; w < WPM; ++w) { mw[w] = base[w * MR * SCR + 64]; M = fmaxf(M, mw[w]); }
      float lw = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WPM; ++w) {
        const float f = ex2(mw[w] - M);
        const float* wr = base + w * MR * SCR;
        lw += wr[65] * f;
        const float4 v = *reinterpret_cast<const float4*>(wr + cc * 4);
        o.x += v.x * f; o.y += v.y * f; o.z += v.z * f; o.w += v.w * f;
      }
      if constexpr (GM && LMAX == 1 && R16) {
        const float rl = (lw > 0.f) ? __fdividef(1.0f, lw) : 0.f;
        uint2 oh;
        oh.x = pack_f16x2(o.x * rl, o.y * rl);
        oh.y = pack_f16x2(o.z * rl, o.w * rl);
        *reinterpret_cast<uint2*>(wrec + lr * XSR + cc * 2) = oh;
        if (cc == 0) { wrec[lr * XSR + 32] = M; wrec[lr * XSR + 33] = lw; }
      } else {
        *reinterpret_cast<float4*>(wrec + lr * XS + cc * 4) = o;
        if (cc == 0) { wrec[lr * XS + 64] = M; wrec[lr * XS + 65] = lw; }
      }
    }
    __syncthreads();   
    if (tid == 0) {
      unsigned* tk = reinterpret_cast<unsigned*>(p.cnt) + WIN_TICKET_BASE + (size_t)(b * p.npairs + pair) * MSP + msp;
      unsigned old;
      if constexpr (LMAX == 1) {
        asm volatile("atom.acq_rel.gpu.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(tk), "r"((unsigned)(GCS - 1)) : "memory");
      } else {
        __threadfence();   
        old = atomicInc(tk, (unsigned)(GCS - 1));
      }
      s_last = (old == (unsigned)(GCS - 1));
    }
    __syncthreads();
    if (!s_last) return;   
    if constexpr (LMAX != 1) __threadfence();
    const float* w0 = p.rec + ((size_t)((b * p.npairs + pair) * MSP + msp) * GCS) * (size_t)(RTC * XSR);
#pragma unroll 2
    for (int u = 0; u < NIT; ++u) {
      const int it = tid + u * NTW, lr = it >> 4, cc = it & 15;
      float mk[GCS], lk[GCS];
      float4 ok[GCS];
      uint2 oh[GCS];
#pragma unroll
      for (int q = 0; q < GCS; ++q) {
        if constexpr (GM && LMAX == 1 && R16) {
          const float* srcq = w0 + ((size_t)q * RTC + lr) * XSR;
          mk[q] = __ldcg(srcq + 32);
          lk[q] = __ldcg(srcq + 33);
          oh[q] = __ldcg(reinterpret_cast<const uint2*>(srcq + cc * 2));
        } else {
          const float* srcq = w0 + ((size_t)q * RTC + lr) * XS;
          mk[q] = __ldcg(srcq + 64);
          lk[q] = __ldcg(srcq + 65);
          ok[q] = __ldcg(reinterpret_cast<const float4*>(srcq + cc * 4));
        }
      }
      float M = mk[0];
#pragma unroll
      for (int q = 1; q < GCS; ++q) M = fmaxf(M, mk[q]);
      float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
      float la = 0.f;
#pragma unroll
      for (int q = 0; q < GCS; ++q) {
        const float f = ex2(mk[q] - M);
        if constexpr (GM && LMAX == 1 && R16) {
          const float wq = lk[q] * f;   
          const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&oh[q].x));
          const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&oh[q].y));
          a4.x += o01.x * wq; a4.y += o01.y * wq; a4.z += o23.x * wq; a4.w += o23.y * wq;
          la += wq;
        } else {
          a4.x += ok[q].x * f; a4.y += ok[q].y * f; a4.z += ok[q].z * f; a4.w += ok[q].w * f;
          la += lk[q] * f;
        }
      }
      const int R = mt0 * MR + lr;
      const int qh = pair * 16 + R / LP, j = R % LP;
      const float inv = __fdividef(vscale, la);
      float v[4] = {a4.x * inv, a4.y * inv, a4.z * inv, a4.w * inv};
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rstd = rsqrtf(ss * (1.0f / 64.0f) + p.eps);
      if (j < L) {
        uint2 gg;
        if constexpr (GPRE) gg = graw_g[u];
        else gg = *reinterpret_cast<const uint2*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (size_t)(p.Hq + 2 * p.Hkv + qh) * 64 + cc * 4);
        float gt[4] = {__uint_as_float(gg.x << 16), __uint_as_float(gg.x & 0xffff0000u),
                       __uint_as_float(gg.y << 16), __uint_as_float(gg.y & 0xffff0000u)};
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * __fdividef(1.0f, 1.0f + ex2(-gt[i] * 1.4426950408889634f));
        uint2 ov;
        ov.x = f32x2_to_bf16x2(v[0], v[1]);
        ov.y = f32x2_to_bf16x2(v[2], v[3]);
        *reinterpret_cast<uint2*>(p.out + ((size_t)b * L + j) * (size_t)(p.Hq * 64) + (size_t)qh * 64 + cc * 4) = ov;
      }
    }
    return;
  }
  {
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = __fdividef(vscale, l);
    float v[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
    const float rstd = rsqrtf(ss * (inv * inv * (1.0f / 64.0f)) + p.eps);
    if (m_ok && m_j < L) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = v[i] * rstd * sgm_[i];   
      uint2 ov;
      ov.x = f32x2_to_bf16x2(v[0], v[1]);
      ov.y = f32x2_to_bf16x2(v[2], v[3]);
      *reinterpret_cast<uint2*>(p.out + m_tok * (size_t)(p.Hq * 64) + (size_t)m_qh * 64 + m_c * 4) = ov;
    }
  }
}
template <int LMAX>
void window_attrs_t() {
  const size_t smem = (size_t)window_smem_bytes<LMAX, 1>();
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
              "cudaFuncSetAttribute (window, smem) failed");
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
              "cudaFuncSetAttribute (window, non-portable) failed");
}
template <int LMAX>
void launch_cluster_t(const Params& p, cudaStream_t stream) {
  constexpr int MSP = (LMAX == 1) ? 2 : 8;
  constexpr int CS = (LMAX == 1) ? 16 : 9;
  TORCH_CHECK(p.cs == CS, "the pool kernel takes cs 16 (q_len 1) / 9 (q_len 8)");
  const size_t smem = (size_t)window_smem_bytes<LMAX, 1>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(p.B * CS * MSP), (unsigned)p.npairs, 1u);
  cfg.blockDim = dim3(NT, 1u, 1u);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)CS; attr[0].val.clusterDim.y = 1u; attr[0].val.clusterDim.z = 1u;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, window_kernel<LMAX>, p);
  TORCH_CHECK(e == cudaSuccess, "window_kernel launch failed: ", cudaGetErrorString(e));
}
static long long g_launches = 0;
void launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor table,
            torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift,
            int64_t window, int64_t rope, double scale_base, double eps) {
  Params p;
  p.L = (int)L;
  p.window = (int)window;
  p.page_shift = (int)page_shift;
  p.cs = (L == 1) ? 16 : 9;
  p.table_stride = (int)table.stride(0);
  p.table = table.data_ptr<int>();
  p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.B = (int)seq_lens.size(0);
  p.G = 0;
  p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.npairs = (int)(Hkv / 2);
  p.qkv_stride = (int)qkv.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  p.rope = (int)rope;
  p.group = 0;
  p.scale_base = (float)scale_base;
  p.eps = (float)eps;
  p.rec = nullptr; p.grec = nullptr; p.cnt = nullptr;
#if ALTB1P_STAMP
  p.dbg = g_dbg_host;
#endif
  TORCH_CHECK(p.B == 1, "the pool kernel takes batch 1");
  TORCH_CHECK(Hq == 16 && Hkv == 2, "the pool kernel takes tp8 heads");
  TORCH_CHECK(L == 1 || L == 8, "the pool kernel takes q_len 1 or 8");
  TORCH_CHECK(window > 0 && (window + L - 1 + p.cs - 1) / p.cs <= (L == 1 ? 256 : 288), "window too large for the pool kernel");
  TORCH_CHECK(L != 1 || window <= 2048, "the pool2 kernel takes window <= 2048 at q_len 1 (H4: slices 0-3 = warps 0-3)");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  ++g_launches;
  if (L == 1) launch_cluster_t<1>(p, stream); else launch_cluster_t<8>(p, stream);
}
void init_attrs() { window_attrs_t<1>(); window_attrs_t<8>(); }
std::vector<int64_t> attrs(int64_t L) {
  cudaFuncAttributes a;
  int nb = 0;
  if (L == 1) {
    TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<1>) == cudaSuccess, "attrs");
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<1>, NT, (int)window_smem_bytes<1, 1>());
    return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)a.maxThreadsPerBlock, window_smem_bytes<1, 1>(), (int64_t)nb};
  }
  TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8>) == cudaSuccess, "attrs");
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_kernel<8>, NT, (int)window_smem_bytes<8, 1>());
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)a.maxThreadsPerBlock, window_smem_bytes<8, 1>(), (int64_t)nb};
}
int64_t launch_count() { return g_launches; }
void set_dbg(torch::Tensor t) {
#if ALTB1P_STAMP
  g_dbg_host = t.numel() ? reinterpret_cast<long long*>(t.data_ptr<int64_t>()) : nullptr;
#else
  (void)t;
#endif
}
}  
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &altb1p::launch);
  m.def("init_attrs", &altb1p::init_attrs);
  m.def("attrs", &altb1p::attrs);
  m.def("launch_count", &altb1p::launch_count);
  m.def("set_dbg", &altb1p::set_dbg);
}
"""
ALTB1P_FLAGS = ["-O3", "-std=c++20", "-gencode", "arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "-DNDEBUG", "-Xptxas", "-v"]
def _build_altb1p():
    _t0 = time.time()
    ext = load_inline(
        name="okc_altb1p_pool6h54_c66r23", cpp_sources="", cuda_sources=ALTB1P_SRC, functions=None, with_cuda=True,
        verbose=True, build_directory=tempfile.mkdtemp(prefix="okc_altb1p_"), extra_cuda_cflags=ALTB1P_FLAGS,
    )
    return ext
_build_async('altb1p', _build_altb1p)
def _altb1p_ok(cfg, data) -> bool:
    return (cfg["batch"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and cfg["page_size"] == 1 and cfg["q_len"] in (1, 8) and cfg["window"] == 2048 and cfg["rope_theta"] != 0.0
            and data["page_table"].shape[1] >= 2048 + cfg["q_len"])
def _altb1p_forward(data, cfg) -> torch.Tensor:
    length = cfg["q_len"]
    qkv = data["qkv"].view(length, -1)
    device = qkv.device
    invf = _inv_freq(cfg["rope_theta"], cfg["head_dim"], device)
    out = torch.empty((1, length, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16, device=device)
    _altb1p_ext.launch(
        qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], invf, out, length, cfg["num_q_heads"], cfg["num_kv_heads"],
        cfg["page_size"].bit_length() - 1, cfg["window"], 1, cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, RMS_EPS,
    )
    return out
def _altb1p_set_dbg(t: torch.Tensor) -> None:
    _altb1p_ext.set_dbg(t)
def _altb1p_warm():
    if not torch.cuda.is_available():
        return
    _altb1p_ext.init_attrs()
    device = torch.device("cuda")
    for length in (1, 8):
        hq, hkv, d, seq = 16, 2, 64, 4096
        rows = seq + length
        qkv = torch.randn((1, length, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((rows, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((rows, 1, hkv, d), device=device).to(FP8)
        table = torch.arange(rows, dtype=torch.int32, device=device).view(1, rows)
        pos = torch.arange(seq, seq + length, dtype=torch.int64, device=device)
        data = {
            "qkv": qkv, "positions": pos, "cache_loc": pos.clone(),
            "cache_seqlens": torch.full((1,), seq + length, dtype=torch.int32, device=device),
            "cu_seqlens_q": torch.arange(0, length + 1, length, dtype=torch.int32, device=device), "scheduler_metadata": None,
            "k_cache": kc, "v_cache": vc, "k_scale": torch.tensor(1.0, device=device), "v_scale": torch.tensor(1.0, device=device),
            "page_table": table, "seq_lens": torch.full((1,), seq, dtype=torch.int32, device=device),
            "config": {"batch": 1, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d, "page_size": 1,
                       "window": 2048, "rope_theta": 500000.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
        }
        o = _altb1p_forward(data, data["config"])
        torch.cuda.synchronize()



_ext = _build_join('c3cs')
_warm_cuda()
_ext_c4 = _build_join('c4l1')
_c4_warm()
_ext_c4l8 = _build_join('c4l8')
_c4_l8_warm()
_wl8_ext = _build_join('wl8')
PUB_MOD = _build_join('pub')
_altb1p_ext = _build_join('altb1p')
_altb1p_warm()
_wl8_warm()
















C5_NPW = 4            
C5_STAGES = 5      
C5_PLA = 2            
C5_ABL = 0            
C5_MIN_CTX = 32768   
C5_MIN_BATCH = 9     
C5_DIAG = 0          
C5_TAG = "v4w4s5p2_fx_pp_md_rs_smr56x224_sp0mpl_fp8pvg5_r45sgo_pin_mdw_vl_t1_dt1p2"
C5_SNAP = 1          
C5_PCOST = 2         
C5_FMNMX = 1        
C5_MERGE_ROWS = 0      
C5_PP = 1             
C5_PP_BASE = 3
C5_PP_N = 2
C5_MERGE_DSL = 1     
C5_ROWSUM_TC = 1       
C5_SMR_DEC = 56
C5_SMR_INC = 224
C5_ORDER = 3        
C5_PVEND = 1        
C5_SPEC = 0          
C5_TAU = 12            
C5_CVH = 1            
C5_PPIN = 1          
C5_FP8PV = 1         
C5_POFF = 8.0        
C5_PLAG = 2          
C5_FARR = 128        
C5_MAXPRE = 1        
C5_PPPIN = 1         
C5_GAM = 3           
C5_TPO = 0           
C5_PTR = 1           


import cuda.bindings.driver as _c5_cuda  
import cutlass  
import cutlass.cute as cute  
import cutlass.torch as cutlass_torch  
import cutlass.utils.hopper_helpers as _c5_sm90  
from cutlass import Float16, Float32, Float8E4M3FN, Int32, Int64, Uint32, Uint8  
from cutlass.cute.nvgpu import warpgroup as _c5_wg  
from cutlass.cute.nvgpu.common import OperandMajorMode as _c5_Major  
from cutlass.cute.runtime import make_ptr as _c5_make_ptr  


C5_SKEYS = 128
C5_ROWB = 128
C5_POOL = C5_SKEYS * C5_ROWB                 
C5_UNIT = 128                                
C5_MAXB = 256
C5_NCW = 8                                   
C5_NT = 32 * (C5_NPW + C5_NCW)
C5_NW = C5_NPW + C5_NCW
C5_RPW = C5_SKEYS // C5_NPW                  
C5_NQ = (C5_RPW + 31) // 32                  
C5_NI = C5_RPW // 4                          
C5_TILE = C5_UNIT * 128                      
C5_ONES_B = 8 * C5_UNIT * 2                  
assert C5_NPW in (4, 8) and C5_NT <= 1024 and C5_MAXB <= C5_NT
assert (C5_SMR_DEC == 0) == (C5_SMR_INC == 0) and (C5_SMR_DEC == 0 or (C5_NPW == 4 and 128 * C5_SMR_DEC + 256 * C5_SMR_INC <= 64512)
        or (C5_NPW == 8 and 256 * (C5_SMR_DEC + C5_SMR_INC) <= 65536))   
assert not C5_SPEC or C5_ROWSUM_TC, 'SPEC needs the row sums on the tensor core'
C5_OFF_K = 0                                                   
C5_OFF_V = C5_STAGES * C5_POOL                                 
C5_OFF_VT = 2 * C5_STAGES * C5_POOL                            
C5_OFF_Q = C5_OFF_VT + 2 * C5_TILE                             
C5_OFF_ONES = C5_OFF_Q + 2 * 64 * 64                           
C5_OFF_PS = C5_OFF_ONES + (2 * C5_ONES_B if C5_ROWSUM_TC else 0)    
C5_OFF_WSUM = C5_OFF_PS + 4 * (C5_MAXB + 1)                    
C5_OFF_MBAR = (C5_OFF_WSUM + 4 * 32 + 15) // 16 * 16           
C5_NMBAR = 2 * C5_STAGES
C5_SMEM = C5_OFF_MBAR + 8 * C5_NMBAR + 16 + 1024               
assert C5_SMEM <= 227 * 1024, f"smem {C5_SMEM}"
C5_FULL_COUNT = 32 * C5_NPW                 
C5_EMPTY_COUNT = 2                          
C5_NACC_S = 64                              
C5_NACC_O = 32
C5_MASK_BIG = 3.0e38


def _c5_set_geometry(fp8pv=None, spec=None, tpo=None, abl=None, inc=None, dec=None, plag=None, tau=None, poff=None, farr=None, maxpre=None, pppin=None, gam=None, order=None):
    g = globals()
    for k, v in (("C5_FP8PV", fp8pv), ("C5_SPEC", spec), ("C5_TPO", tpo), ("C5_ABL", abl), ("C5_SMR_INC", inc), ("C5_SMR_DEC", dec),
                 ("C5_PLAG", plag), ("C5_TAU", tau), ("C5_FARR", farr), ("C5_MAXPRE", maxpre), ("C5_PPPIN", pppin), ("C5_GAM", gam), ("C5_ORDER", order)):
        if v is not None:
            g[k] = int(v)
    if poff is not None:
        g["C5_POFF"] = float(poff)
    g["C5_PTR"] = 1 if (g["C5_FP8PV"] or g["C5_TPO"]) else 0
    g["C5_FULL_COUNT"] = (4 if (g["C5_PTR"] and g["C5_FARR"] == 4) else 32 * C5_NPW)
    assert (g["C5_SMR_DEC"] == 0) == (g["C5_SMR_INC"] == 0)
    assert g["C5_SMR_DEC"] == 0 or 128 * g["C5_SMR_DEC"] + 256 * g["C5_SMR_INC"] <= 64512, "the setmaxnreg pool"
    assert not g["C5_SPEC"] or C5_ROWSUM_TC, "SPEC needs the row sums on the tensor core"
    assert 1 <= g["C5_PLAG"] <= C5_STAGES - 2, "the lag leaves two landed stages ahead of the consumer"
    assert g["C5_ORDER"] != 3 or (g["C5_FP8PV"] and not g["C5_SPEC"] and C5_ROWSUM_TC and g["C5_MAXPRE"] and g["C5_PPPIN"] and C5_PVEND), "ORDER 3 = the fp8 PV path with the exact max, the tensor-core row sums and the pinned ping-pong wait"
    assert not g["C5_FP8PV"] or not g["C5_SPEC"] or g["C5_POFF"] + g["C5_TAU"] <= 8.0, "e4m3 range: POFF + TAU <= 8"
    return {k: g[k] for k in ("C5_FP8PV", "C5_SPEC", "C5_TPO", "C5_PTR", "C5_ABL", "C5_SMR_INC", "C5_SMR_DEC", "C5_PLAG", "C5_TAU", "C5_POFF", "C5_FARR", "C5_MAXPRE", "C5_PPPIN", "C5_GAM", "C5_ORDER", "C5_FULL_COUNT", "C5_NT", "C5_SMEM")}

_c5_set_geometry()


def _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0):
    _c5_wg.fence()
    atom = cute.make_mma_atom(tiled_qk.op)
    atom.set(_c5_wg.Field.ACCUMULATE, False)
    for kq in range(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq], tSrK[None, None, kb0 + kq], acc_S)
        atom.set(_c5_wg.Field.ACCUMULATE, True)
    _c5_wg.commit_group()

def _c5_issue_pv(acc_O, tiled_pv, tOrP_b, tOrV, rs=None):
    _c5_wg.fence()
    atom = cute.make_mma_atom(tiled_pv.op)
    atom.set(_c5_wg.Field.ACCUMULATE, True)
    for kk in range(C5_UNIT // (32 if C5_FP8PV else 16)):
        cute.gemm(atom, acc_O, tOrP_b[None, None, kk], tOrV[None, None, kk], acc_O)
    if rs is not None:
        
        acc_L, tiled_l, tOrOnes = rs
        atom_l = cute.make_mma_atom(tiled_l.op)
        atom_l.set(_c5_wg.Field.ACCUMULATE, True)
        for kk in range(C5_UNIT // (32 if C5_FP8PV else 16)):
            cute.gemm(atom_l, acc_L, tOrP_b[None, None, kk], tOrOnes[None, None, kk], acc_L)
    _c5_wg.commit_group()

def _c5_fmax(a, b):
    if C5_FMNMX:
        return cute.arch.fmax(a, b)
    return cutlass.max(a, b)
def _c5_tree_fmax(vals):
    vals = list(vals)
    while len(vals) > 1:
        nxt = [cute.arch.fmax(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _c5_pp_wait(tok):
    
    if cutlass.const_expr(C5_PP):
        cute.arch.barrier(barrier_id=C5_PP_BASE + tok, number_of_threads=256)


def _c5_pp_pass(tok, dep=None):
    
    if cutlass.const_expr(C5_PP):
        if dep is None:
            cute.arch.barrier_arrive(barrier_id=C5_PP_BASE + ((tok + 1) % C5_PP_N), number_of_threads=256, aligned=False)
        else:
            cute.arch.barrier_arrive(barrier_id=C5_PP_BASE + ((tok + 1) % C5_PP_N) + dep, number_of_threads=256, aligned=False)


def _c5_pp_wait_pin(tok, pz):
    
    if cutlass.const_expr(C5_PP):
        z = cute.arch.inline_ptx("{ bar.sync {$r0}, 256; ld.shared.b32 {$w0}, [{$r1}]; }", write_only_types=[Int32],
                                 read_only_args=[Int32(C5_PP_BASE + tok), pz])
        return z.to(Float32)
    return Float32(0.0)


def _c5_pin_dep(tOrP32):
    
    if C5_PPIN:
        return cute.arch.inline_ptx("shr.u32 {$w0}, {$r0}, 31;", write_only_types=[Int32],
                                    read_only_args=[tOrP32[(C5_NACC_S // 4 if C5_FP8PV else C5_NACC_S // 2) - 1]])
    return None


def _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, masked, dlim, tok, pz=None):
    
    if cutlass.const_expr(not C5_MAXPRE):
        _c5_pp_wait(tok)
    mx = [m0, m1]
    s = [None] * C5_NACC_S
    for i in range(C5_NACC_S):
        v = acc_S[i]
        if masked:
            col = 8 * (i // 4) + 2 * (lane % 4) + (i & 1)
            bad = ((col - dlim) >> 31) + 1          
            v = v - bad.to(Float32) * C5_MASK_BIG
        s[i] = v
    
    for r in range(2):
        vals = [s[i] for i in range(C5_NACC_S) if ((i >> 1) & 1) == r]
        while len(vals) > 1:
            nxt = [_c5_fmax(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)]
            if len(vals) % 2:
                nxt.append(vals[-1])
            vals = nxt
        mx[r] = _c5_fmax(mx[r], vals[0])
    for r in range(2):
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 1))
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 2))
    a0 = cute.arch.exp2((m0 - mx[0]) * scale_log2)
    a1 = cute.arch.exp2((m1 - mx[1]) * scale_log2)
    ms = [mx[0] * scale_log2, mx[1] * scale_log2]
    if cutlass.const_expr(C5_MAXPRE):
        if cutlass.const_expr(C5_PPPIN):
            ppz = _c5_pp_wait_pin(tok, pz)
            ms = [ms[0] + ppz, ms[1] + ppz]
        else:
            _c5_pp_wait(tok)
    ssum = [[Float32(0.0), Float32(0.0)], [Float32(0.0), Float32(0.0)]]   
    if cutlass.const_expr(C5_FP8PV):
        msf = [ms[0] - Float32(C5_POFF), ms[1] - Float32(C5_POFF)]
        for m in range(C5_NACC_S // 4):
            b = 16 * (m // 4) + 8 * ((m % 4) >> 1) + 2 * (m & 1)
            r = (b >> 1) & 1
            pv = [cute.arch.exp2(s[b + k] * scale_log2 - msf[r]) for k in (0, 1, 4, 5)]
            tOrP32[m] = cute.arch.inline_ptx(
                "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
                write_only_types=[Uint32], read_only_args=[pv[0], pv[1], pv[2], pv[3]])
    else:
        for j in range(C5_NACC_S // 2):
            i = 2 * j
            r = (i >> 1) & 1
            p_lo = cute.arch.exp2(s[i] * scale_log2 - ms[r])
            p_hi = cute.arch.exp2(s[i + 1] * scale_log2 - ms[r])
            if not C5_ROWSUM_TC:
                ssum[r][j & 1] = ssum[r][j & 1] + (p_lo + p_hi)
            tOrP32[j] = cute.arch.inline_ptx("cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                             read_only_args=[p_hi, p_lo])
    if not C5_ROWSUM_TC:
        l0 = l0 * a0 + (ssum[0][0] + ssum[0][1])
        l1 = l1 * a1 + (ssum[1][0] + ssum[1][1])
    _c5_pp_pass(tok, _c5_pin_dep(tOrP32))
    return mx[0], mx[1], l0, l1, a0, a1


def _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, masked, dlim, tok):
    
    _c5_pp_wait(tok)
    s = [None] * C5_NACC_S
    for i in range(C5_NACC_S):
        v = acc_S[i]
        if masked:
            col = 8 * (i // 4) + 2 * (lane % 4) + (i & 1)
            bad = ((col - dlim) >> 31) + 1          
            v = v - bad.to(Float32) * C5_MASK_BIG
            acc_S[i] = v
        s[i] = v
    ms_old = [m0 * scale_log2, m1 * scale_log2]
    if cutlass.const_expr(C5_FP8PV):
        msf = [ms_old[0] - Float32(C5_POFF), ms_old[1] - Float32(C5_POFF)]
        for m in range(C5_NACC_S // 4):
            b = 16 * (m // 4) + 8 * ((m % 4) >> 1) + 2 * (m & 1)
            r = (b >> 1) & 1
            pv = [cute.arch.exp2(s[b + k] * scale_log2 - msf[r]) for k in (0, 1, 4, 5)]
            tOrP32[m] = cute.arch.inline_ptx(
                "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
                write_only_types=[Uint32], read_only_args=[pv[0], pv[1], pv[2], pv[3]])
    else:
        for j in range(C5_NACC_S // 2):
            i = 2 * j
            r = (i >> 1) & 1
            p_lo = cute.arch.exp2(s[i] * scale_log2 - ms_old[r])
            p_hi = cute.arch.exp2(s[i + 1] * scale_log2 - ms_old[r])
            tOrP32[j] = cute.arch.inline_ptx("cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                             read_only_args=[p_hi, p_lo])
    mx = [m0, m1]
    for r in range(2):
        vals = [s[i] for i in range(C5_NACC_S) if ((i >> 1) & 1) == r]
        mx[r] = _c5_fmax(mx[r], _c5_tree_fmax(vals))
    for r in range(2):
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 1))
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 2))
    grow = _c5_fmax(mx[0] - m0, mx[1] - m1) * scale_log2       
    need = cute.arch.vote_any_sync(grow > Float32(C5_TAU))
    _c5_pp_pass(tok, _c5_pin_dep(tOrP32))
    return mx[0], mx[1], need


def _c5_spec_recompute(acc_S, tOrP32, mx0, mx1, scale_log2):
    
    ms = [mx0 * scale_log2, mx1 * scale_log2]
    if cutlass.const_expr(C5_FP8PV):
        msf = [ms[0] - Float32(C5_POFF), ms[1] - Float32(C5_POFF)]
        for m in range(C5_NACC_S // 4):
            b = 16 * (m // 4) + 8 * ((m % 4) >> 1) + 2 * (m & 1)
            r = (b >> 1) & 1
            pv = [cute.arch.exp2(acc_S[b + k] * scale_log2 - msf[r]) for k in (0, 1, 4, 5)]
            tOrP32[m] = cute.arch.inline_ptx(
                "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
                write_only_types=[Uint32], read_only_args=[pv[0], pv[1], pv[2], pv[3]])
    else:
        for j in range(C5_NACC_S // 2):
            i = 2 * j
            r = (i >> 1) & 1
            p_lo = cute.arch.exp2(acc_S[i] * scale_log2 - ms[r])
            p_hi = cute.arch.exp2(acc_S[i + 1] * scale_log2 - ms[r])
            tOrP32[j] = cute.arch.inline_ptx("cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                             read_only_args=[p_hi, p_lo])


def _c5_stage_tail(acc_S, tOrP32, acc_O, acc_L, lane, scale_log2, m0, m1, masked, dlim, tok, pz, wt, mb_empty):
    
    mx = [m0, m1]
    s = [None] * C5_NACC_S
    for i in range(C5_NACC_S):
        v = acc_S[i]
        if masked:
            col = 8 * (i // 4) + 2 * (lane % 4) + (i & 1)
            bad = ((col - dlim) >> 31) + 1
            v = v - bad.to(Float32) * C5_MASK_BIG
        s[i] = v
    for r in range(2):
        vals = [s[i] for i in range(C5_NACC_S) if ((i >> 1) & 1) == r]
        while len(vals) > 1:
            nxt = [_c5_fmax(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)]
            if len(vals) % 2:
                nxt.append(vals[-1])
            vals = nxt
        mx[r] = _c5_fmax(mx[r], vals[0])
    for r in range(2):
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 1))
        mx[r] = _c5_fmax(mx[r], cute.arch.shuffle_sync(mx[r], lane ^ 2))
    a0 = cute.arch.exp2((m0 - mx[0]) * scale_log2)
    a1 = cute.arch.exp2((m1 - mx[1]) * scale_log2)
    ms = [mx[0] * scale_log2, mx[1] * scale_log2]
    _c5_wg.wait_group(0)
    cute.arch.inline_ptx("{ .reg .pred pe; setp.eq.s32 pe, {$r0}, 0; @pe mbarrier.arrive.shared::cta.b64 _, [{$r1}]; }",
                         read_only_args=[wt, mb_empty])
    _c5_rescale_o(acc_O, a0, a1, acc_L)
    ppz = _c5_pp_wait_pin(tok, pz)
    ms = [ms[0] + ppz, ms[1] + ppz]
    msf = [ms[0] - Float32(C5_POFF), ms[1] - Float32(C5_POFF)]
    for m in range(C5_NACC_S // 4):
        b = 16 * (m // 4) + 8 * ((m % 4) >> 1) + 2 * (m & 1)
        r = (b >> 1) & 1
        pv = [cute.arch.exp2(s[b + k] * scale_log2 - msf[r]) for k in (0, 1, 4, 5)]
        tOrP32[m] = cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
            write_only_types=[Uint32], read_only_args=[pv[0], pv[1], pv[2], pv[3]])
    _c5_pp_pass(tok, _c5_pin_dep(tOrP32))
    return mx[0], mx[1]


def _c5_rescale_o(acc_O, a0, a1, acc_L=None):
    aa = (a0, a1)
    for i in range(C5_NACC_O):
        acc_O[i] = acc_O[i] * aa[(i >> 1) & 1]
    if acc_L is not None:
        for i in range(4):
            acc_L[i] = acc_L[i] * aa[(i >> 1) & 1]


def _c5_cvt_store(src32, dst32_a, dst32_b):
    
    w0, w1, w2, w3 = cute.arch.inline_ptx("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                          write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[src32])
    _c5_cvt_store_w((w0, w1, w2, w3), dst32_a, dst32_b)


def _c5_cvt_store_w(ws, dst32_a, dst32_b):
    
    outs = []
    for w in ws:
        lo, hi = cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; cvt.rn.f16x2.e4m3x2 {$w0}, lo; cvt.rn.f16x2.e4m3x2 {$w1}, hi; }",
            write_only_types=[Uint32, Uint32], read_only_args=[w])
        outs.append(lo)
        outs.append(hi)
    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[dst32_a, outs[0], outs[1], outs[2], outs[3]])
    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[dst32_b, outs[4], outs[5], outs[6], outs[7]])


def _c5_convert_stage(vrows32, src4, dst8, cw):
    
    if cutlass.const_expr(C5_ABL in (0, 3)):
        if C5_CVH:
            ws = []
            for q in range(4):
                ws.append(cute.arch.inline_ptx("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                               write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[vrows32 + src4[q]]))
            for q in range(4):
                _c5_cvt_store_w(ws[q], dst8[2 * q], dst8[2 * q + 1])
        else:
            for q in range(4):
                _c5_cvt_store(vrows32 + src4[q], dst8[2 * q], dst8[2 * q + 1])
        cute.arch.fence_view_async_shared()
    cute.arch.barrier(barrier_id=1 + cw, number_of_threads=128)


_C5_VT_PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]       


def _c5_vt_units(pw):
    
    return [_C5_VT_PAIRS[k] for k in range(pw, 28, 4)], [pw, pw + 4]


def _c5_ldsm2t(addr):
    return cute.arch.inline_ptx("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{$w0}, {$w1}}, [{$r0}];",
                                write_only_types=[Uint32, Uint32], read_only_args=[addr])


def _c5_prmt_lo(a, b):
    return cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x6420;", write_only_types=[Uint32], read_only_args=[a, b])


def _c5_prmt_hi(a, b):
    return cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x7531;", write_only_types=[Uint32], read_only_args=[a, b])


def _c5_stsm2(addr, a, b):
    cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x2.shared.b16 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


def _c5_vt_xpose_units(base, x4, pairs, diags):
    
    for (I, J) in pairs:
        aIJ = base + (I * 2048 + (x4 ^ (J << 4)))
        aJI = base + (J * 2048 + (x4 ^ (I << 4)))
        r0, r1 = _c5_ldsm2t(aIJ)
        r2, r3 = _c5_ldsm2t(aJI)
        p0 = _c5_prmt_lo(r0, r1)
        p1 = _c5_prmt_hi(r0, r1)
        p2 = _c5_prmt_lo(r2, r3)
        p3 = _c5_prmt_hi(r2, r3)
        _c5_stsm2(aJI, p0, p1)
        _c5_stsm2(aIJ, p2, p3)
    for I in diags:
        aII = base + (I * 2048 + (x4 ^ (I << 4)))
        r0, r1 = _c5_ldsm2t(aII)
        p0 = _c5_prmt_lo(r0, r1)
        p1 = _c5_prmt_hi(r0, r1)
        _c5_stsm2(aII, p0, p1)


def _c5_cp_wait1():
    cute.arch.cp_async_wait_group(1)

def _c5_cp_wait0():
    cute.arch.cp_async_wait_group(0)


def _c5_vt_xpose_w(base, x4, pwc):
    
    pairs, diags = _c5_vt_units(pwc)
    _c5_vt_xpose_units(base, x4, pairs, diags)


@cute.kernel
def c5_l8_kernel(q8: cute.Pointer, seq: cute.Pointer, tab: cute.Pointer, kc: cute.Pointer, vc: cute.Pointer,
                 kscale: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer, wacc: cute.Pointer,
                 B: Int32, G: Int32, HQ: Int32, HKV: Int32, tstride: Int32, ps: Int32, scale_base: Float32):
    cute.arch.griddepcontrol_wait()          
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    ci, pair, _ = cute.arch.block_idx()
    L = Int32(8)

    smem_u8 = cute.arch.get_dyn_smem(Uint8, alignment=1024)
    base32 = smem_u8.toint()
    Ps = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_PS, dtype=Int32), cute.make_layout(C5_MAXB + 1))
    wsum = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_WSUM, dtype=Int32), cute.make_layout(32))
    mbar = cute.recast_ptr(smem_u8 + C5_OFF_MBAR, dtype=Int64)
    MB_FULL = 0
    MB_EMPTY = C5_STAGES

    if tidx == 0:
        for s in cutlass.range_constexpr(C5_STAGES):
            cute.arch.mbarrier_init(mbar + (MB_FULL + s), C5_FULL_COUNT)
            cute.arch.mbarrier_init(mbar + (MB_EMPTY + s), C5_EMPTY_COUNT)
        cute.arch.mbarrier_init_fence()

    
    ln = Int32(0)
    if tidx < B:
        ln = ((cute.arch.load(seq + tidx, Int32) + L + 127) >> 7) << 7      
    x = ln
    for o in (1, 2, 4, 8, 16):
        y = cute.arch.shuffle_sync_up(x, o)
        if lane >= o:
            x = x + y
    if lane == 31:
        wsum[warp] = x
    cute.arch.sync_threads()
    tot = Int32(0)
    woff = Int32(0)
    for w in cutlass.range_constexpr(C5_NW):
        v = wsum[w]
        tot = tot + v
        if w < warp:
            woff = woff + v
    if tidx < B:
        Ps[tidx] = woff + x - ln
    if tidx == 0:
        Ps[B] = tot
    cute.arch.sync_threads()
    T = tot >> 7                                   
    Gd = cutlass.min(G, T)
    if cutlass.const_expr(C5_MERGE_DSL):
        cute.arch.griddepcontrol_launch_dependents()     
    scale_log2 = scale_base * cute.arch.load(kscale, Float32)

    if ci < Gd:
        CTc = T + C5_PCOST * B
        kbeg = Int32(0)
        kend = Int32(0)
        for cc in cutlass.range_constexpr(2):
            xc = (((ci + cc).to(Int64) * CTc.to(Int64)) // Gd.to(Int64)).to(Int32)
            lo = Int32(0)
            hi = B
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if (Ps[mid] >> 7) + C5_PCOST * mid <= xc:
                    lo = mid
                else:
                    hi = mid
            p0 = Ps[lo] >> 7
            p1 = Ps[lo + 1] >> 7
            uc = cutlass.max(p0, xc - C5_PCOST * (lo + 1))
            if p1 - p0 > 2 * C5_SNAP:
                dlo = uc - p0
                dhi = p1 - uc
                if dlo > 0:
                    if dlo <= C5_SNAP:
                        uc = p0
                if dhi <= C5_SNAP:
                    uc = p1
            if cutlass.const_expr(cc == 0):
                kbeg = uc << 7
            else:
                kend = uc << 7
        lo = Int32(0)
        hi = B
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if Ps[mid] <= kbeg:
                lo = mid
            else:
                hi = mid
        b = lo

        gs = Int32(0)          
        slot = Int32(0)
        phase = Int32(0)
        kaddr = kc.toint() + (pair * 128).to(Int64)
        vaddr = vc.toint() + (pair * 128).to(Int64)
        pscale = (Int32(1) << ps).to(Int64)
        pmask = (Int32(1) << ps) - 1
        row_bytes = (HKV * 64).to(Int64)

        if warp < C5_NPW:
            
            if cutlass.const_expr(C5_SMR_DEC):
                cute.arch.setmaxregister_decrease(C5_SMR_DEC)
            pw = warp
            ch = lane % 8
            r0 = lane // 8
            wbase = pw * (C5_RPW * C5_ROWB)
            dst_e = r0 * C5_ROWB + ((ch ^ r0) << 4)
            dst_o = (r0 + 4) * C5_ROWB + ((ch ^ (r0 + 4)) << 4)
            kaddr_c = kaddr + (ch * 16).to(Int64)
            vaddr_c = vaddr + (ch * 16).to(Int64)
            pscale32 = Int32(1) << ps
            row_bytes32 = HKV * 64
            pq = cute.make_rmem_tensor((C5_PLA, C5_NQ), Int32)
            tmax = tstride - 1
            pslot = Int32(0)
            while b < B and Ps[b] < kend:
                seq_b = cute.arch.load(seq + b, Int32)
                Pb = Ps[b]
                Pb1 = Ps[b + 1]
                klo = cutlass.max(kbeg, Pb) - Pb
                khi = cutlass.min(cutlass.min(kend, Pb1) - Pb, seq_b + L)     
                nst = (khi - klo + C5_SKEYS - 1) // C5_SKEYS
                tabb = tab + (b * tstride)
                for k in cutlass.range_constexpr(C5_PLA):
                    tq0 = klo + k * C5_SKEYS + pw * C5_RPW + lane
                    for q in cutlass.range_constexpr(C5_NQ):
                        t = cutlass.max(cutlass.min(tq0 + q * 32, khi - 1), 0)
                        pq[k, q] = cute.arch.load(tabb + cutlass.min(t >> ps, tmax), Int32)
                for s in cutlass.range(nst, unroll=1):
                    if gs >= C5_STAGES:
                        cute.arch.mbarrier_wait(mbar + (MB_EMPTY + slot), phase ^ 1)
                    kdst = base32 + C5_OFF_K + slot * C5_POOL + wbase
                    vdst = base32 + C5_OFF_V + slot * C5_POOL + wbase
                    t0 = klo + s * C5_SKEYS
                    for i in cutlass.range_constexpr(C5_NI):
                        j = r0 + 4 * i
                        kk = pw * C5_RPW + j
                        pid = cute.arch.shuffle_sync(pq[0, j // 32], j % 32)
                        key = t0 + kk
                        doff = (dst_e, dst_o)[i % 2] + (i // 2) * (8 * C5_ROWB)
                        if cutlass.const_expr(C5_GAM & 5):
                            rowi32 = pid * pscale32 + (key & pmask)
                            if cutlass.const_expr(C5_GAM & 1):
                                ksrc = cute.arch.inline_ptx("mad.wide.u32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Int64],
                                                            read_only_args=[rowi32, row_bytes32, kaddr_c])
                                vsrc = cute.arch.inline_ptx("mad.wide.u32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Int64],
                                                            read_only_args=[rowi32, row_bytes32, vaddr_c])
                            else:
                                prod = rowi32.to(Int64) * row_bytes32.to(Int64)
                                ksrc = kaddr_c + prod
                                vsrc = vaddr_c + prod
                        else:
                            rowi = pid.to(Int64) * pscale + (key & pmask).to(Int64)
                            goff = rowi * row_bytes + (ch * 16).to(Int64)
                            ksrc = kaddr + goff
                            vsrc = vaddr + goff
                        if cutlass.const_expr(C5_ABL == 5):
                            if s < C5_STAGES:
                                    cute.arch.inline_ptx("{ .reg .pred pz; setp.ge.s32 pz, {$r0}, {$r1}; cp.async.cg.shared.global [{$r2}], [{$r3}], 16, pz; cp.async.cg.shared.global [{$r4}], [{$r5}], 16, pz; }",
                                                         read_only_args=[key, khi, kdst + doff, ksrc, vdst + doff, vsrc])
                        elif cutlass.const_expr(C5_ABL != 3):
                            if cutlass.const_expr(C5_GAM & 2):
                                cute.arch.inline_ptx("{ .reg .pred pz; setp.ge.s32 pz, {$r0}, {$r1}; cp.async.cg.shared.global [{$r2}], [{$r3}], 16, pz; cp.async.cg.shared.global [{$r4}], [{$r5}], 16, pz; }",
                                                     read_only_args=[key, khi, kdst + doff, ksrc, vdst + doff, vsrc])
                            else:
                                srcsize = cutlass.max(cutlass.min(khi - key, 1), 0) * 16
                                cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
                                                     read_only_args=[kdst + doff, ksrc, srcsize])
                                cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
                                                     read_only_args=[vdst + doff, vsrc, srcsize])
                    if cutlass.const_expr(C5_PTR):
                        cute.arch.cp_async_commit_group()
                        if gs >= C5_PLAG:
                            cute.arch.cp_async_wait_group(C5_PLAG)
                            pslot = slot + (C5_STAGES - C5_PLAG)
                            if pslot >= C5_STAGES:
                                pslot = pslot - C5_STAGES
                            cute.arch.barrier(barrier_id=5, number_of_threads=128)
                            vtb = base32 + C5_OFF_V + pslot * C5_POOL + (lane & 15) * C5_ROWB
                            vtx = (lane & 7) << 4
                            if pw == 0:
                                _c5_vt_xpose_w(vtb, vtx, 0)
                            else:
                                if pw == 1:
                                    _c5_vt_xpose_w(vtb, vtx, 1)
                                else:
                                    if pw == 2:
                                        _c5_vt_xpose_w(vtb, vtx, 2)
                                    else:
                                        _c5_vt_xpose_w(vtb, vtx, 3)
                            cute.arch.fence_view_async_shared()
                            if cutlass.const_expr(C5_FARR == 4):
                                cute.arch.inline_ptx("bar.warp.sync {$r0};", read_only_args=[Uint32(0xFFFFFFFF)])
                                if lane == 0:
                                    cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                            else:
                                cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                    else:
                        cute.arch.cp_async_mbarrier_arrive_noinc(mbar + (MB_FULL + slot))
                    for k in cutlass.range_constexpr(C5_PLA - 1):
                        for q in cutlass.range_constexpr(C5_NQ):
                            pq[k, q] = pq[k + 1, q]
                    tq0 = klo + (s + C5_PLA) * C5_SKEYS + pw * C5_RPW + lane
                    for q in cutlass.range_constexpr(C5_NQ):
                        t = cutlass.max(cutlass.min(tq0 + q * 32, khi - 1), 0)
                        pq[C5_PLA - 1, q] = cute.arch.load(tabb + cutlass.min(t >> ps, tmax), Int32)
                    gs = gs + 1
                    slot = slot + 1
                    if slot == C5_STAGES:
                        slot = Int32(0)
                        phase = phase ^ 1
                b = b + 1
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(C5_PTR):
                if cutlass.const_expr(0 < C5_PLAG):
                    if gs - C5_PLAG + 0 >= 0:
                        pslot = slot + (C5_STAGES - C5_PLAG + 0)
                        if pslot >= C5_STAGES:
                            pslot = pslot - C5_STAGES
                        cute.arch.barrier(barrier_id=5, number_of_threads=128)
                        vtb = base32 + C5_OFF_V + pslot * C5_POOL + (lane & 15) * C5_ROWB
                        vtx = (lane & 7) << 4
                        if pw == 0:
                            _c5_vt_xpose_w(vtb, vtx, 0)
                        else:
                            if pw == 1:
                                _c5_vt_xpose_w(vtb, vtx, 1)
                            else:
                                if pw == 2:
                                    _c5_vt_xpose_w(vtb, vtx, 2)
                                else:
                                    _c5_vt_xpose_w(vtb, vtx, 3)
                        cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(C5_FARR == 4):
                            cute.arch.inline_ptx("bar.warp.sync {$r0};", read_only_args=[Uint32(0xFFFFFFFF)])
                            if lane == 0:
                                cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                        else:
                            cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                if cutlass.const_expr(1 < C5_PLAG):
                    if gs - C5_PLAG + 1 >= 0:
                        pslot = slot + (C5_STAGES - C5_PLAG + 1)
                        if pslot >= C5_STAGES:
                            pslot = pslot - C5_STAGES
                        cute.arch.barrier(barrier_id=5, number_of_threads=128)
                        vtb = base32 + C5_OFF_V + pslot * C5_POOL + (lane & 15) * C5_ROWB
                        vtx = (lane & 7) << 4
                        if pw == 0:
                            _c5_vt_xpose_w(vtb, vtx, 0)
                        else:
                            if pw == 1:
                                _c5_vt_xpose_w(vtb, vtx, 1)
                            else:
                                if pw == 2:
                                    _c5_vt_xpose_w(vtb, vtx, 2)
                                else:
                                    _c5_vt_xpose_w(vtb, vtx, 3)
                        cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(C5_FARR == 4):
                            cute.arch.inline_ptx("bar.warp.sync {$r0};", read_only_args=[Uint32(0xFFFFFFFF)])
                            if lane == 0:
                                cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                        else:
                            cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                if cutlass.const_expr(2 < C5_PLAG):
                    if gs - C5_PLAG + 2 >= 0:
                        pslot = slot + (C5_STAGES - C5_PLAG + 2)
                        if pslot >= C5_STAGES:
                            pslot = pslot - C5_STAGES
                        cute.arch.barrier(barrier_id=5, number_of_threads=128)
                        vtb = base32 + C5_OFF_V + pslot * C5_POOL + (lane & 15) * C5_ROWB
                        vtx = (lane & 7) << 4
                        if pw == 0:
                            _c5_vt_xpose_w(vtb, vtx, 0)
                        else:
                            if pw == 1:
                                _c5_vt_xpose_w(vtb, vtx, 1)
                            else:
                                if pw == 2:
                                    _c5_vt_xpose_w(vtb, vtx, 2)
                                else:
                                    _c5_vt_xpose_w(vtb, vtx, 3)
                        cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(C5_FARR == 4):
                            cute.arch.inline_ptx("bar.warp.sync {$r0};", read_only_args=[Uint32(0xFFFFFFFF)])
                            if lane == 0:
                                cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
                        else:
                            cute.arch.mbarrier_arrive(mbar + (MB_FULL + pslot))
        else:
            
            cw = (warp - C5_NPW) // 4
            wt = tidx - 32 * C5_NPW - 128 * cw
            if cutlass.const_expr(C5_SMR_INC):
                cute.arch.setmaxregister_increase(C5_SMR_INC)
            if cutlass.const_expr(C5_PP):
                if cw == C5_PP_N - 1:
                    cute.arch.barrier_arrive(barrier_id=C5_PP_BASE, number_of_threads=256, aligned=False)
            kvh = 2 * pair + cw
            kb0 = cw * 2

            kv_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW128, Float8E4M3FN),
                                           (C5_SKEYS, 128, C5_STAGES), (0, 1, 2))
            sK_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_K, kv_layout.inner, dtype=Float8E4M3FN),
                                      kv_layout.outer)
            q_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW64, Float8E4M3FN),
                                          (64, 64, 2), (0, 1, 2))
            sQ_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_Q, q_layout.inner, dtype=Float8E4M3FN),
                                      q_layout.outer)
            sQ = sQ_all[None, None, cw]
            v_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW128, Float16),
                                          (C5_UNIT, 64, 2), (0, 1, 2))                    
            sV_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_VT, v_layout.inner, dtype=Float16),
                                      v_layout.outer)
            tiled_qk = _c5_sm90.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, _c5_Major.K, _c5_Major.K,
                                                       Float32, (1, 1, 1), (64, C5_UNIT),
                                                       a_source=_c5_wg.OperandSource.SMEM)
            if cutlass.const_expr(C5_FP8PV):
                tiled_pv = _c5_sm90.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, _c5_Major.K, _c5_Major.K,
                                                           Float32, (1, 1, 1), (64, 64),
                                                           a_source=_c5_wg.OperandSource.RMEM)
                vt_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW128, Float8E4M3FN),
                                               (64, C5_SKEYS, 2, C5_STAGES), (0, 1, 2, 3))
                sVT_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_V, vt_layout.inner, dtype=Float8E4M3FN),
                                           vt_layout.outer)
            else:
                tiled_pv = _c5_sm90.make_trivial_tiled_mma(Float16, Float16, _c5_Major.K, _c5_Major.MN,
                                                           Float32, (1, 1, 1), (64, 64),
                                                           a_source=_c5_wg.OperandSource.RMEM)
            thr_qk = tiled_qk.get_slice(wt)
            thr_pv = tiled_pv.get_slice(wt)
            tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
            acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((64, C5_UNIT)), Float32)
            acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((64, 64)), Float32)
            tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((64, C5_UNIT)))
            tOrP32 = cute.recast_tensor(tOrP, Uint32)
            vt_order = cute.make_ordered_layout((64, C5_UNIT), order=(1, 0))
            tOrV = None
            if cutlass.const_expr(not C5_FP8PV):
                tOrV = thr_pv.make_fragment_B(thr_pv.partition_B(cute.composition(sV_all[None, None, cw], vt_order)))
            if cutlass.const_expr(C5_ROWSUM_TC):
                if cutlass.const_expr(C5_FP8PV):
                    ones_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW128, Float8E4M3FN),
                                                     (8, C5_UNIT, 2), (0, 1, 2))
                    sOnes_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_ONES, ones_layout.inner, dtype=Float8E4M3FN),
                                                 ones_layout.outer)
                    tiled_l = _c5_sm90.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, _c5_Major.K, _c5_Major.K,
                                                              Float32, (1, 1, 1), (64, 8),
                                                              a_source=_c5_wg.OperandSource.RMEM)
                else:
                    ones_layout = cute.tile_to_shape(_c5_wg.make_smem_layout_atom(_c5_wg.SmemLayoutAtomKind.K_SW128, Float16),
                                                     (8, C5_UNIT, 2), (0, 1, 2))
                    sOnes_all = cute.make_tensor(cute.recast_ptr(smem_u8 + C5_OFF_ONES, ones_layout.inner, dtype=Float16),
                                                 ones_layout.outer)
                    tiled_l = _c5_sm90.make_trivial_tiled_mma(Float16, Float16, _c5_Major.K, _c5_Major.K,
                                                              Float32, (1, 1, 1), (64, 8),
                                                              a_source=_c5_wg.OperandSource.RMEM)
                thr_l = tiled_l.get_slice(wt)
                tOrOnes = thr_l.make_fragment_B(thr_l.partition_B(sOnes_all[None, None, cw]))
                acc_L = cute.make_rmem_tensor(thr_l.partition_shape_C((64, 8)), Float32)
                rs = (acc_L, tiled_l, tOrOnes)
                
                ones_w = Uint32(0x38383838 if C5_FP8PV else 0x3C003C00)
                cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                     read_only_args=[base32 + C5_OFF_ONES + cw * C5_ONES_B + wt * 16, ones_w, ones_w, ones_w, ones_w])
            else:
                rs = None
                acc_L = None
            
            vsw = wt & 7
            vsrc = [wt * C5_ROWB + (((4 * cw + q) ^ vsw) << 4) for q in range(4)]
            vtile = base32 + C5_OFF_VT + cw * C5_TILE
            vdst = [vtile + wt * 128 + ((c ^ vsw) << 4) for c in range(8)]

            
            qrow = wt // 2
            qhalf = wt % 2
            qsw = (qrow >> 1) & 3
            q_dst0 = base32 + C5_OFF_Q + cw * 4096 + qrow * 64 + (((2 * qhalf) ^ qsw) << 4)
            q_dst1 = base32 + C5_OFF_Q + cw * 4096 + qrow * 64 + (((2 * qhalf + 1) ^ qsw) << 4)
            jtok = lane // 4                  
            piece = Int32(0)
            while b < B and Ps[b] < kend:
                seq_b = cute.arch.load(seq + b, Int32)
                Pb = Ps[b]
                Pb1 = Ps[b + 1]
                klo = cutlass.max(kbeg, Pb) - Pb
                khi = cutlass.min(cutlass.min(kend, Pb1) - Pb, seq_b + L)     
                nst = (khi - klo + C5_SKEYS - 1) // C5_SKEYS
                limt = cutlass.min(khi, seq_b + 1 + jtok)      
                
                qsrc = q8.toint() + (((b * L + (qrow % 8)) * HQ + kvh * 8 + qrow // 8).to(Int64) * 64
                                     + (qhalf * 32).to(Int64))
                qa0, qa1, qa2, qa3 = cute.arch.inline_ptx("ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                                          write_only_types=[Uint32, Uint32, Uint32, Uint32],
                                                          read_only_args=[qsrc])
                qb0, qb1, qb2, qb3 = cute.arch.inline_ptx("ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                                          write_only_types=[Uint32, Uint32, Uint32, Uint32],
                                                          read_only_args=[qsrc + 16])
                cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                     read_only_args=[q_dst0, qa0, qa1, qa2, qa3])
                cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                     read_only_args=[q_dst1, qb0, qb1, qb2, qb3])
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=1 + cw, number_of_threads=128)

                for i in cutlass.range_constexpr(C5_NACC_O):
                    acc_O[i] = Float32(0.0)
                if cutlass.const_expr(C5_ROWSUM_TC):
                    for i in cutlass.range_constexpr(4):
                        acc_L[i] = Float32(0.0)
                m0 = Float32(-1.0e30)
                m1 = Float32(-1.0e30)
                l0 = Float32(0.0)
                l1 = Float32(0.0)
                a0 = Float32(1.0)
                a1 = Float32(1.0)

                if cutlass.const_expr(C5_ABL == 2):
                    for s in cutlass.range(nst, unroll=1):
                        cute.arch.mbarrier_wait(mbar + (MB_FULL + slot), phase)
                        if wt == 0:
                            cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + slot))
                        gs = gs + 1
                        slot = slot + 1
                        if slot == C5_STAGES:
                            slot = Int32(0)
                            phase = phase ^ 1
                else:
                    if cutlass.const_expr(C5_ORDER == 2):
                        
                        
                        
                        cute.arch.mbarrier_wait(mbar + (MB_FULL + slot), phase)
                        cute.arch.fence_view_async_shared()
                        tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK_all[None, None, slot]))
                        _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0)
                        _c5_convert_stage(base32 + C5_OFF_V + slot * C5_POOL, vsrc, vdst, cw)
                        _c5_wg.wait_group(0)
                        if wt == 0:
                            cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + slot))
                        if cutlass.const_expr(C5_SPEC):
                            need = cutlass.Boolean(True)
                            mx0 = m0
                            mx1 = m1
                            if nst <= 2:
                                mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, True, limt - klo, cw)
                            else:
                                mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, False, Int32(0), cw)
                            a0 = Float32(1.0)
                            a1 = Float32(1.0)
                            if need:
                                a0 = cute.arch.exp2((m0 - mx0) * scale_log2)
                                a1 = cute.arch.exp2((m1 - mx1) * scale_log2)
                                _c5_spec_recompute(acc_S, tOrP32, mx0, mx1, scale_log2)
                                m0 = mx0
                                m1 = mx1
                        else:
                            if nst <= 2:
                                m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, True, limt - klo, cw)
                            else:
                                m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, False, Int32(0), cw)
                        _c5_rescale_o(acc_O, a0, a1, acc_L)
                        for s in cutlass.range(nst - 1, unroll=1):
                            ss = s + 1
                            t0 = klo + ss * C5_SKEYS
                            nslot = slot + 1
                            if nslot == C5_STAGES:
                                nslot = Int32(0)
                            nphase = phase
                            if nslot == 0:
                                nphase = phase ^ 1
                            cute.arch.mbarrier_wait(mbar + (MB_FULL + nslot), nphase)
                            cute.arch.fence_view_async_shared()
                            _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrV, rs)              
                            tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK_all[None, None, nslot]))
                            _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0)             
                            _c5_wg.wait_group(1)                                       
                            _c5_convert_stage(base32 + C5_OFF_V + nslot * C5_POOL, vsrc, vdst, cw)
                            _c5_wg.wait_group(0)                                       
                            if wt == 0:
                                cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + nslot))
                            if cutlass.const_expr(C5_SPEC):
                                need = cutlass.Boolean(True)
                                mx0 = m0
                                mx1 = m1
                                if ss >= nst - 2:
                                    mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, True, limt - t0, cw)
                                else:
                                    mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, False, Int32(0), cw)
                                a0 = Float32(1.0)
                                a1 = Float32(1.0)
                                if need:
                                    a0 = cute.arch.exp2((m0 - mx0) * scale_log2)
                                    a1 = cute.arch.exp2((m1 - mx1) * scale_log2)
                                    _c5_spec_recompute(acc_S, tOrP32, mx0, mx1, scale_log2)
                                    m0 = mx0
                                    m1 = mx1
                            else:
                                if ss >= nst - 2:
                                    m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, True,
                                                                         limt - t0, cw, base32 + C5_OFF_PS)
                                else:
                                    m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, False,
                                                                         Int32(0), cw, base32 + C5_OFF_PS)
                            _c5_rescale_o(acc_O, a0, a1, acc_L)
                            gs = gs + 1
                            slot = nslot
                            phase = nphase
                        _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrV, rs)                  
                        _c5_wg.wait_group(0)
                        gs = gs + 1
                        slot = slot + 1
                        if slot == C5_STAGES:
                            slot = Int32(0)
                            phase = phase ^ 1
                    else:
                      if cutlass.const_expr(C5_ORDER == 3):
                        
                        cute.arch.mbarrier_wait(mbar + (MB_FULL + slot), phase)
                        cute.arch.fence_view_async_shared()
                        tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK_all[None, None, slot]))
                        _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0)
                        _c5_wg.wait_group(0)
                        if nst <= 2:
                            m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, True, limt - klo, cw, base32 + C5_OFF_PS)
                        else:
                            m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, False, Int32(0), cw, base32 + C5_OFF_PS)
                        _c5_rescale_o(acc_O, a0, a1, acc_L)
                        for s in cutlass.range(nst - 1, unroll=1):
                            ss = s + 1
                            t0 = klo + ss * C5_SKEYS
                            nslot = slot + 1
                            if nslot == C5_STAGES:
                                nslot = Int32(0)
                            nphase = phase
                            if nslot == 0:
                                nphase = phase ^ 1
                            cute.arch.mbarrier_wait(mbar + (MB_FULL + nslot), nphase)
                            cute.arch.fence_view_async_shared()
                            tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK_all[None, None, nslot]))
                            _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0)
                            tOrVs = thr_pv.make_fragment_B(thr_pv.partition_B(sVT_all[None, None, cw, slot]))
                            _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrVs, rs)
                            _c5_wg.wait_group(1)
                            mb_empty = base32 + C5_OFF_MBAR + 8 * (MB_EMPTY + slot)
                            if ss >= nst - 2:
                                m0, m1 = _c5_stage_tail(acc_S, tOrP32, acc_O, acc_L, lane, scale_log2, m0, m1, True, limt - t0, cw, base32 + C5_OFF_PS, wt, mb_empty)
                            else:
                                m0, m1 = _c5_stage_tail(acc_S, tOrP32, acc_O, acc_L, lane, scale_log2, m0, m1, False, Int32(0), cw, base32 + C5_OFF_PS, wt, mb_empty)
                            gs = gs + 1
                            slot = nslot
                            phase = nphase
                        tOrVs = thr_pv.make_fragment_B(thr_pv.partition_B(sVT_all[None, None, cw, slot]))
                        _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrVs, rs)
                        _c5_wg.wait_group(0)
                        if wt == 0:
                            cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + slot))
                        gs = gs + 1
                        slot = slot + 1
                        if slot == C5_STAGES:
                            slot = Int32(0)
                            phase = phase ^ 1
                      else:
                        
                        for s in cutlass.range(nst, unroll=1):
                            t0 = klo + s * C5_SKEYS
                            cute.arch.mbarrier_wait(mbar + (MB_FULL + slot), phase)
                            cute.arch.fence_view_async_shared()
                            tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK_all[None, None, slot]))
                            _c5_issue_qk(acc_S, tiled_qk, tSrQ, tSrK, kb0)
                            if cutlass.const_expr(not C5_PVEND):
                                _c5_wg.wait_group(1)             
                            if cutlass.const_expr(not C5_FP8PV):
                                _c5_convert_stage(base32 + C5_OFF_V + slot * C5_POOL, vsrc, vdst, cw)
                            _c5_wg.wait_group(0)                 
                            if cutlass.const_expr(not C5_FP8PV):
                                if wt == 0:
                                    cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + slot))
                            if cutlass.const_expr(C5_SPEC):
                                need = cutlass.Boolean(True)
                                mx0 = m0
                                mx1 = m1
                                if s >= nst - 2:
                                    mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, True, limt - t0, cw)
                                else:
                                    mx0, mx1, need = _c5_softmax_spec(acc_S, tOrP32, lane, scale_log2, m0, m1, False, Int32(0), cw)
                                a0 = Float32(1.0)
                                a1 = Float32(1.0)
                                if need:
                                    a0 = cute.arch.exp2((m0 - mx0) * scale_log2)
                                    a1 = cute.arch.exp2((m1 - mx1) * scale_log2)
                                    _c5_spec_recompute(acc_S, tOrP32, mx0, mx1, scale_log2)
                                    m0 = mx0
                                    m1 = mx1
                            else:
                                if s >= nst - 2:
                                    m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, True,
                                                                         limt - t0, cw, base32 + C5_OFF_PS)
                                else:
                                    m0, m1, l0, l1, a0, a1 = _c5_softmax(acc_S, tOrP32, lane, scale_log2, m0, m1, l0, l1, False,
                                                                         Int32(0), cw, base32 + C5_OFF_PS)
                            _c5_rescale_o(acc_O, a0, a1, acc_L)
                            if cutlass.const_expr(C5_FP8PV):
                                tOrVs = thr_pv.make_fragment_B(thr_pv.partition_B(sVT_all[None, None, cw, slot]))
                                _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrVs, rs)
                                _c5_wg.wait_group(0)
                                if wt == 0:
                                    cute.arch.mbarrier_arrive(mbar + (MB_EMPTY + slot))
                            else:
                                _c5_issue_pv(acc_O, tiled_pv, tOrP, tOrV, rs)
                                if cutlass.const_expr(C5_PVEND):
                                    _c5_wg.wait_group(0)
                            gs = gs + 1
                            slot = slot + 1
                            if slot == C5_STAGES:
                                slot = Int32(0)
                                phase = phase ^ 1
                        _c5_wg.wait_group(0)

                    
                    if cutlass.const_expr(C5_ROWSUM_TC):
                        l0 = acc_L[0]                       
                        l1 = acc_L[2]
                    else:
                        l0 = l0 + cute.arch.shuffle_sync(l0, lane ^ 1)
                        l0 = l0 + cute.arch.shuffle_sync(l0, lane ^ 2)
                        l1 = l1 + cute.arch.shuffle_sync(l1, lane ^ 1)
                        l1 = l1 + cute.arch.shuffle_sync(l1, lane ^ 2)
                    sidx = ci
                    if piece > 0:
                        sidx = G + b
                    rslot = (sidx * HKV + kvh).to(Int64)
                    wq = wt // 32
                    row0 = wq * 16 + lane // 4
                    rowa = rslot * 64 + row0.to(Int64)
                    if lane % 4 == 0:
                        cute.arch.store(wm + rowa, m0 * scale_log2)
                        cute.arch.store(wm + (rowa + 8), m1 * scale_log2)
                        cute.arch.store(wl + rowa, l0)
                        cute.arch.store(wl + (rowa + 8), l1)
                    if cutlass.const_expr(C5_FP8PV):
                        orow = wacc.toint() + (rslot * 4096 + row0.to(Int64) * 64).to(Int64) * 4 + ((lane % 4) * 16).to(Int64)
                        for j in cutlass.range_constexpr(8):
                            off = 64 * (j // 2) + 4 * (j % 2)
                            cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[orow + off, acc_O[4 * j]])
                            cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[orow + (off + 8), acc_O[4 * j + 1]])
                            cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[orow + (off + 2048), acc_O[4 * j + 2]])
                            cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[orow + (off + 2056), acc_O[4 * j + 3]])
                    else:
                        oaddr = wacc.toint() + (rslot * 4096 + row0.to(Int64) * 64 + (2 * (lane % 4)).to(Int64)) * 4
                        for j in cutlass.range_constexpr(8):
                            cute.arch.inline_ptx("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; st.global.L2::cache_hint.v2.f32 [{$r0}], {{$r1}, {$r2}}, pol; }",   
                                                 read_only_args=[oaddr + (32 * j), acc_O[4 * j], acc_O[4 * j + 1]])
                            cute.arch.inline_ptx("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; st.global.L2::cache_hint.v2.f32 [{$r0}], {{$r1}, {$r2}}, pol; }",
                                                 read_only_args=[oaddr + (32 * j + 2048), acc_O[4 * j + 2], acc_O[4 * j + 3]])
                piece = piece + 1
                b = b + 1


@cute.jit
def c5_l8_launch(q8: cute.Pointer, seq: cute.Pointer, tab: cute.Pointer, kc: cute.Pointer, vc: cute.Pointer,
                 kscale: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer, wacc: cute.Pointer,
                 B: Int32, G: Int32, HQ: Int32, HKV: Int32, npairs: Int32, tstride: Int32, ps: Int32, scale_base: Float32,
                 stream: _c5_cuda.CUstream):
    c5_l8_kernel(q8, seq, tab, kc, vc, kscale, wm, wl, wacc, B, G, HQ, HKV, tstride, ps, scale_base).launch(
        grid=[G, npairs, 1], block=[C5_NT, 1, 1], smem=C5_SMEM, stream=stream, min_blocks_per_mp=1,
        preferred_smem_carveout=100, use_pdl=True)

C5_MERGE_UNR = 16          


@cute.kernel
def c5_merge_kernel(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32):
    
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    bh = bid // 8
    g = bid % 8
    b = bh // HKV
    h = bh % HKV
    row = g * 8 + warp
    qh = h * 8 + g
    tok = b * 8 + warp
    
    goff = tok.to(Int64) * qkv_stride32.to(Int64) + ((HQ + 2 * HKV) * 32 + qh * 32 + lane).to(Int64)
    graw = cute.arch.load(qkv32 + goff, Uint32)
    vscale = cute.arch.load(vscale_p, Float32)
    
    t_part = Int32(0)
    s_part = Int32(0)
    for q in cutlass.range_constexpr(8):
        k = 8 * lane + q
        kk = cutlass.min(k, B - 1)
        ln = (cute.arch.load(seq + kk, Int32) + 135) >> 7      
        inb = ((k - B) >> 31) & 1            
        ltb = ((k - b) >> 31) & 1            
        ln = ln * inb
        t_part = t_part + ln
        s_part = s_part + ln * ltb
    for o in (1, 2, 4, 8, 16):
        t_part = t_part + cute.arch.shuffle_sync_bfly(t_part, o)
        s_part = s_part + cute.arch.shuffle_sync_bfly(s_part, o)
    T = t_part.to(Int64)
    Sb = s_part.to(Int64)
    nb = ((cute.arch.load(seq + b, Int32) + 135) >> 7).to(Int64)
    Gd = cutlass.min(G.to(Int64), T)
    
    bprev = cutlass.max(b - 1, Int32(0))
    nprev = ((cute.arch.load(seq + bprev, Int32) + 135) >> 7).to(Int64)
    P64 = Int64(C5_PCOST)
    b64 = b.to(Int64)
    CT = T + P64 * B.to(Int64)
    sdn = (((Int64(2 * C5_SNAP) - nb) >> 63) & 1) * Int64(C5_SNAP)
    sprev = (((Int64(2 * C5_SNAP) - nprev) >> 63) & 1) * (((Int64(0) - b64) >> 63) & 1) * Int64(C5_SNAP)
    cA = ((Sb + sdn + P64 * (b64 + 1) + 1) * Gd - 1) // CT
    cB = ((Sb + nb - sdn + P64 * (b64 + 1)) * Gd - 1) // CT
    xA = (cA * CT) // Gd
    dd = Sb + P64 * b64 - sprev - xA
    flag = ((Int64(0) - dd) >> 63) & 1
    first = cA + flag
    count = cB - first + 1
    n = (flag + count).to(Int32)
    flag32 = flag.to(Int32)
    nm1 = n - 1
    cslot0 = cA.to(Int32) * HKV + h          
    xslot32 = (G + b) * HKV + h
    row64 = row.to(Int64)
    wm_a = wm.toint() + row64 * 4
    wl_a = wl.toint() + row64 * 4
    wa_a = wacc.toint() + (row64 * 64 + (2 * lane).to(Int64)) * 4
    cute.arch.griddepcontrol_wait()          
    M = Float32(-1.0e30)
    l = Float32(0.0)
    ox = Float32(0.0)
    oy = Float32(0.0)
    nbat = (n + C5_MERGE_UNR - 1) // C5_MERGE_UNR
    for bt in cutlass.range(nbat, unroll=1):
        i0 = bt * C5_MERGE_UNR
        mm = [None] * C5_MERGE_UNR
        ll = [None] * C5_MERGE_UNR
        oxs = [None] * C5_MERGE_UNR
        oys = [None] * C5_MERGE_UNR
        for i in cutlass.range_constexpr(C5_MERGE_UNR):
            idx = i0 + i
            
            
            mv, lv, o0, o1, okf = cute.arch.inline_ptx(
                "{ .reg .pred px; .reg .b32 ii, sc, sl; .reg .b64 am, al, ao; "
                "set.lt.f32.s32 {$w4}, {$r0}, {$r1}; min.s32 ii, {$r0}, {$r2}; setp.lt.s32 px, ii, {$r3}; "
                "mad.lo.s32 sc, ii, {$r4}, {$r5}; selp.b32 sl, {$r6}, sc, px; "
                "mad.wide.u32 am, sl, 256, {$r7}; mad.wide.u32 al, sl, 256, {$r8}; mad.wide.u32 ao, sl, 16384, {$r9}; "
                "ld.global.cg.f32 {$w0}, [am]; ld.global.cg.f32 {$w1}, [al]; ld.global.cg.v2.f32 {{$w2}, {$w3}}, [ao]; }",
                write_only_types=[Float32, Float32, Float32, Float32, Float32],
                read_only_args=[idx, n, nm1, flag32, HKV, cslot0, xslot32, wm_a, wl_a, wa_a])
            mm[i] = mv * okf + Float32(-1.0e30) * (Float32(1.0) - okf)
            ll[i] = lv * okf
            oxs[i] = o0 * okf
            oys[i] = o1 * okf
        Mn = cute.arch.fmax(M, _c5_tree_fmax(mm))      
        f0 = cute.arch.exp2(M - Mn)
        l = l * f0
        ox = ox * f0
        oy = oy * f0
        M = Mn
        for i in cutlass.range_constexpr(C5_MERGE_UNR):
            f = cute.arch.exp2(mm[i] - M)
            l = l + ll[i] * f
            ox = ox + oxs[i] * f
            oy = oy + oys[i] * f
    
    inv = vscale / l
    v0 = ox * inv
    v1 = oy * inv
    ss = v0 * v0 + v1 * v1
    for o in (1, 2, 4, 8, 16):
        ss = ss + cute.arch.shuffle_sync_bfly(ss, o)
    rstd = cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                read_only_args=[ss * Float32(1.0 / 64.0) + eps])
    g0, g1 = cute.arch.inline_ptx(
        "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
        write_only_types=[Float32, Float32], read_only_args=[graw])
    s0 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g0 * Float32(-1.4426950408889634)))
    s1 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g1 * Float32(-1.4426950408889634)))
    v0 = v0 * rstd * s0
    v1 = v1 * rstd * s1
    packed = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                  read_only_args=[v1, v0])
    cute.arch.store(out32 + (tok.to(Int64) * (HQ * 32).to(Int64) + (qh * 32 + lane).to(Int64)), packed)
@cute.jit
def c5_merge_launch(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32, stream: _c5_cuda.CUstream):
    c5_merge_kernel(seq, qkv32, out32, wm, wl, wacc, vscale_p, B, G, HQ, HKV, qkv_stride32, eps).launch(
        grid=[B * HKV * 8, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)




C5_MERGE_UNR_HI = 10          

@cute.kernel
def c5_merge_kernel_hi(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32):
    
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    bh = bid // 8
    g = bid % 8
    b = bh // HKV
    h = bh % HKV
    row = g * 8 + warp
    qh = h * 8 + g
    tok = b * 8 + warp
    goff = tok.to(Int64) * qkv_stride32.to(Int64) + ((HQ + 2 * HKV) * 32 + qh * 32 + lane).to(Int64)
    graw = cute.arch.load(qkv32 + goff, Uint32)
    vscale = cute.arch.load(vscale_p, Float32)
    
    t_part = Int32(0)
    s_part = Int32(0)
    for q in cutlass.range_constexpr(8):
        k = 8 * lane + q
        kk = cutlass.min(k, B - 1)
        ln = (cute.arch.load(seq + kk, Int32) + 135) >> 7      
        inb = ((k - B) >> 31) & 1            
        ltb = ((k - b) >> 31) & 1            
        ln = ln * inb
        t_part = t_part + ln
        s_part = s_part + ln * ltb
    for o in (1, 2, 4, 8, 16):
        t_part = t_part + cute.arch.shuffle_sync_bfly(t_part, o)
        s_part = s_part + cute.arch.shuffle_sync_bfly(s_part, o)
    T = t_part.to(Int64)
    Sb = s_part.to(Int64)
    nb = ((cute.arch.load(seq + b, Int32) + 135) >> 7).to(Int64)
    Gd = cutlass.min(G.to(Int64), T)
    
    bprev = cutlass.max(b - 1, Int32(0))
    nprev = ((cute.arch.load(seq + bprev, Int32) + 135) >> 7).to(Int64)
    P64 = Int64(C5_PCOST)
    b64 = b.to(Int64)
    CT = T + P64 * B.to(Int64)
    sdn = (((Int64(2 * C5_SNAP) - nb) >> 63) & 1) * Int64(C5_SNAP)
    sprev = (((Int64(2 * C5_SNAP) - nprev) >> 63) & 1) * (((Int64(0) - b64) >> 63) & 1) * Int64(C5_SNAP)
    cA = ((Sb + sdn + P64 * (b64 + 1) + 1) * Gd - 1) // CT
    cB = ((Sb + nb - sdn + P64 * (b64 + 1)) * Gd - 1) // CT
    xA = (cA * CT) // Gd
    dd = Sb + P64 * b64 - sprev - xA
    flag = ((Int64(0) - dd) >> 63) & 1
    first = cA + flag
    count = cB - first + 1
    n = (flag + count).to(Int32)
    flag32 = flag.to(Int32)
    nm1 = n - 1
    cslot0 = cA.to(Int32) * HKV + h          
    xslot32 = (G + b) * HKV + h
    row64 = row.to(Int64)
    wm_a = wm.toint() + row64 * 4
    wl_a = wl.toint() + row64 * 4
    wa_a = wacc.toint() + (row64 * 64 + (2 * lane).to(Int64)) * 4
    cute.arch.griddepcontrol_wait()          
    M = Float32(-1.0e30)
    l = Float32(0.0)
    ox = Float32(0.0)
    oy = Float32(0.0)
    nbat = (n + C5_MERGE_UNR_HI - 1) // C5_MERGE_UNR_HI
    for bt in cutlass.range(nbat, unroll=1):
        i0 = bt * C5_MERGE_UNR_HI
        mm = [None] * C5_MERGE_UNR_HI
        ll = [None] * C5_MERGE_UNR_HI
        oxs = [None] * C5_MERGE_UNR_HI
        oys = [None] * C5_MERGE_UNR_HI
        for i in cutlass.range_constexpr(C5_MERGE_UNR_HI):
            idx = i0 + i
            
            
            mv, lv, o0, o1, okf = cute.arch.inline_ptx(
                "{ .reg .pred px; .reg .b32 ii, sc, sl; .reg .b64 am, al, ao; "
                "set.lt.f32.s32 {$w4}, {$r0}, {$r1}; min.s32 ii, {$r0}, {$r2}; setp.lt.s32 px, ii, {$r3}; "
                "mad.lo.s32 sc, ii, {$r4}, {$r5}; selp.b32 sl, {$r6}, sc, px; "
                "mad.wide.u32 am, sl, 256, {$r7}; mad.wide.u32 al, sl, 256, {$r8}; mad.wide.u32 ao, sl, 16384, {$r9}; "
                "ld.global.cg.f32 {$w0}, [am]; ld.global.cg.f32 {$w1}, [al]; ld.global.cg.v2.f32 {{$w2}, {$w3}}, [ao]; }",
                write_only_types=[Float32, Float32, Float32, Float32, Float32],
                read_only_args=[idx, n, nm1, flag32, HKV, cslot0, xslot32, wm_a, wl_a, wa_a])
            mm[i] = mv * okf + Float32(-1.0e30) * (Float32(1.0) - okf)
            ll[i] = lv * okf
            oxs[i] = o0 * okf
            oys[i] = o1 * okf
        Mn = cute.arch.fmax(M, _c5_tree_fmax(mm))      
        f0 = cute.arch.exp2(M - Mn)
        l = l * f0
        ox = ox * f0
        oy = oy * f0
        M = Mn
        for i in cutlass.range_constexpr(C5_MERGE_UNR_HI):
            f = cute.arch.exp2(mm[i] - M)
            l = l + ll[i] * f
            ox = ox + oxs[i] * f
            oy = oy + oys[i] * f
    
    inv = vscale / l
    v0 = ox * inv
    v1 = oy * inv
    ss = v0 * v0 + v1 * v1
    for o in (1, 2, 4, 8, 16):
        ss = ss + cute.arch.shuffle_sync_bfly(ss, o)
    rstd = cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                read_only_args=[ss * Float32(1.0 / 64.0) + eps])
    g0, g1 = cute.arch.inline_ptx(
        "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
        write_only_types=[Float32, Float32], read_only_args=[graw])
    s0 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g0 * Float32(-1.4426950408889634)))
    s1 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g1 * Float32(-1.4426950408889634)))
    v0 = v0 * rstd * s0
    v1 = v1 * rstd * s1
    packed = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                  read_only_args=[v1, v0])
    cute.arch.store(out32 + (tok.to(Int64) * (HQ * 32).to(Int64) + (qh * 32 + lane).to(Int64)), packed)


@cute.jit
def c5_merge_launch_hi(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32, stream: _c5_cuda.CUstream):
    c5_merge_kernel_hi(seq, qkv32, out32, wm, wl, wacc, vscale_p, B, G, HQ, HKV, qkv_stride32, eps).launch(
        grid=[B * HKV * 8, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)




C5_MERGE_UNR_LO = 8          


@cute.kernel
def c5_merge_kernel_lo(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32):
    
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    bh = bid // 8
    g = bid % 8
    b = bh // HKV
    h = bh % HKV
    row = g * 8 + warp
    qh = h * 8 + g
    tok = b * 8 + warp
    
    goff = tok.to(Int64) * qkv_stride32.to(Int64) + ((HQ + 2 * HKV) * 32 + qh * 32 + lane).to(Int64)
    graw = cute.arch.load(qkv32 + goff, Uint32)
    vscale = cute.arch.load(vscale_p, Float32)
    
    t_part = Int32(0)
    s_part = Int32(0)
    for q in cutlass.range_constexpr(8):
        k = 8 * lane + q
        kk = cutlass.min(k, B - 1)
        ln = (cute.arch.load(seq + kk, Int32) + 135) >> 7      
        inb = ((k - B) >> 31) & 1            
        ltb = ((k - b) >> 31) & 1            
        ln = ln * inb
        t_part = t_part + ln
        s_part = s_part + ln * ltb
    for o in (1, 2, 4, 8, 16):
        t_part = t_part + cute.arch.shuffle_sync_bfly(t_part, o)
        s_part = s_part + cute.arch.shuffle_sync_bfly(s_part, o)
    T = t_part.to(Int64)
    Sb = s_part.to(Int64)
    nb = ((cute.arch.load(seq + b, Int32) + 135) >> 7).to(Int64)
    Gd = cutlass.min(G.to(Int64), T)
    bprev = cutlass.max(b - 1, Int32(0))
    nprev = ((cute.arch.load(seq + bprev, Int32) + 135) >> 7).to(Int64)
    P64 = Int64(C5_PCOST)
    b64 = b.to(Int64)
    CT = T + P64 * B.to(Int64)
    sdn = (((Int64(2 * C5_SNAP) - nb) >> 63) & 1) * Int64(C5_SNAP)
    sprev = (((Int64(2 * C5_SNAP) - nprev) >> 63) & 1) * (((Int64(0) - b64) >> 63) & 1) * Int64(C5_SNAP)
    cA = ((Sb + sdn + P64 * (b64 + 1) + 1) * Gd - 1) // CT
    cB = ((Sb + nb - sdn + P64 * (b64 + 1)) * Gd - 1) // CT
    xA = (cA * CT) // Gd
    dd = Sb + P64 * b64 - sprev - xA
    flag = ((Int64(0) - dd) >> 63) & 1
    first = cA + flag
    count = cB - first + 1
    n = (flag + count).to(Int32)
    flag32 = flag.to(Int32)
    nm1 = n - 1
    cslot0 = cA.to(Int32) * HKV + h          
    xslot32 = (G + b) * HKV + h
    row64 = row.to(Int64)
    wm_a = wm.toint() + row64 * 4
    wl_a = wl.toint() + row64 * 4
    wa_a = wacc.toint() + (row64 * 64 + (2 * lane).to(Int64)) * 4
    cute.arch.griddepcontrol_wait()          
    M = Float32(-1.0e30)
    l = Float32(0.0)
    ox = Float32(0.0)
    oy = Float32(0.0)
    nbat = (n + C5_MERGE_UNR_LO - 1) // C5_MERGE_UNR_LO
    for bt in cutlass.range(nbat, unroll=1):
        i0 = bt * C5_MERGE_UNR_LO
        mm = [None] * C5_MERGE_UNR_LO
        ll = [None] * C5_MERGE_UNR_LO
        oxs = [None] * C5_MERGE_UNR_LO
        oys = [None] * C5_MERGE_UNR_LO
        for i in cutlass.range_constexpr(C5_MERGE_UNR_LO):
            idx = i0 + i
            
            
            mv, lv, o0, o1, okf = cute.arch.inline_ptx(
                "{ .reg .pred px; .reg .b32 ii, sc, sl; .reg .b64 am, al, ao; "
                "set.lt.f32.s32 {$w4}, {$r0}, {$r1}; min.s32 ii, {$r0}, {$r2}; setp.lt.s32 px, ii, {$r3}; "
                "mad.lo.s32 sc, ii, {$r4}, {$r5}; selp.b32 sl, {$r6}, sc, px; "
                "mad.wide.u32 am, sl, 256, {$r7}; mad.wide.u32 al, sl, 256, {$r8}; mad.wide.u32 ao, sl, 16384, {$r9}; "
                "ld.global.cg.f32 {$w0}, [am]; ld.global.cg.f32 {$w1}, [al]; ld.global.cg.v2.f32 {{$w2}, {$w3}}, [ao]; }",
                write_only_types=[Float32, Float32, Float32, Float32, Float32],
                read_only_args=[idx, n, nm1, flag32, HKV, cslot0, xslot32, wm_a, wl_a, wa_a])
            mm[i] = mv * okf + Float32(-1.0e30) * (Float32(1.0) - okf)
            ll[i] = lv * okf
            oxs[i] = o0 * okf
            oys[i] = o1 * okf
        Mn = cute.arch.fmax(M, _c5_tree_fmax(mm))      
        f0 = cute.arch.exp2(M - Mn)
        l = l * f0
        ox = ox * f0
        oy = oy * f0
        M = Mn
        for i in cutlass.range_constexpr(C5_MERGE_UNR_LO):
            f = cute.arch.exp2(mm[i] - M)
            l = l + ll[i] * f
            ox = ox + oxs[i] * f
            oy = oy + oys[i] * f
    inv = vscale / l
    v0 = ox * inv
    v1 = oy * inv
    ss = v0 * v0 + v1 * v1
    for o in (1, 2, 4, 8, 16):
        ss = ss + cute.arch.shuffle_sync_bfly(ss, o)
    rstd = cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                read_only_args=[ss * Float32(1.0 / 64.0) + eps])
    g0, g1 = cute.arch.inline_ptx(
        "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
        write_only_types=[Float32, Float32], read_only_args=[graw])
    s0 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g0 * Float32(-1.4426950408889634)))
    s1 = cute.arch.rcp_approx(Float32(1.0) + cute.arch.exp2(g1 * Float32(-1.4426950408889634)))
    v0 = v0 * rstd * s0
    v1 = v1 * rstd * s1
    packed = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32],
                                  read_only_args=[v1, v0])
    cute.arch.store(out32 + (tok.to(Int64) * (HQ * 32).to(Int64) + (qh * 32 + lane).to(Int64)), packed)


@cute.jit
def c5_merge_launch_lo(seq: cute.Pointer, qkv32: cute.Pointer, out32: cute.Pointer, wm: cute.Pointer, wl: cute.Pointer,
                    wacc: cute.Pointer, vscale_p: cute.Pointer, B: Int32, G: Int32, HQ: Int32, HKV: Int32,
                    qkv_stride32: Int32, eps: Float32, stream: _c5_cuda.CUstream):
    c5_merge_kernel_lo(seq, qkv32, out32, wm, wl, wacc, vscale_p, B, G, HQ, HKV, qkv_stride32, eps).launch(
        grid=[B * HKV * 8, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)



C5_MERGE_UNR_B_HI = 14     
C5_MERGE_UNR_B_LO = 21     


def _c5_merge_unr(batch: int) -> int:
    
    if batch >= C5_MERGE_UNR_B_LO:
        return C5_MERGE_UNR_LO
    if batch >= C5_MERGE_UNR_B_HI:
        return C5_MERGE_UNR_HI
    return C5_MERGE_UNR


_C5_MERGE_LAUNCH = {16: c5_merge_launch, C5_MERGE_UNR_HI: c5_merge_launch_hi, C5_MERGE_UNR_LO: c5_merge_launch_lo}


@triton.jit
def _c5_merge_kernel(seq_ptr, qkv_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, vscale_ptr, qkv_stride, eps, B, G,
                     HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, UNR: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    bp = tl.program_id(0)
    b = bp // HKV
    h = bp % HKV
    idx = tl.arange(0, 256)
    lens = tl.load(seq_ptr + idx, mask=idx < B, other=-8).to(tl.int64) + 8
    T = tl.sum(lens, 0)
    Sb = tl.sum(tl.where(idx < b, lens, 0), 0)
    nb = tl.sum(tl.where(idx == b, lens, 0), 0)
    Gd = tl.minimum(G.to(tl.int64), T)
    cA = ((Sb + 1) * Gd - 1) // T
    cB = ((Sb + nb) * Gd - 1) // T
    kbA = (cA * T) // Gd
    flag = (kbA != Sb).to(tl.int64)
    first = cA + flag
    count = cB - first + 1
    r2 = tl.arange(0, 64)
    d = tl.arange(0, D)
    rmask2 = r2 >= 0
    xslot = (G.to(tl.int64) + b) * HKV + h
    m_t = tl.load(wm_ptr + xslot * 64 + r2, mask=rmask2 & (flag > 0), other=-1e30, cache_modifier=".cg")
    for i0 in range(0, count, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < count)
            slot = (first + i) * HKV + h
            ms = tl.load(wm_ptr + slot * 64 + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            m_t = tl.maximum(m_t, ms)
    okx = rmask2 & (flag > 0)
    ms = tl.load(wm_ptr + xslot * 64 + r2, mask=okx, other=-1e30, cache_modifier=".cg")
    ls = tl.load(wl_ptr + xslot * 64 + r2, mask=okx, other=0.0, cache_modifier=".cg")
    os_ = tl.load(wacc_ptr + xslot * 64 * D + r2[:, None] * D + d[None, :], mask=okx[:, None], other=0.0,
                  cache_modifier=".cg")
    f = tl.exp2(ms - m_t)
    l_t = ls * f
    o = os_ * f[:, None]
    for i0 in range(0, count, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < count)
            slot = (first + i) * HKV + h
            ms = tl.load(wm_ptr + slot * 64 + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            ls = tl.load(wl_ptr + slot * 64 + r2, mask=ok, other=0.0, cache_modifier=".cg")
            os_ = tl.load(wacc_ptr + slot * 64 * D + r2[:, None] * D + d[None, :], mask=ok[:, None], other=0.0,
                          cache_modifier=".cg")
            f = tl.exp2(ms - m_t)
            l_t += ls * f
            o += os_ * f[:, None]
    vscale = tl.load(vscale_ptr)
    _epilogue(qkv_ptr, out_ptr, o, l_t, r2, d, rmask2, b, h * GROUP, vscale, eps, qkv_stride,
              8, 8, 64, HQ, HKV, GROUP, D)


@triton.jit
def _c5_merge_rows_kernel(seq_ptr, qkv_ptr, out_ptr, wm_ptr, wl_ptr, wacc_ptr, vscale_ptr, qkv_stride, eps, B, G,
                          HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, MR: tl.constexpr,
                          UNR: tl.constexpr, SUB: tl.constexpr):
    
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    NG: tl.constexpr = 64 // MR
    rg = pid % NG
    bp = pid // NG
    b = bp // HKV
    h = bp % HKV
    idx = tl.arange(0, 256)
    lens = tl.load(seq_ptr + idx, mask=idx < B, other=-8).to(tl.int64) + 8
    T = tl.sum(lens, 0)
    Sb = tl.sum(tl.where(idx < b, lens, 0), 0)
    nb = tl.sum(tl.where(idx == b, lens, 0), 0)
    Gd = tl.minimum(G.to(tl.int64), T)
    cA = ((Sb + 1) * Gd - 1) // T
    cB = ((Sb + nb) * Gd - 1) // T
    kbA = (cA * T) // Gd
    flag = (kbA != Sb).to(tl.int64)
    first = cA + flag
    count = cB - first + 1
    nx = flag * SUB                       
    n = nx + count * SUB                  
    xslot = ((G.to(tl.int64) + b) * HKV + h) * SUB
    r2 = rg * MR + tl.arange(0, MR)
    d = tl.arange(0, D)
    rmask2 = r2 >= 0
    m_t = tl.full([MR], -1e30, dtype=tl.float32)
    for i0 in range(0, n, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < n)
            iy = tl.maximum(i - nx, 0)
            slot = tl.where(i < nx, xslot + i, ((first + iy // SUB) * HKV + h) * SUB + iy % SUB)
            ms = tl.load(wm_ptr + slot * 64 + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            m_t = tl.maximum(m_t, ms)
    l_t = tl.zeros([MR], dtype=tl.float32)
    o = tl.zeros([MR, D], dtype=tl.float32)
    for i0 in range(0, n, UNR):
        for u in tl.static_range(UNR):
            i = i0 + u
            ok = rmask2 & (i < n)
            iy = tl.maximum(i - nx, 0)
            slot = tl.where(i < nx, xslot + i, ((first + iy // SUB) * HKV + h) * SUB + iy % SUB)
            ms = tl.load(wm_ptr + slot * 64 + r2, mask=ok, other=-1e30, cache_modifier=".cg")
            ls = tl.load(wl_ptr + slot * 64 + r2, mask=ok, other=0.0, cache_modifier=".cg")
            os_ = tl.load(wacc_ptr + slot * 64 * D + r2[:, None] * D + d[None, :], mask=ok[:, None], other=0.0,
                          cache_modifier=".cg")
            f = tl.exp2(ms - m_t)
            l_t += ls * f
            o += os_ * f[:, None]
    vscale = tl.load(vscale_ptr)
    _epilogue(qkv_ptr, out_ptr, o, l_t, r2, d, rmask2, b, h * GROUP, vscale, eps, qkv_stride,
              8, 8, 64, HQ, HKV, GROUP, D)


_C5_COMPILED = {}


def _c5_l8_ok(cfg) -> bool:
    page = cfg["page_size"]
    return (cfg["q_len"] == 8 and cfg["window"] == 0 and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and C5_MIN_BATCH <= cfg["batch"] <= C5_MAXB
            and page >= 1 and (page & (page - 1)) == 0)


def _c5_l8_forward(data, cfg) -> torch.Tensor:
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    group = hq // hkv
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    kc8 = k_cache.view(torch.uint8).view(-1, hkv * d)
    vc8 = v_cache.view(torch.uint8).view(-1, hkv * d)
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 1.0, d, device)
    block_h = 32
    q8 = torch.empty((tokens, hq, d), dtype=torch.uint8, device=device)
    _pre_kernel[(tokens, triton.cdiv(hq + 2 * hkv, block_h))](
        qkv, q8, kc8, vc8, data["cache_loc"], data["positions"], invf, data["k_scale"], data["v_scale"],
        qkv.stride(0), RMS_EPS,
        HQ=hq, HKV=hkv, D=d, GROUP=group, BLOCK_H=block_h, HAS_ROPE=bool(theta), PACK=False,
        num_warps=4, launch_pdl=True)
    G = _SM_COUNT
    slots = (G + batch) * hkv
    ws_m = torch.empty((slots, 64), dtype=torch.float32, device=device)
    ws_l = torch.empty((slots, 64), dtype=torch.float32, device=device)
    ws_acc = torch.empty((slots, 64, 64), dtype=torch.float32, device=device)
    table = data["page_table"]
    assert data["seq_lens"].dtype == torch.int32 and table.dtype == torch.int32
    p_q8 = _c5_make_ptr(Uint8, q8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    p_seq = _c5_make_ptr(Int32, data["seq_lens"].data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
    p_tab = _c5_make_ptr(Int32, table.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
    p_kc = _c5_make_ptr(Uint8, k_cache.data_ptr(), cute.AddressSpace.gmem, assumed_align=128)
    p_vc = _c5_make_ptr(Uint8, v_cache.data_ptr(), cute.AddressSpace.gmem, assumed_align=128)
    p_ks = _c5_make_ptr(Float32, data["k_scale"].data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
    p_wm = _c5_make_ptr(Float32, ws_m.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    p_wl = _c5_make_ptr(Float32, ws_l.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    p_wa = _c5_make_ptr(Float32, ws_acc.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    args = (p_q8, p_seq, p_tab, p_kc, p_vc, p_ks, p_wm, p_wl, p_wa, Int32(batch), Int32(G), Int32(hq), Int32(hkv),
            Int32(hkv // 2), Int32(table.stride(0)), Int32(page.bit_length() - 1),
            Float32(float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E), cutlass_torch.current_stream())
    fn = _C5_COMPILED.get("l8")
    if fn is None:
        t0 = time.time()
        fn = cute.compile(c5_l8_launch, *args)
        _C5_COMPILED["l8"] = fn
        
    fn(*args)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    if C5_MERGE_DSL:
        p_qkv32 = _c5_make_ptr(Uint32, qkv.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        p_out32 = _c5_make_ptr(Uint32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        p_vs = _c5_make_ptr(Float32, data["v_scale"].data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        margs = (p_seq, p_qkv32, p_out32, p_wm, p_wl, p_wa, p_vs, Int32(batch), Int32(G), Int32(hq), Int32(hkv),
                 Int32(qkv.stride(0) // 2), Float32(RMS_EPS), cutlass_torch.current_stream())
        unr = _c5_merge_unr(batch)                 
        fn2 = _C5_COMPILED.get(("merge", unr))
        if fn2 is None:
            t0 = time.time()
            fn2 = cute.compile(_C5_MERGE_LAUNCH[unr], *margs)
            _C5_COMPILED[("merge", unr)] = fn2
            
        fn2(*margs)
    elif C5_MERGE_ROWS:
        _c5_merge_rows_kernel[(batch * hkv * (64 // C5_MERGE_ROWS),)](
            data["seq_lens"], qkv, out, ws_m, ws_l, ws_acc, data["v_scale"], qkv.stride(0), RMS_EPS, batch, G,
            HQ=hq, HKV=hkv, GROUP=group, D=d, MR=C5_MERGE_ROWS, UNR=16, SUB=1, num_warps=4, launch_pdl=True)
    else:
        _c5_merge_kernel[(batch * hkv,)](
            data["seq_lens"], qkv, out, ws_m, ws_l, ws_acc, data["v_scale"], qkv.stride(0), RMS_EPS, batch, G,
            HQ=hq, HKV=hkv, GROUP=group, D=d, UNR=4, num_warps=4, launch_pdl=True)
    return out


def _c5_warm():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(610)
    cases = [(2, [300, 300], 2), (16, [1000] * 16, 2), (24, [500] * 24, 2), (1, [4096], 16)]   
    for bsz, seqs, hkv in cases:
        hq, d = 8 * hkv, 64
        seq_t = torch.tensor(seqs, dtype=torch.int32, device=device)
        rows_each = [sq + 8 for sq in seqs]
        total = sum(rows_each)
        qkv = torch.randn((bsz, 8, (2 * hq + 2 * hkv) * d), device=device).to(torch.bfloat16)
        kc = torch.randn((total, 1, hkv, d), device=device).to(FP8)
        vc = torch.randn((total, 1, hkv, d), device=device).to(FP8)
        maxrows = max(rows_each)
        table = torch.zeros((bsz, maxrows), dtype=torch.int32, device=device)
        locs = []
        base = 0
        for i, r in enumerate(rows_each):
            table[i, :r] = torch.arange(base, base + r, dtype=torch.int32, device=device)
            locs.append(torch.arange(base + r - 8, base + r, dtype=torch.int64, device=device))
            base += r
        cache_loc = torch.cat(locs)
        positions = torch.repeat_interleave(seq_t.to(torch.int64), 8)
        data = {"qkv": qkv, "positions": positions, "cache_loc": cache_loc,
                "k_cache": kc, "v_cache": vc, "k_scale": torch.tensor(1.0, device=device),
                "v_scale": torch.tensor(1.0, device=device), "page_table": table, "seq_lens": seq_t,
                "config": {"batch": bsz, "q_len": 8, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                           "page_size": 1, "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875,
                           "sm_scale": 0.125, "kv_scale": 1.0}}
        o = _c5_l8_forward(data, data["config"])
        torch.cuda.synchronize()
        


_c5_warm()
pub_warm()


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if (cfg["window"] == 0 or (cfg["batch"], cfg["q_len"]) in PUB_SLIDING_ROUTES) and pub_supported(cfg) and pub_fits(data):   
        return pub_launch(data)
    if _altb1p_ok(cfg, data):
        return _altb1p_forward(data, cfg)
    if _c5_l8_ok(cfg) and data["page_table"].shape[1] * cfg["page_size"] >= C5_MIN_CTX:   
        return _c5_l8_forward(data, cfg)
    if WL8_ON and cfg["window"] and WL8_QLEN_MIN <= cfg["q_len"] <= 8 and _wl8_route(cfg) and _wl8_ok(cfg):
        return _wl8_forward(data, cfg)
    if _c4_l1_ok(cfg):
        return _c4_l1_forward(data, cfg)
    if _c4_l8_ok(cfg):
        return _c4_l8_forward(data, cfg)
    if _gluon_l8_ok(cfg, data):
        return _gluon_l8_forward(data, cfg)
    if _triton_l8_ok(cfg):
        if cfg["window"]:
            if cfg["batch"] >= TRITON_L8_WINDOW_MIN_BATCH:
                return _fused_forward(data, cfg)
        elif cfg["batch"] <= TRITON_L8_FULL_MAX_BATCH:
            return _fused_forward(data, cfg)
    if _cuda_ok(cfg):
        return _cuda_forward(data, cfg)
    if cfg["window"] and cfg["q_len"] <= 8 and cfg["batch"] * cfg["num_kv_heads"] <= MAX_COUNTERS:   
        return _sliding_forward(data, cfg)
    if cfg["q_len"] <= 8 and cfg["head_dim"] == 64 and cfg["num_q_heads"] % cfg["num_kv_heads"] == 0:
        return _fused_fa3_forward(data, cfg)
    return _baseline_forward(data, cfg)
