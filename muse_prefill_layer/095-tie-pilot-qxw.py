# okc: problem=muse_prefill_layer
"""Muse Spark Open decoder layer at prefill shapes (one H200, TP8/EP8 slice). GENERATED FILE: do not edit.

Built by tools/build_board.py from prefill_a2's src @ c44020046cfe
(MoE, routing, dense GEMMs, boundaries, dispatcher) and prefill_a3's attention from src /work/src/attention @ c44020046cfe.
The layer's dispatcher is kernel_fn at the end; the shape -> path table is in its docstring."""

from typing import TypedDict


import os
import heapq
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
import deep_gemm


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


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


# ---- model constants (one GPU's slice: TP8 attention, EP8 experts) and dispatch thresholds (see kernel_fn) ----
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
SLICED_UNPOOL_MAX_TOKENS = 8
POOL_SPLIT_MIN = 8192  # from this many tokens the pooler output is BF16 (two GEMMs, see kernel_fn)
POOL_SPLIT = 4032  # BF16 pool columns; the last 64 come with the fp32 router GEMM (both whole 192-wide tiles)
UNPOOL_SLICE = HIDDEN // 8
HEPI_MIN_TOKENS = 1024  # from this many tokens the MoE's staged tiles are copied out by helper warps (moe_gemm HEPI)
# MoE narrow engine (moe/moe_narrow.cuh): SMs reserved for the <= 16-token blocks' tiles, by token count T; 0 = off
# (one moe_gemm launch for every tile). The narrow work is roughly fixed (the experts with few tokens: ~5-9 at
# 753-3012 tokens) while the wide work grows with T, so the narrow SMs ~ nsm x A / (A + T) (A fitted at 753 / 3012,
# NARROW_FIT), capped at half the SMs. Off below NARROW_MIN_T: with only a few narrow tiles per SM their latency on
# half an SM (and a GEMM2 tile waiting for its GEMM1 tiles) outweighs the throughput (300 tokens measured +1.4 to
# +7.8% MoE time at 16-66 narrow SMs). Off from NARROW_MAX_T: route_scatter splits only its width-sorted list (<= 64
# token blocks), and beyond ~3500 tokens the narrow share is too small to pay for the split.
NARROW_FIT = 327
NARROW_MIN_T = 512
NARROW_MAX_T = 3500


def _narrow_sms(T, nsm):
    if T < NARROW_MIN_T or T > NARROW_MAX_T:
        return 0
    return min(nsm // 2, int(round(nsm * NARROW_FIT / (NARROW_FIT + T))))

_CUDA_SRC = r'''
// Common header of the prefill board's CUDA translation unit (all families compile into one load_inline extension).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
#include <type_traits>
// MOE_MS8LEAN (m1d): the narrow MoE loop releases a ring slot (mbarrier.arrive on its empty barrier) with no
// fence.proxy.async before it. Why that is safe: the slot's LDS / ldmatrix reads and the mbarrier.arrive go through the
// same in-order shared-memory pipe, and the arrive's release keeps those reads ahead of it in program order, so the TMA
// refill (issued only after the producer sees the arrive) cannot overtake them. (The reads' values are also consumed by
// the decode / HMMAs before the arrive.)
#ifndef MOE_MS8LEAN
#define MOE_MS8LEAN 1
#endif
// PTX wrappers shared by the MoE kernels (moe_gemm.cuh, routing.cuh, post_sum.cuh). sm_90a only.
namespace pf {

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// ---- mbarriers (shared::cta) ----
DEV void mbar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
DEV void mbar_expect_tx(uint32_t a, uint32_t b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory");
}
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
// try_wait with a suspend-time hint (a pure spin measured no faster)
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra W_%=;\n}\n"
               ::"r"(a), "r"(parity), "r"(0x989680) : "memory");
}

// ---- async copies into shared memory, completing on an mbarrier ----
DEV void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
DEV void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t mbar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(dst), "l"(tm), "r"(mbar), "r"(c0), "r"(c1) : "memory");
}
DEV uint64_t policy_evict_first() { uint64_t r; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r)); return r; }

// ---- fences, gpu-scope flags, named barriers ----
DEV void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEV int ld_acquire_gpu(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void red_release_gpu_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// ---- bit helpers ----
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
DEV __nv_bfloat162 asb(uint32_t x) { return *reinterpret_cast<__nv_bfloat162*>(&x); }
DEV uint32_t asu(__nv_bfloat162 x) { return *reinterpret_cast<uint32_t*>(&x); }
DEV uint32_t pack_bf16(float a, float b) { return asu(__floats2bfloat162_rn(a, b)); }
DEV void fence_acc(float& r) { asm volatile("" : "+f"(r)::"memory"); }  // keeps an accumulator live past wgmma.wait

// ---- wgmma (register A, shared-memory B), m64nNk16, bf16 -> f32 ----
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<80>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<112>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%56,%57,%58,%59}, %60, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// ---- warp-level MMA and matrix load / store ----
DEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEV void hmma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void stsm_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

}  // namespace pf
// ================================================================================================================
// pf::moe_gemm: the routed experts of one GPU (32 local NVFP4 experts) as ONE persistent kernel running both GEMMs:
//   GEMM1  inter[r, :] = SwiGLU(x[r] @ W13[e]^T)   (x: the scattered, pre-expert-normalized tokens; 8192 -> 2 x 4096)
//   GEMM2  y[r, :]     = inter[r] @ W2[e]^T          (4096 -> 4096) + per-row sum of squares for the post-expert norm
// Serves every token count (T = 1 .. 16K+: 753 / 3012 / 16384 on the board). Launched once per layer by
// pf_moe_fused (moe_host.cu) after route_scatter (routing.cuh) built the tile list; post_sum (post_sum.cuh) follows.
//
// Structure (132 CTAs x 640 threads, 1 CTA / SM, ~229 KB shared memory):
// - Swap-AB tiles: 256 weight rows (4 m64 blocks, one per consumer warpgroup) x N tokens (N <= 128 = one token block
//   BM) x K 4096 in 64 k-stages of 64. Weights are the wgmma A operand in REGISTERS, decoded from the packed FP4
//   codes + E4M3 block scales per stage (dec_w62b / scale_frag: W62B layout, a few ALU ops per 8 codes, exact);
//   tokens are the B operand from shared memory (TMA, 128B swizzle, 32-row boxes).
// - A 6-slot ring per CTA (full / empty mbarriers) fed by 2 producer warps (stages alternate between them).
// - Dynamic LPT schedule: producer 0 claims tiles from a global counter over route_scatter's width-sorted list and
//   hands them to everyone through a 2-entry tile queue in shared memory. A GEMM2 tile waits (acquire on done[blk])
//   until its token block's 32 GEMM1 tiles have released their SwiGLU output.
// - Per-tile path by token count: <= 8 tokens: mma.sync m16n8k16 per warp (mainloop_ms8; m64n8 wgmma would make
//   ptxas serialize the whole kernel, C7511); <= 16: wgmma n16 with register epilogues; else wgmma n32 / 48 / 64 / 80
//   / 96 / 128 with staged epilogues (stmatrix -> 16-byte stores). GEMM2 tiles of <= 8-token blocks are split by K
//   over the 4 consumer warpgroups (64 tiles per block, run last in their own loop).
// - PDL: a programmatic dependent of route_scatter (waits before its first read of the tile list); post_sum overlaps
//   the GEMM2 tail (PDL): every GEMM2 tile releases done2[blk]; the kernel triggers post_sum after its own wait.
// Measured (H200, official-like routing, in-layer): T 753 264-279 us (5 big experts ~840 TFLOPS-equivalent per SM,
// 68% of the SM-time; 7 tiny experts 24%, decode-issue bound ~20-26 us per <= 8-token tile), T 3012 810 us, 16K
// ~3760 us; 98% of SM-time busy. History and every variant tried: NOTES_a2.md (v27 moe_f16, v29-v31, v39 w62b,
// Task 5 / 6) and VERSIONS.md.
// ================================================================================================================
namespace pf {

// ---- NVFP4 decode ----
// 16 E2M1 codes of one lane's k16 steps (2p, 2p + 1) (words q0, q1; bit layout fixed at prepare time: W62B) -> the raw
// A fragments of both steps (t: step 2p, u: step 2p + 1), each code as e2m1 * 2^-126. Layout and sequence from a
// bit-layout search (6 ALU ops + 2 shifts per word).
DEV void dec_w62b(uint32_t q0, uint32_t q1, uint32_t (&t)[4], uint32_t (&u)[4]) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = __funnelshift_r(q0, q0, 6), r1 = __funnelshift_r(q1, q1, 6);
  t[0] = (q0 << 6) & M;
  t[1] = (r0 << 2) & M;
  t[2] = q0 & M;
  t[3] = prmt(r0, q1, 0x6341) & M;
  u[0] = (r1 << 4) & M;
  u[1] = (q1 << 4) & M;
  u[2] = r1 & M;
  u[3] = (r0 & 0x01800180u) | (q1 & 0x80408040u);
}
// raw fragments times the converted block scale (FAST: sf * 2^118, exact)
template <bool FAST>
DEV void scale_frag(const uint32_t (&t)[4], uint32_t sp, uint32_t* a) {
  __nv_bfloat162 s = asb(sp);
  __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  if (!FAST) {
    const __nv_bfloat162 c100 = asb(0x71807180u);  // 2^100
    a[0] = asu(__hmul2(__hmul2(asb(t[0]), c100), slo));
    a[1] = asu(__hmul2(__hmul2(asb(t[1]), c100), shi));
    a[2] = asu(__hmul2(__hmul2(asb(t[2]), c100), slo));
    a[3] = asu(__hmul2(__hmul2(asb(t[3]), c100), shi));
  } else {
    a[0] = asu(__hmul2(asb(t[0]), slo));
    a[1] = asu(__hmul2(asb(t[1]), shi));
    a[2] = asu(__hmul2(asb(t[2]), slo));
    a[3] = asu(__hmul2(asb(t[3]), shi));
  }
}
// e4m3 scale bytes kb of (row g word, row g+8 word) -> bf16x2 (lo: row g, hi: row g+8).
// FAST: sf * 2^118 (positive normal scales). General: sf * 2^7 (and codes * 2^100 above): total 2^-19 vs FAST 2^-8.
template <bool FAST>
DEV uint32_t scale_pair(uint32_t s0, uint32_t s1, int kb) {
  const uint32_t sel = (uint32_t)kb | ((8u | kb) << 4) | ((4u + kb) << 8) | ((8u | kb) << 12);
  const uint32_t pr = prmt(s0, s1, sel);
  if (FAST) return pr * 16u + 0x77007700u;
  const uint32_t v = ((pr & 0x007F007Fu) << 4) | ((pr & 0x00800080u) << 8);
  return asu(__hmul2(asb(v), asb(0x7F007F00u)));
}

// ---- geometry ----
constexpr int NLOC = 32;           // local experts per GPU
constexpr int BM = 128;            // tokens per block
constexpr int NCWG = 4;            // consumer warpgroups; each owns MB of the tile's 4 m64 blocks
constexpr int MB = 4 / NCWG;
constexpr int NS = 6;              // ring slots (a 7th measured no faster)
constexpr int NPROD = 2;           // producer warps; producer PI fills the stages s = PI (mod NPROD)
static_assert(64 % NPROD == 0, "producers split each tile's stages evenly");
constexpr int XST = 128 * 128;     // token tile bytes per stage (128 rows x 64 k bf16)
constexpr int WST = 9216;          // weight bytes per stage: 4 blocks x 2048 B codes, then 4 blocks x 256 B scales
constexpr int KSTAGES = 64;        // 4096 / 64
constexpr int NCONS = NCWG * 128;  // consumer threads
constexpr int NTHREADS = NCONS + 128;  // producer warpgroup (warps 0 .. NPROD - 1 issue) + consumer warpgroups
// registers: the producer warpgroup gives back what the consumers take (launch allocation 65536 / NTHREADS)
constexpr int REG_CONS = 112;
constexpr int REG_PROD = 32;
// epilogue staging per consumer warpgroup: 128 token rows x (MB x 64 columns bf16 + 16 B pad)
constexpr int STG_STRIDE = MB * 128 + 16;
constexpr int STG_BYTES = 128 * STG_STRIDE;
// ring + staging + 1 KB alignment + barriers / tile queue (256) + ssm (512)
__host__ __device__ constexpr int smem_bytes() { return NS * (XST + WST) + NCWG * STG_BYTES + 1024 + 256 + 512; }

struct GemmParams {
  int* done2;           // per block: GEMM2 tiles completed (+4 per tile, +1 per K-split tile; complete at 64)
  const uint8_t* w;     // GEMM1 packed weights [32 experts][J row tiles][64 stages][WST]
  const float* gs;      // GEMM1 global scales [32]
  __nv_bfloat16* out;   // GEMM1 output (inter)
  const int4* tiles;    // tile list: (row0, nvalid, e | j << 8 | gemm << 16 | ks << 19 | kb << 20, block)
  const int* ntiles;    // [0] tile count; [4] the tile claim counter (zeroed by route_scatter)
  int J;                // GEMM1 row tiles per expert (32); GEMM2 has 16
  float gscale;         // extra factor folding the decode's power of two into the global scale
  float* ss;            // per route row: sum over columns of (bf16(y) * w1)^2 (zeroed by route_scatter)
  const float* w1;      // post-expert norm gain (1 + w), fp32 [4096]
  long long* dbg;       // unused (null); kept so the parameter layout (and the SASS) stays that of the board
  const uint8_t* w2;    // GEMM2 packed weights [32][16][64][WST]
  const float* gs2;     // GEMM2 global scales
  __nv_bfloat16* out2;  // GEMM2 output (y; reuses x's buffer: a block is rewritten only after its GEMM1)
  int* done;            // per block: GEMM1 warpgroup epilogues finished (complete at DONE_FULL)
  // narrow engine (moe_narrow.cuh): nowait = this wide launch is a programmatic dependent of the narrow kernel, which
  // waited for route_scatter (no griddepcontrol.wait here: it would wait for the narrow kernel's end); steal = after
  // the wide tiles, also claim narrow ones; nsms = the narrow kernel's grid (unused by the kernels)
  int nowait, steal, nsms;
};
constexpr int DONE_FULL = NCWG * 32;
struct TileInfo { int row0, nvalid, e, j, g, blk, ks, kb; };
// fields broadcast from lane 0 so the compiler knows they are warp-uniform
DEV TileInfo tile_info(const GemmParams& p, int tile) {
  const int4 tl = p.tiles[tile];
  TileInfo t;
  t.row0 = __shfl_sync(0xffffffffu, tl.x, 0);
  t.nvalid = __shfl_sync(0xffffffffu, tl.y, 0);
  const int z = __shfl_sync(0xffffffffu, tl.z, 0), w = __shfl_sync(0xffffffffu, tl.w, 0);
  t.e = z & 255; t.j = (z >> 8) & 255; t.g = (z >> 16) & 1; t.ks = (z >> 19) & 1; t.kb = (z >> 20) & 3; t.blk = w;
  return t;
}

// ---- ring ----
template <int NS_ = NS> DEV uint32_t ring_slot(uint32_t r) { return r % NS_; }
template <int NS_ = NS> DEV uint32_t ring_phase(uint32_t r) { return (r / NS_) & 1; }
template <int NS_ = NS> DEV void ring_next(uint32_t& slot, uint32_t& phase) {
  if (++slot == NS_) { slot = 0; phase ^= 1; }
}

// a stage's 4 k16 steps: word pairs (x, y) = steps (0, 1), (z, w) = steps (2, 3)
template <bool FAST, int MB_ = MB>
DEV void dequant_stage(const uint4 (&q)[MB_], const uint2 (&sc)[MB_], uint32_t (&a)[4][MB_][4]) {
#pragma unroll
  for (int m = 0; m < MB_; ++m) {
    uint32_t t[4], u[4];
    dec_w62b(q[m].x, q[m].y, t, u);
    scale_frag<FAST>(t, scale_pair<FAST>(sc[m].x, sc[m].y, 0), a[0][m]);
    scale_frag<FAST>(u, scale_pair<FAST>(sc[m].x, sc[m].y, 1), a[1][m]);
    dec_w62b(q[m].z, q[m].w, t, u);
    scale_frag<FAST>(t, scale_pair<FAST>(sc[m].x, sc[m].y, 2), a[2][m]);
    scale_frag<FAST>(u, scale_pair<FAST>(sc[m].x, sc[m].y, 3), a[3][m]);
  }
}

// opaque copy: a value ptxas cannot rematerialize (recompute) inside a loop; PIN mainloops keep their per-lane shared
// memory addresses in registers this way (moe_narrow: otherwise ptxas recomputes them every stage, ~16 instructions)
DEV uint32_t pin(uint32_t x) { asm volatile("" : "+r"(x)); return x; }

// ---- mainloops ----
// wgmma path (N >= 16): per stage, decode the warpgroup's MB blocks for 4 k16 steps, 4 x MB wgmma, then (while they
// run) wait for the next stage and load its weights, wait 0, release the stage. The ring slot / phase are tracked
// incrementally and the token descriptors are base + offset (low word: start address >> 4 | LBO; slot and k16 offsets
// never carry out of the 14-bit address field, smem < 256 KB).
template <int N, bool FAST, int NS_ = NS, int XST_ = XST, int MB_ = MB, bool PIN = false>
DEV void mainloop(float (&acc)[MB_][64], uint32_t xs_base, uint32_t ws_base, uint32_t full_base, uint32_t empty_base,
                  uint32_t& ring, int wg, int warp_in_wg, int lane) {
#pragma unroll
  for (int m = 0; m < MB_; ++m)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;
  uint4 q[MB_];
  uint2 sc[MB_];
  uint32_t slot = ring_slot<NS_>(ring), phase = ring_phase<NS_>(ring);
  const uint32_t dlo0 = ((xs_base & 0x3FFFF) >> 4) | 0x10000u;  // LBO 1
  const uint32_t ws_lane = ws_base + (warp_in_wg * 32 + lane) * 16, sc_lane = ws_base + 8192 + (warp_in_wg * 8 + (lane >> 2)) * 8;
  uint32_t wa[MB_], sa[MB_];  // PIN: per-block lane addresses, computed once
#pragma unroll
  for (int m = 0; m < MB_; ++m) {
    wa[m] = PIN ? pin(ws_lane + (MB_ * wg + m) * 2048) : 0;
    sa[m] = PIN ? pin(sc_lane + (MB_ * wg + m) * 256) : 0;
  }
  auto lds = [&](uint32_t sl) {
#pragma unroll
    for (int m = 0; m < MB_; ++m) {
      const int b = MB_ * wg + m;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q[m].x), "=r"(q[m].y), "=r"(q[m].z), "=r"(q[m].w)
                   : "r"(PIN ? wa[m] + sl * WST : ws_lane + sl * WST + b * 2048));
      asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(sc[m].x), "=r"(sc[m].y)
                   : "r"(PIN ? sa[m] + sl * WST : sc_lane + sl * WST + b * 256));
    }
  };
  mbar_wait(full_base + slot * 8, phase);
  lds(slot);
#pragma unroll 1
  for (int s = 0; s < KSTAGES; ++s) {
    uint32_t a[4][MB_][4];
    dequant_stage<FAST, MB_>(q, sc, a);
    const uint32_t dlo = dlo0 + slot * (XST_ >> 4);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint64_t desc = ((uint64_t)0x40000040u << 32) | (dlo + 2 * kb);
#pragma unroll
      for (int m = 0; m < MB_; ++m) wgmma_rs<N>(acc[m], a[kb][m], desc);
    }
    wg_commit();
    const uint32_t cur = slot;
    ring_next<NS_>(slot, phase);
    if (s + 1 < KSTAGES) {
      mbar_wait(full_base + slot * 8, phase);
      lds(slot);
    }
    wg_wait0();
#pragma unroll
    for (int m = 0; m < MB_; ++m)
#pragma unroll
      for (int i = 0; i < N / 2; ++i) fence_acc(acc[m][i]);
    __syncwarp();  // the slot's reads (weights by LDS, tokens by wgmma) are complete: no proxy fence needed
    if (lane == 0) mbar_arrive(empty_base + cur * 8);
  }
  ring += KSTAGES;
}

// mma.sync path (<= 8 tokens): m16n8k16 per warp (synchronous per warp: no warpgroup commit / wait). Same ring and
// packed A fragments (a warp's slice of the m64 wgmma A fragment is an m16n8k16 A fragment); B fragments by ldmatrix
// from the 128B-swizzled token tile (token row r at r * 128, 16-byte k-chunk c at (c ^ (r & 7)) * 16); accumulators
// = the m64n8 layout, so epilogue_small<G, 8> stores them. nst stages (64; 16 for K-split tiles).
template <bool FAST, int NS_ = NS, int XST_ = XST, int MB_ = MB, bool PIN = false>
DEV void mainloop_ms8(float (&acc)[MB_][64], uint32_t xs_base, uint32_t ws_base, uint32_t full_base, uint32_t empty_base,
                      uint32_t& ring, int wg, int warp_in_wg, int lane, int nst) {
#pragma unroll
  for (int m = 0; m < MB_; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[m][i] = 0.f;
  uint4 q[MB_];
  uint2 sc[MB_];
  uint32_t slot = ring_slot<NS_>(ring), phase = ring_phase<NS_>(ring);
  const uint32_t ws_lane = ws_base + (warp_in_wg * 32 + lane) * 16, sc_lane = ws_base + 8192 + (warp_in_wg * 8 + (lane >> 2)) * 8;
  // ldmatrix.x4 row addresses: matrix i = lane >> 3 (16-byte k-chunk 4 p + i), token row r = lane & 7
  const int lr = lane & 7, li = lane >> 3;
  const uint32_t xs_lane = xs_base + lr * 128;
  uint32_t wa[MB_], sa[MB_];  // PIN: per-block lane addresses and the two ldmatrix addresses, computed once
#pragma unroll
  for (int m = 0; m < MB_; ++m) {
    wa[m] = PIN ? pin(ws_lane + (MB_ * wg + m) * 2048) : 0;
    sa[m] = PIN ? pin(sc_lane + (MB_ * wg + m) * 256) : 0;
  }
  const uint32_t xa0 = PIN ? pin(xs_lane + (((0 + li) ^ lr) << 4)) : 0, xa1 = PIN ? pin(xs_lane + (((4 + li) ^ lr) << 4)) : 0;
  auto lds = [&](uint32_t sl) {
#pragma unroll
    for (int m = 0; m < MB_; ++m) {
      const int b = MB_ * wg + m;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q[m].x), "=r"(q[m].y), "=r"(q[m].z), "=r"(q[m].w)
                   : "r"(PIN ? wa[m] + sl * WST : ws_lane + sl * WST + b * 2048));
      asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(sc[m].x), "=r"(sc[m].y)
                   : "r"(PIN ? sa[m] + sl * WST : sc_lane + sl * WST + b * 256));
    }
  };
  mbar_wait(full_base + slot * 8, phase);
  lds(slot);
#if MOE_MS8LEAN
  // m1d: the last stage peeled (no conditional wait / LDS in the loop body), and no proxy fence before the release:
  // the slot's generic reads (LDS, ldmatrix) have been consumed by the decode / HMMAs before the arrive (the release
  // that the producer's TMA refill waits for), as in the wgmma path and CUTLASS / DeepGEMM consumers
  auto body = [&](auto last_tag) {
    constexpr bool last = decltype(last_tag)::value;
    uint32_t a[4][MB_][4];
    dequant_stage<FAST, MB_>(q, sc, a);
    const uint32_t xsl = xs_lane + slot * XST_;
    uint32_t bf[8];
    ldsm_x4(PIN ? xa0 + slot * XST_ : xsl + (((0 + li) ^ lr) << 4), bf[0], bf[1], bf[2], bf[3]);  // k16 steps 0, 1
    ldsm_x4(PIN ? xa1 + slot * XST_ : xsl + (((4 + li) ^ lr) << 4), bf[4], bf[5], bf[6], bf[7]);  // k16 steps 2, 3
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int m = 0; m < MB_; ++m) hmma16816(acc[m], a[kb][m], bf[2 * kb], bf[2 * kb + 1]);
    const uint32_t cur = slot;
    ring_next<NS_>(slot, phase);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty_base + cur * 8);
    if constexpr (!last) {
      mbar_wait(full_base + slot * 8, phase);
      lds(slot);
    }
  };
#pragma unroll 1
  for (int s = 0; s + 1 < nst; ++s) body(std::false_type{});
  body(std::true_type{});
#else
#pragma unroll 1
  for (int s = 0; s < nst; ++s) {
    uint32_t a[4][MB_][4];
    dequant_stage<FAST, MB_>(q, sc, a);
    const uint32_t xsl = xs_lane + slot * XST_;
    uint32_t bf[8];
    ldsm_x4(PIN ? xa0 + slot * XST_ : xsl + (((0 + li) ^ lr) << 4), bf[0], bf[1], bf[2], bf[3]);  // k16 steps 0, 1
    ldsm_x4(PIN ? xa1 + slot * XST_ : xsl + (((4 + li) ^ lr) << 4), bf[4], bf[5], bf[6], bf[7]);  // k16 steps 2, 3
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int m = 0; m < MB_; ++m) hmma16816(acc[m], a[kb][m], bf[2 * kb], bf[2 * kb + 1]);
    const uint32_t cur = slot;
    ring_next<NS_>(slot, phase);
    fence_proxy_async_smem();  // generic reads of the slot (LDS, ldmatrix) before its async (TMA) refill
    __syncwarp();
    if (lane == 0) mbar_arrive(empty_base + cur * 8);
    if (s + 1 < nst) {
      mbar_wait(full_base + slot * 8, phase);
      lds(slot);
    }
  }
#endif
  ring += nst;
}

// ---- epilogues ----
// K-split GEMM2 tile of a <= 8-token block = 64 rows (block kb of row tile j) x 4096 k: the producer put k-stage
// 4 ss + q of block kb where block q's weights normally are and its token box at box q, so consumer warpgroup q ran
// mainloop_ms8 on xs + 4096 q over 16 slots. Warpgroups 1-3 hand their partial accumulators (4 floats per thread) to
// warpgroup 0 through their staging buffers; warpgroup 0 stores y for columns 256 j + 64 kb + 16 w + g (+ 8) and the
// per-token sums of squares; the barrier sequence matches the staged epilogue's (all consumers, before ssm use and
// after).
template <int SB = STG_BYTES>
DEV void epilogue_ks(float (&acc)[MB][64], const GemmParams& p, const float* gs, __nv_bfloat16* out, uint8_t* stg_base,
                     float* ssm, int row0, int nvalid, int e, int j, int kb, int wg, int warp_in_wg, int lane) {
  const int g = lane >> 2, t = lane & 3, tid = warp_in_wg * 32 + lane;
  const float gsc = gs[e] * p.gscale;  // issued before the barriers: their L2 round trips overlap them
  const int c0 = 256 * j + 64 * kb + 16 * warp_in_wg + g;
  const float wa = p.w1[c0], wb = p.w1[c0 + 8];
  named_bar(1 + NCWG, NCONS);
  if (wg != 0)
    *reinterpret_cast<float4*>(stg_base + wg * SB + tid * 16) =
        make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
  named_bar(1 + NCWG, NCONS);
  if (wg == 0) {
    float v[4] = {acc[0][0], acc[0][1], acc[0][2], acc[0][3]};
#pragma unroll
    for (int q = 1; q < NCWG; ++q) {
      const float4 u = *reinterpret_cast<const float4*>(stg_base + q * SB + tid * 16);
      v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
    }
    __nv_bfloat16* op = out + (size_t)row0 * 4096 + c0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = 2 * t + h;
      const __nv_bfloat16 ya = __float2bfloat16_rn(v[h] * gsc), yb = __float2bfloat16_rn(v[2 + h] * gsc);
      if (n < nvalid) {
        op[(size_t)n * 4096] = ya;
        op[(size_t)n * 4096 + 8] = yb;
      }
      const float fa = __bfloat162float(ya) * wa, fb = __bfloat162float(yb) * wb;
      float sq = fa * fa + fb * fb;
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (g == 0) atomicAdd(ssm + n, sq);
    }
  }
  named_bar(1 + NCWG, NCONS);
  if (wg == 0) {
    if (tid < nvalid) atomicAdd(p.ss + row0 + tid, ssm[tid]);
    ssm[tid] = 0.f;
  }
}

// Staged epilogue (N >= 32): accumulators -> bf16 tile in the warpgroup's staging buffer (stmatrix.trans, token-major)
// -> 16-byte stores. G 0 (GEMM1): SwiGLU (block rows g = gate channel, g + 8 = up channel) -> inter[row][128 j + ch].
// G 1 (GEMM2): y[row][256 j + col] and each row's sum of squares of (bf16(y) * w1) (shuffles, then shared atomics
// across the warpgroups, then one global atomic per row).
template <int G, int N>
DEV void epilogue(float (&acc)[MB][64], const GemmParams& p, const float* gs, __nv_bfloat16* out, uint8_t* stg,
                  float* ssm, int row0, int nvalid, int e, int j, int wg, int warp_in_wg, int lane) {
  const float gsc = gs[e] * p.gscale;
  const int tid = warp_in_wg * 32 + lane;
  float4 wa = make_float4(0.f, 0.f, 0.f, 0.f), wb = wa;
  if (G != 0) {  // GEMM2: this thread's 8 columns of (1 + w), loaded before the barriers (L2 round trip overlapped)
    const float* w1p = p.w1 + 256 * j + MB * 64 * wg + (tid % (MB * 8)) * 8;
    wa = *reinterpret_cast<const float4*>(w1p);
    wb = *reinterpret_cast<const float4*>(w1p + 4);
  }
  if (G == 0) named_bar(1 + wg, 128);
  else named_bar(1 + NCWG, NCONS);
  if (G == 0) {
    // channel within this warpgroup's MB*32: 32 m + 8 w + g; tile channel = 32 (MB wg + m) + 8 w + g
    // stmatrix.trans: 8x8 blocks (channels 8w..8w+7 x 8 tokens) stored token-major; x4 = 4 token groups
    const uint32_t stg_s = smem_u32(stg);
#pragma unroll
    for (int m = 0; m < MB; ++m) {
#pragma unroll
      for (int jq = 0; jq < (N + 31) / 32; ++jq) {  // N = 48 / 80: the last group's upper tokens are never copied out
        uint32_t r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int jn = 4 * jq + k;
          float v[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            // token groups past N (N = 48 / 80) are never stored: no reads of accumulators the mainloop left undefined
            // (their live ranges across the mainloop make ptxas serialize the wgmma: C7511)
            const float gt = 8 * jn < N ? acc[m][4 * jn + h] * gsc : 0.f, up = 8 * jn < N ? acc[m][4 * jn + 2 + h] * gsc : 0.f;
            v[h] = gt / (1.f + __expf(-gt)) * up;
          }
          r[k] = pack_bf16(v[0], v[1]);
        }
        stsm_x4_trans(stg_s + (32 * jq + lane) * STG_STRIDE + (32 * m + 8 * warp_in_wg) * 2, r[0], r[1], r[2], r[3]);
      }
    }
    named_bar(1 + wg, 128);
    // MB*32 channels = MB*64 B per token row: MB*4 x 16 B
    constexpr int CPR = MB * 4;
    __nv_bfloat16* outp = out + (size_t)row0 * 4096 + 128 * j + MB * 32 * wg;
    for (int i = tid; i < nvalid * CPR; i += 128) {
      const int r = i / CPR, c = i % CPR;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * STG_STRIDE + c * 16);
      *reinterpret_cast<uint4*>(outp + (size_t)r * 4096 + c * 8) = v;
    }
  } else {
    // col within this warpgroup's MB*64: 64 m + 16 w + g (+8); tile col = 64 (MB wg + m) + 16 w + g
    // stmatrix.trans: per token group pair, 4 blocks (rows g / g+8 x 2 token groups) stored token-major
    const uint32_t stg_s = smem_u32(stg);
    const int kq = lane >> 3, kr = lane & 7;
#pragma unroll
    for (int m = 0; m < MB; ++m) {
#pragma unroll
      for (int q = 0; q < N / 16; ++q) {
        const int j0 = 2 * q, j1 = 2 * q + 1;
        stsm_x4_trans(stg_s + (16 * q + 8 * (kq >> 1) + kr) * STG_STRIDE + (64 * m + 16 * warp_in_wg + 8 * (kq & 1)) * 2,
                      pack_bf16(acc[m][4 * j0] * gsc, acc[m][4 * j0 + 1] * gsc),
                      pack_bf16(acc[m][4 * j0 + 2] * gsc, acc[m][4 * j0 + 3] * gsc),
                      pack_bf16(acc[m][4 * j1] * gsc, acc[m][4 * j1 + 1] * gsc),
                      pack_bf16(acc[m][4 * j1 + 2] * gsc, acc[m][4 * j1 + 3] * gsc));
      }
    }
    named_bar(1 + wg, 128);
    // copy-out, accumulating each row's sum of squares of (bf16(y) * w1) over this warpgroup's columns:
    // CPR consecutive threads share a row (shuffle-reduced), then shared atomics across the warpgroups
    constexpr int CPR = MB * 8;
    __nv_bfloat16* outp = out + (size_t)row0 * 4096 + 256 * j + MB * 64 * wg;
    for (int i = tid; i < N * CPR; i += 128) {
      const int r = i / CPR, c = i % CPR;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * STG_STRIDE + c * 16);
      if (r < nvalid)  // explicit 16-byte store: the plain uint4 store here compiled to 4 x 4-byte STG.E
        asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(outp + (size_t)r * 4096 + c * 8), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v);
      const float2 f0 = __bfloat1622float2(hv[0]), f1 = __bfloat1622float2(hv[1]);
      const float2 f2 = __bfloat1622float2(hv[2]), f3 = __bfloat1622float2(hv[3]);
      float sq = (f0.x * wa.x) * (f0.x * wa.x) + (f0.y * wa.y) * (f0.y * wa.y) + (f1.x * wa.z) * (f1.x * wa.z) +
                 (f1.y * wa.w) * (f1.y * wa.w) + (f2.x * wb.x) * (f2.x * wb.x) + (f2.y * wb.y) * (f2.y * wb.y) +
                 (f3.x * wb.z) * (f3.x * wb.z) + (f3.y * wb.w) * (f3.y * wb.w);
#pragma unroll
      for (int d = CPR / 2; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
      if (c == 0) atomicAdd(ssm + r, sq);
    }
    named_bar(1 + NCWG, NCONS);
    if (wg == 0) {
      if (tid < nvalid) atomicAdd(p.ss + row0 + tid, ssm[tid]);
      ssm[tid] = 0.f;
    }
  }
}

// Register epilogue (N 8 / 16): stores straight from the accumulators (a few KB per tile, no staging). Accumulator
// layout of m64nN per thread: acc[4 jn + {0, 1}] = (row g, tokens 8 jn + 2 t + {0, 1}), acc[4 jn + {2, 3}] = (row g + 8,
// same tokens); rows of warp w's m16 slice of block MB wg + m.
template <int G, int N, int MB_ = MB, int NCW_ = NCWG>
DEV void epilogue_small(float (&acc)[MB_][64], const GemmParams& p, const float* gs, __nv_bfloat16* out, float* ssm,
                        int row0, int nvalid, int e, int j, int wg, int warp_in_wg, int lane, int bar_all = 1 + NCW_) {
  const float gsc = gs[e] * p.gscale;
  const int g = lane >> 2, t = lane & 3, tid = warp_in_wg * 32 + lane;
  if (G == 0) {
    // GEMM1: row g = gate, g + 8 = up of channel 32 (MB wg + m) + 8 w + g of row tile j (128 channels)
#pragma unroll
    for (int m = 0; m < MB_; ++m) {
      __nv_bfloat16* op = out + (size_t)row0 * 4096 + 128 * j + 32 * (MB_ * wg + m) + 8 * warp_in_wg + g;
#pragma unroll
      for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = 8 * jn + 2 * t + h;
          const float gt = acc[m][4 * jn + h] * gsc, up = acc[m][4 * jn + 2 + h] * gsc;
          if (n < nvalid) op[(size_t)n * 4096] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
        }
    }
  } else {
    // GEMM2: rows g / g + 8 are output columns 64 (MB wg + m) + 16 w + g (+ 8) of row tile j (256 columns); each
    // token's sum of squares of bf16(y) (1 + w) over the tile's columns goes through ssm as in the staged epilogue
    named_bar(bar_all, NCW_ * 128);
    float sq[N / 8][2];
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) sq[jn][0] = sq[jn][1] = 0.f;
#pragma unroll
    for (int m = 0; m < MB_; ++m) {
      const int c0 = 256 * j + 64 * (MB_ * wg + m) + 16 * warp_in_wg + g;
      const float wa = p.w1[c0], wb = p.w1[c0 + 8];
      __nv_bfloat16* op = out + (size_t)row0 * 4096 + c0;
#pragma unroll
      for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = 8 * jn + 2 * t + h;
          const __nv_bfloat16 ya = __float2bfloat16_rn(acc[m][4 * jn + h] * gsc);
          const __nv_bfloat16 yb = __float2bfloat16_rn(acc[m][4 * jn + 2 + h] * gsc);
          if (n < nvalid) {
            op[(size_t)n * 4096] = ya;
            op[(size_t)n * 4096 + 8] = yb;
          }
          const float fa = __bfloat162float(ya) * wa, fb = __bfloat162float(yb) * wb;
          sq[jn][h] += fa * fa + fb * fb;
        }
    }
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v = sq[jn][h];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (g == 0) atomicAdd(ssm + 8 * jn + 2 * t + h, v);
      }
    named_bar(bar_all, NCW_ * 128);
    if (wg == 0) {
      if (tid < nvalid) atomicAdd(p.ss + row0 + tid, ssm[tid]);
      ssm[tid] = 0.f;
    }
  }
}

// ---- tile queue: tq_base + 16 k = tq_full[k] (count 1), + 16 k + 8 = tq_empty[k] (one arrive per reader) ----
DEV uint32_t tq_full(uint32_t tq_base, int k) { return tq_base + 16 * k; }
DEV uint32_t tq_empty(uint32_t tq_base, int k) { return tq_base + 16 * k + 8; }
constexpr int TQ_READERS = NPROD - 1 + NCWG * 4;  // other producer warps + consumer warps
// whole warp: wait for queue entry tk, read it (broadcast from lane 0, so the compiler knows it is warp-uniform),
// lane 0 releases the entry
DEV int tq_read(uint32_t tq_base, const int* tqs, int& tk, uint32_t& tph, int lane) {
  mbar_wait(tq_full(tq_base, tk), tph);
  const int tile = __shfl_sync(0xffffffffu, tqs[tk], 0);
  if (lane == 0) mbar_arrive(tq_empty(tq_base, tk));
  if (++tk == 2) { tk = 0; tph ^= 1; }
  return tile;
}

// ---- producer ----
// Producer warp PI of NPROD: fills the ring stages s = PI (mod NPROD) of every tile of this CTA (lane 0 issues the
// copies). One thread's serial wait / expect_tx / copy-issue loop alone falls behind four consumer warpgroups. Whole
// warps and lane-0 broadcasts keep the loop state in uniform registers (the copies take uniform operands).
// Producer 0 claims tiles (a CTA's next tile once its current tile's copies are issued) and publishes them (-1: none
// left); a GEMM2 tile is published only once its block's GEMM1 output is complete.
template <int PI>
DEV void producer(const CUtensorMap* tmx, const CUtensorMap* tmx2, const GemmParams& p, int ntiles, uint32_t xs_base,
                  uint32_t ws_base, uint32_t full_base, uint32_t empty_base, uint32_t tq_base, int* tqs, int lane) {
  if (PI == 0 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx2) : "memory");
  }
  // behind the narrow kernel (no grid wait here): route_scatter's generic stores (the scattered tokens xp) reach this
  // grid through the narrow kernel's gpu-scope release before its trigger (moe_narrow.cuh); thread synchronization is
  // not a proxy fence, so order them before this warp's TMA (async-proxy) reads, as for GEMM2's inputs below
  if (p.nowait) fence_proxy_async_global();
  const uint64_t pol_w = policy_evict_first();
  // tiles [0, nwide): counter ntiles[4]; with the narrow engine, [nwide, ntiles) are the narrow tiles (counter
  // ntiles[5], shared with moe_narrow), claimed here only after the wide ones (steal)
  int* ctr = const_cast<int*>(p.ntiles) + 4;
  const int nwide = p.ntiles[6];
  bool wdone = false;  // lane 0's
  auto claim = [&]() -> int {
    int v = 0;
    if (lane == 0) {
      if (!wdone) {
        v = atomicAdd(ctr, 1);
        wdone = v >= nwide;
      }
      if (wdone) v = p.steal ? nwide + atomicAdd(ctr + 1, 1) : ntiles;
    }
    return __shfl_sync(0xffffffffu, v, 0);
  };
  int slot = PI, tk = 0;
  uint32_t phase = 0, tph = 0;
  int next = 0;
  if (PI == 0) next = claim();
  auto get_tile = [&]() -> int {
    int tile;
    if (PI == 0) {
      tile = next < ntiles ? next : -1;
      if (tile >= 0) {  // a GEMM2 tile waits until its block's GEMM1 output is complete
        const TileInfo ti = tile_info(p, tile);
        if (ti.g == 1)
          while (ld_acquire_gpu(p.done + ti.blk) < DONE_FULL) __nanosleep(256);
      }
      mbar_wait(tq_empty(tq_base, tk), tph ^ 1);
      if (lane == 0) {
        tqs[tk] = tile;
        mbar_arrive(tq_full(tq_base, tk));
      }
      if (++tk == 2) { tk = 0; tph ^= 1; }
    } else {
      tile = tq_read(tq_base, tqs, tk, tph, lane);
    }
    return tile;
  };
  int ks_first = -1;
  for (;;) {
    const int tile = get_tile();
    if (tile < 0) break;
    const TileInfo ti = tile_info(p, tile);
    const int row0 = ti.row0, nb = (ti.nvalid + 31) >> 5;
    const bool g2 = ti.g == 1;
    if (g2) fence_proxy_async_global();  // GEMM1's generic stores (acquired above) before these TMA reads
    const uint8_t* wsrc = (g2 ? p.w2 : p.w) + ((size_t)(ti.e * (g2 ? 16 : p.J) + ti.j) * KSTAGES) * WST;
    const CUtensorMap* tm = g2 ? tmx2 : tmx;
    if (ti.ks) {  // K-split tiles: the tail loop below (see the consumers)
      ks_first = tile;
      break;
    }
    for (int s = PI; s < KSTAGES; s += NPROD) {
      mbar_wait(empty_base + slot * 8, phase ^ 1);
      if (lane == 0) {
        const uint32_t fb = full_base + slot * 8;
        mbar_expect_tx(fb, WST + nb * 4096);
        bulk_load(ws_base + slot * WST, wsrc + (size_t)s * WST, WST, fb, pol_w);
        for (int c = 0; c < nb; ++c) tma_load_2d(xs_base + slot * XST + c * 4096, tm, fb, s * 64, row0 + 32 * c);
      }
      slot += NPROD;
      if (slot >= NS) { slot -= NS; phase ^= 1; }
    }
    // this CTA is a few stages from free: claim its next tile
    if (PI == 0) next = claim();
  }
  if (ks_first >= 0) {  // 16 slots of 4 k-stages per K-split tile
    for (int tile = ks_first; tile >= 0; tile = get_tile()) {
      const TileInfo ti = tile_info(p, tile);
      fence_proxy_async_global();
      const uint8_t* wsrc = p.w2 + ((size_t)(ti.e * 16 + ti.j) * KSTAGES) * WST;
#pragma unroll 1
      for (int s = PI; s < KSTAGES / 4; s += NPROD) {
        mbar_wait(empty_base + slot * 8, phase ^ 1);
        if (lane == 0) {
          const uint32_t fb = full_base + slot * 8;
          // k-stages 4 s + q of block kb -> block q's place, token box q (nb == 1)
          mbar_expect_tx(fb, 4 * (2048 + 256 + 4096));
#pragma unroll 1
          for (int q = 0; q < 4; ++q) {
            const uint8_t* src = wsrc + (size_t)(4 * s + q) * WST;
            bulk_load(ws_base + slot * WST + q * 2048, src + ti.kb * 2048, 2048, fb, pol_w);
            bulk_load(ws_base + slot * WST + 8192 + q * 256, src + 8192 + ti.kb * 256, 256, fb, pol_w);
            tma_load_2d(xs_base + slot * XST + q * 4096, tmx2, fb, (4 * s + q) * 64, ti.row0);
          }
        }
        slot += NPROD;
        if (slot >= NS) { slot -= NS; phase ^= 1; }
      }
      if (PI == 0) next = claim();
    }
  }
}

// ---- helper-warp epilogue (hepi) for the staged (N >= 32) tiles ----
// The consumers only stage a wide tile's bf16 result in their staging buffers (stmatrix, the same math as epilogue<>
// above) and go on to their next tile; the producer warpgroup's two spare warps (the helpers) copy the staged tile out
// to global memory, add GEMM2's per-row sums of squares, and release the block's done / done2 counter, under the
// consumers' next mainloop. One staging buffer (no smem left for two): named barrier BAR_FREE (helpers arrive, the
// 512 consumers sync) says the helpers are done reading it, BAR_STAGED (consumers arrive, helpers sync) hands over a
// staged tile, described by the record hof[] in the barrier area. Helpers are retired (record nvalid = -1) before the
// K-split tiles, which use the staging buffers themselves.
constexpr int BAR_FREE = 6, BAR_STAGED = 7, BAR_HELP = 8;
// MOE_WGFREE (m1d): one BAR_FREE per consumer warpgroup (BAR_FREE0 + wg; that warpgroup + the helpers): the helpers
// arrive on all four after a copy-out, a warpgroup waits only for its own, so the warpgroups no longer re-synchronize
// at every staged tile (BAR_STAGED stays common: the helpers need all four buffers). A warpgroup can stage tile k + 1
// (and rewrite hof) only after the helpers finished tile k, which needed every warpgroup's BAR_STAGED arrival for k,
// so neither barrier sees arrivals of two rounds at once.
#ifndef MOE_WGFREE
#define MOE_WGFREE 1
#endif
constexpr int BAR_FREE0 = 9;
constexpr int NHELP = 64;                  // warps 2 and 3 (NPROD = 2 producers are warps 0 and 1)
constexpr int HB_THREADS = NCONS + NHELP;  // participants of BAR_FREE / BAR_STAGED
constexpr int HBW_THREADS = 128 + NHELP;   // participants of BAR_FREE0 + wg
static_assert(BAR_FREE0 + NCWG <= 16, "named barriers");
DEV void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// consumer side: wait until the helpers released this warpgroup's staging buffer
DEV void wait_free(int wg) {
  if (MOE_WGFREE) named_bar(BAR_FREE0 + wg, HBW_THREADS);
  else named_bar(BAR_FREE, HB_THREADS);
}
// helper side: release the staging buffers
DEV void release_free() {
  if (MOE_WGFREE) {
#pragma unroll
    for (int w = 0; w < NCWG; ++w) bar_arrive(BAR_FREE0 + w, HBW_THREADS);
  } else {
    bar_arrive(BAR_FREE, HB_THREADS);
  }
}
constexpr int HOF_OFF = 160;               // hof[8] at bar_base + 160 (barriers / tile queue use bytes 0 .. 135)
static_assert(NPROD == 2, "helpers are the producer warpgroup's warps 2 and 3");
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV int lds32(uint32_t a) { int v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
// 16-byte global stores without a memory clobber (the copy-out's loads may be issued ahead of them)
DEV void stg128_if(void* p, const uint4& v, bool ok) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q st.global.v4.b32 [%0], {%1, %2, %3, %4};\n}\n" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"((int)ok));
}
DEV void stg128(void* p, const uint4& v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// consumer side of a staged tile: wait until the helpers released the staging buffer, then stage (G 0: SwiGLU,
// G 1: y), token-major, exactly as epilogue<G, N> does
template <int G, int N>
DEV void epilogue_stage(float (&acc)[MB][64], const float* gs, float gscale, uint8_t* stg, int e, int wg, int warp_in_wg,
                        int lane) {
  const float gsc = gs[e] * gscale;  // issued before the barrier: its L2 round trip overlaps it
  wait_free(wg);
  const uint32_t stg_s = smem_u32(stg);
  if (G == 0) {
#pragma unroll
    for (int m = 0; m < MB; ++m) {
#pragma unroll
      for (int jq = 0; jq < (N + 31) / 32; ++jq) {
        uint32_t r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int jn = 4 * jq + k;
          float v[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float gt = 8 * jn < N ? acc[m][4 * jn + h] * gsc : 0.f, up = 8 * jn < N ? acc[m][4 * jn + 2 + h] * gsc : 0.f;
            v[h] = gt / (1.f + __expf(-gt)) * up;
          }
          r[k] = pack_bf16(v[0], v[1]);
        }
        stsm_x4_trans(stg_s + (32 * jq + lane) * STG_STRIDE + (32 * m + 8 * warp_in_wg) * 2, r[0], r[1], r[2], r[3]);
      }
    }
  } else {
    const int kq = lane >> 3, kr = lane & 7;
#pragma unroll
    for (int m = 0; m < MB; ++m) {
#pragma unroll
      for (int q = 0; q < N / 16; ++q) {
        const int j0 = 2 * q, j1 = 2 * q + 1;
        stsm_x4_trans(stg_s + (16 * q + 8 * (kq >> 1) + kr) * STG_STRIDE + (64 * m + 16 * warp_in_wg + 8 * (kq & 1)) * 2,
                      pack_bf16(acc[m][4 * j0] * gsc, acc[m][4 * j0 + 1] * gsc),
                      pack_bf16(acc[m][4 * j0 + 2] * gsc, acc[m][4 * j0 + 3] * gsc),
                      pack_bf16(acc[m][4 * j1] * gsc, acc[m][4 * j1 + 1] * gsc),
                      pack_bf16(acc[m][4 * j1 + 2] * gsc, acc[m][4 * j1 + 3] * gsc));
      }
    }
  }
}

// helper warps hw = 0, 1: copy each staged tile out, rows interleaved between the two warps. GEMM1: a row is 128
// channels = 16 chunks of 16 B (4 per warpgroup's staging), two rows per warp instruction. GEMM2: a row is 256 columns =
// 32 chunks (8 per warpgroup), one row per warp instruction; its sum of squares of (bf16(y) * w1) is reduced over the
// warp and added to ss with one atomic per row and tile (as the consumers' version: one per row and tile).
DEV void helper(const GemmParams& p, uint32_t stg_s, uint32_t hof_s, int hw, int lane) {
  release_free();  // the staging buffers start free
  for (;;) {
    named_bar(BAR_STAGED, HB_THREADS);
    const int row0 = lds32(hof_s), nvalid = lds32(hof_s + 4), j = lds32(hof_s + 8), g = lds32(hof_s + 12);
    const int blk = lds32(hof_s + 16);
    if (nvalid < 0) return;
    if (g == 0) {
      // GEMM1: 2 rows per warp instruction (lane >> 4), 2 instructions in flight (rows r + 4 k), loads before stores
      const int c = lane & 15;
      const uint32_t src = stg_s + (c >> 2) * STG_BYTES + (c & 3) * 16;
      __nv_bfloat16* outp = p.out + (size_t)row0 * 4096 + 128 * j + c * 8;
#pragma unroll 1
      for (int r = 2 * hw + (lane >> 4); r < nvalid; r += 8) {
        uint4 v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if (r + 4 * k < nvalid) v[k] = lds128(src + (r + 4 * k) * STG_STRIDE);
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if (r + 4 * k < nvalid) stg128(outp + (size_t)(r + 4 * k) * 4096, v[k]);
      }
    } else {
      // GEMM2: one row per warp instruction, 2 rows per iteration (r, r + 2; branch-free: a row past nvalid re-reads
      // row r and stores nothing); each lane's 8-column partial sums of squares of the 2 rows are reduce-scattered
      // over the warp (5 shuffles), lanes 0 / 16 add rows r / r + 2
      const float* w1p = p.w1 + 256 * j + lane * 8;  // this lane's 8 columns of (1 + w)
      const uint32_t src = stg_s + (lane >> 3) * STG_BYTES + (lane & 7) * 16;
      __nv_bfloat16* outp = p.out2 + (size_t)row0 * 4096 + 256 * j + lane * 8;
      const bool b4 = (lane & 16) != 0;
#pragma unroll 1
      for (int r = hw; r < nvalid; r += 4) {
        const float4 wa = __ldg(reinterpret_cast<const float4*>(w1p)), wb = __ldg(reinterpret_cast<const float4*>(w1p + 4));
        float sq[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int rk = r + 2 * k;
          const bool ok = rk < nvalid;
          const uint4 v = lds128(src + (ok ? rk : r) * STG_STRIDE);
          stg128_if(outp + (size_t)rk * 4096, v, ok);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v);
          const float2 f0 = __bfloat1622float2(hv[0]), f1 = __bfloat1622float2(hv[1]);
          const float2 f2 = __bfloat1622float2(hv[2]), f3 = __bfloat1622float2(hv[3]);
          const float q = (f0.x * wa.x) * (f0.x * wa.x) + (f0.y * wa.y) * (f0.y * wa.y) + (f1.x * wa.z) * (f1.x * wa.z) +
                          (f1.y * wa.w) * (f1.y * wa.w) + (f2.x * wb.x) * (f2.x * wb.x) + (f2.y * wb.y) * (f2.y * wb.y) +
                          (f3.x * wb.z) * (f3.x * wb.z) + (f3.y * wb.w) * (f3.y * wb.w);
          sq[k] = ok ? q : 0.f;
        }
        float t = b4 ? sq[1] : sq[0];
        t += __shfl_xor_sync(0xffffffffu, b4 ? sq[0] : sq[1], 16);
        t += __shfl_xor_sync(0xffffffffu, t, 8);
        t += __shfl_xor_sync(0xffffffffu, t, 4);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        const int rr = r + (b4 ? 2 : 0);
        if ((lane & 15) == 0 && rr < nvalid) atomicAdd(p.ss + row0 + rr, t);
      }
    }
    // both helper warps' stores and atomics, then one cumulative release of the tile (4 = a whole tile, as the
    // consumers' 4 x 1 for GEMM1 / 1 x 4 for GEMM2), then the staging buffer and hof[] are free again
    named_bar(BAR_HELP, NHELP);
    if (hw == 0 && lane == 0) red_release_gpu_add((g == 0 ? p.done : p.done2) + blk, 4);
    release_free();
  }
}

// ---- wide tiles: mainloop + staged epilogue, G 0 = GEMM1 (x, W13 -> inter), G 1 = GEMM2 (inter, W2 -> y) ----
// (HEPI: the consumers only stage the tile and the consumer loop hands it to the helpers; else the consumers' own
// staged epilogue)
template <int N, int G, bool FAST, bool HEPI>
DEV void wide_tile(float (&acc)[MB][64], const GemmParams& p, uint32_t xs_base, uint32_t ws_base, uint32_t full_base,
                   uint32_t empty_base, uint32_t& ring, uint8_t* stg, float* ssm, int row0, int nvalid, int e, int j,
                   int wg, int warp_in_wg, int lane) {
  mainloop<N, FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane);
  if constexpr (HEPI) epilogue_stage<G, N>(acc, G ? p.gs2 : p.gs, p.gscale, stg, e, wg, warp_in_wg, lane);
  else epilogue<G, N>(acc, p, G ? p.gs2 : p.gs, G ? p.out2 : p.out, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
}

// ---- the kernel ----
// FAST: every block scale is a positive normal E4M3 (prepare checks; the general path covers the rest exactly).
// HEPI: staged (N >= 32) tiles' copy-out by the helper warps (from HEPI_MIN_TOKENS tokens, moe_host / experts.py).
template <bool FAST, bool HEPI>
__global__ void __launch_bounds__(NTHREADS, 1) moe_gemm(const __grid_constant__ CUtensorMap tmx,
                                                        const __grid_constant__ CUtensorMap tmx2, const GemmParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t xs_base = smem_u32(smem);
  const uint32_t ws_base = xs_base + NS * XST;
  uint8_t* stg_base = smem + NS * (XST + WST);
  const uint32_t bar_base = xs_base + NS * (XST + WST) + NCWG * STG_BYTES;
  const uint32_t full_base = bar_base, empty_base = bar_base + NS * 8, tq_base = bar_base + 2 * NS * 8;
  int* tqs = reinterpret_cast<int*>(smem + NS * (XST + WST) + NCWG * STG_BYTES + 2 * NS * 8 + 32);
  float* ssm = reinterpret_cast<float*>(smem + NS * (XST + WST) + NCWG * STG_BYTES + 256);
  int* hof = reinterpret_cast<int*>(smem + NS * (XST + WST) + NCWG * STG_BYTES + HOF_OFF);  // hepi hand-off record
  if (threadIdx.x < 128) ssm[threadIdx.x] = 0.f;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(full_base + i * 8, 1);
      mbar_init(empty_base + i * 8, NCWG * 4);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(tq_full(tq_base, k), 1);
      mbar_init(tq_empty(tq_base, k), TQ_READERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // PDL secondary of route_scatter: the set-up above overlaps its tail; nothing reads the tile list, the scattered
  // tokens or the counters before this wait. The trigger for post_sum comes after it (post_sum reads route_scatter's
  // positions as soon as it starts).
  if (!p.nowait) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) {  // post_sum may launch (behind the narrow kernel: a gpu-scope release first, see moe_narrow)
    if (p.nowait) __threadfence();  // cumulative: route_scatter's writes (ordered before this grid's start) -> post_sum
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  const int ntiles = *p.ntiles;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_PROD));
    // NPROD producer warps (the first warps), then the two helper warps (hepi: staged tiles' copy-out); the role
    // branch is on a warp index the compiler knows is warp-uniform.
    const int wu = __shfl_sync(0xffffffffu, warp, 0);
    if (wu >= NPROD) {  // without HEPI the spare warps exit first (parking them cost 4-6%)
      if (HEPI) helper(p, smem_u32(stg_base), smem_u32(hof), wu - NPROD, lane);
      return;
    }
    if (NPROD == 1 || wu == 0)
      producer<0>(&tmx, &tmx2, p, ntiles, xs_base, ws_base, full_base, empty_base, tq_base, tqs, lane);
    else
      producer<NPROD - 1>(&tmx, &tmx2, p, ntiles, xs_base, ws_base, full_base, empty_base, tq_base, tqs, lane);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_CONS));
  const int wg = (warp >> 2) - 1, warp_in_wg = warp & 3;
  uint8_t* stg = stg_base + wg * STG_BYTES;
  uint32_t ring = 0;
  float acc[MB][64];
  int tk = 0, ks_first = -1;
  uint32_t tph = 0;
  for (;;) {
    const int tile = tq_read(tq_base, tqs, tk, tph, lane);
    if (tile < 0) break;
    const TileInfo ti = tile_info(p, tile);
    const int row0 = ti.row0, nvalid = ti.nvalid, e = ti.e, j = ti.j;
    const int nb = (nvalid + 31) >> 5;
    if (ti.ks) {
      ks_first = tile;
      break;
    }
    if (nvalid <= 8) {
      mainloop_ms8<FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane, KSTAGES);
      if (ti.g == 0) {
        epilogue_small<0, 8>(acc, p, p.gs, p.out, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
        named_bar(1 + wg, 128);  // the warpgroup's stores, then one cumulative release of this block's GEMM1 output
        if (warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done + ti.blk, 1);
      } else {
        epilogue_small<1, 8>(acc, p, p.gs2, p.out2, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
        named_bar(1 + wg, 128);  // GEMM2 tile complete: warpgroup 0's ss atomics follow the other warpgroups' y stores
        if (wg == 0 && warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done2 + ti.blk, 4);
      }
    } else if (nvalid <= 16) {
      mainloop<16, FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane);
      if (ti.g == 0) {
        epilogue_small<0, 16>(acc, p, p.gs, p.out, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
        named_bar(1 + wg, 128);
        if (warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done + ti.blk, 1);
      } else {
        epilogue_small<1, 16>(acc, p, p.gs2, p.out2, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
        named_bar(1 + wg, 128);
        if (wg == 0 && warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done2 + ti.blk, 4);
      }
    } else if (ti.g == 0) {
      switch (nb) {  // 33-48 / 65-80 tokens run n48 / n80 (same 32-row token boxes)
        case 1: wide_tile<32, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane); break;
        case 2:
          if (nvalid <= 48) wide_tile<48, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          else wide_tile<64, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          break;
        case 3:
          if (nvalid <= 80) wide_tile<80, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          else wide_tile<96, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          break;
        default: wide_tile<128, 0, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane); break;
      }
      if constexpr (HEPI) {  // staged: hand the tile to the helpers (they store it, release this block's GEMM1 output)
        if (wg == 0 && warp_in_wg == 0 && lane == 0) {
          hof[0] = row0; hof[1] = nvalid; hof[2] = j; hof[3] = 0; hof[4] = ti.blk;
        }
        bar_arrive(BAR_STAGED, HB_THREADS);
      } else {
        named_bar(1 + wg, 128);  // release this block's GEMM1 output: the warpgroup's stores, then one cumulative release
        if (warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done + ti.blk, 1);
      }
    } else {
      switch (nb) {
        case 1: wide_tile<32, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane); break;
        case 2:
          if (nvalid <= 48) wide_tile<48, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          else wide_tile<64, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          break;
        case 3:
          if (nvalid <= 80) wide_tile<80, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          else wide_tile<96, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane);
          break;
        default: wide_tile<128, 1, FAST, HEPI>(acc, p, xs_base, ws_base, full_base, empty_base, ring, stg, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane); break;
      }
      if constexpr (HEPI) {  // staged: hand the tile to the helpers (they store y, add the ss and release done2)
        if (wg == 0 && warp_in_wg == 0 && lane == 0) {
          hof[0] = row0; hof[1] = nvalid; hof[2] = j; hof[3] = 1; hof[4] = ti.blk;
        }
        bar_arrive(BAR_STAGED, HB_THREADS);
      } else {
        named_bar(1 + wg, 128);  // GEMM2 tile complete: warpgroup 0's ss atomics follow the other warpgroups' y stores
        if (wg == 0 && warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done2 + ti.blk, 4);
      }
    }
  }
  // retire the helpers: wait until they drained the last staged tile, then hand over the exit record (the K-split
  // tiles below use the staging buffers themselves)
  if constexpr (HEPI) {
    wait_free(wg);
    if (wg == 0 && warp_in_wg == 0 && lane == 0) hof[1] = -1;
    bar_arrive(BAR_STAGED, HB_THREADS);
  }
  // K-split tiles end the list and claims only grow, so after the first one this CTA gets nothing else: they run in
  // this loop, and the loop above keeps a constant ring advance per tile (its slot / phase and the wgmma descriptors
  // stay in uniform registers; a data-dependent advance there costs ~8 instructions per wide stage).
  if (ks_first >= 0) {
    for (int tile = ks_first; tile >= 0; tile = tq_read(tq_base, tqs, tk, tph, lane)) {
      const TileInfo ti = tile_info(p, tile);
      mainloop_ms8<FAST>(acc, xs_base + wg * 4096, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane,
                         KSTAGES / 4);
      epilogue_ks<>(acc, p, p.gs2, p.out2, stg_base, ssm, ti.row0, ti.nvalid, ti.e, ti.j, ti.kb, wg, warp_in_wg, lane);
      named_bar(1 + wg, 128);  // K-split tile complete (warpgroup 0 stored y and added ss): release 1 of 64
      if (wg == 0 && warp_in_wg == 0 && lane == 0) red_release_gpu_add(p.done2 + ti.blk, 1);
    }
  }
}

}  // namespace pf
// ================================================================================================================
// pfn::moe_narrow: the narrow-tile engine of the routed experts. GEMM1 and GEMM2 tiles of token blocks of <= 16
// tokens (n8 mma.sync, n16 wgmma; the <= 8-token blocks' GEMM2 as 16 ordinary n8 tiles, no K-split) run here, on SMs
// reserved for them, while pf::moe_gemm (the wide engine) runs the wider blocks' tiles on the other SMs and then helps
// with the narrow ones. Same tiles, packed weights, decode, mainloops and register epilogues as moe_gemm; route_scatter
// puts the narrow tiles after the wide ones in its list (tiles [nwide, ntiles), claim counter ntiles[5]).
//
// Why: a narrow tile's cost is the fixed per-stage work of decoding 256 x 64 FP4 weights, not tensor work. In the designs
// tested on the H100 it was bound by the SM's issue / ALU pipes rather than by latency: 2 CTAs per SM of moe_gemm's
// structure (8 consumer warps per scheduler, 56 registers) left an n8 GEMM1 tile's per-SM cost within 2-7% of moe_gemm's
// 20.4 us. What paid was fewer instructions per weight: here a consumer warp decodes 2 m64 blocks per stage (token
// fragments, ring waits / arrives, loop and address work are shared by both; lane addresses pinned in registers), and
// the SM runs two independent such pipelines ("halves", 2 consumer warpgroups each). H100, narrow-only routing on 32 SMs
// (not HBM-bound), per SM vs moe_gemm: <= 8-token blocks -30%, 9-16-token blocks -15% (results/moe_narrow/REPORT.md).
//
// Budgets (sm_90 per SM: 65536 registers, 2048 threads, 233472 B shared memory, 227 KB per CTA):
// - One CTA per SM (so any SM can host it; no pairing of CTAs on an SM to rely on), 640 threads: per half h, consumer
//   warps 8h .. 8h + 7 (warpgroups 2h, 2h + 1) and producer warps 16 + 2h, 17 + 2h. No setmaxnreg (no register pool to
//   wait on): __launch_bounds__(640, 1) caps every thread at 96 registers, 640 x 96 = 61440 <= 65536.
// - Shared memory: per half, RING slots of 4096 B tokens + 9216 B weights, 256 B barriers / tile queue, 512 B ssm,
//   padded to 1 KB; 1024 + 2 x 107520 = 216064 B <= 232448.
// - Named barriers: per warpgroup 1 + 2h + w, per half (its 2 consumer warpgroups) 5 + h; 0 unused after set-up.
// - Progress (no starvation assumption on the wide kernel's CTAs that cannot be resident at first):
//   * a tile is claimed only by a running CTA (narrow: counter ntiles[5]; wide: ntiles[4], then ntiles[5]), and every
//     block's GEMM1 and GEMM2 tiles are in one region, GEMM1 first, claimed in list order; the only cross-CTA waits are
//     a GEMM2 tile's producer on done[blk] (GEMM1 tiles of lower index, hence already claimed by running CTAs) and
//     post_sum on done2. A CTA runs its claimed tiles in claim order, so the lowest-index blocked GEMM2 tile's GEMM1
//     tiles are never queued behind a blocked tile: they complete, and by induction no tile blocks forever.
//   * the narrow grid needs nothing from the wide grid and is fully resident before the wide grid can launch (the wide
//     kernel launches once every narrow CTA has triggered), so the S wide CTAs left without an SM wait only for narrow
//     CTAs (which finish) or for wide CTAs that ran out of tiles; pending wide CTAs hold no claims.
//   * post_sum launches only after every wide CTA has started (triggered), i.e. when no MoE CTA is pending.
//   * empty work: no narrow tiles -> every claim returns >= ntiles, the producers publish -1, the CTA exits.
// Launch and memory visibility (PTX ISA 9.4, 9.7.15.14 griddepcontrol): route_scatter -> moe_narrow -> moe_gemm (nowait)
// -> post_sum, each a programmatic dependent of the previous; grid = the narrow SM count (consts.py _narrow_sms); wide
// CTAs that find no free SM start on the narrow SMs once their narrow CTA ends.
//   * this kernel: griddepcontrol.wait (route_scatter complete, its memory operations performed and visible to this
//     grid), then thread 0: __threadfence() (fence.sc.gpu: a gpu-scope release, cumulative over what this thread has
//     observed), then launch_dependents. "A release fence preceding launch_dependents synchronizes with the start of
//     the dependent grid" (same memory synchronization domain, gpu scope): every thread of the wide grid starts after
//     route_scatter's writes in causality order, so its plain loads of the tile list / counters need no acquire.
//   * the wide kernel's producers add fence.proxy.async.global before their TMA reads of the scattered tokens (thread
//     synchronization is not a proxy fence), and its thread 0 releases again (__threadfence) before triggering
//     post_sum, which reads route_scatter's pos / rs without a grid wait (as on the board, where moe_gemm triggered
//     with no fence at all). y / ss reach post_sum through done2 (red.release.gpu / ld.acquire.gpu), and GEMM1's output
//     reaches GEMM2 tiles through done (+ fence.proxy.async.global before their TMA), in both kernels.
// ================================================================================================================
namespace pfn {
using pf::GemmParams;
using pf::TileInfo;

constexpr int NMB = 2;                           // m64 blocks per consumer warpgroup
constexpr int NCW = 4 / NMB;                     // consumer warpgroups per half
constexpr int NHALF = 2;                         // independent pipelines per CTA
constexpr int NPRODW = 2;                        // producer warps per half (stages alternate)
constexpr int THREADS = NHALF * (NCW * 128 + 32 * NPRODW);  // 640
constexpr int RING = 8;                          // ring slots per half
constexpr int XS = 32 * 128;                     // token bytes per slot (one 32-row box, or one 8-row box)
constexpr int TQR = NPRODW - 1 + NCW * 4;        // tile-queue readers per half
constexpr int SPLIT_ARG = 4 | 16;                // route_scatter: narrow = class >= 4 (<= 16 tokens), no K-split tiles
constexpr int HALF_BYTES = (RING * (XS + pf::WST) + 256 + 512 + 1023) / 1024 * 1024;
__host__ __device__ constexpr int smem_bytes() { return 1024 + NHALF * HALF_BYTES; }
static_assert(pf::KSTAGES % NPRODW == 0, "producers split each tile's stages evenly");
static_assert(XS % 1024 == 0 && pf::WST % 16 == 0 && HALF_BYTES % 1024 == 0, "128B-swizzled boxes need 1 KB alignment");
static_assert(smem_bytes() <= 232448, "one CTA per SM");
static_assert(2 * RING * 8 + 32 + 8 <= 256, "barriers and tile queue fit their 256 B");
static_assert(1 + NHALF * NCW + NHALF <= 16, "named barriers");

// Producer warp PI of a half: claims narrow tiles (ntiles[5], offset nw), publishes them to its half, fills its ring
// stages s = PI (mod NPRODW). <= 8-token tiles load 8-row token boxes (tmx8 / tmx28).
template <int PI>
DEV void producer(const CUtensorMap* tmx, const CUtensorMap* tmx2, const CUtensorMap* tmx8, const CUtensorMap* tmx28,
                  const GemmParams& p, int nw, int ntiles, uint32_t xs_base, uint32_t ws_base, uint32_t full_base,
                  uint32_t empty_base, uint32_t tq_base, int* tqs, int lane) {
  if (PI == 0 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx2) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx8) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmx28) : "memory");
  }
  const uint64_t pol_w = pf::policy_evict_first();
  int* ctr = const_cast<int*>(p.ntiles) + 5;
  int slot = PI, tk = 0;
  uint32_t phase = 0, tph = 0;
  int next = 0;
  auto claim = [&]() { return nw + __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr, 1) : 0, 0); };
  if (PI == 0) next = claim();
  auto get_tile = [&]() -> int {
    int tile;
    if (PI == 0) {
      tile = next < ntiles ? next : -1;
      if (tile >= 0) {  // a GEMM2 tile waits until its block's GEMM1 output is complete
        const TileInfo ti = pf::tile_info(p, tile);
        if (ti.g == 1)
          while (pf::ld_acquire_gpu(p.done + ti.blk) < pf::DONE_FULL) __nanosleep(256);
      }
      pf::mbar_wait(pf::tq_empty(tq_base, tk), tph ^ 1);
      if (lane == 0) {
        tqs[tk] = tile;
        pf::mbar_arrive(pf::tq_full(tq_base, tk));
      }
      if (++tk == 2) { tk = 0; tph ^= 1; }
    } else {
      tile = pf::tq_read(tq_base, tqs, tk, tph, lane);
    }
    return tile;
  };
  for (;;) {
    const int tile = get_tile();
    if (tile < 0) break;
    const TileInfo ti = pf::tile_info(p, tile);
    const bool g2 = ti.g == 1;
    if (g2) pf::fence_proxy_async_global();  // GEMM1's generic stores (acquired above) before these TMA reads
    const uint8_t* wsrc = (g2 ? p.w2 : p.w) + ((size_t)(ti.e * (g2 ? 16 : p.J) + ti.j) * pf::KSTAGES) * pf::WST;
    const bool tiny = ti.nvalid <= 8;
    const CUtensorMap* tm = tiny ? (g2 ? tmx28 : tmx8) : (g2 ? tmx2 : tmx);
    const uint32_t xbytes = tiny ? 1024 : 4096;
    for (int s = PI; s < pf::KSTAGES; s += NPRODW) {
      pf::mbar_wait(empty_base + slot * 8, phase ^ 1);
      if (lane == 0) {
        const uint32_t fb = full_base + slot * 8;
        pf::mbar_expect_tx(fb, pf::WST + xbytes);
        pf::bulk_load(ws_base + slot * pf::WST, wsrc + (size_t)s * pf::WST, pf::WST, fb, pol_w);
        pf::tma_load_2d(xs_base + slot * XS, tm, fb, s * 64, ti.row0);
      }
      slot += NPRODW;
      if (slot >= RING) { slot -= RING; phase ^= 1; }
    }
    if (PI == 0) next = claim();  // this half is a few stages from free: claim its next tile
  }
}

template <bool FAST>
__global__ void __launch_bounds__(THREADS, 1) moe_narrow(const __grid_constant__ CUtensorMap tmx,
                                                         const __grid_constant__ CUtensorMap tmx2,
                                                         const __grid_constant__ CUtensorMap tmx8,
                                                         const __grid_constant__ CUtensorMap tmx28, const GemmParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // half h: consumer warps [8h, 8h + 8), producer warps 16 + 2h + {0, 1}
  const int h = warp < NHALF * NCW * 4 ? warp / (NCW * 4) : (warp - NHALF * NCW * 4) / NPRODW;
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023) + h * HALF_BYTES;
  const uint32_t xs_base = pf::smem_u32(smem);
  const uint32_t ws_base = xs_base + RING * XS;
  const uint32_t bar_base = xs_base + RING * (XS + pf::WST);
  const uint32_t full_base = bar_base, empty_base = bar_base + RING * 8, tq_base = bar_base + 2 * RING * 8;
  int* tqs = reinterpret_cast<int*>(smem + RING * (XS + pf::WST) + 2 * RING * 8 + 32);
  float* ssm = reinterpret_cast<float*>(smem + RING * (XS + pf::WST) + 256);
  if (warp < NHALF * NCW * 4 && (warp & 7) < 4) ssm[(warp & 3) * 32 + lane] = 0.f;  // first 128 consumers of each half
  if ((threadIdx.x & 255) == 0 && threadIdx.x < NHALF * 256) {  // thread 0 of each half
    for (int i = 0; i < RING; ++i) {
      pf::mbar_init(full_base + i * 8, 1);
      pf::mbar_init(empty_base + i * 8, NCW * 4);
    }
    for (int k = 0; k < 2; ++k) {
      pf::mbar_init(pf::tq_full(tq_base, k), 1);
      pf::mbar_init(pf::tq_empty(tq_base, k), TQR);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // PDL secondary of route_scatter. The wide kernel (this kernel's dependent) does not wait for any grid: route_scatter
  // is complete here, and the gpu-scope release before the trigger makes its writes visible from the wide kernel's
  // start (and, through the wide kernel's own release, from post_sum's).
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) {
    __threadfence();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  const int ntiles = p.ntiles[0], nw = p.ntiles[6];
  if (warp >= NHALF * NCW * 4) {
    const int pi = __shfl_sync(0xffffffffu, (warp - NHALF * NCW * 4) % NPRODW, 0);
    if (pi == 0)
      producer<0>(&tmx, &tmx2, &tmx8, &tmx28, p, nw, ntiles, xs_base, ws_base, full_base, empty_base, tq_base, tqs, lane);
    else
      producer<NPRODW - 1>(&tmx, &tmx2, &tmx8, &tmx28, p, nw, ntiles, xs_base, ws_base, full_base, empty_base, tq_base,
                           tqs, lane);
    return;
  }
  const int wg = (warp >> 2) & (NCW - 1), warp_in_wg = warp & 3;  // warpgroup within the half
  const int bar_wg = 1 + h * NCW + wg, bar_half = 1 + NHALF * NCW + h;
  uint32_t ring = 0;
  float acc[NMB][64];
  int tk = 0;
  uint32_t tph = 0;
  // the tile's fields are re-read after the mainloop (one L2 load per tile) so none of them stays live across it
  for (;;) {
    const int tile = pf::tq_read(tq_base, tqs, tk, tph, lane);
    if (tile < 0) break;
    int nv;
    {
      const TileInfo t0 = pf::tile_info(p, tile);
      nv = t0.nvalid;
    }
    if (nv <= 8)
      pf::mainloop_ms8<FAST, RING, XS, NMB, true>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane,
                                            pf::KSTAGES);
    else  // 9-16 tokens (route_scatter puts nothing wider in the narrow list)
      pf::mainloop<16, FAST, RING, XS, NMB, true>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane);
    const TileInfo ti = pf::tile_info(p, tile);
    const int row0 = ti.row0, nvalid = ti.nvalid, e = ti.e, j = ti.j;
    if (ti.g == 0) {
      if (nvalid <= 8)
        pf::epilogue_small<0, 8, NMB, NCW>(acc, p, p.gs, p.out, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane, bar_half);
      else
        pf::epilogue_small<0, 16, NMB, NCW>(acc, p, p.gs, p.out, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane, bar_half);
      pf::named_bar(bar_wg, 128);  // the warpgroup's stores, then one cumulative release of this block's GEMM1 output
      if (warp_in_wg == 0 && lane == 0) pf::red_release_gpu_add(p.done + ti.blk, NMB);  // DONE_FULL: 4 per tile
    } else {
      if (nvalid <= 8)
        pf::epilogue_small<1, 8, NMB, NCW>(acc, p, p.gs2, p.out2, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane, bar_half);
      else
        pf::epilogue_small<1, 16, NMB, NCW>(acc, p, p.gs2, p.out2, ssm, row0, nvalid, e, j, wg, warp_in_wg, lane, bar_half);
      pf::named_bar(bar_wg, 128);  // GEMM2 tile complete: warpgroup 0's ss atomics follow the other warpgroup's y stores
      if (wg == 0 && warp_in_wg == 0 && lane == 0) pf::red_release_gpu_add(p.done2 + ti.blk, 4);
    }
  }
}

}  // namespace pfn
// Routing kernels (pf::): route_topk (router logits -> top-8 ids / weights + this call's local route counts) and
// route_scatter (offsets, the fused MoE kernel's tile list, pre-expert norm + scatter). H200, T 753 / 3012 / 16K:
// route_topk 3.4 / 5.6 / ~27 us, route_scatter 7.1 / 26 / ~126 us. PDL chain: route_topk -> route_scatter -> moe_gemm, each triggering its dependent at
// entry and waiting (griddepcontrol.wait) before its first read of the previous kernel's output (re-test round 1, R3). NOTES_a2.md v29
// (fused routing tail), v34 (CUDA top-k).
namespace pf {

constexpr int SORT_MAX = 2048;  // up to this many GEMM1 tiles (64 blocks) the list is ordered by token width
constexpr int GB = 8;           // grouped order: token blocks per group
// grouped order within an expert: token blocks in groups of GB; each group sweeps all J row tiles (blocks innermost),
// so the CTAs running at the same time share their token blocks and weight tiles in L2
DEV void group_order(int li, int nb, int J, int& j, int& b) {
  const int nfull = nb / GB;
  int g = li / (GB * J), gsize, rem;
  if (g < nfull) { gsize = GB; rem = li - g * GB * J; }
  else { g = nfull; gsize = nb - nfull * GB; rem = li - nfull * GB * J; }
  j = rem / gsize;
  b = g * GB + rem % gsize;
}

// ---- route_scatter: expert offsets + the fused MoE kernel's tile list + pre-expert RMSNorm and scatter ----
// One 256-thread CTA per token (grid max(T, nbuild)). This call's per-expert route counts rs[0, 32) were zeroed by the
// attention's QK prep at the start of the call (with the fill counters rs[32, 64)) and counted by route_topk.
// - Every CTA's warp 0 scans the counts: expert offsets off[e], blocks per expert (BM = 128 tokens), first block tb[e];
//   CTA 0 publishes off / tb for post_sum in rs[128, 192), writes counts[] and zeroes done[] / done2[].
// - CTAs [0, nbuild) write tile entries [256 c, 256 c + 256) of the list: GEMM1 tiles (32 row tiles per block), then
//   GEMM2 tiles (16 per block; a <= 8-token block's GEMM2 is split by K into 64 tiles, which end the list).
//   <= 64 blocks: blocks ordered by token width, widest first (classes 128 / 96 / 64 / 32 / <= 8 tokens), so the
//   kernel's claims run longest-first (LPT); more blocks: per expert, groups of GB token blocks sweeping all row tiles
//   (L2 reuse). Entry: (row0, nvalid, e | j << 8 | gemm << 16 | ks << 19 | kb << 20, block).
// - CTA t < T: the token's local routes get row = off[e] + atomic rank (pos[], -1 if not local; ss[row] = 0), and its
//   pooler row (fp32, or BF16 + the last fp32 columns at >= 8192 tokens) is RMS-normalized x (1 + w) into xp[row].
__global__ void __launch_bounds__(256) route_scatter(const float* __restrict__ pool, int ld, const float* __restrict__ w,
                                                     const int* __restrict__ ids, const int* __restrict__ ls_ptr,
                                                     int* __restrict__ rs, int* __restrict__ pos,
                                                     __nv_bfloat16* __restrict__ xp, float* __restrict__ ss, float eps,
                                                     int T, int nbuild, int4* __restrict__ tiles1,
                                                     int* __restrict__ counts, int* __restrict__ done, int done2_off,
                                                     const __nv_bfloat16* __restrict__ pb, int ldb, int nbc,
                                                     int split) {
  __shared__ int sp[8];
  __shared__ float red[8];
  __shared__ int hc[NLOC], off[NLOC], nb[NLOC], tb[NLOC + 1];
  const int c = blockIdx.x, tid = threadIdx.x;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // moe_gemm may launch (it waits for this grid)
  // Before the wait (PDL secondary of route_topk): the token's pooler row (written by the pool GEMM, which completed
  // before route_topk started) and its pre-expert norm, which do not depend on the routing.
  uint2 o[4];
  if (c < T) {
    const float* x = pool + (size_t)c * ld;
    float4 v[4];
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int col = k * 1024 + tid * 4;
      if (pb == nullptr) {
        v[k] = *reinterpret_cast<const float4*>(x + col);
      } else if (col < nbc) {  // BF16 pool columns (SGLang's precision), 4 per thread
        const uint2 u = *reinterpret_cast<const uint2*>(pb + (size_t)c * ldb + col);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[k] = make_float4(a.x, a.y, b.x, b.y);
      } else {  // the last pool columns come with the fp32 router GEMM's output
        v[k] = *reinterpret_cast<const float4*>(x + col - nbc);
      }
      q += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) red[tid >> 5] = q;
    __syncthreads();
    q = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) q += red[i];
    const float r = rsqrtf(q / 4096.f + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 wv = *reinterpret_cast<const float4*>(w + k * 1024 + tid * 4);
      const __nv_bfloat162 a = __floats2bfloat162_rn(v[k].x * r * wv.x, v[k].y * r * wv.y);
      const __nv_bfloat162 b = __floats2bfloat162_rn(v[k].z * r * wv.z, v[k].w * r * wv.w);
      o[k] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // route_topk's ids and this call's counts rs[0, 32)
  if (tid < 32) {  // warp 0: offsets, blocks per expert, first block (exclusive scans of this call's counts)
    const int h = __ldcg(rs + tid), n = (h + BM - 1) / BM;
    int o = h, t = n;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int uo = __shfl_up_sync(0xffffffffu, o, d), ut = __shfl_up_sync(0xffffffffu, t, d);
      if (tid >= d) { o += uo; t += ut; }
    }
    hc[tid] = h;
    off[tid] = o - h;
    nb[tid] = n;
    tb[tid] = t - n;
    if (c == 0) {  // for post_sum: route row -> block
      rs[128 + tid] = o - h;
      rs[160 + tid] = t - n;
    }
    if (tid == 31) {
      tb[NLOC] = t;
      if (c == 0) {
        counts[0] = t * 48;  // overwritten below when the K-split list is longer
        counts[1] = t * 32;
        counts[2] = o;
        counts[4] = 0;  // the GEMMs' tile claim counters (wide, narrow)
        counts[5] = 0;
        counts[6] = t * 48;  // wide tiles (all of them unless the width-sorted list below is split)
      }
    }
  }
  __syncthreads();
  if (c < nbuild) {
    const int nblocks = tb[NLOC];
    if (c == 0)
      for (int i = tid; i < nblocks; i += blockDim.x) {
        done[i] = 0;
        done[done2_off + i] = 0;
      }
    int4* const t2 = tiles1 + nblocks * 32;
    const int i0 = c * 256;
    if (nblocks * 32 <= SORT_MAX) {  // width-sorted list: blocks ranked within their class with ballots
      __shared__ int2 binfo[SORT_MAX / 32];
      __shared__ int bord[SORT_MAX / 32];
      // classes: 0 = 97-128 tokens, 1 = 65-96, 2 = 33-64, 3 = 17-32 (also 9-16 unless split), 4 = 9-16, 5 = <= 8
      __shared__ int ccnt[2][6];
      int cls = 6, within = 0;
      if (tid < 64) {
        const int lane = tid & 31;
        if (tid < nblocks) {
          int e = 0;
#pragma unroll
          for (int step = 16; step > 0; step >>= 1)
            if (tb[e + step] <= tid) e += step;
          const int b = tid - tb[e], nv = min(BM, hc[e] - b * BM);
          binfo[tid] = make_int2(off[e] + b * BM, nv | (e << 16));
          cls = nv <= 8 ? 5 : 4 - ((nv + 31) >> 5);
          if (cls == 3 && nv <= 16 && split) cls = 4;
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          const unsigned m = __ballot_sync(0xffffffffu, cls == k);
          if (cls == k) within = __popc(m & ((1u << lane) - 1));
          if (lane == 0) ccnt[tid >> 5][k] = __popc(m);
        }
      }
      __syncthreads();
      if (tid < nblocks) {
        int base = within + ((tid >> 5) ? ccnt[0][cls] : 0);
        for (int k = 0; k < cls; ++k) base += ccnt[0][k] + ccnt[1][k];
        bord[base] = tid;
      }
      __syncthreads();
      // split lists (narrow engine): groups = maximal runs of one expert's blocks in the width-sorted order (an expert's
      // full 128-token blocks are one class, so they form one group). A group's tiles are listed j-major over its
      // blocks (the same tile index range as block-major), so an expert's blocks stream each weight tile at about the
      // same time and all but the first read it from L2. H100, official-like routing, wide-kernel DRAM reads: T 3012
      // 858 -> 456 MB (L2 hit 58 -> 78%), T 753 368 -> 343 MB; MoE -1.3% at T 3012, +-0.5% (noise) at 753.
      __shared__ int g2s[SORT_MAX / 32], g2n[SORT_MAX / 32];
      if (split && tid < nblocks) {
        const int ex = binfo[bord[tid]].y >> 16;
        int p0 = tid, p1 = tid + 1;
        while (p0 > 0 && (binfo[bord[p0 - 1]].y >> 16) == ex) --p0;
        while (p1 < nblocks && (binfo[bord[p1]].y >> 16) == ex) ++p1;
        g2s[tid] = p0;
        g2n[tid] = p1 - p0;
      }
      __syncthreads();
      const int nk = ccnt[0][5] + ccnt[1][5], nw = nblocks - nk, n2 = nw * 16 + nk * 64;
      // split (narrow engine): the blocks of class >= split (3: <= 32 tokens, 4: <= 16; bord [nwb, nblocks)) after the
      // wider blocks' GEMM1 and GEMM2 tiles: [wide GEMM1 | wide GEMM2 | narrow GEMM1 | narrow GEMM2 | K-split (<= 8)]
      // split + 16: no K-split tiles (the narrow engine's <= 8-token blocks get 16 ordinary GEMM2 tiles each)
      const int scls = split & 15, nks = (split & 16) ? 0 : nk;
      int nwb = nblocks;
      if (split) {
        nwb = 0;
        for (int k = 0; k < scls; ++k) nwb += ccnt[0][k] + ccnt[1][k];
      }
      const int nwt = nwb * 48, nnb = nblocks - nwb, n2n = (nnb - nks) * 16;
      if (c == 0 && tid == 0) {
        counts[0] = split ? nwt + nnb * 32 + n2n + nks * 64 : nblocks * 32 + n2;
        if (split) counts[6] = nwt;
      }
      const int i = i0 + tid;
      if (split) {
        int k = -1, g = 0, jj = 0, ks = 0, bb = 0;
        if (i < nwb * 32) {  // wide GEMM1 tiles (32 per block), j-major within a group (g2s)
          const int q = i >> 5, p0 = g2s[q], n = min(g2n[q], nwb - p0), lr = i - p0 * 32;
          k = bord[p0 + lr % n]; jj = lr / n;
        } else if (i < nwt) {  // wide GEMM2 tiles (16 per block), the same grouping
          const int i2 = i - nwb * 32, q = i2 >> 4, p0 = g2s[q], n = min(g2n[q], nwb - p0), lr = i2 - p0 * 16;
          k = bord[p0 + lr % n]; jj = lr / n; g = 1;
        } else if (i - nwt < nnb * 32) {
          const int i3 = i - nwt;
          k = bord[nwb + (i3 >> 5)]; jj = i3 & 31;
        } else if (i - nwt - nnb * 32 < n2n) {
          const int i4 = i - nwt - nnb * 32;
          k = bord[nwb + (i4 >> 4)]; jj = i4 & 15; g = 1;
        } else if (i - nwt - nnb * 32 - n2n < nks * 64) {
          const int ik = i - nwt - nnb * 32 - n2n;
          k = bord[nw + (ik >> 6)]; jj = (ik & 63) >> 2; bb = ik & 3; g = 1; ks = 1;
        }
        if (k >= 0) {
          const int2 bi = binfo[k];
          tiles1[i] = make_int4(bi.x, bi.y & 0xFFFF, (bi.y >> 16) | (jj << 8) | (g << 16) | (ks << 19) | (bb << 20), k);
        }
      } else if (i < nblocks * 32) {
        // unsplit list only (with the narrow engine the <= 8-token blocks are not in the wide list):
        // below 1024 tokens the <= 8-token blocks' GEMM1 tiles (the list's last nk * 32) are spread evenly through the
        // GEMM1 list (Bresenham), so their weight streams overlap the wide tiles' compute instead of all running
        // together at the end: list position i -> source tile src (a bijection). moe_epilogue ilvg: -1.3 / -1.9% MoE
        // at 753 (H100, clean A/B both orders); +0.9% at 3012, hence the gate.
        int src = i;
        const int n1 = nblocks * 32, ntn = nk * 32, nwd = n1 - ntn;
        if (T < 1024 && ntn > 0 && nwd > 0) {
          const long long a0 = (long long)i * ntn / n1, a1 = (long long)(i + 1) * ntn / n1;
          src = (a1 > a0) ? nwd + (int)a0 : i - (int)a0;
        }
        const int k = bord[src >> 5];
        const int2 bi = binfo[k];
        tiles1[i] = make_int4(bi.x, bi.y & 0xFFFF, (bi.y >> 16) | ((src & 31) << 8), k);
      } else if (i - nblocks * 32 < n2) {
        const int i2 = i - nblocks * 32;
        const bool ks = i2 >= nw * 16;
        const int ik = i2 - nw * 16;
        const int k = ks ? bord[nw + (ik >> 6)] : bord[i2 >> 4];
        const int jj = ks ? (ik & 63) >> 2 : (i2 & 15), bb = ks ? (ik & 3) : 0;
        const int2 bi = binfo[k];
        t2[i2] = make_int4(bi.x, bi.y & 0xFFFF, (bi.y >> 16) | (jj << 8) | (1 << 16) | ((int)ks << 19) | (bb << 20), k);
      }
    } else {  // grouped order
      const int i = i0 + tid;
      if (i < nblocks * 32) {
        int e = 0;
        while (tb[e + 1] * 32 <= i) ++e;
        int j, b;
        group_order(i - tb[e] * 32, nb[e], 32, j, b);
        tiles1[i] = make_int4(off[e] + b * BM, min(BM, hc[e] - b * BM), e | (j << 8), tb[e] + b);
      } else if (i - nblocks * 32 < nblocks * 16) {
        const int i2 = i - nblocks * 32;
        int e = 0;
        while (tb[e + 1] * 16 <= i2) ++e;
        int j, b;
        group_order(i2 - tb[e] * 16, nb[e], 16, j, b);
        t2[i2] = make_int4(off[e] + b * BM, min(BM, hc[e] - b * BM), e | (j << 8) | (1 << 16), tb[e] + b);
      }
    }
  }
  if (c >= T) return;
  const int t = c;
  if (tid < 8) {
    const int e = (ids[t * 8 + tid] - *ls_ptr) & 255;
    int p = -1;
    if (e < NLOC) p = off[e] + atomicAdd(&rs[32 + e], 1);
    pos[t * 8 + tid] = p;
    sp[tid] = p;
    if (p >= 0) ss[p] = 0.f;
  }
  __syncthreads();  // sp
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int p = sp[j];
    if (p < 0) continue;
    __nv_bfloat16* dst = xp + (size_t)p * 4096;
#pragma unroll
    for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(dst + k * 1024 + tid * 4) = o[k];
  }
}

// ---- route_topk: the router's top-8 of 256 experts per token ----
// Same arithmetic and picks as SGLang's Triton routing kernel: one warp per token, lane l owns experts 8 l .. 8 l + 7. The sigmoid is Triton's instruction sequence (add, mul, mul by -log2 e, ex2.approx, add 1,
// div.full) in inline PTX so --use_fast_math cannot change it; each of the 8 rounds is one REDUX.MAX over
// order-preserving keys of the biased score and one REDUX.MIN over the indices that reach it (Triton's lowest-index
// tie rule); weights = picks / (sum + eps) with div.full. Local route counts: per-CTA shared histogram, then <= 32
// relaxed atomics into cnt[0, 32) (zeroed by the attention's QK prep).
DEV float f_add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float f_mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float f_ex2(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV float f_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV uint32_t okey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(256) route_topk(const float* __restrict__ lg, int ld, int off_hi, int off_lo,
                                                  const float* __restrict__ bias, int* __restrict__ ids,
                                                  float* __restrict__ tw, int T, float mult, float eps,
                                                  int* __restrict__ cnt, const int* __restrict__ ls_ptr) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // route_scatter may launch (it waits for this grid)
  __shared__ int hist[NLOC];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (threadIdx.x < NLOC) hist[threadIdx.x] = 0;
  const int t = blockIdx.x * 8 + warp;
  const bool live = t < T;
  float sc[8];
  uint32_t key[8];
  {
    const float* row = lg + (size_t)min(t, T - 1) * ld;
    const float4 h0 = *reinterpret_cast<const float4*>(row + off_hi + lane * 8);
    const float4 h1 = *reinterpret_cast<const float4*>(row + off_hi + lane * 8 + 4);
    const float4 l0 = *reinterpret_cast<const float4*>(row + off_lo + lane * 8);
    const float4 l1 = *reinterpret_cast<const float4*>(row + off_lo + lane * 8 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(bias + lane * 8);
    const float4 b1 = *reinterpret_cast<const float4*>(bias + lane * 8 + 4);
    const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const float lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x = f_mul(mult, f_add(hv[i], lv[i]));
      sc[i] = f_div(1.0f, f_add(f_ex2(f_mul(x, -1.44269502162933349609375f)), 1.0f));
      key[i] = okey(f_add(sc[i], bv[i]));
    }
  }
  int myid = 0;
  float myw = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    uint32_t mk = key[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mk = max(mk, key[i]);
    const uint32_t m = __reduce_max_sync(0xffffffffu, mk);
    int cand = 256;
#pragma unroll
    for (int i = 7; i >= 0; --i)
      if (key[i] == m) cand = lane * 8 + i;  // the lowest local index reaching the max
    const int id = (int)__reduce_min_sync(0xffffffffu, (unsigned)cand);
    const int wl = id >> 3, wi = id & 7;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (i == wi) v = sc[i];
    v = __shfl_sync(0xffffffffu, v, wl);
    if (lane == wl) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i == wi) key[i] = 0u;  // below every real key (okey of a finite score is > 0)
    }
    if (lane == r) { myid = id; myw = v; }
  }
  float sum = lane < 8 ? myw : 0.f;
  sum = f_add(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
  sum = f_add(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
  sum = f_add(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
  __syncthreads();
  if (live && lane < 8) {
    ids[(size_t)t * 8 + lane] = myid;
    tw[(size_t)t * 8 + lane] = f_div(myw, f_add(sum, eps));
    const int el = (myid - *ls_ptr) & 255;
    if (el < NLOC) atomicAdd(&hist[el], 1);
  }
  __syncthreads();
  if (threadIdx.x < NLOC && hist[threadIdx.x]) atomicAdd(cnt + threadIdx.x, hist[threadIdx.x]);
}

}  // namespace pf
// ---- post_sum: post-expert RMSNorm of each route row and the top-k weighted sum -> expert output [T, 4096] bf16 ----
// One 256-thread CTA per token (2 x 8 columns per thread): every thread reads the token's 8 route rows directly, so
// the y-row loads and the sum-of-squares gathers go out together. A PDL launch after moe_gemm: it runs on the SMs
// the MoE kernel has left (it cannot co-reside) and waits per token for its blocks' done2 counters (64 = all GEMM2
// tiles of the block stored y and added their ss), so it overlaps the GEMM2 tail. H200: T 753 10 us (~7.5 of them
// under the MoE kernel), T 3012 26 us. NOTES_a2.md v30.
namespace pf {

__global__ void __launch_bounds__(256) post_sum(const __nv_bfloat16* y, const int* __restrict__ pos,
                                                const float* __restrict__ tw, const float* ss,
                                                const float* __restrict__ w1, __nv_bfloat16* __restrict__ out,
                                                float eps, const int* __restrict__ ids, const int* __restrict__ ls_ptr,
                                                const int* __restrict__ rs, const int* done2) {
  // the unpooler may launch (a PDL launch where it runs on QuACK, 640-1023 rows; a no-op before cuBLAS / the 16K
  // bandfuse kernel). Task 10
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = blockIdx.x, tid = threadIdx.x;
  int p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) p[k] = pos[t * 8 + k];
  // programmatic dependent of the MoE kernel: wait until this token's GEMM2 blocks are complete
  if (tid < 8) {
    const int q = pos[t * 8 + tid];
    if (q >= 0) {
      const int e = (ids[t * 8 + tid] - *ls_ptr) & 255;
      const int blk = rs[160 + e] + ((q - rs[128 + e]) >> 7);
      while (ld_acquire_gpu(done2 + blk) < 64) __nanosleep(64);
    }
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (p[k] < 0) continue;
    const float c = tw[t * 8 + k] * rsqrtf(__ldcg(ss + p[k]) / 4096.f + eps);
    const __nv_bfloat16* row = y + (size_t)p[k] * 4096;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = __ldcg(reinterpret_cast<const uint4*>(row + h * 2048 + tid * 8));
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd[i]));
        acc[h * 8 + 2 * i] += c * f.x;
        acc[h * 8 + 2 * i + 1] += c * f.y;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 wa = *reinterpret_cast<const float4*>(w1 + h * 2048 + tid * 8);
    const float4 wb = *reinterpret_cast<const float4*>(w1 + h * 2048 + tid * 8 + 4);
    const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(acc[h * 8 + 2 * i] * wv[2 * i], acc[h * 8 + 2 * i + 1] * wv[2 * i + 1]);
      o[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + h * 2048 + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

}  // namespace pf
// Host launchers of the MoE kernels (bound by load_inline; declarations in ../bindings.h). Called from
// moe/experts.py (_experts) and layer.py (pf_route_topk), in this order per layer: route_topk -> route_scatter ->
// moe_gemm (pf_moe_fused) -> post_sum.
namespace pf {
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)ptr;
  }
  return fn;
}
}  // namespace pf

// token rows [rows, 4096] bf16 -> 64 x box_rows boxes, 128B swizzle (the MoE kernels' B operand)
static CUtensorMap token_map(torch::Tensor x, int box_rows = 32) {
  CUtensorMap tm;
  const int rows = (int)x.size(0), K = (int)x.size(1);
  cuuint64_t gd[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = pf::get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gd, gstr, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return tm;
}

// Fused GEMM1 + GEMM2 (one launch over route_scatter's list): GEMM2 tiles start as soon as their block's GEMM1 tiles
// are done, so each GEMM's tail overlaps the other's work. grid = the SM count (persistent CTAs).
// nsms > 0 (route_scatter split the list): first the narrow engine pfn::moe_narrow (nsms CTAs, one per SM), then the
// wide kernel as its programmatic dependent (no grid wait). flags: bit 0 = the wide kernel also claims narrow tiles
// once its own are gone. hepi: the wide kernel's helper-warp epilogue (moe_gemm HEPI). Returns the narrow kernel's CTAs
// per SM (occupancy; 0 when not launched).
int64_t pf_moe_fused(bool fast, bool hepi, torch::Tensor xp, torch::Tensor inter, torch::Tensor y, torch::Tensor w13,
                     torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor tiles, torch::Tensor counts,
                     double gscale, int64_t grid, torch::Tensor ss, torch::Tensor w1, torch::Tensor done, int64_t nsms,
                     int64_t flags) {
  static bool init = false;
  static int narrow_occ = 0, nsm_dev = 0;
  if (!init) {
    cudaFuncSetAttribute(pf::moe_gemm<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::smem_bytes());
    cudaFuncSetAttribute(pf::moe_gemm<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::smem_bytes());
    cudaFuncSetAttribute(pf::moe_gemm<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::smem_bytes());
    cudaFuncSetAttribute(pf::moe_gemm<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::smem_bytes());
    cudaFuncSetAttribute(pfn::moe_narrow<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfn::smem_bytes());
    cudaFuncSetAttribute(pfn::moe_narrow<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfn::smem_bytes());
    int o1 = 0, o2 = 0, dev = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, pfn::moe_narrow<true>, pfn::THREADS, pfn::smem_bytes());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, pfn::moe_narrow<false>, pfn::THREADS, pfn::smem_bytes());
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm_dev, cudaDevAttrMultiProcessorCount, dev);
    narrow_occ = std::min(o1, o2);
    init = true;
  }
  // budgets in moe_narrow.cuh: one CTA per SM
  TORCH_CHECK(nsms == 0 || narrow_occ >= 1, "moe_narrow: ", narrow_occ, " CTAs per SM, need 1");
  TORCH_CHECK(nsms <= nsm_dev, "moe_narrow: more narrow SMs than SMs");
  const CUtensorMap tm1 = token_map(xp), tm2 = token_map(inter);
  pf::GemmParams p = {};
  p.w = w13.data_ptr<uint8_t>();
  p.gs = gs13.data_ptr<float>();
  p.out = (__nv_bfloat16*)inter.data_ptr();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs2 = gs2.data_ptr<float>();
  p.out2 = (__nv_bfloat16*)y.data_ptr();
  p.tiles = (const int4*)tiles.data_ptr();
  p.ntiles = counts.data_ptr<int>();
  p.J = 32;
  p.gscale = (float)gscale;
  p.ss = ss.data_ptr<float>();
  p.w1 = w1.data_ptr<float>();
  p.done = done.data_ptr<int>();
  p.done2 = done.data_ptr<int>() + done.numel() / 2;  // done holds 2 x maxblocks: GEMM1 then GEMM2 counters
  p.dbg = nullptr;
  p.nowait = nsms > 0;
  p.steal = (int)(flags & 1);
  p.nsms = (int)nsms;
  if (nsms > 0) {
    const CUtensorMap tm18 = token_map(xp, 8), tm28 = token_map(inter, 8);
    cudaLaunchConfig_t nc = {};  // a programmatic dependent of route_scatter
    nc.gridDim = dim3((unsigned)nsms);
    nc.blockDim = dim3(pfn::THREADS);
    nc.dynamicSmemBytes = pfn::smem_bytes();
    nc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute na[1];
    na[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    na[0].val.programmaticStreamSerializationAllowed = 1;
    nc.attrs = na;
    nc.numAttrs = 1;
    if (fast) cudaLaunchKernelEx(&nc, pfn::moe_narrow<true>, tm1, tm2, tm18, tm28, p);
    else cudaLaunchKernelEx(&nc, pfn::moe_narrow<false>, tm1, tm2, tm18, tm28, p);
  }
  cudaLaunchConfig_t cfg = {};  // a programmatic dependent of route_scatter or moe_narrow (see the kernels)
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(pf::NTHREADS);
  cfg.dynamicSmemBytes = pf::smem_bytes();
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (hepi) {
    if (fast) cudaLaunchKernelEx(&cfg, pf::moe_gemm<true, true>, tm1, tm2, p);
    else cudaLaunchKernelEx(&cfg, pf::moe_gemm<false, true>, tm1, tm2, p);
  } else {
    if (fast) cudaLaunchKernelEx(&cfg, pf::moe_gemm<true, false>, tm1, tm2, p);
    else cudaLaunchKernelEx(&cfg, pf::moe_gemm<false, false>, tm1, tm2, p);
  }
  return nsms > 0 ? narrow_occ : 0;
}
void pf_route_scatter(torch::Tensor pool, int64_t ld, torch::Tensor w, torch::Tensor ids, torch::Tensor ls,
                      torch::Tensor rs, torch::Tensor pos, torch::Tensor xp, torch::Tensor ss, double eps,
                      torch::Tensor tiles, torch::Tensor counts, torch::Tensor done, torch::Tensor pb, int64_t nbc,
                      int64_t split) {
  const int T = (int)ids.size(0), nbuild = (int)((tiles.size(0) + 255) / 256);
  TORCH_CHECK(rs.numel() >= 192, "route state too small");
  cudaLaunchConfig_t cfg = {};  // a programmatic dependent of route_topk (see the kernel)
  cfg.gridDim = dim3(std::max(T, nbuild));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, pf::route_scatter, (const float*)pool.data_ptr<float>(), (int)ld, (const float*)w.data_ptr<float>(),
                     (const int*)ids.data_ptr<int>(), (const int*)ls.data_ptr<int>(), rs.data_ptr<int>(), pos.data_ptr<int>(),
                     (__nv_bfloat16*)xp.data_ptr(), ss.data_ptr<float>(), (float)eps, T, nbuild, (int4*)tiles.data_ptr(),
                     counts.data_ptr<int>(), done.data_ptr<int>(), (int)(done.numel() / 2),
                     (const __nv_bfloat16*)(pb.numel() ? pb.data_ptr() : nullptr), pb.numel() ? (int)pb.stride(0) : 0, (int)nbc,
                     split ? pfn::SPLIT_ARG : 0);
}
void pf_route_topk(torch::Tensor lg, int64_t ld, int64_t off_hi, int64_t off_lo, torch::Tensor bias, torch::Tensor ids,
                   torch::Tensor tw, double mult, double eps, torch::Tensor cnt, torch::Tensor ls) {
  const int T = (int)ids.size(0);
  pf::route_topk<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      lg.data_ptr<float>(), (int)ld, (int)off_hi, (int)off_lo, bias.data_ptr<float>(), ids.data_ptr<int>(),
      tw.data_ptr<float>(), T, (float)mult, (float)eps, cnt.data_ptr<int>(), ls.data_ptr<int>());
}
// post_sum: a programmatic dependent of the MoE kernel (see post_sum.cuh)
void pf_post_sum(torch::Tensor y, torch::Tensor pos, torch::Tensor tw, torch::Tensor ss, torch::Tensor w1, torch::Tensor out,
                 double eps, torch::Tensor ids, torch::Tensor ls, torch::Tensor rs, torch::Tensor done) {
  const int T = (int)out.size(0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T);
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, pf::post_sum, (const __nv_bfloat16*)y.data_ptr(), (const int*)pos.data_ptr<int>(),
                     (const float*)tw.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
                     (const float*)w1.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float)eps,
                     (const int*)ids.data_ptr<int>(), (const int*)ls.data_ptr<int>(), (const int*)rs.data_ptr<int>(),
                     (const int*)(done.data_ptr<int>() + done.numel() / 2));
}

// =====================================================================================================================
// attn_lean: FP8 (E4M3) causal attention, one CTA per (24-token query tile, kv head[, key split]) -- prefill_a3
// Serves (attention.py's "lean" path; no scored shape since v36):
//   - full layers with < 24 q-tiles and a context < 25K where _lean_splits picks >= 2 key splits (+ _lean_merge),
//   - sliding layers whose window is full (context >= W - 1) with < 20 q-tiles (WIN instance; + _lean_merge if split);
//   a q-tile is one (request, kv head, 24-token block) unit: ceil(L / 24) x B x 2 of them.
// Layout: Q [T, 16, 64] e4m3 (8 q heads per kv head, GQA 8:1), K head-major [B, 2, Spad, 64] (TMA, 64B swizzle),
//   V^T [B, 2, 64, Spad]; every shared-memory V^T stage carries 8 extra rows of 1.0, so the P V wgmma (m64n72k32) also
//   yields the row sums from the same E4M3 P (stock FA3 FP8 precision). Out: RMSNorm(o) * sigmoid(gate) in bf16 (the layer's o-norm-gate fused).
// Tricks: 1 TMA producer warpgroup (setmaxnreg 24) + 3 consumer warpgroups (160 regs), 6-stage K / V^T ring of 128-key
//   blocks; exact running max with a threshold test (no rescale unless the max grows); P = 2^(s c - m + 8) packed to
//   E4M3 (cvt.rn.satfinite.e4m3x2), 1/16 of the exps as an FMA-pipe polynomial (LN_POLY) to offload MUFU; full layers
//   flush the row sums to fp32 every block (v37: stock FA3 accuracy on long rows); PDL with the gather / merge.
// Measured (H200): at the tensor / softmax interference bound -- 1901 clk per round of 3 warp-blocks (model) vs 1883
//   measured (NOTES_a3.md section 8); v21 chain (gather + kernel + merge) turn 1 full 352 us, turn 4 1342, 16K x 32K
//   3607 (Task 4 summary; since replaced by attn_swk: -2.6 .. -4.5%). Few-tile shapes it keeps (v36 A/B, attn_swk
//   slower there): 2 x 100 x 1000 +11%, 1 x 50 x 5000 +34%.
// History and dropped ideas: NOTES_a3.md sections 1-11 (stale max LN_STALE, 160-key blocks, register splits),
//   /work/VERSIONS.md (prefill_a1 v1-v18, prefill_a3 v19-v21).
// =====================================================================================================================
namespace ln {
#define LN_SLACK 0.f  // exact running max (a 0.75-bit slack was no faster and less accurate)
constexpr int LW = 3;                 // consumer warpgroups (64 rows = 8 tokens x 8 heads each; 4 / 2 measured slower)
constexpr int TOK = 8 * LW;           // query tokens per CTA
constexpr int BN = 128;               // keys per block (128B-swizzled V^T rows; 64 and 160 measured slower)
constexpr int NJ = BN / 8, NK = BN / 32;  // n8 blocks of S, k32 steps of P V
constexpr int ST = 6;                 // K / V^T stages
constexpr int KB = BN * 64;           // K tile: BN keys x 64 B (64B swizzle)
constexpr int VB = 72 * BN;           // V^T tile: 64 rows (d) + 8 rows of 1.0, x BN keys
constexpr int NTH = 128 + LW * 128;
constexpr int SMEM = ST * (KB + VB) + 1024 + 256;
constexpr int REGP = 24;
// setmaxnreg.inc only gets what the producer warps release: (launch - 24) x 128 over LW x 128 consumers
constexpr int REGC = 160;

DEV uint32_t s_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void bar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
DEV void bar_expect(uint32_t a, uint32_t b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory"); }
DEV void bar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void bar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               ::"r"(a), "r"(ph) : "memory");
}
DEV void tma2(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEV void wfence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wcommit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wwait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void ffence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// opaque copies: keep loop-invariant addresses / descriptors in registers (no per-iteration rematerialization)
DEV uint32_t pin(uint32_t x) { uint32_t y; asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x)); return y; }
DEV uint64_t pin64(uint64_t x) { uint64_t y; asm volatile("mov.b64 %0, %1;" : "=l"(y) : "l"(x)); return y; }
// K-major descriptor, 64B swizzle (rows of 64 B, 8-row atoms of 512 B)
DEV uint64_t desc64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// 128B swizzle (rows of 128 B, 8-row atoms of 1024 B)
DEV uint64_t desc128(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV uint32_t pack_e4m3(float lo0, float lo1, float hi0, float hi1) {
  uint16_t a, b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a) : "f"(lo1), "f"(lo0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(hi1), "f"(hi0));
  return (uint32_t)a | ((uint32_t)b << 16);
}
#define LN_POFF 8  // P = 2^(x - m + LN_POFF): E4M3 range (P <= 256 at the reference max)
#ifndef LN_QFOLD
#define LN_QFOLD 0  // task 5 dev: Q x c 2^j folded in by the prep for every consumer (see qk_prep.cuh)
#endif
#ifndef LN_QN12
#define LN_QN12 0  // the Q fold's power of two: 0 = c 2^j in [0.707, 1.414), 1 = in [1, 2)
#endif
// the Q fold's j from c's bits (c 2^j in [0.707, 1.414), or [1, 2) under LN_QN12); the prep's qfold, attn_swk and
// attn_lean use the same rule, the host's Triton prep too (attention.py _prep_gather)
#define LN_QFOLD_J(b) (127 - (((b) >> 23) & 0xFF) - (!LN_QN12 && ((b) & 0x7FFFFF) >= 0x3504F3 ? 1 : 0))
#ifndef LN_POLY
#define LN_POLY 1  // 4-element groups (of NJ per thread and block) whose exponential runs on the FMA pipe
#endif
// 2^x on the FMA pipe to E4M3 accuracy: n = round(x) by the magic add, f in [-0.5, 0.5], degree-2 minimax for 2^f
// (max rel. error 1.8e-3 vs the E4M3 half step >= 3.1%), n added to the exponent bits. x <= -127 -> ~0.
DEV float ex2_p2(float x) {
  x = fmaxf(x, -127.f);
  const float t = x + 12582912.f;
  const float f = x - (t - 12582912.f);
  const float p = fmaf(fmaf(0.2378887f, f, 0.70340478f), f, 1.00050706f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
DEV float ex2(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}

DEV void wg_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEV void wg_qk_rs64(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DEV void wg_qk_rs128(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DEV void wg_qk_ss64(float* d, uint64_t da, uint64_t db, int acc) {  // SS: Q (A) from shared memory too
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(acc));
}
DEV void wg_qk_ss128(float* d, uint64_t da, uint64_t db, int acc) {  // SS: Q (A) from shared memory too
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(acc));
}


struct Params {
  const uint8_t* q;          // q8 [T, 16, 64] e4m3
  const int* cache_seqlens;  // [B]
  const float* k_scale;      // [1]
  const float* v_scale;      // [1]
  const __nv_bfloat16* gate; // qkv + gate offset (row stride ld_gate)
  __nv_bfloat16* out;        // [T, 1024]
  int L;                     // queries per request
  int Spad;                  // padded keys per (request, head) in K / V^T
  int window;                // sliding window (0: full); K / V^T then start at key max(0, ctx - window + 1)
  int nqb;                   // query blocks per request
  int B;
  int ld_gate;
  float scale;               // sm_scale * qk_scale_factor (k_scale applied in the kernel)
  int nsplit;                // key splits per row group (> 1: partials + merge kernel)
  __nv_bfloat16* part_o;     // [nsplit][T * 16][64]: O / l of each split
  float2* part_ml;           // [nsplit][T * 16]: (reference max (log2), l)
  unsigned long long* dbg;   // unused (kept so the kernel parameter layout, and the SASS, stay as measured)
};

// WIN: sliding-window instance (full layers compile without the window code)
template <bool WIN>
__global__ void __launch_bounds__(NTH, 1) attn_lean(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv,
                                                    const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t k_s = s_u32(smem), v_s = k_s + ST * KB;
  const uint32_t bar = v_s + ST * VB;  // full[ST], empty[ST]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // heaviest work first: block index -> (query block from the last, request, kv head)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the split merge may launch (it waits for us)
  if (threadIdx.x == 0) {  // descriptor fetch off the first TMA's critical path
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tk) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tv) : "memory");
  }
  const int sp = blockIdx.x % p.nsplit, bid = blockIdx.x / p.nsplit;
  const int h = bid & 1, b = (bid >> 1) % p.B, qb = p.nqb - 1 - (bid >> 1) / p.B;
  const int seqlen = p.cache_seqlens[b];
  const int ctx = seqlen - p.L;
  const int t0 = qb * TOK;
  const int tlast = min(p.L, t0 + TOK) - 1;
  // keys in local coordinates (the gathered copy starts at key kst); this CTA's blocks [kblo, kbhi) split nsplit ways
  const int W = WIN ? p.window : 0, kst = WIN ? max(0, ctx - W + 1) : 0;
  const int kblo = WIN ? max(0, ctx + t0 - W + 1 - kst) / BN : 0;
  const int kbhi = (ctx + tlast + 1 - kst + BN - 1) / BN;
  const int nkb_all = kbhi - kblo;
  const int kb0 = kblo + nkb_all * sp / p.nsplit, kb1 = kblo + nkb_all * (sp + 1) / p.nsplit;
  // V^T rows 64..71 of every stage: E4M3 1.0 (the row-sum columns of P V)
  for (int i = threadIdx.x; i < ST * 2 * BN; i += NTH)
    reinterpret_cast<uint32_t*>(smem + ST * KB + (i / (2 * BN)) * VB + 64 * BN)[i % (2 * BN)] = 0x38383838u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) { bar_init(bar + 8 * i, 1); bar_init(bar + 8 * ST + 8 * i, LW * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGP));
    if (warp == 0 && lane == 0) {
      // programmatic dependent of the K / V^T gather: the CTA's setup ran while it drained; its copies are
      // complete and visible after this wait (only the TMA producer reads them)
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const int kvrow = b * 2 + h;
      for (int i = 0; i < kb1 - kb0; ++i) {
        const int s = i % ST;
        bar_wait(bar + 8 * ST + 8 * s, ((i / ST) & 1) ^ 1);
        const uint32_t fb = bar + 8 * s;
        bar_expect(fb, KB + 64 * BN);
        tma2(k_s + s * KB, &tk, fb, 0, kvrow * p.Spad + (kb0 + i) * BN);
        tma2(v_s + s * VB, &tv, fb, (kb0 + i) * BN, kvrow * 64);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGC));
  const int wg = (warp >> 2) - 1, w = warp & 3, g = lane >> 2, t = lane & 3;
  // this thread's rows: tokens 8 wg + 2 w and + 1, head g
  const int tokA = t0 + 8 * wg + 2 * w, tokB = tokA + 1;
  const int posA = ctx + tokA - kst, posB = ctx + tokB - kst;  // local keys in (pos - W, pos] are visible
  const float c0_ = p.scale * *p.k_scale * 1.4426950408889634f;  // log2 units
  float c = c0_;
#if LN_QFOLD  // task 5 dev: q8 carries c 2^j (the prep's qfold); the score scale is 2^-j
  { const int b_ = __float_as_int(c0_), j_ = LN_QFOLD_J(b_); c = __int_as_float((127 - j_) << 23); }
#endif
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float lA = 0.f, lB = 0.f;  // full layers: row sums of the retired blocks (fp32; see attn_swk's LFL)
  // Q fragments (A of the QK wgmma) straight from global: rows (tokA, head g) / (tokB, head g), bytes 4t.. / 16 + 4t..
  uint32_t qa[2][4];
  {
    const int head = 8 * h + g;
    const uint8_t* qA = reinterpret_cast<const uint8_t*>(p.q) + ((size_t)(b * p.L + min(tokA, p.L - 1)) * 16 + head) * 64;
    const uint8_t* qB = reinterpret_cast<const uint8_t*>(p.q) + ((size_t)(b * p.L + min(tokB, p.L - 1)) * 16 + head) * 64;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      qa[k][0] = *reinterpret_cast<const uint32_t*>(qA + 32 * k + 4 * t);
      qa[k][1] = *reinterpret_cast<const uint32_t*>(qB + 32 * k + 4 * t);
      qa[k][2] = *reinterpret_cast<const uint32_t*>(qA + 32 * k + 16 + 4 * t);
      qa[k][3] = *reinterpret_cast<const uint32_t*>(qB + 32 * k + 16 + 4 * t);
    }
  }
  // reference max m (log2 units, finite start: no -inf cases), update threshold in raw score units, exp offset 8 - m
  const float slack_raw = LN_SLACK / c;
  float mA = -1e30f, mB = -1e30f, thA = -1e30f, thB = -1e30f, eoA = (float)LN_POFF + 1e30f, eoB = (float)LN_POFF + 1e30f;
  float sc[BN / 2];
  uint32_t pa[NK][4];
  const int nkb = kb1 - kb0;
  const uint64_t kd0 = pin64(desc64(k_s)), vd0 = pin64(desc128(v_s));
  const uint32_t fbar = pin(bar), ebar = pin(bar + 8 * ST);
  const bool lane0 = pin(lane) == 0;
  int slot = 0, pslot = 0;
  uint32_t phase = 0;
  for (int i = 0; i < nkb; ++i) {
    bar_wait(fbar + 8 * slot, phase);
    const uint64_t kd = kd0 + (uint64_t)(slot * (KB >> 4));
    wfence();
    wg_qk_rs128(sc, qa[0], kd, 0);
    wg_qk_rs128(sc, qa[1], kd + 2, 1);
    wcommit();
    wwait0();  // S_i ready; P V_{i-1} retired
#pragma unroll
    for (int x = 0; x < BN / 2; ++x) ffence(sc[x]);
#pragma unroll
    for (int x = 0; x < 36; ++x) ffence(o[x]);
    if (!WIN) { lA += o[32]; lB += o[34]; o[32] = 0.f; o[34] = 0.f; }
    if (i > 0) {
      __syncwarp();
      if (lane0) bar_arrive(ebar + 8 * pslot);
    }
    const int k0 = (kb0 + i) * BN;
    if (k0 + BN - 1 > posA) {  // causal mask (also keys past seqlen)
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int key = k0 + 8 * j + 2 * t;
        if (key > posA) sc[4 * j] = -INFINITY;
        if (key + 1 > posA) sc[4 * j + 1] = -INFINITY;
        if (key > posB) sc[4 * j + 2] = -INFINITY;
        if (key + 1 > posB) sc[4 * j + 3] = -INFINITY;
      }
    }
    if (WIN && k0 <= posB - W) {  // window: keys <= pos - W are not visible
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int key = k0 + 8 * j + 2 * t;
        if (key <= posA - W) sc[4 * j] = -INFINITY;
        if (key + 1 <= posA - W) sc[4 * j + 1] = -INFINITY;
        if (key <= posB - W) sc[4 * j + 2] = -INFINITY;
        if (key + 1 <= posB - W) sc[4 * j + 3] = -INFINITY;
      }
    }
    // exact row maxima (trees + 2 shuffles); a max above the reference (+ LN_SLACK): new reference, O rescaled
    auto exact_max = [&]() {
      float tA[NJ], tB[NJ];
#pragma unroll
      for (int j = 0; j < NJ; ++j) { tA[j] = fmaxf(sc[4 * j], sc[4 * j + 1]); tB[j] = fmaxf(sc[4 * j + 2], sc[4 * j + 3]); }
#define LN_TREE(W)                                                                     \
      if (NJ > W) {                                                                  \
        _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
          tA[j] = fmaxf(tA[j], tA[j + W]); tB[j] = fmaxf(tB[j], tB[j + W]);          \
        }                                                                            \
      }
      LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
#undef LN_TREE
      float xA = tA[0], xB = tB[0];
      xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
      xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
      xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
      xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
      if (xA > thA) {
        const float mn = xA * c, f = ex2(mA - mn);
        mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
#pragma unroll
        for (int j = 0; j < 9; ++j) { o[4 * j] *= f; o[4 * j + 1] *= f; }
        if (!WIN) lA *= f;
      }
      if (xB > thB) {
        const float mn = xB * c, f = ex2(mB - mn);
        mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
#pragma unroll
        for (int j = 0; j < 9; ++j) { o[4 * j + 2] *= f; o[4 * j + 3] *= f; }
        if (!WIN) lB *= f;
      }
    };
    // P = 2^(s c - m + LN_POFF) from the (unchanged) scores, packed to E4M3 A fragments; the first LN_POLY n8
    // blocks on the FMA pipe
    auto make_p = [&]() {
#pragma unroll
      for (int q = 0; q < NK; ++q) {
        float e[16];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int j = 4 * q + u;
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const float x = fmaf(sc[4 * j + v], c, v < 2 ? eoA : eoB);
            e[4 * u + v] = j < LN_POLY ? ex2_p2(x) : ex2(x);
          }
        }
        pa[q][0] = pack_e4m3(e[0], e[1], e[4], e[5]);
        pa[q][1] = pack_e4m3(e[2], e[3], e[6], e[7]);
        pa[q][2] = pack_e4m3(e[8], e[9], e[12], e[13]);
        pa[q][3] = pack_e4m3(e[10], e[11], e[14], e[15]);
      }
    };
    exact_max();
    make_p();
    const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
    wfence();
#pragma unroll
    for (int q = 0; q < NK; ++q) wg_pv(o, pa[q], vd + 2 * q);
    wcommit();
    pslot = slot;
    if (++slot == ST) { slot = 0; phase ^= 1; }
  }
  // unsplit CTAs: the epilogue's gate loads issued now (their latency overlaps the last P V and the row norms; issued
  // after the stores they would serialize, since out and gate may alias)
  uint32_t gv[2][8];
  if (p.nsplit == 1) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = min(r ? tokB : tokA, p.L - 1);
      const uint32_t* gp = reinterpret_cast<const uint32_t*>(p.gate + (size_t)(b * p.L + tok) * p.ld_gate + (8 * h + g) * 64);
#pragma unroll
      for (int j = 0; j < 8; ++j) gv[r][j] = __ldg(gp + 4 * j + t);
    }
  }
  wwait0();
#pragma unroll
  for (int x = 0; x < 36; ++x) ffence(o[x]);
  if (!WIN) { o[32] += lA; o[34] += lB; }
  // (no release needed for the last stage: the producer is done)
  const int head = 8 * h + g;
  if (p.nsplit > 1) {  // partial: O / l in bf16 + (m, l) per row
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = r ? tokB : tokA;
      if (tok >= p.L) continue;
      const size_t row = ((size_t)sp * p.B * p.L + (size_t)b * p.L + tok) * 16 + head;
      const float l = o[32 + 2 * r], il = l > 0.f ? 1.f / l : 0.f;
      __nv_bfloat16* op = p.part_o + row * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * j + 2 * t) = __floats2bfloat162_rn(o[4 * j + 2 * r] * il, o[4 * j + 2 * r + 1] * il);
      if (t == 0) p.part_ml[row] = make_float2(r ? mB : mA, l);
    }
    return;
  }
  // epilogue: O / l (l = the ones columns), x v_scale, per-head RMSNorm over 64, x sigmoid(gate), bf16 [T, 1024]
  const float vs = *p.v_scale;
  const float iA = vs / o[32], iB = vs / o[34];
  float qA = 0.f, qB = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o[4 * j] *= iA; o[4 * j + 1] *= iA; o[4 * j + 2] *= iB; o[4 * j + 3] *= iB;
    qA += o[4 * j] * o[4 * j] + o[4 * j + 1] * o[4 * j + 1];
    qB += o[4 * j + 2] * o[4 * j + 2] + o[4 * j + 3] * o[4 * j + 3];
  }
  qA += __shfl_xor_sync(0xffffffffu, qA, 1);
  qA += __shfl_xor_sync(0xffffffffu, qA, 2);
  qB += __shfl_xor_sync(0xffffffffu, qB, 1);
  qB += __shfl_xor_sync(0xffffffffu, qB, 2);
  const float nrA = rsqrtf(qA / 64.f + 1e-5f), nrB = rsqrtf(qB / 64.f + 1e-5f);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int tok = r ? tokB : tokA;
    if (tok >= p.L) continue;
    const size_t trow = (size_t)(b * p.L + tok);
    __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
    const float nr = r ? nrB : nrA;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int dd = 8 * j + 2 * t;
      const float2 gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv[r][j]));
      const float v0 = o[4 * j + 2 * r] * nr / (1.f + __expf(-gg.x));
      const float v1 = o[4 * j + 2 * r + 1] * nr / (1.f + __expf(-gg.y));
      *reinterpret_cast<__nv_bfloat162*>(op + dd) = __floats2bfloat162_rn(v0, v1);
    }
  }
}
}  // namespace ln

static CUtensorMap ln_map(const void* ptr, int rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                          CUtensorMapSwizzle sw) {
  CUtensorMap tm;
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = pf::get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void*>(ptr), dims, strides, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "lean attn tensor map encode failed ", (int)r);
  return tm;
}

void pf_attn_lean(torch::Tensor q8, torch::Tensor khm, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor gate, torch::Tensor out, int64_t B, int64_t L, int64_t Spad,
                  double scale, int64_t nsplit, torch::Tensor part_o, torch::Tensor part_ml, int64_t window) {
  cuuint64_t kd[2] = {64, (cuuint64_t)(B * 2 * Spad)}, ks[1] = {64};
  cuuint32_t kbx[2] = {64, (cuuint32_t)ln::BN};
  const CUtensorMap tk = ln_map(khm.data_ptr(), 2, kd, ks, kbx, CU_TENSOR_MAP_SWIZZLE_64B);
  cuuint64_t vd[2] = {(cuuint64_t)Spad, (cuuint64_t)(B * 2 * 64)}, vs[1] = {(cuuint64_t)Spad};
  cuuint32_t vbx[2] = {(cuuint32_t)ln::BN, 64};
  const CUtensorMap tv = ln_map(vt.data_ptr(), 2, vd, vs, vbx, CU_TENSOR_MAP_SWIZZLE_128B);
  ln::Params p;
  p.q = (const uint8_t*)q8.data_ptr();
  p.cache_seqlens = cache_seqlens.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.gate = (const __nv_bfloat16*)gate.data_ptr();
  p.ld_gate = (int)gate.stride(0);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.L = (int)L;
  p.Spad = (int)Spad;
  p.window = (int)window;
  p.nqb = (int)((L + ln::TOK - 1) / ln::TOK);
  p.B = (int)B;
  p.scale = (float)scale;
  p.nsplit = (int)nsplit;
  p.part_o = nsplit > 1 ? (__nv_bfloat16*)part_o.data_ptr() : nullptr;
  p.part_ml = nsplit > 1 ? (float2*)part_ml.data_ptr() : nullptr;
  p.dbg = nullptr;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(ln::attn_lean<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SMEM);
    cudaFuncSetAttribute(ln::attn_lean<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SMEM);
    init = true;
  }
  const int grid = p.nqb * (int)B * 2 * (int)nsplit;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(ln::NTH);
  cfg.dynamicSmemBytes = ln::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;  // programmatic dependent of the gather
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (window > 0) cudaLaunchKernelEx(&cfg, ln::attn_lean<true>, tk, tv, p);
  else cudaLaunchKernelEx(&cfg, ln::attn_lean<false>, tk, tv, p);
}
// =====================================================================================================================
// attn_swk: persistent stream-Q / stream-K FP8 attention (sliding and full layers) -- prefill_a3
// Serves (attention.py's "fused" and "swk" paths): every scored shape -- turn 1 / turn 4 / 16K x 32K sliding, turn 1 /
//   turn 4 / 16K x 0 / 16K x 32K / 16K x 64K full (full layers run with window 2^30) -- and every sliding ramp-up
//   chunk, sliding full windows with >= 20 q-tiles, full layers except few-tile ones (see _use_swk; a q-tile is one
//   (request, kv head, 24-token block) unit: ceil(L / 24) x B x 2 of them).
// Same tile math as attn_lean (shared helpers above). One CTA per SM; the host planner (_swk_plan) gives each CTA a
//   list of pieces (tile, key range) in SwkParams::pl: whole tiles, k-way splits or stream-K cuts; a split tile's
//   first piece merges the partials of the CTAs after it in order (flag[] handshake, per-warp, self-resetting).
// Template <LFL, DYN, CLP>:
//   LFL  full layers: the ones-column row sums flushed to fp32 registers every block (stock FA3 accuracy on long
//        near-uniform rows; NOTES_a3.md "Accuracy finding", v37).
//   DYN  longest-first tile queue claimed with atomics (flag[SW_QW]; 16K x 0 class of many short tiles).
//   CLP  sliding pair plans on a 2-CTA cluster: the writer hands its partial to the merger's smem by st.async (DSMEM)
//        instead of global memory; tail-first cuts.
//   sliding (!LFL): deferred O rescale (RSD: a block's O rescale runs after its exponentials, branch-free).
// Other tricks: conflict-free Q / gate tiles, TMA output store, idle warpgroups on padded tiles, mask guard (masks only
//   on boundary blocks), next ring slot / phase at the loop top, late gate, start-up throttle, PDL secondary of the
//   prep / gather (sliding instances issue the first Q copy after griddepcontrol.wait).
// Measured (H200, chain = gather + kernel (+ merge), L2 flushed, CUDA graphs; the q / k prep comes on top):
//   16K x 32K sliding 283 us (v21) -> 222 (v41); turn 1 sliding 27.3 (v21) -> 24.9 (v35). With the prep in the chain
//   (from v42 on): v42's prep rewrite -4.4 .. -5.9% on 16K x 32K sliding, turn 1 sliding 23.1-23.3 us at v43, v44's
//   CUDA prep / fused launch -1.5 .. -2.4% (16K x 32K) and -2.2 .. -2.5 us (turn 1) more. Full layers v21 -> v38 (Task 4 summary): turn 1 352 -> 340 us (kernel 104% of the
//   interference bound at 1.80 GHz), turn 4 1342 -> 1307 (100%), 16K x 0 775 -> 755 (108%; v41's queue -1.4 .. -1.8%),
//   16K x 32K 3607 -> 3445 (99.5%), 16K x 64K 6278 -> 6088 (97%).
// History and dropped ideas: NOTES_a3.md sections 12 (Task 3) and Task 4, /work/VERSIONS.md (v22-v44).
// =====================================================================================================================
namespace ln {
#define SW_MAXC 160  // CTAs a plan may have (>= the SM count; the host checks)
#ifndef LN_NOPROD
#define LN_NOPROD 0  // task 5 dev: no producer warpgroup (LW x 128 threads x 128 registers): one consumer lane runs the
                    // producer's load sequence as a generator (state in shared memory), before each barrier wait
#endif
constexpr int SW_NTH = LN_NOPROD ? LW * 128 : NTH;
DEV bool bar_test(uint32_t a, uint32_t ph) {  // non-blocking: has the phase with parity ph completed?
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
DEV int lds32(uint32_t a) { int v; asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
DEV void sts32(uint32_t a, int v) { asm volatile("st.shared.s32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
#ifndef LN_QSS
#define LN_QSS 0  // task 5 dev: 1 = QK in SS mode (Q straight from the tile): H100 +5 .. +9% on full layers
#endif
constexpr int BNH = 64, NJH = BNH / 8, NKH = BNH / 32;  // the tile's last (half) block
constexpr int BNQ = 32, NJQ = BNQ / 8, NKQ = BNQ / 32;  // a 32-key last block where it covers the tile
constexpr int QTB = TOK * 8 * 64;      // Q tile: TOK tokens x 8 heads x 64 B
constexpr int GTB = TOK * 8 * 64 * 2;  // gate tile: TOK tokens x 8 heads x 64 bf16
constexpr int SWK_SMEM = SMEM + 2 * (QTB + GTB) + 768;  // (Q / gate tiles 1024-aligned after the barriers)
constexpr int PART_F = 38;             // partial per consumer thread: o[36], mA, mB
constexpr int CLP_PB = LW * 128 * 80;  // CLP: the writer's compact partial in the merger's smem ([5][LW x 128] x 16 B)
constexpr int CLP_BIT = 1024, TF_BIT = 256;  // plan nm-word bits: CLP pair plan, tail-first cut (CLP instance only)
DEV uint32_t clp_mapa(uint32_t a, uint32_t r) {  // CLP: this CTA's shared address a in cluster rank r's window
  uint32_t o;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
  return o;
}
DEV void clp_st4(uint32_t a, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t b) {  // CLP: remote 16 B + tx
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(a), "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b) : "memory");
}
DEV void tma3(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               ::"r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
DEV void tma_st4(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];"
               ::"l"(tm), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
DEV void wg_qk_rs32(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DEV void wg_qk_ss32(float* d, uint64_t da, uint64_t db, int acc) {  // SS: Q (A) from shared memory too
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db), "r"(acc));
}

#ifndef LN_F16P8
#define LN_F16P8 1  // task 6, the board's f16p8 (task 5 step 4; 0 = v44's kernel): in the non-CLP instances the prep
                    // folds c 2^j into q8 (x = s 2^-j - m + 8 is one fma.f16x2), the 128-key blocks keep S as f16x2
                    // (m64n128k32.f16 accumulator, max tree on max.f16x2) and make P with a packed f16 softmax: c3d2
                    // on 8 of the 32 S registers per thread, MUFU.EX2.F16 on the rest. The CLP instance (sliding
                    // pair plans: turn 1 sliding) keeps f32 S and the stock q8. pf_attn_qfold() tells the host which
                    // launches take the folded q8. REPORT_task5_ss_f16acc.md, VERSIONS.md section 5 / T5-8
#endif
#if LN_F16P8
#ifndef LN_S16
#define LN_S16 3
#endif
#ifndef LN_EPOLY
#define LN_EPOLY 8
#endif
#endif
#ifndef LN_S16
#define LN_S16 0  // task 5 dev: the 128-key blocks' QK accumulator: 0 f32; 1 f16 (S as f16x2: max tree in max.f16x2),
                  // s c - m in fp32; 2 f16, s c - m in fma.f16x2 (c split hi + lo, reference max on a 2^-5 grid so
                  // 8 - m is exact in f16), P = ex2.approx.f16x2 -> cvt.e4m3x2.f16x2
#endif
#ifndef LN_PIPE
#define LN_PIPE 0  // task 5 dev (with LN_S16): FA3 ordering, QK(i + 1) issued before block i's softmax (two f16 S buffers);
                  // 1: P V(i - 1) waited for after the row max, 2: right after the QK(i + 1) issue
#endif
#ifndef LN_XTOK
#define LN_XTOK 1  // m2: full layers: the exponential sections of the consumer warpgroups pass a token (WG 0 -> 1 -> 2 -> 0;
                   // 256-thread named barriers 6 .. 8): breaks their convoy (H100 trace: all three in their exponentials
                   // 37% of the time, none 40%); attention-only H100 -2 .. -4% on full layers (sliding instances: +6 .. 9%,
                   // not used). The release sits where ptxas puts the bar.arrive (after 38 .. 46 of the 48 MUFUs); a
                   // release pinned after every MUFU (or per-SMSP 64-thread tokens, or two permits) measured 13 .. 24% slower
#endif
DEV void xtok_sync(int wg) { asm volatile("bar.sync %0, 256;" ::"r"(6 + wg) : "memory"); }
DEV void xtok_arrive(int wg) { asm volatile("bar.arrive %0, 256;" ::"r"(6 + (wg + 1 == LW ? 0 : wg + 1)) : "memory"); }
DEV void wg_qk_rs128h(uint32_t* d, const uint32_t* a, uint64_t db, int acc) {  // f16 accumulator (S as f16x2)
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DEV void wg_qk_ss128h(uint32_t* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "l"(da), "l"(db), "r"(acc));
}
DEV void hfence(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }
DEV uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t hex2(uint32_t a) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
DEV uint32_t e4m3x2_h(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
DEV uint32_t e4m3x2_f(float lo, float hi) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo)); return d; }
DEV float h2f(uint32_t a, int hi) {  // one f16 half of a pair -> f32
  float f; const uint16_t u = (uint16_t)(hi ? a >> 16 : a); asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f;
}
DEV uint32_t f2h2_below(float x) {  // positive x -> the largest f16 strictly below x, as a broadcast pair
  uint16_t u; asm("cvt.rz.f16.f32 %0, %1;" : "=h"(u) : "f"(x));
  float b; asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(u));
  if (b >= x) --u;  // (x exactly representable)
  return (uint32_t)u | ((uint32_t)u << 16);
}
DEV uint32_t f2h2_pos(float x) {  // positive x -> f16 (round to nearest, at least the smallest subnormal) pair
  uint16_t u; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(x));
  if (u == 0) u = 1;
  return (uint32_t)u | ((uint32_t)u << 16);
}
DEV uint32_t f2h2(float x) {  // f32 -> (f16, f16) broadcast pair, round to nearest
  uint16_t u; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(x)); return (uint32_t)u | ((uint32_t)u << 16);
}

#ifndef LN_EPOLY
#define LN_EPOLY 0  // task 5 dev (LN_S16 3): s16 registers per block (of 32 per thread) whose exponential is a packed f16
                    // polynomial (c3d2 / c3d3, attn_a1 expsearch), the rest MUFU
#endif
#ifndef LN_EPDEG
#define LN_EPDEG 2
#endif
#ifndef LN_ECOMP
#define LN_ECOMP 0  // LN_S16 3: of the MUFU registers, how many get P x (1 + 2^-10) (one HMUL2) before the E4M3 rounding:
                   // MUFU.EX2.F16 truncates (-4.1e-3 codes), the compensated one rounds up (+9.2e-3); mixed, the mean cancels
#endif
#ifndef LN_EX16
#define LN_EX16 1   // LN_S16 3, MUFU part: 1 ex2.approx.f16x2 (2 MUFU.EX2.F16 + PRMT), 0 via f32 (2 converts + 2 MUFU.EX2)
#endif
DEV uint32_t c3h(uint32_t hx) {  // f16x2 x -> 2 E4M3 (expsearch families/cands.cuh exps_c3 without its input convert)
  uint32_t t, jf, f, p, r; uint16_t o;
  asm("max.f16x2 %0, %1, %2;" : "=r"(hx) : "r"(hx), "r"(0xC980C980u));
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(hx), "r"(0x660B660Bu));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(jf) : "r"(t), "r"(0x660B660Bu));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(hx), "r"(jf));
  if (LN_EPDEG == 2) {
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(0x07DA07DAu), "r"(0x0DA10DA1u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x10001000u));
  } else {
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(0x01C401C4u), "r"(0x07BF07BFu));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x0D8C0D8Cu));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x10001000u));
  }
  asm("{\n\t.reg .b32 e;\n\tand.b32 e, %1, 0x001F001F;\n\tshl.b32 e, e, 10;\n\tadd.u32 %0, %2, e;\n\t}" : "=r"(r) : "r"(t), "r"(p));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
  return o;
}
DEV uint32_t mufu_h(uint32_t x) {  // f16x2 x -> 2 E4M3 through the MUFU
  if (LN_EX16) return e4m3x2_h(hex2(x));
  const float a = h2f(x, 0), b = h2f(x, 1);
  return e4m3x2_f(ex2(a), ex2(b));
}

struct SwkParams {
  const uint8_t* q;          // q8 [T, 8H, 64] e4m3 (q / gate / out / ld_gate: set by the host, not read by the kernel,
                             // which uses the TMA maps tq / tg / to; kept, like dbg, for the parameter layout)
  const int* cache_seqlens;  // [B]
  const float* k_scale;      // [1]
  const float* v_scale;      // [1]
  const __nv_bfloat16* gate; // (row stride ld_gate) heads 8H x 64
  __nv_bfloat16* out;        // [T, 8H x 64]
  float* part;               // [C][PART_F][LW x 128] partials (20 of the PART_F words used)
  unsigned* flag;            // [C] partial ready: + 1 per writer warp, + 1 per merger warp (the last one resets it)
  unsigned long long* dbg;   // unused (kept so the kernel parameter layout, and the SASS, stay as measured)
  int L, Spad, window, nqb, B, H, ld_gate, ce;  // ce: estimated context (page-table length - L) of the plan
  unsigned nqb_m, H_m;       // n / nqb = (nqb_m ? umulhi(n, nqb_m) : n) >> nqb_s (exact for n < 2^31), same for H
  int nqb_s, H_s;
  float scale;
  int pl[SW_MAXC][5];        // CTA c: fA, iA, fB, iB, nm (iB > 0: the last piece is tile fB's first part, merged
                             // with the partials of CTAs c + 1 .. c + nm; nm bits 8 / 9 / 10: tail-first (CLP) /
                             // DYN / CLP plan)
  int dF;                    // DYN: tiles in the queue (nqb x B x H)
  unsigned bh_m;             // DYN: n / (B H) = (bh_m ? umulhi(n, bh_m) : n) >> bh_s
  int bh_s;
};
constexpr int SW_QW = SW_MAXC;  // DYN: flag[SW_QW] queue claims, flag[SW_QW + 1] failed claims (both self-resetting)

// tq: q8 as uint8 [T, 8H, 64], box 64 x 8 heads x TOK, 64B swizzle; tg: gate as bf16 [T, 8H, 64] (row stride ld_gate),
// box 64 x 8 x TOK, 128B swizzle; to: out as bf16 [B, L, 8H, 64], box 64 x 8 x 8 rows (one warpgroup), 128B swizzle
// LFL: row sums flushed out of the tensor core every block (full layers: long rows); DYN: whole tiles from a
// longest-first queue (context-0-like full layers: CTA c starts with tile ord(c), the producer claims each next tile
// with one atomic after issuing the current tile's last K / V block, a sentinel geometry (b = -1) ends the piece loop);
// CLP: a sliding pair plan (merger 2k [f, 0, f, i, 1], writer 2k + 1 [f, i, f + 1, 0, 0]) as 2-CTA clusters: the writer
// st.async's its compact partial into the merger's shared memory (complete_tx on the merger's pbar, armed in the
// prologue), no global partial / flag; tail-first rows (nm bit 8): the tile's tail block goes with its first part
template <bool LFL, bool DYN, bool CLP>
__global__ void __launch_bounds__(SW_NTH, 1) attn_swk(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv,
                                                   const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tg,
                                                   const __grid_constant__ CUtensorMap to, const __grid_constant__ SwkParams p) {
  constexpr bool RSD = !LFL;  // sliding: the O rescale of a block runs after its exponentials (branch-free, x 1 if no new max)
  constexpr bool QL = !LFL;   // sliding: q8 may come from the PDL primary (fused path: _prep_gather): first Q copy after the wait
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t k_s = s_u32(smem), v_s = k_s + ST * KB;
  const uint32_t bar = v_s + ST * VB;  // full[ST], empty[ST], Q / gate full[2], Q / gate empty[2]
  const uint32_t qgf = bar + 16 * ST, qge = qgf + 16;  // (Q + geometry) full[2], (Q / gate) empty[2]
  const uint32_t gfb = bar + 256;                     // gate full[2]: waited for at the piece's end
  const uint32_t q_s = bar + 1024, g_s = q_s + 2 * QTB;  // swizzled Q / gate tiles: 1024-aligned
  const uint32_t geo_s = bar + 512;                       // piece geometry [2][16 ints] (producer -> consumers)
  const uint32_t prs = bar + 768;                         // LN_NOPROD: the generator's state [19 ints]
  const uint32_t pbar = bar + 288, prt_s = g_s + 2 * GTB;  // CLP: pair-partial mbarrier, partial region (after the gate tiles)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tk) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tv) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tq) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tg) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&to) : "memory");
  }
  const int cta = blockIdx.x;
  const int fA = p.pl[cta][0], iA = p.pl[cta][1], fB = p.pl[cta][2], iB = p.pl[cta][3];
  const int nm = CLP ? p.pl[cta][4] & 255 : p.pl[cta][4];
  const bool tailfirst = CLP && (p.pl[cta][4] & TF_BIT);  // CLP split tiles: the tail block goes with the first part
  const int fEnd = iB > 0 ? fB + 1 : fB;  // pieces: tiles fA .. fEnd - 1
  const int W = p.window;
  // tile f -> b, h, t0, tlast, ctx, kst; local keys: nfull full blocks from kstart, then the half block. nfe: the
  // plan's full-block count of the tile (estimated context)
  auto tile = [&](int f, int& b, int& h, int& t0, int& tlast, int& ctx, int& kst, int& kstart, int& nfull, int& nfe,
                  int& quarter) {
    const int bh = (int)((p.nqb_m ? __umulhi((unsigned)f, p.nqb_m) : (unsigned)f) >> p.nqb_s), qt = f - bh * p.nqb;
    b = (int)((p.H_m ? __umulhi((unsigned)bh, p.H_m) : (unsigned)bh) >> p.H_s); h = bh - b * p.H;
    ctx = __ldg(p.cache_seqlens + b) - p.L;
    t0 = qt * TOK; tlast = min(p.L, t0 + TOK) - 1;
    kst = max(0, ctx - W + 1);
    const int lo = max(0, ctx + t0 - W + 1 - kst), hs = ((ctx + tlast + 1 - kst + 31) & ~31) - BNH;
    nfull = hs > lo ? (hs - lo + BN - 1) >> 7 : 0;  // BN = 128
    // a 32-key tail instead of the 64-key one when the same number of full blocks still reaches the first key
    const int qs = hs + (BNH - BNQ), nq = qs > lo ? (qs - lo + BN - 1) >> 7 : 0;
    quarter = nq == nfull;
    kstart = (quarter ? qs : hs) - nfull * BN;
    const int kse = max(0, p.ce - W + 1);
    const int loe = max(0, p.ce + t0 - W + 1 - kse), hse = ((p.ce + tlast + 1 - kse + 31) & ~31) - BNH;
    nfe = hse > loe ? (hse - loe + BN - 1) >> 7 : 0;
  };
  // piece of tile f in this CTA: actual full blocks [js, je), half block or not; first / last part of the tile
  auto piece = [&](int f, int nfull, int nfe, int& js, int& je, bool& half, bool& first, bool& last) {
    const int s = f == fA ? iA : 0, e = (f == fB && iB > 0) ? iB : nfe + 1;
    first = s == 0; last = e == nfe + 1; half = tailfirst ? first : last;
    const int sf = min(s, nfe), ef = min(e, nfe);
    if (nfull == nfe) {  // the planned length (always for full windows): identity, no division
      js = sf; je = ef;
    } else {
      js = nfe > 0 ? sf * nfull / nfe : 0;
      je = nfe > 0 ? ef * nfull / nfe : 0;
    }
  };
  for (int i = threadIdx.x; i < ST * 2 * BN; i += SW_NTH)
    reinterpret_cast<uint32_t*>(smem + ST * KB + (i / (2 * BN)) * VB + 64 * BN)[i % (2 * BN)] = 0x38383838u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) { bar_init(bar + 8 * i, 1); bar_init(bar + 8 * ST + 8 * i, LW * 4); }
    for (int i = 0; i < 2; ++i) { bar_init(qgf + 8 * i, 1); bar_init(qge + 8 * i, LW * 4); bar_init(gfb + 8 * i, 1); }
    if (CLP) bar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CLP && nm > 0 && iB > 0) bar_expect(pbar, CLP_PB);  // CLP merger: armed for the peer's partial bytes
    if (LN_NOPROD) {  // st, nn, pn, i, nb, s, ph, gq, f, kvrow, kstart, nfull, js, je, b, h, t0, fl
      for (int k = 0; k < 19; ++k) sts32(prs + 4 * k, 0);
      sts32(prs + 4, DYN ? cta : fA);
      sts32(prs + 24, 1);
    }
  }
  __syncthreads();
  if (CLP) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // (pbar initialised: the writer waits)
#if !LN_NOPROD
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGP));  // 128 x 24 + 384 x 160 <= 64 K registers
    if (warp == 0 && lane == 0) {
      // a piece's Q [TOK rows][8 heads][64 B] (64B swizzle: head g's 16-B chunk c at g x 64 + 16 (c ^ ((g >> 1) & 3)))
      // and gate [TOK rows][8 heads][64 bf16] (128B swizzle: chunk j at g x 128 + 16 (j ^ g)), conflict-free fragment
      // reads; one TMA box each; rows past the request's queries load finite neighbours / zeros (unused). The piece's
      // geometry (b, h, t0, tlast, ctx - kst, kstart, nfull, js, je, flags) goes to the consumers in shared memory,
      // written before the full barrier's arrive (release)
      int pn = 0;  // DYN: pieces issued so far (Q / gate / geometry slot parity)
      auto dord = [&](int n) {  // DYN: claim n -> tile (longest first: q-tile nqb - 1 - n / (B H), (b, h) = n % (B H))
        const int q = (int)((p.bh_m ? __umulhi((unsigned)n, p.bh_m) : (unsigned)n) >> p.bh_s);
        return (n - q * p.B * p.H) * p.nqb + (p.nqb - 1 - q);
      };
      auto load_qg = [&](int f, int b, int h, int t0, const int* geo) {
        const int n = DYN ? pn : f - fA, par = n & 1;
        bar_wait(qge + 8 * par, ((n >> 1) & 1) ^ 1);
        asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(geo_s + 64 * par), "r"(geo[0]), "r"(geo[1]), "r"(geo[2]), "r"(geo[3]) : "memory");
        asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(geo_s + 64 * par + 16), "r"(geo[4]), "r"(geo[5]), "r"(geo[6]), "r"(geo[7]) : "memory");
        asm volatile("st.shared.v2.s32 [%0], {%1, %2};" ::"r"(geo_s + 64 * par + 32), "r"(geo[8]), "r"(geo[9]) : "memory");
        bar_expect(qgf + 8 * par, TOK * 512);
        tma3(q_s + par * QTB, &tq, qgf + 8 * par, 0, 8 * h, b * p.L + t0);
      };
      // the gate tile (needed only by the piece's epilogue) on its own barrier; the first piece's is issued after its
      // first two K / V blocks (the start-up burst of every CTA's Q + ring fill comes first)
      auto load_gate = [&](int f, int b, int h, int t0) {
        const int par = (DYN ? pn : f - fA) & 1;
        bar_expect(gfb + 8 * par, TOK * 1024);
        tma3(g_s + par * GTB, &tg, gfb + 8 * par, 0, 8 * h, b * p.L + t0);
      };
      auto first_qg = [&]() {
        if (fA < fEnd) {
          int b, h, t0, tlast, ctx, kst, kstart, nfull, nfe, js, je;
          bool half, first, last;
          int quarter; tile(fA, b, h, t0, tlast, ctx, kst, kstart, nfull, nfe, quarter);
          piece(fA, nfull, nfe, js, je, half, first, last);
          const int geo[10] = {b, h, t0, tlast, ctx - kst, kstart, nfull, js, je, (int)half | (int)first << 1 | (int)last << 2 | quarter << 3};
          load_qg(fA, b, h, t0, geo);
        }
      };
      if (!QL) first_qg();  // full layers: q8 and gate come from kernels before the gather: the first copies need no wait
      asm volatile("griddepcontrol.wait;" ::: "memory");  // the gathered K / V^T copies (and q8) are complete and visible
      if (QL) first_qg();   // sliding: on the fused path q8 is written by the primary (_prep_gather)
      int s = 0;
      uint32_t ph = 1;
      for (int nn = DYN ? cta : fA; DYN ? nn < p.dF : nn < fEnd; ++pn) {  // (DYN: nn = claim index)
        const int f = DYN ? dord(nn) : nn;  // (DYN: the first is ord(cta) = fA, its Q issued above)
        int b, h, t0, tlast, ctx, kst, kstart, nfull, nfe, js, je;
        bool half, first, last;
        int quarter; tile(f, b, h, t0, tlast, ctx, kst, kstart, nfull, nfe, quarter);
        piece(f, nfull, nfe, js, je, half, first, last);
        const int kvrow = b * p.H + h;
        if (DYN ? pn > 0 : f > fA) {
          const int geo[10] = {b, h, t0, tlast, ctx - kst, kstart, nfull, js, je, (int)half | (int)first << 1 | (int)last << 2 | quarter << 3};
          load_qg(f, b, h, t0, geo);
          load_gate(f, b, h, t0);
        }
        const int nb = je - js + (half ? 1 : 0);
        if (f == fA && nb == 0) load_gate(f, b, h, t0);
        for (int i = 0; i < nb; ++i) {  // full blocks js .. je - 1, then the half block (a full-size load)
          if (f == fA && i == 2) load_gate(f, b, h, t0);
          if (f == fA && i == 1) bar_wait(bar, 0);  // start-up: block 0 lands before the rest of the ring fill is issued
          const int key = kstart + (CLP && i >= je - js ? nfull : js + i) * BN;  // (the tail sits after the last full block)
          bar_wait(bar + 8 * ST + 8 * s, ph);
          const uint32_t fb = bar + 8 * s;
          bar_expect(fb, KB + 64 * BN);
          tma2(k_s + s * KB, &tk, fb, 0, kvrow * p.Spad + key);
          tma2(v_s + s * VB, &tv, fb, key, kvrow * 64);
          if (++s == ST) { s = 0; ph ^= 1; }
        }
        if (f == fA && nb > 0 && nb <= 2) load_gate(f, b, h, t0);
        // DYN: claim the next tile (its latency hides behind the ring's remaining blocks of this one; redux.sync keeps
        // the index in a uniform register, so the tile geometry stays on the uniform datapath: no producer spills)
        nn = DYN ? (int)__reduce_max_sync(1u, atomicAdd(p.flag + SW_QW, 1u)) + (int)gridDim.x : nn + 1;
      }
      if (DYN) {  // the queue is empty: a sentinel geometry (b = -1) in the next slot, then the queue reset
        const int par = pn & 1;
        bar_wait(qge + 8 * par, ((pn >> 1) & 1) ^ 1);
        asm volatile("st.shared.s32 [%0], %1;" ::"r"(geo_s + 64 * par), "r"(-1) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(qgf + 8 * par) : "memory");
        __threadfence();  // (this CTA's failing claim is performed: its value was used)
        if (atomicAdd(p.flag + SW_QW + 1, 1u) == gridDim.x - 1) {  // every CTA has made its failing claim
          p.flag[SW_QW] = 0u;
          p.flag[SW_QW + 1] = 0u;
        }
      }
    }
    return;
  }
#endif
  if (!LN_NOPROD) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGC));
  const int wg = (warp >> 2) - (LN_NOPROD ? 0 : 1), w = warp & 3, g = lane >> 2, t = lane & 3;
  const int ct = threadIdx.x - (LN_NOPROD ? 0 : 128);  // consumer thread 0 .. LW x 128 - 1
  const float c0_ = p.scale * *p.k_scale * 1.4426950408889634f;  // log2 units
  // QF: q8 carries c 2^j (the prep's qfold), the score scale is 2^-j (LN_F16P8: not in the CLP instance; dev LN_QFOLD:
  // everywhere); S16: the 128-key blocks' S as f16x2 (LN_S16, not in the CLP instance)
  constexpr bool QF = CLP ? LN_QFOLD != 0 : (LN_QFOLD || LN_F16P8);
  constexpr int S16 = CLP ? 0 : LN_S16;
  float c = c0_;
  if (QF) { const int b_ = __float_as_int(c0_), j_ = LN_QFOLD_J(b_); c = __int_as_float((127 - j_) << 23); }
  const float vs = *p.v_scale;
  const float slack_raw = LN_SLACK / c;
#if LN_S16 == 3
  const uint32_t ci2 = f2h2(c);  // 2^-j (LN_QFOLD) as an exact f16 pair
#endif
#if LN_S16 == 2 || LN_S16 == 4
  // c = hi + lo in f16 pairs (s c to ~21 bits); hi the largest f16 strictly below c, so lo > 0 and a masked s = -inf
  // stays -inf through both fma.f16x2 (a lo <= 0 turned -inf x lo + e into +inf, then -inf + inf = NaN)
  const uint32_t ch2 = f2h2_below(c), cl2 = f2h2_pos(c - h2f(ch2, 0));
#endif
  const uint64_t kd0 = pin64(desc64(k_s)), vd0 = pin64(desc128(v_s));
  const uint32_t fbar = pin(bar), ebar = pin(bar + 8 * ST);
  const bool lane0 = pin(lane) == 0;
  int slot = 0, pslot = 0;
  uint32_t phase = 0;
  // QK in SS mode: the A operand straight from the Q tile. Rows 8 wg .. 8 wg + 7 of the tile (tokens) x 8 heads are
  // this warpgroup's 64 wgmma rows in hardware order (row R = token 8 wg + R / 8, head R % 8, at R x 64 B), the
  // tile's TMA 64B swizzle is the K-major layout desc64 describes (as for K); + 2 = the second k32 (32 B)
  const uint64_t qd0 = pin64(desc64(q_s + __reduce_max_sync(0xffffffffu, (unsigned)wg) * 4096u));
  uint32_t qa[2][4];  // RS mode (LN_QSS 0): Q fragments in registers
#if LN_NOPROD
  // the producer's load sequence as a generator, run by one lane (warp 0, lane 0) before each barrier wait of its
  // warpgroup: Q + geometry per piece, the gate, the K / V ring, DYN claims and the sentinel, in the producer's order.
  // Items the leader's own warpgroup needs next (piece <= need_p, block <= need_g) are waited for (their stages are
  // held only by slower warpgroups, which need only items already issued); later ones only if their slot is free
  // (test_wait), so the leader never blocks on a slot its own warpgroup still has to release. kv = false: before the
  // PDL wait (only a full layer's first Q may go)
  const bool leader = warp == 0 && lane == 0;
  auto produce = [&](int need_p, int need_g, bool kv) {
    int st = lds32(prs), nn = lds32(prs + 4), pn = lds32(prs + 8), i = lds32(prs + 12), nb = lds32(prs + 16);
    int s = lds32(prs + 20), gq = lds32(prs + 28), kvrow = lds32(prs + 36), kstart = lds32(prs + 40);
    uint32_t ph = (uint32_t)lds32(prs + 24);
    int nfull = lds32(prs + 44), js = lds32(prs + 48), je = lds32(prs + 52), b = lds32(prs + 56), h = lds32(prs + 60);
    int t0 = lds32(prs + 64), fl = lds32(prs + 68);
    auto gate = [&]() {
      const int par = pn & 1;
      bar_expect(gfb + 8 * par, TOK * 1024);
      tma3(g_s + par * GTB, &tg, gfb + 8 * par, 0, 8 * h, b * p.L + t0);
    };
    for (;;) {
      if (st == 2) break;
      if (st == 0) {  // the next piece's Q + geometry (+ gate)
        const bool must = pn <= need_p;
        const int par = pn & 1;
        const uint32_t qph = ((pn >> 1) & 1) ^ 1;
        if (DYN ? nn >= p.dF : nn >= fEnd) {
          if (DYN) {  // the queue is empty: the sentinel geometry, then the queue reset
            if (!must && !bar_test(qge + 8 * par, qph)) break;
            bar_wait(qge + 8 * par, qph);
            sts32(geo_s + 64 * par, -1);
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(qgf + 8 * par) : "memory");
            __threadfence();
            if (atomicAdd(p.flag + SW_QW + 1, 1u) == gridDim.x - 1) { p.flag[SW_QW] = 0u; p.flag[SW_QW + 1] = 0u; }
          }
          st = 2;
          break;
        }
        if (QL && !kv) break;
        if (!must && !bar_test(qge + 8 * par, qph)) break;
        bar_wait(qge + 8 * par, qph);
        int f;
        if (DYN) {
          const int q = (int)((p.bh_m ? __umulhi((unsigned)nn, p.bh_m) : (unsigned)nn) >> p.bh_s);
          f = (nn - q * p.B * p.H) * p.nqb + (p.nqb - 1 - q);
        } else {
          f = nn;
        }
        int tlast, ctx, kst, nfe, quarter;
        bool half, first, last;
        tile(f, b, h, t0, tlast, ctx, kst, kstart, nfull, nfe, quarter);
        piece(f, nfull, nfe, js, je, half, first, last);
        const int fl9 = (int)half | (int)first << 1 | (int)last << 2 | quarter << 3;
        asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(geo_s + 64 * par), "r"(b), "r"(h), "r"(t0), "r"(tlast) : "memory");
        asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(geo_s + 64 * par + 16), "r"(ctx - kst), "r"(kstart), "r"(nfull), "r"(js) : "memory");
        asm volatile("st.shared.v2.s32 [%0], {%1, %2};" ::"r"(geo_s + 64 * par + 32), "r"(je), "r"(fl9) : "memory");
        bar_expect(qgf + 8 * par, TOK * 512);
        tma3(q_s + par * QTB, &tq, qgf + 8 * par, 0, 8 * h, b * p.L + t0);
        kvrow = b * p.H + h;
        nb = je - js + (half ? 1 : 0);
        i = 0;
        fl = half ? 1 : 0;
        if (pn > 0) { gate(); fl |= 2; }
        else if (nb == 0) { gate(); fl |= 2; }
        st = 1;
        continue;
      }
      if (i < nb) {  // the piece's blocks: full blocks js .. je - 1, then the half block (a full-size load)
        if (!kv) break;
        const bool mustb = gq <= need_g;
        if (!(fl & 2) && i == 2) { gate(); fl |= 2; }  // the first piece's gate after its first two blocks
        if (pn == 0 && i == 1) bar_wait(bar, 0);       // start-up: block 0 lands before the rest of the ring fill
        if (!mustb && !bar_test(bar + 8 * ST + 8 * s, ph)) break;
        bar_wait(bar + 8 * ST + 8 * s, ph);
        const int key = kstart + (CLP && i >= je - js ? nfull : js + i) * BN;
        const uint32_t fb = bar + 8 * s;
        bar_expect(fb, KB + 64 * BN);
        tma2(k_s + s * KB, &tk, fb, 0, kvrow * p.Spad + key);
        tma2(v_s + s * VB, &tv, fb, key, kvrow * 64);
        if (++s == ST) { s = 0; ph ^= 1u; }
        ++i;
        ++gq;
        continue;
      }
      if (!(fl & 2)) { gate(); fl |= 2; }
      nn = DYN ? (int)__reduce_max_sync(1u, atomicAdd(p.flag + SW_QW, 1u)) + (int)gridDim.x : nn + 1;
      ++pn;
      st = 0;
    }
    sts32(prs, st); sts32(prs + 4, nn); sts32(prs + 8, pn); sts32(prs + 12, i); sts32(prs + 16, nb); sts32(prs + 20, s);
    sts32(prs + 24, (int)ph); sts32(prs + 28, gq); sts32(prs + 36, kvrow); sts32(prs + 40, kstart); sts32(prs + 44, nfull);
    sts32(prs + 48, js); sts32(prs + 52, je); sts32(prs + 56, b); sts32(prs + 60, h); sts32(prs + 64, t0); sts32(prs + 68, fl);
  };
  // fast path (block loops, tails, idle warpgroups): only the generator's current piece's remaining K / V blocks (a
  // dozen small values, no tile geometry); crossing into the next piece is left to the piece-start call, where O is
  // dead and the live set is small (the full generator inlined in the block loop spilled at 128 registers)
  auto produce_fast = [&](int need_g) {
    if (lds32(prs) != 1) return;
    int i = lds32(prs + 12);
    const int nb = lds32(prs + 16);
    if (i >= nb) return;
    int s = lds32(prs + 20), gq = lds32(prs + 28), fl = lds32(prs + 68);
    uint32_t ph = (uint32_t)lds32(prs + 24);
    const int pn = lds32(prs + 8), kvrow = lds32(prs + 36), kstart = lds32(prs + 40), nfull = lds32(prs + 44);
    const int js = lds32(prs + 48), je = lds32(prs + 52);
    for (; i < nb; ++i) {
      const bool mustb = gq <= need_g;
      if (!(fl & 2) && i == 2) {  // the first piece's gate after its first two blocks
        const int b = lds32(prs + 56), h = lds32(prs + 60), t0 = lds32(prs + 64), par = pn & 1;
        bar_expect(gfb + 8 * par, TOK * 1024);
        tma3(g_s + par * GTB, &tg, gfb + 8 * par, 0, 8 * h, b * p.L + t0);
        fl |= 2;
      }
      if (!mustb && !bar_test(bar + 8 * ST + 8 * s, ph)) break;
      bar_wait(bar + 8 * ST + 8 * s, ph);
      const int key = kstart + (CLP && i >= je - js ? nfull : js + i) * BN;
      const uint32_t fb = bar + 8 * s;
      bar_expect(fb, KB + 64 * BN);
      tma2(k_s + s * KB, &tk, fb, 0, kvrow * p.Spad + key);
      tma2(v_s + s * VB, &tv, fb, key, kvrow * 64);
      if (++s == ST) { s = 0; ph ^= 1u; }
      ++gq;
    }
    sts32(prs + 12, i); sts32(prs + 20, s); sts32(prs + 24, (int)ph); sts32(prs + 28, gq); sts32(prs + 68, fl);
  };
  if (leader) {
    if (!QL) produce(0, -1, false);  // full layers: q8 and gate come from kernels before the gather
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the gathered K / V^T copies (and q8) are complete and visible
    produce(0, -1, true);
  }
#define LN_PRODUCE(np, ng) if (leader) produce(np, ng, true)
#define LN_PRODUCE_FAST(ng) if (leader) produce_fast(ng)
#else
#define LN_PRODUCE(np, ng)
#define LN_PRODUCE_FAST(ng)
#endif
  constexpr bool XTOK = LN_XTOK != 0 && LFL && !CLP && LN_S16 == 3 && !LN_PIPE;
  if (XTOK && wg == LW - 1) asm volatile("bar.arrive 6, 256;" ::: "memory");  // the token's first turn: WG 0
  int gcons = 0;  // LN_NOPROD: K / V blocks this warpgroup has waited for (the leader's position in the load sequence)
  int relp = -1;  // Q / gate tile pair whose release waits for its output store's shared-memory read (warp 0 of a WG)
  for (int f = fA; DYN || f < fEnd; ++f) {
    int b, h, t0, tlast, cmk, kstart, nfull, js, je, fl;  // the piece's geometry from the producer (cmk = ctx - kst)
    const int par = (f - fA) & 1;
    const int rA = 8 * wg + 2 * w;  // this thread's rows within the tile: rA, rA + 1 (head g)
    {
      LN_PRODUCE(f - fA, gcons - 1);
      bar_wait(qgf + 8 * par, ((f - fA) >> 1) & 1);
      asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(b), "=r"(h), "=r"(t0), "=r"(tlast) : "r"(geo_s + 64 * par));
      asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(cmk), "=r"(kstart), "=r"(nfull), "=r"(js) : "r"(geo_s + 64 * par + 16));
      asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(je), "=r"(fl) : "r"(geo_s + 64 * par + 32));
      if (!LN_QSS) {
        // row r, head g, byte 32 k + 16 x + 4 t of the head's 64: chunk c = 2 k + x at r x 512 + g x 64 + 16 (c ^ ((g >> 1) & 3))
        const uint32_t qS = q_s + par * QTB + rA * 512 + g * 64 + 4 * t, gx = (g >> 1) & 3;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qa[k][0]) : "r"(qS + (((2 * k) ^ gx) << 4)));
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qa[k][1]) : "r"(qS + 512 + (((2 * k) ^ gx) << 4)));
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qa[k][2]) : "r"(qS + (((2 * k + 1) ^ gx) << 4)));
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qa[k][3]) : "r"(qS + 512 + (((2 * k + 1) ^ gx) << 4)));
        }
      }
    }
    if (DYN && __reduce_max_sync(0xffffffffu, (unsigned)(b < 0))) break;  // DYN: the sentinel (queue empty)
    const uint64_t qd = qd0 + (uint64_t)(par * (QTB >> 4));  // this piece's Q tile (parity par)
    const bool half = fl & 1, first = (fl >> 1) & 1, last = (fl >> 2) & 1;
    const int quarter = fl >> 3;
    const int tokA = t0 + rA, tokB = tokA + 1;
    const int posA = cmk + tokA, posB = cmk + tokB;  // local keys in (pos - W, pos] are visible
    const int lbA = max(posA - W, -1), lbB = max(posB - W, -1);  // keys <= lb are masked (window; below the copy)
    const int lbT = max(cmk + tlast - W, -1);
    const int posTmin = cmk + t0;  // the tile's smallest query position (local keys)
    const int khalf = kstart + nfull * BN;
    float o[36];
#pragma unroll
    for (int x = 0; x < 36; ++x) o[x] = 0.f;
    float lA = 0.f, lB = 0.f;  // LFL: row sums of the blocks retired so far (fp32, CUDA cores)
    float mA = -1e30f, mB = -1e30f, thA = -1e30f, thB = -1e30f, eoA = (float)LN_POFF + 1e30f, eoB = (float)LN_POFF + 1e30f;
    float sc[BN / 2];
    uint32_t pa[NK][4];
    int done = 0;  // blocks of this piece already issued (the previous one's stage is released after the next QK)
    if (w == 0 && relp >= 0) {  // the previous piece's output store has read its tile (by now): release the tiles
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      if (lane0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 4;" ::"r"(qge + 8 * relp) : "memory");
      relp = -1;
    }
    // a warpgroup without a row in this tile (a request's last, partial q-tile) follows the ring: waits for each block
    // and releases the previous one as the computing warpgroups do, no QK / softmax / P V; its output rows are clipped
    // by the store (wg through redux.sync: a uniform register, so the branch and the ring slot stay uniform for ptxas)
    const bool idle = t0 + 8 * (int)__reduce_max_sync(0xffffffffu, (unsigned)wg) > tlast;
    if (idle) {
      const int nb = je - js + (half ? 1 : 0);
      for (int x = 0; x < nb; ++x, ++done) {
        LN_PRODUCE_FAST(gcons);
        bar_wait(fbar + 8 * slot, phase);
        if (LN_NOPROD) ++gcons;
        if (XTOK && x < je - js) { xtok_sync(wg); xtok_arrive(wg); }  // (the computing warpgroups' full blocks)
        if (done > 0)  // one arrive per warp, predicated
          asm volatile("{\n.reg .pred q;\nsetp.eq.u32 q, %1, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
                       ::"r"(ebar + 8 * pslot), "r"(lane) : "memory");
        pslot = slot;
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    }
    const int jeL = idle ? js : je;
#if LN_S16 && LN_PIPE
    if constexpr (S16 != 0) {
    // FA3 ordering on two f16 S buffers (same registers as one f32 S): block i's softmax runs while QK(i + 1) is on
    // the tensor core. Per block: issue QK(i + 1) into the other buffer; wait for QK(i) only (P V(i - 1) may still run);
    // masks + row max; wait for P V(i - 1) (stage, O and the P buffer free); deferred O rescale; P(i); issue P V(i)
    uint32_t sx[BN / 4], sy[BN / 4];
    auto qk16 = [&](uint32_t (&s)[BN / 4], int sl) {
      const uint64_t kd = kd0 + (uint64_t)(sl * (KB >> 4));
      wfence();
      if (LN_QSS) { wg_qk_ss128h(s, qd, kd, 0); wg_qk_ss128h(s, qd + 2, kd + 2, 1); }
      else { wg_qk_rs128h(s, qa[0], kd, 0); wg_qk_rs128h(s, qa[1], kd + 2, 1); }
      wcommit();
    };
    auto blk = [&](uint32_t (&s16)[BN / 4], uint32_t (&nxt)[BN / 4], int i) {
      const int nslot = slot + 1 == ST ? 0 : slot + 1;
      const uint32_t nphase = slot + 1 == ST ? phase ^ 1u : phase;
      const bool nx = i + 1 < jeL, first = done == 0;
      if (nx) {
        bar_wait(fbar + 8 * nslot, nphase);
        qk16(nxt, nslot);
      }
      // QK(i) is the oldest pending group; younger ones: P V(i - 1) (unless first), QK(i + 1) (if nx). LN_PIPE 2: wait
      // for P V(i - 1) here too (only QK(i + 1) stays in flight during the softmax)
      if (LN_PIPE == 2) { if (nx) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); else wwait0(); }
      else if (!first && nx) asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
      else if (!first || nx) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else wwait0();
#pragma unroll
      for (int x = 0; x < BN / 4; ++x) hfence(s16[x]);
      const int k0 = kstart + i * BN;
      if (k0 + BN - 1 > posTmin || k0 <= lbT) {
        if (k0 + BN - 1 > posA) {
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            s16[2 * j] = key > posA ? 0xFC00FC00u : key == posA ? __byte_perm(s16[2 * j], 0xFC00FC00u, 0x7610) : s16[2 * j];
            s16[2 * j + 1] = key > posB ? 0xFC00FC00u : key == posB ? __byte_perm(s16[2 * j + 1], 0xFC00FC00u, 0x7610) : s16[2 * j + 1];
          }
        }
        if (k0 <= lbB) {
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            s16[2 * j] = key + 1 <= lbA ? 0xFC00FC00u : key == lbA ? __byte_perm(s16[2 * j], 0xFC00FC00u, 0x3254) : s16[2 * j];
            s16[2 * j + 1] = key + 1 <= lbB ? 0xFC00FC00u : key == lbB ? __byte_perm(s16[2 * j + 1], 0xFC00FC00u, 0x3254) : s16[2 * j + 1];
          }
        }
      }
      float fA_ = 1.f, fB_ = 1.f;  // this block's O factors, applied after P V(i - 1) has retired
      {
        uint32_t tA[NJ], tB[NJ];
  #pragma unroll
        for (int j = 0; j < NJ; ++j) { tA[j] = s16[2 * j]; tB[j] = s16[2 * j + 1]; }
  #define LN_TREE(W)                                                                     \
        if (NJ > W) {                                                                  \
          _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
            tA[j] = hmax2(tA[j], tA[j + W]); tB[j] = hmax2(tB[j], tB[j + W]);          \
          }                                                                            \
        }
        LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
  #undef LN_TREE
        uint32_t ab = hmax2(__byte_perm(tA[0], tB[0], 0x5410), __byte_perm(tA[0], tB[0], 0x7632));
        ab = hmax2(ab, __shfl_xor_sync(0xffffffffu, ab, 1));
        ab = hmax2(ab, __shfl_xor_sync(0xffffffffu, ab, 2));
        const float xA = h2f(ab, 0), xB = h2f(ab, 1);
        if (xA > thA) {
          const float mn = LN_S16 >= 2 ? ceilf(xA * c * 32.f) * 0.03125f : xA * c;
          fA_ = ex2(mA - mn); mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
        }
        if (xB > thB) {
          const float mn = LN_S16 >= 2 ? ceilf(xB * c * 32.f) * 0.03125f : xB * c;
          fB_ = ex2(mB - mn); mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
        }
      }
      if (!first && LN_PIPE == 1) {  // P V(i - 1) retired (QK(i + 1) may still run)
        if (nx) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        else wwait0();
      }
#pragma unroll
      for (int x = 0; x < 36; ++x) ffence(o[x]);
      if (LFL) { lA += o[32]; lB += o[34]; o[32] = 0.f; o[34] = 0.f; lA *= fA_; lB *= fB_; }
      else { o[32] *= fA_; o[34] *= fB_; }
  #pragma unroll
      for (int j = 0; j < 8; ++j) { o[4 * j] *= fA_; o[4 * j + 1] *= fA_; o[4 * j + 2] *= fB_; o[4 * j + 3] *= fB_; }
      if (!first) {
        __syncwarp();
        if (lane0) bar_arrive(ebar + 8 * pslot);
      }
      {
#if LN_S16 >= 2
        const uint32_t eA2 = f2h2(fminf(eoA, 60000.f)), eB2 = f2h2(fminf(eoB, 60000.f));
#endif
  #pragma unroll
        for (int q = 0; q < NK; ++q) {  // one P V k32 step at a time: 8 s16 registers -> pa[q] (few temporaries live)
          uint32_t b16[8];
  #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int j = 4 * q + (u >> 1), r = u & 1;
            const uint32_t s = s16[2 * j + r];
            const float eo = r ? eoB : eoA;
#if LN_S16 >= 3
#if LN_S16 == 3
            // x = s 2^-j - m + 8: one fma.f16x2 (2^-j exact, 8 - m exact on the 2^-5 grid)
            const uint32_t xh = hfma2(s, ci2, r ? eB2 : eA2);
#else
            // stock Q rounding (no fold): x = RN(RN(s c_hi + RN(s c_lo)) + e), c_lo > 0 (masked -inf stays -inf)
            const uint32_t xh = hadd2(hfma2(s, ch2, hmul2(s, cl2)), r ? eB2 : eA2);
#endif
            b16[u] = 2 * j + r < LN_EPOLY ? c3h(xh) : 2 * j + r < LN_EPOLY + LN_ECOMP ? e4m3x2_h(hmul2(hex2(xh), 0x3C013C01u)) : mufu_h(xh);
            (void)eo;
#else
            if (LN_S16 == 1 || j < LN_POLY) {
              const float x0 = fmaf(h2f(s, 0), c, eo), x1 = fmaf(h2f(s, 1), c, eo);
              b16[u] = j < LN_POLY ? e4m3x2_f(ex2_p2(x0), ex2_p2(x1)) : e4m3x2_f(ex2(x0), ex2(x1));
            } else {
#if LN_S16 == 2
              b16[u] = e4m3x2_h(hex2(hfma2(s, ch2, hfma2(s, cl2, r ? eB2 : eA2))));
#endif
            }
#endif
          }
          pa[q][0] = b16[0] | (b16[2] << 16);
          pa[q][1] = b16[1] | (b16[3] << 16);
          pa[q][2] = b16[4] | (b16[6] << 16);
          pa[q][3] = b16[5] | (b16[7] << 16);
        }
      }
      const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
      wfence();
#pragma unroll
      for (int q = 0; q < NK; ++q) wg_pv(o, pa[q], vd + 2 * q);
      wcommit();
      pslot = slot;
      slot = nslot;
      phase = nphase;
      ++done;
    };
    if (js < jeL) {
      bar_wait(fbar + 8 * slot, phase);
      qk16(sx, slot);
    }
    for (int i = js; i < jeL; i += 2) {
      blk(sx, sy, i);
      if (i + 1 < jeL) blk(sy, sx, i + 1);
    }
    } else
#endif
    for (int i = js; i < jeL; ++i, ++done) {
      LN_PRODUCE_FAST(gcons);
      bar_wait(fbar + 8 * slot, phase);
      if (LN_NOPROD) ++gcons;
      // the next block's ring slot / phase computed here, not after the P V issue (H200: -0.3 .. -1.1%)
      const int nslot = slot + 1 == ST ? 0 : slot + 1;
      const uint32_t nphase = slot + 1 == ST ? phase ^ 1u : phase;
      const uint64_t kd = kd0 + (uint64_t)(slot * (KB >> 4));
      wfence();
      uint32_t s16[BN / 4];  // S16: S as f16x2: s16[2 j] = row A, keys 8 j + 2 t, + 1; s16[2 j + 1] = row B
      if constexpr (S16 != 0) {
        if (LN_QSS) { wg_qk_ss128h(s16, qd, kd, 0); wg_qk_ss128h(s16, qd + 2, kd + 2, 1); }
        else { wg_qk_rs128h(s16, qa[0], kd, 0); wg_qk_rs128h(s16, qa[1], kd + 2, 1); }
        wcommit();
        wwait0();  // S_i ready; P V_{i-1} retired
#pragma unroll
        for (int x = 0; x < BN / 4; ++x) hfence(s16[x]);
      } else {
        if (LN_QSS) { wg_qk_ss128(sc, qd, kd, 0); wg_qk_ss128(sc, qd + 2, kd + 2, 1); }
        else { wg_qk_rs128(sc, qa[0], kd, 0); wg_qk_rs128(sc, qa[1], kd + 2, 1); }
        wcommit();
        wwait0();  // S_i ready; P V_{i-1} retired
#pragma unroll
        for (int x = 0; x < BN / 2; ++x) ffence(sc[x]);
      }
#pragma unroll
      for (int x = 0; x < 36; ++x) ffence(o[x]);
      // the previous block's row sums (ones columns) leave the tensor core: its FP8 accumulation truncates small
      // terms against a large accumulator, which biases a long row's l low (all its terms are positive)
      if (LFL) { lA += o[32]; lB += o[34]; o[32] = 0.f; o[34] = 0.f; }
      if (done > 0) {
        __syncwarp();
        if (lane0) bar_arrive(ebar + 8 * pslot);
      }
      const int k0 = kstart + i * BN;
      // one tile-uniform test (some row of the tile may need a mask) skips the per-thread mask code with a single
      // uniform branch in every block that needs none: all but a tile's first full block (end-aligned geometry)
      if (k0 + BN - 1 > posTmin || k0 <= lbT) {
       if constexpr (S16 != 0) {
        // a pair (keys 8 j + 2 t, + 1) is masked whole, or only its high half (causal: key == pos) / low half (window:
        // key == pos - W), or not at all: one select / PRMT per pair
        if (k0 + BN - 1 > posA) {  // causal mask (also keys past seqlen)
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            s16[2 * j] = key > posA ? 0xFC00FC00u : key == posA ? __byte_perm(s16[2 * j], 0xFC00FC00u, 0x7610) : s16[2 * j];
            s16[2 * j + 1] = key > posB ? 0xFC00FC00u : key == posB ? __byte_perm(s16[2 * j + 1], 0xFC00FC00u, 0x7610) : s16[2 * j + 1];
          }
        }
        if (k0 <= lbB) {  // window: keys <= pos - W are not visible
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            s16[2 * j] = key + 1 <= lbA ? 0xFC00FC00u : key == lbA ? __byte_perm(s16[2 * j], 0xFC00FC00u, 0x3254) : s16[2 * j];
            s16[2 * j + 1] = key + 1 <= lbB ? 0xFC00FC00u : key == lbB ? __byte_perm(s16[2 * j + 1], 0xFC00FC00u, 0x3254) : s16[2 * j + 1];
          }
        }
       } else {
        if (k0 + BN - 1 > posA) {  // causal mask (also keys past seqlen)
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            if (key > posA) sc[4 * j] = -INFINITY;
            if (key + 1 > posA) sc[4 * j + 1] = -INFINITY;
            if (key > posB) sc[4 * j + 2] = -INFINITY;
            if (key + 1 > posB) sc[4 * j + 3] = -INFINITY;
          }
        }
        if (k0 <= lbB) {  // window: keys <= pos - W are not visible
          if (k0 + 63 >= lbT) {  // (tile-uniform) masked keys within the block's first 64: groups 0..7
    #pragma unroll
            for (int j = 0; j < NJ / 2; ++j) {
              const int key = k0 + 8 * j + 2 * t;
              if (key <= lbA) sc[4 * j] = -INFINITY;
              if (key + 1 <= lbA) sc[4 * j + 1] = -INFINITY;
              if (key <= lbB) sc[4 * j + 2] = -INFINITY;
              if (key + 1 <= lbB) sc[4 * j + 3] = -INFINITY;
            }
          } else
    #pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int key = k0 + 8 * j + 2 * t;
            if (key <= lbA) sc[4 * j] = -INFINITY;
            if (key + 1 <= lbA) sc[4 * j + 1] = -INFINITY;
            if (key <= lbB) sc[4 * j + 2] = -INFINITY;
            if (key + 1 <= lbB) sc[4 * j + 3] = -INFINITY;
          }
        }
       }
      }
      float fA_ = 1.f, fB_ = 1.f;  // RSD: this block's O factors (1 unless the row's maximum grew)
      // exact row maxima (trees + 2 shuffles); a max above the reference (+ LN_SLACK): new reference, O rescaled
      auto exact_max = [&]() {
        float tA[NJ], tB[NJ];
  #pragma unroll
        for (int j = 0; j < NJ; ++j) { tA[j] = fmaxf(sc[4 * j], sc[4 * j + 1]); tB[j] = fmaxf(sc[4 * j + 2], sc[4 * j + 3]); }
  #define LN_TREE(W)                                                                     \
        if (NJ > W) {                                                                  \
          _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
            tA[j] = fmaxf(tA[j], tA[j + W]); tB[j] = fmaxf(tB[j], tB[j + W]);          \
          }                                                                            \
        }
        LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
  #undef LN_TREE
        float xA = tA[0], xB = tB[0];
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        if (xA > thA) {
          const float mn = xA * c, f = ex2(mA - mn);
          mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
          if (RSD) fA_ = f;
          if (!RSD) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[4 * j] *= f; o[4 * j + 1] *= f; }
            o[32] *= f;
            if (LFL) lA *= f;
          }
        }
        if (xB > thB) {
          const float mn = xB * c, f = ex2(mB - mn);
          mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
          if (RSD) fB_ = f;
          if (!RSD) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[4 * j + 2] *= f; o[4 * j + 3] *= f; }
            o[34] *= f;
            if (LFL) lB *= f;
          }
        }
      };
      // P = 2^(s c - m + LN_POFF) from the (unchanged) scores, packed to E4M3 A fragments; the first LN_POLY n8
      // blocks on the FMA pipe
      auto make_p = [&]() {
  #pragma unroll
        for (int q = 0; q < NK; ++q) {
          float e[16];
  #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int j = 4 * q + u;
  #pragma unroll
            for (int v = 0; v < 4; ++v) {
              const float x = fmaf(sc[4 * j + v], c, v < 2 ? eoA : eoB);
              e[4 * u + v] = j < LN_POLY ? ex2_p2(x) : ex2(x);
            }
          }
          pa[q][0] = pack_e4m3(e[0], e[1], e[4], e[5]);
          pa[q][1] = pack_e4m3(e[2], e[3], e[6], e[7]);
          pa[q][2] = pack_e4m3(e[8], e[9], e[12], e[13]);
          pa[q][3] = pack_e4m3(e[10], e[11], e[14], e[15]);
        }
      };
      // S16: row maxima on the f16x2 S (exact): trees on max.f16x2, the (lo, hi) halves of A and B merged into one (A, B)
      // pair, the two cross-thread steps on the pair; then the same reference update as the f32 kernel
      auto exact_max16 = [&]() {
        uint32_t tA[NJ], tB[NJ];
  #pragma unroll
        for (int j = 0; j < NJ; ++j) { tA[j] = s16[2 * j]; tB[j] = s16[2 * j + 1]; }
  #define LN_TREE(W)                                                                     \
        if (NJ > W) {                                                                  \
          _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
            tA[j] = hmax2(tA[j], tA[j + W]); tB[j] = hmax2(tB[j], tB[j + W]);          \
          }                                                                            \
        }
        LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
  #undef LN_TREE
        uint32_t ab = hmax2(__byte_perm(tA[0], tB[0], 0x5410), __byte_perm(tA[0], tB[0], 0x7632));
        ab = hmax2(ab, __shfl_xor_sync(0xffffffffu, ab, 1));
        ab = hmax2(ab, __shfl_xor_sync(0xffffffffu, ab, 2));
        const float xA = h2f(ab, 0), xB = h2f(ab, 1);
        if (xA > thA) {
          const float mn = LN_S16 >= 2 ? ceilf(xA * c * 32.f) * 0.03125f : xA * c, f = ex2(mA - mn);
          mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
          if (RSD) fA_ = f;
          if (!RSD) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[4 * j] *= f; o[4 * j + 1] *= f; }
            o[32] *= f;
            if (LFL) lA *= f;
          }
        }
        if (xB > thB) {
          const float mn = LN_S16 >= 2 ? ceilf(xB * c * 32.f) * 0.03125f : xB * c, f = ex2(mB - mn);
          mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
          if (RSD) fB_ = f;
          if (!RSD) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[4 * j + 2] *= f; o[4 * j + 3] *= f; }
            o[34] *= f;
            if (LFL) lB *= f;
          }
        }
      };
      // P from the f16 S: LN_S16 1: s c - m + 8 in fp32 (as the f32 kernel, after a convert); 2: in fma.f16x2 with c
      // = hi + lo and 8 - m exact in f16, P = ex2.approx.f16x2, cvt.e4m3x2.f16x2. The first LN_POLY n8 blocks: fp32 on
      // the FMA pipe in both
      auto make_p16 = [&]() {
#if LN_S16 >= 2
        const uint32_t eA2 = f2h2(fminf(eoA, 60000.f)), eB2 = f2h2(fminf(eoB, 60000.f));
#endif
  #pragma unroll
        for (int q = 0; q < NK; ++q) {  // one P V k32 step at a time: 8 s16 registers -> pa[q] (few temporaries live)
          uint32_t b16[8];
  #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int j = 4 * q + (u >> 1), r = u & 1;
            const uint32_t s = s16[2 * j + r];
            const float eo = r ? eoB : eoA;
#if LN_S16 >= 3
#if LN_S16 == 3
            // x = s 2^-j - m + 8: one fma.f16x2 (2^-j exact, 8 - m exact on the 2^-5 grid)
            const uint32_t xh = hfma2(s, ci2, r ? eB2 : eA2);
#else
            // stock Q rounding (no fold): x = RN(RN(s c_hi + RN(s c_lo)) + e), c_lo > 0 (masked -inf stays -inf)
            const uint32_t xh = hadd2(hfma2(s, ch2, hmul2(s, cl2)), r ? eB2 : eA2);
#endif
            b16[u] = 2 * j + r < LN_EPOLY ? c3h(xh) : 2 * j + r < LN_EPOLY + LN_ECOMP ? e4m3x2_h(hmul2(hex2(xh), 0x3C013C01u)) : mufu_h(xh);
            (void)eo;
#else
            if (LN_S16 == 1 || j < LN_POLY) {
              const float x0 = fmaf(h2f(s, 0), c, eo), x1 = fmaf(h2f(s, 1), c, eo);
              b16[u] = j < LN_POLY ? e4m3x2_f(ex2_p2(x0), ex2_p2(x1)) : e4m3x2_f(ex2(x0), ex2(x1));
            } else {
#if LN_S16 == 2
              b16[u] = e4m3x2_h(hex2(hfma2(s, ch2, hfma2(s, cl2, r ? eB2 : eA2))));
#endif
            }
#endif
          }
          pa[q][0] = b16[0] | (b16[2] << 16);
          pa[q][1] = b16[1] | (b16[3] << 16);
          pa[q][2] = b16[4] | (b16[6] << 16);
          pa[q][3] = b16[5] | (b16[7] << 16);
        }
      };
      if constexpr (S16 != 0) {
        exact_max16();
        if (XTOK) xtok_sync(wg);    // the exponential section: the token from WG wg - 1
        make_p16();
        if (XTOK) xtok_arrive(wg);  // to WG wg + 1
      }
      else { exact_max(); make_p(); }
      if (RSD) {  // O (and its row sums) rescaled after the exponentials, branch-free (x 1.0 is exact)
  #pragma unroll
        for (int j = 0; j < 8; ++j) { o[4 * j] *= fA_; o[4 * j + 1] *= fA_; o[4 * j + 2] *= fB_; o[4 * j + 3] *= fB_; }
        o[32] *= fA_; o[34] *= fB_;
      }
      const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
      wfence();
#pragma unroll
      for (int q = 0; q < NK; ++q) wg_pv(o, pa[q], vd + 2 * q);
      wcommit();
      pslot = slot;
      slot = nslot;
      phase = nphase;
    }
    const int nhb = half && !quarter && !idle ? 1 : 0, nqb = half && quarter && !idle ? 1 : 0;
    for (int xb = 0; xb < nqb; ++xb) {  // the quarter block (keys khalf .. khalf + 31): S as m64n32, P V as 1 k32 step
      LN_PRODUCE_FAST(gcons);
      bar_wait(fbar + 8 * slot, phase);
      if (LN_NOPROD) ++gcons;
      const uint64_t kd = kd0 + (uint64_t)(slot * (KB >> 4));
      float sq[BNQ / 2];
      wfence();
      if (LN_QSS) { wg_qk_ss32(sq, qd, kd, 0); wg_qk_ss32(sq, qd + 2, kd + 2, 1); }
      else { wg_qk_rs32(sq, qa[0], kd, 0); wg_qk_rs32(sq, qa[1], kd + 2, 1); }
      wcommit();
      wwait0();
#pragma unroll
      for (int x = 0; x < BNQ / 2; ++x) ffence(sq[x]);
#pragma unroll
      for (int x = 0; x < 36; ++x) ffence(o[x]);
      if (LFL) { lA += o[32]; lB += o[34]; o[32] = 0.f; o[34] = 0.f; }
      if (done > 0) {
        __syncwarp();
        if (lane0) bar_arrive(ebar + 8 * pslot);
      }
      const int k0 = khalf;
      if (k0 + BNQ - 1 > posA) {  // causal mask (also keys past seqlen)
  #pragma unroll
        for (int j = 0; j < NJQ; ++j) {
          const int key = k0 + 8 * j + 2 * t;
          if (key > posA) sq[4 * j] = -INFINITY;
          if (key + 1 > posA) sq[4 * j + 1] = -INFINITY;
          if (key > posB) sq[4 * j + 2] = -INFINITY;
          if (key + 1 > posB) sq[4 * j + 3] = -INFINITY;
        }
      }
      if (k0 <= lbB) {  // window: keys <= pos - W are not visible
  #pragma unroll
        for (int j = 0; j < NJQ; ++j) {
          const int key = k0 + 8 * j + 2 * t;
          if (key <= lbA) sq[4 * j] = -INFINITY;
          if (key + 1 <= lbA) sq[4 * j + 1] = -INFINITY;
          if (key <= lbB) sq[4 * j + 2] = -INFINITY;
          if (key + 1 <= lbB) sq[4 * j + 3] = -INFINITY;
        }
      }
      // exact row maxima (trees + 2 shuffles); a max above the reference (+ LN_SLACK): new reference, O rescaled
      auto exact_max = [&]() {
        float tA[NJQ], tB[NJQ];
  #pragma unroll
        for (int j = 0; j < NJQ; ++j) { tA[j] = fmaxf(sq[4 * j], sq[4 * j + 1]); tB[j] = fmaxf(sq[4 * j + 2], sq[4 * j + 3]); }
  #define LN_TREE(W)                                                                     \
        if (NJQ > W) {                                                                  \
          _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
            tA[j] = fmaxf(tA[j], tA[j + W]); tB[j] = fmaxf(tB[j], tB[j + W]);          \
          }                                                                            \
        }
        LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
  #undef LN_TREE
        float xA = tA[0], xB = tB[0];
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        if (xA > thA) {
          const float mn = xA * c, f = ex2(mA - mn);
          mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
#pragma unroll
          for (int j = 0; j < 8; ++j) { o[4 * j] *= f; o[4 * j + 1] *= f; }
          o[32] *= f;
          if (LFL) lA *= f;
        }
        if (xB > thB) {
          const float mn = xB * c, f = ex2(mB - mn);
          mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
#pragma unroll
          for (int j = 0; j < 8; ++j) { o[4 * j + 2] *= f; o[4 * j + 3] *= f; }
          o[34] *= f;
          if (LFL) lB *= f;
        }
      };
      // P = 2^(s c - m + LN_POFF) from the (unchanged) scores, packed to E4M3 A fragments; the first LN_POLY n8
      // blocks on the FMA pipe
      auto make_p = [&]() {
  #pragma unroll
        for (int q = 0; q < NKQ; ++q) {
          float e[16];
  #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int j = 4 * q + u;
  #pragma unroll
            for (int v = 0; v < 4; ++v) {
              const float x = fmaf(sq[4 * j + v], c, v < 2 ? eoA : eoB);
              e[4 * u + v] = j < LN_POLY ? ex2_p2(x) : ex2(x);
            }
          }
          pa[q][0] = pack_e4m3(e[0], e[1], e[4], e[5]);
          pa[q][1] = pack_e4m3(e[2], e[3], e[6], e[7]);
          pa[q][2] = pack_e4m3(e[8], e[9], e[12], e[13]);
          pa[q][3] = pack_e4m3(e[10], e[11], e[14], e[15]);
        }
      };
      exact_max();
      make_p();
      const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
      wfence();
#pragma unroll
      for (int q = 0; q < NKQ; ++q) wg_pv(o, pa[q], vd + 2 * q);
      wcommit();
      pslot = slot;
      if (++slot == ST) { slot = 0; phase ^= 1; }
      ++done;
    }
    for (int xb = 0; xb < nhb; ++xb) {  // the half block (keys khalf .. khalf + 63): S as m64n64, P V as 2 k32 steps
      LN_PRODUCE_FAST(gcons);
      bar_wait(fbar + 8 * slot, phase);
      if (LN_NOPROD) ++gcons;
      const uint64_t kd = kd0 + (uint64_t)(slot * (KB >> 4));
      float sh[BNH / 2];
      wfence();
      if (LN_QSS) { wg_qk_ss64(sh, qd, kd, 0); wg_qk_ss64(sh, qd + 2, kd + 2, 1); }
      else { wg_qk_rs64(sh, qa[0], kd, 0); wg_qk_rs64(sh, qa[1], kd + 2, 1); }
      wcommit();
      wwait0();
#pragma unroll
      for (int x = 0; x < BNH / 2; ++x) ffence(sh[x]);
#pragma unroll
      for (int x = 0; x < 36; ++x) ffence(o[x]);
      if (LFL) { lA += o[32]; lB += o[34]; o[32] = 0.f; o[34] = 0.f; }
      if (done > 0) {
        __syncwarp();
        if (lane0) bar_arrive(ebar + 8 * pslot);
      }
      const int k0 = khalf;
      if (k0 + BNH - 1 > posA) {  // causal mask (also keys past seqlen)
  #pragma unroll
        for (int j = 0; j < NJH; ++j) {
          const int key = k0 + 8 * j + 2 * t;
          if (key > posA) sh[4 * j] = -INFINITY;
          if (key + 1 > posA) sh[4 * j + 1] = -INFINITY;
          if (key > posB) sh[4 * j + 2] = -INFINITY;
          if (key + 1 > posB) sh[4 * j + 3] = -INFINITY;
        }
      }
      if (k0 <= lbB) {  // window: keys <= pos - W are not visible
  #pragma unroll
        for (int j = 0; j < NJH; ++j) {
          const int key = k0 + 8 * j + 2 * t;
          if (key <= lbA) sh[4 * j] = -INFINITY;
          if (key + 1 <= lbA) sh[4 * j + 1] = -INFINITY;
          if (key <= lbB) sh[4 * j + 2] = -INFINITY;
          if (key + 1 <= lbB) sh[4 * j + 3] = -INFINITY;
        }
      }
      // exact row maxima (trees + 2 shuffles); a max above the reference (+ LN_SLACK): new reference, O rescaled
      auto exact_max = [&]() {
        float tA[NJH], tB[NJH];
  #pragma unroll
        for (int j = 0; j < NJH; ++j) { tA[j] = fmaxf(sh[4 * j], sh[4 * j + 1]); tB[j] = fmaxf(sh[4 * j + 2], sh[4 * j + 3]); }
  #define LN_TREE(W)                                                                     \
        if (NJH > W) {                                                                  \
          _Pragma("unroll") for (int j = 0; j < W; ++j) {                              \
            tA[j] = fmaxf(tA[j], tA[j + W]); tB[j] = fmaxf(tB[j], tB[j + W]);          \
          }                                                                            \
        }
        LN_TREE(8) LN_TREE(4) LN_TREE(2) LN_TREE(1)
  #undef LN_TREE
        float xA = tA[0], xB = tB[0];
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        if (xA > thA) {
          const float mn = xA * c, f = ex2(mA - mn);
          mA = mn; thA = xA + slack_raw; eoA = (float)LN_POFF - mn;
#pragma unroll
          for (int j = 0; j < 8; ++j) { o[4 * j] *= f; o[4 * j + 1] *= f; }
          o[32] *= f;
          if (LFL) lA *= f;
        }
        if (xB > thB) {
          const float mn = xB * c, f = ex2(mB - mn);
          mB = mn; thB = xB + slack_raw; eoB = (float)LN_POFF - mn;
#pragma unroll
          for (int j = 0; j < 8; ++j) { o[4 * j + 2] *= f; o[4 * j + 3] *= f; }
          o[34] *= f;
          if (LFL) lB *= f;
        }
      };
      // P = 2^(s c - m + LN_POFF) from the (unchanged) scores, packed to E4M3 A fragments; the first LN_POLY n8
      // blocks on the FMA pipe
      auto make_p = [&]() {
  #pragma unroll
        for (int q = 0; q < NKH; ++q) {
          float e[16];
  #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int j = 4 * q + u;
  #pragma unroll
            for (int v = 0; v < 4; ++v) {
              const float x = fmaf(sh[4 * j + v], c, v < 2 ? eoA : eoB);
              e[4 * u + v] = j < LN_POLY ? ex2_p2(x) : ex2(x);
            }
          }
          pa[q][0] = pack_e4m3(e[0], e[1], e[4], e[5]);
          pa[q][1] = pack_e4m3(e[2], e[3], e[6], e[7]);
          pa[q][2] = pack_e4m3(e[8], e[9], e[12], e[13]);
          pa[q][3] = pack_e4m3(e[10], e[11], e[14], e[15]);
        }
      };
      exact_max();
      make_p();
      const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
      wfence();
#pragma unroll
      for (int q = 0; q < NKH; ++q) wg_pv(o, pa[q], vd + 2 * q);
      wcommit();
      pslot = slot;
      if (++slot == ST) { slot = 0; phase ^= 1; }
      ++done;
    }
    wwait0();
#pragma unroll
    for (int x = 0; x < 36; ++x) ffence(o[x]);
    if (LFL) { o[32] += lA; o[34] += lB; }
    if (done > 0) {
      __syncwarp();
      if (lane0) bar_arrive(ebar + 8 * pslot);  // the piece's last stage
    }
    bar_wait(gfb + 8 * par, ((f - fA) >> 1) & 1);  // the gate tile (before any path releases the Q / gate tiles)
    if (!first) {  // a later part of a split tile (this CTA's first piece): partial to slot cta, then its flag
      if (CLP) {  // CLP: the compact partial into the merging cluster peer's shared memory (st.async, its pbar)
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // (the peer's pbar is initialised)
        const float cA = o[32] > 0.f ? 1.f / o[32] : 0.f, cB = o[34] > 0.f ? 1.f / o[34] : 0.f;
        uint32_t wv[20];  // words 0 .. 15: O / l of rows A, B (fp16 pairs), 16, 17: l, 18, 19: m (the global path's)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          __half2 hA = __floats2half2_rn(o[4 * j] * cA, o[4 * j + 1] * cA), hB = __floats2half2_rn(o[4 * j + 2] * cB, o[4 * j + 3] * cB);
          wv[2 * j] = *reinterpret_cast<uint32_t*>(&hA);
          wv[2 * j + 1] = *reinterpret_cast<uint32_t*>(&hB);
        }
        wv[16] = __float_as_uint(o[32]); wv[17] = __float_as_uint(o[34]); wv[18] = __float_as_uint(mA); wv[19] = __float_as_uint(mB);
        const uint32_t pr = (uint32_t)(cta & 1) ^ 1u;  // the peer's cluster rank (the merger is the pair's even CTA)
        const uint32_t ra = clp_mapa(prt_s + 16 * ct, pr), rb = clp_mapa(pbar, pr);
#pragma unroll
        for (int i = 0; i < 5; ++i) clp_st4(ra + i * (LW * 128 * 16), wv[4 * i], wv[4 * i + 1], wv[4 * i + 2], wv[4 * i + 3], rb);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // (Q reads) before the Q / gate release
        __syncwarp();
        if (lane0) bar_arrive(qge + 8 * par);
        continue;
      }
      // compact partial (20 words per thread): O / l of rows A, B as fp16 pairs (O / l is bounded by FP8 V's range),
      // then l and m of both rows in fp32
      float* pp = p.part + (size_t)cta * PART_F * (LW * 128) + ct;
      const float iA = o[32] > 0.f ? 1.f / o[32] : 0.f, iB = o[34] > 0.f ? 1.f / o[34] : 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half2 hA = __floats2half2_rn(o[4 * j] * iA, o[4 * j + 1] * iA), hB = __floats2half2_rn(o[4 * j + 2] * iB, o[4 * j + 3] * iB);
        __stcg(reinterpret_cast<unsigned*>(pp) + (2 * j) * (LW * 128), *reinterpret_cast<unsigned*>(&hA));
        __stcg(reinterpret_cast<unsigned*>(pp) + (2 * j + 1) * (LW * 128), *reinterpret_cast<unsigned*>(&hB));
      }
      __stcg(pp + 16 * (LW * 128), o[32]);
      __stcg(pp + 17 * (LW * 128), o[34]);
      __stcg(pp + 18 * (LW * 128), mA);
      __stcg(pp + 19 * (LW * 128), mB);
      __syncwarp();  // this warp's stores, then its count (fence + relaxed add); the merger waits for LW x 4
      if (lane0) {
        __threadfence();
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.flag + cta) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // our Q reads before the producer's next bulk writes
      __syncwarp();
      if (lane0) bar_arrive(qge + 8 * par);  // Q / gate tiles free
      continue;
    }
    if (!last) {  // the first part of a split tile (this CTA's last piece): merge the following CTAs' partials
      if (CLP) {  // CLP: the peer's partial is in our shared memory once pbar completes (no flags to acquire / reset)
        bar_wait(pbar, 0);
        uint32_t wv[20];
#pragma unroll
        for (int i = 0; i < 5; ++i)
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wv[4 * i]), "=r"(wv[4 * i + 1]), "=r"(wv[4 * i + 2]), "=r"(wv[4 * i + 3])
                       : "r"(prt_s + 16 * (ct + i * LW * 128)) : "memory");
        const float lA2 = __uint_as_float(wv[16]), lB2 = __uint_as_float(wv[17]);
        const float mA2 = __uint_as_float(wv[18]), mB2 = __uint_as_float(wv[19]);
        const float MA = fmaxf(mA, mA2), MB = fmaxf(mB, mB2);
        const float sA = ex2(mA - MA), sA2 = ex2(mA2 - MA) * lA2, sB = ex2(mB - MB), sB2 = ex2(mB2 - MB) * lB2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const unsigned wA = wv[2 * j], wB = wv[2 * j + 1];
          const float2 uA = __half22float2(*reinterpret_cast<const __half2*>(&wA)), uB = __half22float2(*reinterpret_cast<const __half2*>(&wB));
          o[4 * j] = o[4 * j] * sA + uA.x * sA2;
          o[4 * j + 1] = o[4 * j + 1] * sA + uA.y * sA2;
          o[4 * j + 2] = o[4 * j + 2] * sB + uB.x * sB2;
          o[4 * j + 3] = o[4 * j + 3] * sB + uB.y * sB2;
        }
        o[32] = o[32] * sA + sA2;
        o[34] = o[34] * sB + sB2;
        mA = MA; mB = MB;
      } else {
      if (lane0)  // each warp acquires the writers' counts itself (no consumer-wide barrier)
        for (int k = 1; k <= nm; ++k) {
          unsigned v;
          do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.flag + cta + k) : "memory");
          } while (v < LW * 4u);
        }
      __syncwarp();
      for (int k = 1; k <= nm; ++k) {  // O = O 2^(m - M) + (O2 / l2) l2 2^(m2 - M), l likewise
        const float* pp = p.part + (size_t)(cta + k) * PART_F * (LW * 128) + ct;
        const float lA2 = __ldcg(pp + 16 * (LW * 128)), lB2 = __ldcg(pp + 17 * (LW * 128));
        const float mA2 = __ldcg(pp + 18 * (LW * 128)), mB2 = __ldcg(pp + 19 * (LW * 128));
        const float MA = fmaxf(mA, mA2), MB = fmaxf(mB, mB2);
        const float sA = ex2(mA - MA), sA2 = ex2(mA2 - MA) * lA2, sB = ex2(mB - MB), sB2 = ex2(mB2 - MB) * lB2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const unsigned wA = __ldcg(reinterpret_cast<const unsigned*>(pp) + (2 * j) * (LW * 128));
          const unsigned wB = __ldcg(reinterpret_cast<const unsigned*>(pp) + (2 * j + 1) * (LW * 128));
          const float2 uA = __half22float2(*reinterpret_cast<const __half2*>(&wA)), uB = __half22float2(*reinterpret_cast<const __half2*>(&wB));
          o[4 * j] = o[4 * j] * sA + uA.x * sA2;
          o[4 * j + 1] = o[4 * j + 1] * sA + uA.y * sA2;
          o[4 * j + 2] = o[4 * j + 2] * sB + uB.x * sB2;
          o[4 * j + 3] = o[4 * j + 3] * sB + uB.y * sB2;
        }
        o[32] = o[32] * sA + sA2;
        o[34] = o[34] * sB + sB2;
        mA = MA; mB = MB;
      }
      __syncwarp();  // this warp has read the partials: count; the last of the LW x 4 resets the flag (next replay)
      if (lane0)
        for (int k = 1; k <= nm; ++k)
          if (atomicAdd(p.flag + cta + k, 1u) == 2u * LW * 4u - 1u) p.flag[cta + k] = 0u;
      }  // (!CLP)
    }
    // epilogue: O / l (l = the ones columns), x v_scale, per-head RMSNorm over 64, x sigmoid(gate), bf16; the 1 / l and
    // the RMS factor are applied as one scale per row (RMS of O / l from the raw sums of squares)
    const float iA = vs / o[32], iB = vs / o[34];
    float qA = 0.f, qB = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qA += o[4 * j] * o[4 * j] + o[4 * j + 1] * o[4 * j + 1];
      qB += o[4 * j + 2] * o[4 * j + 2] + o[4 * j + 3] * o[4 * j + 3];
    }
    qA += __shfl_xor_sync(0xffffffffu, qA, 1);
    qA += __shfl_xor_sync(0xffffffffu, qA, 2);
    qB += __shfl_xor_sync(0xffffffffu, qB, 1);
    qB += __shfl_xor_sync(0xffffffffu, qB, 2);
    const float nrA = iA * rsqrtf(qA * (iA * iA) / 64.f + 1e-5f), nrB = iB * rsqrtf(qB * (iB * iB) / 64.f + 1e-5f);
    // the output overwrites the gate words in place (each thread its own: row r, head g, chunk j); this warpgroup's 8
    // rows go out with one TMA store (rows past the request's L are clipped), then the Q / gate tiles are released
    const uint32_t gq = g_s + par * GTB + g * 128 + 4 * t;
    uint32_t gv[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(gv[r][j]) : "r"(gq + (rA + r) * 1024 + ((j ^ g) << 4)));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float nr = r ? nrB : nrA;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv[r][j]));
        const float v0 = o[4 * j + 2 * r] * nr / (1.f + __expf(-gg.x));
        const float v1 = o[4 * j + 2 * r + 1] * nr / (1.f + __expf(-gg.y));
        __nv_bfloat162 ob = __floats2bfloat162_rn(v0, v1);
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(gq + (rA + r) * 1024 + ((j ^ g) << 4)), "r"(*reinterpret_cast<uint32_t*>(&ob)) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the generic writes (and Q reads) before the bulk ops
    asm volatile("bar.sync %0, 128;" ::"r"(3 + wg) : "memory");    // this warpgroup's 8 rows staged
    if ((ct & 127) == 0) {
      tma_st4(&to, g_s + par * GTB + 8 * wg * 1024, 0, 8 * h, t0 + 8 * wg, b);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    if (w == 0) relp = par;  // released (for the 4 warps) at the next piece's start, once the store has read the tile
  }
  if (XTOK && wg == 0) asm volatile("bar.sync 6, 256;" ::: "memory");  // (the token's last pass, WG LW - 1's arrive)
  if ((ct & 127) == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
}  // namespace ln

void pf_attn_swk(torch::Tensor q8, torch::Tensor khm, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor k_scale,
                 torch::Tensor v_scale, torch::Tensor gate, torch::Tensor out, torch::Tensor part, torch::Tensor flag,
                 int64_t B, int64_t H, int64_t L, int64_t Spad, double scale, int64_t window, int64_t ce,
                 std::vector<int64_t> plan) {
  cuuint64_t kd[2] = {64, (cuuint64_t)(B * H * Spad)}, ks[1] = {64};
  cuuint32_t kbx[2] = {64, (cuuint32_t)ln::BN};
  const CUtensorMap tk = ln_map(khm.data_ptr(), 2, kd, ks, kbx, CU_TENSOR_MAP_SWIZZLE_64B);
  cuuint64_t vd[2] = {(cuuint64_t)Spad, (cuuint64_t)(B * H * 64)}, vs[1] = {(cuuint64_t)Spad};
  cuuint32_t vbx[2] = {(cuuint32_t)ln::BN, 64};
  const CUtensorMap tv = ln_map(vt.data_ptr(), 2, vd, vs, vbx, CU_TENSOR_MAP_SWIZZLE_128B);
  const int64_t T = q8.size(0);
  TORCH_CHECK(q8.size(1) == 8 * H && q8.is_contiguous(), "attn_swk: q8 must be [T, 8H, 64] contiguous");
  cuuint64_t qd[3] = {64, (cuuint64_t)(8 * H), (cuuint64_t)T}, qs[2] = {64, (cuuint64_t)(8 * H * 64)};
  cuuint32_t qbx[3] = {64, 8, (cuuint32_t)ln::TOK};
  const CUtensorMap tq = ln_map(q8.data_ptr(), 3, qd, qs, qbx, CU_TENSOR_MAP_SWIZZLE_64B);
  TORCH_CHECK(gate.stride(1) == 1 && (gate.stride(0) * 2) % 16 == 0 && ((uintptr_t)gate.data_ptr() & 15) == 0, "attn_swk: gate layout");
  TORCH_CHECK(out.is_contiguous() && out.size(0) == B * L && out.size(1) == 8 * H * 64, "attn_swk: out must be [B L, 8H x 64]");
  CUtensorMap tg, to;
  {
    cuuint64_t gd[3] = {64, (cuuint64_t)(8 * H), (cuuint64_t)T}, gs[2] = {128, (cuuint64_t)(gate.stride(0) * 2)};
    cuuint32_t gbx[3] = {64, 8, (cuuint32_t)ln::TOK}, es[4] = {1, 1, 1, 1};
    CUresult r = pf::get_encode()(&tg, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, gate.data_ptr(), gd, gs, gbx, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "attn_swk: gate tensor map encode failed ", (int)r);
    cuuint64_t od[4] = {64, (cuuint64_t)(8 * H), (cuuint64_t)L, (cuuint64_t)B};
    cuuint64_t os[3] = {128, (cuuint64_t)(8 * H * 128), (cuuint64_t)(L * 8 * H * 128)};
    cuuint32_t obx[4] = {64, 8, 8, 1};
    r = pf::get_encode()(&to, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, out.data_ptr(), od, os, obx, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "attn_swk: output tensor map encode failed ", (int)r);
  }
  ln::SwkParams p;
  p.q = (const uint8_t*)q8.data_ptr();
  p.cache_seqlens = cache_seqlens.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.gate = (const __nv_bfloat16*)gate.data_ptr();
  p.ld_gate = (int)gate.stride(0);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.part = (float*)part.data_ptr();
  p.flag = (unsigned*)flag.data_ptr();
  p.dbg = nullptr;
  p.L = (int)L;
  p.Spad = (int)Spad;
  p.window = (int)window;
  p.nqb = (int)((L + ln::TOK - 1) / ln::TOK);
  p.B = (int)B;
  p.H = (int)H;
  p.ce = (int)ce;
  auto magic = [](int d, unsigned& m, int& sft) {  // floor(n / d) = (m ? umulhi(n, m) : n) >> sft, 0 <= n < 2^31
    sft = 0;
    while ((2 << sft) <= d) ++sft;  // sft = floor(log2 d)
    m = (d & (d - 1)) == 0 ? 0u : (unsigned)(((1ull << (32 + sft)) + d - 1) / d);  // powers of two: a shift
  };
  magic(p.nqb, p.nqb_m, p.nqb_s);
  magic((int)H, p.H_m, p.H_s);
  const bool dyn = plan.size() >= 5 && (plan[4] & 512) != 0;  // DYN plan: whole tiles from a longest-first queue
  const bool clp = plan.size() >= 5 && (plan[4] & ln::CLP_BIT) != 0;  // CLP plan: sliding merger / writer pairs, 2-CTA clusters
  p.dF = 0; p.bh_m = 0u; p.bh_s = 0;
  if (dyn) {
    TORCH_CHECK(window > 4096, "attn_swk: DYN plans are for full layers");
    TORCH_CHECK(flag.numel() >= ln::SW_QW + 2, "attn_swk: DYN needs flag words SW_QW, SW_QW + 1");
    p.dF = p.nqb * (int)(B * H);
    magic((int)(B * H), p.bh_m, p.bh_s);
    TORCH_CHECK((int)plan.size() / 5 <= p.dF, "attn_swk: DYN plan has more CTAs than tiles");
  }
  p.scale = (float)scale;
  const int grid = (int)plan.size() / 5;
  TORCH_CHECK(grid >= 1 && grid <= SW_MAXC && (int)plan.size() == 5 * grid, "attn_swk: bad plan");
  TORCH_CHECK(window > 0, "attn_swk: window must be > 0 (full layers pass 2^30)");
  TORCH_CHECK(part.numel() >= (int64_t)grid * ln::PART_F * ln::LW * 128 && flag.numel() >= grid, "attn_swk: scratch too small");
  for (int i = 0; i < grid; ++i)
    for (int k = 0; k < 5; ++k) p.pl[i][k] = (int)plan[5 * i + k];
  if (clp) {  // every CTA pair c, c + 1 (one cluster): merger [f, 0, f, i, 1], writer [f, i, f + 1, 0, 0], same cut kind
    TORCH_CHECK(window <= 4096 && !dyn && grid % 2 == 0, "attn_swk: CLP plans are sliding pair plans (even grid)");
    for (int c = 0; c < grid; c += 2) {
      const int* m = p.pl[c];
      const int* w = p.pl[c + 1];
      TORCH_CHECK((m[4] & ln::CLP_BIT) && (w[4] & ln::CLP_BIT) && m[0] == m[2] && m[1] == 0 && m[3] > 0 && (m[4] & 255) == 1 &&
                  w[0] == m[0] && w[1] == m[3] && w[2] == m[0] + 1 && w[3] == 0 && (w[4] & 255) == 0 &&
                  (m[4] & ln::TF_BIT) == (w[4] & ln::TF_BIT), "attn_swk: CLP plan rows ", c, ", ", c + 1, " are not a pair");
    }
  } else if (!dyn) {
    for (int c = 0; c < grid; ++c) TORCH_CHECK(p.pl[c][4] < 256, "attn_swk: nm bits 8 / 10 need a CLP plan");
  }
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(ln::attn_swk<true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SWK_SMEM);
    cudaFuncSetAttribute(ln::attn_swk<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SWK_SMEM);
    cudaFuncSetAttribute(ln::attn_swk<true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SWK_SMEM);
    cudaFuncSetAttribute(ln::attn_swk<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ln::SWK_SMEM + ln::CLP_PB);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(ln::SW_NTH);
  cfg.dynamicSmemBytes = ln::SWK_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (clp) {  // CLP: pair-aligned 2-CTA clusters (+ the merger's partial region)
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = 2; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
    cfg.numAttrs = 2;
    cfg.dynamicSmemBytes = ln::SWK_SMEM + ln::CLP_PB;
    cudaLaunchKernelEx(&cfg, ln::attn_swk<false, false, true>, tk, tv, tq, tg, to, p);
  } else if (dyn) cudaLaunchKernelEx(&cfg, ln::attn_swk<true, true, false>, tk, tv, tq, tg, to, p);  // tile queue (full layers)
  else if (window > 4096) cudaLaunchKernelEx(&cfg, ln::attn_swk<true, false, false>, tk, tv, tq, tg, to, p);  // full layers
  else cudaLaunchKernelEx(&cfg, ln::attn_swk<false, false, false>, tk, tv, tq, tg, to, p);
}
// ================================================================================================================
// bnd::attn_boundary / bnd::ffn_boundary: the layer's two norm-residual boundaries (Muse's norm-preserving residual
// connections + RMSNorms), every token count. One 512-thread CTA per 8192-wide row, 16 columns per thread, the row in
// registers (one HBM pass), fp32 block reductions; 2 CTAs / SM (one row's loads overlap the other's math).
//   attn_boundary: r1 = rsqrt(mean(a^2) + eps_post); s1 = al1 s + be1 a r1; h = rms(s1) (1 + w_pre)  -> h (bf16), r1
//   ffn_boundary:  s1 recomputed from (s, a, r1) (never stored: saves its round trip); r2 = rsqrt(mean((f w_post)^2));
//                  s2 = al2 s1 + be2 f w_post r2 -> stream2 (fp32); x = rms(s2) (1 + w_next) -> next_attn_input (bf16)
// Bytes per row: attn 64 KB, ffn 112 KB. H200: T 753 14 / 24 us, T 3012 58 / 89 us, 16K 272 / 458 us (85-95% of the
// practical HBM bandwidth). From PERS_MIN rows attn_boundary runs persistent (attn_boundary_pers below); between
// SMV_*_MIN and SMV_*_MAX rows the persistent shared-vector forms run instead (attn_boundary_smv / ffn_boundary_smv,
// D1). Fusions into the neighbouring GEMMs were measured and dropped (NOTES_a2.md Task 4); a
// streaming-under-the-GEMM probe is open (Task 6 A).
// ================================================================================================================
namespace bnd {
constexpr int D = 8192, NT = 512, PER = 16;
constexpr int MINB = 2;  // CTAs per SM (launch bounds)

DEV float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();  // red reuse
  if (l == 0) red[w] = v;
  __syncthreads();
  float r = red[l & (NT / 32 - 1)];
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
  return r;  // every warp holds the total
}
DEV int col(int k) { return k * (NT * 4) + threadIdx.x * 4; }
DEV void ld16_bf16(const __nv_bfloat16* p, float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + col(k));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
DEV void ld16_f32(const float* p, float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float4 v = *reinterpret_cast<const float4*>(p + col(k));
    x[4 * k] = v.x; x[4 * k + 1] = v.y; x[4 * k + 2] = v.z; x[4 * k + 3] = v.w;
  }
}
DEV void st16_bf16(__nv_bfloat16* p, const float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(x[4 * k], x[4 * k + 1]), b1 = __floats2bfloat162_rn(x[4 * k + 2], x[4 * k + 3]);
    *reinterpret_cast<uint2*>(p + col(k)) = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
  }
}
DEV void st16_f32(float* p, const float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k)
    *reinterpret_cast<float4*>(p + col(k)) = make_float4(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
}

// r1 = rsqrt(mean(a^2) + eps_post); s1 = al1 s + be1 a r1; h = rms(s1) (1 + w)   [s1 not stored]
// zero[0, nzero): a buffer a later kernel of the same call needs zeroed (the unpooler + FFN boundary's counters,
// gemm/bandfuse.py), by CTA 0, instead of a memset node
__global__ void __launch_bounds__(NT, MINB) attn_boundary(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                    const float* __restrict__ al, const float* __restrict__ be,
                                                    const float* __restrict__ wpre, __nv_bfloat16* __restrict__ h,
                                                    float* __restrict__ r1o, float eps_post, float eps,
                                                    int* __restrict__ zero, int nzero) {
  __shared__ float red[NT / 32];
  // the pool + router GEMM may launch (a PDL launch where it runs on QuACK, 640-1023 rows: its set-up overlaps our
  // tail; it waits for this grid before its first load). Task 10
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const size_t row = blockIdx.x;
  if (row == 0)
    for (int i = threadIdx.x; i < nzero; i += NT) zero[i] = 0;
    float av[PER], sv[PER], x[PER];
  ld16_bf16(a + row * D, av);
  ld16_f32(s + row * D, sv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) q += av[i] * av[i];
  const float r1 = rsqrtf(block_sum(q, red) / D + eps_post);
  float alv[PER], bev[PER];
  ld16_f32(al, alv);
  ld16_f32(be, bev);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) { x[i] = alv[i] * sv[i] + bev[i] * (av[i] * r1); q += x[i] * x[i]; }
  const float r = rsqrtf(block_sum(q, red) / D + eps);
  float wv[PER];
  ld16_f32(wpre, wv);
#pragma unroll
  for (int i = 0; i < PER; ++i) x[i] *= r * wv[i];
  st16_bf16(h + row * D, x);
  if (threadIdx.x == 0) r1o[row] = r1;
}

// Persistent variant of attn_boundary for T >= PERS_MIN rows: grid = the SM count, 1 CTA / SM; CTA b handles rows b,
// b + grid, ... and loads the next row's s / a into registers before the current row's reductions. Same arithmetic
// (bitwise). H200, cold L2, kernel time (re-test round 1, R4, a2/r4_bnd.py): T 3012 57.8 -> 53.0 us, 16K 275.5 -> 256.0
// us; T 753 17.0 -> 17.4 (slower: too few rows per CTA), hence the threshold. The persistent ffn_boundary is slower
// everywhere (1.09-1.13x).
constexpr int PERS_MIN = 2048;
__global__ void __launch_bounds__(NT, 1) attn_boundary_pers(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                            const float* __restrict__ al, const float* __restrict__ be,
                                                            const float* __restrict__ wpre, __nv_bfloat16* __restrict__ h,
                                                            float* __restrict__ r1o, float eps_post, float eps, int T,
                                                            int* __restrict__ zero, int nzero) {
  __shared__ float red[NT / 32];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // as attn_boundary (a no-op before cuBLAS)
  if (blockIdx.x == 0)  // as attn_boundary: the later kernel's counters
    for (int i = threadIdx.x; i < nzero; i += NT) zero[i] = 0;
  float4 ns[4];
  uint2 na[4];
  auto fetch = [&](int r) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ns[k] = *reinterpret_cast<const float4*>(s + (size_t)r * D + col(k));
      na[k] = *reinterpret_cast<const uint2*>(a + (size_t)r * D + col(k));
    }
  };
  if ((int)blockIdx.x < T) fetch(blockIdx.x);
  for (int row = blockIdx.x; row < T; row += gridDim.x) {
    float av[PER], sv[PER], x[PER];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sv[4 * k] = ns[k].x; sv[4 * k + 1] = ns[k].y; sv[4 * k + 2] = ns[k].z; sv[4 * k + 3] = ns[k].w;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&na[k].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&na[k].y));
      av[4 * k] = f0.x; av[4 * k + 1] = f0.y; av[4 * k + 2] = f1.x; av[4 * k + 3] = f1.y;
    }
    if (row + (int)gridDim.x < T) fetch(row + gridDim.x);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) q += av[i] * av[i];
    const float r1 = rsqrtf(block_sum(q, red) / D + eps_post);
    float alv[PER], bev[PER];
    ld16_f32(al, alv);
    ld16_f32(be, bev);
    q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { x[i] = alv[i] * sv[i] + bev[i] * (av[i] * r1); q += x[i] * x[i]; }
    const float r = rsqrtf(block_sum(q, red) / D + eps);
    float wv[PER];
    ld16_f32(wpre, wv);
#pragma unroll
    for (int i = 0; i < PER; ++i) x[i] *= r * wv[i];
    st16_bf16(h + (size_t)row * D, x);
    if (threadIdx.x == 0) r1o[row] = r1;
  }
}

// ---- SMV forms (D1, results/dense_build): persistent, grid = min(#SMs, T), 1 CTA / SM. The parameter vectors are staged
// once per CTA into shared memory (each thread stages and later reads only its own 16 columns: no barrier), the next
// row's inputs are prefetched into registers before the current row's reductions, and the streaming loads skip L1. Same
// thread -> column map, block_sum tree and expressions as attn_boundary / ffn_boundary: bitwise the same outputs.
// Per row, reading the vectors from L1 / L2 cost more than the reductions (ffn at 753 rows: 3.3 of 28 us; timing probe).
// H100, isolated, cold L2, paired vs the board's kernels: attn 753 rows 16.6 -> 15.4 us, 3012 64.4 -> 59.8 us (vs
// attn_boundary_pers), +3..+21% from 544 to 8191 rows, -2% at 512; ffn +2..+5% at 576-640 rows, within +-2% from 672 to
// 1023 (753: +0..+5%), slower below 576 and from ~1500 rows. Whole layer (H100): turn 1 +0.3..+0.7%, turn 4 +0.1..+0.2%.
// Dispatch: SMV_*_MIN <= T < SMV_*_MAX; SMV_FFN_MAX = SMV_FFN_MIN turns the ffn form off.
constexpr int SMV_ATTN_MIN = 544, SMV_ATTN_MAX = 8192;
constexpr int SMV_FFN_MIN = 576, SMV_FFN_MAX = 1024;
DEV float4 ld_stream_f4(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV uint2 ld_stream_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DEV void unpack_f32(const float4 (&v)[4], float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) { x[4 * k] = v[k].x; x[4 * k + 1] = v[k].y; x[4 * k + 2] = v[k].z; x[4 * k + 3] = v[k].w; }
}
DEV void unpack_bf16(const uint2 (&u)[4], float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[k].x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[k].y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
// this thread's 16 columns of vector v -> shared slot `slot` (same layout as the global vector)
DEV void stage16(const float* v, float* sm, int slot) {
#pragma unroll
  for (int k = 0; k < 4; ++k)
    *reinterpret_cast<float4*>(sm + slot * D + col(k)) = *reinterpret_cast<const float4*>(v + col(k));
}

__global__ void __launch_bounds__(NT, 1) attn_boundary_smv(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                           const float* __restrict__ al, const float* __restrict__ be,
                                                           const float* __restrict__ wpre, __nv_bfloat16* __restrict__ h,
                                                           float* __restrict__ r1o, float eps_post, float eps, int T,
                                                           int* __restrict__ zero, int nzero) {
  __shared__ float red[NT / 32];
  extern __shared__ float4 smv_buf[];
  float* vs = reinterpret_cast<float*>(smv_buf);  // [3][D]: al, be, wpre
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // as attn_boundary
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < nzero; i += NT) zero[i] = 0;
  float4 ns[4];
  uint2 na[4];
  auto fetch = [&](int r) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ns[k] = ld_stream_f4(s + (size_t)r * D + col(k));
      na[k] = ld_stream_u2(a + (size_t)r * D + col(k));
    }
  };
  if ((int)blockIdx.x < T) fetch(blockIdx.x);
  stage16(al, vs, 0);
  stage16(be, vs, 1);
  stage16(wpre, vs, 2);
  for (int row = blockIdx.x; row < T; row += gridDim.x) {
    float av[PER], sv[PER], x[PER];
    unpack_f32(ns, sv);
    unpack_bf16(na, av);
    if (row + (int)gridDim.x < T) fetch(row + gridDim.x);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) q += av[i] * av[i];
    const float r1 = rsqrtf(block_sum(q, red) / D + eps_post);
    float alv[PER], bev[PER];
    ld16_f32(vs, alv);
    ld16_f32(vs + D, bev);
    q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { x[i] = alv[i] * sv[i] + bev[i] * (av[i] * r1); q += x[i] * x[i]; }
    const float r = rsqrtf(block_sum(q, red) / D + eps);
    float wv[PER];
    ld16_f32(vs + 2 * D, wv);
#pragma unroll
    for (int i = 0; i < PER; ++i) x[i] *= r * wv[i];
    st16_bf16(h + (size_t)row * D, x);
    if (threadIdx.x == 0) r1o[row] = r1;
  }
}

__global__ void __launch_bounds__(NT, 1) ffn_boundary_smv(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                          const float* __restrict__ r1i, const __nv_bfloat16* __restrict__ f,
                                                          const float* __restrict__ al1, const float* __restrict__ be1,
                                                          const float* __restrict__ al2, const float* __restrict__ be2,
                                                          const float* __restrict__ wf, const float* __restrict__ wn,
                                                          float* __restrict__ so, __nv_bfloat16* __restrict__ ho,
                                                          float eps_post, float eps, int T) {
  __shared__ float red[NT / 32];
  extern __shared__ float4 smv_buf[];
  float* vs = reinterpret_cast<float*>(smv_buf);  // [6][D]: wf, al1, be1, al2, be2, wn
  float4 ns[4];
  uint2 na[4], nf[4];
  float nr1 = 0.f;
  auto fetch = [&](int r) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ns[k] = ld_stream_f4(s + (size_t)r * D + col(k));
      na[k] = ld_stream_u2(a + (size_t)r * D + col(k));
      nf[k] = ld_stream_u2(f + (size_t)r * D + col(k));
    }
    nr1 = r1i[r];
  };
  if ((int)blockIdx.x < T) fetch(blockIdx.x);
  stage16(wf, vs, 0);
  stage16(al1, vs, 1);
  stage16(be1, vs, 2);
  stage16(al2, vs, 3);
  stage16(be2, vs, 4);
  stage16(wn, vs, 5);
  for (int row = blockIdx.x; row < T; row += gridDim.x) {
    float sv[PER], av[PER], fv[PER], t0[PER], t1[PER];
    unpack_f32(ns, sv);
    unpack_bf16(na, av);
    unpack_bf16(nf, fv);
    const float r1 = nr1;
    if (row + (int)gridDim.x < T) fetch(row + gridDim.x);
    ld16_f32(vs, t0);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { fv[i] *= t0[i]; q += fv[i] * fv[i]; }
    ld16_f32(vs + D, t0);
    ld16_f32(vs + 2 * D, t1);
#pragma unroll
    for (int i = 0; i < PER; ++i) sv[i] = t0[i] * sv[i] + t1[i] * (av[i] * r1);  // s1
    const float r2 = rsqrtf(block_sum(q, red) / D + eps_post);
    ld16_f32(vs + 3 * D, t0);
    ld16_f32(vs + 4 * D, t1);
    q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { sv[i] = t0[i] * sv[i] + t1[i] * (fv[i] * r2); q += sv[i] * sv[i]; }  // s2
    st16_f32(so + (size_t)row * D, sv);
    const float r = rsqrtf(block_sum(q, red) / D + eps);
    ld16_f32(vs + 5 * D, t0);
#pragma unroll
    for (int i = 0; i < PER; ++i) sv[i] *= r * t0[i];
    st16_bf16(ho + (size_t)row * D, sv);
  }
}

// s1 recomputed; f' = f (1 + wf); s2 = al2 s1 + be2 f' rsqrt(mean(f'^2) + eps_post); hidden = rms(s2) (1 + wn)
__global__ void __launch_bounds__(NT, MINB) ffn_boundary(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                   const float* __restrict__ r1i, const __nv_bfloat16* __restrict__ f,
                                                   const float* __restrict__ al1, const float* __restrict__ be1,
                                                   const float* __restrict__ al2, const float* __restrict__ be2,
                                                   const float* __restrict__ wf, const float* __restrict__ wn,
                                                   float* __restrict__ so, __nv_bfloat16* __restrict__ ho, float eps_post,
                                                   float eps) {
  __shared__ float red[NT / 32];
  const size_t row = blockIdx.x;
    float sv[PER], av[PER], fv[PER], t0[PER], t1[PER];
  ld16_f32(s + row * D, sv);
  ld16_bf16(a + row * D, av);
  ld16_bf16(f + row * D, fv);
  const float r1 = r1i[row];
  ld16_f32(wf, t0);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) { fv[i] *= t0[i]; q += fv[i] * fv[i]; }
  ld16_f32(al1, t0);
  ld16_f32(be1, t1);
#pragma unroll
  for (int i = 0; i < PER; ++i) sv[i] = t0[i] * sv[i] + t1[i] * (av[i] * r1);  // s1
  const float r2 = rsqrtf(block_sum(q, red) / D + eps_post);
  ld16_f32(al2, t0);
  ld16_f32(be2, t1);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) { sv[i] = t0[i] * sv[i] + t1[i] * (fv[i] * r2); q += sv[i] * sv[i]; }  // s2
  st16_f32(so + row * D, sv);
  const float r = rsqrtf(block_sum(q, red) / D + eps);
  ld16_f32(wn, t0);
#pragma unroll
  for (int i = 0; i < PER; ++i) sv[i] *= r * t0[i];
  st16_bf16(ho + row * D, sv);
}
}  // namespace bnd

void pf_attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w,
                      torch::Tensor h, torch::Tensor r1, double eps_post, double eps, torch::Tensor zero) {
  const int T = (int)s.size(0);
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, s.get_device());
  if (T >= bnd::SMV_ATTN_MIN && T < bnd::SMV_ATTN_MAX) {
    constexpr int smem = 3 * bnd::D * (int)sizeof(float);
    static bool init = false;
    if (!init) {
      cudaFuncSetAttribute(bnd::attn_boundary_smv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      init = true;
    }
    bnd::attn_boundary_smv<<<std::min(nsm, T), bnd::NT, smem, at::cuda::getCurrentCUDAStream()>>>(
        s.data_ptr<float>(), (const __nv_bfloat16*)a.data_ptr(), al.data_ptr<float>(), be.data_ptr<float>(),
        w.data_ptr<float>(), (__nv_bfloat16*)h.data_ptr(), r1.data_ptr<float>(), (float)eps_post, (float)eps, T,
        zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());
    return;
  }
  if (T >= bnd::PERS_MIN) {
    bnd::attn_boundary_pers<<<std::min(nsm, T), bnd::NT, 0, at::cuda::getCurrentCUDAStream()>>>(
        s.data_ptr<float>(), (const __nv_bfloat16*)a.data_ptr(), al.data_ptr<float>(), be.data_ptr<float>(),
        w.data_ptr<float>(), (__nv_bfloat16*)h.data_ptr(), r1.data_ptr<float>(), (float)eps_post, (float)eps, T,
        zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());
    return;
  }
  bnd::attn_boundary<<<T, bnd::NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<float>(), (const __nv_bfloat16*)a.data_ptr(), al.data_ptr<float>(), be.data_ptr<float>(),
      w.data_ptr<float>(), (__nv_bfloat16*)h.data_ptr(), r1.data_ptr<float>(), (float)eps_post, (float)eps,
      zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());
}
void pf_ffn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor r1, torch::Tensor f, torch::Tensor al1,
                     torch::Tensor be1, torch::Tensor al2, torch::Tensor be2, torch::Tensor wf, torch::Tensor wn,
                     torch::Tensor so, torch::Tensor ho, double eps_post, double eps) {
  const int T = (int)s.size(0);
  if (T >= bnd::SMV_FFN_MIN && T < bnd::SMV_FFN_MAX) {
    static int nsm = 0;
    if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, s.get_device());
    constexpr int smem = 6 * bnd::D * (int)sizeof(float);
    static bool init = false;
    if (!init) {
      cudaFuncSetAttribute(bnd::ffn_boundary_smv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      init = true;
    }
    bnd::ffn_boundary_smv<<<std::min(nsm, T), bnd::NT, smem, at::cuda::getCurrentCUDAStream()>>>(
        s.data_ptr<float>(), (const __nv_bfloat16*)a.data_ptr(), r1.data_ptr<float>(), (const __nv_bfloat16*)f.data_ptr(),
        al1.data_ptr<float>(), be1.data_ptr<float>(), al2.data_ptr<float>(), be2.data_ptr<float>(), wf.data_ptr<float>(),
        wn.data_ptr<float>(), so.data_ptr<float>(), (__nv_bfloat16*)ho.data_ptr(), (float)eps_post, (float)eps, T);
    return;
  }
  bnd::ffn_boundary<<<T, bnd::NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<float>(), (const __nv_bfloat16*)a.data_ptr(), r1.data_ptr<float>(), (const __nv_bfloat16*)f.data_ptr(),
      al1.data_ptr<float>(), be1.data_ptr<float>(), al2.data_ptr<float>(), be2.data_ptr<float>(), wf.data_ptr<float>(),
      wn.data_ptr<float>(), so.data_ptr<float>(), (__nv_bfloat16*)ho.data_ptr(), (float)eps_post, (float)eps);
}
// =====================================================================================================================
// qk_prep (CUDA): q / k RMSNorm + RoPE + FP8 + cache write -- prefill_a3 (v44)
// Serves attention.py's "swk" and "lean" paths (the "fused" path does the same work inside the Triton _prep_gather):
// every full layer, 16K x 32K sliding, sliding layers > 8192 tokens, the few-tile attn_lean shapes.
// Byte-identical to the Triton _qk_prep it replaced (29 + 54 fuzz cases incl. positions to 2^31 - 1, inf / NaN rows).
// Measured (H200, verifier before integration into v44): 16K x 32K sliding prep 27.1 -> 21.2 us (chain -2.0 .. -2.2%),
//   16K x 0 full -0.15 .. -0.64% (turn 4 sliding, -0.7% there, now takes the fused path instead). History: NOTES_a3.md "Panel round 3 ... and v44", /work/VERSIONS.md.
// =====================================================================================================================
extern "C" __device__ float __nv_log2f(float);
extern "C" __device__ void __nv_sincosf(float, float*, float*);
namespace pf { namespace qkp {
// the Q fold (f16p8, LN_F16P8; dev LN_QFOLD): q x c x 2^j before the E4M3 rounding, c = scale k_scale log2(e), j from
// c's bits (LN_QFOLD_J: c 2^j in [0.707, 1.414) or [1, 2)); the attention kernels derive the same j, scale 2^-j
__device__ __forceinline__ void qfold(float c, float& qs, float& inv) {
  const int b = __float_as_int(c), j = LN_QFOLD_J(b);
  qs = __int_as_float(b + (j << 23));
  inv = __int_as_float((127 - j) << 23);
}
// (prefill_a3 r3) q / k RMSNorm (no weight) + interleaved RoPE (sliding layers) + FP8 E4M3 + cache write, one warp per
// token, 4 tokens per CTA. Same bytes as v43's Triton _qk_prep: its instructions wherever a rounding happens (non-FTZ
// mul / add / fma in inline PTX, its fma contractions, rsqrt / ex2 approx.ftz, div.full, libdevice log2f / sincosf with
// the FTZ reflect) and its reduction tree for the 64-term sums of squares.
__device__ __forceinline__ float rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float divf(float a, float b) {  // Triton's fp32 '/' (div.full; --use_fast_math cannot change it)
  float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ uint32_t pk(float hi, float lo) {  // lo -> low byte, hi -> high byte
  uint16_t h; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(hi), "f"(lo)); return h;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float y; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c)); return y;
}
__device__ __forceinline__ float mul_rn(float a, float b) { float y; asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float add_rn(float a, float b) { float y; asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

// (128, 8): lets ptxas use 64 registers, so every load is in flight before any math (at the default 32-register
// target the no-RoPE instance issues its loads in 3 rounds: +0.2..0.5 us at small T)
template <bool ROPE, bool SCALED, typename PT>
__global__ void __launch_bounds__(128, 8) qk_prep(const uint4* __restrict__ qkv, int ldu4, const PT* __restrict__ pos,
    const long long* __restrict__ loc, const float* __restrict__ ksc, const float* __restrict__ vsc,
    uint2* __restrict__ q8, uint2* __restrict__ kc, uint2* __restrict__ vc, float eps, float theta,
    int* __restrict__ zero, int T, float qscale) {
  const int lane = threadIdx.x & 31, t = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (blockIdx.x == 0 && threadIdx.x < 64) zero[threadIdx.x] = 0;  // this call's MoE route counters (as Triton's program 0)
  if (t >= T) return;
  const uint4* row = qkv + (size_t)t * ldu4;
  uint4 w[5];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = __ldg(row + lane + 32 * j);
  w[4] = __ldg(row + 128 + lane);
  const long long l = __ldg(loc + t);
  float pf = 0.f;
  if (ROPE) pf = (float)__ldg(pos + t);
  const bool isk = lane < 16;
  float e[5][4], o[5][4], r[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const uint32_t u[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
    for (int p = 0; p < 4; ++p) { e[j][p] = __uint_as_float(u[p] << 16); o[j][p] = __uint_as_float(u[p] & 0xffff0000u); }
    // Triton's order: v_i = fma(e, e, o o) per pair i; butterfly over i ^ 4, i ^ 2, i ^ 1, i ^ 16, i ^ 8 (its lane
    // mapping i = 8 (l % 4) + l / 4 with bfly 16, 8, 4, 2, 1); here i = 4 (l & 7) + p
    float v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = fma_rn(e[j][p], e[j][p], mul_rn(o[j][p], o[j][p]));
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = add_rn(v[p], __shfl_xor_sync(0xffffffffu, v[p], 1));  // i ^ 4
    float s = add_rn(add_rn(v[0], v[2]), add_rn(v[1], v[3]));                                 // i ^ 2, then i ^ 1
    s = add_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));                                        // i ^ 16
    s = add_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));                                        // i ^ 8
    r[j] = rsq(s * 0.015625f + eps);  // = div.full(s, 64) + eps (s / 64 is exact)
  }
  float cs[4], sn[4];
  if (ROPE) {
    const float inv = ex2(mul_rn(divf(-(float)(2 * lane), 64.f), __nv_log2f(theta)));
    const float ang = mul_rn(inv, pf);
    float c_, s_;
    __nv_sincosf(ang, &s_, &c_);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      cs[p] = __shfl_sync(0xffffffffu, c_, 4 * (lane & 7) + p);
      sn[p] = __shfl_sync(0xffffffffu, s_, 4 * (lane & 7) + p);
    }
  }
  float qs = 1.f;
  if (qscale > 0.f) { float inv; qfold(qscale * __ldg(ksc) * 1.4426950408889634f, qs, inv); }
  float kvs = 1.f;
  if (SCALED) kvs = __ldg(isk ? ksc : vsc);
  uint2 out[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    uint32_t h[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float a = e[j][p], b = o[j][p];
      if (j < 4 || isk) { a = mul_rn(a, r[j]); b = mul_rn(b, r[j]); }  // v: no norm
      if (ROPE) {
        const float a2 = fma_rn(a, cs[p], -mul_rn(b, sn[p])), b2 = fma_rn(b, cs[p], mul_rn(a, sn[p]));
        if (j < 4 || isk) { a = a2; b = b2; }  // v: no rotation (select keeps -0 and the v bytes exact)
      }
      if (qscale > 0.f && j < 4) { a = mul_rn(a, qs); b = mul_rn(b, qs); }  // the Q fold: q x c 2^j
      if (SCALED && j == 4) { a = divf(a, kvs); b = divf(b, kvs); }
      h[p] = pk(b, a);
    }
    out[j] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
  }
  uint2* qrow = q8 + (size_t)t * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) qrow[lane + 32 * j] = out[j];
  (isk ? kc : vc)[l * 16 + (lane & 15)] = out[4];
}
}  // namespace qkp
}  // namespace pf

void pf_qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, double eps, double theta, torch::Tensor zero,
                bool rope, bool scaled, double qscale) {
  const int T = (int)qkv.size(0);
  TORCH_CHECK(qkv.size(1) >= 1280 && qkv.stride(1) == 1 && qkv.stride(0) % 8 == 0 && qkv.data_ptr<at::BFloat16>() &&
              ((uintptr_t)qkv.data_ptr() & 15) == 0, "qk_prep: qkv layout");
  TORCH_CHECK(loc.scalar_type() == at::kLong && zero.numel() >= 64, "qk_prep: cache_loc int64 / route state");
  const bool p64 = pos.scalar_type() == at::kLong;
  TORCH_CHECK(p64 || pos.scalar_type() == at::kInt, "qk_prep: positions int32 / int64");
  if (T == 0) return;
  const int ldu4 = (int)(qkv.stride(0) / 8);
  const dim3 g((T + 3) / 4);
  auto st = at::cuda::getCurrentCUDAStream();
#define PF_QKP_ARGS(PTT) (const uint4*)qkv.data_ptr(), ldu4, (const PTT*)pos.data_ptr(), (const long long*)loc.data_ptr(), \
    ks.data_ptr<float>(), vs.data_ptr<float>(), (uint2*)q8.data_ptr(), (uint2*)kc.data_ptr(), (uint2*)vc.data_ptr(),      \
    (float)eps, (float)theta, zero.data_ptr<int>(), T, (float)qscale
#define PF_QKP_GO(R, S)                                                                                     \
  if (p64) pf::qkp::qk_prep<R, S, long long><<<g, 128, 0, st>>>(PF_QKP_ARGS(long long));                     \
  else pf::qkp::qk_prep<R, S, int><<<g, 128, 0, st>>>(PF_QKP_ARGS(int));
  if (rope) { if (scaled) { PF_QKP_GO(true, true) } else { PF_QKP_GO(true, false) } }
  else { if (scaled) { PF_QKP_GO(false, true) } else { PF_QKP_GO(false, false) } }
#undef PF_QKP_GO
#undef PF_QKP_ARGS
}
int64_t pf_attn_qfold() {
  // which launches take the folded q8 (attention.py _attention): bit 0 attn_swk's non-CLP instances, bit 1 its CLP
  // instance, bit 2 attn_lean; bit 3: c 2^j in [1, 2) (LN_QN12) instead of [0.707, 1.414)
  return ((LN_QFOLD || LN_F16P8) ? 1 : 0) | (LN_QFOLD ? 6 : 0) | (LN_QN12 ? 8 : 0);
}
'''

_CPP_SRC = r'''
#include <torch/extension.h>

#include <cublasLt.h>
#include <ATen/cuda/CUDAContext.h>
#include <map>
#include <tuple>
// ================================================================================================================
// pf_lt_gemm: out[M, N] (bf16 or fp32) = x[M, K] @ w[N, K]^T with cublasLt (fp32 compute), using the heuristic candidate
// whose tile id is `tile` (else the first candidate) among those needing at most `wsmax` bytes of workspace; the plan
// (descriptors, algo) is built once per (M, N, K, tile, wsmax, output type). Called by gemm/dense.py for every dense
// GEMM from 1024 rows with wsmax 0: the static-schedule form of cuBLAS's own tile (nvjet *_ssched_*), which needs no
// workspace memset node before it in a CUDA graph (removes ~5 us per GEMM at T 1536-16K, bitwise the same output;
// NOTES_a2.md Task 5 step 3, a2/v44); the o-projection at >= 8192 tokens asks for tile 201 (~10% faster, a2/v21).
// ================================================================================================================
struct PfLtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; size_t ws; };
static cublasLtHandle_t pf_lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  return h;
}
void pf_lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t tile, int64_t wsmax) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  const bool f32 = out.scalar_type() == torch::kFloat32;
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 &&
              (f32 || out.scalar_type() == torch::kBFloat16), "pf_lt_gemm: dtypes");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && w.size(1) == K && out.size(0) == M &&
              out.size(1) == N, "pf_lt_gemm: shapes / layout");
  TORCH_CHECK(wsmax >= 0 && wsmax <= ws.numel(), "pf_lt_gemm: workspace");
  static std::map<std::tuple<int, int, int, int, int64_t, bool>, PfLtPlan> plans;
  auto key = std::make_tuple(M, N, K, (int)tile, wsmax, f32);
  auto it = plans.find(key);
  if (it == plans.end()) {
    PfLtPlan pl;
    TORCH_CHECK(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "lt desc");
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&pl.lc, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t wsb = (size_t)wsmax;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
    cublasLtMatmulHeuristicResult_t res[16];
    int got = 0;
    cublasLtMatmulAlgoGetHeuristic(pf_lt_handle(), pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 16, res, &got);
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(got > 0, "no cublasLt algorithm");
    int pick = 0;
    for (int i = 0; i < got; ++i) {
      int t = -1;
      size_t wr = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &wr);
      if (t == (int)tile) { pick = i; break; }
    }
    pl.algo = res[pick].algo;
    pl.ws = res[pick].workspaceSize;
    it = plans.emplace(key, pl).first;
  }
  const PfLtPlan& pl = it->second;
  const float alpha = 1.f, beta = 0.f;
  TORCH_CHECK(cublasLtMatmul(pf_lt_handle(), pl.op, &alpha, w.data_ptr(), pl.la, x.data_ptr(), pl.lb, &beta, out.data_ptr(),
                             pl.lc, out.data_ptr(), pl.lc, &pl.algo, wsmax ? ws.data_ptr() : nullptr, (size_t)wsmax,
                             at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul");
}
// Declarations of the extension functions defined in moe/moe_host.cu and bnd/boundary.cu (pf_lt_gemm is defined in
// gemm/lt_gemm.cpp); load_inline binds each name listed in tools/build_board.py OUR_BINDINGS.
void pf_route_topk(torch::Tensor lg, int64_t ld, int64_t off_hi, int64_t off_lo, torch::Tensor bias, torch::Tensor ids,
                   torch::Tensor tw, double mult, double eps, torch::Tensor cnt, torch::Tensor ls);
void pf_route_scatter(torch::Tensor pool, int64_t ld, torch::Tensor w, torch::Tensor ids, torch::Tensor ls,
                      torch::Tensor rs, torch::Tensor pos, torch::Tensor xp, torch::Tensor ss, double eps,
                      torch::Tensor tiles, torch::Tensor counts, torch::Tensor done, torch::Tensor pb, int64_t nbc,
                      int64_t split);
int64_t pf_moe_fused(bool fast, bool hepi, torch::Tensor xp, torch::Tensor inter, torch::Tensor y, torch::Tensor w13,
                     torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor tiles, torch::Tensor counts,
                     double gscale, int64_t grid, torch::Tensor ss, torch::Tensor w1, torch::Tensor done, int64_t nsms,
                     int64_t flags);
void pf_post_sum(torch::Tensor y, torch::Tensor pos, torch::Tensor tw, torch::Tensor ss, torch::Tensor w1, torch::Tensor out,
                 double eps, torch::Tensor ids, torch::Tensor ls, torch::Tensor rs, torch::Tensor done);
void pf_attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w,
                      torch::Tensor h, torch::Tensor r1, double eps_post, double eps,
                      torch::Tensor zero);
void pf_ffn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor r1, torch::Tensor f, torch::Tensor al1,
                     torch::Tensor be1, torch::Tensor al2, torch::Tensor be2, torch::Tensor wf, torch::Tensor wn,
                     torch::Tensor so, torch::Tensor ho, double eps_post, double eps);
void pf_attn_lean(torch::Tensor q8, torch::Tensor khm, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor gate, torch::Tensor out, int64_t B, int64_t L, int64_t Spad,
                  double scale, int64_t nsplit, torch::Tensor part_o, torch::Tensor part_ml, int64_t window);
void pf_attn_swk(torch::Tensor q8, torch::Tensor khm, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor k_scale,
                 torch::Tensor v_scale, torch::Tensor gate, torch::Tensor out, torch::Tensor part, torch::Tensor flag,
                 int64_t B, int64_t H, int64_t L, int64_t Spad, double scale, int64_t window, int64_t ce,
                 std::vector<int64_t> plan);
void pf_qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, double eps, double theta, torch::Tensor zero,
                bool rope, bool scaled, double qscale);
int64_t pf_attn_qfold();
'''

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline('muse_prefill_m1d_f001', cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
                           functions=['pf_route_topk', 'pf_route_scatter', 'pf_moe_fused', 'pf_post_sum', 'pf_attn_boundary', 'pf_ffn_boundary', 'pf_lt_gemm', 'pf_attn_lean', 'pf_attn_swk', 'pf_qk_prep', 'pf_attn_qfold'],
                           extra_ldflags=["-lcublasLt"],
                           extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'],
                           verbose=False)
    return _EXT


_BF_CUDA_SRC = r'''
// dgb kernel parameters shared by the kernel (dgb_kernel.cuh) and the host (dgb_launch.cu / dgb_ext.cpp)
#include <cstdint>

constexpr int kDgbMaxBands = 64;

// The tile raster: 0 = DeepGEMM's grouped raster, 1 = row bands (`band_start[b]` = the first m-block of band b,
// `band_start[num_bands]` = the number of m-blocks); `serpentine`: odd bands walk the n-blocks backwards
struct DgbSched {
    uint32_t raster;
    uint32_t num_bands;
    uint32_t serpentine;
    uint32_t band_start[kDgbMaxBands + 1];
};

// Fused FFN boundary under the unpooler (`kFuse`): f = the GEMM's output D [M, 8192] BF16; per row
//   s1 = al1 s + be1 a r1;  f' = f wf;  r2 = rsqrt(mean(f'^2) + eps_post);  s2 = al2 s1 + be2 f' r2  -> s2 (fp32)
//   x = s2 rsqrt(mean(s2^2) + eps) wn  -> x (bf16)          (bnd::ffn_boundary's math, element for element)
// The math warps write `stats[row, n_block]` = sum over the tile's columns of (wf bf16(acc))^2 and release `ready[m_block]`
// (+1 per warp per stored tile); the boundary team (the TMA warp-group's 3 idle warps) takes items of kDgbRowsPerItem rows from
// `queue[0]` once their m-block has all its tiles, and stops taking items when its CTA starts its last `stop_tiles`
// tiles; rows from `queue[0] * kDgbRowsPerItem` on are left to the tail kernel (dgb_ffn_tail). `ready` and `queue` must
// be zero at launch.
constexpr int kDgbRowsPerItem = 8;
// `ready[m]` counts one release per math warp (8) per stored tile (64 n-blocks): complete at 512
constexpr int kDgbReadyTarget = 64 * 8;
struct DgbFfn {
    float* stats;
    int* ready;
    int* queue;
    const float* s;
    const void* a;          // bf16 [M, 8192]
    const float* r1;
    const void* f;          // bf16 [M, 8192] (the GEMM's D)
    const float* al1; const float* be1; const float* al2; const float* be2; const float* wf; const float* wn;
    float* s2;
    void* x;                // bf16 [M, 8192]
    float* r1o;             // the attn probe's r1 output (flags bit 3)
    float eps_post, eps;
    uint32_t stop_tiles;
    // bit 0: s2 stores keep their L2 lines (evict_last; the pass-2 loads read them back evict-first), x stores stream;
    // bit 1 (timing experiments only, r2 wrong): no epilogue statistics;
    // bit 2: tail mode (after its last tile a CTA's math warps take items too: the tail kernel finds no rows left);
    // bit 3 (Task 7 step 3 probe): the teams run bnd::attn_boundary's math instead, not gated by `ready`
    uint32_t flags;
    // Optional trace (nullptr: off), globaltimer ns: [kDgbTrReady + m] m-block complete, [kDgbTrStart / kDgbTrMath /
    // kDgbTrTeam + cta] kernel start / math done / team done, [kDgbTrItem + 2 i (+ 1)] item i start (end),
    // [kDgbTrTail + 2 c (+ 1)] tail CTA c start (end)
    unsigned long long* trace;
};
constexpr int kDgbTrReady = 0, kDgbTrStart = 64, kDgbTrMath = 64 + 132, kDgbTrTeam = 64 + 2 * 132,
              kDgbTrItem = 64 + 3 * 132, kDgbTrTail = kDgbTrItem + 2 * 2048, kDgbTrSize = kDgbTrTail + 2 * 1024;
#include <cuda.h>
#include <cuda_runtime.h>


struct DgbLaunchArgs {
    CUtensorMap tm_a, tm_b, tm_cd;
    uint32_t m, n, k;
    DgbSched sched;
    DgbFfn ffn;
    bool fuse;
    cudaStream_t stream;
    bool pdl;
};

// The one compiled config (m256n128, cluster 2 multicasting A, 3 stages)
constexpr int kDgbBlockM = 256, kDgbBlockN = 128, kDgbBlockK = 64, kDgbSwizzle = 128, kDgbSMs = 132;
int dgb_smem_size();
cudaError_t dgb_launch(const DgbLaunchArgs& args);
cudaError_t dgb_launch_tail(const DgbFfn& ffn, int rows, int grid, cudaStream_t stream);

// dgb: DeepGEMM's SM90 BF16 GEMM (`sm90_bf16_gemm_impl`, deep_gemm 0.2.1.post1+muse; via a2/dgx's stats-0 path, which is
// byte-identical SASS to DeepGEMM's own cubin) for the normal K-major NT case, with a selectable tile raster, for Task 7
// (boundaries under the GEMMs with a row-band raster):
//   raster 0: DeepGEMM's grouped raster (groups of 8 / 16 blocks on N when multicasting A, else on M, each group
//             sweeping every block of the other dimension);
//   raster 1: row bands: the m-blocks are cut into bands (`DgbSched::band_start`); a band's tiles run before the next
//             band's, n-block (pair) by n-block with the band's m-blocks consecutive, so that the running tiles share
//             B panels and the band's A stays in L2, and a band's rows are complete once its last n-blocks are stored.
//             Multicast on A: the two CTAs of a cluster get (m, n) and (m, n + 1) (n even); on B: (m, n), (m + 1, n)
//             (the host makes every band an even number of m-blocks). `serpentine`: odd bands walk the n-blocks
//             backwards, so a band starts on the B panels the previous band read last.
// The per-tile computation (mainloop, epilogue) is DeepGEMM's: the output is bitwise the same for every raster.
// `kFuse`: the FFN boundary under the unpooler (dgb_params.h `DgbFfn`): the math warps sum each stored tile's per-(row,
// n-block) (wf bf16(acc))^2 from `smem_d` during the CTA's next tile's first k-steps (or after its last tile), then
// release the tile's m-block (`ready`); the TMA warp-group's 3 idle warps form a boundary team that runs bnd::ffn_boundary's math on
// items of kDgbRowsPerItem rows of completed m-blocks (plain 16-byte loads / stores, two passes: s2 then x).

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>


namespace dgb {

using namespace deep_gemm;

// The Task 7 step 3 probe (attn_boundary's math in the team, flags bit 3) is compiled only with -DDGB_ATTN_PROBE: it
// was rejected (1.48x attn_boundary's time) and its code costs the team registers
#ifdef DGB_ATTN_PROBE
constexpr bool kAttnProbe = true;
#else
constexpr bool kAttnProbe = false;
#endif

CUTLASS_DEVICE int ld_acquire(const int* ptr) {
    int ret;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}
CUTLASS_DEVICE int ld_relaxed(const int* ptr) {
    int ret;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}
CUTLASS_DEVICE void red_release(int* ptr, int value) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}
// One 1D bulk copy global -> this CTA's shared memory, completing on `bar` (bytes: a multiple of 16)
CUTLASS_DEVICE void bulk_load(void* smem, const void* gmem, uint32_t bytes, void* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem), "r"(bytes),
                    "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))) : "memory");
}
CUTLASS_DEVICE float4 bf16x4_to_float4(const uint2& u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
CUTLASS_DEVICE uint2 float4_to_bf16x4(const float4& v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
}
CUTLASS_DEVICE unsigned long long globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
CUTLASS_DEVICE uint64_t policy_evict_last() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
CUTLASS_DEVICE void st_hint(float* ptr, const float4& v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
CUTLASS_DEVICE float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The tile scheduler: DeepGEMM's `sched::Scheduler` for normal GEMMs (raster 0, same code path), or row bands (raster 1)
template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumMulticast, bool kIsMulticastOnA, uint32_t kNumSMs>
struct Scheduler {
    using DGScheduler = sched::Scheduler<GemmType::Normal, BLOCK_M, BLOCK_N, 1, kNumMulticast, kIsMulticastOnA, kNumSMs>;
    DGScheduler dg;
    const DgbSched& params;
    int current_iter = -1;
    uint32_t num_blocks, num_m_blocks, num_n_blocks;
    uint32_t band = 0;
    bool is_peer_cta_alive = true;

    CUTLASS_DEVICE Scheduler(const uint32_t& shape_m, const uint32_t& shape_n, const uint32_t& shape_k, const DgbSched& params)
        : dg(shape_m, shape_n, shape_k), params(params) {
        num_m_blocks = math::ceil_div(shape_m, BLOCK_M);
        num_n_blocks = math::ceil_div(shape_n, BLOCK_N);
        num_blocks = num_m_blocks * num_n_blocks;
    }

    // The tiles this CTA has left, the current one included
    CUTLASS_DEVICE uint32_t num_remaining_tiles() const {
        const uint32_t idx = static_cast<uint32_t>(current_iter) * kNumSMs + blockIdx.x;
        return idx < num_blocks ? (num_blocks - 1 - idx) / kNumSMs + 1 : 0;
    }

    CUTLASS_DEVICE bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const auto next_block_idx = static_cast<uint32_t>(++ current_iter) * kNumSMs + blockIdx.x;
        if (params.raster == 0) {
            const bool ok = dg.get_next_block(m_block_idx, n_block_idx);
            is_peer_cta_alive = dg.is_peer_cta_alive;
            return ok;
        }
        if (next_block_idx >= num_blocks)
            return false;

        // Bands are visited in order, and a CTA's tile indices only grow
        while (next_block_idx >= params.band_start[band + 1] * num_n_blocks)
            ++ band;
        const uint32_t first_m = params.band_start[band];
        const uint32_t band_m = params.band_start[band + 1] - first_m;
        const uint32_t local = next_block_idx - first_m * num_n_blocks;
        const bool reverse = params.serpentine and (band & 1);
        if constexpr (kNumMulticast == 2 and kIsMulticastOnA) {
            // (n-pair, m, n & 1): the cluster's two CTAs share the m-block
            const uint32_t pair = local / (2 * band_m), rem = local - pair * 2 * band_m;
            m_block_idx = first_m + rem / 2;
            n_block_idx = (reverse ? num_n_blocks / 2 - 1 - pair : pair) * 2 + (rem & 1);
        } else {
            // (n, m): with multicast on B, the cluster's two CTAs get m-blocks (2i, 2i + 1) of the band (even `band_m`)
            const uint32_t n = local / band_m;
            m_block_idx = first_m + (local - n * band_m);
            n_block_idx = reverse ? num_n_blocks - 1 - n : n;
        }
        return true;
    }

    CUTLASS_DEVICE bool is_tma_multicast_valid(const uint32_t& m_block_idx) const {
        // Bands: the host checks that every band pairs up (even N blocks / even band heights)
        return params.raster == 0 ? dg.is_tma_multicast_valid(m_block_idx) : true;
    }
};

// One item of the boundary team: rows row0 .. row0 + num_rows - 1 (num_rows <= kRows; a partial item only at the end of
// M: its missing rows load row0's data and store nothing). Row g's data sit at constant offsets from row0's.
template <uint32_t kRows, bool keep_s2>
CUTLASS_DEVICE void ffn_item(const DgbFfn& ffn, const uint32_t row0, const uint32_t num_rows, const uint32_t rank,
                             const uint32_t lane, float* q_buf) {
    constexpr uint32_t kHidden = 8192, kChunks = kHidden / 128;
    const uint64_t base = static_cast<uint64_t>(row0) * kHidden;
    const auto s_in = ffn.s + base;
    const auto a_in = reinterpret_cast<const __nv_bfloat16*>(ffn.a) + base;
    const auto f_in = reinterpret_cast<const __nv_bfloat16*>(ffn.f) + base;
    const auto s2_out = ffn.s2 + base;
    const auto x_out = reinterpret_cast<__nv_bfloat16*>(ffn.x) + base;
    const uint64_t pol = keep_s2 ? policy_evict_last() : 0;
    // Missing rows of a partial item read row g = 0 (rows below num_rows), never past M
    const auto rr = [&](const uint32_t g) { return g < num_rows ? g : 0u; };

    // r1 and r2 of the rows
    float r1[kRows], r2[kRows];
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g) {
        r1[g] = __ldg(ffn.r1 + row0 + rr(g));
        const float2 p = *reinterpret_cast<const float2*>(ffn.stats + (row0 + rr(g)) * 64 + lane * 2);
        r2[g] = rsqrtf(warp_sum(p.x + p.y) / kHidden + ffn.eps_post);
    }

    // Pass 1: s2 and the row sums of s2^2 over this warp's chunks
    float q[kRows];
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g)
        q[g] = 0;
    #pragma unroll 1
    for (uint32_t c = rank; c < kChunks; c += 3) {
        const uint32_t col = c * 128 + lane * 4;
        float4 sv[kRows];
        uint2 av[kRows], fv[kRows];
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g) {
            const uint32_t off = rr(g) * kHidden + col;
            sv[g] = __ldcs(reinterpret_cast<const float4*>(s_in + off));
            av[g] = __ldcs(reinterpret_cast<const uint2*>(a_in + off));
            fv[g] = __ldcs(reinterpret_cast<const uint2*>(f_in + off));
        }
        const float4 al1 = __ldg(reinterpret_cast<const float4*>(ffn.al1 + col));
        const float4 be1 = __ldg(reinterpret_cast<const float4*>(ffn.be1 + col));
        const float4 al2 = __ldg(reinterpret_cast<const float4*>(ffn.al2 + col));
        const float4 be2 = __ldg(reinterpret_cast<const float4*>(ffn.be2 + col));
        const float4 wf = __ldg(reinterpret_cast<const float4*>(ffn.wf + col));
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g) {
            const float4 a = bf16x4_to_float4(av[g]);
            float4 f = bf16x4_to_float4(fv[g]);
            float4 x = sv[g];
            f.x *= wf.x; f.y *= wf.y; f.z *= wf.z; f.w *= wf.w;
            x.x = al1.x * x.x + be1.x * (a.x * r1[g]);
            x.y = al1.y * x.y + be1.y * (a.y * r1[g]);
            x.z = al1.z * x.z + be1.z * (a.z * r1[g]);
            x.w = al1.w * x.w + be1.w * (a.w * r1[g]);
            x.x = al2.x * x.x + be2.x * (f.x * r2[g]); q[g] += x.x * x.x;
            x.y = al2.y * x.y + be2.y * (f.y * r2[g]); q[g] += x.y * x.y;
            x.z = al2.z * x.z + be2.z * (f.z * r2[g]); q[g] += x.z * x.z;
            x.w = al2.w * x.w + be2.w * (f.w * r2[g]); q[g] += x.w * x.w;
            if (g < num_rows) {
                if constexpr (keep_s2)
                    st_hint(s2_out + g * kHidden + col, x, pol);
                else
                    *reinterpret_cast<float4*>(s2_out + g * kHidden + col) = x;
            }
        }
    }

    // The rows' sums of s2^2: warp sums, then the 3 warps' in a fixed order
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g) {
        const float t = warp_sum(q[g]);
        if (lane == 0)
            q_buf[rank * kRows + g] = t;
    }
    asm volatile("bar.sync 1, 96;" ::: "memory");
    float r[kRows];
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g)
        r[g] = rsqrtf((q_buf[g] + q_buf[kRows + g] + q_buf[2 * kRows + g]) / kHidden + ffn.eps);

    // Pass 2: x from s2 (written above by this thread)
    #pragma unroll 1
    for (uint32_t c = rank; c < kChunks; c += 3) {
        const uint32_t col = c * 128 + lane * 4;
        float4 sv[kRows];
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g)
            sv[g] = __ldcs(reinterpret_cast<const float4*>(s2_out + rr(g) * kHidden + col));
        const float4 wn = __ldg(reinterpret_cast<const float4*>(ffn.wn + col));
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g) {
            float4 x = sv[g];
            x.x *= r[g] * wn.x; x.y *= r[g] * wn.y; x.z *= r[g] * wn.z; x.w *= r[g] * wn.w;
            if (g < num_rows) {
                if constexpr (keep_s2)
                    __stcs(reinterpret_cast<uint2*>(x_out + g * kHidden + col), float4_to_bf16x4(x));
                else
                    *reinterpret_cast<uint2*>(x_out + g * kHidden + col) = float4_to_bf16x4(x);
            }
        }
    }
}

// Tail mode (`DgbFfn::flags` bit 2): after its last tile a CTA's 256 math threads stage the 6 per-column vectors in the
// now idle shared memory (192 KB at its start: `smem_d` and the stage buffers), then take items from the same queue as the
// teams, each row in registers like bnd::ffn_boundary (32 columns per thread, r2 from the epilogue sums, one block
// reduction for s2's norm), until the queue is empty: the idle SMs of the GEMM's last wave work on the last bands.
template <uint32_t BLOCK_M>
CUTLASS_DEVICE void ffn_tail_mode(const uint32_t shape_m, const DgbFfn& ffn, uint8_t* smem, const uint32_t tid) {
    constexpr uint32_t kRows = kDgbRowsPerItem, kHidden = 8192, kThreads = 256, kChunks = kHidden / (kThreads * 4);
    constexpr uint32_t kVecBytes = kHidden * sizeof(float);
    DG_STATIC_ASSERT(6 * kVecBytes + 1024 <= 208 * 1024, "Vectors + scratch must fit the freed shared memory");
    const uint32_t warp = tid / 32, lane = tid % 32;
    const uint32_t num_items = math::ceil_div(shape_m, kRows);
    // Vectors: al1, be1, al2, be2, wf, wn; scratch after them: the item slot, r2, per-warp sums (by row parity)
    float* vec = reinterpret_cast<float*>(smem);
    volatile int* slot = reinterpret_cast<volatile int*>(smem + 6 * kVecBytes);
    float* r2_buf = reinterpret_cast<float*>(smem + 6 * kVecBytes + 16);
    float* red = reinterpret_cast<float*>(smem + 6 * kVecBytes + 64);
    const float* srcs[6] = {ffn.al1, ffn.be1, ffn.al2, ffn.be2, ffn.wf, ffn.wn};
    #pragma unroll
    for (uint32_t v = 0; v < 6; ++ v) {
        for (uint32_t i = tid; i < kHidden / 4; i += kThreads)
            reinterpret_cast<float4*>(vec + v * kHidden)[i] = __ldg(reinterpret_cast<const float4*>(srcs[v]) + i);
    }
    asm volatile("bar.sync 2, 256;" ::: "memory");
    const auto vec4 = [&](const uint32_t v, const uint32_t col) {
        return ptx::ld_shared(reinterpret_cast<const float4*>(vec + v * kHidden + col));
    };

    for (uint32_t parity = 0; ; parity ^= 1) {
        if (tid == 0) {
            int item = -1;
            while (true) {
                const int head = ld_relaxed(ffn.queue);
                if (head >= static_cast<int>(num_items))
                    break;
                if (ld_acquire(ffn.ready + head * kRows / BLOCK_M) < kDgbReadyTarget) {
                    __nanosleep(128);
                    continue;
                }
                const int got = atomicAdd(ffn.queue, 1);
                if (got < static_cast<int>(num_items)) {
                    while (ld_acquire(ffn.ready + got * kRows / BLOCK_M) < kDgbReadyTarget)
                        __nanosleep(64);
                    item = got;
                }
                break;
            }
            __threadfence();
            *slot = item;
            if (ffn.trace != nullptr and item >= 0 and item < 2048)
                ffn.trace[kDgbTrItem + 2 * item] = globaltimer();
        }
        asm volatile("bar.sync 2, 256;" ::: "memory");
        const int item = *slot;
        if (item < 0)
            break;
        const uint32_t row0 = static_cast<uint32_t>(item) * kRows;
        const uint32_t rows = shape_m - row0 < kRows ? shape_m - row0 : kRows;
        for (uint32_t g = 0; g < rows; ++ g) {
            const uint64_t row = row0 + g;
            float4 sv[kChunks];
            uint2 av[kChunks], fv[kChunks];
            #pragma unroll
            for (uint32_t k = 0; k < kChunks; ++ k) {
                const uint64_t off = row * kHidden + k * kThreads * 4 + tid * 4;
                sv[k] = __ldcs(reinterpret_cast<const float4*>(ffn.s + off));
                av[k] = __ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(ffn.a) + off));
                fv[k] = __ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(ffn.f) + off));
            }
            const float r1 = __ldg(ffn.r1 + row);
            // r2 from the 64 epilogue sums of the row (warp 0), broadcast through shared memory
            float* r2_slot = r2_buf + (g & 1);
            if (warp == 0) {
                const float2 p = *reinterpret_cast<const float2*>(ffn.stats + row * 64 + lane * 2);
                const float t = warp_sum(p.x + p.y);
                if (lane == 0)
                    *r2_slot = rsqrtf(t / kHidden + ffn.eps_post);
            }
            asm volatile("bar.sync 2, 256;" ::: "memory");
            const float r2 = *r2_slot;
            float q = 0;
            #pragma unroll
            for (uint32_t k = 0; k < kChunks; ++ k) {
                const uint32_t col = k * kThreads * 4 + tid * 4;
                const float4 al1 = vec4(0, col), be1 = vec4(1, col), al2 = vec4(2, col), be2 = vec4(3, col), wf = vec4(4, col);
                const float4 a = bf16x4_to_float4(av[k]);
                float4 f = bf16x4_to_float4(fv[k]);
                float4 x = sv[k];
                f.x *= wf.x; f.y *= wf.y; f.z *= wf.z; f.w *= wf.w;
                x.x = al1.x * x.x + be1.x * (a.x * r1);
                x.y = al1.y * x.y + be1.y * (a.y * r1);
                x.z = al1.z * x.z + be1.z * (a.z * r1);
                x.w = al1.w * x.w + be1.w * (a.w * r1);
                x.x = al2.x * x.x + be2.x * (f.x * r2); q += x.x * x.x;
                x.y = al2.y * x.y + be2.y * (f.y * r2); q += x.y * x.y;
                x.z = al2.z * x.z + be2.z * (f.z * r2); q += x.z * x.z;
                x.w = al2.w * x.w + be2.w * (f.w * r2); q += x.w * x.w;
                sv[k] = x;
                *reinterpret_cast<float4*>(ffn.s2 + row * kHidden + col) = x;
            }
            // s2's norm: warp sums, then the 8 warps' in a fixed order
            float* red_row = red + (g & 1) * 8;
            const float t = warp_sum(q);
            if (lane == 0)
                red_row[warp] = t;
            asm volatile("bar.sync 2, 256;" ::: "memory");
            float total = 0;
            #pragma unroll
            for (uint32_t w = 0; w < 8; ++ w)
                total += red_row[w];
            const float r = rsqrtf(total / kHidden + ffn.eps);
            #pragma unroll
            for (uint32_t k = 0; k < kChunks; ++ k) {
                const uint32_t col = k * kThreads * 4 + tid * 4;
                const float4 wn = vec4(5, col);
                float4 x = sv[k];
                x.x *= r * wn.x; x.y *= r * wn.y; x.z *= r * wn.z; x.w *= r * wn.w;
                __stcs(reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(ffn.x) + row * kHidden + col), float4_to_bf16x4(x));
            }
        }
        if (ffn.trace != nullptr and tid == 0 and item < 2048)
            ffn.trace[kDgbTrItem + 2 * item + 1] = globaltimer();
    }
}

#ifdef DGB_ATTN_PROBE
// Probe (`DgbFfn::flags` bit 3, Task 7 step 3): bnd::attn_boundary's math on an item (s, a in; h = `x`, r1 = `r1` out;
// al1 / be1 / w_pre = `al1` / `be1` / `wn`), three passes over the warp's chunks: sum a^2 -> r1; s1 = al1 s + be1 a r1 ->
// sum s1^2 -> r; s1 again -> h = s1 r w. Not gated (the probe's GEMM does not read h).
template <uint32_t kRows>
CUTLASS_DEVICE void attn_item(const DgbFfn& ffn, const uint32_t row0, const uint32_t num_rows, const uint32_t rank,
                              const uint32_t lane, float* q_buf) {
    constexpr uint32_t kHidden = 8192, kChunks = kHidden / 128;
    const uint64_t base = static_cast<uint64_t>(row0) * kHidden;
    const auto s_in = ffn.s + base;
    const auto a_in = reinterpret_cast<const __nv_bfloat16*>(ffn.a) + base;
    const auto h_out = reinterpret_cast<__nv_bfloat16*>(ffn.x) + base;
    const auto rr = [&](const uint32_t g) { return g < num_rows ? g : 0u; };
    const auto combine = [&](float (&q)[kRows], float (&out)[kRows], const float eps) {
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g) {
            const float t = warp_sum(q[g]);
            if (lane == 0)
                q_buf[rank * kRows + g] = t;
        }
        asm volatile("bar.sync 1, 96;" ::: "memory");
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g)
            out[g] = rsqrtf((q_buf[g] + q_buf[kRows + g] + q_buf[2 * kRows + g]) / kHidden + eps);
        asm volatile("bar.sync 1, 96;" ::: "memory");
    };
    float q[kRows], r1[kRows], r[kRows];
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g)
        q[g] = 0;
    #pragma unroll 1
    for (uint32_t c = rank; c < kChunks; c += 3) {
        const uint32_t col = c * 128 + lane * 4;
        uint2 av[kRows];
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g)
            av[g] = __ldcs(reinterpret_cast<const uint2*>(a_in + rr(g) * kHidden + col));
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g) {
            const float4 a = bf16x4_to_float4(av[g]);
            q[g] += a.x * a.x; q[g] += a.y * a.y; q[g] += a.z * a.z; q[g] += a.w * a.w;
        }
    }
    combine(q, r1, ffn.eps_post);
    if (rank == 0 and lane < num_rows) {
        #pragma unroll
        for (uint32_t g = 0; g < kRows; ++ g)
            if (g == lane)
                ffn.r1o[row0 + g] = r1[g];
    }
    #pragma unroll
    for (uint32_t g = 0; g < kRows; ++ g)
        q[g] = 0;
    #pragma unroll 1
    for (uint32_t pass = 1; pass <= 2; ++ pass) {
        #pragma unroll 1
        for (uint32_t c = rank; c < kChunks; c += 3) {
            const uint32_t col = c * 128 + lane * 4;
            float4 sv[kRows];
            uint2 av[kRows];
            #pragma unroll
            for (uint32_t g = 0; g < kRows; ++ g) {
                sv[g] = __ldcs(reinterpret_cast<const float4*>(s_in + rr(g) * kHidden + col));
                av[g] = __ldcs(reinterpret_cast<const uint2*>(a_in + rr(g) * kHidden + col));
            }
            const float4 al1 = __ldg(reinterpret_cast<const float4*>(ffn.al1 + col));
            const float4 be1 = __ldg(reinterpret_cast<const float4*>(ffn.be1 + col));
            const float4 w = pass == 2 ? __ldg(reinterpret_cast<const float4*>(ffn.wn + col)) : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (uint32_t g = 0; g < kRows; ++ g) {
                const float4 a = bf16x4_to_float4(av[g]);
                float4 x = sv[g];
                x.x = al1.x * x.x + be1.x * (a.x * r1[g]);
                x.y = al1.y * x.y + be1.y * (a.y * r1[g]);
                x.z = al1.z * x.z + be1.z * (a.z * r1[g]);
                x.w = al1.w * x.w + be1.w * (a.w * r1[g]);
                if (pass == 1) {
                    q[g] += x.x * x.x; q[g] += x.y * x.y; q[g] += x.z * x.z; q[g] += x.w * x.w;
                } else {
                    x.x *= r[g] * w.x; x.y *= r[g] * w.y; x.z *= r[g] * w.z; x.w *= r[g] * w.w;
                    if (g < num_rows)
                        *reinterpret_cast<uint2*>(h_out + g * kHidden + col) = float4_to_bf16x4(x);
                }
            }
        }
        if (pass == 1)
            combine(q, r, ffn.eps);
    }
}

#endif  // DGB_ATTN_PROBE

// The boundary team (`kFuse`): 3 warps (`rank` 0 / 1 / 2, named barrier 1). Items of kRows rows are taken in row order
// from `queue[0]`, once their m-block has all its tiles (`ready`), until the CTA's stop flag is up; per item:
//   r2 of each row from the epilogue's partial sums; pass 1 over the warp's column chunks (128 columns, chunk c for
//   c % 3 == rank): the 5 per-column vectors once per chunk for all kRows rows, s / a / f -> s2 and the row sums of
//   s2^2; the 3 warps' sums meet in shared memory; pass 2 over the same chunks: s2 (just written, by the same thread)
//   -> x. The arithmetic per element is bnd::ffn_boundary's.
template <uint32_t BLOCK_M, uint32_t BLOCK_N>
CUTLASS_DEVICE void ffn_team(const uint32_t shape_m, const uint32_t shape_n, const DgbFfn& ffn, const uint32_t rank,
                             const uint32_t lane, float* smem_q, volatile int* smem_item, volatile int* smem_stop) {
    constexpr uint32_t kRows = kDgbRowsPerItem;
    DG_STATIC_ASSERT(BLOCK_M % kRows == 0 and 8192 / BLOCK_N == 64, "Items must not straddle m-blocks; 64 n-blocks");
    const uint32_t num_items = math::ceil_div(shape_m, kRows);
    const bool leader = rank == 0 and lane == 0;

    for (uint32_t item_parity = 0; ; item_parity ^= 1) {
        if (leader) {
            int item = -1;
            while (*smem_stop == 0) {
                const int head = ld_relaxed(ffn.queue);
                if (head >= static_cast<int>(num_items))
                    break;
                if (not (kAttnProbe and (ffn.flags & 8)) and ld_acquire(ffn.ready + head * kRows / BLOCK_M) < kDgbReadyTarget) {
                    __nanosleep(256);
                    continue;
                }
                const int got = atomicAdd(ffn.queue, 1);
                if (got < static_cast<int>(num_items)) {
                    while (not (kAttnProbe and (ffn.flags & 8)) and ld_acquire(ffn.ready + got * kRows / BLOCK_M) < kDgbReadyTarget)
                        __nanosleep(128);
                    item = got;
                }
                break;
            }
            __threadfence();
            *smem_item = item;
        }
        asm volatile("bar.sync 1, 96;" ::: "memory");
        const int item = *smem_item;
        if (item < 0)
            break;
        if (ffn.trace != nullptr and leader and item < 2048)
            ffn.trace[kDgbTrItem + 2 * item] = globaltimer();
        const uint32_t row0 = static_cast<uint32_t>(item) * kRows;
        float* q_buf = smem_q + item_parity * 3 * kRows;
#ifdef DGB_ATTN_PROBE
        if (ffn.flags & 8)
            attn_item<kRows>(ffn, row0, row0 + kRows > shape_m ? shape_m - row0 : kRows, rank, lane, q_buf);
        else
#endif
        if (row0 + kRows > shape_m)
            ffn_item<kRows, false>(ffn, row0, shape_m - row0, rank, lane, q_buf);
        else if (ffn.flags & 1)
            ffn_item<kRows, true>(ffn, row0, kRows, rank, lane, q_buf);
        else
            ffn_item<kRows, false>(ffn, row0, kRows, rank, lane, q_buf);
        if (ffn.trace != nullptr and leader and item < 2048)
            ffn.trace[kDgbTrItem + 2 * item + 1] = globaltimer();
    }
    if (ffn.trace != nullptr and leader)
        ffn.trace[kDgbTrTeam + blockIdx.x] = globaltimer();
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kSwizzleAMode, uint32_t kSwizzleBMode, uint32_t kSwizzleDMode,
          uint32_t kNumStages,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumTMAMulticast, bool kIsTMAMulticastOnA,
          uint32_t kNumSMs, bool kFuse>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1) void
dgb_gemm_impl(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
              const __grid_constant__ cute::TmaDescriptor tensor_map_a,
              const __grid_constant__ cute::TmaDescriptor tensor_map_b,
              const __grid_constant__ cute::TmaDescriptor tensor_map_cd,
              const __grid_constant__ DgbSched sched_params,
              const __grid_constant__ DgbFfn ffn) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    // Types
    using WGMMA = typename mma::sm90::BF16MMASelector<BLOCK_N, cute::UMMA::Major::K, cute::UMMA::Major::K>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using cd_dtype_t = cutlass::bfloat16_t;
    DG_STATIC_ASSERT(BLOCK_M % WGMMA::M == 0 or BLOCK_M < WGMMA::M, "Invalid block size");
    DG_STATIC_ASSERT(kNumStages < 10 or kNumMathThreads != 128, "DeepGEMM would merge stages here: not supported");

    // Shared memory
    static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(cd_dtype_t)), 1024u);
    static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_bfloat16);

    // NOTES: Make sure we have enough shared memory for WGMMA padding
    static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    DG_STATIC_ASSERT(WGMMA_A_SIZE_PER_STAGE <= SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE * kNumStages, "Memory Out of bound for WGMMA");

    // Configs
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_cd);
    }
    __syncwarp();

    // Align to 1024 bytes for swizzle-128B
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0 and SMEM_A_SIZE_PER_STAGE % 1024 == 0 and SMEM_B_SIZE_PER_STAGE % 1024 == 0,
                     "Shared memory of A/B/D must be aligned to 1024 bytes");

    // D/A/B shared memory
    auto smem_d = reinterpret_cast<cd_dtype_t*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });

    // Fill barriers
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto full_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (i); });
    auto empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumStages + i); });

    // `kFuse` after the barriers' 256 bytes: `wf` of the tile's columns (by tile parity), the team's per-warp row sums
    // (by item parity), the team's item slot and the CTA's stop flag
    DG_STATIC_ASSERT(kNumStages * 2 * 8 <= 256, "Barriers exceed their allowance");
    constexpr uint32_t kRows = kDgbRowsPerItem;
    auto smem_extra = reinterpret_cast<uint8_t*>(barrier_start_ptr) + 256;
    auto smem_wf = reinterpret_cast<float*>(smem_extra);
    auto smem_q = reinterpret_cast<float*>(smem_extra + 2 * BLOCK_N * sizeof(float));
    auto smem_item = reinterpret_cast<volatile int*>(smem_extra + 2 * BLOCK_N * sizeof(float) + 2 * 3 * kRows * sizeof(float));
    auto smem_stop = smem_item + 1;

    // Initialize barriers
    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
        }

        // Make initialized barrier visible in async proxy
        cutlass::arch::fence_barrier_init();
    }

    // Synchronize all threads to make barrier visible in normal memory model
    (kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();

    // Register reconfigurations
    // NOTES: with the boundary team, the TMA warp-group gets 136 registers and the math warp-groups 184; the CTA's pool
    // is the launch allocation, 168 x 384: 128 x (168 - 136) == 256 x (184 - 168). At 120 / 192 the team's pass-1 loop
    // spilled (values live across the register reallocation count against it)
    DG_STATIC_ASSERT(not kFuse or (kNumMathThreads == 256 and kNumTMAThreads == 128), "The fused boundary needs 2 math warp-groups");
    constexpr uint32_t kNumTMARegisters = kFuse ? 136 : 48;
    constexpr uint32_t kNumMathRegisters = kFuse ? 184 : (kNumMathThreads == 128 ? 248 : 224);
    if constexpr (kFuse) {
        if (threadIdx.x == 0)
            *smem_stop = 0;
        __syncthreads();
    }

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();
    if constexpr (kFuse) {
        if (ffn.trace != nullptr and threadIdx.x == 0)
            ffn.trace[kDgbTrStart + blockIdx.x] = globaltimer();
    }

    // Block scheduler
    uint32_t m_block_idx, n_block_idx;
    auto scheduler = Scheduler<BLOCK_M, BLOCK_N, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs>(shape_m, shape_n, shape_k, sched_params);

    // Pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // TMA warp-group for loading data
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

        // NOTES: only one thread (or warp) will be used
        // We use the third warp, as warp 0/1 may be doing WGMMA with `BLOCK_M == 32`
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            DG_STATIC_ASSERT(kNumTMAThreads >= 128, "Need at least 128 threads for TMA warp-group");

            // Persistently schedule over blocks
            for (uint32_t tile_parity = 0; scheduler.get_next_block(m_block_idx, n_block_idx); tile_parity ^= 1) {
                // Assign TMA multicast number into A and B
                // NOTES: there may be additional odd rows/columns or cases where multicast is not possible.
                const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
                const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                DG_STATIC_ASSERT(kNumTMAMulticast <= 2, "Scheduler does not support > 2 TMA multicast");

                const auto num_total_k_blocks = math::ceil_div(shape_k, BLOCK_K);
                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait consumer release
                    empty_barriers[stage_idx]->wait(phase ^ 1);

                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t m_idx = m_block_idx * BLOCK_M;
                    const uint32_t n_idx = n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    // Issue TMAs
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, cutlass::bfloat16_t, false>(
                        &tensor_map_a, &full_barrier, smem_a[stage_idx], k_idx, m_idx, num_tma_multicast_a, 0);
                    tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, cutlass::bfloat16_t, false>(
                        &tensor_map_b, &full_barrier, smem_b[stage_idx], k_idx, n_idx, num_tma_multicast_b, 0);
                    // `kFuse`: the tile's `wf` slice lands with its first stage (the epilogue reads it)
                    uint32_t extra_bytes = 0;
                    if constexpr (kFuse) {
                        if (k_block_idx == 0) {
                            extra_bytes = BLOCK_N * sizeof(float);
                            bulk_load(smem_wf + tile_parity * BLOCK_N, ffn.wf + n_idx, extra_bytes, &full_barrier);
                        }
                    }
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + extra_bytes);
                }
            }

            // To safely deconstruct distributed shared barriers, we need another round of empty waits
            if constexpr (kNumTMAMulticast > 1) {
                for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                    empty_barriers[stage_idx]->wait(phase ^ 1);
            }
        }

        // `kFuse`: warps 0, 1 and 3 of this warp-group are the boundary team (96 threads, named barrier 1)
        if constexpr (kFuse) {
            if (warp_idx != kNumMathThreads / 32 + 2)
                ffn_team<BLOCK_M, BLOCK_N>(shape_m, shape_n, ffn, warp_idx - kNumMathThreads / 32 - (warp_idx == kNumMathThreads / 32 + 3 ? 1 : 0),
                                           lane_idx, smem_q, smem_item, smem_stop);
        }
    } else {
        // Math warp-groups for WGMMA
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);

        auto a_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, kSwizzleAMode>(smem_a[0], math_wg_idx * WGMMA::M, 0);
        auto b_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, kSwizzleBMode>(smem_b[0], 0, 0);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        // `kFuse`: the CTA's previous tile (m-block, n-block, tile parity). Its statistics, per-(row, n-block) sums of
        // (wf f)^2 over the stored BF16 values, are summed from `smem_d` (which holds the tile until this tile's epilogue
        // overwrites it) during this tile's first kStatSteps k-steps, between the WGMMA commit and wait, one row per math
        // thread, 8 columns per step; then every math warp publishes its rows (+1 on the m-block's count, complete at
        // n-blocks x 8 warps), warp 0 after the storing threads' TMA store has completed. The CTA's last tile: after it.
        constexpr uint32_t kStatSteps = BLOCK_N / 8;
        constexpr uint32_t kStoreThreads = BLOCK_N / (kSwizzleDMode / sizeof(nv_bfloat16));
        DG_STATIC_ASSERT(not kFuse or (BLOCK_M == kNumMathThreads and kSwizzleDMode == 128), "Statistics: one row per math thread");
        uint32_t pending_m = 0xffffffffu, pending_n = 0, pending_parity = 0, stat_step = 0;
        float stat_sum = 0;
        const bool with_stats = not (ffn.flags & 2);
        // `active`: false keeps everything (loads, math) but adds nothing: branch-free, so that the step can sit between
        // the WGMMA commit and wait
        const auto stats_step = [&](const bool active) {
            // Columns 8 s .. 8 s + 7 of row r: 16-byte chunk s % 8 of swizzle atom s / 8, XORed with r % 8 (TMA 128B swizzle)
            const uint32_t step = stat_step < kStatSteps ? stat_step : kStatSteps - 1, r = threadIdx.x;
            stat_step += active;
            const auto packed = ptx::ld_shared(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(smem_d) +
                                                                             (step / 8) * BLOCK_M * 128 + r * 128 + (((step % 8) ^ (r % 8)) * 16)));
            const float* w = smem_wf + pending_parity * BLOCK_N + step * 8;
            const float4 w0 = ptx::ld_shared(reinterpret_cast<const float4*>(w));
            const float4 w1 = ptx::ld_shared(reinterpret_cast<const float4*>(w + 4));
            const float4 v0 = bf16x4_to_float4(make_uint2(packed.x, packed.y));
            const float4 v1 = bf16x4_to_float4(make_uint2(packed.z, packed.w));
            const float x[8] = {v0.x * w0.x, v0.y * w0.y, v0.z * w0.z, v0.w * w0.w, v1.x * w1.x, v1.y * w1.y, v1.z * w1.z, v1.w * w1.w};
            float t = stat_sum;
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++ j)
                t = fmaf(x[j], x[j], t);
            stat_sum = active ? t : stat_sum;
        };
        const auto release_pending = [&]() {
            if constexpr (kFuse) {
                if (pending_m == 0xffffffffu)
                    return;
                if (with_stats) {
                    while (stat_step < kStatSteps)
                        stats_step(true);
                    const uint32_t row = pending_m * BLOCK_M + threadIdx.x;
                    if (row < shape_m)
                        ffn.stats[row * (shape_n / BLOCK_N) + pending_n] = stat_sum;
                }
                // The threads that issued the store wait for its writes (not only its shared-memory reads)
                if (warp_idx == 0 and lane_idx < kStoreThreads) {
                    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
                if (lane_idx == 0) {
                    __threadfence();
                    if (ffn.trace == nullptr) {
                        red_release(ffn.ready + pending_m, 1);
                    } else if (atomicAdd(ffn.ready + pending_m, 1) == kDgbReadyTarget - 1) {
                        ffn.trace[kDgbTrReady + pending_m] = globaltimer();
                    }
                }
                pending_m = 0xffffffffu;
            }
        };

        for (uint32_t tile_parity = 0; scheduler.get_next_block(m_block_idx, n_block_idx); tile_parity ^= 1) {
            if constexpr (kFuse) {
                // The boundary team stops taking items once this CTA starts its last `stop_tiles` tiles
                if (threadIdx.x == 0 and scheduler.num_remaining_tiles() <= ffn.stop_tiles)
                    *smem_stop = 1;
            }
            constexpr uint32_t WAVE_BLOCK_M = BLOCK_M <= WGMMA::M ? BLOCK_M : WGMMA::M * 2;
            DG_STATIC_ASSERT(BLOCK_M % WAVE_BLOCK_M == 0, "Invalid block sizes");
            float accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};

            // Pick threads whose WGMMA results are to be stored in shared memory
            DG_STATIC_ASSERT(BLOCK_M >= 64 or kNumMathThreads == 128, "Only one math warp group for `BLOCK_M < 64`");
            constexpr uint32_t kNumWGMMAStoreThreads = WAVE_BLOCK_M * (128 / WGMMA::M);
            const bool do_wgmma_store = BLOCK_M >= 64 or warp_idx < kNumWGMMAStoreThreads / 32;

            // Empty barrier arrival
            auto empty_barrier_arrive = [&](uint32_t s) {
                if constexpr (kNumTMAMulticast == 1) {
                    lane_idx == 0 ? empty_barriers[s]->arrive() : void();
                } else {
                    auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
                    lane_idx < kNumTMAMulticast ? empty_barriers[s]->arrive(target_cta) : void();
                }
            };

            // TODO: remove some useless computation for unaligned Ms
            const auto num_total_k_blocks = math::ceil_div(shape_k, BLOCK_K);
            // One k-step; `kStat`: with a statistics step of the previous tile while the WGMMAs run (`kFuse` only)
            const auto k_step = [&](auto stat_t) {
                const auto a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                const auto b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                // Wait TMA arrivals
                full_barriers[stage_idx]->wait(phase);

                // Commit WGMMA instructions
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M); ++ i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    #pragma unroll
                    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                        a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, kSwizzleAMode, nv_bfloat16>(
                            a_desc_base_lo, local_idx * WAVE_BLOCK_M, k * WGMMA::K, 0);
                        b_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, kSwizzleBMode, nv_bfloat16>(
                            b_desc_base_lo, 0, k * WGMMA::K, 0);
                        WGMMA::wgmma(a_desc, b_desc, shifted_accum, 1);
                    }
                }
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M); ++ i)
                    ptx::warpgroup_fence_operand(accum[i]);
                if constexpr (kFuse and decltype(stat_t)::value)
                    stats_step(true);
                ptx::warpgroup_wait<0>();

                // Notify barrier arrival
                empty_barrier_arrive(stage_idx);
            };
            // `kFuse`: the previous tile's statistics in the first kStatSteps k-steps (only those carry the extra
            // instructions), then its release; then the plain DeepGEMM k-steps
            uint32_t k_block_idx = 0;
            if constexpr (kFuse) {
                if (pending_m != 0xffffffffu) {
                    const uint32_t num_first = num_total_k_blocks < kStatSteps ? num_total_k_blocks : kStatSteps;
                    if (with_stats) {
                        for (; k_block_idx < num_first; advance_pipeline(k_block_idx))
                            k_step(cute::true_type{});
                    } else {
                        for (; k_block_idx < num_first; advance_pipeline(k_block_idx))
                            k_step(cute::false_type{});
                    }
                    // A short mainloop finishes the statistics here, before this tile's epilogue overwrites `smem_d`
                    release_pending();
                }
            }
            for (; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx))
                k_step(cute::false_type{});

            // TMA checks
            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode == 0 ? BLOCK_N : (kSwizzleDMode / kNumElemBytes);
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;
            DG_STATIC_ASSERT(BLOCK_M % 8 == 0, "Invalid swizzling atom");
            DG_STATIC_ASSERT(BLOCK_N % TMA_D_BLOCK_N == 0 and BLOCK_N / TMA_D_BLOCK_N <= 32,
                            "Unaligned TMA store or too many TMA store instructions");
            DG_STATIC_ASSERT(TMA_D_BLOCK_N % 8 == 0, "Invalid TMA block N");

            // Skip WGMMA store for the unfilled parts
            if (not do_wgmma_store)
                continue;

            // Wait last TMA store to be finished
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
                cute::tma_store_wait<0>();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 0);

            // Write back to shared memory using STSM and issue TMA stores
            DG_STATIC_ASSERT(kSwizzleDMode > 0, "Invalid swizzling type");
            DG_STATIC_ASSERT(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
            #pragma unroll
            for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                auto m_offset = local_idx * WAVE_BLOCK_M;
                auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                #pragma unroll
                for (auto i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    // Calculate the swizzling atom offset and in-atom offset
                    constexpr uint32_t kNumBankGroupBytes = 16;
                    auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);

                    // Calculate the index of the bank group to be written in the atom
                    auto bank_group_index = in_atom_offset + lane_idx * (kSwizzleDMode / kNumBankGroupBytes);

                    // Reshape the atom in another view and swizzle
                    //  - original: `(BLOCK_M, kSwizzleDMode / kNumBankGroupBytes)`
                    //  - new: `(BLOCK_M * kSwizzleDMode / kNumBankGroupBytes / 8, 8)`
                    constexpr bool kHasShortcut = (kSwizzleDMode / kNumBankGroupBytes) == 8;
                    auto row = kHasShortcut ? (in_atom_offset / 8 + lane_idx) : (bank_group_index / 8);
                    auto col = kHasShortcut ? (in_atom_offset) : (bank_group_index % 8);
                    col ^= row % (kSwizzleDMode / 16);

                    // Add back into the base pointer
                    // NOTES: think twice before modifying this, as changes may affect the number of instructions
                    uint8_t* smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +    // Base pointer
                        warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode) +            // Warp offset
                        m_offset * kSwizzleDMode +                                 // Wave offset
                        atom_offset * BLOCK_M * kSwizzleDMode +                    // Swizzle atom offset (constants)
                        row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes; // In-atom offset

                    // NOTES: only 16 lanes' addresses are used
                    ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
                        __float22bfloat162_rn({shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]}),
                        __float22bfloat162_rn({shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]}),
                        smem_ptr
                    );
                }
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 0);

            // Use TMA store to write back to global memory
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            DG_STATIC_ASSERT(kNumWGMMAStoreThreads >= BLOCK_N / TMA_D_BLOCK_N, "Too many TMA blocks");
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                cute::SM90_TMA_STORE_2D::copy(&tensor_map_cd, smem_ptr, n_block_idx * BLOCK_N + in_block_n_offset, m_idx);
                cute::tma_store_arrive();
            }
            __syncwarp();
            if constexpr (kFuse)
                pending_m = m_block_idx, pending_n = n_block_idx, pending_parity = tile_parity, stat_step = 0, stat_sum = 0;
        }

        if constexpr (kFuse) {
            release_pending();
            if (threadIdx.x == 0) {
                *smem_stop = 1;
                if (ffn.trace != nullptr)
                    ffn.trace[kDgbTrMath + blockIdx.x] = globaltimer();
            }
            // Tail mode: the shared memory is free once every math thread is here (warp 0 has waited for the last TMA
            // store; the stage buffers' last loads were all consumed)
            if (ffn.flags & 4) {
                cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
                ffn_tail_mode<BLOCK_M>(shape_m, ffn, smem_buffer, threadIdx.x);
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

}  // namespace dgb

#pragma clang diagnostic pop
// dgb host launch (no torch headers): one config, m256n128 with 2-CTA clusters multicasting A (what deep_gemm picks
// for the 3012 / 16K o and unpooler GEMMs and the 16K pool), mirroring DeepGEMM's SM90BF16GemmRuntime launch: grid =
// #SMs, block = 128 TMA + 256 math threads, cluster 2, dynamic shared memory = DeepGEMM's `smem_size`
#include <cuda.h>
#include <cuda_runtime.h>


namespace {
constexpr uint32_t kBlockM = 256, kBlockN = 128, kBlockK = 64, kStages = 3, kMulticast = 2, kSMs = 132;
constexpr bool kMulticastOnA = true;
constexpr int kSmemSize = (kBlockM * kBlockN * 2 + 1023) / 1024 * 1024 + kStages * (kBlockM + kBlockN) * kBlockK * 2 + 16 * 8 * 2;
}  // namespace

int dgb_smem_size() { return kSmemSize; }

// The FFN boundary's tail: bnd::ffn_boundary (one 512-thread CTA per row, the row in registers) for the rows the fused
// kernel's boundary teams left, from `queue[0] * kDgbRowsPerItem` on (grid-stride over rows)
namespace dgb_tail {
constexpr int D = 8192, NT = 512, PER = 16;
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float r = red[l & (NT / 32 - 1)];
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
  return r;
}
__device__ __forceinline__ int col(int k) { return k * (NT * 4) + threadIdx.x * 4; }
__device__ __forceinline__ void ld16_bf16(const __nv_bfloat16* p, float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + col(k));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
__device__ __forceinline__ void ld16_f32(const float* p, float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float4 v = *reinterpret_cast<const float4*>(p + col(k));
    x[4 * k] = v.x; x[4 * k + 1] = v.y; x[4 * k + 2] = v.z; x[4 * k + 3] = v.w;
  }
}
__device__ __forceinline__ void st16_bf16(__nv_bfloat16* p, const float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(x[4 * k], x[4 * k + 1]), b1 = __floats2bfloat162_rn(x[4 * k + 2], x[4 * k + 3]);
    *reinterpret_cast<uint2*>(p + col(k)) = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
  }
}
__device__ __forceinline__ void st16_f32(float* p, const float (&x)[PER]) {
#pragma unroll
  for (int k = 0; k < 4; ++k)
    *reinterpret_cast<float4*>(p + col(k)) = make_float4(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
}
__global__ void __launch_bounds__(NT, 2) ffn_tail(const DgbFfn p, int rows) {
  __shared__ float red[NT / 32];
  cudaGridDependencySynchronize();
  const int start = min(*p.queue, (rows + kDgbRowsPerItem - 1) / kDgbRowsPerItem) * kDgbRowsPerItem;
  unsigned long long t;
  if (p.trace != nullptr and threadIdx.x == 0 and blockIdx.x < 1024) {
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    p.trace[kDgbTrTail + 2 * blockIdx.x] = t;
  }
  const auto a = reinterpret_cast<const __nv_bfloat16*>(p.a);
  const auto f = reinterpret_cast<const __nv_bfloat16*>(p.f);
  for (size_t row = start + blockIdx.x; row < static_cast<size_t>(rows); row += gridDim.x) {
    float sv[PER], av[PER], fv[PER], t0[PER], t1[PER];
    ld16_f32(p.s + row * D, sv);
    ld16_bf16(a + row * D, av);
    ld16_bf16(f + row * D, fv);
    const float r1 = p.r1[row];
    ld16_f32(p.wf, t0);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { fv[i] *= t0[i]; q += fv[i] * fv[i]; }
    ld16_f32(p.al1, t0);
    ld16_f32(p.be1, t1);
#pragma unroll
    for (int i = 0; i < PER; ++i) sv[i] = t0[i] * sv[i] + t1[i] * (av[i] * r1);
    const float r2 = rsqrtf(block_sum(q, red) / D + p.eps_post);
    ld16_f32(p.al2, t0);
    ld16_f32(p.be2, t1);
    q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { sv[i] = t0[i] * sv[i] + t1[i] * (fv[i] * r2); q += sv[i] * sv[i]; }
    st16_f32(p.s2 + row * D, sv);
    const float r = rsqrtf(block_sum(q, red) / D + p.eps);
    ld16_f32(p.wn, t0);
#pragma unroll
    for (int i = 0; i < PER; ++i) sv[i] *= r * t0[i];
    st16_bf16(reinterpret_cast<__nv_bfloat16*>(p.x) + row * D, sv);
  }
  if (p.trace != nullptr and threadIdx.x == 0 and blockIdx.x < 1024) {
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    p.trace[kDgbTrTail + 2 * blockIdx.x + 1] = t;
  }
}
}  // namespace dgb_tail

template <bool kFuse>
static cudaError_t launch_gemm(const DgbLaunchArgs& args) {
    const auto kernel = &dgb::dgb_gemm_impl<kBlockM, kBlockN, kBlockK, 128, 128, 128, kStages, 128, 256, kMulticast, kMulticastOnA, kSMs, kFuse>;
    constexpr int kSmem = kSmemSize + (kFuse ? 2 * kBlockN * 4 + 2 * 3 * kDgbRowsPerItem * 4 + 16 : 0);
    static bool attribute_set = false;
    if (not attribute_set) {
        const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (err != cudaSuccess)
            return err;
        attribute_set = true;
    }
    cudaLaunchAttribute attributes[2];
    unsigned int num_attributes = 0;
    attributes[num_attributes].id = cudaLaunchAttributeClusterDimension;
    attributes[num_attributes].val.clusterDim.x = kMulticast;
    attributes[num_attributes].val.clusterDim.y = 1;
    attributes[num_attributes ++].val.clusterDim.z = 1;
    if (args.pdl) {
        attributes[num_attributes].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[num_attributes ++].val.programmaticStreamSerializationAllowed = 1;
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(kSMs, 1, 1);
    config.blockDim = dim3(128 + 256, 1, 1);
    config.dynamicSmemBytes = kSmem;
    config.stream = args.stream;
    config.attrs = attributes;
    config.numAttrs = num_attributes;
    return cudaLaunchKernelEx(&config, kernel, args.m, args.n, args.k, args.tm_a, args.tm_b, args.tm_cd, args.sched, args.ffn);
}

cudaError_t dgb_launch(const DgbLaunchArgs& args) {
    return args.fuse ? launch_gemm<true>(args) : launch_gemm<false>(args);
}

// The tail kernel: a programmatic dependent of the fused GEMM (its CTAs launch as the GEMM's exit, then wait for it)
cudaError_t dgb_launch_tail(const DgbFfn& ffn, int rows, int grid, cudaStream_t stream) {
    cudaLaunchAttribute attribute;
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(grid, 1, 1);
    config.blockDim = dim3(dgb_tail::NT, 1, 1);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, dgb_tail::ffn_tail, ffn, rows);
}
'''

_BF_CPP_SRC = r'''
#define DGB_INLINE
// dgb kernel parameters shared by the kernel (dgb_kernel.cuh) and the host (dgb_launch.cu / dgb_ext.cpp)
#include <cstdint>

constexpr int kDgbMaxBands = 64;

// The tile raster: 0 = DeepGEMM's grouped raster, 1 = row bands (`band_start[b]` = the first m-block of band b,
// `band_start[num_bands]` = the number of m-blocks); `serpentine`: odd bands walk the n-blocks backwards
struct DgbSched {
    uint32_t raster;
    uint32_t num_bands;
    uint32_t serpentine;
    uint32_t band_start[kDgbMaxBands + 1];
};

// Fused FFN boundary under the unpooler (`kFuse`): f = the GEMM's output D [M, 8192] BF16; per row
//   s1 = al1 s + be1 a r1;  f' = f wf;  r2 = rsqrt(mean(f'^2) + eps_post);  s2 = al2 s1 + be2 f' r2  -> s2 (fp32)
//   x = s2 rsqrt(mean(s2^2) + eps) wn  -> x (bf16)          (bnd::ffn_boundary's math, element for element)
// The math warps write `stats[row, n_block]` = sum over the tile's columns of (wf bf16(acc))^2 and release `ready[m_block]`
// (+1 per warp per stored tile); the boundary team (the TMA warp-group's 3 idle warps) takes items of kDgbRowsPerItem rows from
// `queue[0]` once their m-block has all its tiles, and stops taking items when its CTA starts its last `stop_tiles`
// tiles; rows from `queue[0] * kDgbRowsPerItem` on are left to the tail kernel (dgb_ffn_tail). `ready` and `queue` must
// be zero at launch.
constexpr int kDgbRowsPerItem = 8;
// `ready[m]` counts one release per math warp (8) per stored tile (64 n-blocks): complete at 512
constexpr int kDgbReadyTarget = 64 * 8;
struct DgbFfn {
    float* stats;
    int* ready;
    int* queue;
    const float* s;
    const void* a;          // bf16 [M, 8192]
    const float* r1;
    const void* f;          // bf16 [M, 8192] (the GEMM's D)
    const float* al1; const float* be1; const float* al2; const float* be2; const float* wf; const float* wn;
    float* s2;
    void* x;                // bf16 [M, 8192]
    float* r1o;             // the attn probe's r1 output (flags bit 3)
    float eps_post, eps;
    uint32_t stop_tiles;
    // bit 0: s2 stores keep their L2 lines (evict_last; the pass-2 loads read them back evict-first), x stores stream;
    // bit 1 (timing experiments only, r2 wrong): no epilogue statistics;
    // bit 2: tail mode (after its last tile a CTA's math warps take items too: the tail kernel finds no rows left);
    // bit 3 (Task 7 step 3 probe): the teams run bnd::attn_boundary's math instead, not gated by `ready`
    uint32_t flags;
    // Optional trace (nullptr: off), globaltimer ns: [kDgbTrReady + m] m-block complete, [kDgbTrStart / kDgbTrMath /
    // kDgbTrTeam + cta] kernel start / math done / team done, [kDgbTrItem + 2 i (+ 1)] item i start (end),
    // [kDgbTrTail + 2 c (+ 1)] tail CTA c start (end)
    unsigned long long* trace;
};
constexpr int kDgbTrReady = 0, kDgbTrStart = 64, kDgbTrMath = 64 + 132, kDgbTrTeam = 64 + 2 * 132,
              kDgbTrItem = 64 + 3 * 132, kDgbTrTail = kDgbTrItem + 2 * 2048, kDgbTrSize = kDgbTrTail + 2 * 1024;
#include <cuda.h>
#include <cuda_runtime.h>


struct DgbLaunchArgs {
    CUtensorMap tm_a, tm_b, tm_cd;
    uint32_t m, n, k;
    DgbSched sched;
    DgbFfn ffn;
    bool fuse;
    cudaStream_t stream;
    bool pdl;
};

// The one compiled config (m256n128, cluster 2 multicasting A, 3 stages)
constexpr int kDgbBlockM = 256, kDgbBlockN = 128, kDgbBlockK = 64, kDgbSwizzle = 128, kDgbSMs = 132;
int dgb_smem_size();
cudaError_t dgb_launch(const DgbLaunchArgs& args);
cudaError_t dgb_launch_tail(const DgbFfn& ffn, int rows, int grid, cudaStream_t stream);
// dgb torch binding: DeepGEMM's TMA descriptors (as a2/dgx) and the launch with a tile raster
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>


namespace {

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                   const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFn get_encode_tiled() {
    static EncodeTiledFn fn = nullptr;
    if (fn == nullptr) {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult result;
        TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result) == cudaSuccess and
                    result == cudaDriverEntryPointSuccess and ptr != nullptr, "dgb: cannot get cuTensorMapEncodeTiled");
        fn = reinterpret_cast<EncodeTiledFn>(ptr);
    }
    return fn;
}

// DeepGEMM's `make_tma_2d_desc` with 128-byte swizzling: box = one swizzle atom (64 BF16) x `smem_outer` rows
CUtensorMap make_desc(const torch::Tensor& t, int gmem_inner, int gmem_outer, int smem_outer) {
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16 and t.dim() == 2 and t.stride(1) == 1, "dgb: BF16 row-major matrices only");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0 and (t.stride(0) * 2) % 16 == 0, "dgb: TMA alignment");
    CUtensorMap tensor_map;
    const cuuint64_t gmem_dims[2] = {static_cast<cuuint64_t>(gmem_inner), static_cast<cuuint64_t>(gmem_outer)};
    const cuuint32_t smem_dims[2] = {static_cast<cuuint32_t>(kDgbSwizzle / 2), static_cast<cuuint32_t>(smem_outer)};
    const cuuint64_t gmem_strides[1] = {static_cast<cuuint64_t>(t.stride(0) * 2)};
    const cuuint32_t elem_strides[2] = {1, 1};
    const auto res = get_encode_tiled()(&tensor_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), gmem_dims, gmem_strides,
                                        smem_dims, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "dgb: cuTensorMapEncodeTiled failed (", static_cast<int>(res), ")");
    return tensor_map;
}

}  // namespace

// d[M, N] = a[M, K] @ b[N, K]^T; raster 0: DeepGEMM's; raster 1: bands of m-blocks starting at `band_start`
// (strictly increasing, starting at 0, ending at ceil(M / 256))
void dgb_gemm(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d, int64_t raster,
              const std::vector<int64_t>& band_start, bool serpentine, bool pdl) {
    const int64_t m = a.size(0), k = a.size(1), n = b.size(0);
    TORCH_CHECK(b.size(1) == k and d.size(0) == m and d.size(1) == n, "dgb: shape mismatch");
    TORCH_CHECK(n % 8 == 0 and k % 8 == 0, "dgb: N and K must be multiples of 8");
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());
    TORCH_CHECK(num_sms == kDgbSMs, "dgb: compiled for ", kDgbSMs, " SMs, the device has ", num_sms);

    DgbLaunchArgs args = {};
    args.tm_a = make_desc(a, k, m, kDgbBlockM);
    args.tm_b = make_desc(b, k, n, kDgbBlockN);
    args.tm_cd = make_desc(d, n, m, kDgbBlockM);
    args.m = static_cast<uint32_t>(m), args.n = static_cast<uint32_t>(n), args.k = static_cast<uint32_t>(k);
    args.sched.raster = static_cast<uint32_t>(raster);
    const int64_t num_m_blocks = (m + kDgbBlockM - 1) / kDgbBlockM, num_n_blocks = (n + kDgbBlockN - 1) / kDgbBlockN;
    if (raster == 1) {
        TORCH_CHECK(num_n_blocks % 2 == 0, "dgb: bands with multicast on A need an even number of N blocks");
        const int64_t nb = static_cast<int64_t>(band_start.size()) - 1;
        TORCH_CHECK(nb >= 1 and nb <= kDgbMaxBands and band_start.front() == 0 and band_start.back() == num_m_blocks,
                    "dgb: band_start must run from 0 to ", num_m_blocks, " in at most ", kDgbMaxBands, " bands");
        for (int64_t i = 0; i <= nb; ++ i) {
            TORCH_CHECK(i == 0 or band_start[i] > band_start[i - 1], "dgb: band_start must increase");
            args.sched.band_start[i] = static_cast<uint32_t>(band_start[i]);
        }
        args.sched.num_bands = static_cast<uint32_t>(nb);
        args.sched.serpentine = serpentine ? 1 : 0;
    } else {
        TORCH_CHECK(raster == 0, "dgb: raster is 0 or 1");
    }
    args.stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    args.pdl = pdl;
    args.fuse = false;
    const auto err = dgb_launch(args);
    TORCH_CHECK(err == cudaSuccess, "dgb: launch failed: ", cudaGetErrorString(err));
}

namespace {
void check_f32(const torch::Tensor& t, const char* what, int64_t numel) {
    TORCH_CHECK(t.is_cuda() and t.scalar_type() == torch::kFloat and t.is_contiguous() and t.numel() == numel and
                reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0, "dgb: ", what, " must be a contiguous 16-byte aligned fp32 tensor of ", numel);
}
void check_bf16(const torch::Tensor& t, const char* what, int64_t rows, int64_t cols) {
    TORCH_CHECK(t.is_cuda() and t.scalar_type() == torch::kBFloat16 and t.is_contiguous() and t.size(0) == rows and t.size(1) == cols and
                reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0, "dgb: ", what, " must be a contiguous bf16 [", rows, ", ", cols, "]");
}
}  // namespace

// The unpooler with bnd::ffn_boundary fused (dgb_params.h DgbFfn): f[M, 8192] = y[M, 4096] @ w[8192, 4096]^T, then per row
// s2 (fp32) and x (bf16) from s (fp32), a (bf16), r1 (fp32 [M]), f and the 6 vectors; `work` int32 >= num_m_blocks + 2
// (zeroed here), `stats` fp32 [M, 64]. tail_grid > 0: the tail kernel (rows the teams left) runs after, as a PDL dependent.
void unpool_ffn(const torch::Tensor& y, const torch::Tensor& w, const torch::Tensor& f, const torch::Tensor& stats,
                    const torch::Tensor& work, const torch::Tensor& s, const torch::Tensor& a, const torch::Tensor& r1,
                    const torch::Tensor& al1, const torch::Tensor& be1, const torch::Tensor& al2, const torch::Tensor& be2,
                    const torch::Tensor& wf, const torch::Tensor& wn, const torch::Tensor& s2, const torch::Tensor& x,
                    double eps_post, double eps, const std::vector<int64_t>& band_start, bool serpentine,
                    int64_t stop_tiles, int64_t tail_grid, bool zero_work, const std::optional<torch::Tensor>& trace,
                    int64_t flags) {
    // the boundary's rows are 8192 wide; the GEMM is the unpooler [M, K] x [8192, K]^T (any N % 256 == 0 for the
    // attn probe, flags bit 3, whose GEMM output is not read by the teams)
    constexpr int64_t hidden = 8192;
    const int64_t m = y.size(0), k = y.size(1), n = w.size(0);
    TORCH_CHECK((n == hidden or ((flags & 8) and n % 256 == 0)) and w.size(1) == k and k % 8 == 0, "dgb: the unpooler is [8192, K]");
    // The tile's `wf` slice is double-buffered by tile parity: the producer refills a buffer at the first k-step of the
    // tile after next, so a tile needs more k-steps than the statistics steps (16) + the pipeline stages (3)
    TORCH_CHECK(k >= 64 * (16 + 3), "dgb: the fused path needs K >= 1216");
    check_bf16(y, "y", m, k); check_bf16(w, "w", n, k); check_bf16(f, "f", m, n); check_bf16(a, "a", m, hidden);
    check_bf16(x, "x", m, hidden);
    check_f32(stats, "stats", m * 64); check_f32(s, "s", m * hidden); check_f32(s2, "s2", m * hidden); check_f32(r1, "r1", m);
    for (const auto* v: {&al1, &be1, &al2, &be2, &wf, &wn})
        check_f32(*v, "vector", hidden);
    const int64_t num_m_blocks = (m + kDgbBlockM - 1) / kDgbBlockM;
    TORCH_CHECK(work.is_cuda() and work.scalar_type() == torch::kInt and work.is_contiguous() and work.numel() >= num_m_blocks + 2,
                "dgb: work must be int32 with >= num_m_blocks + 2 entries");
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, y.get_device());
    TORCH_CHECK(num_sms == kDgbSMs, "dgb: compiled for ", kDgbSMs, " SMs");

    DgbLaunchArgs args = {};
    args.tm_a = make_desc(y, k, m, kDgbBlockM);
    args.tm_b = make_desc(w, k, n, kDgbBlockN);
    args.tm_cd = make_desc(f, n, m, kDgbBlockM);
    args.m = static_cast<uint32_t>(m), args.n = static_cast<uint32_t>(n), args.k = static_cast<uint32_t>(k);
    if (band_start.empty()) {
        args.sched.raster = 0;
    } else {
        const int64_t nb = static_cast<int64_t>(band_start.size()) - 1;
        TORCH_CHECK(nb >= 1 and nb <= kDgbMaxBands and band_start.front() == 0 and band_start.back() == num_m_blocks, "dgb: band_start");
        for (int64_t i = 0; i <= nb; ++ i) {
            TORCH_CHECK(i == 0 or band_start[i] > band_start[i - 1], "dgb: band_start must increase");
            args.sched.band_start[i] = static_cast<uint32_t>(band_start[i]);
        }
        args.sched.raster = 1, args.sched.num_bands = static_cast<uint32_t>(nb), args.sched.serpentine = serpentine;
    }
    auto& p = args.ffn;
    p.stats = stats.data_ptr<float>();
    p.ready = work.data_ptr<int>();
    p.queue = work.data_ptr<int>() + num_m_blocks;
    p.s = s.data_ptr<float>(), p.a = a.data_ptr(), p.r1 = r1.data_ptr<float>(), p.f = f.data_ptr();
    p.al1 = al1.data_ptr<float>(), p.be1 = be1.data_ptr<float>(), p.al2 = al2.data_ptr<float>(), p.be2 = be2.data_ptr<float>();
    p.wf = wf.data_ptr<float>(), p.wn = wn.data_ptr<float>();
    p.s2 = s2.data_ptr<float>(), p.x = x.data_ptr();
    p.r1o = (flags & 8) ? r1.data_ptr<float>() : nullptr;
    p.eps_post = static_cast<float>(eps_post), p.eps = static_cast<float>(eps);
    p.stop_tiles = static_cast<uint32_t>(stop_tiles);
    p.flags = static_cast<uint32_t>(flags);
    if (trace.has_value()) {
        TORCH_CHECK(trace->is_cuda() and trace->scalar_type() == torch::kLong and trace->numel() >= kDgbTrSize, "dgb: trace int64 [", kDgbTrSize, "]");
        TORCH_CHECK(tail_grid <= 1024 and m <= 2048 * kDgbRowsPerItem, "dgb: trace covers 1024 tail CTAs and 2048 items");
        p.trace = reinterpret_cast<unsigned long long*>(trace->data_ptr<int64_t>());
    }
    args.fuse = true;
    const auto stream = at::cuda::getCurrentCUDAStream(y.get_device()).stream();
    args.stream = stream;
    if (zero_work)
        TORCH_CHECK(cudaMemsetAsync(work.data_ptr(), 0, (num_m_blocks + 2) * sizeof(int), stream) == cudaSuccess, "dgb: memset");
    auto err = dgb_launch(args);
    TORCH_CHECK(err == cudaSuccess, "dgb: launch failed: ", cudaGetErrorString(err));
    if (tail_grid > 0) {
        err = dgb_launch_tail(p, static_cast<int>(m), static_cast<int>(tail_grid), stream);
        TORCH_CHECK(err == cudaSuccess, "dgb: tail launch failed: ", cudaGetErrorString(err));
    }
}

// DGB_INLINE: the board's load_inline binds unpool_ffn itself
#ifndef DGB_INLINE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unpool_ffn", &unpool_ffn, "unpooler GEMM + fused FFN boundary (+ tail kernel)");
    m.def("gemm", &dgb_gemm, "dgb GEMM (DeepGEMM sm90_bf16_gemm m256n128 multicast A, grouped or band raster)");
    m.def("smem_size", &dgb_smem_size, "dynamic shared memory of the compiled config");
    m.def("trace_size", []() { return kDgbTrSize; });
}
#endif
'''

_BF_EXT = None


def _bf_ext():
    global _BF_EXT
    if _BF_EXT is None:
        include = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
        _BF_EXT = load_inline('muse_bandfuse_5a48ad8b655f', cpp_sources=_BF_CPP_SRC, cuda_sources=_BF_CUDA_SRC,
                              functions=['unpool_ffn'], extra_include_paths=[include],
                              extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=--register-usage-level=10', '-std=c++20', '--expt-relaxed-constexpr', '--expt-extended-lambda', '--diag-suppress=39,161,174,177,186,940', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__', '-U__CUDA_NO_HALF2_OPERATORS__'],
                              verbose=False)
    return _BF_EXT



# ---- MoE weight packing (prepare time): a lossless relayout of the NVFP4 codes and E4M3 block scales into the order
# moe_gemm's producer streams them (per expert, row tile, k-stage: 4 blocks x 2048 B codes + 4 x 256 B scales), with
# the codes' bits permuted (W62B, moe_a1's two-word layout) so the decoder needs a few ALU ops per 8 codes. GEMM1 rows
# are interleaved so each consumer thread holds the gate (row g) and up (row g + 8) channel of one output. ----
# bit of the lane's 64-bit word pair (k16 steps 2p, 2p + 1: word 0 = bits 0-31) holding bit b (0..3: m, e0, e1, sign) of
# the element in A register j, half h of step c: W62B[4 c + j][b + 4 h]
W62B = [
    [0, 1, 2, 9, 16, 17, 18, 25],
    [10, 11, 12, 19, 26, 27, 28, 3],
    [6, 7, 8, 15, 22, 23, 24, 31],
    [20, 21, 32, 39, 4, 5, 48, 55],
    [40, 41, 42, 49, 56, 57, 58, 33],
    [34, 35, 36, 43, 50, 51, 52, 59],
    [44, 45, 46, 53, 60, 61, 62, 37],
    [38, 13, 14, 47, 54, 29, 30, 63],
]


def unpack_codes(packed):
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def row_map(kind, J):
    """[J, 4 blocks, 4 warps, 8 g, 2 halves] -> source row. kind 13: block rows g = gate channel, g+8 = up."""
    j = torch.arange(J).view(J, 1, 1, 1, 1)
    b = torch.arange(4).view(1, 4, 1, 1, 1)
    w = torch.arange(4).view(1, 1, 4, 1, 1)
    g = torch.arange(8).view(1, 1, 1, 8, 1)
    h = torch.arange(2).view(1, 1, 1, 1, 2)
    if kind == 13:
        c = 128 * j + 32 * b + 8 * w + g
        return (c + 4096 * h).expand(J, 4, 4, 8, 2)
    return (256 * j + 64 * b + 16 * w + g + 8 * h).expand(J, 4, 4, 8, 2)


def pack_expert(w, sf, rows):
    """w uint8 [R, 2048], sf uint8 [R, 256], rows long [J,4,4,8,2] -> uint8 [J, 64, 9216]."""
    dev = w.device
    J = rows.shape[0]
    rows = rows.to(dev)
    codes = unpack_codes(w[rows.flatten()]).view(J, 4, 4, 8, 2, 64, 4, 2, 4, 2)  # J b w g half s kb a t hh
    c = codes.permute(0, 5, 1, 2, 3, 8, 6, 4, 7, 9).to(torch.int64)  # J s b w g t kb half a hh
    q = torch.zeros(c.shape[:-3], dtype=torch.int64, device=dev)  # J s b w g t kb
    for p in range(2):
        for st in range(2):
            for half in range(2):
                for a in range(2):
                    jj = 2 * a + half
                    for hh in range(2):
                        e = c[..., 2 * p + st, half, a, hh]
                        for bit in range(4):
                            pos = W62B[4 * st + jj][bit + 4 * hh]
                            q[..., 2 * p + (pos >> 5)] |= ((e >> bit) & 1) << (pos & 31)
    # q: [J, s, b, w, g, t, kb] -> words; lane = 4 g + t
    qb = q.to(torch.int32).contiguous().view(torch.uint8).view(J, 64, 4 * 2048)
    s = sf[rows.flatten()].view(J, 4, 4, 8, 2, 64, 4)  # J b w g half s kb
    s = s.permute(0, 5, 1, 2, 3, 4, 6).reshape(J, 64, 4 * 256)
    return torch.cat((qb, s), dim=-1).contiguous()


def pack_all(w, sf, kind):
    E, R, _ = w.shape
    J = 32 if kind == 13 else 16
    rows = row_map(kind, J)
    out = torch.empty((E, J, 64, 9216), dtype=torch.uint8, device=w.device)
    sfu = sf.view(torch.uint8)
    for e in range(E):
        out[e] = pack_expert(w[e], sfu[e], rows)
    return out


def scales_fast(sf):
    """True if every block scale is a positive normal e4m3 (the fast dequant path)."""
    u = sf.view(torch.uint8)
    return not bool(((u & 0x80) != 0).any()) and not bool(((u & 0x78) == 0).any())


# ---- QuACK GEMMs (Task 10): QuACK 0.6.5's SM90 GEMM (Tri Dao's group, CuTe DSL; installed in the image) for some dense
# GEMMs of the 640-4095-row layers. Fixed configs per (GEMM, token range), picked by QuACK's autotuner on the H100 / H200
# at 753 / 3012 rows and kept where they won in-layer (H200 paired, both orders, NOTES_a2.md Task 10); no runtime
# autotuning. QuACK launches with PDL (griddepcontrol.wait before its producer's first TMA load). Its JIT cache goes to
# a directory of our own (QuACK's default path uses the login name). ----
import tempfile as _tempfile  # noqa: E402
os.environ.setdefault("QUACK_CACHE_DIR", os.path.join(_tempfile.gettempdir(), "muse_prefill_quack"))
from quack import gemm_interface as _qg  # noqa: E402
from quack.gemm_config import GemmConfig as _QCfg  # noqa: E402
from quack.cute_dsl_utils import get_max_active_clusters as _q_max_clusters  # noqa: E402

# (GEMM, first row, row bound): configs. Alone vs the board's cuBLAS (H200): o 753 x1.034, pool + router (fp32) 753
# x1.001, unpooler 753 ~x1.0 (cuBLAS stays for qkv: x0.90 at 753); o 3012 x1.04 on the H100, ~x1.0 on the H200.
# 640-1023 rows (nearby_gemm): a fixed tile only pays where ALL its tiles run in one wave of co-resident clusters
# (pingpong: one tile per consumer warpgroup) and few of its padded rows are empty. E.g. pool 128x224 / cluster 2 is 126
# CTAs up to 768 rows but 168 (2 waves) from 769 rows: 145-158 us vs 76-103 us on cublasLt (H100); and at 640 rows its
# 768 padded rows are 83% used: 76.5 vs 66.2 us. So in these ranges a config runs only where _q_one_wave() holds and
# the fill t / padded rows >= QUACK_FILL_MIN, the fullest such config first; otherwise the caller's cublasLt path
# (gemm/dense.py). 128x208 (o) and 256x208 swap_ab (unpooler) are one wave of 256 / 128 tiles for 791-832 rows; H100
# alone at 800 rows: o 21.5 vs 24.9 us, unpooler 71.2 vs 81.8 us on cublasLt. The 2560-4095 entry is multi-wave and keeps
# the board's fixed range.
QUACK_FILL_MIN = 0.95
_QGEMM = {
    ("o", 640, 1024): [_QCfg(tile_m=128, tile_n=192, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True,
                             is_dynamic_persistent=False),
                       _QCfg(tile_m=128, tile_n=208, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True,
                             is_dynamic_persistent=False)],
    ("pool", 640, 1024): [_QCfg(tile_m=128, tile_n=224, pingpong=False, cluster_m=2, cluster_n=1, swap_ab=False,
                                is_dynamic_persistent=False)],
    ("unpool", 640, 1024): [_QCfg(tile_m=256, tile_n=192, pingpong=False, cluster_m=1, cluster_n=2, swap_ab=False,
                                  is_dynamic_persistent=False),
                            _QCfg(tile_m=256, tile_n=208, pingpong=False, cluster_m=2, cluster_n=1, swap_ab=True,
                                  is_dynamic_persistent=False)],
}
_QGEMM_FIXED = {
    ("o", 2560, 4096): _QCfg(tile_m=128, tile_n=192, pingpong=True, cluster_m=2, cluster_n=1, swap_ab=True,
                             is_dynamic_persistent=False),
}


def _q_cdiv(a, b):
    """ceil(a / b) for positive integers"""
    return (a + b - 1) // b


def _q_prepare(device):
    """prepare(): fill QuACK's cached max co-resident cluster counts (cluster sizes 1 and 2) that _q_one_wave reads, so
    kernel_fn never runs the first, uncached query"""
    for size in (1, 2):
        _q_max_clusters(size, device_id=device.index or 0)


def _q_one_wave(cfg, t, n, device):
    """(fits, fill) of a QuACK SM90 config for a [t, n] output: whether all its tiles run at once on the persistent grid
    QuACK launches (its max co-resident clusters x cluster size CTAs; pingpong: 2 tiles per CTA), and t over the rows
    its tiles cover"""
    km, kn = (n, t) if cfg.swap_ab else (t, n)
    # tile grid, each side rounded up to whole clusters
    gm = _q_cdiv(_q_cdiv(km, cfg.tile_m), cfg.cluster_m) * cfg.cluster_m
    gn = _q_cdiv(_q_cdiv(kn, cfg.tile_n), cfg.cluster_n) * cfg.cluster_n
    rows = gn * cfg.tile_n if cfg.swap_ab else gm * cfg.tile_m
    size = cfg.cluster_m * cfg.cluster_n
    slots = _q_max_clusters(size, device_id=device.index or 0) * size * (2 if cfg.pingpong else 1)
    return gm * gn <= slots, t / rows


def _qcfg(name, t, n, device):
    """the QuACK config of GEMM `name` for a [t, n] output, or None"""
    cfg = next((c for (nm, lo, hi), c in _QGEMM_FIXED.items() if nm == name and lo <= t < hi), None)
    if cfg is not None:
        return cfg
    best = None
    for (nm, lo, hi), cfgs in _QGEMM.items():
        if nm != name or not lo <= t < hi:
            continue
        for c in cfgs:
            fits, fill = _q_one_wave(c, t, n, device)
            if fits and fill >= QUACK_FILL_MIN and (best is None or fill > best[0]):
                best = (fill, c)
    return None if best is None else best[1]


def _qgemm(name, x, w, out_dtype=torch.bfloat16):
    """x @ w^T (FP32 accumulation) on QuACK with the config _qcfg picks for (name, x's rows), or None"""
    t = x.shape[0]
    cfg = _qcfg(name, t, w.shape[0], x.device)
    if cfg is None:
        return None
    out = torch.empty((t, w.shape[0]), dtype=out_dtype, device=x.device)
    _qg.gemm_tuned.fn(x, w.t(), out, config=cfg)
    return out


# ---- dense GEMMs: qkv, o-projection, pooler + router, unpooler (BF16 weights, fp32 accumulation) ----
# Everywhere the kernel cuBLAS itself picks, but from LT_WS0_MIN rows through cublasLt (gemm/lt_gemm.cpp) restricted to
# kernels without workspace: the same tile in its static-schedule form, so no workspace memset node precedes it in the
# CUDA graph (~5 us per GEMM at T 1536-16K; bitwise the same output). Exceptions: the o-projection at >= 8192 tokens
# uses cublasLt tile 201 (~10% faster than cuBLAS's pick), the unpooler at >= 8192 DeepGEMM's sm90 BF16 GEMM (~3%
# faster), at <= 8 tokens only this GPU's 1024 unpooler rows (SGLang's sliced path). Below LT_WS0_MIN SGLang's own
# dispatch (_bf16_gemm_dispatch_impl = F.linear here). Between 640 and 4095 rows some of them run on QuACK
# (gemm/quack_gemm.py: o, pool + router, unpooler near 753 rows; o near 3012). NOTES_a2.md v21, v33, Task 3
# (DeepGEMM), Task 5 (memsets, v44), Task 10 (QuACK).
# nearby_gemm: the cublasLt path starts at 640 rows (was 1024), the start of the QuACK ranges, so that it is the
# fallback wherever a QuACK tile would not run one full wave (gemm/quack_gemm.py). cublasLt's no-workspace pick between
# 640 and 1023 rows is the same kernel as cuBLAS's own (same times within 0.5 us for qkv / o / unpooler, H100), and
# for the fp32 pool + router it matches torch.mm's (within 0.4 us).
LT_WS0_MIN = 640


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _dense(x, w, state, out_dtype=torch.bfloat16, tile=-1):
    """x @ w^T (bf16 or fp32 output). From LT_WS0_MIN rows: cublasLt's first candidate (or tile `tile`) among the
    kernels that need no workspace; else SGLang's dispatch (torch.mm with fp32 output for the router)."""
    if x.shape[0] >= LT_WS0_MIN and x.is_contiguous() and w.is_contiguous():
        out = torch.empty((x.shape[0], w.shape[0]), dtype=out_dtype, device=x.device)
        state["ext"].pf_lt_gemm(x, w, out, state["lt_ws"], tile, 0)
        return out
    if out_dtype == torch.float32:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    return _gemm(x, w)


def _pool_router(h, state):
    """pooler + router logits from the FFN input h [T, 8192] -> (pb, pr, roff): below POOL_SPLIT_MIN tokens ONE fp32
    GEMM [T, 4096 pool | 256 router hi | 256 router lo] (pb None); from it, BF16 pool columns [T, 4032] (SGLang's
    precision) + fp32 [T, 64 pool | hi | lo]. roff = the router columns' offset in pr."""
    if h.shape[0] >= POOL_SPLIT_MIN:
        pb = _dense(h, state["pool_router"][:POOL_SPLIT], state)
        pr = _dense(h, state["pool_router"][POOL_SPLIT:], state, torch.float32)
        return pb, pr, D_EXPERT - POOL_SPLIT
    q = _qgemm("pool", h, state["pool_router"], torch.float32)
    if q is not None:
        return None, q, D_EXPERT
    return None, _dense(h, state["pool_router"], state, torch.float32), D_EXPERT


def _unpool(x, state):
    """the unpooler: expert output [T, 4096] -> ffn_output [T, 8192] bf16"""
    tokens, w = x.shape[0], state["dense"]["unpooler"]
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:  # this GPU's slice of the output columns only (SGLang's decode path)
        return F.pad(_gemm(x, w[:UNPOOL_SLICE]), (0, HIDDEN - UNPOOL_SLICE))
    if tokens >= 8192:  # DeepGEMM's sm90_bf16_gemm, deterministic mode (else bf16_gemm_nt dispatches to cublasLt)
        out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
        prev = deep_gemm.get_deterministic_algorithms()
        deep_gemm.use_deterministic_algorithms(True)
        try:
            deep_gemm.bf16_gemm_nt(x, w, out)
        finally:
            deep_gemm.use_deterministic_algorithms(prev)
        return out
    q = _qgemm("unpool", x, w)
    if q is not None:
        return q
    return _dense(x, w, state)


BF_MIN_TOKENS = 8192  # from here the unpooler and the FFN boundary run as one kernel (Task 7)
BF_BAND_ROWS = 1024   # rows per band of the unpooler's raster
BF_STOP_TILES = 2     # a CTA's boundary team stops taking rows when the CTA starts its last 2 tiles
BF_TAIL_GRID = 0      # no tail kernel: in tail mode the math warps of each CTA take the rows left
BF_FLAGS = 5          # DgbFfn::flags: bit 0 s2 stores keep their L2 lines for pass 2, bit 2 tail mode


def _bf_bands(tokens):
    """first m-block of each band (256-row m-blocks, bands of BF_BAND_ROWS rows), ending at the m-block count"""
    nm = -(-tokens // 256)
    step = BF_BAND_ROWS // 256
    return list(range(0, nm, step)) + [nm]


def _unpool_ffn(expert_output, stream, attn_output, r1, state):
    """unpooler + FFN boundary (bandfuse/): f = expert_output @ unpooler^T on a row-band raster, f's per-row statistic
    summed by the math warps, the boundary of completed rows by the TMA warp-group's spare warps and, after a CTA's last
    tile, by its math warps -> (next_attn_input, stream2); the same math as _unpool + bnd::ffn_boundary (f bitwise:
    DeepGEMM's per-tile code; s2 / x to fp32 rounding)."""
    tokens = expert_output.shape[0]
    f = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=stream.device)
    stats = torch.empty((tokens, 64), dtype=torch.float32, device=stream.device)
    stream2 = torch.empty_like(stream)
    next_attn_input = torch.empty_like(f)
    _bf_ext().unpool_ffn(expert_output, state["dense"]["unpooler"], f, stats, state["bf_work"], stream, attn_output, r1,
                         *state["res1"], *state["res2"], state["post_ffn_w"], state["next_pre_attn_w"], stream2,
                         next_attn_input, POST_NORM_EPS, RMS_EPS, _bf_bands(tokens), True, BF_STOP_TILES, BF_TAIL_GRID,
                         False, None, BF_FLAGS)  # bf_work zeroed by bnd::attn_boundary of this call
    return next_attn_input, stream2


# ---- attention (prefill_a3) ----------------------------------------------------------------------------------------
# =====================================================================================================================
# prefill_a3: prefill / extend attention of muse_prefill_layer (host side: Triton kernels, planners, dispatcher).
#
# This whole file is board code: the board build (prefill_a2's tools/build_board.py via ../manifest.json, or this
# tree's tools/build_board.py) inserts it into the single-file submission, whose layer code (prefill_a2) provides the
# globals used here: torch, triton, tl, heapq, gdc_launch_dependents, gdc_wait, FP8, RMS_EPS, and from prepare():
# state["ext"] (the CUDA extension: pf_attn_swk, pf_attn_lean, pf_qk_prep, pf_attn_qfold), state["nsm"],
# state["route_state"] (MoE route counters; the prep zeroes [0, 64) every call), state["swk_flag"] (168 int32, zeroed
# once: attn_swk's self-resetting partial-ready flags [160] and tile-queue words [2]); _attention caches the CUDA
# build's Q-fold bits in state["qfold"] on its first call. The layer calls `o = _attention(qkv, data, state)` once per
# call. The contract: ../README.md.
#
# Path table (one path per layer call; the head config 16 q / 2 kv / 64 is fixed by the problem):
#
# The dispatcher is _route() (called by _attention). A q-tile is one (request, kv head, 24-token block) unit:
# ceil(L / 24) x B x 2 of them.
#
# | path  | layers / condition                                                        | launches (PDL chain)                               |
# |-------|---------------------------------------------------------------------------|----------------------------------------------------|
# | fused | sliding (0 < W <= 4096), attn_swk-eligible (_use_swk), tokens <= 8192     | _prep_gather -> attn_swk                           |
# | swk   | attn_swk-eligible (_use_swk), otherwise                                   | pf_qk_prep -> _kv_gather_2h / _t -> attn_swk       |
# | lean  | not attn_swk-eligible: full layers with < 24 q-tiles and a context < 25K  | pf_qk_prep -> _kv_gather_2h / _t -> attn_lean      |
# |       | that attn_lean splits; sliding layers with full windows and < 20 q-tiles  |   (-> _lean_merge when it uses key splits)         |
#
# attn_swk's plan comes from _swk_plan: a static plan (stream-K, k-way tile splits or whole tiles; full layers use the
# row-sum-flush instance), the DYN tile queue (full layers with many short tiles, e.g. 16K x 0) or 2-CTA CLP pairs
# (sliding pair plans, e.g. turn 1 sliding). Scored shapes: turn 1 / turn 4 sliding -> fused (turn 1: CLP pairs);
# 16K x 32K sliding -> swk; turn 1 / turn 4 / 16K x 32K / 16K x 64K full -> swk (static); 16K x 0 full -> swk (DYN).
# f16p8 (attn_swk.cuh LN_F16P8, the CUDA build's one switch; task 6): attn_swk's non-CLP instances take a q8 with
# c 2^j folded in (the prep's qfold) and run the packed f16 softmax; the CLP instance and attn_lean take the stock q8.
# pf_attn_qfold() reports the build's choice, and _attention picks each launch's prep from it.
# History, measurements and the measured negatives: /work/VERSIONS.md, /work/NOTES_a3.md (sections cited below).
# =====================================================================================================================
# ---------------------------------------------------------------------------------------------------------------------
# K / V gathers: paged FP8 cache (page size P, rows of 2 heads x 64 B) -> head-major K [B, 2, S, 64] and a permuted
# V^T [B, 2, 64, S], the layouts attn_swk / attn_lean stream with TMA. Live: _kv_gather_2h (sliding windows and full
# copies >= 16K keys), _kv_gather_t (shorter full copies). NOTES_a3.md section 9 (v21), Task 3 gather notes.
# (The kernels' docstrings are v44's text, kept byte-identical with the Triton sources the gate compares: their
# programmatic dependent is attn_swk or attn_lean, and _prep_gather's "_qk_prep" is v43's Triton prep, whose
# byte-identical CUDA twin is pf_qk_prep.)
# ---------------------------------------------------------------------------------------------------------------------
@triton.jit
def _kv_gather_t(kc_ptr, vc_ptr, pt_ptr, seqlen_ptr, ko_ptr, vto_ptr, npages, S, L, W, P: tl.constexpr, BK: tl.constexpr):
    """Paged FP8 K/V (rows of 2 heads x 64) of request b -> K head-major [B, 2, S, 64] and V^T [B, 2, 64, S] with the
    keys of every 32-key group permuted by pi (so the S accumulator registers form the FP8 A fragment of P V
    directly): V^T[.., d, 32 g + l] = V[32 g + pi(l), d]. Keys >= cache_seqlens[b] are zero. Sliding layers (W > 0)
    copy keys from max(0, ctx - W + 1) on (local index 0). Triggers its programmatic dependent (attn_lean) at entry."""
    gdc_launch_dependents()
    b = tl.program_id(0)
    h = tl.program_id(1)
    k0 = tl.program_id(2) * BK
    n = tl.load(seqlen_ptr + b)
    ks = tl.maximum(n - L - W + 1, 0) if W > 0 else 0  # sliding layers: copy from the first key any query sees
    kk = k0 + tl.arange(0, BK)  # local key index (absolute key ks + kk)
    d = tl.arange(0, 64)
    m = kk < n - ks
    page = tl.load(pt_ptr + b * npages + (ks + kk) // P, mask=m, other=0)
    row = page.to(tl.int64) * P + (ks + kk) % P
    kt = tl.load(kc_ptr + row[:, None] * 128 + h * 64 + d[None, :], mask=m[:, None], other=0)
    tl.store(ko_ptr + ((b * 2 + h) * S + kk).to(tl.int64)[:, None] * 64 + d[None, :], kt)
    l = tl.arange(0, BK)
    li = l % 32
    pi = 16 * (li // 16) + 2 * ((li % 16) // 4) + (li % 2) + 8 * ((li % 4) // 2)
    kp = k0 + 32 * (l // 32) + pi
    mp = kp < n - ks
    pagep = tl.load(pt_ptr + b * npages + (ks + kp) // P, mask=mp, other=0)
    rowp = pagep.to(tl.int64) * P + (ks + kp) % P
    vt = tl.load(vc_ptr + rowp[:, None] * 128 + h * 64 + d[None, :], mask=mp[:, None], other=0)  # [BK (l), 64]
    vtt = tl.trans(vt)  # [64, BK]
    tl.store(vto_ptr + ((b * 2 + h) * 64 + d).to(tl.int64)[:, None] * S + (k0 + l)[None, :], vtt)


@triton.jit
def _kv_gather_2h(kc_ptr, vc_ptr, pt_ptr, seqlen_ptr, ko_ptr, vto_ptr, npages, S, L, W, P: tl.constexpr, BK: tl.constexpr):
    """Paged FP8 K/V (rows of 2 heads x 64) of request b -> K head-major [B, 2, S, 64] and V^T [B, 2, 64, S] with the
    keys of every 32-key group permuted by pi (so the S accumulator registers form the FP8 A fragment of P V
    directly): V^T[.., d, 32 g + l] = V[32 g + pi(l), d], pi on the bits of l: b4 b1 b3 b2 b0. Both heads per program
    (whole 128-byte cache rows, one page-table read per key; V permuted in registers). Keys >= cache_seqlens[b] are
    zero. Sliding layers (W > 0) copy keys from max(0, ctx - W + 1) on (local index 0). Triggers its programmatic
    dependent (attn_lean) at entry."""
    gdc_launch_dependents()
    b = tl.program_id(0)
    k0 = tl.program_id(1) * BK
    n = tl.load(seqlen_ptr + b)
    ks = tl.maximum(n - L - W + 1, 0) if W > 0 else 0  # sliding layers: copy from the first key any query sees
    kk = k0 + tl.arange(0, BK)  # local key index (absolute key ks + kk)
    c = tl.arange(0, 128)  # (head, d)
    m = kk < n - ks
    page = tl.load(pt_ptr + b * npages + (ks + kk) // P, mask=m, other=0)
    row = page.to(tl.int64) * P + (ks + kk) % P
    kt = tl.load(kc_ptr + row[:, None] * 128 + c[None, :], mask=m[:, None], other=0)  # [BK, 128]
    tl.store(ko_ptr + ((b * 2 + c // 64)[None, :] * S + kk[:, None]).to(tl.int64) * 64 + (c % 64)[None, :], kt)
    vt = tl.load(vc_ptr + row[:, None] * 128 + c[None, :], mask=m[:, None], other=0)  # natural key order
    v6 = tl.reshape(vt, (BK // 32, 2, 2, 2, 2, 2, 128))  # keys as (group, b4, b3, b2, b1, b0)
    vp = tl.reshape(tl.permute(v6, (0, 1, 3, 4, 2, 5, 6)), (BK, 128))  # row l <- row pi(l)
    tl.store(vto_ptr + ((b * 2) * 64 + c).to(tl.int64)[:, None] * S + (k0 + tl.arange(0, BK))[None, :], tl.trans(vp))


# ---------------------------------------------------------------------------------------------------------------------
# Fused q / k prep + window gather (path "fused"; v44). Serves sliding layers on attn_swk with <= PG_MAX_TOKENS tokens
# (turn 1 / turn 4 sliding). One launch, no dependency between its programs: the prep's cost hides under the gather's.
# H200 vs separate prep + gather (v43): turn 1 sliding -9.5 .. -10.8%, turn 4 sliding -4.4 .. -5.0% of the attention
# chain; bitwise-identical outputs. NOTES_a3.md "Panel round 3 ... and v44".
# ---------------------------------------------------------------------------------------------------------------------
@triton.jit
def _prep_gather(qkv_ptr, pos_ptr, loc_ptr, kscale_ptr, vscale_ptr, q8_ptr, kc_ptr, vc_ptr, eps, theta, zero_ptr,
                 kc8_ptr, vc8_ptr, pt_ptr, seqlen_ptr, ko_ptr, ko16_ptr, vto_ptr, npages, S, L, W, G, NBLK, qsc,
                 ROPE: tl.constexpr, SCALED: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, LD: tl.constexpr,
                 P: tl.constexpr, BK: tl.constexpr, QF: tl.constexpr):
    """_qk_prep and _kv_gather_2h's window gather in one launch, with no dependency between its programs (sliding layers
    on attn_swk, 2 KV heads; prefill_a3 2026-10-27). Programs [0, G): request b = pid // NBLK, local keys [k0, k0 + BK):
    context keys (local < nc = n - L - ks) copied from the paged cache as _kv_gather_2h does, zeros past the request's
    keys, and the V^T of this call's new keys (local nc .. n - ks - 1 = tokens b L ..) rebuilt from qkv's v slice by the
    prep's own elementwise bf16 (/ v_scale) -> E4M3 (bytes equal to the cache rows the prep writes; the reference also
    takes the new keys from qkv, not from the cache). Programs [G, G + T): _qk_prep's body for token t = pid - G, which
    also stores its FP8 K pairs (the cache row's bytes) into the head-major copy at the token's local key; program G
    zeroes the route counters. Triggers attention (its programmatic dependent) at entry: attention reads q8, K and V^T
    after griddepcontrol.wait."""
    gdc_launch_dependents()
    pid = tl.program_id(0)
    if pid < G:
        gb = pid // NBLK
        gk0 = (pid % NBLK) * BK
        gn = tl.load(seqlen_ptr + gb)
        gks = tl.maximum(gn - L - W + 1, 0) if W > 0 else 0
        gnc = gn - L - gks  # local index of the first new key
        gne = gn - gks  # local keys of the request
        gkk = gk0 + tl.arange(0, BK)
        gc = tl.arange(0, 128)  # (head, d)
        gmc = gkk < gnc
        gpage = tl.load(pt_ptr + gb * npages + (gks + gkk) // P, mask=gmc, other=0)
        grow = gpage.to(tl.int64) * P + (gks + gkk) % P
        gkt = tl.load(kc8_ptr + grow[:, None] * 128 + gc[None, :], mask=gmc[:, None], other=0)
        tl.store(ko_ptr + ((gb * 2 + gc // 64)[None, :] * S + gkk[:, None]).to(tl.int64) * 64 + (gc % 64)[None, :], gkt,
                 mask=(gmc | (gkk >= gne))[:, None])  # the new keys' K rows are stored by their prep programs
        gvt = tl.load(vc8_ptr + grow[:, None] * 128 + gc[None, :], mask=gmc[:, None], other=0)
        gmn = (gkk >= gnc) & (gkk < gne)
        gw = tl.arange(0, 64)  # (head, pair) words of the token's v slice
        gwv = tl.load(qkv_ptr + (gb * L + gkk - gnc).to(tl.int64)[:, None] * LD + (HQ + HKV) * 32 + gw[None, :],
                      mask=gmn[:, None], other=0)
        gve = (gwv << 16).to(tl.float32, bitcast=True)
        gvo = (gwv & -65536).to(tl.float32, bitcast=True)
        if SCALED:
            gvsc = tl.load(vscale_ptr)
            gve, gvo = gve / gvsc, gvo / gvsc
        gpe = gve.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        gpo = gvo.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        gvt = tl.where(gmn[:, None], tl.reshape(tl.join(gpe, gpo), (BK, 128)), gvt)
        gv6 = tl.reshape(gvt, (BK // 32, 2, 2, 2, 2, 2, 128))  # keys as (group, b4, b3, b2, b1, b0)
        gvp = tl.reshape(tl.permute(gv6, (0, 1, 3, 4, 2, 5, 6)), (BK, 128))  # row l <- row pi(l)
        tl.store(vto_ptr + ((gb * 2) * 64 + gc).to(tl.int64)[:, None] * S + gkk[None, :], tl.trans(gvp))
    else:
        t = pid - G
        if t == 0:
            tl.store(zero_ptr + tl.arange(0, 64), tl.zeros([64], dtype=tl.int32))
        hq = tl.arange(0, HQ)
        hk = tl.arange(0, HKV)
        jj = tl.arange(0, 32)
        i = (jj % 4) * 8 + jj // 4
        row = qkv_ptr + t.to(tl.int64) * LD
        wq = tl.load(row + hq[:, None] * 32 + i[None, :])
        wk = tl.load(row + HQ * 32 + hk[:, None] * 32 + i[None, :])
        qe = (wq << 16).to(tl.float32, bitcast=True)
        qo = (wq & -65536).to(tl.float32, bitcast=True)
        ke = (wk << 16).to(tl.float32, bitcast=True)
        ko = (wk & -65536).to(tl.float32, bitcast=True)
        rq = tl.rsqrt(tl.sum(qe * qe + qo * qo, 1) / 64 + eps)
        rk = tl.rsqrt(tl.sum(ke * ke + ko * ko, 1) / 64 + eps)
        qe = qe * rq[:, None]
        qo = qo * rq[:, None]
        ke = ke * rk[:, None]
        ko = ko * rk[:, None]
        if ROPE:
            pos = tl.load(pos_ptr + t).to(tl.float32)
            inv = tl.exp2(-(2 * i).to(tl.float32) / 64 * tl.log2(theta))
            ang = pos * inv
            c = tl.cos(ang)[None, :]
            s = tl.sin(ang)[None, :]
            qe, qo = qe * c - qo * s, qe * s + qo * c
            ke, ko = ke * c - ko * s, ke * s + ko * c
        if QF:  # the Q fold (f16p8): q x c 2^j, c = scale k_scale log2(e), j from c's bits (as LN_QFOLD_J in the CUDA)
            cf = qsc * tl.load(kscale_ptr) * 1.4426950408889634
            cb = cf.to(tl.int32, bitcast=True)
            if QF == 1:  # c 2^j in [0.707, 1.414)
                jq = 127 - ((cb >> 23) & 0xFF) - ((cb & 0x7FFFFF) >= 0x3504F3).to(tl.int32)
            else:  # [1, 2) (LN_QN12)
                jq = 127 - ((cb >> 23) & 0xFF)
            qsf = (cb + (jq << 23)).to(tl.float32, bitcast=True)
            qe = qe * qsf
            qo = qo * qsf
        q8 = q8_ptr + t.to(tl.int64) * HQ * 32 + hq[:, None] * 32 + i[None, :]
        pq = (qe.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255
              | ((qo.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255) << 8))
        tl.store(q8, pq.to(tl.int16, bitcast=True))
        wv = tl.load(row + (HQ + HKV) * 32 + hk[:, None] * 32 + i[None, :])
        ve = (wv << 16).to(tl.float32, bitcast=True)
        vo = (wv & -65536).to(tl.float32, bitcast=True)
        if SCALED:
            ksc = tl.load(kscale_ptr)
            vsc = tl.load(vscale_ptr)
            ke, ko = ke / ksc, ko / ksc
            ve, vo = ve / vsc, vo / vsc
        loc = tl.load(loc_ptr + t)
        kc = kc_ptr + loc * (HKV * 32) + hk[:, None] * 32 + i[None, :]
        vc = vc_ptr + loc * (HKV * 32) + hk[:, None] * 32 + i[None, :]
        pk = (ke.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255
              | ((ko.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255) << 8))
        pv = (ve.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255
              | ((vo.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint16) & 255) << 8))
        tl.store(kc, pk.to(tl.int16, bitcast=True))
        tl.store(vc, pv.to(tl.int16, bitcast=True))
        bq = t // L
        nq = tl.load(seqlen_ptr + bq)
        ksq = tl.maximum(nq - L - W + 1, 0) if W > 0 else 0
        lk = nq - L + (t - bq * L) - ksq  # the token's local key index in the window copy
        tl.store(ko16_ptr + ((bq * HKV + hk[:, None]) * S + lk).to(tl.int64) * 32 + i[None, :], pk.to(tl.int16, bitcast=True))


PG_BK = 32  # _prep_gather: keys per gather program (2 warps; BK 64 at 2 warps took 136 registers)
PG_MAX_TOKENS = 8192  # sliding layers on attn_swk with at most this many tokens take the fused launch


# ---------------------------------------------------------------------------------------------------------------------
# Merge of attn_lean's key splits (path "lean" with splits: few-tile full and sliding shapes). PDL dependent of attn_lean.
# ---------------------------------------------------------------------------------------------------------------------
@triton.jit
def _lean_merge(po_ptr, pml_ptr, vs_ptr, gate_ptr, ld_gate, out_ptr, R, NS: tl.constexpr):
    """Merge the key splits of one token (16 heads x 64): weights l_i 2^(m_i - M) on the per-split O / l, x v_scale,
    per-head RMSNorm (eps 1e-5) x sigmoid(gate) -> bf16 [T, 1024]. Programmatic dependent of attn_lean: waits for it."""
    gdc_wait()
    t = tl.program_id(0)
    hd = tl.arange(0, 16)
    d = tl.arange(0, 64)
    rows = t * 16 + hd
    M = tl.full([16], -float("inf"), tl.float32)
    for s in tl.static_range(NS):
        M = tl.maximum(M, tl.load(pml_ptr + (s * R + rows) * 2))
    acc = tl.zeros([16, 64], tl.float32)
    wsum = tl.zeros([16], tl.float32)
    for s in tl.static_range(NS):
        m = tl.load(pml_ptr + (s * R + rows) * 2)
        l = tl.load(pml_ptr + (s * R + rows) * 2 + 1)
        wgt = tl.where(m == -float("inf"), 0.0, l * tl.exp2(m - M))
        o = tl.load(po_ptr + (s * R + rows).to(tl.int64)[:, None] * 64 + d[None, :]).to(tl.float32)
        acc += o * wgt[:, None]
        wsum += wgt
    o = acc / wsum[:, None] * tl.load(vs_ptr)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + 1e-5)[:, None]
    g = tl.load(gate_ptr + t.to(tl.int64) * ld_gate + hd[:, None] * 64 + d[None, :]).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * 1024 + hd[:, None] * 64 + d[None, :], (o * tl.sigmoid(g)).to(tl.bfloat16))


# ---------------------------------------------------------------------------------------------------------------------
# Planners: attn_lean key splits, attn_swk work plans, the attn_swk / attn_lean boundary.
# ---------------------------------------------------------------------------------------------------------------------
LEAN_TOK = 24  # query tokens per CTA tile (3 consumer warpgroups x 8 tokens x 8 q heads per kv head)


_LEAN_SPLITS = {}


def _lean_splits(batch, length, keys, window, nsm):
    """Key splits for attn_lean from the shape only (memoized per shape): greedy dispatch of the CTAs, longest first as
    the kernel orders them, onto nsm SMs (~2 us per CTA + ~1.04 us per 128-key block, H200), plus the merge
    (~6 us + (0.6 ns per split + 1 ns) per token). Causal query blocks hold different key counts, so whole waves
    alone mispredict (16K x ctx 0: 1 split, not 2)."""
    key = (batch, length, keys, window, nsm)
    if key not in _LEAN_SPLITS:
        ctx = keys - length
        kst = max(0, ctx - window + 1) if window else 0
        works = []
        for qb in range(-(-length // LEAN_TOK) - 1, -1, -1):
            t0, tl = qb * LEAN_TOK, min(length, qb * LEAN_TOK + LEAN_TOK) - 1
            lo = max(0, ctx + t0 - window + 1 - kst) // 128 if window else 0
            works.append((ctx + tl + 1 - kst + 127) // 128 - lo)
        best = None
        for ns in range(1, 9):
            heap = [0.0] * nsm
            for w in works:
                for _ in range(batch * 2):
                    for sp in range(ns):
                        heapq.heapreplace(heap, heap[0] + 2.0 + 1.04 * (w * (sp + 1) // ns - w * sp // ns))
            cost = max(heap) + (6.0 + batch * length * (0.6 * ns + 1.0) * 1e-3 if ns > 1 else 0.0)
            if best is None or cost < best[0]:
                best = (cost, ns)
        _LEAN_SPLITS[key] = best[1]
    return _LEAN_SPLITS[key]


SWK_OVH, SWK_MRG, SWK_WRT = 6, 2, 3  # attn_swk plan costs (units: 2 per full 128-key block): per piece, per merge,
                                     # per partial write (fitted)
# full layers only (window >= 2^30; sliding plans unchanged): per partial the merging piece reads (one after another
# on one SM), per-piece cost by shape size, stream-K also with fewer CTAs (x nsm), k-way splits up to nsm // tiles
SWK_F_MRGP, SWK_F_OVH_BIG, SWK_F_OVH_SMALL, SWK_F_BIG_TILES = 1.0, 8, 5, 1000
SWK_F_CFRACS = (.875, .75, .625, .5, .375, .25, .1875, .125)
# full layers with >= SWK_Q_MIN_TILES x nsm q-tiles: a longest-first queue of whole tiles (attn_swk<true, true>) when its
# list-schedule makespan is <= the best static plan's (1 + SWK_Q_SLACK when the cheapest tile is <= SWK_Q_TAIL x the
# makespan: small tiles at the queue's end absorb the per-call noise a static plan cannot). H200 vs the static plan:
# 16K x 0 -1.4 .. -1.8%, 8K x 0 -2.5%, 12K x 0 -2%, 2 x 8K x 0 -2.7%, 4 x 4K x 0 -5.5%, 16K x 1K -0.6%; 16K x 4K / 8K
# and 8 x 753 x 8000 stay static (forced queue +0.5 / +1.8 / +1.4%)
SWK_Q_MIN_TILES, SWK_Q_SLACK, SWK_Q_TAIL, SWK_Q_BIT = 1.5, 0.01, 0.03, 512
SWK_IDLE_W = {3: 1.0, 2: 0.9, 1: 0.8}  # block cost of a q-tile by its warpgroups with rows (the others idle; fitted)
# sliding pair plans (every tile split: merger 2k [f, 0, f, i, 1], writer 2k + 1 [f, i, f + 1, 0, 0]) run as 2-CTA
# clusters (attn_swk<false, false, true>, nm bit 10 on every row: the partial hand-off through the merger's shared
# memory); a pair whose tile has a full window under the plan's context (ce + t0 >= W - 1) is re-cut tail-first
# (nm bit 8: the merger takes blocks 0 .. i - 1 + the tail, the writer i .. n - 1, i = round((2n - 1) / 4)) when
# 1 <= i <= n - 1. H200 (dev/a3/lean_swkclt2.py): turn 1 sliding -4.0 .. -4.8%, 1 x 600 / 700 x 80K -4 .. -5.4%
SWK_CLP_BIT, SWK_TF_BIT, SWK_CLP_MAXW = 1024, 256, 4096
_SWK_PLANS = {}


def _swk_nfull(ctx, t0, tl, W):
    """Full 128-key blocks of a q-tile in attn_swk's end-aligned geometry (local keys from max(0, ctx - W + 1))."""
    kst = max(0, ctx - W + 1)
    lo = max(0, ctx + t0 - W + 1 - kst)
    hs = ((ctx + tl + 1 - kst + 31) & ~31) - 64
    return -(-(hs - lo) // 128) if hs > lo else 0


def _swk_clp(plan, ce, length, window):
    """A sliding pair plan -> its CLP form (bit SWK_CLP_BIT on every row; guarded tail-first re-cut per pair, bit
    SWK_TF_BIT on both rows); any other plan unchanged."""
    C = len(plan) // 5
    if window > SWK_CLP_MAXW or C < 2 or C % 2:
        return plan
    for c in range(0, C, 2):
        m, w = plan[5 * c:5 * c + 5], plan[5 * c + 5:5 * c + 10]
        if not (m[0] == m[2] and m[1] == 0 and m[3] > 0 and (m[4] & 255) == 1 and
                w[0] == m[0] and w[1] == m[3] and w[2] == m[0] + 1 and w[3] == 0 and (w[4] & 255) == 0):
            return plan
    plan = list(plan)
    nqb = -(-length // LEAN_TOK)
    for c in range(0, C, 2):
        t0 = (plan[5 * c] % nqb) * LEAN_TOK
        n = _swk_nfull(ce, t0, min(length, t0 + LEAN_TOK) - 1, window)
        i = min(n - 1, max(1, round((2 * n - 1) / 2 / 2)))
        if ce + t0 >= window - 1 and 1 <= i <= n - 1:
            plan[5 * c + 3] = i
            plan[5 * c + 6] = i
            plan[5 * c + 4] |= SWK_TF_BIT
            plan[5 * c + 9] |= SWK_TF_BIT
    return [x | SWK_CLP_BIT if j % 5 == 4 else x for j, x in enumerate(plan)]


def _swk_plan(batch, heads, length, keys, window, nsm):
    """attn_swk work plan from the shape only (memoized): (ce, flat [fA, iA, fB, iB, nm] per CTA). Tiles f = (b, h,
    24-token q-tile) in sequence order; tile f costs 2 units per full block + 1 for its half block (x SWK_IDLE_W for a
    partial q-tile with idle warpgroups), plus SWK_OVH per piece, SWK_WRT per partial write and SWK_MRG per merge (full
    layers: + SWK_F_MRGP per partial read); a tile's first part (its CTA's last piece) merges only after its own blocks
    and after the CTAs writing the tile's later parts have finished. Candidates: whole tiles (contiguous ranges, max
    cost minimized), every tile split in k parts (few tiles; the first part w units longer per later part, w = 0 .. 6,
    as the later parts also write partials), stream-K over C = min(nsm, total units // (SWK_OVH + 4)) equal-unit ranges
    cut at block boundaries (full layers: also nsm x SWK_F_CFRACS CTAs); the lowest estimated makespan wins. Then: full
    layers with >= SWK_Q_MIN_TILES x nsm tiles take the DYN tile queue when its list schedule is no worse; sliding plans
    go through _swk_clp (2-CTA pairs). The kernel maps planned full-block offsets to actual ones
    (i * nfull_act / nfull_planned)."""
    key = (batch, heads, length, keys, window, nsm)
    if key in _SWK_PLANS:
        return _SWK_PLANS[key]
    ovh, mrg = SWK_OVH, SWK_MRG
    full = window >= 1 << 30
    mrgp, cfracs, kmax = (SWK_F_MRGP, SWK_F_CFRACS, nsm) if full else (0.0, (), 4)
    if full:
        ovh = SWK_F_OVH_BIG if -(-length // LEAN_TOK) * batch * heads >= SWK_F_BIG_TILES else SWK_F_OVH_SMALL
    ce = keys - length
    nqb = -(-length // LEAN_TOK)
    nfe = [_swk_nfull(ce, qt * LEAN_TOK, min(length, qt * LEAN_TOK + LEAN_TOK) - 1, window) for qt in range(nqb)]
    F = nqb * batch * heads
    wq = [SWK_IDLE_W[-(-(min(length, qt * LEAN_TOK + LEAN_TOK) - qt * LEAN_TOK) // 8)] for qt in range(nqb)]
    units = [wq[f % nqb] * (2 * nfe[f % nqb] + 1) for f in range(F)]

    def makespan(cuts):
        wfin, nw = {}, {}  # tile -> latest finish of a CTA writing one of its later parts (always that CTA's first piece)
        for c in range(len(cuts) - 1):
            (fa, ia), (fb, ib) = cuts[c], cuts[c + 1]
            if ia > 0 and (fa < fb or ib > 0):
                n = nfe[fa % nqb]
                e0 = ib if (fa == fb and ib > 0) else n + 1
                t = ovh + wq[fa % nqb] * (2 * (min(e0, n) - min(ia, n)) + (1 if e0 == n + 1 else 0)) + SWK_WRT
                wfin[fa] = max(wfin.get(fa, 0.0), t)
                nw[fa] = nw.get(fa, 0) + 1
        worst = 0.0
        for c in range(len(cuts) - 1):
            (fa, ia), (fb, ib) = cuts[c], cuts[c + 1]
            tot = 0.0
            for f in range(fa, fb + 1 if ib > 0 else fb):
                n = nfe[f % nqb]
                s0 = ia if f == fa else 0
                e0 = ib if (f == fb and ib > 0) else n + 1
                tot += (ovh + wq[f % nqb] * (2 * (min(e0, n) - min(s0, n)) + (1 if e0 == n + 1 else 0))
                        + (SWK_WRT if s0 > 0 else 0))
                if s0 == 0 and e0 < n + 1:
                    tot = max(tot, wfin.get(f, 0.0)) + mrg + mrgp * nw.get(f, 0)
            worst = max(worst, tot)
        return worst

    cands = []
    cost = [u + ovh for u in units]  # whole tiles

    def fill(bound):
        st, acc = [0], 0.0
        for i, x in enumerate(cost):
            if acc + x > bound and acc > 0:
                st.append(i)
                acc = 0.0
            acc += x
        return st

    lo_b, hi_b = max(cost), sum(cost)
    for _ in range(50):
        mid = (lo_b + hi_b) / 2
        if len(fill(mid)) <= nsm:
            hi_b = mid
        else:
            lo_b = mid
    cands.append([(f, 0) for f in fill(hi_b)] + [(F, 0)])
    for k in range(2, kmax + 1):  # every tile in k parts
        if k * F > nsm:
            break
        for w in range(7):
            cuts = []
            for f in range(F):
                n, uq = nfe[f % nqb], wq[f % nqb]
                cuts.append((f, 0))
                prev = 0
                for j in range(1, k):
                    i = min(n, max(prev + 1, round((j * (2 * n + 1 + (k - 1) * w / uq) / k - (j - 1) * w / uq) / 2)))
                    if prev < i <= n:
                        cuts.append((f, i))
                        prev = i
            cands.append(cuts + [(F, 0)])
    starts, pos = [], 0  # stream-K: a tile's units are ovh / 2, 2 per full block, 1, ovh / 2
    for f in range(F):
        starts.append(pos)
        pos += units[f] + ovh
    C = max(1, min(nsm, int(pos // (ovh + 4))))

    def cut(target):
        lo_f, hi_f = 0, F - 1
        while lo_f < hi_f:
            mid = (lo_f + hi_f + 1) // 2
            if starts[mid] <= target:
                lo_f = mid
            else:
                hi_f = mid - 1
        f = lo_f
        best = (abs(starts[f] - target), f, 0)
        for i in range(1, nfe[f % nqb] + 1):
            best = min(best, (abs(starts[f] + ovh / 2 + 2 * wq[f % nqb] * i - target), f, i))
        best = min(best, (abs(starts[f + 1] - target), f + 1, 0) if f + 1 < F else (abs(pos - target), F, 0))
        return best[1], best[2]

    C0 = C
    for C in [C0] + sorted({int(nsm * fr) for fr in cfracs if F <= int(nsm * fr) < C0}, reverse=True):
        cuts = [(0, 0)] + [cut(pos * c / C) for c in range(1, C)] + [(F, 0)]
        cands.append([cuts[0]] + [cu for j, cu in enumerate(cuts[1:], 1) if cu > cuts[j - 1]])
    best = min(cands, key=makespan)
    if full and F >= SWK_Q_MIN_TILES * nsm:  # the tile queue: longest first (q-tile nqb - 1 - n / (B H), (b, h) = n % (B H))
        BH = batch * heads
        order = [(n % BH) * nqb + (nqb - 1 - n // BH) for n in range(F)]
        tc = [wq[f % nqb] * (2 * nfe[f % nqb] + 1) + ovh for f in order]
        q = [(tc[c], c) for c in range(nsm)]
        heapq.heapify(q)
        for x in tc[nsm:]:
            heapq.heapreplace(q, (q[0][0] + x, q[0][1]))
        lpt = max(t for t, _ in q)
        slack = SWK_Q_SLACK if min(tc) <= SWK_Q_TAIL * lpt else 0.0
        if lpt <= makespan(best) * (1 + slack):
            plan = []
            for c in range(nsm):
                plan += [order[c], 0, order[c] + 1, 0, SWK_Q_BIT]
            _SWK_PLANS[key] = (ce, plan)
            return _SWK_PLANS[key]
    plan = []
    for c in range(len(best) - 1):
        (fa, ia), (fb, ib) = best[c], best[c + 1]
        nm = 0
        if ib > 0:
            k = c + 1
            while k < len(best) - 1 and best[k][0] == fb:
                nm += 1
                k += 1
        plan += [fa, ia, fb, ib, nm]
    if not full:  # sliding pair plans: 2-CTA clusters (+ tail-first cuts)
        plan = _swk_clp(plan, ce, length, window)
    _SWK_PLANS[key] = (ce, plan)
    return _SWK_PLANS[key]


def _use_swk(batch, length, keys, window, nsm):
    """attn_swk for sliding layers: every ramp-up chunk (context < window - 1; A/B vs attn_lean + key splits: 1 x 50 x 0
    -12%, 1 x 300 x 0 -6%, 2 x 1024 x 0 -6.5%, 1 x 3000 x 0 -6%, 1 x 4096 x 0 -9%, 1 x 6000 x 1000 -15%, 1 x 8192 x 0
    -11%, 4 x 300 x 500 -4%, 3 x 500 x 1500 -1.4%, 1 x 2048 x 0 +1.5..2.3%) and full windows with >= 20 q-tiles (2 x 120 x
    80K -2.5%, 1 x 250 x 80K -2.3%, 1 x 350 x 80K -6%, 1 x 500 x 80K -6%, turn 1 -9%, turn 4 -12%, 16K x 32K -20%);
    attn_lean + key splits + merge for full windows with fewer tiles (1 x 200 x 80K: 18 tiles, +7% for attn_swk).
    Full layers (window 0: attn_swk with a 2^30 window): attn_swk except fewer than 24 q-tiles with a context under
    25K that attn_lean splits (v36 A/B: 2 x 100 x 1000 +11%, 1 x 50 x 5000 +34% for attn_swk); H200 chain vs attn_lean + splits
    + merge: turn 1 -3%, turn 4 -3%, 16K x 0 -2%, 16K x 32K -4%, 16K x 64K -2.5% (before the idle warpgroups)."""
    tiles = -(-length // LEAN_TOK) * batch * 2
    if window == 0:  # full layers: attn_lean + key splits keeps few-tile shapes of a middling context, where its splits
        return not (tiles < 24 and keys - length < 25000 and _lean_splits(batch, length, keys, 0, nsm) >= 2)
    return keys - length < window - 1 or tiles >= 20


SWK_FULL_W = 1 << 30  # full layers on attn_swk: a window longer than any context


# ---------------------------------------------------------------------------------------------------------------------
# Host paths and the dispatcher
# ---------------------------------------------------------------------------------------------------------------------
def _route(cfg, npg, nsm):
    """The path table above: "fused", "swk" or "lean"."""
    batch, length, tokens, window = cfg["batch"], cfg["q_len"], cfg["tokens"], cfg["window"]
    if not _use_swk(batch, length, npg * cfg["page_size"], window, nsm):
        return "lean"
    if 0 < window <= 4096 and tokens <= PG_MAX_TOKENS:
        return "fused"
    return "swk"


def _copy_len(cfg, npg):
    """Keys in the head-major K / V^T copies, padded to 128 (sliding layers: from the first key any query sees)."""
    keys = min(npg * cfg["page_size"], cfg["window"] - 1 + cfg["q_len"]) if cfg["window"] else npg * cfg["page_size"]
    return (keys + 127) // 128 * 128


def _prep_args(qkv, q8, data, cfg):
    """Arguments of the Triton prep code inside _prep_gather (int32 / int16 views: one bf16 pair per load, one FP8 pair
    per store)."""
    pargs = (qkv.view(torch.int32), data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"],
             q8.view(torch.int16), data["k_cache"].view(torch.int16), data["v_cache"].view(torch.int16), RMS_EPS,
             cfg["rope_theta"] or 1.0)
    pkw = dict(ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, HQ=16, HKV=2, LD=qkv.stride(0) // 2)
    return pargs, pkw


def _prep_gather_launch(qkv, q8, data, state, spad, qf):
    """Path "fused": q / k prep + cache write and the window's K / V^T copies in one launch (qf: the Q fold, _qfold)."""
    cfg = data["config"]
    batch, length, tokens, window = cfg["batch"], cfg["q_len"], cfg["tokens"], cfg["window"]
    P = cfg["page_size"]
    npg = data["page_table"].shape[1]
    pargs, pkw = _prep_args(qkv, q8, data, cfg)
    khm = torch.empty((batch, 2, spad, 64), dtype=torch.uint8, device=qkv.device)
    vt = torch.empty((batch, 2, 64, spad), dtype=torch.uint8, device=qkv.device)
    nblk = spad // PG_BK
    _prep_gather[(batch * nblk + tokens,)](*pargs, state["route_state"], data["k_cache"].view(torch.uint8),
                                           data["v_cache"].view(torch.uint8), data["page_table"], data["cache_seqlens"],
                                           khm, khm.view(torch.int16), vt, npg, spad, length, window, batch * nblk, nblk,
                                           cfg["sm_scale"] * cfg["qk_scale_factor"], **pkw, P=P, BK=PG_BK, QF=qf,
                                           num_warps=2)
    return khm, vt


def _qk_prep_launch(qkv, q8, data, state, qf):
    """Paths "swk" / "lean": the CUDA q / k prep (pf::qkp::qk_prep, one warp per token; qk_prep.cuh): per-head RMSNorm,
    RoPE (sliding layers), q -> FP8 (qf: x c 2^j first, _qfold), k / v -> FP8 cache rows; zeroes this call's MoE route
    counters."""
    cfg = data["config"]
    pos, loc = data["positions"], data["cache_loc"]
    assert (qkv.stride(0) % 8 == 0 and qkv.data_ptr() % 16 == 0 and loc.dtype == torch.int64
            and pos.dtype in (torch.int32, torch.int64) and pos.is_contiguous() and loc.is_contiguous())
    state["ext"].pf_qk_prep(qkv, pos, loc, data["k_scale"], data["v_scale"], q8, data["k_cache"], data["v_cache"], RMS_EPS,
                            cfg["rope_theta"] or 1.0, state["route_state"], bool(cfg["rope_theta"]), cfg["kv_scale"] != 1.0,
                            cfg["sm_scale"] * cfg["qk_scale_factor"] if qf else 0.0)


def _gather(data, spad, dev):
    """Paths "swk" / "lean": K / V^T copies from the paged cache."""
    cfg = data["config"]
    batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    P = cfg["page_size"]
    npg = data["page_table"].shape[1]
    khm = torch.empty((batch, 2, spad, 64), dtype=torch.uint8, device=dev)
    vt = torch.empty((batch, 2, 64, spad), dtype=torch.uint8, device=dev)
    gargs = (data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
             data["cache_seqlens"], khm, vt, npg, spad, length, window)
    if window or spad >= 16384:  # both heads per program (H200: faster on long full copies and on the window copies)
        bk = 64 if window else 128
        _kv_gather_2h[(batch, spad // bk)](*gargs, P=P, BK=bk, num_warps=4 if window else 8)
    else:  # short full copies: one head per program (twice the programs)
        _kv_gather_t[(batch, 2, spad // 128)](*gargs, P=P, BK=128, num_warps=4)
    return khm, vt


def _run_swk(q8, gate, khm, vt, spad, data, state):
    """attn_swk (attn_swk.cuh): persistent stream-Q / stream-K, in-kernel ordered merge, output RMSNorm x sigmoid(gate)."""
    cfg = data["config"]
    batch, length, tokens, window = cfg["batch"], cfg["q_len"], cfg["tokens"], cfg["window"]
    npg = data["page_table"].shape[1]
    win = window if window else SWK_FULL_W
    ce, plan = _swk_plan(batch, 2, length, npg * cfg["page_size"], win, state["nsm"])
    o = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=q8.device)
    part = torch.empty(len(plan) // 5 * 38 * 384, dtype=torch.float32, device=q8.device)
    state["ext"].pf_attn_swk(q8, khm, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, o, part,
                             state["swk_flag"], batch, 2, length, spad, cfg["sm_scale"] * cfg["qk_scale_factor"],
                             win, ce, plan)
    return o


def _run_lean(q8, gate, khm, vt, spad, data, state):
    """attn_lean (attn_lean.cuh) with key splits from _lean_splits; the splits' partials merged by _lean_merge."""
    cfg = data["config"]
    batch, length, tokens, window = cfg["batch"], cfg["q_len"], cfg["tokens"], cfg["window"]
    npg = data["page_table"].shape[1]
    dev = q8.device
    ns = _lean_splits(batch, length, npg * cfg["page_size"], window, state["nsm"])
    o = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    po = torch.empty((ns, tokens * 16, 64) if ns > 1 else (1,), dtype=torch.bfloat16, device=dev)
    pml = torch.empty((ns, tokens * 16, 2) if ns > 1 else (1,), dtype=torch.float32, device=dev)
    state["ext"].pf_attn_lean(q8, khm, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, o, batch,
                              length, spad, cfg["sm_scale"] * cfg["qk_scale_factor"], ns, po, pml, window)
    if ns > 1:
        _lean_merge[(tokens,)](po, pml, data["v_scale"], gate, gate.stride(0), o, tokens * 16, NS=ns, num_warps=4,
                               launch_pdl=True)
    return o


def _qfold(path, cfg, npg, state):
    """This launch's Q fold: 0 = the stock q8; 1 / 2 = q x c 2^j with c 2^j in [0.707, 1.414) / [1, 2). From the CUDA
    build's pf_attn_qfold() bits (cached in state): 1 attn_swk non-CLP, 2 attn_swk CLP, 4 attn_lean, 8 [1, 2)."""
    m = state.get("qfold")
    if m is None:
        m = state["qfold"] = int(state["ext"].pf_attn_qfold())
    if path == "lean":
        bit = 4
    else:
        win = cfg["window"] if cfg["window"] else SWK_FULL_W
        _, plan = _swk_plan(cfg["batch"], 2, cfg["q_len"], npg * cfg["page_size"], win, state["nsm"])
        bit = 2 if plan[4] & SWK_CLP_BIT else 1
    return 0 if not m & bit else 2 if m & 8 else 1


def _attention(qkv, data, state):
    """The layer's attention: qkv [T, 16 x 64 q | 2 x 64 k | 2 x 64 v | 1024 gate] bf16 -> bf16 [T, 1024] (attention
    output with the per-head RMSNorm x sigmoid(gate) applied); writes this call's K / V rows into the paged cache."""
    cfg = data["config"]
    assert (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (16, 2, 64)
    assert qkv.stride(1) == 1 and qkv.stride(0) % 2 == 0 and qkv.data_ptr() % 4 == 0
    assert data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    tokens = cfg["tokens"]
    npg = data["page_table"].shape[1]
    gate = qkv[:, 16 * 64 + 2 * 2 * 64:]
    q8 = torch.empty((tokens, 16, 64), dtype=FP8, device=qkv.device)
    spad = _copy_len(cfg, npg)
    path = _route(cfg, npg, state["nsm"])
    qf = _qfold(path, cfg, npg, state)
    if path == "fused":
        khm, vt = _prep_gather_launch(qkv, q8, data, state, spad, qf)
    else:
        _qk_prep_launch(qkv, q8, data, state, qf)
        khm, vt = _gather(data, spad, qkv.device)
    if path == "lean":
        return _run_lean(q8, gate, khm, vt, spad, data, state)
    return _run_swk(q8, gate, khm, vt, spad, data, state)
# ---- end of attention ----------------------------------------------------------------------------------------------


# ---- the routed experts (host side): route_scatter -> moe_gemm (fused GEMM1 + GEMM2) -> post_sum, see moe/*.cuh ----
def _experts(pool, topk_weights, topk_ids, local_start, state, pb=None):
    """pool: pooler output [T, >= 4096] fp32, or with pb the BF16 pool columns + the last fp32 ones (>= 8192 tokens; the
    pre-expert norm is applied in the scatter); route_topk ran before and counted this call's local routes into
    route_state[0, 32). Returns the expert output bf16 [T, 4096] (post-expert norm and top-k weights applied)."""
    T = pool.shape[0]
    dev = pool.device
    ext = state["ext"]
    nr = T * TOP_K
    maxblocks = nr // 128 + LOCAL_EXPERTS
    # one tile list for the fused GEMM launch: GEMM1 tiles, then GEMM2 tiles (each waits for its block's GEMM1 tiles)
    tiles = torch.empty((maxblocks * 96, 4), dtype=torch.int32, device=dev)  # <= 32 + 64 tiles per block
    # per block: GEMM1 warpgroup epilogues finished; then (done2) GEMM2 tiles finished, which post_sum waits for
    done = torch.empty(2 * maxblocks, dtype=torch.int32, device=dev)
    counts = torch.empty(8, dtype=torch.int32, device=dev)  # [0] tiles, [1] GEMM1 tiles, [4] tile claim counter
    pos = torch.empty(nr, dtype=torch.int32, device=dev)
    ss = torch.empty(nr, dtype=torch.float32, device=dev)
    xp = torch.empty((nr, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((nr, D_EXPERT), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    rs = state["route_state"]  # [0, 32) this call's route counts (_route_topk), [32, 64) fill counters
    pbt = pb if pb is not None else pool.new_empty(0, dtype=torch.bfloat16)
    nsms = _narrow_sms(T, state["nsm"])  # narrow engine SMs (consts.py; 0 = one moe_gemm launch for every tile)
    ext.pf_route_scatter(pool, pool.stride(0), state["pre_expert_w"], topk_ids, local_start, rs, pos, xp, ss, RMS_EPS,
                         tiles, counts, done, pbt, POOL_SPLIT, int(nsms > 0))
    y = xp  # GEMM2 output reuses the gathered-input buffer (a block's rows are rewritten only after its GEMM1)
    ext.pf_moe_fused(state["fast"], T >= HEPI_MIN_TOKENS, xp, inter, y, state["w13p"], state["w2p"], state["gs13"],
                     state["gs2"], tiles, counts, state["gscale"], state["nsm"], ss, state["post_expert_w"], done, nsms,
                     1)  # 1: wide CTAs also take narrow tiles
    ext.pf_post_sum(y, pos, topk_weights, ss, state["post_expert_w"], out, POST_NORM_EPS, topk_ids, local_start, rs, done)
    return out


# ---- prepare() and the layer's ONE dispatcher, kernel_fn() ----
def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def prepare(weights):
    """Untimed, once per weight set: builds the extension, relays the NVFP4 experts (lossless repack), folds norm
    weights to (1 + w), splits the fp32 router into a BF16 hi + lo pair, allocates the per-call state."""
    device = weights["qkv_gate"].device
    ext = _ext()
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    res1, res2 = _residual(weights["attn_residual_gate"]), _residual(weights["ffn_residual_gate"])
    fast = scales_fast(weights["w13_sf"]) and scales_fast(weights["w2_sf"])
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        # pooler and router in one GEMM: [pooler; router hi; router lo] (the router's FP32 weight as a BF16 hi + lo
        # pair, FP32 accumulation, as SGLang above 8 tokens)
        "pool_router": torch.cat((weights["pooler"], hi, lo)).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        # norm-residual boundaries: stream = alpha * stream + beta * branch; norm weights as (1 + w)
        "res1": [x.view(-1).float().contiguous() for x in (res1._alpha, res1._beta)],
        "res2": [x.view(-1).float().contiguous() for x in (res2._alpha, res2._beta)],
        "pre_ffn_w": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "post_ffn_w": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "next_pre_attn_w": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "pre_expert_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "post_expert_w": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "w13p": pack_all(weights["w13"], weights["w13_sf"], 13),
        "w2p": pack_all(weights["w2"], weights["w2_sf"], 2),
        "gs13": weights["w13_gs"].float().contiguous(),
        "gs2": weights["w2_gs"].float().contiguous(),
        "fast": fast,
        "gscale": 256.0 if fast else float(2 ** 19),
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
        "swk_flag": torch.zeros(168, dtype=torch.int32, device=device),  # attention (attn_swk): partials [160], queue [2]
        # [0, 32) this call's local route counts, [32, 64) scatter fill counters (both zeroed by the attention's QK prep
        # at the start of every call), [128, 192) expert offsets / first blocks for post_sum
        "route_state": torch.zeros(128 + 32 * 32, dtype=torch.int32, device=device),
        "lt_ws": torch.empty(32 << 20, dtype=torch.uint8, device=device),  # cublasLt workspace (unused: wsmax 0)
        # bandfuse: per-m-block tile counts + the boundary's row queue (zeroed by bnd::attn_boundary earlier in each
        # call that uses them), room for 65536 tokens
        "bf_work": torch.zeros(256 + 2, dtype=torch.int32, device=device),
        "bf_none": torch.zeros(0, dtype=torch.int32, device=device),
        "ext": ext,
    }
    _q_prepare(device)  # QuACK's cached cluster occupancy for the one-wave test (gemm/quack_gemm.py)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    """One decoder layer at prefill: returns (next_attn_input bf16, stream2 fp32, topk_ids int32).

    Shape -> path (T = tokens; owner in brackets; every row is one launch unless noted):
      qkv GEMM        T < 640 SGLang dispatch (cuBLAS) | >= 640 cublasLt, no workspace                  [a2, dense.py]
      attention       QK prep (q -> FP8, RoPE, K / V cache rows) + gather + attn_lean / attn_swk by shape
                      (its own plan tables), output RMSNorm x sigmoid(gate)                             [a3, _attention]
      o GEMM          < 640 cuBLAS | 640 .. 8191 cublasLt no workspace | >= 8192 cublasLt tile 201    [a2, dense.py]
                      (640 .. 1023 where a QuACK tile runs one full wave; 2560 .. 4095: QuACK)       [quack_gemm.py]
      attn boundary   bnd::attn_boundary | 544 .. 8191 attn_boundary_smv | >= 8192 attn_boundary_pers      [bnd/]
      pool + router   < 8192 one fp32 GEMM [T, 4608] | >= 8192 BF16 [T, 4032] + fp32 [T, 576]          [a2, dense.py]
                      (640 .. 1023 where a QuACK tile runs one full wave: QuACK)                     [quack_gemm.py]
      top-k           pf::route_topk (counts the local routes)                                           [a2, moe/]
      experts         pf::route_scatter -> pf::moe_gemm (persistent) -> pf::post_sum (PDL over its tail) [a2, moe/]
                      (< 1024: <= 8-token blocks' GEMM1 tiles interleaved in the list; >= HEPI_MIN_TOKENS:
                      wide tiles' copy-out by the producer warpgroup's helper warps, moe_gemm<FAST, HEPI>)   [moe/]
      unpooler        <= 8 sliced 1024 rows | < 640 cuBLAS | 640 .. 8191 cublasLt                      [a2, dense.py]
                      (640 .. 1023 where a QuACK tile runs one full wave: QuACK)                     [quack_gemm.py]
      ffn boundary    bnd::ffn_boundary | 576 .. 1023 ffn_boundary_smv                                   [bnd/]
      unpooler + ffn boundary, >= 8192: one kernel, DeepGEMM's tiles on a row-band raster with the
                      boundary under it (no tail kernel: BF_TAIL_GRID 0, tail mode)          [a2, gemm/bandfuse.py]
    """
    tokens = data["config"]["tokens"]
    dense = state["dense"]
    qkv = _dense(data["attn_input"], dense["qkv_gate"], state)
    o = _attention(qkv, data, state)
    attn_output = _qgemm("o", o, dense["o"])  # QuACK near 753 / 3012 rows (gemm/quack_gemm.py), else:
    if attn_output is None:
        attn_output = _dense(o, dense["o"], state, tile=201 if tokens >= 8192 else -1)

    # attention boundary: stream1 = a1 * stream + b1 * rms(attn_output); ffn_input = rms(stream1) * w (bf16). stream1
    # is not written: the FFN boundary recomputes it from (stream, attn_output, per-row rsqrt r1)
    stream = data["stream"]
    ffn_input = torch.empty_like(attn_output)
    r1 = torch.empty(tokens, dtype=torch.float32, device=stream.device)
    ext = state["ext"]
    ext.pf_attn_boundary(stream, attn_output, *state["res1"], state["pre_ffn_w"], ffn_input, r1, POST_NORM_EPS,
                         RMS_EPS, state["bf_work"] if tokens >= BF_MIN_TOKENS else state["bf_none"])

    pb, pr, roff = _pool_router(ffn_input, state)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=pr.device)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=pr.device)
    ext.pf_route_topk(pr, pr.stride(0), roff, roff + N_EXPERTS, state["router_bias"], topk_ids, topk_weights,
                      0.1767766952966369, 1e-15, state["route_state"], data["local_start"])
    expert_output = _experts(pr, topk_weights, topk_ids, data["local_start"], state, pb)
    if tokens >= BF_MIN_TOKENS:  # unpooler + FFN boundary in one kernel (gemm/bandfuse.py)
        next_attn_input, stream2 = _unpool_ffn(expert_output, stream, attn_output, r1, state)
        return next_attn_input, stream2, topk_ids
    ffn_output = _unpool(expert_output, state)

    # FFN boundary: stream2 = a2 * stream1 + b2 * rms(ffn_output * w_post); next_attn_input = rms(stream2) * w
    stream2 = torch.empty_like(stream)
    next_attn_input = torch.empty_like(ffn_output)
    ext.pf_ffn_boundary(stream, attn_output, r1, ffn_output, *state["res1"], *state["res2"], state["post_ffn_w"],
                        state["next_pre_attn_w"], stream2, next_attn_input, POST_NORM_EPS, RMS_EPS)
    return next_attn_input, stream2, topk_ids
