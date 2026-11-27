# okc: problem=muse_prefill_layer
# josemiguel (att_top100, 2026-11-03): + stages ported from team keell0renz's public prefill file
#   (github.com/keell0renz/muse-open-kernel-challenge, kernels/muse_prefill_layer.py @ 890809c,
#   Copyright 2026 team keell0renz (Bohdan Agarkov), licensed under the Apache License 2.0), modified as listed in the
#   "att_top100" change list below. That file's attribution lines, kept:
# pf_n72: stack_s5_snap1.py + ZhimaoL/sglang okc/x-n72-naw b0a2c3433b okc_patch/_cuda_src_fmha.py N72 (PV and the softmax row sum as one m64n72k32 on an N-group-major V^T stage layout; gather_kp writes that layout; Apache-2.0), the commit's 23 code hunks applied verbatim.
# + ZhimaoL/sglang okc/cand12pre okc_patch/_cuda_src_fmha.py (prefill attention fmha7, Apache-2.0) on vjeux/okc-2026 muse_prefill_layer.py as published by alygg77/okc-muse-spark-kernels (Apache-2.0).
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# att_top100 change list (josemiguel), vs submission_cl2.py:
#   T1. attention: ZhimaoL's gather_kp + fmha7 (N72) + combine_ng from keell's file for every shape class, validated in
#       prepare() against FA3 + norm gate (outputs only; nothing is timed). Changes to that code: built inside prepare()
#       (keell started an import-time build thread); fresh load_inline names; the shipped OPT (f16 QK accumulator; piecewise-linear exp2 on the FMA pipe for part or all of the exps): allowed on the prefill board by the user's ruling of 2026-11-03 (scoped to this kernel and board).
#   T2. dense GEMMs: keell's static algo-66 cuBLASLt configs for the 753-token pooler/unpooler/o GEMMs added to LT_TABLE (keell raced them against torch.mm in prepare; here they are fixed). keell's (3012, o) algo-66 config [66, 189, 1, 0, 0, 2, 35, 0, 5] replaces ours (static).
# josemiguel (att_top80, 2026-10-30): arm cl2 = kp_v1_kd.py + CL2 (turn-1 attention split merge in a 2-CTA cluster).
# josemiguel: att_port p1 = submission_v3pm (posted 1.6841) + the stages where vjeux's public v116s is faster.
#
# Portions of this file (everything between the "vjeux v116s" markers below: the Hopper attention kernel attn_fwd with
# its fused norm*sigmoid(gate) epilogue and staging kernels, the CUDA q/k prep, the CUDA boundary kernels including the
# recompute variant, the router top-8 kernel, the grouped persistent NVFP4 MoE with its gather/plan and the Triton
# combine, and the Python helpers that drive them) are taken from team vjeux's muse_prefill_layer submission v116s,
#   Copyright (c) vjeux and contributors, licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0). Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
#   ANY KIND. Modified as listed below.
#
# Dead code note (josemiguel): vjeux's cross-call attention merge counter (g_attn_cnt / g_attn_merge_host, behind
#   #if ATTN_MERGE, which is 0) and the MoE CIT path with its 200 ms time-based fallback (behind MOE_CIT, 0) remain in
#   the source but are compiled out; the attn_set_cnt binding is removed. Every live counter/flag is zeroed in the same
#   call before use (block 0 of the first boundary kernel), so no state carries across calls.
#
# Change list vs submission_v3pm.py (josemiguel, 2026-10-28):
#   1. attention: vjeux attn_prep + attn_fwd (own FP8 wgmma kernel, norm*sigmoid(gate) fused, split merge kernel) for
#      every shape class, variants hard-coded as vjeux pins them (sliding 8, full 43); FA3 + FusedRMSNormGate kept as the
#      fallback if the own kernel fails its prepare-time validation (validation compares outputs; nothing is timed).
#   2. q/k prep: vjeux's CUDA qk_prep at T <= 4096 (PDL), ours at larger T (ours 17 vs 22 us at 16K).
#   3. both boundaries: vjeux CUDA boundary kernels (block 0 zeroes this call's MoE counters); at T >= 8192 the
#      first boundary keeps only the rms factor and the second rebuilds the fp32 stream from it (boundary_rc).
#   4. routing: our router GEMM (torch.mm of the hi|lo weight, fp32 out, side stream, priority -1) feeds vjeux's
#      moe_route kernel (sigmoid, biased top-8, renormalize, local counts) directly: no add / FusedMuseSparkRouting.
#   5. experts: vjeux gather+plan, fused persistent GEMM1+GEMM2 kernel and the Triton combine (post-expert norm,
#      weighted sum) replace our route/scatter + four-kernel chain + fused_post_expert_norm_weighted_sum.
#   6. dense GEMMs unchanged (ours: LT_TABLE configs, else _bf16_gemm_dispatch): vjeux's prepare-time tuner keeps
#      torch.mm for every GEMM except its pins, and ours are equal or faster on those shapes (16K qkv 767 vs 784 us,
#      16K o 339 vs 345 us); nothing is timed in prepare.
#   7. vjeux's prepare-time timing (_tune_lt, _tune_attn, selftests) not included; fresh load_inline names.
# Change list vs port_v2.py (josemiguel, 2026-10-29, att_kp; module switches MOE_KP_ON / MOE_DQ8_ON, both off = port_v2):
#   8. KP (MOE_KP): inside every 64-wide K chunk of both expert GEMMs, physical position P = 16j + 8h + 2t + b (k16 step
#      j, half h, lane t, element b) holds logical k = 16t + 4j + 2h + b, so each lane's 16 weights per row of a chunk
#      share one NVFP4 block scale: one 2-byte scale load and one scale decode per k-block instead of four. GEMM1's K
#      (hidden) order is applied to the weights (_repack) and to x (moe_gather loads 4 x 8 B per thread instead of
#      2 x 16 B); GEMM2's K (intermediate) order is a prepare-time permutation of the W13 rows and the W2 columns, so
#      GEMM1's epilogue writes the intermediate already in GEMM2's order. Same products, fp32 accumulation, only the
#      summation order over k differs.
#   9. DQ8 (MOE_DQ8): the 8-op E2M1 unpack (q & M, rotl 10, rotl 13, (q & K8) * 0x4108) with a prepare-time bit
#      permutation of each 32-bit code word (equal to the DQ7 decode on all 2^32 words, moe/work/att_dq).
#   10. fresh load_inline names (_kq1).
#   Statelessness: every counter the kernels use (MoE work counter, per-tile done flags, per-expert counts) is zeroed by
#   this call's first boundary kernel before use; the attention split partials are fully rewritten each call; the
#   in-kernel split merge with a self-resetting counter (ATTN_MERGE) is compiled out and its setter removed.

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


# ---- NVFP4 grouped expert GEMMs (Hopper, CUDA) ----
# Hopper grouped NVFP4 x BF16 expert GEMMs (wgmma, A = dequantized weights from registers,
# B = token tile from shared memory via TMA), warp-specialized and persistent.
# 
# Weight chunk layout (repack_weights): for each (expert, 128-row tile, 64-wide K chunk), 4096 bytes
# of E2M1 codes in wgmma A-fragment order followed by 512 bytes of E4M3 block scales.
# Thread (consumer warpgroup c, warp w, lane = 4g + t) reads 16 bytes at ((c*4 + w)*32 + lane)*16:
# one 32-bit word per k16 step whose nibble n = p*4 + khalf*2 + rowsel holds the code of
# row (16*(4c+w) + g + 8*rowsel), k = 16*kk + 8*khalf + 2t + p. Its scales are 8 bytes at
# 4096 + ((c*4 + w)*8 + g)*8, byte 2*kk + rowsel.
# 
# Dequant: code bits as BF16 ((c & 7) << 6 | (c & 8) << 12) = value * 2^-126 (subnormal for the
# two smallest codes), times (scale * 2^119) in BF16 = value * scale * 2^-7, exactly; the
# 2^7 and the FP32 global scale are applied in the epilogue.
# 
# GEMM1 rows are interleaved so each thread's rows g and g+8 are the gate and up rows of the same
# intermediate column: the SwiGLU happens in registers.
import os

import torch
from torch.utils.cpp_extension import load_inline

CHUNK = 4608


def _wgmma_specializations():
    out = []
    for n in (16, 32, 64, 128, 256):
        nd = n // 2
        regs = ",".join(f"%{i}" for i in range(nd))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        out.append(f"""
template <> DEVI void wgmma_rA<{n}>(float* d, const uint32_t* a, uint64_t desc) {{
  asm volatile(
    "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"
    : {outs}
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}}""")
    return "\n".join(out)


CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
    "{\n .reg .pred p;\n"
    "WAIT_%=:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
    "@!p bra WAIT_%=;\n"
    "}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
    :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEVI void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

// 128B-swizzled K-major tile: rows of 128 bytes, 8-row groups 1024 bytes apart.
DEVI uint64_t make_desc(const void* ptr) {
  uint64_t addr = smem_u32(ptr);
  uint64_t desc = (addr & 0x3FFFF) >> 4;
  desc |= (uint64_t)1 << 16;
  desc |= (uint64_t)(1024 >> 4) << 32;
  desc |= (uint64_t)1 << 62;
  return desc;
}

template <int N> DEVI void wgmma_rA(float* d, const uint32_t* a, uint64_t desc);
WGMMA_SPECIALIZATIONS

// word (repack_weights): pair I of each 16-bit half has its sign at bit 15/12/13/14 and its E2M1 magnitude at
// bits 8..6 / 5..3 / 2..0 / 11..9, so at most two shifts and one LOP3 give BF16x2 bits of value * 2^-126.
// E8 (moe session): the stored word is a GF(2)-linear remap (_e8_remap) of the word above, so 4 LOP3 + 4 shifts per word
// give the same bits as 6 LOP3 + 5 shifts did.
template <int I> DEVI uint32_t deq_bits(uint32_t w) {
  if constexpr (I == 0) return w & 0x81C081C0u;
  else if constexpr (I == 1) return (w << 6) & 0x81C081C0u;
  else if constexpr (I == 2) return __funnelshift_l(w, w, 12) & 0x81C081C0u;
  else return ((w << 2) ^ (w >> 6)) & 0x81C081C0u;
}
DEVI uint32_t bmul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// two E4M3 scales (low byte, high byte) -> BF16x2 of (s * 2^119) each duplicated: returns (lo,lo), (hi,hi)
// byte j of w (scale re-encoded by _SCALE_LUT: (e + 9) << 3 | m for |s| = 2^e (1 + m/8), e in -9..8, covering every
// E4M3 normal and subnormal) -> (|s|, |s|) BF16x2 of |s| * 2^119, exactly
DEVI uint32_t scale_splat(uint32_t w, int j) {
  return __byte_perm(w, 0u, 0x4040u | (j << 8) | j) * 16u + 0x76807680u;
}
DEVI void scale_pair(uint16_t s2, uint32_t& lo, uint32_t& hi) {
  lo = scale_splat(s2, 0);
  hi = scale_splat(s2, 1);
}

template <int N> DEVI void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

// This thread's A fragments for one 64-wide K chunk (4 k16 steps), dequantized to BF16.
DEVI void load_frag(const uint8_t* chunk, int cw, int warp, int lane, int g, uint32_t (&a)[4][4]) {
  const uint4 wv = *reinterpret_cast<const uint4*>(chunk + ((cw * 4 + warp) * 32 + lane) * 16);
  const uint2 sv = *reinterpret_cast<const uint2*>(chunk + 4096 + ((cw * 4 + warp) * 8 + g) * 8);
  const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint32_t sw = (kk < 2 ? sv.x : sv.y) >> ((kk & 1) * 16);
    uint32_t s_g, s_g8;
    scale_pair((uint16_t)(sw & 0xFFFF), s_g, s_g8);
    const uint32_t w = words[kk];
    a[kk][0] = bmul(deq_bits<0>(w), s_g);   // row g,   k 2t..2t+1
    a[kk][1] = bmul(deq_bits<1>(w), s_g8);  // row g+8, k 2t..
    a[kk][2] = bmul(deq_bits<2>(w), s_g);   // row g,   k 2t+8..
    a[kk][3] = bmul(deq_bits<3>(w), s_g8);  // row g+8, k 2t+8..
  }
}

DEVI float silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }  // fast divide: error far below bf16 rounding

constexpr int CHUNK_BYTES = 4608;

template <int BM, int RB, int STAGES, bool SWIGLU>
struct Smem {
  static constexpr int X_BYTES = BM * 128;
  static constexpr int W_BYTES = RB * CHUNK_BYTES;
  static constexpr int STAGE_BYTES = ((X_BYTES + W_BYTES) + 1023) / 1024 * 1024;
  static constexpr int OUT_COLS = (SWIGLU ? 64 : 128) * RB;
  static constexpr int OUT_LD = OUT_COLS + 8;  // bf16 elements per staged row
  static constexpr int STAGING = BM * OUT_LD * 2;
  static constexpr int TOTAL = STAGES * STAGE_BYTES + STAGING + 2 * STAGES * 8 + 1024;
};

template <int BM, int RB>
DEVI void mma_chunk(float (&acc)[RB][BM / 2], const uint32_t (&a)[RB][4][4], uint64_t desc) {
  wgmma_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) wgmma_rA<BM>(acc[rb], a[rb][kk], desc + kk * 2);
  wgmma_commit();
}

template <int BM, int RB>
DEVI void fence_all(float (&acc)[RB][BM / 2]) {
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) fence_acc<BM / 2>(acc[rb]);
}

template <int RB>
DEVI void load_frags(const uint8_t* w, int cw, int warp, int lane, int g, uint32_t (&a)[RB][4][4]) {
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) load_frag(w + rb * CHUNK_BYTES, cw, warp, lane, g, a[rb]);
}

#ifndef SPI
#define SPI 1
#endif
// ---- round 21: ILP decode -------------------------------------------------------------------------------------------
// Scale word sw = bytes (kk0.g, kk0.g8, kk1.g, kk1.g8) (sv.x for kk 0/1, sv.y for kk 2/3; see repack_weights).
// pair_splat(sw, 0x4240) = BF16x2 (s_g of the even kk, s_g of the odd kk) * 2^119; 0x4341 gives the g8 pair. Each half
// equals scale_splat's half bit for bit (LUT byte * 16 + 0x7680 <= 0x7F60, so no carry crosses into the high half).
DEVI uint32_t pair_splat(uint32_t sw, uint32_t sel) { return __byte_perm(sw, 0u, sel) * 16u + 0x76807680u; }

// a * (p.half H, p.half H): the half broadcast folds into the HMUL2.BF16_V2 operand selector (.H0_H0 / .H1_H1).
template <int H> DEVI uint32_t bmul_half(uint32_t a, uint32_t p) {
  const __nv_bfloat162 pp = *reinterpret_cast<const __nv_bfloat162*>(&p);
  const __nv_bfloat162 sc = H ? __high2bfloat162(pp) : __low2bfloat162(pp);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), sc);
  return *reinterpret_cast<uint32_t*>(&r);
}

// Raw operands of one chunk for all RB fragments: 4 code words and (SPI) 2 scale pairs per row group, per rb.
template <int RB> struct RawChunk {
  uint32_t w[RB][4];
  uint2 sv[RB];
  uint32_t pg[RB][2], pg8[RB][2];
};

template <int RB>
DEVI void lds_chunk(const uint8_t* w0, int cw, int warp, int lane, int g, RawChunk<RB>& r) {
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {   // all LDS first: 2 x RB loads in flight before the first decode op
    const uint8_t* chunk = w0 + rb * CHUNK_BYTES;
    const uint4 wv = *reinterpret_cast<const uint4*>(chunk + ((cw * 4 + warp) * 32 + lane) * 16);
    r.sv[rb] = *reinterpret_cast<const uint2*>(chunk + 4096 + ((cw * 4 + warp) * 8 + g) * 8);
    r.w[rb][0] = wv.x; r.w[rb][1] = wv.y; r.w[rb][2] = wv.z; r.w[rb][3] = wv.w;
  }
  if (SPI) {
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {   // hoisted: 4 PRMT + 4 LEA per fragment cover all 4 kk
      r.pg[rb][0] = pair_splat(r.sv[rb].x, 0x4240u);
      r.pg8[rb][0] = pair_splat(r.sv[rb].x, 0x4341u);
      r.pg[rb][1] = pair_splat(r.sv[rb].y, 0x4240u);
      r.pg8[rb][1] = pair_splat(r.sv[rb].y, 0x4341u);
    }
  }
}

// Decode slice kk of every rb (RB x 4 independent chains). Same deq_bits, same HMUL2 operands as load_frag.
template <int KK, int RB>
DEVI void deq_kk(const RawChunk<RB>& r, uint32_t (&a)[RB][4][4]) {
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const uint32_t w = r.w[rb][KK];
    if (SPI) {
      constexpr int H = KK & 1, P = KK >> 1;
      a[rb][KK][0] = bmul_half<H>(deq_bits<0>(w), r.pg[rb][P]);    // row g,   k 2t..2t+1
      a[rb][KK][1] = bmul_half<H>(deq_bits<1>(w), r.pg8[rb][P]);   // row g+8, k 2t..
      a[rb][KK][2] = bmul_half<H>(deq_bits<2>(w), r.pg[rb][P]);    // row g,   k 2t+8..
      a[rb][KK][3] = bmul_half<H>(deq_bits<3>(w), r.pg8[rb][P]);   // row g+8, k 2t+8..
    } else {
      const uint32_t sw = (KK < 2 ? r.sv[rb].x : r.sv[rb].y) >> ((KK & 1) * 16);
      uint32_t s_g, s_g8;
      scale_pair((uint16_t)(sw & 0xFFFF), s_g, s_g8);
      a[rb][KK][0] = bmul(deq_bits<0>(w), s_g);
      a[rb][KK][1] = bmul(deq_bits<1>(w), s_g8);
      a[rb][KK][2] = bmul(deq_bits<2>(w), s_g);
      a[rb][KK][3] = bmul(deq_bits<3>(w), s_g8);
    }
  }
}

// Variant A (default): drop-in for load_frags. SoA order; identical fragments.
template <int RB>
DEVI void load_frags_ilp(const uint8_t* w, int cw, int warp, int lane, int g, uint32_t (&a)[RB][4][4]) {
  RawChunk<RB> r;
  lds_chunk<RB>(w, cw, warp, lane, g, r);
  deq_kk<0, RB>(r, a);
  deq_kk<1, RB>(r, a);
  deq_kk<2, RB>(r, a);
  deq_kk<3, RB>(r, a);
}

// pdl flags (bit 0: launched with programmatic stream serialization).
// PDL_NOWAIT (round 28, cold gemm1): no griddepcontrol.wait; the primary (hot gemm1) triggers only after its own wait
//   and a fence.acq_rel.gpu, which synchronizes with this grid's start (PTX 9.2+ griddepcontrol), so scatter/routing
//   outputs are visible; the producer adds fence.proxy.async before its first TMA of X.
// PDL_TAIL (round 28, cold gemm2 = last kernel of the chain): the CTA with the highest index waits (griddepcontrol.wait)
//   for the prerequisite grid (hot gemm2) to complete, so the stream successor (the combine) sees every class's y rows.
// PDL_FWD (round 28, hot gemm2 in the mixed chain): trigger at start behind a fence.acq_rel.gpu, as cold gemm1 does,
//   because its dependent (cold gemm2) reads routing outputs without a grid wait.
constexpr int PDL_NOWAIT = 2, PDL_TAIL = 4, PDL_FWD = 8;

// A tile is BM expert-sorted rows x (128 * RB) weight rows. NT: 128-row weight subtiles per expert.
// meta (this class): [0] m0 = first m-block of the class in the shared layout (in BM rows), [1] m blocks.
// block_expert / ready: this class's tables (class-local m).
// DYN = false: static stride (v3t's loops). DYN = true: tiles from the atomic queue qctr; the producer hands
// {tile, m, n, e} to the consumers once per tile through an int4 slot per stage (smem after the barriers; -1 = stop).
template <int BM, int RB, int STAGES, bool SWIGLU, bool DYN>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(
    const __grid_constant__ CUtensorMap tmap_a, const uint8_t* __restrict__ wchunks, const float* __restrict__ gs,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted_slot, const int* __restrict__ block_expert,
    const int* __restrict__ meta, int NT, int KC, int out_ld, int group_m, int pdl, int* __restrict__ ready,
    int ready_target, int* __restrict__ qctr) {
  using S = Smem<BM, RB, STAGES, SWIGLU>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a shared pointer: LDS/STS
  __nv_bfloat16* staging = reinterpret_cast<__nv_bfloat16*>(smem + STAGES * S::STAGE_BYTES);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * S::STAGE_BYTES + S::STAGING);
  uint64_t* empty = full + STAGES;
  int4* tslot = reinterpret_cast<int4*>(empty + STAGES);  // DYN only: launch_gemm adds 16 * STAGES bytes

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // Readiness counters: gemm1 lets gemm2 launch only after its own griddepcontrol.wait (the scatter is complete);
  // gemm2 then starts each m-block as soon as gemm1 has stored all of that m-block's n-tiles (counter ready[m]).
  // Round 28: kernels without a grid wait (gemm2 with counters, PDL_NOWAIT gemm1) trigger at start, after a release
  // fence that carries the primary's release (their grid start) on to their own dependents. Hot gemm1 (counters, no
  // PDL_NOWAIT) triggers only after its griddepcontrol.wait, as in v3t.
  const bool nowait = (pdl & PDL_NOWAIT) || (!SWIGLU && ready);
  if (pdl && (nowait || !ready)) {
    if (pdl & (PDL_NOWAIT | PDL_FWD)) {   // mixed chain: forward the visibility edge (round 26 2c) to the dependent
      if (tid == 0) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
    } else {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v3t, unchanged
    }
  }
  // m0 folded into the row bases once, so every per-tile / per-chunk index below is v3t's m * BM
  const int row0 = meta[0] * BM;
  sorted_slot += row0;                         // gemm2: sorted_slot[m * BM + r]
  if constexpr (SWIGLU) out += (size_t)row0 * out_ld;   // gemm1: inter rows m * BM + r (gemm2 stores by slot)
  const int num_m = meta[1];
  const int ntile = NT / RB;
  const int total = num_m * ntile;
  const int span = group_m * ntile;

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      int stage = 0; uint32_t phase = 0;
      bool waited = !pdl || nowait;   // gemm2 with counters: per-m-block waits replace the grid wait
      if (pdl & PDL_NOWAIT) fence_proxy_async();   // X (generic stores of the scatter) is read by TMA without a wait
      int ready_m = -1;
      for (int tile = DYN ? atomicAdd(qctr, 1) : (int)blockIdx.x; tile < total;
           tile = DYN ? atomicAdd(qctr, 1) : tile + (int)gridDim.x) {
        const int grp = tile / span, first_m = grp * group_m;
        const int gsz = min(num_m - first_m, group_m);
        const int m = first_m + (tile % span) % gsz, n = (tile % span) / gsz;
        const int e = block_expert[m];
        const uint8_t* wsrc = wchunks + ((size_t)(e * NT + n * RB) * KC) * CHUNK_BYTES;
        for (int kc = 0; kc < KC; ++kc) {
          mbar_wait(&empty[stage], phase ^ 1);
          if constexpr (DYN) {   // once per tile; published by the arrive below (release.cta)
            if (kc == 0) tslot[stage] = make_int4(tile, m, n, e);
          }
          uint8_t* st = smem + stage * S::STAGE_BYTES;
          mbar_expect_tx(&full[stage], S::X_BYTES + S::W_BYTES);
#pragma unroll
          for (int rb = 0; rb < RB; ++rb)
            bulk_load(st + S::X_BYTES + rb * CHUNK_BYTES, wsrc + ((size_t)rb * KC + kc) * CHUNK_BYTES, CHUNK_BYTES,
                      &full[stage]);  // weights do not depend on the primary grid
          if (!waited) {
            asm volatile("griddepcontrol.wait;" ::: "memory"); waited = true;  // X is its output
            if (SWIGLU && ready) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
          }
          if (!SWIGLU && ready && m != ready_m) {   // all of m-block m's inter rows are stored by gemm1
            while (ld_relaxed(ready + m) < ready_target) __nanosleep(128);
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            fence_proxy_async();
            ready_m = m;
          }
          tma_load_2d(st, &tmap_a, &full[stage], kc * 64, row0 + m * BM);
          if (++stage == STAGES) { stage = 0; phase ^= 1; }
        }
      }
      if constexpr (DYN) {   // no more tiles: a stage whose slot says -1 stops the consumers
        mbar_wait(&empty[stage], phase ^ 1);
        tslot[stage] = make_int4(-1, 0, 0, 0);
        mbar_arrive(&full[stage]);
      }
      if ((pdl & PDL_TAIL) && blockIdx.x == gridDim.x - 1)
        asm volatile("griddepcontrol.wait;" ::: "memory");   // hot gemm2 complete before this grid completes
    }
    return;
  }

  reg_alloc<232>();
  const int cw = wg - 1;                 // consumer warpgroup 0/1: rows 64*cw .. +63 of each 128-row subtile
  if (pdl && !nowait) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the primary's writes (sorted_slot, out) visible
    if (SWIGLU && ready) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
  }
  const int warp = (tid / 32) % 4, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  const int ctid = tid - 128;            // 0..255
  int stage = 0; uint32_t phase = 0;
  float acc[RB][BM / 2];

  for (int tile = DYN ? 0 : (int)blockIdx.x; DYN || tile < total; tile += DYN ? 0 : (int)gridDim.x) {
    int m, n, e;
    if constexpr (DYN) {
      mbar_wait(&full[stage], phase);
      const int4 ts = tslot[stage];
      if (ts.x < 0) break;
      m = ts.y; n = ts.z; e = ts.w;
    } else {
      const int grp = tile / span, first_m = grp * group_m;
      const int gsz = min(num_m - first_m, group_m);
      m = first_m + (tile % span) % gsz; n = (tile % span) / gsz;
      e = block_expert[m];
    }
    // gemm2: this tile's output slots, fetched now (latency hidden by the k loop) into the staging rows' padding;
    // the previous tile's copy-out ended at named_bar(1), and the epilogue's first named_bar(1) publishes them.
    if constexpr (!SWIGLU) {
      if (ctid < BM) *reinterpret_cast<int*>(staging + ctid * S::OUT_LD + S::OUT_COLS) = sorted_slot[m * BM + ctid];
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb)
#pragma unroll
      for (int i = 0; i < BM / 2; ++i) acc[rb][i] = 0.f;

    // Software pipeline: MMA of chunk kc runs while chunk kc+1 is dequantized.
    uint32_t a0[RB][4][4], a1[RB][4][4];
    int rstage = stage;  // stage to release next
    mbar_wait(&full[stage], phase);
    load_frags_ilp<RB>(smem + stage * S::STAGE_BYTES + S::X_BYTES, cw, warp, lane, g, a0);
    for (int kc = 0; kc < KC; kc += 2) {
      mma_chunk<BM, RB>(acc, a0, make_desc(smem + stage * S::STAGE_BYTES));
      if (++stage == STAGES) { stage = 0; phase ^= 1; }
      wgmma_wait<1>();
      fence_all<BM, RB>(acc);
      if (kc > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[rstage]);
        if (++rstage == STAGES) rstage = 0;
      }
      mbar_wait(&full[stage], phase);
      load_frags_ilp<RB>(smem + stage * S::STAGE_BYTES + S::X_BYTES, cw, warp, lane, g, a1);

      mma_chunk<BM, RB>(acc, a1, make_desc(smem + stage * S::STAGE_BYTES));
      if (++stage == STAGES) { stage = 0; phase ^= 1; }
      wgmma_wait<1>();
      fence_all<BM, RB>(acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[rstage]);
      if (++rstage == STAGES) rstage = 0;
      if (kc + 2 < KC) {
        mbar_wait(&full[stage], phase);
        load_frags_ilp<RB>(smem + stage * S::STAGE_BYTES + S::X_BYTES, cw, warp, lane, g, a0);
      }
    }
    wgmma_wait<0>();
    fence_all<BM, RB>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[rstage]);

    // epilogue
    const float gsc = gs[e] * 128.0f;
    if constexpr (SWIGLU) {
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int col = rb * 64 + cw * 32 + warp * 8 + g;  // intermediate column within the tile
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) {
          const int tk = 8 * j + 2 * t;
          staging[tk * S::OUT_LD + col] =
              __float2bfloat16_rn(silu(acc[rb][4 * j] * gsc) * (acc[rb][4 * j + 2] * gsc));
          staging[(tk + 1) * S::OUT_LD + col] =
              __float2bfloat16_rn(silu(acc[rb][4 * j + 1] * gsc) * (acc[rb][4 * j + 3] * gsc));
        }
      }
      named_bar(1, 256);
      constexpr int VPR = S::OUT_COLS / 8;  // 16B vectors per row
      for (int i = ctid; i < BM * VPR; i += 256) {
        const int r = i / VPR, c = i % VPR;
        const uint4 v = *reinterpret_cast<const uint4*>(staging + r * S::OUT_LD + c * 8);
        *reinterpret_cast<uint4*>(out + (size_t)(m * BM + r) * out_ld + n * S::OUT_COLS + c * 8) = v;
      }
      if (ready) fence_proxy_async();   // these generic stores are read by gemm2's TMA (async proxy)
      named_bar(1, 256);
      if (ready && ctid == 0) { __threadfence(); atomicAdd(ready + m, 1); }
    } else {
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int col = rb * 128 + cw * 64 + warp * 16 + g;
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) {
          const int tk = 8 * j + 2 * t;
          staging[tk * S::OUT_LD + col] = __float2bfloat16_rn(acc[rb][4 * j] * gsc);
          staging[(tk + 1) * S::OUT_LD + col] = __float2bfloat16_rn(acc[rb][4 * j + 1] * gsc);
          staging[tk * S::OUT_LD + col + 8] = __float2bfloat16_rn(acc[rb][4 * j + 2] * gsc);
          staging[(tk + 1) * S::OUT_LD + col + 8] = __float2bfloat16_rn(acc[rb][4 * j + 3] * gsc);
        }
      }
      named_bar(1, 256);
      constexpr int VPR = S::OUT_COLS / 8;
      for (int i = ctid; i < BM * VPR; i += 256) {
        const int r = i / VPR, c = i % VPR;
        const int slot = *reinterpret_cast<const int*>(staging + r * S::OUT_LD + S::OUT_COLS);
        if (slot >= 0) {
          const uint4 v = *reinterpret_cast<const uint4*>(staging + r * S::OUT_LD + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)slot * out_ld + n * S::OUT_COLS + c * 8) = v;
        }
      }
      named_bar(1, 256);
    }
  }
}

// Routing -> expert-sorted rows, in three steps.
// 1) per-slot local expert and its rank within the expert (CTA histogram + one global atomic per expert).
constexpr int HIST_ITEMS = 8;
constexpr int SMALL_ROUTE_SLOTS = 8192;  // up to this many slots (1024 tokens), one CTA does steps 1 and 2
__global__ void __launch_bounds__(256) hist_kernel(const int* __restrict__ topk_ids, int n_slots,
    const int* __restrict__ local_start, int* __restrict__ local_ids, int* __restrict__ rank, int* __restrict__ gcnt) {
  __shared__ int cnt[32], base[32];
  const int tid = threadIdx.x;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = local_start[0];
  int le[HIST_ITEMS], r[HIST_ITEMS];
#pragma unroll
  for (int j = 0; j < HIST_ITEMS; ++j) {
    const int i = (blockIdx.x * HIST_ITEMS + j) * 256 + tid;
    le[j] = -1;
    if (i < n_slots) {
      const int e = (((topk_ids[i] - ls) % 256) + 256) % 256;
      if (e < 32) { le[j] = e; r[j] = atomicAdd(&cnt[e], 1); }
      local_ids[i] = le[j];
    }
  }
  __syncthreads();
  if (tid < 32) base[tid] = cnt[tid] ? atomicAdd(&gcnt[tid], cnt[tid]) : 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < HIST_ITEMS; ++j) {
    const int i = (blockIdx.x * HIST_ITEMS + j) * 256 + tid;
    if (i < n_slots && le[j] >= 0) rank[i] = base[le[j]] + r[j];
  }
}

// 2) Round 28: the two-class layout, shared by offsets_kernel and route_small_kernel.
//    Expert e (c routes) is hot iff ceil(c / bmh) * wh < ceil(c / bmc) * wc, with wh / wc the per-m-block costs of the
//    two classes (tile time x tiles): a per-call device decision from the counts, never a host sync.
//    Hot experts come first, each padded to bmh rows; then the cold experts, each padded to bmc rows (bmh % bmc == 0, so
//    the cold class starts on a bmc boundary). meta = {0, hot m-blocks, cold m0 (in bmc rows), cold m-blocks};
//    off_out[e] = first row of expert e, off_out[32] = rows in use; block_expert[mb] = expert of hot m-block mb,
//    be_c[mb] = expert of cold m-block mb (-1 past the end). One class: wh = 0, wc = 1 (every routed expert is hot,
//    the v3t layout). Padding rows get sorted_slot = -1.
struct MixArgs { int bmh, bmc, wh, wc, cap_h, cap_c; int* be_c; };

DEVI void layout_2class(const int* cnt, int* off, int* endr, int* hr_s, int* __restrict__ off_out,
                        int* __restrict__ block_expert, int* __restrict__ meta, int* __restrict__ sorted_slot,
                        const MixArgs& mx) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int c = cnt[tid];
    const int nh = (c + mx.bmh - 1) / mx.bmh, nc = (c + mx.bmc - 1) / mx.bmc;
    const bool hot = c > 0 && nh * mx.wh < nc * mx.wc;
    const int ph = hot ? nh * mx.bmh : 0, pc = hot ? 0 : nc * mx.bmc;
    int xh = ph, xc = pc;  // warp-wide inclusive scans of each class's padded rows
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int yh = __shfl_up_sync(0xffffffffu, xh, o), yc = __shfl_up_sync(0xffffffffu, xc, o);
      if (tid >= o) { xh += yh; xc += yc; }
    }
    const int hr = __shfl_sync(0xffffffffu, xh, 31), cr = __shfl_sync(0xffffffffu, xc, 31);
    off[tid] = hot ? xh - ph : hr + xc - pc;
    endr[tid] = hot ? xh : hr + xc;
    if (tid == 0) {
      *hr_s = hr;
      off[32] = hr + cr;
      meta[0] = 0; meta[1] = hr / mx.bmh; meta[2] = hr / mx.bmc; meta[3] = cr / mx.bmc;
    }
  }
  __syncthreads();
  if (tid < 33) off_out[tid] = off[tid];
  const int hr = *hr_s;
  for (int mb = tid; mb < mx.cap_h + mx.cap_c; mb += blockDim.x) {
    const bool h = mb < mx.cap_h;
    const int pos = h ? mb * mx.bmh : hr + (mb - mx.cap_h) * mx.bmc;
    int ex = -1;
#pragma unroll 4
    for (int e = 0; e < 32; ++e) ex = (pos >= off[e] && pos < endr[e]) ? e : ex;
    if (h) block_expert[mb] = ex;
    else mx.be_c[mb - mx.cap_h] = ex;
  }
  for (int i = tid; i < 32 * mx.bmh; i += blockDim.x) {  // bmh >= bmc: covers every expert's padding
    const int e = i / mx.bmh, j = i % mx.bmh;
    const int p = off[e] + cnt[e] + j;
    if (p < endr[e]) sorted_slot[p] = -1;
  }
}

__global__ void __launch_bounds__(1024) offsets_kernel(const int* __restrict__ gcnt, int* __restrict__ off_out,
    int* __restrict__ block_expert, int* __restrict__ meta, int* __restrict__ sorted_slot, MixArgs mx) {
  __shared__ int off[33], endr[32], cnt[32], hr_s;
  const int tid = threadIdx.x;
  if (tid < 32) cnt[tid] = gcnt[tid];
  __syncthreads();
  layout_2class(cnt, off, endr, &hr_s, off_out, block_expert, meta, sorted_slot, mx);
}

// 1+2 in one CTA for small slot counts: local ids, ranks (CTA atomics), the two-class layout, block tables, padding rows.
__global__ void __launch_bounds__(1024) route_small_kernel(const int* __restrict__ topk_ids, int n_slots,
    const int* __restrict__ local_start, int* __restrict__ local_ids, int* __restrict__ rank, int* __restrict__ off_out,
    int* __restrict__ block_expert, int* __restrict__ meta, int* __restrict__ sorted_slot, MixArgs mx) {
  __shared__ int cnt[32], off[33], endr[32], hr_s;
  const int tid = threadIdx.x;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = local_start[0];
  for (int i = tid; i < n_slots; i += blockDim.x) {
    const int e = (((topk_ids[i] - ls) % 256) + 256) % 256;
    int le = -1;
    if (e < 32) { le = e; rank[i] = atomicAdd(&cnt[e], 1); }
    local_ids[i] = le;
  }
  __syncthreads();
  layout_2class(cnt, off, endr, &hr_s, off_out, block_expert, meta, sorted_slot, mx);
}

// 3) sorted_slot[pos] = slot and xs[pos] = x[slot / topk], one warp per slot.
__global__ void __launch_bounds__(256) scatter_kernel(const int* __restrict__ local_ids, const int* __restrict__ rank,
    const int* __restrict__ off, int* __restrict__ sorted_slot, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ xs, int n_slots, int topk, int K) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // gemm1 may launch behind us
  const int lane = threadIdx.x % 32;
  const int nw = gridDim.x * blockDim.x / 32;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < n_slots; i += nw) {
    const int le = local_ids[i];
    if (le < 0) continue;
    const int pos = off[le] + rank[i];
    if (lane == 0) sorted_slot[pos] = i;
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(i / topk) * K);
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)pos * K);
    for (int c = lane; c < K / 8; c += 32) dst[c] = src[c];
  }
}

// 3') token-major: RMSNorm of x[t] (fp32 math, as F.rms_norm) written to each of t's local slots; one warp per token.
__global__ void __launch_bounds__(256) norm_scatter_kernel(const int* __restrict__ local_ids, const int* __restrict__ rank,
    const int* __restrict__ off, int* __restrict__ sorted_slot, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ nw, float eps, __nv_bfloat16* __restrict__ xs, int T, int topk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // gemm1 may launch behind us
  constexpr int K = 4096, V = K / 8 / 32;  // uint4 per lane
  const int lane = threadIdx.x % 32;
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (t >= T) return;
  int le = -1, pos = 0;
  if (lane < topk) {
    le = local_ids[t * topk + lane];
    if (le >= 0) pos = off[le] + rank[t * topk + lane];
  }
  const unsigned any = __ballot_sync(0xffffffffu, le >= 0);
  if (!any) return;
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * K);
  uint4 v[V];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    v[j] = src[j * 32 + lane];
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[j]);
#pragma unroll
    for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(h[q]); ss += f.x * f.x + f.y * f.y; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = rsqrtf(ss / K + eps);
#pragma unroll
  for (int j = 0; j < V; ++j) {
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v[j]);
    const float4 w0 = reinterpret_cast<const float4*>(nw)[(j * 32 + lane) * 2];
    const float4 w1 = reinterpret_cast<const float4*>(nw)[(j * 32 + lane) * 2 + 1];
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]);
      h[q] = __floats2bfloat162_rn(f.x * rstd * wv[2 * q], f.y * rstd * wv[2 * q + 1]);
    }
  }
  unsigned m = any;
  while (m) {
    const int s = __ffs(m) - 1;
    m &= m - 1;
    const int p = __shfl_sync(0xffffffffu, pos, s);
    if (lane == 0) sorted_slot[p] = t * topk + s;
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * K);
#pragma unroll
    for (int j = 0; j < V; ++j) dst[j * 32 + lane] = v[j];
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

static CUtensorMap make_map(const torch::Tensor& a, int box_rows) {
  CUtensorMap m;
  const uint64_t dims[2] = {(uint64_t)a.size(1), (uint64_t)a.size(0)};
  const uint64_t strides[1] = {(uint64_t)a.size(1) * 2};
  const uint32_t box[2] = {64, (uint32_t)box_rows};
  const uint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides, box, es,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
  return m;
}

template <int BM, int RB, int STAGES, bool SWIGLU, bool DYN>
static void launch_gemm(const torch::Tensor& a, const torch::Tensor& w, const torch::Tensor& gs, torch::Tensor& out,
                        const torch::Tensor& sorted_slot, const torch::Tensor& block_expert, const torch::Tensor& meta,
                        int NT, int KC, int group_m, int grid, int pdl, int* ready, int ready_target, int* qctr) {
  using S = Smem<BM, RB, STAGES, SWIGLU>;
  auto kern = moe_gemm_kernel<BM, RB, STAGES, SWIGLU, DYN>;
  constexpr int SMEM = S::TOTAL + (DYN ? 16 * STAGES : 0);   // DYN: int4 tile slot per stage after the barriers
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
                "moe gemm: cudaFuncSetAttribute failed");
    init = true;
  }
  CUtensorMap map = make_map(a, BM);
  auto stream = at::cuda::getCurrentCUDAStream();
  // programmatic dependent launch: the kernel waits (griddepcontrol.wait) before reading the primary's output
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const uint8_t*)w.data_ptr<uint8_t>(),
      (const float*)gs.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      (const int*)sorted_slot.data_ptr<int>(), (const int*)block_expert.data_ptr<int>(), (const int*)meta.data_ptr<int>(),
      (int)NT, (int)KC, (int)out.size(1), (int)group_m, (int)pdl, ready, ready_target, qctr);
  TORCH_CHECK(err == cudaSuccess, "moe gemm launch failed: ", cudaGetErrorString(err));
}

void gemm(torch::Tensor a, torch::Tensor w, torch::Tensor gs, torch::Tensor out, torch::Tensor sorted_slot,
          torch::Tensor block_expert, torch::Tensor meta, int64_t NT, int64_t KC, int64_t bm, int64_t rb, bool swiglu,
          int64_t group_m, int64_t grid, int64_t pdl, torch::Tensor ready, int64_t ready_target, torch::Tensor qctr) {
  const at::cuda::OptionalCUDAGuard guard(a.device());
  int* rp = ready.numel() ? ready.data_ptr<int>() : nullptr;
  int* qp = qctr.numel() ? qctr.data_ptr<int>() : nullptr;
#define GA a, w, gs, out, sorted_slot, block_expert, meta, NT, KC, group_m, grid, pdl, rp, (int)ready_target, qp
  // L: static stride only; LD: also the DYN (atomic tile queue) instantiations used by the mixed chain
#define L(BMv, RBv, ST)                                                                                  \
  if (bm == BMv && rb == RBv) {                                                                          \
    TORCH_CHECK(!qp, "gemm: no tile-queue instantiation for this bm/rb");                                 \
    if (swiglu) launch_gemm<BMv, RBv, ST, true, false>(GA); else launch_gemm<BMv, RBv, ST, false, false>(GA); \
    return;                                                                                              \
  }
#define LD(BMv, RBv, ST)                                                                                 \
  if (bm == BMv && rb == RBv) {                                                                          \
    if (qp) { if (swiglu) launch_gemm<BMv, RBv, ST, true, true>(GA); else launch_gemm<BMv, RBv, ST, false, true>(GA); } \
    else { if (swiglu) launch_gemm<BMv, RBv, ST, true, false>(GA); else launch_gemm<BMv, RBv, ST, false, false>(GA); } \
    return;                                                                                              \
  }
  L(32, 2, 8) LD(64, 2, 8) LD(128, 2, 5) LD(64, 1, 8) L(128, 1, 5) LD(256, 1, 4)
  TORCH_CHECK(false, "unsupported bm/rb");
}

void route(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor x, torch::Tensor xs,
           torch::Tensor sorted_slot, torch::Tensor block_expert, torch::Tensor meta, torch::Tensor local_ids,
           torch::Tensor rank, torch::Tensor gcnt, torch::Tensor off, int64_t bm, int64_t grid,
           torch::Tensor nw, double eps, torch::Tensor be_c, int64_t bmc, int64_t wh, int64_t wc) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = topk_ids.numel();
  const int topk = topk_ids.size(1);
  TORCH_CHECK(bmc >= 32 && bm % bmc == 0 && bm <= 256, "route: bm must be a multiple of bmc");
  const MixArgs mx{(int)bm, (int)bmc, (int)wh, (int)wc, (int)block_expert.numel(), (int)be_c.numel(),
                   be_c.data_ptr<int>()};
  if (n <= SMALL_ROUTE_SLOTS) {
    route_small_kernel<<<1, 1024, 0, stream>>>(topk_ids.data_ptr<int>(), n, local_start.data_ptr<int>(),
        local_ids.data_ptr<int>(), rank.data_ptr<int>(), off.data_ptr<int>(), block_expert.data_ptr<int>(),
        meta.data_ptr<int>(), sorted_slot.data_ptr<int>(), mx);
  } else {
    cudaMemsetAsync(gcnt.data_ptr<int>(), 0, 32 * sizeof(int), stream);
    hist_kernel<<<(n + 256 * HIST_ITEMS - 1) / (256 * HIST_ITEMS), 256, 0, stream>>>(topk_ids.data_ptr<int>(), n,
        local_start.data_ptr<int>(), local_ids.data_ptr<int>(), rank.data_ptr<int>(), gcnt.data_ptr<int>());
    offsets_kernel<<<1, 1024, 0, stream>>>(gcnt.data_ptr<int>(), off.data_ptr<int>(), block_expert.data_ptr<int>(),
        meta.data_ptr<int>(), sorted_slot.data_ptr<int>(), mx);
  }
  if (nw.numel() == 0) {
    scatter_kernel<<<grid, 256, 0, stream>>>(local_ids.data_ptr<int>(), rank.data_ptr<int>(), off.data_ptr<int>(),
        sorted_slot.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), n, topk, (int)x.size(1));
  } else {
    TORCH_CHECK(x.size(1) == 4096 && topk <= 32, "norm_scatter: K must be 4096");
    const int T = x.size(0);
    norm_scatter_kernel<<<(T + 7) / 8, 256, 0, stream>>>(local_ids.data_ptr<int>(), rank.data_ptr<int>(),
        off.data_ptr<int>(), sorted_slot.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nw.data_ptr<float>(), (float)eps, reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), T, topk);
  }
}

// Fused attention prep (v3z): qkv [T, 2304] bf16 = q 16x64 | k 2x64 | v 2x64 | gate 16x64.
__global__ void __launch_bounds__(128) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos,
    const float* __restrict__ cos_sin, const float* __restrict__ ks, const float* __restrict__ vs,
    const int64_t* __restrict__ loc, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, uint8_t* __restrict__ qo,
    int T, int rope, int scaled, float eps) {
  // one warp per token: the 20 head loads are issued together, cos/sin read once per token (round 37)
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (t >= T) return;
  const __nv_bfloat162* row = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * 2304);
  __nv_bfloat162 v2[20];
#pragma unroll
  for (int h = 0; h < 20; ++h) v2[h] = row[h * 32 + lane];
  float c = 0.f, sn = 0.f;
  if (rope) { const float* cs = cos_sin + pos[t] * 64; c = cs[lane]; sn = cs[32 + lane]; }
  const size_t l = (size_t)loc[t];
#pragma unroll
  for (int h = 0; h < 20; ++h) {
    float x0 = __low2float(v2[h]), x1 = __high2float(v2[h]);
    if (h < 18) {
      float ss = x0 * x0 + x1 * x1;
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float r = rsqrtf(ss * (1.0f / 64.0f) + eps);
      x0 *= r; x1 *= r;
      if (rope) {
        const float e = x0 * c - x1 * sn, od = x0 * sn + x1 * c;
        x0 = e; x1 = od;
      }
    }
    if (scaled && h >= 16) {
      const float sc = h < 18 ? ks[0] : vs[0];
      x0 = x0 / sc; x1 = x1 / sc;
    }
    const __nv_fp8x2_storage_t f = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    uint8_t* dst = h < 16 ? qo + ((size_t)t * 16 + h) * 64
                 : (h < 18 ? kc + l * 128 + (h - 16) * 64 : vc + l * 128 + (h - 18) * 64);
    reinterpret_cast<__nv_fp8x2_storage_t*>(dst)[lane] = f;
  }
}

void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor ks, torch::Tensor vs,
             torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor qo, int64_t rope, int64_t scaled,
             double eps) {
  TORCH_CHECK(qkv.size(1) == 2304 && qkv.is_contiguous() && pos.dtype() == torch::kInt64 && loc.dtype() == torch::kInt64,
              "qk_prep: layout");
  const int T = qkv.size(0);
  qk_prep_kernel<<<(T + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
      ks.data_ptr<float>(), vs.data_ptr<float>(), loc.data_ptr<int64_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      qo.data_ptr<uint8_t>(), T, (int)rope, (int)scaled, (float)eps);
}
"""

CPP_SRC = """
void gemm(torch::Tensor a, torch::Tensor w, torch::Tensor gs, torch::Tensor out, torch::Tensor sorted_slot,
          torch::Tensor block_expert, torch::Tensor meta, int64_t NT, int64_t KC, int64_t bm, int64_t rb, bool swiglu,
          int64_t group_m, int64_t grid, int64_t pdl, torch::Tensor ready, int64_t ready_target, torch::Tensor qctr);
void route(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor x, torch::Tensor xs,
           torch::Tensor sorted_slot, torch::Tensor block_expert, torch::Tensor meta, torch::Tensor local_ids,
           torch::Tensor rank, torch::Tensor gcnt, torch::Tensor off, int64_t bm, int64_t grid,
           torch::Tensor nw, double eps, torch::Tensor be_c, int64_t bmc, int64_t wh, int64_t wc);
void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor ks, torch::Tensor vs,
             torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor qo, int64_t rope, int64_t scaled,
             double eps);
"""

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="okc_moe_t81",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC.replace("WGMMA_SPECIALIZATIONS", _wgmma_specializations()),
            functions=["gemm", "route", "qk_prep"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                               "--expt-relaxed-constexpr", "-Xptxas=-v"],
            verbose=False,
        )
    return _EXT


def _unpack_codes(packed):
    p = packed.view(torch.uint8)
    return torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)


def _e8_basis():
    """K[j]: the E8 word for REPACK-2 word 1 << j (both decoders are GF(2)-linear in the word; from the moe session's
    _xor8_basis in moe/work/submission_v53e8.py)."""
    M, F = 0x81C081C0, 0xFFFFFFFF
    rl = lambda x, s: ((x << s) | (x >> (32 - s))) & F
    old = lambda q: (q & M, (q << 3) & M & F, (((q << 2) & 0x80008000) | ((q << 6) & 0x01C001C0)) & F,
                     ((q << 1) & 0x80008000) | ((q >> 3) & 0x01C001C0))
    new = lambda q: (q & M, (q << 6) & M & F, rl(q, 12) & M, (((q << 2) & F) ^ (q >> 6)) & M)

    def pack(o):
        v, k = 0, 0
        for x in o:
            for i in range(32):
                if M >> i & 1:
                    v |= ((x >> i) & 1) << k
                    k += 1
        return v
    basis = {}
    for j in range(32):
        v, cmb = pack(new(1 << j)), 1 << j
        for b in sorted(basis, reverse=True):
            if v >> b & 1:
                v ^= basis[b][0]
                cmb ^= basis[b][1]
        basis[v.bit_length() - 1] = (v, cmb)
    K = []
    for j in range(32):
        v, q = pack(old(1 << j)), 0
        for b in sorted(basis, reverse=True):
            if v >> b & 1:
                v ^= basis[b][0]
                q ^= basis[b][1]
        assert v == 0
        K.append(q)
    return K


def _e8_remap(word):
    w = word.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for j, k in enumerate(_e8_basis()):
        out ^= ((w >> j) & 1) * k
    return torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32)



def _e4m3(b):
    sgn = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if e == 0xF and m == 7:
        return float("nan")
    return sgn * (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))


def _scale_tables():
    """Per E4M3 byte: the re-encoded byte (exact under scale_splat for every finite scale), and whether the block's
    codes must be zeroed (scale 0) or sign-flipped (negative scale). Lossless: NVFP4 values are unchanged."""
    import math
    lut, zero, neg = [], [], []
    for b in range(256):
        v = _e4m3(b)
        if v != v or v == 0:
            lut.append(0); zero.append(v == 0); neg.append(False)
            continue
        a = abs(v)
        e = math.floor(math.log2(a))
        m3 = round((a / 2.0 ** e - 1) * 8)
        lut.append(((e + 9) << 3) | m3); zero.append(False); neg.append(v < 0)
    return lut, zero, neg


def repack_weights(w, sf, swiglu):
    """w uint8 [E, N, K/2] (standard packing), sf e4m3 [E, N, K/16] -> uint8 [E, N/128, K/64, 4608]."""
    E, N, KB = w.shape
    K = KB * 2
    NT, KC = N // 128, K // 64
    dev = w.device
    if swiglu:
        half = N // 2
        r = torch.arange(N, device=dev)
        nt, rr = r // 128, r % 128
        s, h = rr // 16, rr % 16
        j = 64 * nt + 8 * s + (h % 8)
        perm = torch.where(h < 8, j, half + j)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, NT, KC, 4608), dtype=torch.uint8, device=dev)
    lut, zero, neg = (torch.tensor(t, device=dev) for t in _scale_tables())
    for e in range(E):
        sfb = sf[e].view(torch.uint8).long()  # [N, K/16]
        codes = _unpack_codes(w[e]).view(N, K // 16, 16)
        codes = torch.where(zero[sfb][..., None], torch.zeros_like(codes), codes)
        codes = torch.where(neg[sfb][..., None], codes ^ 8, codes)
        codes = codes.view(N, K)[perm]  # [N, K]
        c = codes.view(NT, 2, 4, 2, 8, KC, 4, 2, 4, 2)  # nt, c, w, rowsel, g, kc, kk, khalf, t, p
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 9, 7, 3)    # nt, kc, c, w, g, t, kk, p, khalf, rowsel
        c = c.reshape(NT, KC, 4096, 2)
        # per lane and kk: 16 codes = (p, khalf) x (row g, row g+8) -> one word with pair I = 2 * khalf + rowsel
        # at (sign bit, magnitude bit) slots of half p, as deq_bits<I> expects
        cc = c.view(NT, KC, 1024, 2, 2, 2).to(torch.int32)   # lane*kk, p, khalf, rowsel
        sbit, ebit = (15, 12, 13, 14), (6, 3, 0, 9)
        word = torch.zeros((NT, KC, 1024), dtype=torch.int32, device=dev)
        for kh in range(2):
            for rs in range(2):
                for pp in range(2):
                    v = cc[:, :, :, pp, kh, rs]
                    word |= (((v >> 3) << sbit[2 * kh + rs]) | ((v & 7) << ebit[2 * kh + rs])) << (16 * pp)
        word = _e8_remap(word)
        out[e, :, :, :4096] = word.contiguous().view(torch.uint8).view(NT, KC, 4096)
        sc = lut.to(torch.uint8)[sfb][perm].view(NT, 2, 4, 2, 8, KC, 4)  # nt, c, w, rowsel, g, kc, kk
        out[e, :, :, 4096:] = sc.permute(0, 5, 1, 2, 4, 6, 3).reshape(NT, KC, 512)
    return out


class MoE:
    """Local-expert MoE: x [T, 4096] bf16, topk_ids [T, 8] (global ids), local_start int32 [1]
    -> y [T*8, 4096] bf16 per slot (garbage for non-local slots) and local ids per slot."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs):
        self.E = ext()
        self.w13 = repack_weights(w13, w13_sf, True)
        self.w2 = repack_weights(w2, w2_sf, False)
        self.gs13 = w13_gs.float().contiguous()
        self.gs2 = w2_gs.float().contiguous()
        self.sms = torch.cuda.get_device_properties(w13.device).multi_processor_count
        self._nw0 = torch.empty(0, dtype=torch.float32, device=w13.device)
        self._none = torch.empty(0, dtype=torch.int32, device=w13.device)

    def __call__(self, x, topk_ids, local_start, bm=128, group_m=16, rb=2, norm_w=None, eps=0.0, mix=None):
        """norm_w (float32 [4096]): apply RMSNorm(x) * norm_w while scattering (the pre-expert norm).
        mix (round 28): None = one class, every routed expert at (bm, rb): v3t's two-kernel chain on the same kernels.
        Else (bmc, rbc1, rbc2, wh, wc, dyn): the device makes an expert with c routes hot iff
        ceil(c / bm) * wh < ceil(c / bmc) * wc; hot experts run at (bm, rb), cold ones at (bmc, rbc1) for gemm1 and
        (bmc, rbc2) for gemm2, chained hot gemm1 -> cold gemm1 -> hot gemm2 -> cold gemm2 with PDL and per-class
        readiness counters; dyn = 1 takes tiles from atomic queues instead of the static stride."""
        T, K = x.shape
        topk = topk_ids.shape[1]
        n_slots = T * topk
        dev = x.device
        bmc, rbc1, rbc2, wh, wc, dyn = (bm, rb, rb, 0, 1, 0) if mix is None else mix
        rows_cap = n_slots + 32 * bm
        cap_h, cap_c = rows_cap // bm, rows_cap // bmc
        sorted_slot = torch.empty(rows_cap, dtype=torch.int32, device=dev)
        tables = torch.empty(cap_h + cap_c, dtype=torch.int32, device=dev)
        be_h, be_c = tables[:cap_h], tables[cap_h:]
        meta = torch.empty(4, dtype=torch.int32, device=dev)
        local_ids = torch.empty(n_slots, dtype=torch.int32, device=dev)
        E = self.E
        xs = torch.empty((rows_cap, K), dtype=torch.bfloat16, device=dev)
        rank = torch.empty(n_slots, dtype=torch.int32, device=dev)
        gcnt = torch.empty(32, dtype=torch.int32, device=dev)  # zeroed in route() when used
        off = torch.empty(33, dtype=torch.int32, device=dev)
        # 4 tile queues + per-class readiness counters, zeroed BEFORE the routing kernels (round 26: the memset must
        # not sit between the scatter and gemm1's programmatic launch)
        sync = torch.zeros(4 + cap_h + cap_c, dtype=torch.int32, device=dev)
        q = [sync[i:i + 1] if dyn else self._none for i in range(4)]
        ready_h, ready_c = sync[4:4 + cap_h], sync[4 + cap_h:]
        E.route(topk_ids, local_start, x, xs, sorted_slot, be_h, meta, local_ids, rank, gcnt, off, bm,
                self.sms * 8, self._nw0 if norm_w is None else norm_w, float(eps), be_c, bmc, wh, wc)
        inter = torch.empty((rows_cap, 4096), dtype=torch.bfloat16, device=dev)
        y = torch.empty((n_slots, 4096), dtype=torch.bfloat16, device=dev)
        mh, mc = meta[0:2], meta[2:4]
        E.gemm(xs, self.w13, self.gs13, inter, sorted_slot, be_h, mh, 64, K // 64, bm, rb, True, group_m, self.sms, 1,
               ready_h, 64 // rb, q[0])
        if mix is None:
            E.gemm(inter, self.w2, self.gs2, y, sorted_slot, be_h, mh, 32, 4096 // 64, bm, rb, False, group_m, self.sms,
                   1, ready_h, 64 // rb, q[2])
            return y, local_ids
        E.gemm(xs, self.w13, self.gs13, inter, sorted_slot, be_c, mc, 64, K // 64, bmc, rbc1, True, group_m, self.sms,
               1 | PDL_NOWAIT, ready_c, 64 // rbc1, q[1])
        E.gemm(inter, self.w2, self.gs2, y, sorted_slot, be_h, mh, 32, 4096 // 64, bm, rb, False, group_m, self.sms,
               1 | PDL_FWD, ready_h, 64 // rb, q[2])
        E.gemm(inter, self.w2, self.gs2, y, sorted_slot, be_c, mc, 32, 4096 // 64, bmc, rbc2, False, group_m, self.sms,
               1 | PDL_TAIL, ready_c, 64 // rbc1, q[3])
        return y, local_ids


PDL_NOWAIT, PDL_TAIL, PDL_FWD = 2, 4, 8   # moe_gemm_kernel pdl flags (see CUDA_SRC)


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
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


# cuBLASLt with explicit algorithm configurations for the 16K-token pooler / unpooler (method from the bf16 session's
# lt14; configs picked by paired cold-L2 graph A/B on H200 in the judge image, cuBLASLt 130101: 1.068x / 1.080x).
# Each plan must pass cublasLtMatmulAlgoCheck and a numerical check in prepare(), else that GEMM stays on _gemm.
LT_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <vector>
#include <memory>
static cublasLtHandle_t handle() { static cublasLtHandle_t h = nullptr; if (!h) cublasLtCreate(&h); return h; }
struct Plan {
  cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  int m, n, k, layout; std::vector<cublasLtMatmulAlgo_t> algos;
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
  for (int i = 0; i < 9; ++i) { size_t w = 0;
    if (i >= 7) { uint16_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &w); c[i] = x; }
    else { uint32_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &w); c[i] = x; } }
  return c;
}
static std::vector<std::shared_ptr<Plan>> plans;
int64_t lt_plan(int64_t m, int64_t n, int64_t k, int64_t layout) { plans.push_back(std::make_shared<Plan>(m, n, k, layout)); return plans.size() - 1; }
int64_t lt_add(int64_t p, std::vector<int64_t> c, int64_t ws) {
  Plan& P = *plans[p]; cublasLtMatmulAlgo_t al;
  if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, (int)c[0], &al) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; ++i) if (!setc(al, i, c[i]) && c[i] != 0) return -2;
  if (!P.check(al, ws)) return -3;
  P.algos.push_back(al); return P.algos.size() - 1;
}
int64_t lt_run(int64_t p, int64_t idx, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  Plan& P = *plans[p]; float alpha = 1.f, beta = 0.f;
  const void* A = (P.layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (P.layout & 1) ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(handle(), P.op, &alpha, A, P.a, B, P.b, &beta, out.data_ptr(), P.d, out.data_ptr(), P.d,
                                 &P.algos[idx], ws.data_ptr(), ws.numel(), c10::cuda::getCurrentCUDAStream().stream());
}
int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }
"""
LT_VERSION = 130101
# (layer, tokens) -> (layout, cuBLASLt algo config), picked by wave fill (AR3, in-layer A/B, bitwise)
LT_TABLE = {('pooler', 16384): (0, [66, 29, 1, 0, 0, 1, 35, 0, 3]), ('unpooler', 16384): (3, [66, 29, 1, 0, 0, 1, 35, 0, 3]), ('qkv_gate', 16384): (3, [66, 24, 1, 0, 0, 7, 35, 0, 5]), ('o', 16384): (3, [66, 29, 1, 0, 0, 1, 35, 0, 3]), ('qkv_gate', 3012): (3, [66, 496, 1, 0, 0, 5, 35, 0, 2]), ('o', 3012): (0, [66, 189, 1, 0, 0, 2, 35, 0, 5]), ('pooler', 3012): (3, [66, 24, 1, 0, 0, 7, 35, 0, 5]), ('pooler', 753): (2, [66, 32, 1, 0, 0, 7, 35, 0, 5]), ('unpooler', 753): (2, [66, 32, 1, 0, 0, 5, 35, 0, 2]), ('o', 753): (0, [66, 495, 1, 0, 0, 7, 35, 0, 5])}


def _lt_prepare(dense, device):
    plans = {}
    try:
        lib = load_inline(name="okc_lt_t100", cpp_sources=LT_CPP,
                          functions=["lt_plan", "lt_add", "lt_run", "lt_version"],
                          extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublasLt"], with_cuda=True, verbose=False)
        if lib.lt_version() != LT_VERSION:
            return plans
    except Exception:
        return plans
    ws = torch.empty(32 << 20, device=device, dtype=torch.uint8)
    gen = torch.Generator(device=device).manual_seed(4211)
    transposed = {}
    for (name, m), (layout, cfg) in LT_TABLE.items():
        w = dense[name]
        n, k = w.shape
        if layout >= 2 and name not in transposed:
            transposed[name] = w.t().contiguous()
        wl = transposed[name] if layout >= 2 else w
        p = lib.lt_plan(m, n, k, layout)
        idx = lib.lt_add(p, list(cfg), ws.numel())
        if idx < 0:
            continue
        x = torch.randn(m, k, device=device, generator=gen).to(torch.bfloat16)
        out = torch.empty(m, n, device=device, dtype=torch.bfloat16)
        if lib.lt_run(p, idx, x, wl, out, ws):
            continue
        ref = _gemm(x, w)
        if not float((out.float() - ref.float()).norm() / ref.float().norm()) <= 1e-3:
            continue
        plans[(name, m)] = (m, n, k, lib, p, idx, wl, ws)
    return plans


def _dense(state, name, x, w):
    plan = state["lt"].get((name, x.shape[0]))
    if plan is not None and x.shape[0] == plan[0] and x.shape[1] == plan[2] and x.is_contiguous() and w is state["dense"][name]:
        m, n, k, lib, p, idx, wl, ws = plan
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        if lib.lt_run(p, idx, x, wl, out, ws) == 0:
            return out
    return _gemm(x, w)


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




# ============================== vjeux v116s (Apache 2.0) begin ==============================
import hashlib
import triton
import triton.language as tl
from triton.language.extra import libdevice

HQ, HKV, HD = 16, 2, 64
Q_SIZE, KV_SIZE = HQ * HD, HKV * HD
QKV_SIZE = 2 * Q_SIZE + 2 * KV_SIZE
P_GEMM1 = 8  # tile slots per weight n-tile in the (non-persistent) expert GEMMs
P_GEMM2 = 16
# expert GEMM launch mode per token count: "fused" (both GEMMs in one persistent launch), "persist" (two persistent
# launches), "p816" (two per-tile-grid launches with P_GEMM1/P_GEMM2 slots)
MOE_LARGE_T = 8192
MOE_MODE_SMALL = "fused"
MOE_MODE_LARGE = "fused"
# tile order for the persistent work queue: 0 expert order, 1 biggest first, 2 big first + small tiles spread between
MOE_ORDER_SMALL = 1  # 3: expert groups walked n-tile-major (weights shared through L2)
MOE_ORDER_LARGE = 1

try:  # FA3 (Hopper) from the judge image
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3
except Exception:  # local testing
    _fa3 = None
@triton.jit
def _norm_gate_kernel(o_ptr, qkv_ptr, out_ptr):
    t = tl.program_id(0)
    h = tl.arange(0, 16)[:, None]
    j = tl.arange(0, 64)[None, :]
    o = tl.load(o_ptr + t.to(tl.int64) * 1024 + h * 64 + j).to(tl.float32)
    g = tl.load(qkv_ptr + t.to(tl.int64) * 2304 + 1280 + h * 64 + j).to(tl.float32)
    r = tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)[:, None]
    y = o * r * tl.sigmoid(g)
    tl.store(out_ptr + t.to(tl.int64) * 1024 + h * 64 + j, y.to(tl.bfloat16))


@triton.jit
def _combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr = False):
    offs = tl.arange(0, H)
    if COMBINE_PW_EARLY:  # the norm weight is a constant: load it before waiting for the expert kernel
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if not COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)  # BF16 weight, applied as 1 + w
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (tl.load(gs_ptr + lid) * pw)
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))

def _vj_residual(gate):  # josemiguel: renamed
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()

KS, WBLK = 64, 4608
CPP = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_moe_plan(const int* counts, int* offsets, int* tiles, int* ntiles, int* rows, int order, cudaStream_t st);
void k_moe_route(const float* logits, const float* bias, const int* lstart, int* ids, float* w, int* lid, int* pos, int* cnt,
                 int T, cudaStream_t st, int* tok_left, int* cq);
void k_moe_gather(const void* p, const void* gw, const int* lid, const int* pos, const int* offsets, const int* counts,
                  void* xt, int* rrow, int T, cudaStream_t st);
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
                       int* row_tok, int* cq, int* qtail);
void k_moe_combine(const void* y, const int* rrow, const int* lid, const float* topw, const void* pw, void* out, int T,
                   cudaStream_t st);
void k_moe_gemm(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,
                int P, bool gated, int smem, cudaStream_t st);
void k_moe_gemm_p(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,
                  int nctas, bool gated, int smem, int* counter, cudaStream_t st);
void k_boundary(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn);
void k_qk_prep(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, cudaStream_t st);
void k_boundary_rc(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                   const void* gpre, float* sout, void* nout, int T, int mode, cudaStream_t st, int* zp, int zn,
                   const void* br1, float* rio, const float* alpha1, const float* beta1);
void k_boundary2(const void* a, const float* stream, const void* f, const float* a1, const float* b1, const void* gpost,
                 const float* a2, const float* b2, const void* gnext, float* sout, void* nout, int T, cudaStream_t st);
void k_kv_gather(const void* kc, const void* vc, const int* page_table, const int* seq_lens, void* ko, void* vo, int B, int max_pages,
                 int page, int L, int window, int Smax, cudaStream_t st);
void k_moe_init(int smem);
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,
                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
                 const int* lid, const float* topw, const void* pw, void* out, int T);
void k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part);
void k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st,
                const void* pf, unsigned long long pf_bytes);
void k_attn_init(int smem);
void k_attn_set_prof(void* p);
void k_attn_set_cnt(void* p);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }

void moe_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor lstart, torch::Tensor ids, torch::Tensor w,
               torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, torch::Tensor tok_left, torch::Tensor cq) {
  k_moe_route(logits.data_ptr<float>(), bias.data_ptr<float>(), lstart.data_ptr<int>(), ids.data_ptr<int>(), w.data_ptr<float>(),
              lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)logits.size(0), cur(),
              tok_left.numel() ? tok_left.data_ptr<int>() : nullptr, cq.numel() ? cq.data_ptr<int>() : nullptr);
}
void moe_plan(torch::Tensor counts, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor rows,
              int64_t order) {
  k_moe_plan(counts.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),
             (int)order, cur());
}
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
                     torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
                     torch::Tensor rows, int64_t order, torch::Tensor cit, torch::Tensor tok) {
  // CIT (cit.numel() > 0): queue tail = cit[numel - 3]; tok = [tok_left (T) | cq (T) | row_tok]
  const bool on = cit.numel() > 0;
  const int T = (int)p.size(0);
  int* tk = on ? tok.data_ptr<int>() : nullptr;
  k_moe_gather_plan(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
                    rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),
                    (int)order, T, cur(), on ? tk + 2 * T : nullptr, on ? tk + T : nullptr,
                    on ? cit.data_ptr<int>() + (cit.numel() - 3) : nullptr);
}
void moe_gather(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor offsets,
                torch::Tensor counts, torch::Tensor xt, torch::Tensor rrow) {
  k_moe_gather(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), offsets.data_ptr<int>(),
               counts.data_ptr<int>(), xt.data_ptr(), rrow.data_ptr<int>(), (int)p.size(0), cur());
}
void moe_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {
  k_moe_combine(y.data_ptr(), rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(),
                out.data_ptr(), (int)out.size(0), cur());
}
void moe_gemm(torch::Tensor wrep, torch::Tensor xt, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gscale,
              torch::Tensor out, int64_t NT, int64_t P, bool gated, int64_t smem) {
  k_moe_gemm(wrep.data_ptr(), xt.data_ptr(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), gscale.data_ptr<float>(), out.data_ptr(),
             (int)NT, (int)P, gated, (int)smem, cur());
}
void moe_gemm_p(torch::Tensor wrep, torch::Tensor xt, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gscale,
                torch::Tensor out, int64_t NT, int64_t nctas, bool gated, int64_t smem, torch::Tensor counter) {
  k_moe_gemm_p(wrep.data_ptr(), xt.data_ptr(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), gscale.data_ptr<float>(),
               out.data_ptr(), (int)NT, (int)nctas, gated, (int)smem, counter.data_ptr<int>(), cur());
}
void boundary_rc(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,
                 torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, int64_t mode, torch::Tensor zero,
                 torch::Tensor br1, torch::Tensor rio, torch::Tensor alpha1, torch::Tensor beta1) {
  k_boundary_rc(branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
                gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(), (int)branch.size(0), (int)mode, cur(),
                zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel(), br1.data_ptr(), rio.data_ptr<float>(),
                alpha1.data_ptr<float>(), beta1.data_ptr<float>());
}
void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf, torch::Tensor q8, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, bool rope, bool scaled) {
  k_qk_prep(qkv.data_ptr(), pos.data_ptr(), pos.element_size() == 8, loc.data_ptr(), loc.element_size() == 8, invf.data_ptr<float>(),
            q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(), vsc.data_ptr<float>(), (int)qkv.size(0), rope, scaled, cur());
}
void boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, bool has_gpost, torch::Tensor zero) {
  k_boundary(branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
             gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(), (int)branch.size(0), has_gpost, cur(),
             zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());
}
void boundary2(torch::Tensor a, torch::Tensor stream, torch::Tensor f, torch::Tensor a1, torch::Tensor b1, torch::Tensor gpost,
               torch::Tensor a2, torch::Tensor b2, torch::Tensor gnext, torch::Tensor sout, torch::Tensor nout) {
  k_boundary2(a.data_ptr(), stream.data_ptr<float>(), f.data_ptr(), a1.data_ptr<float>(), b1.data_ptr<float>(), gpost.data_ptr(),
              a2.data_ptr<float>(), b2.data_ptr<float>(), gnext.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(),
              (int)a.size(0), cur());
}
void kv_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor ko,
               torch::Tensor vo, int64_t page, int64_t L, int64_t window, int64_t Smax) {
  k_kv_gather(kc.data_ptr(), vc.data_ptr(), page_table.data_ptr<int>(), seq_lens.data_ptr<int>(), ko.data_ptr(), vo.data_ptr(),
              (int)seq_lens.size(0), (int)page_table.size(1), (int)page, (int)L, (int)window, (int)Smax, cur());
}
void moe_init(int64_t smem) { k_moe_init((int)smem); }
void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
               torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
               torch::Tensor done, torch::Tensor dbg, int64_t flags, torch::Tensor cit, torch::Tensor tok, torch::Tensor rrow,
               torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {
  // CIT (cit.numel() > 0): cit = [max tiles GEMM2 counters | head, tail, error, pad]; tok = [tok_left (T) | cq (T) | row_tok]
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
void attn_prep(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t page, int64_t L,
               int64_t window, int64_t ntk, torch::Tensor kt, torch::Tensor vt, int64_t part) {
  k_attn_prep(kc.data_ptr(), vc.data_ptr(), page_table.data_ptr<int>(), (int)page_table.size(1), (int)page, seq_lens.data_ptr<int>(),
              (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, kt.data_ptr(), vt.data_ptr(), cur(), (int)part);
}
void attn_fwd(torch::Tensor q, torch::Tensor kt, torch::Tensor vt, torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor out,
              int64_t L, int64_t window, int64_t ntk, double c, double v_scale, int64_t smem, int64_t nsplit, torch::Tensor ws,
              int64_t variant, torch::Tensor pf) {
  k_attn_fwd(q.data_ptr(), kt.data_ptr(), vt.data_ptr(), seq_lens.data_ptr<int>(), qkv.data_ptr(), out.data_ptr(),
             (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, (float)c, (float)v_scale, (int)smem, (int)nsplit,
             nsplit != 1 ? ws.data_ptr<float>() : nullptr, (int)variant, cur(), pf.numel() ? pf.data_ptr() : nullptr,
             (unsigned long long)(pf.numel() * pf.element_size()));
}
void attn_init(int64_t smem) { k_attn_init((int)smem); }
void attn_set_prof(torch::Tensor p) { k_attn_set_prof(p.numel() ? p.data_ptr() : nullptr); }
// josemiguel: attn_set_cnt removed (cross-call self-resetting counter; never bound)
'''

GLUE = r'''
#include <cuda_runtime.h>
using namespace okc_moe;

#ifndef OKC_PDL
#define OKC_PDL 0
#endif
// launch with the programmatic-stream-serialization attribute (OKC_PDL), else a plain launch
template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
#if OKC_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
#else
  k<<<g, b, smem, st>>>(((KArgs)args)...);
#endif
}
// josemiguel (att_top80): a launch with a (1, 2, 1) cluster (plus PDL as okc_launch)
template <typename... KArgs, typename... Args>
static inline void okc_launch_cl2(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 2; at[0].val.clusterDim.z = 1;
  int na = 1;
#if OKC_PDL
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  na = 2;
#endif
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
void k_moe_route(const float* logits, const float* bias, const int* lstart, int* ids, float* w, int* lid, int* pos, int* cnt,
                 int T, cudaStream_t st, int* tok_left, int* cq) {
  okc_launch(moe_route_kernel, dim3((T + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0, st, logits, bias, lstart, ids, w, lid, pos, cnt, T,
             tok_left, cq);
}
void k_moe_plan(const int* counts, int* offsets, int* tiles, int* ntiles, int* rows, int order, cudaStream_t st) {
  okc_launch(moe_plan_kernel, dim3(1), dim3(32), 0, st, counts, offsets, (int4*)tiles, ntiles, rows, order);
}
static int g_attn_merge_host = 0;  // set by k_attn_set_cnt: attention splits merged in-kernel
void k_moe_gather(const void* p, const void* gw, const int* lid, const int* pos, const int* offsets, const int* counts,
                  void* xt, int* rrow, int T, cudaStream_t st) {
#ifndef MOE_PADFILL
#define MOE_PADFILL 1
#endif
  okc_launch(moe_gather_kernel<false>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, offsets, counts, (uint8_t*)xt, rrow, T, (int*)nullptr, (int4*)nullptr, (int*)nullptr, (int*)nullptr, 0,
             (int*)nullptr, (int*)nullptr, (int*)nullptr);
}
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
                       int* row_tok, int* cq, int* qtail) {
  okc_launch(moe_gather_kernel<true>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
             offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
}
void k_moe_combine(const void* y, const int* rrow, const int* lid, const float* topw, const void* pw, void* out, int T,
                   cudaStream_t st) {
  okc_launch(moe_combine_kernel, dim3(T), dim3(256), 0, st, (const __nv_bfloat16*)y, rrow, lid, topw, (const __nv_bfloat16*)pw, (__nv_bfloat16*)out);
}
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
                      int NT, int smem, int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
  a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;
  return a;
}
void k_moe_gemm(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,
                int P, bool gated, int smem, cudaStream_t st) {
  Args a = make_args(wrep, xt, tiles, ntiles, gscale, out, NT, smem, nullptr);
  dim3 grid((unsigned)NT, (unsigned)P);
  if (gated) moe_gemm_kernel<true><<<grid, 384, smem, st>>>(a);
  else moe_gemm_kernel<false><<<grid, 384, smem, st>>>(a);
}
void k_moe_gemm_p(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,
                  int nctas, bool gated, int smem, int* counter, cudaStream_t st) {
  Args a = make_args(wrep, xt, tiles, ntiles, gscale, out, NT, smem, counter);
  if (gated) moe_gemm_persistent<true><<<(unsigned)nctas, 384, smem, st>>>(a);
  else moe_gemm_persistent<false><<<(unsigned)nctas, 384, smem, st>>>(a);
}
#ifndef BND_TPB
#define BND_TPB 512
#endif
#ifndef BND_HINT
#define BND_HINT false
#endif
template <bool R, bool S, typename PT, typename LT>
static void qk_prep_launch(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc, void* vc,
                           const float* ksc, const float* vsc, int T, cudaStream_t st) {
  okc_launch(qk_prep_kernel<R, S, PT, LT>, dim3(T), dim3(128), 0, st, (const __nv_bfloat16*)qkv, (const PT*)pos, (const LT*)loc, invf,
             (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc);
}
void k_qk_prep(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, cudaStream_t st) {
#define QKP(R, S) \
  if (pos64 && loc64) qk_prep_launch<R, S, long long, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \
  else if (pos64) qk_prep_launch<R, S, long long, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \
  else if (loc64) qk_prep_launch<R, S, int, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \
  else qk_prep_launch<R, S, int, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  if (rope && !scaled) { QKP(true, false) }
  else if (rope) { QKP(true, true) }
  else if (!scaled) { QKP(false, false) }
  else { QKP(false, true) }
#undef QKP
}
void k_boundary(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn) {
  if (has_gpost)
    okc_launch(boundary_kernel<BND_TPB, true, BND_HINT, 0>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);
  else
    okc_launch(boundary_kernel<BND_TPB, false, BND_HINT, 0>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);
}
void k_boundary_rc(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                   const void* gpre, float* sout, void* nout, int T, int mode, cudaStream_t st, int* zp, int zn,
                   const void* br1, float* rio, const float* alpha1, const float* beta1) {
  if (mode == 1)
    boundary_kernel<BND_TPB, false, BND_HINT, 1><<<T, BND_TPB, 0, st>>>((const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn,
                                                                        (const __nv_bfloat16*)br1, rio, alpha1, beta1);
  else
    boundary_kernel<BND_TPB, true, BND_HINT, 2><<<T, BND_TPB, 0, st>>>((const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn,
                                                                       (const __nv_bfloat16*)br1, rio, alpha1, beta1);
}
void k_boundary2(const void* a, const float* stream, const void* f, const float* a1, const float* b1, const void* gpost,
                 const float* a2, const float* b2, const void* gnext, float* sout, void* nout, int T, cudaStream_t st) {
  boundary2_kernel<<<T, 512, 0, st>>>((const __nv_bfloat16*)a, stream, (const __nv_bfloat16*)f, a1, b1, (const __nv_bfloat16*)gpost, a2, b2, (const __nv_bfloat16*)gnext, sout,
                                      (__nv_bfloat16*)nout);
}
void k_kv_gather(const void* kc, const void* vc, const int* page_table, const int* seq_lens, void* ko, void* vo, int B, int max_pages,
                 int page, int L, int window, int Smax, cudaStream_t st) {
  dim3 grid((unsigned)((Smax + 31) / 32), (unsigned)B);
  kv_gather_kernel<<<grid, 256, 0, st>>>((const uint8_t*)kc, (const uint8_t*)vc, page_table, seq_lens, (uint8_t*)ko, (uint8_t*)vo,
                                         max_pages, page, L, window, Smax);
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
  if ((fa.flags >> 8) & 1)  // bit 8: fine remainder tiles (the plan used the same flag)
    okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
  else
    okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
  cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_gemm_persistent<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_gemm_persistent<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
// ---- attention ----
#ifndef ATTN_HALF_MAX
#define ATTN_HALF_MAX 640  // per-head prep grids below this use half-tile blocks
#endif
void k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part) {
  if (ntk * B >= 264) {  // long contexts: both heads per block (full cache rows, one page-table read per key)
    dim3 grid((unsigned)ntk, 1, (unsigned)B);
    okc_launch(okc_attn::attn_prep2_kernel, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  } else if (2 * ntk * B >= ATTN_HALF_MAX) {  // one head per block
    dim3 grid((unsigned)ntk, 2, (unsigned)B);
    okc_launch(okc_attn::attn_prep_kernel<1>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  } else {  // few tiles (short sliding windows): one head and half a tile per block
    dim3 grid((unsigned)(2 * ntk), 2, (unsigned)B);
    okc_launch(okc_attn::attn_prep_kernel<2>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  }
}
#ifndef ATTN_CR
#define ATTN_CR 2  // (token, head) rows per warp in the split merge (Oct 26 search: 2 +0.03..0.06% over 4)
#endif
void k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st,
                const void* pf, unsigned long long pf_bytes) {
  okc_attn::AttnArgs a;
  a.q = (const uint8_t*)q; a.kt = (const uint8_t*)kt; a.vt = (const uint8_t*)vt; a.seq_lens = seq_lens;
  a.qkv = (const __nv_bfloat16*)qkv; a.out = (__nv_bfloat16*)out;
  const int nwg = variant == 99 ? 1 : (variant == 64 ? 4 : ((variant & 8) ? 3 : 2));
  a.L = L; a.window = window; a.ntk = ntk; a.nqb = (L + 8 * nwg - 1) / (8 * nwg); a.c = c; a.v_scale = v_scale;
  a.zero = 0;
  a.pf = (const uint8_t*)pf; a.pf_bytes = pf_bytes;
  a.sk = 0; a.nb = B; a.skbuf = nullptr; a.cl2 = 0;
  if (nsplit < 0) {  // stream-K: grid -nsplit; ws = [int header: W, pair prefix, first pairs | partials]
    const int G = -nsplit, npairs = B * a.nqb * 2;
    const int hdr = ((2 + npairs + 1 + G) + 63) & ~63;
    a.sk = G; a.skbuf = reinterpret_cast<int*>(ws); a.ws = ws + hdr; a.nsplit = 1;
    if (variant == 43) okc_launch(okc_attn::attn_fwd_sk_kernel<3, 0, true, true>, dim3((unsigned)G), dim3(512), (size_t)smem, st, a);
    else okc_launch(okc_attn::attn_fwd_sk_kernel<3, 0, false, false>, dim3((unsigned)G), dim3(512), (size_t)smem, st, a);
    const int T = B * L;
    okc_launch(okc_attn::attn_combine_sk_kernel<ATTN_CR, 24>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, (const float*)(ws + hdr),
               (const int*)ws, T, L, a.nqb, (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);
    return;
  }
  a.nsplit = nsplit; a.ws = nsplit > 1 ? ws : nullptr;
#if ATTN_CL2
  if (nsplit == 2 && (variant == 8 || variant == 43)) {  // josemiguel (att_top80): cluster merge, no combine launch
    a.cl2 = 1;
    dim3 grid2((unsigned)a.nqb, 4u, (unsigned)B);
    const size_t sm2 = (size_t)smem + ATTN_CL2_XB;
    if (variant == 8) okc_launch_cl2(okc_attn::attn_fwd_kernel<3, 0, false>, grid2, dim3(512), sm2, st, a);
    else okc_launch_cl2(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, grid2, dim3(512), sm2, st, a);
    return;
  }
#endif
  dim3 grid((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B);
  switch (variant) {
    case 0: okc_launch(okc_attn::attn_fwd_kernel<2, 0, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 1: okc_launch(okc_attn::attn_fwd_kernel<2, 16, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 8: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 9: okc_launch(okc_attn::attn_fwd_kernel<3, 16, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 16: okc_launch(okc_attn::attn_fwd_kernel<2, 0, true>, grid, dim3(384), (size_t)smem, st, a); break;
    case 64: okc_launch(okc_attn::attn_fwd_kernel<4, 0, false, false, false, false, true>, grid, dim3(640), (size_t)smem, st, a); break;
    case 43: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a); break;
#ifdef ATTN_NWG1
    // timing experiment: one consumer warpgroup per CTA and one CTA per SM (200 KB smem): a lone warpgroup's chain
    case 99: okc_launch(okc_attn::attn_fwd_kernel<1, 0, false>, grid, dim3(256), (size_t)(200 * 1024), st, a); break;
#endif
#ifdef ATTN_V52
    case 52: okc_launch(okc_attn::attn_fwd_kernel<2, 0, false, false, true>, grid, dim3(384), (size_t)smem, st, a); break;
#endif
#ifdef ATTN_V53
    // 2 consumer warpgroups at 240 registers: two S sets (QK(t+1) during softmax(t)), exp turns
    case 53: okc_launch(okc_attn::attn_fwd_kernel<2, 0, false, false, false, false, false, false, true>, grid, dim3(384), (size_t)smem, st, a); break;
#endif
#ifdef ATTN_PIPE_NORR
    case 40: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a); break;  // pipelined, no exp turns
#endif
#ifdef ATTN_RR_STEP_VARIANTS
    case 41: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, false, false, true>, grid, dim3(512), (size_t)smem, st, a); break;  // RR turns, no pipeline
    case 42: okc_launch(okc_attn::attn_fwd_kernel<3, 0, true, false, false, true>, grid, dim3(512), (size_t)smem, st, a); break;   // RR turns + QK overlap
#endif
    default: okc_launch(okc_attn::attn_fwd_kernel<3, 0, true>, grid, dim3(512), (size_t)smem, st, a); break;
  }
  if (nsplit > 1 && !g_attn_merge_host) {  // (with the in-kernel merge the last split's CTA writes the output)
    const int T = B * L;
    okc_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, ws, nsplit, T, (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out,
               c, v_scale);
  }
}
void k_attn_set_cnt(void* p) {
#if ATTN_MERGE
  cudaMemcpyToSymbol(okc_attn::g_attn_cnt, &p, sizeof(p));
  g_attn_merge_host = p != nullptr;
#endif
}
void k_attn_set_prof(void* p) {
#ifdef ATTN_PROF
  cudaMemcpyToSymbol(okc_attn::g_attn_prof, &p, sizeof(p));
#endif
}
void k_attn_init(int smem) {
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + ATTN_CL2_XB);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<4, 0, false, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + ATTN_CL2_XB);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#ifdef ATTN_NWG1
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<1, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
#endif
#ifdef ATTN_V52
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
#ifdef ATTN_V53
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, false, false, false, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
#ifdef ATTN_PIPE_NORR
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
#ifdef ATTN_RR_STEP_VARIANTS
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
}
'''



_CUDA_SRC = r'''#define OKC_PDL 1
#define ATTN_CL2 1
#define ATTN_CL2_XB (128 * 3 * 36 * 4)
// Grouped NVFP4 x BF16 expert GEMM for Muse Spark's MoE (one H200 = 32 local experts).
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//        running wgmma m64nNk16 with the weights as the register A operand).
// sm_80: same data flow with cp.async + mma.sync (correctness testing only).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch (OKC_PDL): every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
#ifndef OKC_PDL
#define OKC_PDL 0
#endif
__device__ __forceinline__ void pdl_enter() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
#ifndef MOE_PROXY_FENCE
#define MOE_PROXY_FENCE 0  // not needed for a WAR on generic reads (free either way)
#endif
// Before lane 0 hands a ring slot back, the whole warp's generic reads of it are ordered before the arrive (a warp
// barrier: the memory model orders the other lanes' LDS before lane 0's release only through it).
#ifndef MOE_SYNCWARP_RELEASE
#define MOE_SYNCWARP_RELEASE 0  // measured: a __syncwarp at the release point costs ~17% of the MoE span (wgmma pipeline)
#endif
// MOE_ALLLANE_RELEASE: every lane arrives on the slot's empty barrier (count 32 per warp), so each lane's own reads are
// ordered before its own arrive without a warp barrier.
#ifndef MOE_ALLLANE_RELEASE
#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free
#endif
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)

namespace okc_moe {

constexpr int KS = 64;        // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes
constexpr int MAX_STAGES = 24;

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }
// Norm weights stay BF16 exactly as given; kernels form 1 + w in fp32 when they load them (the same value an fp32
// (1 + w) table would hold). g1p4: 4 consecutive weights (8-byte aligned) -> 1 + w.
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#else
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#endif
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of a weight block a few stages ahead of its TMA load (fire and forget: no smem, no barrier), so the
// weight stream keeps more bytes in flight than the 4-slot ring holds. MOE_L2PF = distance in stages (0: off).
#ifndef MOE_L2PF
#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)
#endif
#ifndef MOE_L2PF_ALL
#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item
#endif
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
DEVI void rel_sync() {
#if MOE_SYNCWARP_RELEASE
  __syncwarp();
#endif
}
DEVI void slot_proxy_fence() {
#if MOE_PROXY_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
#endif

DEVI void keep_alive(const uint32_t (&a)[4]) {
  asm volatile("" ::"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
}

DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// SwiGLU's x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the epilogue is
// MUFU-bound and the tensor cores idle during it)
DEVI float silu_fast(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
#else
  return x / (1.f + __expf(-x));
#endif
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

#ifndef MOE_XPF256
#define MOE_XPF256 0
#endif
#ifndef MOE_XPFSMALL
#define MOE_XPFSMALL 0
#endif
#ifndef MOE_FINE_TILES
#define MOE_FINE_TILES 1
#endif
#ifndef MOE_FINE_MASK
#define MOE_FINE_MASK 6  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)
#endif

DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
// mma.sync m16n8k16 (bf16 x bf16 -> fp32): the A fragment layout equals one warp's share of the wgmma RS m64 A operand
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

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119.
// MOE_FAST_SCALE (prepare checks that no block scale is zero or subnormal): for a normal E4M3 byte b the bf16 bits of
// value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved up 4): one byte permute
// and one IMAD for the pair.
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;  // [b0, 0, b1, 0] -> (b << 4) + 0x7780 per half
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  // f16 (exact for every e4m3 value) -> bf16 with the exponent rebiased by 112 + 119
  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#else
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint32_t b = (s2 >> (8 * i)) & 0xFF;
    uint32_t e = (b >> 3) & 15, m = b & 7;
    float v = e ? __uint_as_float(((b & 0x7F) << 20) + (120u << 23)) : (float)m * 0.001953125f;
    v *= 6.646139978924579e+35f;  // 2^119
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    r |= (uint32_t)(*reinterpret_cast<uint16_t*>(&h)) << (16 * i);
  }
  return r;
#endif
}

// The scale pair of one k16 step straight from the 32-bit word holding two steps' pairs: the byte permute selects
// bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself, so no shift or mask (hi is a compile-time constant in the unrolled loops).
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// josemiguel (att_kp): a k-block's scale bytes for this thread: MOE_KP = 2 bytes (rows g, g+8 of block t) in .x;
// else the 8 bytes of the 4 k16 steps
DEVI uint2 ld_scales(const uint8_t* ptr) {
#if MOE_KP
  return make_uint2((uint32_t)*reinterpret_cast<const uint16_t*>(ptr), 0u);
#else
  return *reinterpret_cast<const uint2*>(ptr);
#endif
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled). The repack places each code's bits so that one rotate and
// one mask put it in place: a register half holds (sign << 15 | magnitude << 6), which as bf16 bits is exactly
// e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119. Bit positions in q (sign, m2, m1, m0):
//   a0 (row g):    code A (15, 8, 7, 6),   code B (31, 24, 23, 22)    q & M
//   a1 (row g+8):  code A (21, 14, 13, 12), code B (5, 30, 29, 28)    rotr(q, 6) & M
//   a2 (row g):    code A (25, 18, 17, 16), code B (9, 2, 1, 0)       rotr(q, 10) & M
//   a3 (row g+8):  code A (11, 4, 3, 10),  code B (27, 20, 19, 26)    rotl(q, 4) & 0x81808180 | rotr(q, 4) & 0x00400040
// (9 ALU ops for 8 weights, no IMAD shifts; the repack in the template writes this layout.)
// MOE_DQ7 (moe agent's layout, via the scout): 7 integer-pipe ops + 2 IMAD shifts per 8 weights. Two of the shifts
// become multiplies by 16 / 64 held in registers (m16 = 16 + opaque 0, m64 = 64 + opaque 0), which run on the FMA pipe
// as IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
#ifndef MOE_DQ7
#define MOE_DQ7 1
#endif
// josemiguel (att_kp) MOE_DQ8: the only 8-op lossless unpack (moe/work/att_dq): 7 integer-pipe ops + 1 IMAD. The
// prepare-time repack stores each DQ7 word bit b at bit DQ8_PERM[b] (_repack), and then
//   a0 = q & M,  a1 = rotl(q, 10) & M,  a2 = rotl(q, 13) & M,  a3 = ((q & 0x001B001B) * 0x4108) & M
// (0x4108 = 2^3 + 2^8 + 2^14: three carry-free copies of the 8 premasked bits) equal the DQ7 registers for all 2^32 words.
#ifndef MOE_DQ8
#define MOE_DQ8 0
#endif
// josemiguel (att_kp) MOE_KP: scale-block K order inside each 64-K chunk (see _repack): lane t's 16 weights per row and
// chunk are logical block t, so the k-block's scales are 2 bytes per thread (rows g, g+8) at soff + 2t, decoded once.
#ifndef MOE_KP
#define MOE_KP 0
#endif
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
#if MOE_DQ8
  (void)m16; (void)m64;
  const uint32_t r0 = q & M;
  const uint32_t r1 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 13) & M;
  const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & M;
#elif MOE_DQ7
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
#else
  const uint32_t r0 = q & M;
  const uint32_t r1 = __funnelshift_r(q, q, 6) & M;
  const uint32_t r2 = __funnelshift_r(q, q, 10) & M;
  const uint32_t r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
// sm_80 reference MMA: one warp's 16 rows x N tokens, B fragments read straight from the swizzled tile.
template <int N>
DEVI void mma_sm80(float (&d)[128], const uint32_t (&a)[4], const uint8_t* xs, int j, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int jj = 0; jj < N / 8; ++jj) {
    const int tok = jj * 8 + g;
    const uint8_t* row = xs + tok * 128;
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[4 * jj]), "+f"(d[4 * jj + 1]), "+f"(d[4 * jj + 2]), "+f"(d[4 * jj + 3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}
#endif

struct Args {
  const uint8_t* wrep;   // [E][NT][KS][WBLK]
  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;     // (expert, row0, n, 0)
  const int* ntiles;     // device scalar
  const float* gscale;   // [E]
  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int smem_bytes;
  int* counter;          // persistent kernel work queue (zeroed before launch)
  int flags;             // experiments only (0 in production): bit 2 = skip the NVFP4 conversion
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};
#ifndef MOE_OPAQUE_MUL
#define MOE_OPAQUE_MUL 1
#endif

template <int N, bool GATED>
DEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,
                        int ntile, int* done = nullptr) {
  const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;  // opaque multipliers (IMAD shifts)
  const int ctid = threadIdx.x - 128;  // 0..255
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans
#endif
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  float acc[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t afrag[2][4];
  int s = 0, prev_s = 0;
  uint32_t ph = 0;
  for (int ks = 0; ks < KS; ++ks) {
    mbar_wait(bars + 8 * s, ph);
    uint8_t* st = ring + s * stride;
    const uint4 wq = *reinterpret_cast<const uint4*>(st + N * 128 + ((wg * 4 + w) * 32 + lane) * 16);
    const uint2 sc = ld_scales(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8 + (MOE_KP ? 2 * t : 0));  // josemiguel: KP
    const uint32_t skp = MOE_KP ? scale_pair_sel(sc.x, 0, m16) : 0u;  // josemiguel: KP, one decode per k-block
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t desc = desc_sw128(smem_u32(st));
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
      const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
      convert8(q, MOE_KP ? skp : scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);  // josemiguel: KP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      wg_fence();
      wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
      wg_commit();
      wg_wait<1>();
#else
      mma_sm80<N>(acc, afrag[j & 1], st, j, lane);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // steps 0-2 of this stage are complete: every wgmma reading the previous stage is done
    if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }
#else
    __syncwarp();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * s);
#endif
    prev_s = s;
    if (++s == nst) { s = 0; ph ^= 1; }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();
#endif
  // ---- epilogue ----
  const float cs = p.gscale[e] * 128.f;  // weights were scaled by 2^-7
  named_bar_sync(1, 256);               // every consumer is done reading the ring
  uint8_t* stg = ring;
  if constexpr (GATED) {
    // rows g / g+8 of each 16-row slice are gate / up of inter column c = 8*slice + g
    const int q = wg * 4 + w;
#pragma unroll
    for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;
        const float h = silu_fast(gt) * up;
        const int tok = 8 * jj + 2 * t + b;
        *reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);
      }
    }
    named_bar_sync(1, 256);
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
    const uint4* src = reinterpret_cast<const uint4*>(stg);
    for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
    if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
      __threadfence();
      named_bar_sync(1, 256);
      if (ctid == 0) atomicAdd(done, 1);
    }
  } else {
    // output columns (within the 128-wide ntile) c0 = 16*slice + g, c1 = c0 + 8; staging rows of 272 B
    const int c0 = (wg * 4 + w) * 16 + g;
#pragma unroll
    for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tok = 8 * jj + 2 * t + b;
        __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tok * 272);
        r[c0] = __float2bfloat16_rn(acc[4 * jj + b] * cs);
        r[c0 + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + b] * cs);
      }
    }
    named_bar_sync(1, 256);
    for (int i = ctid; i < N * 16; i += 256) {
      const int tok = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tok) * 4096 + ntile * 128) * 2 + c * 16) =
          *reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);
    }
  }
}

template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(Args p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);  // full[MAX_STAGES], empty[MAX_STAGES]
  uint8_t* ring = base + 1024;
  const int ring_bytes = p.smem_bytes - 1024 - (int)pad;
  const int ntile = blockIdx.x;
  const int ntiles = *p.ntiles;
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup ----------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
#endif
    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int stride = (n * 128 + WBLK + 1023) & ~1023;
      int nst = ring_bytes / stride;
      nst = nst > MAX_STAGES ? MAX_STAGES : nst;
      if (threadIdx.x == 0) {
        for (int s = 0; s < nst; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          mbar_init(bars + 8 * s, 1);
#else
          mbar_init(bars + 8 * s, 128);
#endif
          mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
      }
      __syncthreads();
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      const uint32_t xbytes = n * 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (threadIdx.x == 0) {
        for (int ks = 0; ks < KS; ++ks) {
          const int s = ks % nst;
          const uint32_t ph = (ks / nst) & 1;
          mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * s;
          mbar_expect_tx(full, xbytes + WBLK);
          const uint32_t dst = smem_u32(ring + s * stride);
          bulk_g2s(dst, xsrc + (size_t)ks * xbytes, xbytes, full);
          bulk_g2s(dst + xbytes, wsrc + (size_t)ks * WBLK, WBLK, full);
        }
      }
#else
      const int nchunk = (xbytes + WBLK) / 16;
      for (int ks = 0; ks < KS; ++ks) {
        const int s = ks % nst;
        const uint32_t ph = (ks / nst) & 1;
        mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
        const uint32_t dst = smem_u32(ring + s * stride);
        for (int i = threadIdx.x; i < nchunk; i += 128) {
          const uint8_t* src = i * 16 < (int)xbytes ? xsrc + (size_t)ks * xbytes + i * 16
                                                    : wsrc + (size_t)ks * WBLK + (i * 16 - xbytes);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * s) : "memory");
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
#endif
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int s = 0; s < nst; ++s) {
          mbar_inval(bars + 8 * s);
          mbar_inval(bars + 8 * MAX_STAGES + 8 * s);
        }
      }
      __syncthreads();
    }
  } else {
    // ---------------- consumer warpgroups ----------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int stride = (n * 128 + WBLK + 1023) & ~1023;
      int nst = ring_bytes / stride;
      nst = nst > MAX_STAGES ? MAX_STAGES : nst;
      __syncthreads();
      switch (n) {
        case 32: consumer_tile<32, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
        case 64: consumer_tile<64, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
        case 128: consumer_tile<128, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96: consumer_tile<96, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 2
        case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 4
        case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 8
        case 224: consumer_tile<224, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#endif
        default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
      }
      __syncthreads();
      __syncthreads();
    }
  }
}

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
constexpr int NSLOT = 2;        // sm_80 testing: 163 KB of shared memory
#else
constexpr int NSLOT = 4;
#endif
constexpr int STG_BYTES = 45056; // epilogue staging

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#ifndef MOE_KPS32
#define MOE_KPS32 4
#endif
#ifndef MOE_KPS64
#define MOE_KPS64 2
#endif
#ifndef MOE_KPS128
#define MOE_KPS128 2
#endif
#ifndef MOE_GROUP4_MAX
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
#endif
// tile widths: 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a stage), 160..256 in steps of 32 (one
// k-block a stage; MOE_FINE_TILES: an expert's last tile is its remaining rows rounded up to 32, not to 128/256)
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the 64 k-blocks (Oct 26: the search's
// "kps64_4 +0.16%" was a kernel writing 8 KB past each slot: 4 x (64 x 128 + 4608) = 51200 > SLOT)
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory (fused sm_90 kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;   // CIT (GEMM2): the tile's first row and real row count
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
#endif
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
#endif
}

// pubq (fused sm_90 kernel): instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base + 240,
// consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store fence.
#ifndef MOE_CONS_FIRST
#define MOE_CONS_FIRST 0  // fused kernel: consumers at threads 0..255, producer + publisher warps at 256..319 (320
                          // threads: 200 registers for every thread at launch, no setmaxnreg)
#endif
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)  // first consumer thread
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)  // first producer thread
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
#ifndef MOE_IMAD_MAXN
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
#endif
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans
#endif
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
#ifndef MOE_G4_96
#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)
#endif
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain
#ifndef MOE_NACC2
#define MOE_NACC2 1
#endif
  // MOE_NACC2 = 0: one accumulator everywhere, so a row's sums do not depend on its tile size (bitwise-deterministic
  // outputs even though the router places rows with atomics)
  // MOE_NACC4 (tiles up to MOE_NACC4_MAXN tokens): the k16 steps of a group also alternate between two sets, so each
  // group is two short dependency chains instead of one of four (four accumulator sets in all)
#ifndef MOE_NACC4
#define MOE_NACC4 1
#endif
#ifndef MOE_NACC4_MAXN
#define MOE_NACC4_MAXN 32
#endif
  // MOE_TRI (N=32 tiles): three A-fragment buffers and three accumulator sets rotate with the k-block index, so a
  // k-block's conversion runs while the two previous k-blocks' MMA groups are in flight (wait<2> instead of wait<1>)
#ifndef MOE_TRI
#define MOE_TRI 0  // 13:50: C7511 (wgmma serialized, register pressure in the fused kernel) -> 15.5 vs 12.2 us per N=32 item
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MOE_TRI_ARCH 1
#else
#define MOE_TRI_ARCH 0
#endif
  constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;
  constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);
  float acc[128];
  float acc2[128];  // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  // N=32 tiles may keep more MMA groups in flight (MOE_SMALL_WAIT groups behind; 4 A-fragment buffers indexed by the
  // k-block within the 4-k-block stage); otherwise two buffers (k-block parity) and one group behind
#ifndef MOE_SMALL_WAIT
#define MOE_SMALL_WAIT 1
#endif
  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#ifndef MOE_MMA32
#define MOE_MMA32 0  // N=32 tiles: mma.sync m16n8k16 per warp instead of wgmma, skipping the 8-token groups past the
                     // tile's real rows (tiles[].w): the tensor work follows the tokens, not the 32-row tile
#endif
  constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
  const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
  constexpr int AFB = DEEP ? 4 : 2;
  uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8 + (MOE_KP ? 2 * t : 0);  // josemiguel: KP
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = ld_scales(ring + slot * SLOT + KPS * XB + soff);
  constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;
  if constexpr (TRI) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t af3[3][4][4];
    // one 4-k-block stage; P = (global k-block index of kk = 0) mod 3, so buffer / accumulator b = (P + kk) % 3 is a
    // compile-time index once the kk loop is unrolled
    auto stage = [&]<int P>(int it) {
      uint8_t* st = ring + slot * SLOT;
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
        nsc = ld_scales(st + KPS * XB + soff);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int b = (P + kk) % 3;
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        const uint32_t skp = MOE_KP ? scale_pair_sel(sc.x, 0, m16) : 0u;  // josemiguel: KP
        if (kk + 1 < 4) {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = ld_scales(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
        const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, MOE_KP ? skp : scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);  // buffer b's last group (3 k-blocks ago) is complete
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<2>();
        // after the wait at kk = 1 only this stage's k-blocks 0 and 1 may still run: the previous slot is free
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
#endif
  } else {
#ifndef MOE_HOIST
#define MOE_HOIST 1  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
#endif
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t dbase = desc_sw128(smem_u32(st));
#endif
    if (!XPF && it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = ld_scales(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      const uint32_t skp = MOE_KP ? scale_pair_sel(sc.x, 0, m16) : 0u;  // josemiguel: KP, one decode per k-block
      if (kk + 1 < KPS) {
#ifdef MOE_DBG_NOLDS  // timing experiment only (wrong results): no per-k-block weight/scale loads inside a stage
        if (false) {
#else
        if (MOE_HOIST) {
#endif
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
          nsc = ld_scales(sbase + (kk + 1) * WBLK);
        } else {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = ld_scales(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
      } else if (XPF && it + 1 < KS / KPS) {
        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
        nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
        nsc = ld_scales(ring + ns * SLOT + KPS * XB + soff);
      }

      uint8_t* xs = st + kk * XB;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
#endif
      if constexpr (GROUP4) {
#ifdef MOE_DBG_NOCONV  // timing experiment only (wrong results): A fragments from the codes without conversion
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          uint32_t* af = afrag[(DEEP ? kk : (kk & 1)) * 4 + j];
          af[0] = q; af[1] = q ^ sc.x; af[2] = q ^ sc.y; af[3] = q + 1;
        }
#else
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#ifdef MOE_DBG_NOLDS
          const uint32_t q = (j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w) ^ (uint32_t)(kk * 0x01010101);
#else
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
#endif
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
#ifdef MOE_DBG_CONSTSCALE  // timing experiment only (wrong results): no scale decode
          (void)sw;
          convert8(q, 0x77807780u + (uint32_t)(kk * 4 + j), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#else
          convert8(q, MOE_KP ? skp : scale_pair_sel(sw, j & 1, m16), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#endif
        }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if constexpr (MMA32) {
          // B fragments from the 128B-swizzled token rows: ldmatrix.x4 = (group 2q, k lo), (2q, k hi), (2q+1, lo),
          // (2q+1, hi); lane l addresses row 8*(2q + (l>>4)) + (l&7), 16-byte chunk (2j + ((l>>3)&1)) ^ (l&7)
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
          if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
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
          // the previous stage's last group completes once MOE_SMALL_WAIT - 1 k-blocks of this stage are issued
          if (kk == MOE_SMALL_WAIT - 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
        } else {
          wg_wait<1>();
          // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
          if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
        }
        }  // !MMA32
#else
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_sm80<N>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], xs, j, lane);
#endif
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, MOE_KP ? skp : scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
#else
          mma_sm80<N>(acc, afrag[j & 1], xs, j, lane);
#endif
        }
      }
    }
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    __syncwarp();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * slot);
#endif
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();
  rel_sync();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
#endif
  }  // !TRI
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
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e] * 128.f;
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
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
#else
#pragma unroll
    for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;
        const float h = silu_fast(gt) * up;
        const int tok = 8 * jj + 2 * t + b;
        *reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);
      }
    }
#endif
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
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
#else
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int tl = 8 * jj + 2 * t + b;  // token within this half
          const int ai = 4 * (jj + half * 16) + b;
          __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
          r[c0] = __float2bfloat16_rn(acc[ai] * cs);
          r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
        }
      }
#endif
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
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

template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_persistent(Args p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);  // full[NSLOT], empty[NSLOT], ifull[2], iempty[2]
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  const int nitems = *p.ntiles * p.NT;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(bars + 8 * s, 1);
#else
      mbar_init(bars + 8 * s, 128);
#endif
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(p.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const int tile = item / p.NT, ntile = item - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        for (int it = 0; it < KS / kps; ++it) {
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * (xb + WBLK));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    }
#else
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
      if (threadIdx.x == 0) iring[k] = atomicAdd(p.counter, 1);
      named_bar_sync(3, 128);
      const int item = iring[k];
      named_bar_sync(3, 128);
      if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
      if (item >= nitems) break;
      const int tile = item / p.NT, ntile = item - tile * p.NT;
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int kps = kps_for(n);
      const int xb = n * 128;
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      for (int it = 0; it < KS / kps; ++it) {
        mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
        const uint32_t dst = smem_u32(ring + slot * SLOT);
        const int nx = kps * xb / 16, nw = kps * WBLK / 16;
        for (int i = threadIdx.x; i < nx + nw; i += 128) {
          const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
        if (++slot == NSLOT) { slot = 0; ph ^= 1; }
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);  // every consumer has read the item
      if (MOE_ALLLANE_RELEASE || threadIdx.x == 128) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) break;
      k ^= 1;
      if (k == 0) iph ^= 1;
      const int tile = item / p.NT, ntile = item - tile * p.NT;
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      switch (n) {
        case 32: consumer_item<32>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
        case 64: consumer_item<64>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
        case 128: consumer_item<128>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96: consumer_item<96>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 2
        case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 4
        case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 8
        case 224: consumer_item<224>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#endif
        default: consumer_item<256>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
      }
    }
  }
}

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedArgs {
  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  unsigned long long* dbg;  // optional per-item timeline: [item][start ns, end ns, smid, cta] (nullptr: off)
  int flags;       // bit 8: fine remainder tiles (FINE instantiation); experiments: bit 0 = load X only for an item's first stage, bit 1 = same for W
  // CIT (combine in the tail; cit == nullptr: off): the last GEMM2 n-tile item of a tile counts its tokens' routes down
  // (tok_left, set by the route kernel); a token whose routes are all done goes into the combine queue cq (cleared by the
  // route kernel; no-route tokens queued by the gather); CTAs out of expert items pop tokens and write their combined
  // rows (the separate combine launch is gone). All counters are zeroed per call inside the graph (boundary kernel).
  int* cit;        // [max tiles] GEMM2 n-tiles finished per tile
  int* qctl;       // [0] queue head (pops), [1] queue tail (pushes), [2] error flag (a spin limit hit)
  int* tok_left;   // [T] local routes of each token not yet finished
  int* cq;         // [T] combine queue: token + 1 (0: not yet written)
  const int* row_tok;  // [rows] token of each routed row
  const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;  // the combine's inputs
  __nv_bfloat16* out;  // [T, 4096] combined expert output
  int T;
};

#ifndef MOE_FINE_NOINLINE
#define MOE_FINE_NOINLINE 0  // 1: the extra widths as separate functions -> ptxas C7510 (wgmma pipeline crossing a call): whole kernel serialized
#endif
template <int N>
__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                                              int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                                              volatile long long* pubq, int nreal = 256) {
  consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);
}

// ---- CIT: combine in the tail of the fused expert kernel ----
// The 256 consumer threads of a CTA with no expert items left pop tokens from the combine queue and write each one's
// combined row, with the CUDA combine's arithmetic (moe_combine_kernel): every local route's y row times (1 + w),
// RMS-normalized on its own (eps 1e-8), times its routing weight, summed in route order k = 0..7 (two routes' rows in
// flight, one block reduction per pair). The order is fixed per token, so the result does not depend on which CTA
// combines it or when (deterministic). y rows were written by other CTAs during this kernel: L2 loads (ld.global.cg)
// after the acquire chain (item releases -> done2 RMW -> tok_left acq_rel RMWs -> queue store release -> acquire here).
#ifndef MOE_CIT
#define MOE_CIT 0  // combine in the tail (Oct 26: measured 2.5-3x slower than the combine kernel; TRICKS 5.16): compiled out
#endif
#ifndef CIT_BACKOFF_NS
#define CIT_BACKOFF_NS 500
#endif
#ifndef CIT_SPIN_NS
#define CIT_SPIN_NS 200000000ull  // 200 ms: a queue slot never written sets the error flag (fa.qctl[2]) instead of hanging
#endif
// a completed GEMM2 tile counts down the routes of its rows' tokens; a token whose last route this was is queued
__noinline__ __device__ void cit_release(const int* row_tok, int* tok_left, int* qctl, int* cq, int r0, int nreal, int lane) {
  // (the caller's fence.acq_rel.gpu after acquiring the tile's items is the release side; the counts go down with
  // relaxed RMWs, issued together (up to 8 per lane, 256 rows); a token's last decrementer fences again (acquire side)
  // before the queue store with release: fence + relaxed RMW patterns on both ends)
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
DEVI uint4 ldcg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cit_combine_token(const FusedArgs& fa, int tok, const float (&g)[16], float (*red)[8], int ctid) {
  // routes in order k = 0..7 (compile-time indices: no local-memory arrays), one double-buffered block reduction each
  const int lane = ctid & 31, warp = ctid >> 5;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  int b = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int l = fa.lid[tok * 8 + k];
    if (l >= 0) {  // uniform across the CTA (one token)
      const int row = fa.rrow[tok * 8 + k];
      const float wt = fa.topw[tok * 8 + k];
      const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)row * 4096 + ctid * 16;
      const uint4 v0 = ldcg16(src), v1 = ldcg16(src + 8);
      const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
      const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
      float x[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
        x[2 * i] = f.x * g[2 * i]; x[2 * i + 1] = f.y * g[2 * i + 1];
        x[8 + 2 * i] = q.x * g[8 + 2 * i]; x[8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) red[b][warp] = ss;
      named_bar_sync(1, 256);  // (double buffer: a buffer is rewritten only after the next route's barrier)
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += red[b][w];
      const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wt;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += x[i] * sc;
      b ^= 1;
    }
  }
  uint4 o0, o1;
  __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  uint4* dst = reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + ctid * 16);
  dst[0] = o0;
  dst[1] = o1;
}
DEVI void cit_combine(const FusedArgs& fa, int ctid, uint8_t* base) {
  // warp 0 lane 0 is the CTA's only poller of the global queue (with backoff: thousands of pollers slowed the last
  // expert items down); it hands tokens to warps 1..7 through shared-memory slots (token + 1, 0 = empty, -1 = done);
  // each combining warp takes one token at a time
  volatile int* slot = reinterpret_cast<volatile int*>(base + 768);  // [8]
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
          if (v != 0)  // release (CTA scope): the combining warp's acquire of the slot orders its row loads after ours
            asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(slot + w))), "r"(v) : "memory");
          idle = false;
        }
        if (done) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
        if (idle) __nanosleep(CIT_BACKOFF_NS);
      }
      for (int w = 1; w < 8; ++w) {  // done: each warp gets -1 once its slot is free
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
    // local routes in order, two at a time; pass 1 issues all 16 chunk loads of both rows at once (L1-allocating: the
    // rows were never read on this SM, and L1 starts clean each launch) for their RMS, pass 2 re-reads them from L1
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
#ifndef MOE_EARLY_INIT
#define MOE_EARLY_INIT 0  // 1: shared-memory barrier setup before the PDL wait (overlaps the gather's tail)
#endif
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
  // publisher queue (sm_90): count at base + 240, 32 done-pointers at base + 256
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(bars + 8 * s, 1);
#else
      mbar_init(bars + 8 * s, 128);
#endif
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  if constexpr (MOE_EARLY_INIT) pdl_enter();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
        if (pf) {  // the item's first stages: a head start while the previous item's last stages are consumed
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
      // publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their next
      // item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope release
      // and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - (MOE_PB + 32);
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
#if MOE_ALLLANE_RELEASE  // every lane acquires the count itself, so its own entry and staging reads are ordered after it
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
#else
        if (lane == 0) asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);
#endif
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
#if MOE_ALLLANE_RELEASE  // every lane releases the staging buffer itself (same value), after its own reads
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
          int old = -1;
          if (lane == 0) {
#if !MOE_ALLLANE_RELEASE
            asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              old = atomicAdd(d, 1);
            }
          }
          if (MOE_CIT && kind == 1 && d != nullptr) {  // CIT: a GEMM2 item; the tile's last one counts its tokens' routes down
            old = __shfl_sync(0xffffffffu, old, 0);
            __syncwarp();  // (memory ordering: lane 0's acquire of the other items' releases, before every lane's release)
            if (old == fa.g2.NT - 1) {
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              // (entry seen & 7 is rewritten only for job seen + 8, after this job: safe to read its rows here)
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
#else
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
      if (threadIdx.x == 0) iring[k] = atomicAdd(fa.g1.counter, 1);
      named_bar_sync(3, 128);
      const int item = iring[k];
      named_bar_sync(3, 128);
      if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
      if (item >= nitems) break;
      const bool second = item >= n1;
      const Args& p = second ? fa.g2 : fa.g1;
      const int it2 = second ? item - n1 : item;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      if (second) {
        if (threadIdx.x == 0) {
          while (atomicAdd(fa.done + tile, 0) < fa.g1.NT) __nanosleep(64);
          __threadfence();
        }
        named_bar_sync(3, 128);
      }
      const int kps = kps_for(n);
      const int xb = n * 128;
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      for (int it = 0; it < KS / kps; ++it) {
        mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
        const uint32_t dst = smem_u32(ring + slot * SLOT);
        const int nx = kps * xb / 16, nw = kps * WBLK / 16;
        for (int i = threadIdx.x; i < nx + nw; i += 128) {
          const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
        if (++slot == NSLOT) { slot = 0; ph ^= 1; }
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
    int k = 0;
    uint32_t iph = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    volatile long long* pq = pubq;
#else
    volatile long long* pq = nullptr;
#endif
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
#endif
#ifndef CIT_DBG_NOCOMBINE
#define CIT_DBG_NOCOMBINE 0  // timing experiment only: the per-item release path without the tail combine
#endif
        if (MOE_CIT && fa.cit != nullptr && !CIT_DBG_NOCOMBINE) cit_combine(fa, threadIdx.x - MOE_CB, base);  // CIT: combine finished tokens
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
#ifndef MOE_ONLY_SMALL  // experiment: a fused kernel with only the small-tile paths (registers for N <= 64 only)
        case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<96>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<96, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 2
        case 160:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 4
        case 192:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 8
        case 224:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<224>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<224, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#endif
        default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#endif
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

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else (MOE_FINE_TILES) the rows rounded up to 32
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
#if MOE_FINE_TILES
  if (!fine) return r <= 128 ? 128 : 256;
  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
  if (r <= 128) return 128;
  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
  return 256;
#else
  return r <= 128 ? 128 : 256;
#endif
}
#ifndef MOE_SPLIT_REM
#define MOE_SPLIT_REM 1
#endif
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64 (cheaper than
// one 256-row tile: ~22 + 11..16 vs ~41 us per weight n-tile item)
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = order >> 8;  // bit 8: fine remainder tiles (the expert kernel must be the FINE instantiation)
  order &= 255;
  // Tile list order (the persistent kernel takes items from it through an atomic counter):
  //   0: expert order; 1: biggest first (all 256-row tiles, then 128, 64, 32: longest-processing-time);
  //   2: the 256/128-row (compute-bound) tiles biggest first with the 64/32-row (weight-streaming) tiles spread
  //      between them, the last fifth of the small tiles at the end.
  // Each expert's rows stay contiguous (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224, 192, 160, 128, 96 ("big", tensor-bound), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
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
  if (order == 0) {
    const int t0 = incl[9] - nt;
    for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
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
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

__global__ void moe_plan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                                int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order) {
  pdl_enter();
  plan_warp(counts, offsets, tiles, ntiles, rows_per_expert, order, threadIdx.x);  // 32 threads
}

// ---- normalize the pooler output and scatter each token's row into its local routes' tile slots ----
// p: [T, 4096] bf16; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows; rrow[t*8+k] = row (or -1)
#ifndef MOE_GATHER_MINB
#define MOE_GATHER_MINB 1
#endif
#ifndef MOE_PADFILL_PARTS
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
#endif
// PLAN: the block works out the expert offsets itself (one warp scan over the 32 counts) and block 0 also writes the
// whole plan (offsets, tile list, tile count, rows per expert) for the expert kernel: no separate plan launch.
template <bool PLAN>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                                                         const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                                                         const int* __restrict__ pos, const int* __restrict__ offsets_in,
                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                                                         int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                                                         int* __restrict__ rows_out = nullptr, int order = 0,
                                                         int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                                                         int* __restrict__ qtail = nullptr) {
#ifndef MOE_GATHER_GPRE
#define MOE_GATHER_GPRE 0  // 1: the norm weight (1 + w, a constant) is loaded before the PDL wait
#endif
  // josemiguel (att_kp) MOE_KP: thread (stage tid/4, j = tid%4) owns the logical elements 16i + 4j .. 16i + 4j + 3
  // (i = 0..3) of its 64-wide stage instead of 16j .. 16j + 15; it stores physical chunk 2j as their pairs 0 (words
  // i = 0..3) and chunk 2j + 1 as their pairs 1: physical P = 16j' + 8h + 2t + b holds logical 16t + 4j' + 2h + b.
#if MOE_KP
#define GATHER_EOFF(tid_, i_) (((tid_) >> 2) * 64 + 16 * (i_) + 4 * ((tid_) & 3))
#else
#define GATHER_EOFF(tid_, i_) ((tid_) * 16 + 4 * (i_))
#endif
#if MOE_GATHER_GPRE
  float4 gpre[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) gpre[i] = g1p4(gw + GATHER_EOFF(threadIdx.x, i));
#endif
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
  __shared__ float red[8];
  __shared__ int off_s[32];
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
      if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
    }
    offsets = off_s;
  }
  if (tok >= T) {
    if constexpr (PLAN) __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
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
  // thread handles elements [16*tid, 16*tid+16): stage tid/4, chunks 2*(tid%4), 2*(tid%4)+1
#if MOE_KP  // josemiguel (att_kp): f[4i .. 4i+3] = logical elements GATHER_EOFF(tid, i) .. + 3
  const uint2* src = reinterpret_cast<const uint2*>(p + (size_t)tok * 4096);
  const uint2 l0 = src[GATHER_EOFF(tid, 0) >> 2], l1 = src[GATHER_EOFF(tid, 1) >> 2], l2 = src[GATHER_EOFF(tid, 2) >> 2],
              l3 = src[GATHER_EOFF(tid, 3) >> 2];
  uint4 v0 = make_uint4(l0.x, l0.y, l1.x, l1.y), v1 = make_uint4(l2.x, l2.y, l3.x, l3.y);
#else
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
#endif
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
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
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      if (row_tok != nullptr) row_tok[row0 + lr] = tok;  // CIT: which token a GEMM2 row belongs to
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
    if (cq != nullptr) {  // CIT: a token without local routes is ready now (its combine writes zeros)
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
#if MOE_GATHER_GPRE
    const float4 gg = gpre[i];
#else
    const float4 gg = g1p4(gw + GATHER_EOFF(tid, i));  // josemiguel: KP order
#endif
    __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
    outw[2 * i] = bf162_u32(a);
    outw[2 * i + 1] = bf162_u32(b);
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
#if MOE_KP  // josemiguel (att_kp): chunk 2j = pair 0 of each group i, chunk 2j + 1 = pair 1
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[2], outw[4], outw[6]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[1], outw[3], outw[5], outw[7]);
#else
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
#endif
  }
}

// ---- routing: top-8 experts per token from the router logits (hi + lo halves), one warp per token ----
// Same math and tie-break as the Triton reference version (sigmoid(logit / sqrt(32)), + bias for selection, the
// highest biased score first, lowest expert index on ties; weights = selected scores / their sum), but each lane
// holds 8 experts and the 8 rounds of arg-max are warp shuffles (no block barriers). Local routes (experts
// local_start .. +31) get a row position from a per-expert counter: positions are first taken from block-local
// shared-memory counters, then each block reserves its range with one global atomic per expert (hot experts take
// thousands of routes, and per-route global atomics on one address serialize).
#ifndef ROUTE_WARPS
#define ROUTE_WARPS 16  // v69: 16 measured +0.06% over 32
#endif
__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_route_kernel(const float* __restrict__ logits,
                                                                     const float* __restrict__ bias,
                                                                     const int* __restrict__ lstart, int* __restrict__ ids,
                                                                     float* __restrict__ wout, int* __restrict__ lid,
                                                                     int* __restrict__ pos, int* __restrict__ cnt, int T,
                                                                     int* __restrict__ tok_left = nullptr, int* __restrict__ cq = nullptr) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int e_mine = 0, loc = 0, lpos = 0;
  bool local = false;
  float w_mine = 0.f;
  if (t < T) {
    const float* lg = logits + (size_t)t * 512;
    float sv[8], bv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = lane + 32 * j;
      const float x = (lg[e] + lg[256 + e]) * 0.1767766952966369f;
      sv[j] = 1.f / (1.f + expf(-x));
      bv[j] = sv[j] + bias[e];
    }
    int sel_e[8];
    float sel_s[8];
#ifndef ROUTE_REDUX
#define ROUTE_REDUX 1  // (Oct 26: bit-identical, route 7.6 -> 6.4 us at 753) 1: warp argmax by two REDUX reductions (max of order-preserving keys, then the lowest expert)
#endif
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bvv = bv[0];
      int be = lane;
#pragma unroll
      for (int j = 1; j < 8; ++j) {  // ascending expert index within the lane: strict > keeps the lowest on ties
        if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
      }
#if ROUTE_REDUX
      {
        const uint32_t u = __float_as_uint(bvv);
        const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // unsigned order == float order
        const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
        be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);  // lowest expert on ties
      }
#else
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bvv, off);
        const int oe = __shfl_xor_sync(0xffffffffu, be, off);
        if (ov > bvv || (ov == bvv && oe < be)) { bvv = ov; be = oe; }
      }
#endif
      float mys = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j == (be >> 5)) mys = sv[j];
      }
      sel_s[k] = __shfl_sync(0xffffffffu, mys, be & 31);
      sel_e[k] = be;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (lane + 32 * j == be) bv[j] = -INFINITY;
      }
    }
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += sel_s[k];
    e_mine = sel_e[0];
    float sk = sel_s[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
    }
    w_mine = sk / (sum + 1e-15f);
    loc = (e_mine - *lstart + 256) % 256;
    local = lane < 8 && loc < 32;
    if (local) lpos = atomicAdd(&s_cnt[loc], 1);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (t < T && tok_left != nullptr) {  // CIT: the token's local route count, and its combine-queue slot cleared
    const unsigned lm = __ballot_sync(0xffffffffu, local);
    if (lane == 0) {
      tok_left[t] = __popc(lm);
      cq[t] = 0;
    }
  }
  if (t < T && lane < 8) {
    ids[t * 8 + lane] = e_mine;
    wout[t * 8 + lane] = w_mine;
    lid[t * 8 + lane] = local ? loc : -1;
    pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
  }
}

// ---- combine: out[t] = sum over t's local routes of norm(y[row] * pw) * w, one block of 256 threads per token ----
// (the post-expert norm: scale by pw = 1 + w first, then RMSNorm with eps 1e-8). The token's local routes (about two of
// its eight) are compacted first; their sums of squares share one block reduction, and the second pass re-reads each
// route row from L1/L2. Few registers, so several blocks per SM keep enough loads in flight.
__global__ void __launch_bounds__(256) moe_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
                                                          const int* __restrict__ lid, const float* __restrict__ topw,
                                                          const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out) {
  // one token per block, 16 elements per thread: each local route's row post-normed on its own (rsqrt of its mean
  // square + 1e-8, times g_post_expert_norm), weighted by its routing weight, summed (as the Triton _combine_kernel);
  // up to 4 routes' rows in flight at once, one block reduction per group of 4
  pdl_enter();
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[4][8];
  int rows[8];
  float wts[8];
  int nl = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int l = lid[tok * 8 + k];
    if (l >= 0) {
      rows[nl] = rrow[tok * 8 + k];
      wts[nl] = topw[tok * 8 + k];
      ++nl;
    }
  }
  float g[16];
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 q = g1p4(pw + tid * 16 + 4 * i);
      g[4 * i] = q.x; g[4 * i + 1] = q.y; g[4 * i + 2] = q.z; g[4 * i + 3] = q.w;
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#ifndef COMB_GROUP
#define COMB_GROUP 2
#endif
  for (int k0 = 0; k0 < nl; k0 += COMB_GROUP) {
    float x[COMB_GROUP][16];
    float ss[COMB_GROUP];
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      ss[u] = 0.f;
      if (k0 + u < nl) {
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
        const uint4 v0 = src[0], v1 = src[1];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
          x[u][2 * i] = f.x * g[2 * i]; x[u][2 * i + 1] = f.y * g[2 * i + 1];
          x[u][8 + 2 * i] = q.x * g[8 + 2 * i]; x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) ss[u] += x[u][i] * x[u][i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[u][i] = 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();  // the previous group's red[] has been read
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < COMB_GROUP; ++u) red[u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[u][w];
        const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += x[u][i] * sc;
      }
    }
  }
  uint4 o0, o1;
  __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 16);
  dst[0] = o0;
  dst[1] = o1;
}

}  // namespace okc_moe

namespace okc_moe {
// ---- residual boundary: s_out = alpha*s + beta*rmsnorm(branch*gpost, 1e-8); n_out = bf16(rmsnorm(s_out, 1e-5)*gpre) ----
// Layer-end boundary that recomputes the attention boundary's residual stream (alpha1 * stream + beta1 * norm(a)) instead
// of storing it in fp32 and reading it back: per row, a (bf16) + stream (fp32) + f (bf16) in, stream2 (fp32) + hidden
// (bf16) out. 512 threads x 16 elements per row of 8192.
__global__ void __launch_bounds__(512) boundary2_kernel(const __nv_bfloat16* __restrict__ a, const float* __restrict__ stream,
                                                        const __nv_bfloat16* __restrict__ f, const float* __restrict__ a1,
                                                        const float* __restrict__ b1, const __nv_bfloat16* __restrict__ gpost,
                                                        const float* __restrict__ a2, const float* __restrict__ b2,
                                                        const __nv_bfloat16* __restrict__ gnext, float* __restrict__ sout,
                                                        __nv_bfloat16* __restrict__ nout) {
  constexpr int H = 8192;
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[3][16];
  float av[16], sv[16], fv[16];
  const __nv_bfloat16* ar = a + row * H;
  const __nv_bfloat16* fr = f + row * H;
  const float* sr = stream + row * H;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int off = c * 4096 + tid * 8;
    const uint4 va = __ldcs(reinterpret_cast<const uint4*>(ar + off));
    const uint4 vf = __ldcs(reinterpret_cast<const uint4*>(fr + off));
    const float4 s0 = __ldcs(reinterpret_cast<const float4*>(sr + off));
    const float4 s1 = __ldcs(reinterpret_cast<const float4*>(sr + off + 4));
    const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* hf = reinterpret_cast<const __nv_bfloat162*>(&vf);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x = __bfloat1622float2(ha[i]);
      const float2 y = __bfloat1622float2(hf[i]);
      av[c * 8 + 2 * i] = x.x; av[c * 8 + 2 * i + 1] = x.y;
      fv[c * 8 + 2 * i] = y.x; fv[c * 8 + 2 * i + 1] = y.y;
    }
    sv[c * 8 + 0] = s0.x; sv[c * 8 + 1] = s0.y; sv[c * 8 + 2] = s0.z; sv[c * 8 + 3] = s0.w;
    sv[c * 8 + 4] = s1.x; sv[c * 8 + 5] = s1.y; sv[c * 8 + 6] = s1.z; sv[c * 8 + 7] = s1.w;
  }
  float ssa = 0.f, ssb = 0.f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int off = c * 4096 + tid * 8;
    const float4 g0 = g1p4(gpost + off);
    const float4 g1 = g1p4(gpost + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      fv[c * 8 + i] *= gv[i];
      ssa += av[c * 8 + i] * av[c * 8 + i];
      ssb += fv[c * 8 + i] * fv[c * 8 + i];
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ssa += __shfl_xor_sync(0xffffffffu, ssa, o);
    ssb += __shfl_xor_sync(0xffffffffu, ssb, o);
  }
  if ((tid & 31) == 0) { red[0][tid >> 5] = ssa; red[1][tid >> 5] = ssb; }
  __syncthreads();
  float ta = 0.f, tb = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) { ta += red[0][i]; tb += red[1][i]; }
  const float ra = rsqrtf(ta / H + 1e-8f), rb = rsqrtf(tb / H + 1e-8f);
  float ss2 = 0.f;
  float* so = sout + row * H;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int off = c * 4096 + tid * 8;
    const float4 p0 = *reinterpret_cast<const float4*>(a1 + off), p1 = *reinterpret_cast<const float4*>(a1 + off + 4);
    const float4 q0 = *reinterpret_cast<const float4*>(b1 + off), q1 = *reinterpret_cast<const float4*>(b1 + off + 4);
    const float4 u0 = *reinterpret_cast<const float4*>(a2 + off), u1 = *reinterpret_cast<const float4*>(a2 + off + 4);
    const float4 v0 = *reinterpret_cast<const float4*>(b2 + off), v1 = *reinterpret_cast<const float4*>(b2 + off + 4);
    const float pa[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const float qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const float ua[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const float va[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float s1v = pa[i] * sv[c * 8 + i] + qa[i] * (av[c * 8 + i] * ra);
      const float x = ua[i] * s1v + va[i] * (fv[c * 8 + i] * rb);
      sv[c * 8 + i] = x;
      ss2 += x * x;
    }
    __stcs(reinterpret_cast<float4*>(so + off), make_float4(sv[c * 8 + 0], sv[c * 8 + 1], sv[c * 8 + 2], sv[c * 8 + 3]));
    __stcs(reinterpret_cast<float4*>(so + off + 4), make_float4(sv[c * 8 + 4], sv[c * 8 + 5], sv[c * 8 + 6], sv[c * 8 + 7]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if ((tid & 31) == 0) red[2][tid >> 5] = ss2;
  __syncthreads();
  float t2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) t2 += red[2][i];
  const float r2 = rsqrtf(t2 / H + 1e-5f);
  __nv_bfloat16* no = nout + row * H;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int off = c * 4096 + tid * 8;
    const float4 g0 = g1p4(gnext + off), g1 = g1p4(gnext + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ho[i] = __floats2bfloat162_rn(sv[c * 8 + 2 * i] * r2 * gv[2 * i], sv[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
    __stcs(reinterpret_cast<uint4*>(no + off), o);
  }
}

// ---- q/k prep, CUDA version of the Triton _qk_prep_kernel (QK_PREP_CUDA): one block of 128 threads per token.
// Per-head RMSNorm (eps 1e-5) of q (16 heads) and k (2 heads), RoPE on interleaved (even, odd) pairs with the angle
// pos * inv_freq[i] rounded to fp32 as in the Triton kernel (cos/sin evaluated in double, then rounded), e4m3 (RNE,
// satfinite) q rows and k/v cache rows (k and v divided by their scales when SCALED). Thread layout: q head tid/8, dims
// 8*(tid%8)..+7; threads 0..15 also do the k heads (head tid/8), threads 16..31 the v row (dims 8*(tid-16)..+7).
DEVI uint32_t qk_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint2 qk_pack8(const float (&x)[8]) {
  return make_uint2(qk_e4m3x2(x[0], x[1]) | (qk_e4m3x2(x[2], x[3]) << 16), qk_e4m3x2(x[4], x[5]) | (qk_e4m3x2(x[6], x[7]) << 16));
}
DEVI void qk_load8(const __nv_bfloat16* p, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
template <bool ROPE>
DEVI void qk_norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= r;
  if constexpr (ROPE) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = e * c - o * s;
      x[2 * j + 1] = e * s + o * c;
    }
  }
}
template <bool ROPE, bool SCALED, typename PT, typename LT>
__global__ void __launch_bounds__(128) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const PT* __restrict__ pos,
                                                      const LT* __restrict__ loc, const float* __restrict__ invf,
                                                      uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                                      const float* __restrict__ ksc, const float* __restrict__ vsc) {
  __shared__ float s_cos[32], s_sin[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float pf = 0.f;
  if (ROPE && tid < 32) pf = (float)pos[t];  // positions / cache rows are inputs, not the predecessor's results
  const long long lrow = tid < 32 ? (long long)loc[t] : 0;
  pdl_enter();
  if constexpr (ROPE) {
    if (tid < 32) {
      const float ang = __fmul_rn(pf, invf[tid]);
      double sd, cd;
      sincos((double)ang, &sd, &cd);
      s_cos[tid] = (float)cd;
      s_sin[tid] = (float)sd;
    }
    __syncthreads();
  }
  const __nv_bfloat16* row = qkv + (size_t)t * 2304;
  const int d0 = (tid & 7) * 8;
  {
    float x[8];
    qk_load8(row + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    *reinterpret_cast<uint2*>(q8 + (size_t)t * 1024 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  }
  if (tid < 16) {  // k heads 0, 1 (the 8-lane groups of the reduction stay within one head)
    float x[8];
    qk_load8(row + 1024 + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    if constexpr (SCALED) {
      const float ks = *ksc;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], ks);
    }
    *reinterpret_cast<uint2*>(kc + lrow * 128 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  } else if (tid < 32) {  // v: no norm
    float x[8];
    const int dv = (tid - 16) * 8;
    qk_load8(row + 1152 + dv, x);
    if constexpr (SCALED) {
      const float vs = *vsc;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], vs);
    }
    *reinterpret_cast<uint2*>(vc + lrow * 128 + dv) = qk_pack8(x);
  }
}

// Residual boundary, one block per token row: stream = alpha * stream + beta * rms(branch [* gpost]); h = rms(stream)
// * gpre in bf16. TPB threads x 8 elements per chunk; used from 2048 tokens up (the Triton version wins below).
// MODE 0: stream' = alpha * stream + beta * rmsnorm(branch [* gpost]); writes stream' (fp32) and its rmsnorm * gpre (bf16).
// MODE 1 (first boundary, recompute scheme): the same, but stream' is not written; the branch's rms factor r1 goes to
//   rio[row] instead (4 bytes a row instead of 32 KB).
// MODE 2 (second boundary, recompute scheme): `stream` is the layer's input stream; the first boundary's stream' is
//   rebuilt on the fly as alpha1 * stream + beta1 * (br1 * rio[row]) (the same fp32 expression as MODE 1) instead of
//   being read back: 16 KB of bf16 branch read instead of 32 KB of fp32 stream written and read.
#ifndef BND_RC_MINB
#define BND_RC_MINB 2  // MODE 2 at 512 threads compiled to 74 registers (1 block/SM, half the bytes in flight)
#endif
template <int TPB, bool GPOST, bool STREAMHINT, int MODE = 0>
__global__ void __launch_bounds__(TPB, MODE == 2 ? BND_RC_MINB : (TPB <= 512 ? 2 : 1)) boundary_kernel(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp = nullptr, int zn = 0,
                                           const __nv_bfloat16* __restrict__ br1 = nullptr, float* __restrict__ rio = nullptr,
                                           const float* __restrict__ alpha1 = nullptr, const float* __restrict__ beta1 = nullptr) {
  pdl_enter();
  // block 0 also zeroes the MoE's per-call counters (counts | work counter | tile done): saves a fill kernel
  if (zn > 0 && blockIdx.x == 0)
    for (int i = threadIdx.x; i < zn; i += TPB) zp[i] = 0;
  constexpr int H = 8192, C = H / (TPB * 8), NW = TPB / 32;
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[2][NW];
  float b[C * 8], s[C * 8];
  const __nv_bfloat16* br = branch + row * H;
  const float* sr = stream + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    uint4 v; float4 s0, s1;
    if (STREAMHINT) { v = __ldcs(reinterpret_cast<const uint4*>(br + off)); s0 = __ldcs(reinterpret_cast<const float4*>(sr + off)); s1 = __ldcs(reinterpret_cast<const float4*>(sr + off + 4)); }
    else { v = *reinterpret_cast<const uint4*>(br + off); s0 = *reinterpret_cast<const float4*>(sr + off); s1 = *reinterpret_cast<const float4*>(sr + off + 4); }
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
    s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
    s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
    if constexpr (MODE == 2) {
      const uint4 u = *reinterpret_cast<const uint4*>(br1 + row * H + off);
      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float r1p = rio[row];
      const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));
      const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hu[i]);
        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));
        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    if constexpr (GPOST) {
      const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);
      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;
      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[0][tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot += red[0][i];
  const float r1 = rsqrtf(tot / H + 1e-8f);
  if constexpr (MODE == 1) {
    if (tid == 0) rio[row] = r1;
  }
  float ss2 = 0.f;
  float* so = sout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));
    const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));
    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * (b[c * 8 + i] * r1);
      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically
      ss2 += s[c * 8 + i] * s[c * 8 + i];
    }
    if constexpr (MODE != 1) {
      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]), o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      if (STREAMHINT) { __stcs(reinterpret_cast<float4*>(so + off), o0); __stcs(reinterpret_cast<float4*>(so + off + 4), o1); }
      else { *reinterpret_cast<float4*>(so + off) = o0; *reinterpret_cast<float4*>(so + off + 4) = o1; }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot2 += red[1][i];
  const float r2 = rsqrtf(tot2 / H + 1e-5f);
  __nv_bfloat16* no = nout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 g0 = g1p4(gpre + off), g1 = g1p4(gpre + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
    if (STREAMHINT) __stcs(reinterpret_cast<uint4*>(no + off), o); else *reinterpret_cast<uint4*>(no + off) = o;
  }
}
}  // namespace okc_moe

namespace okc_moe {
// ---- gather the attended keys/values of each request into contiguous [B, Smax, 2, 64] FP8 buffers ----
// keys at positions [first_b, seq_b + L) where first_b = window ? max(0, seq_b - window + 1) : 0; slot j <- position first_b + j
__global__ void __launch_bounds__(256) kv_gather_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                        const int* __restrict__ page_table, const int* __restrict__ seq_lens,
                                                        uint8_t* __restrict__ ko, uint8_t* __restrict__ vo, int max_pages,
                                                        int page, int L, int window, int Smax) {
  const int b = blockIdx.y;
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int n = seq + L - first;
  const int j = blockIdx.x * 32 + (threadIdx.x >> 3);  // 32 rows per block, 8 threads x 16 B per row (K), same for V
  const int c = threadIdx.x & 7;
  if (j >= n) return;
  const int pos = first + j;
  const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
  const uint4 kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c * 16);
  const uint4 vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c * 16);
  *reinterpret_cast<uint4*>(ko + ((long)b * Smax + j) * 128 + c * 16) = kv;
  *reinterpret_cast<uint4*>(vo + ((long)b * Smax + j) * 128 + c * 16) = vv;
}
}  // namespace okc_moe

// FP8 prefill attention for Muse Spark (hdim 64, 16 q heads / 2 kv heads), fused output RMSNorm * sigmoid(gate).
// Appended after moe_gemm.cu (uses its helpers).
//
// attn_prep_kernel gathers each request's attended keys/values from the paged cache into per-(request, kv head,
// 128-key tile) blocks: K tiles in the 64B-swizzled K-major layout; V tiles transposed (72 rows x 128 keys, 128B
// swizzle) with the keys permuted inside each 32-key chunk so that the QK^T accumulator registers are directly the
// FP8 A operand of the P.V wgmma, plus a row of ones (row 64) so the tensor core also sums P (the softmax
// denominator, exactly over the FP8-rounded P that multiplies V).
//
// attn_fwd_kernel: one CTA = 16 query tokens x the 8 query heads of one kv head (128 rows); 2 consumer warpgroups
// (64 rows each) + 1 producer warp streaming K/V tiles with bulk copies into a 4-stage ring. Per tile and
// warpgroup: S = Q K^T (FP8 wgmma) -> mask -> online softmax (P scaled by 2^8 like FA3) -> P.V (FP8 wgmma).
// EXPMODE n >= 0: n of each thread's 64 exponentials per tile as an FMA-pipe polynomial, the rest on the MUFU;
// -1: exp2 on f16 pairs converted straight to FP8 pairs. P is rounded to E4M3 for the P.V MMA in every mode.
DEVI void wgmma_fp8_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
#endif
}

DEVI void wgmma_fp8_rs_n64(float* d, const uint32_t* a, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
#endif
}

DEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
#endif
}


DEVI void wgmma_fp8_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
#endif
}

#ifndef ATTN_BISECT
#define ATTN_BISECT 0
#endif

namespace okc_attn {
using namespace okc_moe;

constexpr int NK = 128;                   // keys per tile
constexpr int TILE_K = NK * 64;           // 8 KB
constexpr int VROWS = 72;                 // 64 head dims + the ones row (+ 7 zero rows)
constexpr int TILE_V = VROWS * NK;        // 9 KB
constexpr int STAGE = TILE_K + TILE_V;    // 17 KB (1024-aligned)
#ifndef ATTN_ASTAGES
#define ATTN_ASTAGES 4
#endif
constexpr int ASTAGES = ATTN_ASTAGES;
#ifndef ATTN_VOTEMAX
#define ATTN_VOTEMAX 1  // exp-turn softmax: skip the row-max shuffles and rescale exps when a warp's maxima did not grow
#endif
#ifndef ATTN_VOTEMAX_ALL
#define ATTN_VOTEMAX_ALL 0  // the same in the other softmax paths (slower for the sliding-window variant 8)
#endif
#ifndef ATTN_GATE_PF
#define ATTN_GATE_PF 1
#endif
#ifndef ATTN_RR_HAND2
#define ATTN_RR_HAND2 48  // early hand-off point (exps per thread) of the non-pipelined RR step (variants 41/42: slower than 8 on sliding)
#endif

#ifndef ATTN_PREP_PRMT
#define ATTN_PREP_PRMT 1  // attn_prep2's V transpose by register 4x4 byte transposes (PRMT) instead of byte loads
#endif
DEVI int sigma32(int s) {
  const int t = (s & 15) >> 2, i = s & 3;
  return (s & 16) + ((i < 2) ? (2 * t + i) : (8 + 2 * t + i - 2));
}

// grid (ntk * HALVES, 2, B), block 256; HALVES = 2: each block stages one 64-key half of a tile (short windows: more
// blocks in flight)
// ---- programmatic dependent launch (OKC_PDL): every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
#ifndef OKC_PDL
#define OKC_PDL 0
#endif
__device__ __forceinline__ void pdl_enter_attn() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger_attn() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait_attn() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// ATTN_EARLY_Q: the K/V staging kernels let the attention kernel launch only after their own wait (so qk_prep, which
// writes Q, is complete), and the attention kernel waits for the staged K/V in its producer only: barrier setup and the
// consumers' Q staging overlap the staging kernel.
#ifndef ATTN_EARLY_Q
#define ATTN_EARLY_Q 1  // (Oct 26: search +0.06..0.09% on v113; the staging kernel triggers only after its own wait, so Q is complete)
#endif
__device__ __forceinline__ void pdl_enter_prep() {
  if constexpr (ATTN_EARLY_Q) {
    pdl_wait_attn();
    pdl_trigger_attn();
  } else {
    pdl_enter_attn();
  }
}

template <int HALVES>
__global__ void __launch_bounds__(256) attn_prep_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                        const int* __restrict__ page_table, int max_pages, int page,
                                                        const int* __restrict__ seq_lens, int L, int window, int ntk,
                                                        uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {
  pdl_enter_prep();
  const int tile = blockIdx.x / HALVES, hf = blockIdx.x % HALVES, h = blockIdx.y, b = blockIdx.z;
  constexpr int NKH = NK / HALVES;  // keys staged by this block
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int nk = seq + L - first;
  if (tile * NK >= nk) return;
  // part 1: only tiles made entirely of keys already in the cache before this call (they need nothing from this
  // call's qk_prep, so they are staged on a side stream during the qkv GEMM); part 2: the rest; part 0: all
  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;
#if ATTN_PREP_PRMT
  constexpr int VPS = 68;  // padded rows (17 words): the transposing LDS.32 reads of 4 keys hit different banks
#else
  constexpr int VPS = 64;
#endif
  __shared__ __align__(16) uint8_t vs[NK * VPS];
  const size_t tb = ((size_t)(b * 2 + h) * ntk + tile);
  uint8_t* ko = kt + tb * TILE_K;
  uint8_t* vo = vt + tb * TILE_V;
  for (int i = threadIdx.x; i < NKH * 4; i += 256) {
    const int r = hf * NKH + (i >> 2), c = i & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + h * 64 + c * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + h * 64 + c * 16);
    }
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
#if ATTN_PREP_PRMT
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
#else
    *reinterpret_cast<uint4*>(vs + r * 64 + c * 16) = vv;
#endif
  }
  __syncthreads();
#if ATTN_PREP_PRMT
  // V^T by register 4x4 byte transposes (as attn_prep2): this block's chunks cc of 16 dim groups, then the ones and
  // zero rows
  for (int i = threadIdx.x; i < 16 * (8 / HALVES); i += 256) {
    const int dg = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    const int d0 = 4 * dg, kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint32_t w[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs + (kb + 2 * q) * VPS + d0);
      const uint32_t a0 = r0[0], a1 = r0[VPS / 4], a2 = r0[8 * VPS / 4], a3 = r0[9 * VPS / 4];
      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
      w[0][q] = __byte_perm(t0, t1, 0x5410);
      w[1][q] = __byte_perm(t0, t1, 0x7632);
      w[2][q] = __byte_perm(t2, t3, 0x5410);
      w[3][q] = __byte_perm(t2, t3, 0x7632);
    }
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int d = d0 + dd;
      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
    }
  }
  for (int i = threadIdx.x; i < 8 * (8 / HALVES); i += 256) {
    const int d = 64 + i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0
    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(one, one, one, one);
  }
}
#else
  for (int i = threadIdx.x; i < VROWS * (8 / HALVES); i += 256) {
    const int d = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    uint4 out;
    if (d < 64) {
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t v = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s = cc * 16 + q * 4 + e;
          const int key = (s & ~31) + sigma32(s & 31);
          v |= (uint32_t)vs[key * 64 + d] << (8 * e);
        }
        w[q] = v;
      }
      out = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0
      out = make_uint4(one, one, one, one);
    }
    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = out;
  }
}
#endif

// grid (ntk, 1, B), block 256: both heads of a 128-key tile per block (full 128-byte cache rows, one page-table read per
// key); V goes through shared memory with a 68-byte row pitch so the byte transpose reads are bank-conflict free
__global__ void __launch_bounds__(256) attn_prep2_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                         const int* __restrict__ page_table, int max_pages, int page,
                                                         const int* __restrict__ seq_lens, int L, int window, int ntk,
                                                         uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {
  pdl_enter_prep();
  const int tile = blockIdx.x, b = blockIdx.z;
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int nk = seq + L - first;
  if (tile * NK >= nk) return;
  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;  // (see attn_prep_kernel)
  constexpr int VP = 68;
  __shared__ __align__(16) uint8_t vs[2][NK * VP];
  // 128 keys x 8 chunks of 16 bytes (chunks 0-3: head 0, 4-7: head 1)
  // (explicitly batching a thread's 4 page lookups and 8 row loads measured slower: 12.0 -> 13.4 us at turn-1 full)
  for (int i = threadIdx.x; i < NK * 8; i += 256) {
    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    uint8_t* ko = kt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_K;
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);  // 4-byte aligned (68 = 17 words)
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
#if ATTN_PREP_PRMT
  // V^T by 4x4 byte transposes in registers: thread (h, dims 4dg..4dg+3, chunk cc) reads, for each of the chunk's 4
  // words q, the 4 keys' 4-dim words (LDS.32) and transposes them with 8 PRMTs into 4 dims' words of 4 keys
  {
    const int h = threadIdx.x >> 7, dg = (threadIdx.x >> 3) & 15, cc = threadIdx.x & 7;
    const int d0 = 4 * dg;
    const int kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint32_t w[4][4];  // [dim dd][word q]
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);
      const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];  // keys 2q, 2q+1, 2q+8, 2q+9
      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
      w[0][q] = __byte_perm(t0, t1, 0x5410);
      w[1][q] = __byte_perm(t0, t1, 0x7632);
      w[2][q] = __byte_perm(t2, t3, 0x5410);
      w[3][q] = __byte_perm(t2, t3, 0x7632);
    }
    uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_V;
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int d = d0 + dd;
      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
    }
    // the ones row (d = 64) and 7 zero rows: 2 heads x 8 rows x 8 chunks = 128 stores
    if (threadIdx.x < 128) {
      const int hh = threadIdx.x >> 6, dr = 64 + ((threadIdx.x >> 3) & 7), c2 = threadIdx.x & 7;
      const uint32_t one = dr == 64 ? 0x38383838u : 0u;  // e4m3 1.0
      uint8_t* vo2 = vt + ((size_t)(b * 2 + hh) * ntk + tile) * TILE_V;
      *reinterpret_cast<uint4*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4)) = make_uint4(one, one, one, one);
    }
  }
}
#else
  for (int i = threadIdx.x; i < 2 * VROWS * 8; i += 256) {
    const int h = i / (VROWS * 8), ii = i - h * (VROWS * 8);
    const int d = ii >> 3, cc = ii & 7;
    uint4 out;
    if (d < 64) {
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t v = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s2 = cc * 16 + q * 4 + e;
          const int key = (s2 & ~31) + sigma32(s2 & 31);
          v |= (uint32_t)vs[h][key * VP + d] << (8 * e);
        }
        w[q] = v;
      }
      out = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0
      out = make_uint4(one, one, one, one);
    }
    uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_V;
    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = out;
  }
}
#endif

struct AttnArgs {
  const uint8_t* q;         // [T, 16, 64] e4m3
  const uint8_t* kt;
  const uint8_t* vt;
  const int* seq_lens;
  const __nv_bfloat16* qkv; // [T, 2304]: gate at 1280 + head*64
  __nv_bfloat16* out;       // [T, 1024]
  int L, window, ntk, nqb;
  float c;                  // softmax scale * k_scale * log2(e)
  float v_scale;
  int nsplit;               // key-range splits (grid.y = 2 * nsplit); > 1 writes partials to ws
  float* ws;                // [nsplit, T, 16, 66] fp32: O (64, unnormalized), m, l
  int zero;                 // always 0: the first QK k-step's scale-d, opaque to the compiler
  const uint8_t* pf;        // ATTN_PF: the next GEMM's weight, prefetched into L2 by the producers (nullptr: none)
  unsigned long long pf_bytes;
  int sk;                   // stream-K (attn_fwd_sk_kernel): the grid size G; 0 otherwise
  int nb;                   // stream-K: batch count
  int cl2;                  // josemiguel (att_top80): 1 = nsplit 2 merged in a (1, 2, 1) cluster
  int* skbuf;               // stream-K: [0] = W (tiles per CTA), [1 .. npairs+1] = pair prefix, then each CTA's first pair
};
#ifndef ATTN_PF
#define ATTN_PF 0  // (Oct 26 03:12: o-proj weight prefetch during the attention: no change, off)
#endif

DEVI uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;  // 8 rows x 64 B
  d |= (uint64_t)2 << 62;           // SWIZZLE_64B
  return d;
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
DEVI uint32_t sw_e4m3(float x) {  // RTNE, satfinite (448)
  const float a = fabsf(x);
  const uint32_t u = __float_as_uint(a);
  int code;
  if (a < 0.015625f) code = (int)rintf(a * 512.f);
  else code = (int)(((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u);
  code = min(code, 126);
  return (uint32_t)(x < 0.f ? (code | 128) : code);
}
#endif

DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
#else
  return sw_e4m3(p0) | (sw_e4m3(p1) << 8) | (sw_e4m3(p2) << 16) | (sw_e4m3(p3) << 24);
#endif
}

// e4m3 bytes of 2^y0..2^y3 (low to high) via f16 pairs: one MUFU op per two exponentials
DEVI uint32_t exp2_e4m3x4(float y0, float y1, float y2, float y3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h01));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h23));
  uint16_t b01, b23;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b01) : "r"(h01));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b23) : "r"(h23));
  return (uint32_t)b01 | ((uint32_t)b23 << 16);
#else
  auto h = [](float y) { return __half2float(__float2half_rn(exp2f(__half2float(__float2half_rn(y))))); };
  return sw_e4m3(h(y0)) | (sw_e4m3(h(y1)) << 8) | (sw_e4m3(h(y2)) << 16) | (sw_e4m3(h(y3)) << 24);
#endif
}

// 2^y on the FMA pipe (FA4-style): round-to-nearest split, degree-3 minimax on [-0.5, 0.5], exponent add.
DEVI float exp2_poly(float y) {
  y = fmaxf(y, -127.f);
  const float jm = y + 12582912.f;  // 1.5 * 2^23: integer part lands in the mantissa
  const float j = jm - 12582912.f;
  const float f = y - j;            // [-0.5, 0.5]
  float pf = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  pf = fmaf(pf, f, 0.6931472028550421f);
  pf = fmaf(pf, f, 1.0f);
  return __int_as_float(__float_as_int(pf) + (__float_as_int(jm) << 23));
}

DEVI float e4m3_to_float(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? __uint_as_float(((uint32_t)(b & 0x7F) << 20) + (120u << 23)) : (float)m * 0.001953125f;
  return (b & 0x80) ? -v : v;
}


template <int N>
DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N>
DEVI void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}

// P = exp2(s * c - (m * c - ATTN_POFF)): P is 2^ATTN_POFF at the running maximum, rounded to e4m3 (max 448). Every
// softmax path (masked or not, split partials) must use the same offset: O and l carry the same 2^ATTN_POFF factor.
#ifndef ATTN_POFF
#define ATTN_POFF 8.f
#endif
// ATTN_LATEMAX (exp-turn path, unmasked tiles): no row maximum before the exps. P is computed against the running
// maximum of earlier tiles, packed, then tested on the packed bytes: a byte of 0x7E (P >= ~432, or saturated) means a
// score jumped past the headroom (448 / 2^ATTN_POFF); only then (and on the first tile, whose running maximum is
// -1e30) the warp takes the exact path: row maxima, rescale factors, and the tile's P again from the fp32 scores.
// P below 448 against a stale maximum is still exact softmax arithmetic (O and l share the reference).
#ifndef ATTN_LATEMAX
#define ATTN_LATEMAX 0
#endif
struct AttnState {
  float o[36];  // columns 0..63: O; column 64: the softmax denominator (ones row of V)
  float mA, mB;
  int nready;   // ATTN_EARLY_TEST: the next tile's K/V barrier already tested complete
#ifdef ATTN_PROF
  long long pw, pq, ps, pp, pt;
#endif
};
#ifndef ATTN_MERGE
#define ATTN_MERGE 0  // (1: +3..7 us slower, Oct 26 01:06) key splits merged by the last-finishing split's CTA (no attn_combine2 launch)
#endif
__device__ int* g_attn_cnt;  // per (batch, query block, kv head) arrival counters (zeroed at prepare; reset by the merger)
#ifdef ATTN_PROF
__device__ unsigned long long* g_attn_prof;
DEVI unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#endif
struct AttnCtx {
  const AttnArgs& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, w, lane, g, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
  uint64_t dq, dk0, dv0;  // wgmma descriptors of this warpgroup's Q tile and of stage 0's K / V tiles (ATTN_TRIM)
  int t_ring;             // the tile that sits in ring position 0 (t_begin, or earlier for later stream-K segments)
};

#ifndef ATTN_TRIM
#define ATTN_TRIM 0  // bits: 1 unsigned stage math, 2 descriptors hoisted out of the tile loop, 4 immediate scale-d (exact)
#endif
#if ATTN_TRIM & 1
DEVI int stage_of(const AttnCtx& cx, int t) { return (int)((unsigned)(t - cx.t_ring) % ASTAGES); }
DEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((unsigned)(t - cx.t_ring) / ASTAGES) & 1; }
#else
DEVI int stage_of(const AttnCtx& cx, int t) { return (t - cx.t_ring) % ASTAGES; }
DEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((t - cx.t_ring) / ASTAGES) & 1; }
#endif
template <int SD>
DEVI void wgmma_fp8_ss_n128_c(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
#endif
}

template <int SD>
DEVI void wgmma_fp8_rs_n72_c(float* d, const uint32_t* a, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(SD));
#endif
}


DEVI void issue_qk(const AttnCtx& cx, float* sacc, int stage) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if ATTN_TRIM & 2
  const uint64_t dq = cx.dq, dk = cx.dk0 + (uint64_t)(stage * (STAGE >> 4));
#else
  uint8_t* kst = cx.ring + stage * STAGE;
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(kst));
#endif
  fence_f<64>(sacc);
  wg_fence();
#if ATTN_TRIM & 4
  wgmma_fp8_ss_n128_c<0>(sacc, dq, dk);
  wgmma_fp8_ss_n128_c<1>(sacc, dq + 2, dk + 2);
#else
  wgmma_fp8_ss_n128(sacc, dq, dk, cx.p.zero);
  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);
#endif
  wg_commit();
  fence_f<64>(sacc);
#endif
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
DEVI void emul_qk(const AttnCtx& cx, float* sacc, int stage) {
  uint8_t* kst = cx.ring + stage * STAGE;
  const int rA = 64 * cx.wg + 16 * cx.w + cx.g;
#pragma unroll 1
  for (int jj = 0; jj < 16; ++jj) {
#pragma unroll 1
    for (int e = 0; e < 4; ++e) {
      const int r = rA + ((e >> 1) << 3);
      const int key = 8 * jj + 2 * cx.t4 + (e & 1);
      float acc = 0.f;
      for (int d = 0; d < 64; ++d) {
        const int qc = d >> 4;
        const float qv = e4m3_to_float(cx.qs[r * 64 + ((qc ^ ((r >> 1) & 3)) << 4) + (d & 15)]);
        const float kv = e4m3_to_float(kst[key * 64 + ((qc ^ ((key >> 1) & 3)) << 4) + (d & 15)]);
        acc += qv * kv;
      }
      sacc[4 * jj + e] = acc;
    }
  }
}
#endif

// one key tile, sequential within the warpgroup (QK -> softmax -> P.V); the two consumer warpgroups overlap each
// other's softmax with their MMAs.
// EXPMODE: -1 = exp2 on f16 pairs; 0..64 = that many of each thread's 64 exponentials per tile on the FMA pipe
DEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// RR: the consumer warpgroups take turns on the softmax (named barriers 4..4+NWG-1), so each softmax has the SM's
// exp2 units to itself while the other warpgroups run their QK^T / P.V on the tensor cores.
template <int EXPMODE, bool OVL, int RR = 0>
DEVI void attn_step(const AttnCtx& cx, AttnState& st, float* sacc, int t) {
  const AttnArgs& p = cx.p;
  const int scu = stage_of(cx, t);
#ifdef ATTN_PROF
  const long long c0 = clock64();
  long long c1 = c0, c2 = c0;
#endif
  if (!OVL) {  // OVL: S(t) was computed by the previous step (issued together with its P.V)
    mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
#ifdef ATTN_PROF
    c1 = clock64();
#endif
    issue_qk(cx, sacc, scu);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    wg_wait<0>();
#else
    emul_qk(cx, sacc, scu);
#endif
#ifdef ATTN_PROF
    c2 = clock64();
#endif
  }
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) {
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = k0 + 8 * jj + 2 * cx.t4 + e;
        if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;
        if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;
      }
    }
  }
  const float c = p.c;
  // tree reductions (short dependency chains): row A = elements 4jj, 4jj+1; row B = 4jj+2, 4jj+3
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  float scA = 1.f, scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  uint32_t pa[4][4];
  if constexpr (EXPMODE < 0) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = exp2_e4m3x4(fmaf(x[0], c, -offA), fmaf(x[1], c, -offA), fmaf(x[4], c, -offA), fmaf(x[5], c, -offA));
      pa[cc][1] = exp2_e4m3x4(fmaf(x[2], c, -offB), fmaf(x[3], c, -offB), fmaf(x[6], c, -offB), fmaf(x[7], c, -offB));
      pa[cc][2] = exp2_e4m3x4(fmaf(x[8], c, -offA), fmaf(x[9], c, -offA), fmaf(x[12], c, -offA), fmaf(x[13], c, -offA));
      pa[cc][3] = exp2_e4m3x4(fmaf(x[10], c, -offB), fmaf(x[11], c, -offB), fmaf(x[14], c, -offB), fmaf(x[15], c, -offB));
    }
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // RR: the warpgroups take turns on the exp2 units for the exp loop only (the max before it and the FP8 packing
    // after it run outside the turn), so the SM's MUFU pipe always has one warpgroup's exps to issue
    if constexpr (RR > 1) {
      named_bar_sync(4 + cx.wg, 256);
      fence_f<64>(sacc);
    }
#endif
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      if (4 * jj < EXPMODE) {
        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));
      } else {
#if ATTN_BISECT == 9
        sacc[4 * jj] = fmaf(sacc[4 * jj], c, -offA);
        sacc[4 * jj + 1] = fmaf(sacc[4 * jj + 1], c, -offA);
        sacc[4 * jj + 2] = fmaf(sacc[4 * jj + 2], c, -offB);
        sacc[4 * jj + 3] = fmaf(sacc[4 * jj + 3], c, -offB);
#else
        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));
#endif
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (RR > 1 && ATTN_RR_HAND2 < 64) {
        if (4 * jj + 4 == ATTN_RR_HAND2) {  // early hand-off: the next warpgroup's turn starts now
          fence_f<ATTN_RR_HAND2>(sacc);
          named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
        }
      }
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (RR > 1) {
      if constexpr (ATTN_RR_HAND2 >= 64) {
        fence_f<64>(sacc);
        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);  // the next warpgroup's turn
      }
    }
#endif
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
  }
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {  // the running max rarely moves after a few tiles
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;
#ifdef ATTN_PROF
  const long long c3 = clock64();
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint64_t dv = desc_sw128(smem_u32(vst));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(st.o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(st.o);
  if (OVL && t + 1 <= cx.t_end) {  // the next tile's QK^T runs on the tensor cores together with this P.V
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, sacc, sn);
  }
  wg_wait<0>();
#ifdef ATTN_PROF
  {
    const long long c4 = clock64();
    st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += c4 - c3;
#ifdef ATTN_TL
    const int k = t - cx.t_begin;
    if (k < 24 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (threadIdx.x & 127) == 0 && g_attn_prof) {
      unsigned long long* tl = g_attn_prof + 400000 + (cx.wg * 24 + k) * 5;
      tl[0] = c0; tl[1] = c1; tl[2] = c2; tl[3] = c3; tl[4] = c4;
    }
#endif
  }
#endif
#else
  uint8_t* pw = cx.ring + ASTAGES * STAGE + cx.wg * 64 * 128;  // sm80 emulation staging
  const int rl = 16 * cx.w + cx.g;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 4 * cx.t4) = pa[cc][0];
    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 4 * cx.t4) = pa[cc][1];
    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][2];
    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][3];
  }
  named_bar_sync(2 + cx.wg, 128);
#pragma unroll 1
  for (int jj = 0; jj < 9; ++jj) {
#pragma unroll 1
    for (int e = 0; e < 4; ++e) {
      const int r = rl + ((e >> 1) << 3);
      const int dcol = 8 * jj + 2 * cx.t4 + (e & 1);
      float acc = 0.f;
      for (int sl = 0; sl < 128; ++sl) {
        const float pv = e4m3_to_float(pw[r * 128 + sl]);
        const float vv = e4m3_to_float(vst[dcol * 128 + ((((sl >> 4) ^ (dcol & 7))) << 4) + (sl & 15)]);
        acc += pv * vv;
      }
      st.o[4 * jj + e] += acc;
    }
  }
  named_bar_sync(2 + cx.wg, 128);
  if (OVL && t + 1 <= cx.t_end) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    emul_qk(cx, sacc, sn);
  }
#endif
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);
}

// ---------------- half tiles: each 128-key stage in two 64-key steps ----------------
// S and P are half as large (32 + 8 registers), so four consumer warpgroups fit the register file: more warps per
// scheduler keep the exp2 units busy while other warpgroups wait on their MMAs.
DEVI void issue_qk_h(const AttnCtx& cx, float* sacc, int stage, int h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint8_t* kst = cx.ring + stage * STAGE + h * 64 * 64;
  uint64_t dq0 = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  uint64_t dk0 = desc_sw64(smem_u32(kst));
  uint64_t dq1 = dq0 + 2, dk1 = dk0 + 2;
  // both k-steps' descriptors exist before the pipeline stage opens (a descriptor register rewritten between the two
  // wgmmas serializes every wgmma in the kernel, C7513)
  asm volatile("" : "+l"(dq0), "+l"(dk0), "+l"(dq1), "+l"(dk1));
  fence_f<32>(sacc);
  wg_fence();
#if ATTN_BISECT == 3
  wgmma_fp8_ss_n64(sacc, dq0, dk0, 0);
#else
  wgmma_fp8_ss_n64(sacc, dq0, dk0, cx.p.zero);
#endif
  wgmma_fp8_ss_n64(sacc, dq1, dk1, 1);
  wg_commit();
  fence_f<32>(sacc);
#endif
}

template <int EXPMODE>
DEVI void attn_step_h(const AttnCtx& cx, AttnState& st, float* sacc, int t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const AttnArgs& p = cx.p;
  const int scu = stage_of(cx, t);
  mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;
  const uint64_t dv = desc_sw128(smem_u32(vst));
  const int L = cx.L, nk = cx.nk;
  const float c = p.c;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    issue_qk_h(cx, sacc, scu, h);
    wg_wait<0>();
    const int k0 = t * NK + 64 * h;
    const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
    if (need_mask) {
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = k0 + 8 * jj + 2 * cx.t4 + e;
          if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;
          if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;
        }
      }
    }
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
    float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));
    float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));
#undef MX4
    float nmA = st.mA, nmB = st.mB;
    float scA = 1.f, scB = 1.f;
    // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
    // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
    if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
      nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
      scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
      st.mA = nmA; st.mB = nmB;
    }
    const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      if (4 * jj < EXPMODE) {
        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));
      } else {
        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
    if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
      for (int jj = 0; jj < 9; ++jj) {
        st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
        st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
      }
    }
    fence_u<8>(&pa[0][0]);
    fence_f<36>(st.o);
    wg_fence();
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * (2 * h + cc), 1);
    wg_commit();
    fence_f<36>(st.o);
    wg_wait<0>();
  }
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);
#else
  attn_step<EXPMODE, false>(cx, st, sacc, t);  // sm_80 test builds: the full-tile step (same results)
#endif
}

// ---------------- software-pipelined consumer (FA3-style intra-warpgroup overlap) ----------------
// Tile t's softmax runs while the tensor cores do tile t-1's P.V: per tile, issue QK(t) and P.V(t-1), wait for QK(t),
// softmax(t) into a second P register set, wait for P.V(t-1), rescale O, release tile t-1's stage.
// Reads S without writing it (S is the accumulator of a wgmma still inside an open pipeline stage: writing it in place
// makes ptxas serialize every wgmma, C7513); masking is applied on the fly.
template <int EXPMODE, bool MASK>
DEVI void softmax_core(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  auto V = [&](int i) -> float {
    if constexpr (!MASK) {
      return sacc[i];
    } else {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      return bad ? -INFINITY : sacc[i];
    }
  };
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  auto E = [&](int i) -> float {
    const float y = fmaf(V(i), c, (i & 2) ? -offB : -offA);
    if (i < EXPMODE) return exp2_poly(y);
    return exp2f(y);
  };
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int o = 16 * cc;
    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));
    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));
    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));
    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));
  }
}

#ifndef ATTN_RR_HAND
#define ATTN_RR_HAND 24  // v64: 24 measured +0.16% with the vote-skip
#endif
// RR > 1: the softmax with the warpgroups taking turns on the exp2 units (named barriers 4..4+RR-1) for the exp loop
// only; the max before it and the FP8 packing after it run outside the turn. Exps are written over S in place.
template <bool MASK, int RR, int EXPMODE = 0>
DEVI void softmax_core_rr(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  // EXPMODE > 0: that many of the 64 exps per thread run as a cubic polynomial on the FMA pipe (every 64/EXPMODE-th),
  // off the exp2 units that bound the turns
  auto EXP = [&](int i, float y) -> float {
    if constexpr (EXPMODE > 0) {
      if (i % (64 / EXPMODE) == 0) return exp2_poly(y);
    }
    #ifdef ATTN_DBG_NOEXP  // timing experiment only (wrong results): no exp2 units
    return fmaf(y, 0.0078125f, 1.0f);
#endif
    return exp2f(y);
  };
#if ATTN_LATEMAX
  if constexpr (!MASK) {
    const float c = cx.p.c;
    scA = 1.f; scB = 1.f;
    float offA = st.mA * c - ATTN_POFF, offB = st.mB * c - ATTN_POFF;
    // P register (cc, j) packs scores base, base+1, base+4, base+5 with base = 16cc + 8(j>>1) + 2(j&1); odd j: row B
    auto pack_p = [&](int r) -> uint32_t {
      const int cc = r >> 2, j = r & 3;
      const int base = 16 * cc + ((j & 2) ? 8 : 0) + ((j & 1) ? 2 : 0);
      const float off = (j & 1) ? offB : offA;
      const float e0 = EXP(base, fmaf(sacc[base], c, -off)), e1 = EXP(base + 1, fmaf(sacc[base + 1], c, -off));
      const float e2 = EXP(base + 4, fmaf(sacc[base + 4], c, -off)), e3 = EXP(base + 5, fmaf(sacc[base + 5], c, -off));
      return pack_e4m3x4(e0, e1, e2, e3);
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#ifdef ATTN_PROF
    const long long tq0 = clock64();
#endif
    named_bar_sync(4 + cx.wg, 256);  // my turn
#ifdef ATTN_PROF
    st.pt += clock64() - tq0;
#endif
    fence_f<64>(sacc);
#endif
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      pa[r >> 2][r & 3] = pack_p(r);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (4 * (r + 1) == (ATTN_RR_HAND & ~3)) {
        fence_u<(ATTN_RR_HAND >> 2)>(&pa[0][0]);  // the P registers packed so far (row-major [4][4])
        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
      }
#endif
    }
    uint32_t fl = 0u;
#pragma unroll
    for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;  // bytes <= 0x7E: no carry between bytes
#ifndef ATTN_LM_FORCE
#define ATTN_LM_FORCE -1  // timing experiments: 0 = never take the exact path, 1 = always
#endif
    const bool slow = ATTN_LM_FORCE == 0 ? false : (ATTN_LM_FORCE == 1 ? true : __any_sync(0xffffffffu, (fl & 0x80808080u) != 0u));
    if (slow) {
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
      const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
      const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
      float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
      const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);
      scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
      st.mA = nmA; st.mB = nmB;
      offA = nmA * c - ATTN_POFF; offB = nmB * c - ATTN_POFF;
#pragma unroll
      for (int r = 0; r < 16; ++r) pa[r >> 2][r & 3] = pack_p(r);
    }
    return;
  }
#endif
#if ATTN_LATEMAX == 2
  // after the first tile (running maximum set): exps against the running maximum straight away, in place, the same
  // turn order as below; then the packed-P test. A flagged warp renormalises each row from its fp32 exps (exact
  // values; only the e4m3 packing saturates): factor f = 2^POFF / max P, applied to the row's P and returned as the
  // O rescale, and the running maximum moves by log2(max P / 2^POFF) / c.
  if (!MASK && st.mA > -1e29f) {
    const float c = cx.p.c;
    scA = 1.f; scB = 1.f;
    const float offA = st.mA * c - ATTN_POFF, offB = st.mB * c - ATTN_POFF;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#ifdef ATTN_PROF
    const long long tq0 = clock64();
#endif
    named_bar_sync(4 + cx.wg, 256);  // my turn
#ifdef ATTN_PROF
    st.pt += clock64() - tq0;
#endif
    fence_f<64>(sacc);
#endif
#pragma unroll
    for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    fence_f<ATTN_RR_HAND>(sacc);
    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
#endif
#pragma unroll
    for (int i = ATTN_RR_HAND; i < 64; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
    auto pack_all = [&]() {
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        const float* x = sacc + 16 * cc;
        pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
        pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
        pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
        pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
      }
    };
    pack_all();
    uint32_t fl = 0u;
#pragma unroll
    for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;  // bytes <= 0x7E: no carry between bytes
#ifndef ATTN_LM_FORCE
#define ATTN_LM_FORCE -1
#endif
    const bool slow = ATTN_LM_FORCE == 0 ? false : (ATTN_LM_FORCE == 1 ? true : __any_sync(0xffffffffu, (fl & 0x80808080u) != 0u));
    if (slow) {
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
      const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
      const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
      float pmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), pmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
      pmA = fmaxf(pmA, __shfl_xor_sync(0xffffffffu, pmA, 1));
      pmA = fmaxf(pmA, __shfl_xor_sync(0xffffffffu, pmA, 2));
      pmB = fmaxf(pmB, __shfl_xor_sync(0xffffffffu, pmB, 1));
      pmB = fmaxf(pmB, __shfl_xor_sync(0xffffffffu, pmB, 2));
      constexpr float PTOP = (float)(1 << (int)ATTN_POFF);
      const float fA = pmA > PTOP ? PTOP / pmA : 1.f, fB = pmB > PTOP ? PTOP / pmB : 1.f;
#pragma unroll
      for (int i = 0; i < 64; ++i) sacc[i] *= (i & 2) ? fB : fA;
      pack_all();
      if (pmA > PTOP) st.mA += __log2f(pmA / PTOP) / c;
      if (pmB > PTOP) st.mB += __log2f(pmB / PTOP) / c;
      scA = fA; scB = fB;
    }
    return;
  }
#endif
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) sacc[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
#ifdef ATTN_DBG_NOMAX  // timing experiment only (wrong results after the first tile): no row maximum on later tiles
  if (st.mA < -1e29f) {
#else
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
#endif
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#ifdef ATTN_PROF
  const long long tq0 = clock64();
#endif
  named_bar_sync(4 + cx.wg, 256);  // my turn
#ifdef ATTN_PROF
  st.pt += clock64() - tq0;
#endif
  fence_f<64>(sacc);
#endif
  // the next warpgroup's turn starts after the first ATTN_RR_HAND of my 64 exps: two warpgroups overlap on the exp2
  // units for the rest, which hides the hand-off latency
#pragma unroll
  for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  fence_f<ATTN_RR_HAND>(sacc);
  named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
#endif
#pragma unroll
  for (int i = ATTN_RR_HAND; i < 64; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

template <int EXPMODE, int RR = 0>
DEVI void softmax_tile(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  const AttnArgs& p = cx.p;
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if constexpr (RR > 1) {
    if (need_mask) softmax_core_rr<true, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);
    else softmax_core_rr<false, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);
  } else {
    if (need_mask) softmax_core<EXPMODE, true>(cx, st, sacc, k0, pa, scA, scB);
    else softmax_core<EXPMODE, false>(cx, st, sacc, k0, pa, scA, scB);
  }
}

DEVI void issue_pv(const AttnCtx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if ATTN_TRIM & 2
  const uint64_t dv = cx.dv0 + (uint64_t)(stage * (STAGE >> 4));
#else
  const uint64_t dv = desc_sw128(smem_u32(vst));
#endif
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
#if ATTN_TRIM & 4
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72_c<1>(o, pa[cc], dv + 2 * cc);
#else
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
#endif
  wg_commit();
  fence_f<36>(o);
#else
  uint8_t* pw = cx.ring + ASTAGES * STAGE + cx.wg * 64 * 128;  // sm80 emulation staging
  const int rl = 16 * cx.w + cx.g;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 4 * cx.t4) = pa[cc][0];
    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 4 * cx.t4) = pa[cc][1];
    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][2];
    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][3];
  }
  named_bar_sync(2 + cx.wg, 128);
#pragma unroll 1
  for (int jj = 0; jj < 9; ++jj) {
#pragma unroll 1
    for (int e = 0; e < 4; ++e) {
      const int r = rl + ((e >> 1) << 3);
      const int dcol = 8 * jj + 2 * cx.t4 + (e & 1);
      float acc = 0.f;
      for (int sl = 0; sl < 128; ++sl) {
        const float pv = e4m3_to_float(pw[r * 128 + sl]);
        const float vv = e4m3_to_float(vst[dcol * 128 + ((((sl >> 4) ^ (dcol & 7))) << 4) + (sl & 15)]);
        acc += pv * vv;
      }
      o[4 * jj + e] += acc;
    }
  }
  named_bar_sync(2 + cx.wg, 128);
#endif
}

DEVI void rescale_o(AttnState& st, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
}

DEVI void release_stage(const AttnCtx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * stage);
}

#ifndef ATTN_EARLY_TEST
#define ATTN_EARLY_TEST 0  // test the next tile's K/V barrier (non-blocking) before the P.V wait; skip the blocking wait
#endif
DEVI bool mbar_test(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
#else
  return false;
#endif
}
template <int EXPMODE, int RR = 0>
DEVI void pipe_step(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int s = stage_of(cx, t), sp = stage_of(cx, t - 1);
#ifdef ATTN_PROF
  const long long c0 = clock64();
#endif
  if (!ATTN_EARLY_TEST || !st.nready) mbar_wait(cx.bars + 8 * s, phase_of(cx, t));
#ifdef ATTN_PROF
  const long long c1 = clock64();
#endif
  issue_qk(cx, sacc, s);
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  emul_qk(cx, sacc, s);
#endif
  issue_pv(cx, st.o, pin, sp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
#endif
#ifdef ATTN_PROF
  const long long c2 = clock64();
#endif
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
#ifdef ATTN_PROF
  const long long c3 = clock64();
#endif
  if (ATTN_EARLY_TEST) st.nready = t + 1 <= cx.t_end && mbar_test(cx.bars + 8 * stage_of(cx, t + 1), phase_of(cx, t + 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();  // P.V(t-1) is done
#endif
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
#ifdef ATTN_PROF
  st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += clock64() - c3;
#endif
}

DEVI void pipe_last(const AttnCtx& cx, AttnState& st, uint32_t (&pin)[4][4]) {
  const int sl = stage_of(cx, cx.t_end);
  issue_pv(cx, st.o, pin, sl);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();
#endif
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sl);
}

// two P register sets alternate (no copies: a copy into an in-flight wgmma's operand serializes the pipeline)
template <int EXPMODE, int RR = 0>
DEVI void attn_pipe(const AttnCtx& cx, AttnState& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, sacc, s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    wg_wait<0>();
#else
    emul_qk(cx, sacc, s);
#endif
    float scA, scB;
    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);
    pipe_step<EXPMODE, RR>(cx, st, sacc, t + 1, p1, p0);
  }
  if (t <= te) {
    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

#ifndef ATTN_EARLY_QK
#define ATTN_EARLY_QK 0
#endif
// Early QK^T: QK(t+1) is issued as soon as softmax(t) has packed P(t) (S is dead then), so its latency hides behind the
// P.V(t-1) drain, the O rescale and the next step's P.V issue instead of opening the next step. On entry QK(t) is in
// flight.
template <int EXPMODE, int RR, bool MORE>
DEVI void pipe_step_eq(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  // compile-time MORE: a wgmma issued under a runtime branch serializes the kernel (ptxas C7513)
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
#endif
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, sacc, sn);
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    emul_qk(cx, sacc, sn);
#endif
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (MORE) wg_wait<1>();  // P.V(t-1) is done; QK(t+1) may still run
  else wg_wait<0>();
#endif
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

template <int EXPMODE, int RR = 0>
DEVI void attn_pipe_eq(const AttnCtx& cx, AttnState& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, sacc, s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    wg_wait<0>();
#else
    emul_qk(cx, sacc, s);
#endif
    float scA, scB;
    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale
  }
  {  // QK(tb + 1) runs while the first tile's tail drains. Issued even for a single-tile range (the producer loads a
     // dummy tile): a separate single-tile path makes ptxas serialize every wgmma (C7511)
    const int sn = stage_of(cx, tb + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
    issue_qk(cx, sacc, sn);
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    emul_qk(cx, sacc, sn);
#endif
  }
  int t = tb + 1;
  for (; t + 2 <= te; t += 2) {
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t + 1, p1, p0);
  }
  if (t + 1 == te) {
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);
    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t + 1, p1, p0);
    pipe_last(cx, st, p0);
  } else if (t == te) {
    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {  // a single-tile range: P(tb) is in p0; pipe_last's wait also retires the dummy QK
    pipe_last(cx, st, p0);
  }
}

// Deeper pipeline: QK(t+1) and P.V(t-1) both run on the tensor cores during softmax(t) (two S and two P register sets).
template <int EXPMODE>
DEVI void pipe2_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pin)[4][4],
                     uint32_t (&pout)[4][4]) {
  const bool more = t + 1 <= cx.t_end;
  if (more) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, s_next, sn);
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    emul_qk(cx, s_next, sn);
#endif
  }
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (more) wg_wait<2>();  // QK(t) is done
  else wg_wait<1>();
#endif
  float scA, scB;
  softmax_tile<EXPMODE>(cx, st, s_cur, t, pout, scA, scB);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();  // P.V(t-1) (and QK(t+1), issued before it) are done
#endif
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

template <int EXPMODE>
DEVI void attn_pipe2(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, s0, s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    wg_wait<0>();
#else
    emul_qk(cx, s0, s);
#endif
    if (tb + 1 <= te) {
      const int sn = stage_of(cx, tb + 1);
      mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
      issue_qk(cx, s1, sn);
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
      emul_qk(cx, s1, sn);
#endif
    }
    float scA, scB;
    softmax_tile<EXPMODE>(cx, st, s0, tb, p0, scA, scB);
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);
    pipe2_step<EXPMODE>(cx, st, t + 1, s0, s1, p1, p0);
  }
  if (t <= te) {
    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

// ---------------- variant 53: two consumer warpgroups (240 registers), two S register sets, one P set, exp turns ----------------
// Step t (QK(t) in flight on entry): issue P.V(t-1); issue QK(t+1) into the other S set; wait QK(t); softmax(t): row max
// (vote-skipped), my exp turn (the other warpgroup's turn starts after ATTN_RR_HAND exps), then wait P.V(t-1), rescale O,
// pack P(t). P.V(t-1) and QK(t+1) run on the tensor cores during the softmax; the two warpgroups alternate on the exp2
// units. MORE (another tile follows) is compile-time: a wgmma issued under a runtime branch serializes (C7513).
#ifndef ATTN_P3_HAND
#define ATTN_P3_HAND ATTN_RR_HAND
#endif
#ifndef ATTN_P3_DIRECT
#define ATTN_P3_DIRECT 0  // 1: exps packed straight into P (S only read); needs ATTN_P3_PVW >= 1
#endif
#ifndef ATTN_P3_PVW
#define ATTN_P3_PVW 0  // where softmax(t) waits for P.V(t-1): 0 after the exps, 1 after the row max, 2 before the row max
#endif
template <bool MASK, int RR, bool PVPEND, bool MORE>
DEVI void softmax_core_p3(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4]) {
  auto pv_wait = [&]() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (PVPEND) {
      if constexpr (MORE) wg_wait<1>();  // QK(t+1), issued after P.V(t-1), may still run
      else wg_wait<0>();
    }
#endif
    fence_u<16>(&pa[0][0]);
    fence_f<36>(st.o);
  };
  if constexpr (ATTN_P3_PVW == 2) pv_wait();
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) sacc[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  float scA = 1.f, scB = 1.f;
  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  if constexpr (ATTN_P3_PVW >= 1) {
    if constexpr (ATTN_P3_PVW == 1) pv_wait();
    rescale_o(st, scA, scB);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#ifdef ATTN_PROF
  const long long tq0 = clock64();
#endif
  if constexpr (RR > 1) named_bar_sync(4 + cx.wg, 256);  // my turn
#ifdef ATTN_PROF
  st.pt += clock64() - tq0;
#endif
  fence_f<64>(sacc);
#endif
#if ATTN_P3_DIRECT
  // exps packed straight into P (S is only read: nothing written over a wgmma accumulator)
  static_assert(ATTN_P3_PVW >= 1, "direct packing overwrites P during the exps: wait for P.V(t-1) first");
  auto pk = [&](int r) -> uint32_t {
    const int cc = r >> 2, j = r & 3;
    const int base = 16 * cc + ((j & 2) ? 8 : 0) + ((j & 1) ? 2 : 0);
    const float off = (j & 1) ? offB : offA;
    return pack_e4m3x4(exp2f(fmaf(sacc[base], c, -off)), exp2f(fmaf(sacc[base + 1], c, -off)),
                       exp2f(fmaf(sacc[base + 4], c, -off)), exp2f(fmaf(sacc[base + 5], c, -off)));
  };
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    pa[r >> 2][r & 3] = pk(r);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (RR > 1) {
      if (4 * (r + 1) == (ATTN_P3_HAND & ~3)) {
        fence_u<(ATTN_P3_HAND >> 2)>(&pa[0][0]);
        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
      }
    }
#endif
  }
#else
#pragma unroll
  for (int i = 0; i < ATTN_P3_HAND; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (RR > 1) {
    fence_f<ATTN_P3_HAND>(sacc);
    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
  }
#endif
#pragma unroll
  for (int i = ATTN_P3_HAND; i < 64; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  // P.V(t-1) reads P and accumulates into O: it must be done before O is rescaled and P is overwritten
  if constexpr (ATTN_P3_PVW == 0) {
    pv_wait();
    rescale_o(st, scA, scB);
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
#endif
}

template <int RR, bool PVPEND, bool MORE>
DEVI void softmax_tile_p3(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4]) {
  const AttnArgs& p = cx.p;
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
#ifdef ATTN_P3_DBG_NOMASK  // compile experiment only (wrong results on boundary tiles)
  softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
#else
  if (need_mask) softmax_core_p3<true, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
  else softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
#endif
}

template <int RR, bool MORE>
DEVI void pipe3_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pa)[4][4]) {
  const int sp = stage_of(cx, t - 1);
#ifdef ATTN_PROF
  const long long c0 = clock64();
#endif
#ifndef ATTN_P3_DBG_NOPV  // compile experiment only: no P.V in the loop
  issue_pv(cx, st.o, pa, sp);  // P(t-1), V(t-1)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_fence(); wg_commit();
#endif
#ifdef ATTN_PROF
  const long long ca = clock64();
  long long cb = ca;
#endif
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
#ifdef ATTN_PROF
    cb = clock64();
#endif
    issue_qk(cx, s_next, sn);
  }
#ifdef ATTN_PROF
  const long long c1 = clock64();
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (MORE) wg_wait<2>();  // QK(t) is done; P.V(t-1) and QK(t+1) may still run
  else wg_wait<1>();
#endif
#ifdef ATTN_PROF
  const long long c2 = clock64();
#endif
  softmax_tile_p3<RR, true, MORE>(cx, st, s_cur, t, pa);
#ifdef ATTN_PROF
  const long long c3 = clock64();
#endif
  release_stage(cx, sp);
#ifdef ATTN_PROF
#ifdef ATTN_P3_PROF_ISSUE  // "wait" = P.V issue, "qk" = K/V barrier wait, "pv" = QK issue + QK wait + the tail
  st.pw += ca - c0; st.pq += cb - ca; st.ps += c3 - c2; st.pp += (c2 - cb) + (clock64() - c3);
#else
  st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += clock64() - c3;
#endif
#endif
}

template <int RR>
DEVI void attn_pipe3(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa[4][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  {
    // QK(tb + 1) is issued even for a single-tile range (the producer loads a dummy tile): one uniform prologue
    // (a separate single-tile path makes ptxas serialize every wgmma: C7511)
    const int s = stage_of(cx, tb), sn = stage_of(cx, tb + 1);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, s0, s);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
    issue_qk(cx, s1, sn);
    wg_wait<1>();  // QK(tb) is done; QK(tb+1) may still run
    softmax_tile_p3<RR, false, true>(cx, st, s0, tb, pa);  // O is still zero: nothing pending on it
  }
  int t = tb + 1;  // QK(t) in flight, into s1
  for (; t + 1 < te; t += 2) {
    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);
    pipe3_step<RR, true>(cx, st, t + 1, s0, s1, pa);
  }
  if (t + 1 == te) {  // two tiles left
    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);
    pipe3_step<RR, false>(cx, st, t + 1, s0, s1, pa);
  } else if (t == te) {  // one tile left
    pipe3_step<RR, false>(cx, st, t, s1, s0, pa);
  } else {  // a single-tile range: retire the dummy QK
    wg_wait<0>();
  }
  pipe_last(cx, st, pa);
#endif
}

// ---------------- half tiles, software-pipelined (QK of the next 64-key half and P.V of the previous one run on the
// tensor cores during this half's softmax; two S and two P register sets of half size fit three warpgroups) ----------------
template <bool MASK>
DEVI void softmax_half(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[2][4], float& scA, float& scB) {
  auto V = [&](int i) -> float {
    if constexpr (!MASK) {
      return sacc[i];
    } else {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      return bad ? -INFINITY : sacc[i];
    }
  };
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))
  float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));
  float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));
#undef MX4
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  auto E = [&](int i) -> float { return exp2f(fmaf(V(i), c, (i & 2) ? -offB : -offA)); };
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    const int o = 16 * cc;
    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));
    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));
    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));
    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));
  }
}

DEVI void softmax_half_tile(const AttnCtx& cx, AttnState& st, const float* sacc, int u, uint32_t (&pa)[2][4], float& scA, float& scB) {
  const AttnArgs& p = cx.p;
  const int k0 = (u >> 1) * NK + 64 * (u & 1);
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) softmax_half<true>(cx, st, sacc, k0, pa, scA, scB);
  else softmax_half<false>(cx, st, sacc, k0, pa, scA, scB);
}

template <int H>
DEVI void issue_pv_h(const AttnCtx& cx, float* o, uint32_t (&pa)[2][4], int stage) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;
  uint64_t dv0 = desc_sw128(smem_u32(vst)) + 4 * H;
  uint64_t dv1 = dv0 + 2;
  asm volatile("" : "+l"(dv0), "+l"(dv1));
  fence_u<8>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
  wgmma_fp8_rs_n72(o, pa[0], dv0, 1);
  wgmma_fp8_rs_n72(o, pa[1], dv1, 1);
  wg_commit();
  fence_f<36>(o);
#endif
}

// sub-step u = 2 t + h covers keys [128 t + 64 h, +64); H (= u & 1) is a compile-time constant at every call
template <int H>
DEVI void issue_qk_u(const AttnCtx& cx, float* s, int u) {
  const int t = u >> 1;
  const int st = stage_of(cx, t);
  if (H == 0) mbar_wait(cx.bars + 8 * st, phase_of(cx, t));
  issue_qk_h(cx, s, st, H);
}

// MORE: issue the next half's QK (every step but the last; the wgmma groups never depend on a runtime branch)
template <int HC, bool MORE>
DEVI void pipe2h_step(const AttnCtx& cx, AttnState& st, int u, float* s_cur, float* s_next, uint32_t (&pin)[2][4],
                      uint32_t (&pout)[2][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (MORE) issue_qk_u<1 - HC>(cx, s_next, u + 1);
  const int up = u - 1;
  issue_pv_h<1 - HC>(cx, st.o, pin, stage_of(cx, up >> 1));
  if constexpr (MORE) wg_wait<2>();  // QK(u) is done
  else wg_wait<1>();
  float scA = 1.f, scB = 1.f;
#if ATTN_BISECT == 1
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) pout[i][j] = __float_as_uint(s_cur[4 * i + j]);
#else
  softmax_half_tile(cx, st, s_cur, u, pout, scA, scB);
#endif
  wg_wait<0>();  // P.V(u-1) (and QK(u+1), issued before it) are done
  fence_u<8>(&pin[0][0]);
  fence_f<36>(st.o);
  if (HC == 0) release_stage(cx, stage_of(cx, up >> 1));  // u-1 was the second half of its tile
#if ATTN_BISECT != 2
  rescale_o(st, scA, scB);
#endif
#endif
}

DEVI void attn_pipe2h(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  const int u0 = 2 * tb, u_end = 2 * te + 1;
  uint32_t p0[2][4], p1[2][4];
  {
    issue_qk_u<0>(cx, s0, u0);
    wg_wait<0>();
    issue_qk_u<1>(cx, s1, u0 + 1);  // u_end >= u0 + 1 always (two halves per tile)
    float scA, scB;
    softmax_half_tile(cx, st, s0, u0, p0, scA, scB);
  }
  int u = u0 + 1;  // odd
  for (; u < u_end; u += 2) {
    pipe2h_step<1, true>(cx, st, u, s1, s0, p0, p1);
    pipe2h_step<0, true>(cx, st, u + 1, s0, s1, p1, p0);
  }
  // u == u_end here (odd: the last tile's second half)
  pipe2h_step<1, false>(cx, st, u, s1, s0, p0, p1);
  issue_pv_h<1>(cx, st.o, p1, stage_of(cx, te));
  wg_wait<0>();
  fence_u<8>(&p1[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, stage_of(cx, te));
#endif
}

template <int NWG, int EXPMODE, bool OVL, bool PIPE = false, bool PIPE2 = false, bool RRS = false, bool HALF = false, bool PIPE2H = false,
          bool PIPE3 = false>
#ifdef ATTN_DBG_LB  // compile probe only: the register budget ptxas would need (the kernel cannot launch like this)
__global__ void __launch_bounds__(ATTN_DBG_LB, 1) attn_fwd_kernel(AttnArgs p) {
#else
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_kernel(AttnArgs p) {
#endif
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int QBT = 8 * NWG;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);           // full[4], empty[4]
  uint8_t* qs = base + 1024;                      // 64*NWG rows x 64 B (SW64)
  uint8_t* ring = qs + 4096 * NWG;                // ASTAGES x (K tile, V tile)
#ifdef ATTN_PROF
  const size_t cta_id = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 0] = gtimer();
#endif
  const int qb = p.nqb - 1 - blockIdx.x;          // heaviest (latest) query blocks first
  const int h = p.cl2 ? (blockIdx.y >> 1) : (blockIdx.y & 1), split = p.cl2 ? (blockIdx.y & 1) : (blockIdx.y >> 1), b = blockIdx.z;
  const int L = p.L;
  const int seq = p.seq_lens[b];
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  const int nk = seq + L - first;
  const int q_first = qb * QBT;
  const int q_last = min(q_first + QBT - 1, L - 1);
  const int kmax_last = nk - L + q_last;
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  int t_begin = kmin_first / NK, t_end = kmax_last / NK;
  if (p.nsplit > 1) {
    const int ntiles = t_end - t_begin + 1;
    const int per = (ntiles + p.nsplit - 1) / p.nsplit;
    const int tb = t_begin + split * per;
    t_end = min(t_end, tb + per - 1);
    t_begin = tb;  // may exceed t_end: empty split
  }
  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(bars + 8 * s, 1);
#else
      mbar_init(bars + 8 * s, 128);
#endif
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup (one thread issues the bulk copies) ----------------
    const int ptid = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (NWG >= 3 || PIPE2 || PIPE3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (ptid == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();  // the staged K/V tiles
      if (ATTN_PF && p.pf != nullptr) {
        // the attention leaves DRAM mostly idle: warm L2 with this CTA's slice of the next GEMM's weight
        const unsigned long long nct = (unsigned long long)gridDim.x * gridDim.y * gridDim.z;
        const unsigned long long cid = ((unsigned long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const unsigned long long per = (p.pf_bytes / nct + 255ull) & ~255ull;
        const unsigned long long b0 = cid * per, b1 = min(b0 + per, p.pf_bytes);
        for (unsigned long long off = b0; off < b1; off += 32768ull)
          prefetch_l2(p.pf + off, (uint32_t)min(32768ull, b1 - off) & ~15u);
      }
      int s = 0;
      uint32_t ph = 0;
      // PIPE3 always issues QK(t_begin + 1): a single-tile range gets a dummy second load (tile t_end again)
      constexpr bool DUMMY = PIPE3 || (PIPE && RRS && ATTN_EARLY_QK);  // always issue QK(t_begin + 1)
      const int t_last = (DUMMY && t_begin == t_end) ? t_end + 1 : t_end;
      for (int t = t_begin; t <= t_last; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        const int tt = min(t, t_end);
        bulk_g2s(dst, p.kt + (tb0 + tt) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.vt + (tb0 + tt) * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
#else
    if constexpr (ATTN_EARLY_Q) pdl_wait_attn();
    int s = 0;
    uint32_t ph = 0;
    for (int t = t_begin; t <= t_end; ++t) {
      mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
      const uint32_t dst = smem_u32(ring + s * STAGE);
      for (int i = ptid; i < STAGE / 16; i += 128) {
        const uint8_t* src = i < TILE_K / 16 ? p.kt + (tb0 + t) * TILE_K + i * 16 : p.vt + (tb0 + t) * TILE_V + (i * 16 - TILE_K);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * s) : "memory");
      if (++s == ASTAGES) { s = 0; ph ^= 1; }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
    return;
  }
  // ---------------- consumers (warpgroups 1 .. NWG) ----------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // setmaxnreg moves registers inside the CTA's launch allocation: 640 threads launch with 96 each, and the producer's
  // 72 x 128 freed registers cover at most +16 for each of the 512 consumer threads
  if constexpr (NWG == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  else if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else if constexpr (PIPE2 || PIPE3) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // stage Q: row r = (token q_first + r/8, head 8h + r%8) -> smem SW64
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
    const int r = i >> 2, c = i & 3;
    const int tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) {
      const size_t trow = (size_t)b * L + tok;
      v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    }
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  named_bar_sync(1, 128 * NWG);
  // this thread's rows: A = (token q_first + 8wg + 2w, head g), B = token + 1
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  AttnState stt;
#pragma unroll
  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
#ifdef ATTN_PROF
  stt.pw = stt.pq = stt.ps = stt.pp = stt.pt = 0;
  const long long c_start = clock64();
  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 1] = gtimer();
#endif
  AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end,
             desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)), t_begin};
  // the output gate, loaded before the tile loop so that the epilogue does not wait on global loads (variants with
  // registers to spare only: the pipelined ones would spill)
  constexpr bool GPF = ATTN_GATE_PF && !PIPE && !PIPE2 && !PIPE2H && !PIPE3 && !HALF && NWG <= 3;
  uint32_t gpf[2][8];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = 0u;
    if (GPF && (p.nsplit == 1 || (p.cl2 && split == 0)) && tok < L) {
      const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + tok) * 2304 + 1280 + (8 * h + g) * 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = *reinterpret_cast<const uint32_t*>(gp + 8 * jj + 2 * t4);
    }
  }
  float s0[64];
  if (OVL && t_begin <= t_end) {
    mbar_wait(bars, 0);
    issue_qk(cx, s0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    wg_wait<0>();
#else
    emul_qk(cx, s0, 0);
#endif
  }
  if constexpr (PIPE2H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float s1[32];
    attn_pipe2h(cx, stt, s0, s1);
#else
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);
#endif
  } else if constexpr (HALF) {
    for (int t = t_begin; t <= t_end; ++t) attn_step_h<EXPMODE>(cx, stt, s0, t);
  } else if constexpr (PIPE3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    float s1[64];
#ifndef ATTN_P3_RR
#define ATTN_P3_RR NWG
#endif
    attn_pipe3<ATTN_P3_RR>(cx, stt, s0, s1);
#else
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);
#endif
  } else if constexpr (PIPE2) {
    float s1[64];
    attn_pipe2<EXPMODE>(cx, stt, s0, s1);
  } else if constexpr (PIPE && RRS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
#endif
    if constexpr (ATTN_EARLY_QK) attn_pipe_eq<EXPMODE, NWG>(cx, stt, s0);
    else attn_pipe<EXPMODE, NWG>(cx, stt, s0);
  } else if constexpr (PIPE) attn_pipe<EXPMODE>(cx, stt, s0);
  else if constexpr (RRS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
#endif
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL, NWG>(cx, stt, s0, t);
  } else
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL>(cx, stt, s0, t);
#ifdef ATTN_PROF
  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 2] = gtimer();
  if ((ctid & 127) == 0 && g_attn_prof) {
    const size_t cta = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    unsigned long long* pr = g_attn_prof + (cta * 4 + wg) * 8;
    pr[0] = stt.pw; pr[1] = stt.pq; pr[2] = stt.ps; pr[3] = stt.pp; pr[4] = clock64() - c_start;
    pr[5] = t_end - t_begin + 1;
    unsigned int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); pr[6] = sm;
    pr[7] = stt.pt;
  }
#endif
  float* o = stt.o;
  const float mA = stt.mA, mB = stt.mB;
  // the denominator (column 64) sits in the t4 == 0 lane of each quad
  float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;

#if ATTN_CL2
  if (p.cl2) {  // josemiguel (att_top80): split 1 hands its (O, m, l) to split 0 of the same cluster through DSMEM
    constexpr int NT = 128 * NWG;
    float* xs = reinterpret_cast<float*>(ring + ASTAGES * STAGE);  // extra dynamic smem past the K/V ring
    if (split == 1) {
#pragma unroll
      for (int i = 0; i < 32; ++i) xs[i * NT + ctid] = o[i];
      xs[32 * NT + ctid] = mA; xs[33 * NT + ctid] = mB; xs[34 * NT + ctid] = lA; xs[35 * NT + ctid] = lB;
    }
    asm volatile("barrier.cluster.arrive.release;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
    if (split == 1) {  // keep this CTA's shared memory alive until split 0 has read it
      asm volatile("barrier.cluster.arrive.release;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
      return;
    }
    uint32_t rx;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rx) : "r"(smem_u32(xs) + 4u * (uint32_t)ctid), "r"(1));
    float v[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v[i]) : "r"(rx + 4u * (uint32_t)(i * NT)) : "memory");
    asm volatile("barrier.cluster.arrive.release;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
    // the attn_combine2 merge: M = max m, an empty split (l == 0) contributes nothing
    const float MA = fmaxf(mA, v[32]), MB = fmaxf(mB, v[33]);
    const float a0 = lA != 0.f ? exp2f((mA - MA) * p.c) : 0.f, a1 = v[34] != 0.f ? exp2f((v[32] - MA) * p.c) : 0.f;
    const float b0 = lB != 0.f ? exp2f((mB - MB) * p.c) : 0.f, b1 = v[35] != 0.f ? exp2f((v[33] - MB) * p.c) : 0.f;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      o[4 * jj] = a0 * o[4 * jj] + a1 * v[4 * jj];
      o[4 * jj + 1] = a0 * o[4 * jj + 1] + a1 * v[4 * jj + 1];
      o[4 * jj + 2] = b0 * o[4 * jj + 2] + b1 * v[4 * jj + 2];
      o[4 * jj + 3] = b0 * o[4 * jj + 3] + b1 * v[4 * jj + 3];
    }
    lA = a0 * lA + a1 * v[34];
    lB = b0 * lB + b1 * v[35];
  }
#endif
  // ---- epilogue: partials for a split, else O / l, per-head RMSNorm, * sigmoid(gate) ----
  if (p.nsplit > 1 && !p.cl2) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      const size_t trow = (size_t)b * L + tok;
      const size_t T = (size_t)gridDim.z * L;
      float* wp = p.ws + ((size_t)split * T * 16 + trow * 16 + head) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? mB : mA;
        wp[65] = half ? lB : lA;
      }
    }
#if ATTN_MERGE
    if (g_attn_cnt != nullptr) {
      // the last split to finish this (batch, query block, kv head) merges every split's partials and writes the output
      // (the threadfence-reduction pattern: each split's stores, fence, then one counter atomic per CTA)
      __shared__ int s_last;
      __threadfence();
      named_bar_sync(1, 128 * NWG);
      if (ctid == 0) {
        const int unit = (b * p.nqb + qb) * 2 + h;
        const int old = atomicAdd(g_attn_cnt + unit, 1);
        s_last = old == p.nsplit - 1;
        if (s_last) g_attn_cnt[unit] = 0;  // every split has arrived: ready for the next call
      }
      named_bar_sync(1, 128 * NWG);
      if (s_last) {
        __threadfence();
        const size_t T = (size_t)gridDim.z * L;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int tok = half ? tokB : tokA;
          if (tok >= L) continue;
          const size_t trow = (size_t)b * L + tok;
          float M = -1e30f;
          for (int s2 = 0; s2 < p.nsplit; ++s2) M = fmaxf(M, p.ws[((size_t)s2 * T * 16 + trow * 16 + head) * 66 + 64]);
          float om[16], lm = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) om[i] = 0.f;
          for (int s2 = 0; s2 < p.nsplit; ++s2) {
            const float* wq = p.ws + ((size_t)s2 * T * 16 + trow * 16 + head) * 66;
            const float ls = wq[65], ms = wq[64];
            if (ls != 0.f) {  // an empty split contributes nothing
              const float sc = exp2f((ms - M) * p.c);
#pragma unroll
              for (int jj = 0; jj < 8; ++jj) {
                const float2 v = *reinterpret_cast<const float2*>(wq + 8 * jj + 2 * t4);
                om[2 * jj] += sc * v.x;
                om[2 * jj + 1] += sc * v.y;
              }
              lm += sc * ls;
            }
          }
          const float inv = p.v_scale / lm;
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) { om[i] *= inv; ss += om[i] * om[i]; }
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float rr = rsqrtf(ss / 64.f + 1e-5f);
          const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64;
          __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const int d = 8 * jj + 2 * t4;
            const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
            const float x0 = om[2 * jj] * rr, x1 = om[2 * jj + 1] * rr;
            const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
            *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
          }
        }
      }
    }
#endif
#ifdef ATTN_PROF
    if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 3] = gtimer();
#endif
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    o[4 * jj] *= iA; o[4 * jj + 1] *= iA; o[4 * jj + 2] *= iB; o[4 * jj + 3] *= iB;
    ssA += o[4 * jj] * o[4 * jj] + o[4 * jj + 1] * o[4 * jj + 1];
    ssB += o[4 * jj + 2] * o[4 * jj + 2] + o[4 * jj + 3] * o[4 * jj + 3];
  }
  ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
  ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
  ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
  ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
  const float rA = rsqrtf(ssA / 64.f + 1e-5f), rB = rsqrtf(ssB / 64.f + 1e-5f);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
    if (tok >= L) continue;
    const size_t trow = (size_t)b * L + tok;
    const float rr = half ? rB : rA;
    const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64;
    __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int d = 8 * jj + 2 * t4;
      float2 gv;
      if constexpr (GPF) {
        const uint32_t gbits = gpf[half][jj];
        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));
      } else {
        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
      }
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
#ifdef ATTN_PROF
  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 3] = gtimer();
#endif
}

// ---------------- stream-K attention ----------------
// The (pair, key tile) space, pair = (batch, query block, kv head) in that order, is cut into gridDim.x equal ranges of W
// tiles, one per CTA, so every CTA (and SM) gets the same work: a fixed grid of nqb x 2 x B CTAs leaves the last wave
// part-empty (T=753 full: 128 CTAs on 132 SMs; T=3012 full: 256 CTAs = 1.94 waves). A CTA runs its range as one segment
// per pair it touches, each writing a partial (O, m, l) for the pair's QBT x 8 rows to ws slot pair + cta (unique: every
// segment starts at a pair or a CTA boundary, so slots run 0 .. npairs + G - 2); attn_combine_sk_kernel merges them. The ring (stage, phase) continues across segments, and the exp-turn
// hand-off of the last warpgroup at a segment's end opens the next segment (no extra start arrive after segment 0).
#ifndef ATTN_SK_MAXSEG
#define ATTN_SK_MAXSEG 4
#endif
#ifndef ATTN_SK_MAXPAIRS
#define ATTN_SK_MAXPAIRS 1536
#endif
DEVI void sk_pair(const AttnArgs& p, int QBT, int pp, int& b, int& qb, int& h, int& tb, int& te, int& nk) {
  h = pp & 1;
  const int bq = pp >> 1;
  b = bq / p.nqb;
  qb = bq - b * p.nqb;
  const int L = p.L, seq = p.seq_lens[b];
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  nk = seq + L - first;
  const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  tb = kmin_first / NK;
  te = (nk - L + q_last) / NK;
}

template <int NWG, int EXPMODE, bool PIPE, bool RRS>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_sk_kernel(AttnArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  pdl_enter_attn();
  constexpr int QBT = 8 * NWG, NT = 128 * (NWG + 1);
  constexpr int PER = (ATTN_SK_MAXPAIRS + NT - 1) / NT;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NWG;
  __shared__ int s_pre[ATTN_SK_MAXPAIRS + 1];
  __shared__ int s_wsum[NT / 32];
  const int npairs = p.nb * p.nqb * 2;
  // per-pair tile counts -> inclusive prefix s_pre[pp + 1] (thread i owns pairs [i * PER, i * PER + PER))
  {
    int cnt[PER];
    int sum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int pp = threadIdx.x * PER + k;
      int n = 0;
      if (pp < npairs) {
        int b, qb, h, tb, te, nk;
        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
        n = max(0, te - tb + 1);
      }
      cnt[k] = n;
      sum += n;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int incl = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane == 31) s_wsum[wid] = incl;
    __syncthreads();
    int wbase = 0;
    for (int i = 0; i < wid; ++i) wbase += s_wsum[i];
    int run = wbase + incl - sum;  // exclusive prefix of this thread's first pair
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int pp = threadIdx.x * PER + k;
      run += cnt[k];
      if (pp < npairs) s_pre[pp + 1] = run;
    }
    if (threadIdx.x == 0) s_pre[0] = 0;
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = s_pre[npairs];
  const int W = (total + (int)gridDim.x - 1) / (int)gridDim.x;
  const int r0 = min((int)blockIdx.x * W, total), r1 = min(r0 + W, total);
  // first pair of the range: the last pp with s_pre[pp] <= r0 (binary search)
  int lo = 0, hi = npairs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_pre[mid] <= r0) lo = mid; else hi = mid - 1;
  }
  const int pp0 = lo;
  if (threadIdx.x == 0) {  // for attn_combine_sk_kernel: W, the prefix, each CTA's first pair
    p.skbuf[2 + npairs + blockIdx.x] = pp0;
    if (blockIdx.x == 0) p.skbuf[0] = W;
  }
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i <= npairs; i += NT) p.skbuf[1 + i] = s_pre[i];
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup ----------------
    if constexpr (NWG >= 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int pp = pp0; r0 < r1 && pp < npairs && s_pre[pp] < r1; ++pp) {
        int b, qb, h, tb, te, nk;
        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
        const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];
        const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
        for (int t = tb + l0; t < tb + l1; ++t) {
          mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
          const uint32_t full = bars + 8 * s;
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
          if (++s == ASTAGES) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  // ---------------- consumers ----------------
  if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // the consumers' loop state (pair, ring position) lives in shared memory, not in registers across the tile loop:
  // ctid 0 writes the next segment's values after the post-staging barrier; everyone reads them after the top barrier
  __shared__ int s_loop[2];
  if (ctid == 0) { s_loop[0] = pp0; s_loop[1] = 0; }
  for (int seg = 0;; ++seg) {
    named_bar_sync(1, 128 * NWG);  // (also: every consumer warpgroup is done with the previous segment's Q)
    const int pp = reinterpret_cast<volatile int*>(s_loop)[0], ring0 = reinterpret_cast<volatile int*>(s_loop)[1];
    if (!(r0 < r1 && pp < p.nb * p.nqb * 2 && s_pre[pp] < r1)) break;
    int b, qb, h, tb, te, nk;
    sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
    const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];
    const int stb = tb + l0, ste = tb + l1 - 1;
    const int L = p.L;
    const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);
    for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
      const int r = i >> 2, c = i & 3;
      const int tok = q_first + (r >> 3);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok < L) {
        const size_t trow = (size_t)b * L + tok;
        v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);
      }
      *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 128 * NWG);
    if (ctid == 0) { s_loop[0] = pp + 1; s_loop[1] = ring0 + ste - stb + 1; }  // read after the next top barrier
    const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
    const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
    const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
    AttnState stt;
#pragma unroll
    for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
    stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
#ifdef ATTN_PROF
    stt.pw = stt.pq = stt.ps = stt.pp = stt.pt = 0;
#endif
    AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, stb, ste,
               desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)),
               stb - ring0};
    float s0[64];
    if constexpr (PIPE && RRS) {
      if (seg == 0 && wg == NWG - 1) named_bar_arrive(4, 256);  // warpgroup 0 starts (later segments: the last hand-off)
      attn_pipe<EXPMODE, NWG>(cx, stt, s0);
    } else {
      for (int t = stb; t <= ste; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);
    }
    // partial (O unnormalized, m, l) of this segment: slot blockIdx.x * MAXSEG + seg, row (token in block) * 8 + g
    float* o = stt.o;
    const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
    float* wslot = p.ws + ((size_t)pp + blockIdx.x) * (QBT * 8 * 66);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      float* wp = wslot + ((tok - q_first) * 8 + g) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? stt.mB : stt.mA;
        wp[65] = half ? lB : lA;
      }
    }
  }
#else
  __trap();  // sm_90 only
#endif
}

// stream-K merge: one warp per R (token, head) rows (adjacent heads of one kv head), the pair's partials from the CTAs
// whose ranges cover it, then O / l, the per-head RMSNorm and * sigmoid(gate)
template <int R, int QBT>
__global__ void __launch_bounds__(256) attn_combine_sk_kernel(const float* __restrict__ ws, const int* __restrict__ skbuf,
                                                              int T, int L, int nqb, const __nv_bfloat16* __restrict__ qkv,
                                                              __nv_bfloat16* __restrict__ out, float c, float v_scale) {
  pdl_enter_attn();
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * (16 / R)) return;
  const int r0 = R * wid;
  const int tok = r0 >> 4, head = r0 & 15;
  const int b = tok / L, tq = tok - b * L, qb = tq / QBT;
  const int npairs = (T / L) * nqb * 2;
  const int pp = (b * nqb + qb) * 2 + (head >> 3);
  const int W = skbuf[0];
  const int* pre = skbuf + 1;
  const int i0 = pre[pp] / W, i1 = (pre[pp + 1] - 1) / W;
  const int rowp = (tq - qb * QBT) * 8 + (head & 7);
  float M[R], o0[R], o1[R], l[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }
  for (int i = i0; i <= i1; ++i) {
    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;
#pragma unroll
    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);
  }
  for (int i = i0; i <= i1; ++i) {
    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;
    float ls[R], ms[R];
    float2 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ls[r] = wp[66 * r + 65];
      ms[r] = wp[66 * r + 64];
      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (ls[r] != 0.f) {
        const float sc = exp2f((ms[r] - M[r]) * c);
        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];
      }
    }
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = v_scale / l[r];
    o0[r] *= inv; o1[r] *= inv;
    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);
  }
  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;
  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));
    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =
        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));
  }
}

// merge key splits and apply the output norm * sigmoid(gate): one warp per (token, head)
__global__ void __launch_bounds__(256) attn_combine_kernel(const float* __restrict__ ws, int nsplit, int T,
                                                           const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                                                           float c, float v_scale) {
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * 16) return;
  const int tok = wid >> 4, head = wid & 15;
  float M = -1e30f;
  for (int s = 0; s < nsplit; ++s) M = fmaxf(M, ws[((size_t)s * T * 16 + wid) * 66 + 64]);
  float o0 = 0.f, o1 = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * T * 16 + wid) * 66;
    const float ls = wp[65];
    if (ls == 0.f) continue;  // empty split
    const float sc = exp2f((wp[64] - M) * c);
    const float2 v = *reinterpret_cast<const float2*>(wp + 2 * lane);
    o0 += sc * v.x; o1 += sc * v.y; l += sc * ls;
  }
  const float inv = v_scale / l;
  o0 *= inv; o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float r = rsqrtf(ss / 64.f + 1e-5f);
  const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane));
  const float y0 = o0 * r / (1.f + __expf(-gv.x)), y1 = o1 * r / (1.f + __expf(-gv.y));
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * 1024 + head * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// Same merge, R (token, head) rows per warp (adjacent heads of one token): all R rows' loads are in flight together.
template <int R>
__global__ void __launch_bounds__(256) attn_combine2_kernel(const float* __restrict__ ws, int nsplit, int T,
                                                            const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                                                            float c, float v_scale) {
  pdl_enter_attn();
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * (16 / R)) return;
  const int r0 = R * wid;  // rows r0 .. r0 + R - 1: token r0 >> 4, heads (r0 & 15) ..
  const int tok = r0 >> 4, head = r0 & 15;
  float M[R], o0[R], o1[R], l[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;
#pragma unroll
    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);
  }
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;
    float ls[R], ms[R];
    float2 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ls[r] = wp[66 * r + 65];
      ms[r] = wp[66 * r + 64];
      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (ls[r] != 0.f) {  // an empty split contributes nothing
        const float sc = exp2f((ms[r] - M[r]) * c);
        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];
      }
    }
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = v_scale / l[r];
    o0[r] *= inv; o1[r] *= inv;
    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);
  }
  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;
  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));
    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =
        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));
  }
}

}  // namespace okc_attn
'''


def _build(fast_scales=True):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + _CUDA_SRC + GLUE
    # josemiguel (att_kp): module switches -> compile-time flags (the repack below follows the same switches)
    src = f"#define MOE_KP {int(MOE_KP_ON)}\n#define MOE_DQ8 {int(MOE_DQ8_ON)}\n" + src
    name = "okc_ap_t81" if fast_scales else "okc_apx_t81"  # josemiguel: fresh name
    return load_inline(name, cpp_sources=CPP, cuda_sources=src, functions=["qk_prep", "moe_route", "moe_plan", "moe_gather", "moe_gather_plan", "moe_combine", "moe_gemm", "moe_init", "moe_gemm_p", "moe_fused", "boundary", "boundary_rc", "kv_gather", "attn_prep", "attn_fwd", "attn_init"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math"])

_SIDE_STREAM = []  # the side stream for the router GEMM + top-8 (created in prepare)
def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# nibble slot i (the old layout's 4i..4i+3) -> bit positions of (m0, m1, m2, sign) in the 32-bit word (see convert8)
_CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}  # MOE_DQ7 layout


# josemiguel (att_kp) MOE_DQ8: DQ8 word bit _DQ8_PERM[b] = DQ7 word bit b, from the source bit of each output bit o
# (o in the mask 0x81C081C0) of register R: DQ7 = q & M, (q << 4), rotl 10, (q << 6) | rotl 14 (o = 8, 24);
# DQ8 = q & M, rotl 10, rotl 13, ((q & 0x001B001B) * 0x4108): shift 8 at o = 8, 24, 14 at o = 15, 31, else 3.
def _dq8_perm():
    def src7(R, o):
        return [o, o - 4, (o - 10) % 32, (o - 14) % 32 if o in (8, 24) else o - 6][R]
    def src8(R, o):
        return [o, (o - 10) % 32, (o - 13) % 32, o - (8 if o in (8, 24) else 14 if o in (15, 31) else 3)][R]
    perm = [None] * 32
    for R in range(4):
        for o in (6, 7, 8, 15, 22, 23, 24, 31):
            assert perm[src7(R, o)] is None
            perm[src7(R, o)] = src8(R, o)
    assert sorted(perm) == list(range(32))
    return perm


_DQ8_PERM = _dq8_perm()
_CODE_POS8 = {i: tuple(_DQ8_PERM[b] for b in v) for i, v in _CODE_POS.items()}


def _kp_sigma(n, dev):
    """josemiguel (att_kp) MOE_KP: logical index held at physical index P of a K axis of length n (64-wide chunks):
    P = 64c + 16j + 8h + 2t + b -> 64c + 16t + 4j + 2h + b (a bijection inside every chunk; identity when KP is off)."""
    P = torch.arange(n, device=dev)
    if not MOE_KP_ON:
        return P
    c, j, h, t, b = P >> 6, (P >> 4) & 3, (P >> 3) & 1, (P >> 1) & 3, P & 1
    return 64 * c + 16 * t + 4 * j + 2 * h + b


def _repack(w, sf, gated):
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]."""
    E, N, _ = w.shape
    NT = N // 128
    dev = w.device
    sig = _kp_sigma(4096, dev)  # josemiguel: KP order of both K axes (GEMM1: hidden, matched by moe_gather; GEMM2: inter)
    if gated:
        nt = torch.arange(NT, device=dev).view(NT, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        # josemiguel: GEMM1 writes intermediate physical column 64 nt + 8q + g; KP makes it logical sig[...] (W2's order)
        ip = sig[64 * nt + 8 * q + (lr & 7)]
        perm = torch.where(lr < 8, ip, 4096 + ip).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, NT, KS, WBLK), dtype=torch.uint8, device=dev)
    sfu = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    cpos = _CODE_POS8 if MOE_DQ8_ON else _CODE_POS  # josemiguel: DQ8 bit permutation
    pos = torch.tensor([cpos[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        c = _codes(w[e][perm])[:, sig].to(torch.int32)  # [N, 4096]; josemiguel: KP column order
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
        c = c.view(NT, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        # -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(NT, KS, 2, 4, 8, 4, 4, 8)
        # nibble index for (half, hk, b): i = 3 - (half + 2*hk) + 4*b; flattened order (half, hk, b):
        # (0,0,0)->3 (0,0,1)->7 (0,1,0)->1 (0,1,1)->5 (1,0,0)->2 (1,0,1)->6 (1,1,0)->0 (1,1,1)->4
        # bit layout read by convert8 (rotate + mask per register): code bit b of the code in nibble slot i goes to
        # bit _CODE_POS[i][b] (b: m0, m1, m2, sign)
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(NT, KS, 4096)
        s = sfu[e][perm].view(NT, 2, 4, 2, 8, KS, 4)  # rows [nt, wg, w, half, g]; cols [ks, j]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(NT, KS, 512)  # [nt, ks, wg, w, g, j, half]
        out[e, :, :, 4096:] = s
    return out

def _attention_fallback(data, q8, cfg):
    """Local (non-Hopper) attention over the paged FP8 cache, FP32 math. Testing only."""
    B, L = cfg["batch"], cfg["q_len"]
    page, window = cfg["page_size"], cfg["window"]
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    kf = data["k_cache"].view(-1, HKV, HD)
    vf = data["v_cache"].view(-1, HKV, HD)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    out = torch.empty((B * L, HQ, HD), dtype=torch.bfloat16, device=q8.device)
    seq_lens = data["seq_lens"].tolist()
    for b in range(B):
        seq = seq_lens[b]
        first = max(0, seq - window + 1) if window else 0
        kp = torch.arange(first, seq + L, device=q8.device)
        rows = data["page_table"][b].long()[kp // page] * page + kp % page
        keys = kf[rows].float() * ks
        vals = vf[rows].float() * vs
        q = q8[b * L:(b + 1) * L].float()
        for c in range(0, L, 1024):
            qp = seq + torch.arange(c, min(c + 1024, L), device=q8.device)
            vis = kp[None, :] <= qp[:, None]
            if window:
                vis &= kp[None, :] > qp[:, None] - window
            qq = q[c:c + 1024].view(-1, HKV, HQ // HKV, HD)
            att = torch.einsum("lkgd,skd->lkgs", qq, keys) * scale
            att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
            out[b * L + c: b * L + c + qq.shape[0]] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(-1, HQ, HD).to(torch.bfloat16)
    return out


def _attention(data, q8, cfg):
    if _fa3 is None:
        return _attention_fallback(data, q8, cfg)
    window = cfg["window"]
    scaled = cfg["kv_scale"] != 1.0
    descale = {}
    if scaled:
        B = cfg["batch"]
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, HKV),
                       v_descale=data["v_scale"].reshape(1, 1).expand(B, HKV))
    out = _fa3(q=q8.view(-1, HQ, HD), k_cache=data["k_cache"], v_cache=data["v_cache"],
               page_table=data["page_table"], cache_seqlens=data["cache_seqlens"],
               cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
               softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
               window_size=(window - 1, 0) if window else (-1, -1),
               scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    return out


def _moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None):
    """Routed experts on the pooler output p [T, 4096]: returns per-route rows y [rows, 4096] (bf16) and rrow. With cit
    (dict: zc = [max tiles | 4] zeroed counters, tok = [2T + rows] ints, topw, out) the fused kernel also writes the
    combined output (combine in the tail) and the caller skips the combine kernel."""
    dev = p.device
    mod = st["mod"]
    maxrows = T * TOP_K + LOCAL_EXPERTS * 256
    maxtiles = T * TOP_K // 32 + 64
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    large = T >= MOE_LARGE_T
    mode = MOE_MODE_LARGE if large else MOE_MODE_SMALL
    if order is None:
        order = MOE_ORDER_LARGE if large else MOE_ORDER_SMALL
    fine = 1 if (FINE_MIN_T and T >= FINE_MIN_T) else 0  # remainder tiles rounded to 32 rows (plan + kernel agree)
    order = order | (fine << 8)
    xt = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    if (MOE_KP_ON or MOE_DQ8_ON) and mode != "fused":  # josemiguel: KP/DQ8 are wired into the fused kernel's path only
        raise RuntimeError("MOE_KP / MOE_DQ8 need the fused MoE kernel")
    if cit is not None and (not GATHER_PLAN or mode != "fused"):
        raise RuntimeError("CIT needs the fused kernel and the gather+plan launch")
    cz = cit["zc"] if cit is not None else st["no_zero"]
    ctok = cit["tok"] if cit is not None else st["no_zero"]
    if GATHER_PLAN:  # the gather kernel also writes the plan (one launch fewer)
        mod.moe_gather_plan(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, cz, ctok)
    else:
        mod.moe_plan(cnt, offsets, tiles, ntiles, rows, order)
        mod.moe_gather(p, st["g_pre_expert_norm"], lid, pos, offsets, cnt, xt, rrow)
    inter = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if mode == "fused":
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)  # work counter + per-tile GEMM1 completion
        mod.moe_fused(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"], st["nsm"] * (2 if SKINNY_TEST else 1), st["smem"],
                      zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"], st["moe_flags"] | (fine << 8), cz, ctok, rrow, lid,
                      cit["topw"] if cit is not None else st["no_zero_f"], st["g_post_expert_norm"],
                      cit["out"] if cit is not None else st["no_zero_b"])
    elif mode == "persist":
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)
        mod.moe_gemm_p(st["w13r"], xt, tiles, ntiles, st["w13_gs"], inter, 64, st["nsm"], True, st["smem"], ctr[0:1])
        mod.moe_gemm_p(st["w2r"], inter, tiles, ntiles, st["w2_gs"], y, 32, st["nsm"], False, st["smem"], ctr[1:2])
    else:
        mod.moe_gemm(st["w13r"], xt, tiles, ntiles, st["w13_gs"], inter, 64, P_GEMM1, True, st["smem"])
        mod.moe_gemm(st["w2r"], inter, tiles, ntiles, st["w2_gs"], y, 32, P_GEMM2, False, st["smem"])
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets)

import re as _re
_m_ast = _re.search(r"#define ATTN_ASTAGES (\d+)", _CUDA_SRC[:2000])
ATTN_SMEM = 1024 + 1024 + 4096 * 3 + (int(_m_ast.group(1)) if _m_ast else 4) * (8192 + 72 * 128)
# own-kernel variants: (consumer warpgroups, exponentials per thread per tile on the FMA pipe)
ATTN_VARIANTS = {0: (2, 0), 1: (2, 16), 8: (3, 0), 9: (3, 16), 16: (2, 0), 24: (3, 0), 43: (3, 0)}
if "ATTN_NWG1" in _CUDA_SRC[:400]:
    ATTN_VARIANTS[99] = (1, 0)  # timing experiment: a lone warpgroup
if "ATTN_V52" in _CUDA_SRC[:400]:
    ATTN_VARIANTS[52] = (2, 0)  # timing experiment: 2 warpgroups, two S buffers (PIPE2)
if "ATTN_V53" in _CUDA_SRC[:400]:
    ATTN_VARIANTS[53] = (2, 0)  # 2 warpgroups, two S sets, one P set, exp turns (PIPE3)  # 43: pipelined, exp turns  # 16, 24: QK(t+1) overlaps P.V(t); 32, 33: softmax(t) overlaps P.V(t-1)
OWN_ATTN_LOCAL = False  # local (sm_80) runs use the FP32 fallback attention unless set


ROUTER_SERIAL_MAX = 0  # T <= this: router GEMM on the main stream before the pooler
COMBINE_NW_SMALL = 8  # Triton combine warps at T <= COMBINE_SMALL_T (occupancy: one wave of programs at 753)
COMBINE_SMALL_T = 4096
QK_PREP_CUDA = True  # (Oct 26 05:48: 16K -15 us, bit-identical but 3 of 3M q8 bytes, checks PASS) CUDA q/k prep (norm + RoPE + e4m3 + cache rows, PDL) instead of the Triton kernel
CIT = False  # combine in the tail of the fused expert kernel (no combine launch); True also needs #define MOE_CIT 1 (dead: TRICKS 5.16)
ATTN_SK = {"slide": 0, "full_long": 0, "full_short": 0, "full_batch": 0}  # stream-K attention grid per class (0: off)
PREP_SPLIT_MAX_T = 1024  # stage the cache-only attention tiles on the side stream during the qkv GEMM (T=753: 6 idle SMs)
PREP_SPLIT = {"slide": False, "full": False}  # Oct 26 04:56: +14 us at 753 sliding (side branch captured first)
PREP_SPLIT_AFTER = True  # capture the side branch after the qkv GEMM node (forked from an event recorded before it)
LT_PIN = {(753, "router"): (33, 4, 2, 3), (16384, "o"): (201, 1, 0, 2), (16384, "unpooler"): (201, 1, 0, 2),
          (16384, "pooler"): (29, 1, 0, 1)}  # signatures (tile id, split-K, reduction, custom option): 753 router =
# nvjet 128x96 1x2 split-K (v89c's judge draw), 16K o/unpooler = 176x128 1x2, 16K pooler = 128x160 2x1 (Oct 26: indices
# 6/6/6/5 on the pod and on the judge alike; v113 pinned the router to #4 = 64x152 4x1 split-K by mistake)  # (T, gemm) -> cuBLASLt heuristic index (None: torch.mm), instead of the prepare-time race (Oct 26 search r28/r29: 16K unpooler 6 +0.15%, pooler 5 +0.17% vs the tuner)
ROUTER_LT = True  # False: the router GEMM always runs as torch.mm (no tuned split-K algorithm)
ATTN_PF_MAX_T = 0  # tokens <= this: the attention kernel prefetches the o-proj weight into L2 (0: off)
ROUTER_SERIAL_MIN = 1 << 30  # T >= this: the same (at 16K the router's first wave delays the pooler anyway)
FINE_MIN_T = 512  # josemiguel (att_top100: keell uses 512)  from this token count the plan rounds remainder tiles to 32 rows (160/192 widths; fused kernel <1>)
SKINNY_TEST = False  # with #define MOE_SKINNY_TEST 1: the fused MoE kernel at 2 CTAs/SM (small tiles only)
COMBINE_PW_EARLY = tl.constexpr(False)  # Triton combine: norm weight loaded before the PDL wait
CUDA_COMBINE = False  # CUDA combine kernel (PDL, COMB_GROUP routes in flight): slower than Triton at 753/3012 (+1..9 us)
TRITON_PDL = False  # qk_prep and combine (Triton) launched with programmatic dependent launch too
GATHER_PLAN = True  # plan folded into the gather kernel (block 0 writes the tile list)
BND_RECOMPUTE = True  # second boundary rebuilds the fp32 stream (alpha1*s + beta1*a*r1) instead of a 32 KB/row round trip
BND_RC_MIN_T = 8192  # ...from this token count (Oct 26 00:05 on v89c: 16K sliding -30 us, 753 +6.6 us, 3012 equal)
BND_CUDA_MIN = 1  # token count from which the CUDA boundary kernel replaces the Triton one (v69: every T, +0.12%)
ATTN_SPLIT_MODE = 1  # 0: fill two waves; 1: minimize waves / splits (wave-quantization aware)
# own attention variant per shape class when it validates (None: time all variants in prepare). 43 (softmax(t) overlaps
# P.V(t-1); the three warpgroups take turns on the exp2 units for the first 40 of their 64 exps) is ~4% faster than 8 on
# long full attention (64K: 6979 vs 7309 us; 4 x 80K: 1485 vs 1552 us) and ~3% slower on sliding windows.
ATTN_FIXED = {"slide": 8, "full_long": 43, "full_short": 43, "full_batch": 43}  # turn-1 full: 418 vs 430 us
_NSM = [132]


def _attn_splits(cfg, data, variant):
    """Key-range splits so that small batches still fill the GPU (each split keeps >= 8 key tiles)."""
    B, L, window = cfg["batch"], cfg["q_len"], cfg["window"]
    qb = 8 * ATTN_VARIANTS[variant][0]
    base = ((L + qb - 1) // qb) * 2 * B
    nsm = _NSM[0]
    if base >= 2 * nsm:
        return 1
    keys = (window + qb) if window else data["page_table"].shape[1] * cfg["page_size"]
    nmax = max(1, min(16, (keys // 128) // 8))
    if ATTN_SPLIT_MODE == 1:
        best = None
        for ns in range(1, nmax + 1):
            cost = -(-base * ns // nsm) / ns + (0.02 if ns > 1 else 0.0)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, ns)
        return best[1]
    ns = min((2 * nsm + base - 1) // base, nmax)
    return max(1, min(ns, 16))


def _synthetic_attn_case(B, L, ctx, window, page, seed):
    dev = "cuda"
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    S = ctx + L
    npg = (S + page - 1) // page
    T = B * L
    q8 = (torch.randn((T, HQ, HD), device=dev, generator=g) * 0.7).to(FP8)
    qkv = torch.randn((T, QKV_SIZE), device=dev, generator=g).to(torch.bfloat16)
    kc = (torch.randn((B * npg, page, HKV, HD), device=dev, generator=g) * 0.8 + 0.3).to(FP8)  # [pages, page_size, 2, 64]
    vc = torch.randn((B * npg, page, HKV, HD), device=dev, generator=g).to(FP8)
    pt = torch.randperm(B * npg, device=dev, generator=g).to(torch.int32).view(B, npg)
    data = {"k_cache": kc, "v_cache": vc, "page_table": pt, "seq_lens": torch.full((B,), ctx, dtype=torch.int32, device=dev),
            "cache_seqlens": torch.full((B,), S, dtype=torch.int32, device=dev),
            "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev), "scheduler_metadata": None,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev)}
    cfg = {"batch": B, "q_len": L, "window": window, "page_size": page, "sm_scale": 0.125, "qk_scale_factor": 5.4730064863875,
           "kv_scale": 1.0, "tokens": T}
    return data, cfg, q8, qkv


def _attn_ref(data, cfg, q8, qkv):
    T = cfg["tokens"]
    att = _attention(data, q8, cfg)
    og = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=q8.device)
    _norm_gate_kernel[(T,)](att, qkv, og, num_warps=4)
    return og


def _validate_attn(st, variants):
    """Check own-kernel variants against the reference attention path on small synthetic cases; returns the
    variants that agree."""
    worst = {v: 0.0 for v in variants}
    for i, (B, L, ctx, window, page) in enumerate(((2, 300, 1000, 0, 1), (1, 400, 3000, 256, 1), (2, 100, 200, 0, 64))):
        data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, window, page, 7 + i)
        ref = _attn_ref(data, cfg, q8, qkv).float()
        for v in variants:
            for ns in (1, 2, 3):
                o = _attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=v).float()
                err = float((o - ref).norm() / ref.norm())
                worst[v] = max(worst[v], err if err == err else 1e9)
    ok = [v for v in variants if worst[v] < 0.03]
    print("ATTN own kernel validation (worst rel err):", {v: round(e, 4) for v, e in worst.items()}, "->", ok, flush=True)
    return ok


def _attn_class(cfg):
    if cfg["window"]:
        return "slide"
    if cfg["tokens"] > 4096:
        return "full_long"
    return "full_batch" if cfg["batch"] > 1 else "full_short"


def _attn_variant(st, cfg):
    ch = st.get("attn_choice")
    if not ch:
        return None
    if cfg["window"]:
        return ch["slide"]
    if cfg["tokens"] > 4096:
        return ch["full_long"]
    return ch["full_batch"] if cfg["batch"] > 1 else ch["full_short"]


def _attn_stage_buffers(data, cfg, dev):
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    smax = (window - 1 + L) if window else data["page_table"].shape[1] * page
    ntk = (smax + 127) // 128
    kt = torch.empty((B, 2, ntk, 128 * 64), dtype=torch.uint8, device=dev)
    vt = torch.empty((B, 2, ntk, 72 * 128), dtype=torch.uint8, device=dev)
    return ntk, kt, vt


def _attn_prep_old(st, data, cfg, ev=None):
    """Stage the tiles made only of keys already in the cache on the side stream (it needs nothing from this call's
    qk_prep, so it overlaps the qkv GEMM's idle SMs); _attn_custom stages the rest after joining it. With `ev` (an
    event recorded before the qkv GEMM was enqueued) the side branch is captured after the GEMM node."""
    main, side = torch.cuda.current_stream(), _SIDE_STREAM[0]
    pre = _attn_stage_buffers(data, cfg, data["attn_input"].device)
    if ev is not None:
        side.wait_event(ev)
    else:
        side.wait_stream(main)
    with torch.cuda.stream(side):
        st["mod"].attn_prep(data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
                            data["seq_lens"], cfg["page_size"], cfg["q_len"], cfg["window"], pre[0], pre[1], pre[2], 1)
    return pre


def _attn_custom(st, data, q8, qkv, cfg, nsplit=1, variant=0, pre=None):
    """FP8 attention (own kernel) with the output norm * sigmoid(gate) fused: returns og [T, 1024] bf16."""
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q8.device
    if pre is not None:  # part 1 was issued on the side stream by _attn_prep_old: join it, then stage the rest
        ntk, kt, vt = pre
        torch.cuda.current_stream().wait_stream(_SIDE_STREAM[0])
    else:
        ntk, kt, vt = _attn_stage_buffers(data, cfg, dev)
    st["mod"].attn_prep(data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
                        data["seq_lens"], page, L, window, ntk, kt, vt, 2 if pre is not None else 0)
    out = torch.empty((B * L, Q_SIZE), dtype=torch.bfloat16, device=dev)
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * 1.4426950408889634
    if nsplit < 0:  # stream-K over -nsplit CTAs: int header (W, pair prefix, first pairs) + npairs + G partial slots
        G, nqb = -nsplit, (L + 23) // 24
        hdr = (2 + B * nqb * 2 + 1 + G + 63) // 64 * 64
        ws = torch.empty((hdr + (B * nqb * 2 + G) * 24 * 8 * 66,), dtype=torch.float32, device=dev)
    else:
        ws = torch.empty((nsplit, B * L, HQ, 66), dtype=torch.float32, device=dev) if nsplit > 1 else out
    pf = st["o"] if B * L <= ATTN_PF_MAX_T else st["no_pf"]  # o-proj weight into L2 during the attention
    st["mod"].attn_fwd(q8.view(torch.uint8), kt, vt, data["seq_lens"], qkv, out, L, window, ntk, c, cfg["kv_scale"],
                       st["attn_smem"], nsplit, ws, variant, pf)
    return out

# ============================== vjeux v116s (Apache 2.0) end ================================


# ---------------------------------------------------------------------------------------------- ZhimaoL fmha7
# + ZhimaoL/sglang okc/cand12pre python/sglang/kernels/ops/muse_spark_v12/okc_patch/_cuda_src_fmha.py (Apache-2.0),
# CUDA verbatim; host launcher zh_fmha_ng added here (fused o_norm * sigmoid(gate) epilogue / combine_ng).
ZH_FMHA = {"slide": True, "full_long": True, "full_short": True, "full_batch": True}
ZH_EXACT = False  # False = his shipped build: piecewise-linear exp2 on part of the tiles; True = all-MUFU ex2.approx.f16x2 (josemiguel)
ZH_QK32 = False  # josemiguel: fp32 QK accumulator (the shipped kernel accumulates QK in f16)
ZH_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

#ifndef PG_NOWIN
#define PG_NOWIN 0
#endif
#ifndef PG_DBG
#define PG_DBG 0
#endif
#ifndef ZH_QK32
#define ZH_QK32 0
#endif

namespace pgfa {

constexpr int TRK = 48;
__device__ unsigned long long* g_trace = nullptr;

DINL unsigned long long clk() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void bulk_g2s_u(unsigned sd, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void mbar_wait_sleep(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase), "r"(0x989680) : "memory");
}

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

DINL unsigned long long make_desc(unsigned saddr, unsigned lbo, unsigned sbo) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | ((unsigned long long)((lbo >> 4) & 0x3FFF) << 16)
         | ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32);
}
DINL unsigned long long desc_lo(unsigned lo) { return (unsigned long long)lo | (8ull << 32); }
DINL unsigned long long desc_lo_s(unsigned lo) { return (unsigned long long)lo | (64ull << 32); }   // [lcp ngm] SBO 1024 B

template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

template <int ACC>
DINL void wgmma_qk_ss(unsigned* d, unsigned long long da, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(da), "l"(db), "n"(ACC));
}

DINL void wgmma_pv(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}

template <int ACC>
DINL void wgmma_l(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(ACC));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned ex2_f16x2(unsigned x) {
    unsigned r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
DINL unsigned short cvt_e4m3x2(unsigned h2) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
    return r;
}
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int SB = 16384;
constexpr int SBS = 17408;   // [lcp ngm] smem slot: K | V^T image + 1 KB ones group
// slot s (s < 8) offsets without a multiply: 17408 s = 16384 s | 1024 s, 1088 s = 1024 s | 64 s (no carries)
#define LCP_SS(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define LCP_SL(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)

DINL void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
DINL void reg_alloc_160() { asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <long long OPT> struct Cfg {
    static constexpr bool HOIST = (OPT & 2) != 0;
    static constexpr int EMU = (OPT & 4) ? 1 : 0;
    static constexpr bool DBP = (OPT & 8) != 0;
    static constexpr int RELU = (OPT & 16) ? 1 : 0;
    static constexpr int F16C = (OPT & 32) ? 1 : 0;
    static constexpr int MUC = (OPT >> 8) & 7;
    static constexpr int MU = MUC == 1 ? 3 : MUC == 2 ? 2 : MUC == 3 ? 5 : MUC == 4 ? 1 : MUC == 5 ? 0 :
                              MUC == 6 ? 6 : MUC == 7 ? 8 : 4;
    static constexpr bool PP = (OPT & 2048) == 0;
    static constexpr bool PEEL = (OPT & 4096) != 0;
    static constexpr bool PIN = (OPT & 8192) != 0;
    static constexpr int ABL = (OPT >> 16) & 31;
    static constexpr bool TRACE = ((OPT >> 21) & 1) != 0;
    static constexpr bool PIPE = ((OPT >> 22) & 1) != 0;
    static constexpr bool QSM = ((OPT >> 23) & 1) != 0;
    static constexpr bool DUI = ((OPT >> 24) & 1) != 0;   // dual: second phase = first PWL's bits + 512 per half
    static constexpr bool SPEC = ((OPT >> 25) & 1) != 0;
    static constexpr bool IMADX = ((OPT >> 26) & 1) != 0;
    static constexpr bool PREF = ((OPT >> 27) & 1) != 0;
    static constexpr int NC = ((OPT >> 28) & 1) ? 4 : 3;   // consumer warpgroups (8 tokens x 8 heads each)
    // NC 4: producer warpgroup at 24 registers, consumers at 112 (launch 96: 128*24 + 512*112 <= 640*96 + 128*72);
    // a lone producer warp caps the block at 96 registers, and bulk copies issued by a consumer thread stall
    // that warpgroup ~1000 clk per block
    static constexpr bool INL = false;
    static constexpr bool PW = false;
    static constexpr int THREADS = 128 * (NC + 1);
    // dual-phase emulated exp: registers per 8 (bits 29-30: 0, 2, 3, 4; bit 15 adds 4) computed as
    // PWL(y) + 2^-0.5 PWL(y + 0.5)
    // (the two Schraudolph PWL errors are half a period apart: ratio spread 0.947..1.037 -> 0.975..1.021);
    // with DU > 0 every exp path produces 2^(x + 8) (P <= 2^8.75 < 448) so the classes share one scale
    static constexpr int DUC = (OPT >> 29) & 3;
    static constexpr int DU = (DUC == 1 ? 2 : DUC == 2 ? 3 : DUC == 3 ? 4 : 0) + ((OPT & 32768) ? 4 : 0);
    static constexpr bool DUD = (OPT & 16384) != 0;   // dither: second phase at y + 0.5 + 1/64 (own relu)
    static constexpr float EOFF = DU > 0 ? 8.0f : 7.0f;
    // bit 32: MUFU path shifted by MB = log2(1.0113 / 0.9992) to match the PWL's mean ratio after e4m3
    // bit 33: nmr derived from the rounded nmc (nmr = nmc + 14 - (EOFF - 7)) so both classes share one rounding
    static constexpr float MB = ((OPT >> 32) & 1) ? 0.01737f : 0.0f;
    static constexpr bool NMX = ((OPT >> 33) & 1) != 0;
    static constexpr unsigned PWLC = DU > 0 ? 0xF7B5F7C5u + 0x04000400u : 0xF7B5F7C5u;
};

struct Prod { int nxt; int NT; const char* src; };

// non-blocking mbarrier phase test (1 if the phase with this parity has completed)
DINL unsigned mbar_test(unsigned bar, unsigned phase) {
    unsigned r;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(r) : "r"(bar), "r"(phase) : "memory");
    return r;
}

// fmha4's softmax_a (mask, lazy max, hybrid exp in place)
template <int WIN, long long OPT>
DINL int softmax7(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2], __half2 (&nmr)[2],
                  __half2 (&thr)[2], float qk2f, __half2 qk2h2,
                  int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0, unsigned k32 = 32u) {
    using C = Cfg<OPT>;
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    al[0] = 1.0f; al[1] = 1.0f;
    int resc = 0;
    if (!(C::ABL & 2)) {
        __half2 t0v[8], t1v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
            t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
        }
#pragma unroll
        for (int st = 4; st > 0; st >>= 1)
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < st) {
                t0v[j] = __hmax2(t0v[j], t0v[j + st]);
                t1v[j] = __hmax2(t1v[j], t1v[j + st]);
            }
        bool ok;
        if (C::F16C) {
            ok = __hble2(t0v[0], thr[0]) & __hble2(t1v[0], thr[1]);
        } else {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
        }
        resc = !__all_sync(0xFFFFFFFFu, ok);
        if (resc) {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            float r0 = f0, r1 = f1;
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
            const float mn0 = fmaxf(m[0], r0 * qk2f);
            const float mn1 = fmaxf(m[1], r1 * qk2f);
            al[0] = exp2f(m[0] - mn0);
            al[1] = exp2f(m[1] - mn1);
            m[0] = mn0; m[1] = mn1;
            nmc[0] = __float2half2_rn(C::EOFF + C::MB - mn0);
            nmc[1] = __float2half2_rn(C::EOFF + C::MB - mn1);
            if (C::RELU) {
                if (C::NMX) {
                    const __half2 d = __float2half2_rn(21.0f - C::EOFF - C::MB);
                    nmr[0] = __hadd2(nmc[0], d);
                    nmr[1] = __hadd2(nmc[1], d);
                } else {
                    nmr[0] = __float2half2_rn(21.0f - mn0);
                    nmr[1] = __float2half2_rn(21.0f - mn1);
                }
            }
            if (C::F16C) {
                thr[0] = __float2half2_rn((mn0 + 0.75f) / qk2f);
                thr[1] = __float2half2_rn((mn1 + 0.75f) / qk2f);
            }
        }
    }
    if (!(C::ABL & 1)) {
        const __half2 hsc   = __float2half2_rn(1024.0f);
        const __half2 hmag  = __float2half2_rn(50176.0f);
        const __half2 hclmp = __float2half2_rn(35840.0f);
        const __half2 hclmp2 = __float2half2_rn(36352.0f);
        const __half2 hcd = __float2half2_rn(C::DUD ? 0.6994198f : 0.70710678f);   // 2^-(0.5 + 1/64) / 2^-0.5
        const __half2 hdd = __float2half2_rn(0.515625f);
        constexpr int MU = C::MU;
        constexpr int DU = C::DU;
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int rk = (((j >> 1) & 7) * 2 + (j & 1)) % 16;
            const bool mufu = (MU == 4 && DU == 0) ? ((j & 2) == 0) : (rk < 2 * MU);
            const bool dual = DU > 0 && !mufu && rk < 2 * (MU + DU);
            if (mufu) {
                s[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
            } else if (dual) {
                const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
                const unsigned e1 = h2u32(__hfma2(yp, hsc, hclmp)) * 32u + 0xF7B5F7C5u;
                unsigned e2;
                if (C::DUI && !C::DUD) {
                    e2 = e1 + 0x02000200u;
                } else if (C::DUD) {
                    const __half2 yp2 = __hadd2(yp, hdd);
                    e2 = h2u32(__hfma2(yp2, hsc, hclmp)) * (C::IMADX ? k32 : 32u) + 0xF7B5F7C5u;
                } else {
                    e2 = h2u32(__hfma2(yp, hsc, hclmp2)) * (C::IMADX ? k32 : 32u) + 0xF7B5F7C5u;
                }
                s[j] = h2u32(__hfma2(u32h2(e2), hcd, u32h2(e1)));
            } else if (C::RELU) {
                const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
                if (C::IMADX) s[j] = h2u32(__hfma2(yp, hsc, hclmp)) * k32 + C::PWLC;
                else s[j] = h2u32(__hfma2(yp, hsc, hclmp)) * 32u + C::PWLC;
            } else {
                __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
                __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
                if (C::EMU) s[j] = h2u32(xb) * 32u - 0x084A083Bu;
                else s[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
            }
        }
    }
    return resc;
}

// hybrid exp of 32 registers (softmax7's exp loop, out of place)
template <long long OPT>
DINL void exp_regs(const unsigned (&s)[32], unsigned (&e)[32], const __half2 (&nmc)[2], const __half2 (&nmr)[2],
                   __half2 qk2h2) {
    using C = Cfg<OPT>;
    const __half2 hsc   = __float2half2_rn(1024.0f);
    const __half2 hmag  = __float2half2_rn(50176.0f);
    const __half2 hclmp = __float2half2_rn(35840.0f);
    constexpr int MU = C::MU;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        const bool mufu = (MU == 4) ? ((j & 2) == 0) : ((((j >> 1) & 7) * 2 + (j & 1)) % 16 < 2 * MU);
        if (mufu) {
            e[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
        } else if (C::RELU) {
            const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
            e[j] = h2u32(__hfma2(yp, hsc, hclmp)) * 32u - 0x084A083Bu;
        } else {
            __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
            __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
            if (C::EMU) e[j] = h2u32(xb) * 32u - 0x084A083Bu;
            else e[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
        }
    }
}

// SPEC: the exp runs with the running max before the lazy-max vote (off the max tree's dependency chain) into e;
// a failed vote (some score above m + 0.75) recomputes it from s with the new max
template <int WIN, long long OPT>
DINL int softmax_spec(unsigned (&s)[32], unsigned (&e)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2],
                      __half2 (&nmr)[2], __half2 (&thr)[2], float qk2f, __half2 qk2h2,
                      int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    using C = Cfg<OPT>;
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    exp_regs<OPT>(s, e, nmc, nmr, qk2h2);
    al[0] = 1.0f; al[1] = 1.0f;
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    bool ok;
    if (C::F16C) {
        ok = __hble2(t0v[0], thr[0]) & __hble2(t1v[0], thr[1]);
    } else {
        const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
        const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
        ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    }
    const int resc = !__all_sync(0xFFFFFFFFu, ok);
    if (resc) {
        const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
        const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = fmaxf(m[0], r0 * qk2f);
        const float mn1 = fmaxf(m[1], r1 * qk2f);
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        nmc[0] = __float2half2_rn(7.0f - mn0);
        nmc[1] = __float2half2_rn(7.0f - mn1);
        if (C::RELU) {
            nmr[0] = __float2half2_rn(21.0f - mn0);
            nmr[1] = __float2half2_rn(21.0f - mn1);
        }
        if (C::F16C) {
            thr[0] = __float2half2_rn((mn0 + 0.75f) / qk2f);
            thr[1] = __float2half2_rn((mn1 + 0.75f) / qk2f);
        }
        exp_regs<OPT>(s, e, nmc, nmr, qk2h2);
    }
    return resc;
}

template <long long OPT>
DINL void softmax_cvt(const unsigned (&s)[32], unsigned (&pk)[16]) {
    if (Cfg<OPT>::ABL & 8) {
#pragma unroll
        for (int i = 0; i < 16; i++) pk[i] = s[2 * i] ^ s[2 * i + 1];
        return;
    }
#pragma unroll
    for (int js = 0; js < 4; js++) {
        pk[4 * js]     = (unsigned)cvt_e4m3x2(s[8 * js])     | ((unsigned)cvt_e4m3x2(s[8 * js + 2]) << 16);
        pk[4 * js + 1] = (unsigned)cvt_e4m3x2(s[8 * js + 1]) | ((unsigned)cvt_e4m3x2(s[8 * js + 3]) << 16);
        pk[4 * js + 2] = (unsigned)cvt_e4m3x2(s[8 * js + 4]) | ((unsigned)cvt_e4m3x2(s[8 * js + 6]) << 16);
        pk[4 * js + 3] = (unsigned)cvt_e4m3x2(s[8 * js + 5]) | ((unsigned)cvt_e4m3x2(s[8 * js + 7]) << 16);
    }
}

DINL void rescale_acc(float (&acc)[32], const float (&al)[2]) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}

DINL void issue_qk(unsigned (&s)[32], unsigned* qf, unsigned st) {
    const unsigned long long dK0 = make_desc(st, 2048, 128);
    const unsigned long long dK1 = make_desc(st + 4096, 2048, 128);
    wgmma_fence();
    wgmma_qk<0>(s, qf, dK0);
    wgmma_qk<1>(s, qf + 4, dK1);
    wgmma_commit();
}

template <long long OPT>
DINL void issue_pvl(float (&acc)[32], float (&lblk)[4], unsigned (&pk)[16], unsigned st, unsigned long long dones) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, make_desc(st + 8192 + js * 256, 128, 1024));
        if (!(Cfg<OPT>::ABL & 4)) {
            if (js == 0) wgmma_l<0>(lblk, pk, dones);
            else wgmma_l<1>(lblk, pk + 4 * js, dones);
        }
    }
    wgmma_commit();
}

DINL void issue_qk_h(unsigned (&s)[32], unsigned* qf, unsigned dlo) {
    wgmma_fence();
    wgmma_qk<0>(s, qf, desc_lo(dlo));
    wgmma_qk<1>(s, qf + 4, desc_lo(dlo + 256));
    wgmma_commit();
}

template <long long OPT>
DINL void issue_pvl_h(float (&acc)[32], float (&lblk)[4], unsigned (&pk)[16], unsigned dlo,
                      unsigned long long dones) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
        if (!(Cfg<OPT>::ABL & 4)) {
            if (js == 0) wgmma_l<0>(lblk, pk, dones);
            else wgmma_l<1>(lblk, pk + 4 * js, dones);
        }
    }
    wgmma_commit();
}

DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
        "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
          "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
          "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
          "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}
template <long long OPT>
DINL void issue_pvl72_h(float (&acc)[36], unsigned (&pk)[16], unsigned dlo) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
    wgmma_commit();
}
DINL void rescale_acc72(float (&acc)[36], const float (&al)[2]) {   // the 32 PV entries only
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j] *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}
// [lcp n72] l lives in fp32 registers, never in the wgmma accumulator: the FP8 wgmma accumulator drops the low bits
// of small addends against a grown accumulator (lcp1f: l rel error 0.17 / 0.70 on flat B). The l columns acc[32..35]
// hold ONE block's row sums (zeroed after each fold) = the bank's lblk, folded with the bank's own arithmetic.
template <long long OPT>
DINL void fold_l72(float (&acc)[36], float (&l)[2], const float (&al)[2], int resc) {
    if (OPT & 64) {
        if (resc) {
            rescale_acc72(acc, al);
            l[0] = (l[0] + acc[32]) * al[0];
            l[1] = (l[1] + acc[34]) * al[1];
        } else {
            l[0] += acc[32];
            l[1] += acc[34];
        }
    } else {
        if (resc) rescale_acc72(acc, al);
        l[0] = (l[0] + acc[32]) * al[0];
        l[1] = (l[1] + acc[34]) * al[1];
    }
    // restart the l columns IN PLACE (x * an opaque +0): a plain "= 0.f" (or x -= x) makes ptxas serialize every
    // wgmma (C7511, insufficient register resources); l columns are finite and >= 0, so x * +0 = +0 exactly
    float z0;
    asm("mov.b32 %0, 0;" : "=f"(z0));
    acc[32] *= z0; acc[33] *= z0; acc[34] *= z0; acc[35] *= z0;
}
DINL void issue_qk_s(unsigned (&s)[32], unsigned dqa, unsigned dlo) {
    wgmma_fence();
    wgmma_qk_ss<0>(s, desc_lo(dqa), desc_lo(dlo));
    wgmma_qk_ss<1>(s, desc_lo(dqa + 128), desc_lo(dlo + 256));
    wgmma_commit();
}

template <long long OPT>
DINL void issue_qk_x(unsigned (&s)[32], unsigned (&qf)[8], unsigned dqa, unsigned dlo) {
    if (Cfg<OPT>::QSM) issue_qk_s(s, dqa, dlo);
    else issue_qk_h(s, qf, dlo);
}

// PIPE form of issue_pvl_h: the row sums accumulate across blocks in lacc (rescaled with acc)
template <long long OPT>
DINL void issue_pvl_acc(float (&acc)[32], float (&lacc)[4], unsigned (&pk)[16], unsigned dlo,
                        unsigned long long dones) {
    fence_fbank(acc);
    fence_fbank(lacc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
        if (!(Cfg<OPT>::ABL & 4) && !(PG_DBG & 16)) wgmma_l<1>(lacc, pk + 4 * js, dones);
    }
    wgmma_commit();
}


#if ZH_QK32
// josemiguel (att_top100): QK with an fp32 accumulator (m64n128k32.f32.e4m3.e4m3, 64 f32 per thread), packed to the
// same f16x2 registers the softmax reads (element pairs 2r, 2r+1 = one f16x2, the .f16 accumulator's layout). The
// shipped kernel accumulates QK in f16 (two k32 steps), which our rules do not allow.
template <int ACC>
DINL void wgmma_qk32(float* d, const unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(ACC));
}
template <int ACC>
DINL void wgmma_qk32_ss(float* d, unsigned long long da, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "n"(ACC));
}
DINL void issue_qk_h32(float (&sf)[64], unsigned* qf, unsigned dlo) {
    wgmma_fence();
    wgmma_qk32<0>(sf, qf, desc_lo(dlo));
    wgmma_qk32<1>(sf, qf + 4, desc_lo(dlo + 256));
    wgmma_commit();
}
DINL void issue_qk_s32(float (&sf)[64], unsigned dqa, unsigned dlo) {
    wgmma_fence();
    wgmma_qk32_ss<0>(sf, desc_lo(dqa), desc_lo(dlo));
    wgmma_qk32_ss<1>(sf, desc_lo(dqa + 128), desc_lo(dlo + 256));
    wgmma_commit();
}
template <long long OPT>
DINL void issue_qk_x32(float (&sf)[64], unsigned (&qf)[8], unsigned dqa, unsigned dlo) {
    if (Cfg<OPT>::QSM) issue_qk_s32(sf, dqa, dlo);
    else issue_qk_h32(sf, qf, dlo);
}
DINL void cvt_s32(float (&sf)[64], unsigned (&s)[32]) {
    fence_fbank(sf);
#pragma unroll
    for (int r = 0; r < 32; r++) s[r] = h2u32(__floats2half2_rn(sf[2 * r], sf[2 * r + 1]));
}
#endif

#define STAMP(i) do { if (C::TRACE && tr != nullptr && kt < TRK) tr[kt * 8 + (i)] = clk(); } while (0)

// PIPE block kt >= 1 (nothing in flight on entry): sx holds S(kt) (QK issued and retired one block earlier), py
// holds P(kt-1); sy and px are free. Issues QK(kt+1) -> sy (unless LAST) and PV(kt-1) from py, runs the softmax of
// S(kt) into px under them, then retires both at the end of the block: no wgmma is in flight across a loop back
// edge (ptxas serializes every wgmma (C7514/C7515) when one is and its registers are touched later in the loop).
template <int NST, int WIN, long long OPT, bool LAST>
DINL void blockP(int kt, unsigned (&sx)[32], unsigned (&sy)[32], unsigned (&px)[16], unsigned (&py)[16],
                 float (&acc)[32], float (&lacc)[4], float (&m)[2], float (&al)[2], __half2 (&nmc)[2],
                 __half2 (&nmr)[2], __half2 (&thr)[2], unsigned (&qf)[8], unsigned dqa, unsigned mb, int cw,
                 unsigned dqk, unsigned dpv, unsigned long long dones, int kb0, int dgt, int lim, int t, int win,
                 float qk2f, __half2 qk2h2, unsigned long long* tr) {
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr bool PP = C::PP;
    const unsigned sl1 = (unsigned)(kt + 1) & (NST - 1);
    const unsigned slp = (unsigned)(kt - 1) & (NST - 1);
    STAMP(0);
    if (!LAST) mbar_wait(mb + sl1 * 8, ((unsigned)(kt + 1) / NST) & 1);
    STAMP(1);
    if (PP) named_bar_sync(1 + cw, 256);
    STAMP(2);
    if (!LAST) issue_qk_x<OPT>(sy, qf, dqa, dqk + LCP_SL(sl1));
    issue_pvl_acc<OPT>(acc, lacc, py, dpv + LCP_SL(slp), dones);
    if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
    STAMP(3);
    const int j0 = (kb0 + kt) << 7;
    const int resc = softmax7<WIN, OPT>(sx, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                        WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    STAMP(4);
    if (resc) {
        wgmma_wait<0>();
        fence_fbank(acc);
        fence_fbank(lacc);
        rescale_acc(acc, al);
#pragma unroll
        for (int i = 0; i < 4; i++) lacc[i] *= al[i >> 1];
    }
    STAMP(5);
    softmax_cvt<OPT>(sx, px);
    STAMP(6);
    wgmma_wait<0>();
    fence_ubank(sy);
    fence_ubank(px);
    fence_ubank(py);
    fence_fbank(acc);
    fence_fbank(lacc);
    mbar_arrive(mb + NST * 8 + slp * 8);
    STAMP(7);
}

// one key block kt >= 1 of a consumer warpgroup: QK(kt) + PV(kt-1) (P from pkc); P(kt) into pkn
template <int NST, int WIN, long long OPT, int MASK = 1>
DINL void block7(int kt, unsigned (&pkc)[16], unsigned (&pkn)[16], float (&acc)[36], float (&l)[2], float (&m)[2],
                 float (&al)[2], __half2 (&nmc)[2], __half2 (&nmr)[2], __half2 (&thr)[2], unsigned (&qf)[8],
                 unsigned mb, int cw, unsigned sbase,
                 unsigned dqk, unsigned dpv, unsigned long long dones, int kb0, int dgt, int lim, int t, int win,
                 float qk2f, __half2 qk2h2, unsigned long long* tr, unsigned k32, unsigned& rdy, Prod& pd,
                 bool pthr, unsigned dqa) {
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr bool HOIST = C::HOIST;
    constexpr bool PP = C::PP;
    unsigned s[32];
#if ZH_QK32
    static_assert(Cfg<OPT>::HOIST, "ZH_QK32 needs the HOIST descriptor path");
    float sf[64];
#endif
    float lblk[4];
    const unsigned sl = HOIST ? ((unsigned)kt & (NST - 1)) : (unsigned)(kt % NST);
    const unsigned slp = HOIST ? ((unsigned)(kt - 1) & (NST - 1)) : (unsigned)((kt - 1) % NST);
    STAMP(0);
    if (!C::PREF || !rdy) mbar_wait(mb + sl * 8, HOIST ? (((unsigned)kt / NST) & 1) : ((kt / NST) & 1));
    STAMP(1);
    if (PP) named_bar_sync(1 + cw, 256);
    STAMP(2);
    if (C::ABL & 16) {
#pragma unroll
        for (int j = 0; j < 32; j++) s[j] = qf[j & 7] + (unsigned)kt * 0x00010001u;
        fence_ubank(pkc);
#pragma unroll
    } else if (HOIST) {
#if ZH_QK32
        issue_qk_x32<OPT>(sf, qf, dqa, dqk + LCP_SL(sl));
#else
        issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl));
#endif
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    } else {
        issue_qk(s, qf, sbase + LCP_SS(sl));
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    }
    if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
    // the next stage's full barrier, tested now so the test latency hides under the QK wait
    if (C::PREF) rdy = mbar_test(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8, ((unsigned)(kt + 1) / NST) & 1);
    STAMP(3);
    wgmma_wait<1>();
#if ZH_QK32
    cvt_s32(sf, s);
#endif
    fence_ubank(s);
    STAMP(4);
    const int j0 = (kb0 + kt) << 7;
    unsigned e[32];
    int resc;
    if (C::SPEC)
        resc = softmax_spec<WIN && MASK, OPT>(s, e, m, al, nmc, nmr, thr, qk2f, qk2h2,
                                             MASK ? (j0 + 127 > dgt) : 0, j0, lim, t,
                                             (WIN && MASK) ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    else
        resc = softmax7<WIN && MASK, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2,
                                         MASK ? (j0 + 127 > dgt) : 0, j0, lim, t,
                                         (WIN && MASK) ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1), k32);
    STAMP(5);
    if (C::DBP) softmax_cvt<OPT>(s, pkn);
    wgmma_wait<0>();
    fence_fbank(acc);
    fence_ubank(pkc);
    mbar_arrive(mb + NST * 8 + slp * 8);
    if (C::INL && pthr) {
        while (pd.nxt < pd.NT && pd.nxt < kt + NST) {
            const unsigned ps = (unsigned)pd.nxt & (NST - 1), pr = (unsigned)pd.nxt / NST;
            if (!mbar_test(mb + NST * 8 + ps * 8, (pr - 1) & 1)) break;
            mbar_expect_tx(mb + ps * 8, SB);
            bulk_g2s_u(sbase + LCP_SS(ps), pd.src + (size_t)pd.nxt * SB, SB, mb + ps * 8);
            pd.nxt++;
        }
    }
    STAMP(6);
    fold_l72<OPT>(acc, l, al, resc);   // [lcp n72] the bank's l arithmetic on this block's l columns
    if (!C::DBP) {
        if (C::SPEC) softmax_cvt<OPT>(e, pkn);
        else softmax_cvt<OPT>(s, pkn);
    }
    fence_ubank(pkn);
    STAMP(7);
}

template <int NST, int SPLIT, int WIN, long long OPT>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps)
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool HOIST = C::HOIST;
    const int tid = threadIdx.x;
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int qs = (gridDim.x - 1 - blockIdx.x) * QB;
    const int len = lens[b];
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
    }
    const int NT = kb1 - kb0;
    const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    if (tid >= 64 && tid < 128)
        reinterpret_cast<unsigned*>(smem + NST * SBS + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
    for (int i = tid; i < NST * 256; i += blockDim.x)   // [lcp ngm] each slot's 1 KB ones group (N72's 9th N group)
        reinterpret_cast<unsigned*>(smem + (i >> 8) * SBS + 16384)[i & 255] = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const int wg = tid >> 7;
    Prod pd{0, NT, src};
    if (C::INL) {
        if (tid == 0) {
            for (; pd.nxt < min(NT, NST); pd.nxt++) {
                mbar_expect_tx(mb + pd.nxt * 8, SB);
                bulk_g2s(smem + LCP_SS(pd.nxt), src + (size_t)pd.nxt * SB, SB, mb + pd.nxt * 8);
            }
        }
    } else if (C::PW ? (tid >= 128 * NC) : (wg == 0)) {
        if (!C::PW) reg_dealloc_24();
        if (tid == (C::PW ? 128 * NC : 0)) {
            for (int kt = 0; kt < NT; kt++) {
                const int ps = kt % NST, pr = kt / NST;
                if (pr > 0) {
                    if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                }
                mbar_expect_tx(mb + ps * 8, SB);
                bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
            }
        }
        return;
    }
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else if (!C::INL && !C::PW) reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, (C::INL || C::PW) ? wg : wg - 1, 0);   // [lcp u] warp-uniform -> UR
    const bool pthr = C::INL && tid == 0;
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);   // [lcp u]
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    unsigned long long* tr = nullptr;
    if (C::TRACE && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (tid & 127) == 0)
        tr = g_trace + cw * TRK * 8;

    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];

    unsigned qf[8];
    const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }

    float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
    __half2 nmc[2] = {__float2half2_rn(C::EOFF + C::MB - M_INIT), __float2half2_rn(C::EOFF + C::MB - M_INIT)};
    __half2 nmr[2] = {__float2half2_rn(21.0f - M_INIT), __float2half2_rn(21.0f - M_INIT)};
    __half2 thr[2] = {__float2half2_rn((M_INIT + 0.75f) / qk2f), __float2half2_rn((M_INIT + 0.75f) / qk2f)};
    constexpr bool PP = C::PP;
    float acc[36];
#pragma unroll
    for (int i = 0; i < 36; i++) acc[i] = 0.f;
    unsigned pk[16], pk2[16];
    unsigned long long dones = make_desc(sbase + NST * SBS + 256, 128, 128);
    unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // [lcp ngm] LBO 128 B
    if (C::PIN) {
        dqk = __shfl_sync(0xFFFFFFFFu, dqk, 0);
        dpv = __shfl_sync(0xFFFFFFFFu, dpv, 0);
        dones = desc_lo(__shfl_sync(0xFFFFFFFFu, (unsigned)dones, 0));
    }
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
    if (C::QSM) {
#pragma unroll
        for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
            for (int rr = 0; rr < 2; rr++)
#pragma unroll
                for (int hk = 0; hk < 2; hk++) {
                    const unsigned a = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar_sync(8 + cw, 128);
    }
    const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // [lcp u] lens[b] is a load
    const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
    const unsigned k32 = 32u + (unsigned)(__float_as_uint(qk2f) == 0x7FC00001u);
    unsigned rdy = 0;
#define BLOCK7(KT, PKC, PKN) block7<NST, WIN, OPT, 1>(KT, PKC, PKN, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, \
                                                     dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr, k32, rdy, \
                                                     pd, pthr, dqa)
#define BLOCK7U(KT, PKC, PKN) block7<NST, WIN, OPT, 0>(KT, PKC, PKN, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, \
                                                     dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr, k32, rdy, \
                                                     pd, pthr, dqa)

    if constexpr (C::PIPE) { if (NT > 0) {
        unsigned sA[32], sB[32], pB[16];
        float lacc[4] = {0.f, 0.f, 0.f, 0.f};
        mbar_wait(mb, 0);
        if (NT > 1) mbar_wait(mb + 8, 0);
        issue_qk_x<OPT>(sA, qf, dqa, dqk);
        if (NT > 1) issue_qk_x<OPT>(sB, qf, dqa, dqk + 1088u);
        wgmma_wait<0>();
        fence_ubank(sA);
        fence_ubank(sB);
        {
            const int j0 = kb0 << 7;
            softmax7<WIN, OPT>(sA, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                               WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            softmax_cvt<OPT>(sA, pk);
        }
        if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
#define BLOCKP(LST, KT, SX, SY, PX, PY) blockP<NST, WIN, OPT, LST>(KT, SX, SY, PX, PY, acc, lacc, m, al, nmc, nmr, \
                                        thr, qf, dqa, mb, cw, dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr)
        int kt = 1;
        for (; kt + 2 < NT; kt += 2) {
            BLOCKP(false, kt, sB, sA, pB, pk);
            BLOCKP(false, kt + 1, sA, sB, pk, pB);
        }
        // kt == NT - 2 (one full block, then the last) or kt == NT - 1 (the last) or kt == NT (none)
        bool lastB;   // the last P sits in pB
        if (kt + 1 < NT) {
            BLOCKP(false, kt, sB, sA, pB, pk);
            BLOCKP(true, kt + 1, sA, sB, pk, pB);
            lastB = false;
        } else if (kt < NT) {
            BLOCKP(true, kt, sB, sA, pB, pk);
            lastB = true;
        } else {
            lastB = false;
        }
#undef BLOCKP
        if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
        const unsigned sll = (unsigned)(NT - 1) & (NST - 1);
        if (lastB) issue_pvl_acc<OPT>(acc, lacc, pB, dpv + LCP_SL(sll), dones);
        else issue_pvl_acc<OPT>(acc, lacc, pk, dpv + LCP_SL(sll), dones);
        wgmma_wait<0>();
        fence_fbank(acc);
        fence_fbank(lacc);
        l[0] = lacc[0];
        l[1] = lacc[2];
    } } else if (NT > 0) {
        {
            unsigned s[32];
            mbar_wait(mb, 0);
            if (C::ABL & 16) {
#pragma unroll
                for (int j = 0; j < 32; j++) s[j] = qf[j & 7];
            } else {
#if ZH_QK32
                float sf0[64];
                issue_qk_x32<OPT>(sf0, qf, dqa, dqk);
                wgmma_wait<0>();
                cvt_s32(sf0, s);
#else
                if (HOIST) issue_qk_x<OPT>(s, qf, dqa, dqk);
                else issue_qk(s, qf, sbase);
                wgmma_wait<0>();
#endif
            }
            fence_ubank(s);
            const int j0 = kb0 << 7;
            softmax7<WIN, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                               WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            softmax_cvt<OPT>(s, pk);
        }
        if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
        if (C::DBP) {
            int kt = 1;
            for (; kt + 1 < NT; kt += 2) {
                BLOCK7(kt, pk, pk2);
                BLOCK7(kt + 1, pk2, pk);
            }
            if (kt < NT) {
                BLOCK7(kt, pk, pk2);
#pragma unroll
                for (int i = 0; i < 16; i++) pk[i] = pk2[i];
            }
        } else {
            if (C::PEEL) {
                const int klo = WIN ? max(1, min(NT, ((dgt + 8 - win + 127) >> 7) - kb0)) : 1;
                const int kdg = max(klo, min(NT, ((dgt - 127) >> 7) + 1 - kb0));
                int kt = 1;
                for (; kt < klo; kt++) BLOCK7(kt, pk, pk);
                for (; kt < kdg; kt++) BLOCK7U(kt, pk, pk);
                for (; kt < NT; kt++) BLOCK7(kt, pk, pk);
            } else {
                for (int kt = 1; kt < NT; kt++) BLOCK7(kt, pk, pk);
            }
        }
#undef BLOCK7
#undef BLOCK7U
        if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
        const unsigned sll = HOIST ? ((unsigned)(NT - 1) & (NST - 1)) : (unsigned)((NT - 1) % NST);
        if (!(C::ABL & 16)) {
            issue_pvl72_h<OPT>(acc, pk, dpv + LCP_SL(sll));
            wgmma_wait<0>();
        }
        fence_fbank(acc);
        l[0] += acc[32];
        l[1] += acc[34];
    }

    const float inv0 = vs / fmaxf(l[0], 1e-37f);
    const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int tok = tok0 + rr;
        if (tok >= L) continue;
        const float inv = rr ? inv1 : inv0;
        if (!SPLIT && gate != nullptr) {
            // fused o_norm_gate (sk_fa7's epilogue): y = bf16(x * rsqrt(mean(x^2) + eps) * sigmoid(g)) over the
            // head's 64 dims, x = the bf16 attention output; the row is spread over the 4 lanes with this h
            const size_t r = (size_t)(b * L + tok) * 16 + kvh * 8 + h;
            float xv[16];
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                                           acc[4 * j + 2 * rr + 1] * inv));
                xv[2 * j] = x2.x;
                xv[2 * j + 1] = x2.y;
                ss = fmaf(x2.x, x2.x, ss);
                ss = fmaf(x2.y, x2.y, ss);
            }
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
            const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
            const __nv_bfloat16* gp = gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
            __nv_bfloat16* op = out + r * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
                const float y0 = xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x)));
                const float y1 = xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y)));
                __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else if (!SPLIT) {
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                          acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else {
            const size_t row = ((size_t)blockIdx.z * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
}

template <int NST, int SPLIT, int WIN, long long OPT>
static void launch_fmha7(dim3 grid, cudaStream_t stream,
                         const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                         __half* pop, float2* pmp,
                         const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win,
                         const __nv_bfloat16* gate, int gstride, float ng_eps) {
    auto fn = fmha7<NST, SPLIT, WIN, OPT>;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SBS + 512 + 4 * 4096);
        set = true;
    }
    fn<<<grid, Cfg<OPT>::THREADS, NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0), stream>>>(qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win,
                                                                                           gate, gstride, ng_eps);
}

template <long long OPT>
static void run_fmha7(dim3 grid, cudaStream_t st, const unsigned char* qp, const unsigned char* kp,
                      __nv_bfloat16* op, __half* pop, float2* pmp, const int* lp, const float* ks,
                      const float* vsp, float smqk, int B, int L, int capblks, int S, int win,
                      const __nv_bfloat16* gate = nullptr, int gstride = 0, float ng_eps = 0.f) {
    if (S <= 1) {
#if !PG_NOWIN
        if (win > 0) launch_fmha7<8, 0, 1, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        else
#endif
        launch_fmha7<8, 0, 0, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, 0, gate, gstride, ng_eps);
    } else {
#if !PG_NOWIN
        if (win > 0) launch_fmha7<8, 1, 1, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, win, nullptr, 0, 0.f);
        else
#endif
        launch_fmha7<8, 1, 0, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, 0, nullptr, 0, 0.f);
    }
}

__global__ void __launch_bounds__(256) combine(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    if (row >= rows) return;
    float M = M_INIT;
    for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    for (int s = 0; s < S; s++) {
        const float2 ml = pml[(size_t)s * rows + row];
        const float w = ml.y * exp2f(ml.x - M);
        wsum += w;
        const uint4 v = *reinterpret_cast<const uint4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
        const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __half22float2(u32h2(vv[i]));
            a[2 * i] += w * f.x;
            a[2 * i + 1] += w * f.y;
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * inv, a[2 * i + 1] * inv);
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// split-KV merge with the fused o_norm_gate (sk_fa7's combine_ng): 8 threads per (token, head) row, 8 dims each
__global__ void __launch_bounds__(256) combine_ng(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    if (live) {
        float M = M_INIT;
        for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
        for (int s = 0; s < S; s++) {
            const float2 ml = pml[(size_t)s * rows + row];
            const float w = ml.y * exp2f(ml.x - M);
            wsum += w;
            const uint4 v = *reinterpret_cast<const uint4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
            const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __half22float2(u32h2(vv[i]));
                a[2 * i] += w * f.x;
                a[2 * i + 1] += w * f.y;
            }
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(a[i] * inv, a[i + 1] * inv));
        a[i] = x2.x;
        a[i + 1] = x2.y;
        ss = fmaf(x2.x, x2.x, ss);
        ss = fmaf(x2.y, x2.y, ss);
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    if (!live) return;
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
    const int tok = row >> 4, head = row & 15;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + (size_t)tok * gstride + head * 64 + c * 8);
    const unsigned gg[4] = {gv.x, gv.y, gv.z, gv.w};
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg[i]));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * rstd * (1.0f / (1.0f + __expf(-g2.x))),
                                                  a[2 * i + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y))));
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void __launch_bounds__(256) gather_k(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ k0s,
    int pt_stride, int pagelog, int capblks)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = k0s ? k0s[b] : 0;
    const int tid = threadIdx.x;
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);   // [lcp ngm] V^T N-group-major
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

}  // namespace pgfa

namespace pfg {

constexpr int SB = 16384;
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

// skw::gather_kp, verbatim
__global__ void __launch_bounds__(256) gather_kp(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ seq,
    int* __restrict__ lens_out, int pt_stride, int pagelog, int capblks, int L, int win)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = seq ? max(seq[b] - (win - 1), 0) : 0;
    const bool old_blk = kst + (blk << 7) + 127 < len - L;
    const int tid = threadIdx.x;
    if (lens_out && blk == 0 && kvh == 0 && tid == 0) lens_out[b] = len - kst;
    if (kst + (blk << 7) >= len) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return;
    }
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
    if (!old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // the new tokens' cache rows come from qkf
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);   // [lcp ngm] V^T N-group-major
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // our completion must imply qkf's
}

}  // namespace pfg

#if PFMHA_EXACT
#define PFMHA_OPT4 411043671LL   // nc 4, all-MUFU exp2
#define PFMHA_OPT3 201328471LL   // nc 3, all-MUFU exp2
#else
#define PFMHA_OPT4 4706010455LL
#define PFMHA_OPT3 4496294999LL
#endif
static void pg_fmha4(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                     torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                     int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                     const __nv_bfloat16* gate, int64_t gstride, double ng_eps) {
    dim3 grid3((L + 23) / 24, B * 2, S), grid4((L + 31) / 32, B * 2, S);
    auto st = at::cuda::getCurrentCUDAStream();
    auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
    auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
    auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto pop = reinterpret_cast<__half*>(po.data_ptr());
    auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
    const int* lp = lens.data_ptr<int>();
    const float *ks = k_scale.data_ptr<float>(), *vsp = v_scale.data_ptr<float>();
#if !ZH_QK32
    if (nc == 4)
        pgfa::run_fmha7<PFMHA_OPT4>(grid4, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
                                  (int)capblks, (int)S, (int)win, gate, (int)gstride, (float)ng_eps);
    else
#else
    TORCH_CHECK(nc == 3, "ZH_QK32 builds the 3-warpgroup fmha7 only (the 4-warpgroup one spills)");
#endif
        pgfa::run_fmha7<PFMHA_OPT3>(grid3, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
                                  (int)capblks, (int)S, (int)win, gate, (int)gstride, (float)ng_eps);
}

void fmha4n_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                  torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                  int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc) {
    pg_fmha4(q, kvt, out, po, pml, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, S, win, nc, nullptr, 0, 0.0);
}

void combine(torch::Tensor po, torch::Tensor pml, torch::Tensor out, int64_t rows, int64_t S) {
    const int blocks = (int)((rows * 8 + 255) / 256);
    pgfa::combine<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)rows, (int)S);
}

void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor seq, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win) {
    pfg::gather_kp<<<dim3((unsigned)capblks, (unsigned)(B * 2)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
        reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
        reinterpret_cast<unsigned char*>(kvt.data_ptr()),
        (const int*)page_table.data_ptr<int>(), (const int*)lens.data_ptr<int>(),
        seq.numel() ? (const int*)seq.data_ptr<int>() : (const int*)nullptr,
        lens_out.numel() ? lens_out.data_ptr<int>() : (int*)nullptr,
        (int)pt_stride, (int)pagelog, (int)capblks, (int)L, (int)win);
}


void zh_fmha_ng(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps) {
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  pg_fmha4(q, kvt, out, po, pml, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, S, win, nc,
           S <= 1 ? gp : nullptr, S <= 1 ? gstride : 0, S <= 1 ? ng_eps : 0.0);
  if (S > 1) {
    const int rows = (int)(B * L * 16);
    pgfa::combine_ng<<<(rows * 8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps);
  }
}

"""
ZH_CPP = r"""
void zh_fmha_ng(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps);
void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor seq, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win);
"""
_ZH = {}


def _zh_build():
    try:
        major = torch.cuda.get_device_capability()[0]
        if major < 9:
            return
        _ZH["ext"] = load_inline(
            name="okc_zh_t100_" + ("x" if ZH_EXACT else "p") + ("32" if ZH_QK32 else "16"),  # josemiguel: fresh names
            cpp_sources=[ZH_CPP], cuda_sources=[ZH_CUDA_SRC], functions=["zh_fmha_ng", "gatherp"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"]
            + (["-DPFMHA_EXACT=1"] if ZH_EXACT else []) + (["-DZH_QK32=1"] if ZH_QK32 else []), verbose=False)
    except Exception as exc:  # noqa: BLE001
        _ZH["err"] = repr(exc)[-600:]




def _zh_pick(L, ntf, B, nsm=132):
    """(consumer warpgroups, split): his pick_cfg4 cost model, with B requests per grid."""
    rows = B * L * 16
    best = (float("inf"), 3, 1)
    for nc in (3, 4):
        units = ((L + 8 * nc - 1) // (8 * nc)) * 2 * B
        for s in range(1, 17):
            waves = -(-units * s // nsm)
            cost = waves * (ntf / s + 20.0) * 1.41 * 0.75 * (nc / 3) * (0.9 if nc == 4 else 1.0)
            if s > 1:
                cost += s * rows * 136 * 2 / 3e12 * 1e6 + 3.0
            if cost < best[0] - 1e-9:
                best = (cost, nc, s)
    return best[1], best[2]


def _zh_attn(st, data, q8, qkv, cfg):
    """og [T, 1024] bf16 = o_norm(attention) * sigmoid(gate), by his gather_kp + fmha7 (+ combine_ng)."""
    ext = st["zh"]
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q8.device
    T = B * L
    pt = data["page_table"]
    pagelog = page.bit_length() - 1
    max_len = pt.shape[1] * page
    lens_full = (data["seq_lens"] + L).to(torch.int32)
    cap = ((min(window - 1 + L, max_len) if window else max_len) + 255) & ~255
    capblks = cap // 128
    kvt = torch.empty((B * 2 * capblks, 16384), dtype=torch.uint8, device=dev)
    kc = data["k_cache"].view(torch.uint8)
    vc = data["v_cache"].view(torch.uint8)
    if window:
        lens = torch.empty_like(lens_full)
        ext.gatherp(kc, vc, kvt, pt, lens_full, data["seq_lens"].to(torch.int32), lens, pt.stride(0), pagelog, capblks,
                    B, L, window)
        ntf = min(capblks, (window + 23) // 128 + 2)
    else:
        lens = lens_full
        none = lens_full[:0]
        ext.gatherp(kc, vc, kvt, pt, lens_full, none, none, pt.stride(0), pagelog, capblks, B, L, 0)
        ntf = capblks
    nc, split = _zh_pick(L, ntf, B, st.get("nsm", 132))
    out = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=dev)
    if split > 1:
        po = torch.empty((split, T * HQ, HD), dtype=torch.float16, device=dev)
        pml = torch.empty((split, T * HQ, 2), dtype=torch.float32, device=dev)
    else:
        po = pml = out
    smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    ext.zh_fmha_ng(q8.view(torch.uint8), kvt, out, po, pml, lens, data["k_scale"], data["v_scale"], smqk, B, L, capblks,
                   split, window, nc, qkv[:, Q_SIZE + 2 * KV_SIZE:], QKV_SIZE, RMS_EPS)
    return out


def _zh_ok(st, cfg):
    return st.get("zh") is not None and ZH_FMHA.get(_attn_class(cfg), False) and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0


def _zh_prepare(st):
    """Join the build, then compare against our own kernel on the scored classes; on any mismatch, stay off."""
    _zh_build()  # josemiguel: built here, in prepare() (no import-time thread)
    st["zh"] = None
    if "ext" not in _ZH:
        print("ZH fmha unavailable:", _ZH.get("err", "no sm_90"), flush=True)
        return
    st["zh"] = _ZH["ext"]
    worst = 0.0
    try:
        for B, L, ctx, window, page in ((1, 753, 3000, 2048, 1), (2, 300, 2500, 0, 1), (1, 200, 5000, 0, 64),
                                        (1, 640, 4096, 2048, 64)):
            data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, window, page, 17)
            ref = _attn_ref(data, cfg, q8, qkv)
            got = _zh_attn(st, data, q8, qkv, cfg)
            torch.cuda.synchronize()
            err = float((got.float() - ref.float()).norm() / ref.float().norm())
            worst = max(worst, err)
            print(f"ZH fmha check B{B} L{L} ctx{ctx} win{window} page{page}: rel err vs ref {err:.2e}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print("ZH fmha check failed:", repr(exc)[:400], flush=True)
        st["zh"] = None
        return
    if not worst < 6e-2:
        print(f"ZH fmha off: mismatch {worst:.2e}", flush=True)
        st["zh"] = None



# Round 28 mixed-size chain, per token count: (hot BM, hot RB, mix); mix = (cold BM, cold gemm1 RB, cold gemm2 RB,
# wh, wc, dynamic tile queue) or None for v3t's one class. wh / wc: per-m-block cost in us (tiles x tile time, round
# 19/25 fits: 753 (128,2) 48 x 43.0, (64,2) 32 x 33.3 + 16 x 34.8; 16K (256,1) 96 x 49.1, (64,2) 48 x 40).
# The device rule ceil(c / BM_hot) * wh < ceil(c / BM_cold) * wc makes an expert hot iff c > 64 (<= 4096 tokens) or
# c > 128 (16K). Harnesses may edit MOE_TABLE (e.g. mix None = the v3t arm, dyn 0 = static stride).
MOE_TABLE = [
    # cold class at (32,2): 7-8 of ~9 cold experts per draw have <= 32 routes (AR6); measured 753 -20 us/case over 4 draws
    (4096, (128, 2, (32, 2, 2, 2064, 1378, 0))),
    (1 << 62, (256, 1, (64, 2, 1, 4714, 1920, 0))),
]


def _moe_config(tokens):
    """(hot rows per tile, hot chunks per warpgroup, mix) for this token count."""
    for cap, cfg in MOE_TABLE:
        if tokens <= cap:
            return cfg
    return MOE_TABLE[-1][1]


def _experts(x, topk_weights, topk_ids, local_start, state):
    """Local experts: NVFP4 grouped GEMMs (moe_cuda), then the post-expert norm weighted sum."""
    bm, rb, mix = _moe_config(x.shape[0])
    # The pre-expert RMSNorm (F.rms_norm's fp32 math) is applied while scattering rows to the experts.
    y, local = state["moe"](x, topk_ids, local_start, bm, 16, rb, state["pre_expert_nw"], state["pre_expert_norm"].eps,
                            mix)
    return fused_post_expert_norm_weighted_sum(
        y.view(x.shape[0], TOP_K, D_EXPERT), topk_weights.to(torch.float32), norm_weight=state["post_expert_w"],
        eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local)



# josemiguel: port switches (constants; nothing here is read from the environment or timed)
MOE_KP_ON = True       # josemiguel (att_kp): scale-block K order in the expert GEMMs (change list 8)
MOE_DQ8_ON = True      # josemiguel (att_kp): 8-op E2M1 unpack (change list 9)
PORT_ATTN = True        # vjeux attention (attn_prep + attn_fwd, norm*sigmoid(gate) fused) for every shape class
PORT_FFN = True         # vjeux boundaries + moe_route + gather/plan + fused MoE + Triton combine
VJ_QKPREP_MAX_T = 4096  # vjeux CUDA q/k prep up to this many tokens; ours above (16K: 17 vs 22 us)


def _vj_state(weights, dev):
    """josemiguel: vjeux's prepare() without the prepare-time timing (no _tune_lt / _tune_attn / selftests): the
    attention variants are vjeux's own pins (ATTN_FIXED), the dense GEMMs stay ours."""
    st = {}
    st["router_bias"] = weights["router_bias"].float().contiguous()
    st["a1"], st["b1"] = _vj_residual(weights["attn_residual_gate"])
    st["a2"], st["b2"] = _vj_residual(weights["ffn_residual_gate"])
    for n in ("pre_ffn_norm", "pre_expert_norm", "post_expert_norm", "post_ffn_norm", "next_pre_attn_norm"):
        st["g_" + n] = weights[n].contiguous()
    st["inv_freq"] = (1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))).contiguous()
    fast_scales = all(bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
                      for k in ("w13_sf", "w2_sf"))
    st["mod"] = _build(fast_scales)
    st["w13r"] = _repack(weights["w13"], weights["w13_sf"], True)
    st["w2r"] = _repack(weights["w2"], weights["w2_sf"], False)
    st["w13_gs"] = weights["w13_gs"].float().contiguous()
    st["w2_gs"] = weights["w2_gs"].float().contiguous()
    st["ones32"] = torch.ones(LOCAL_EXPERTS, dtype=torch.float32, device=dev)
    st["no_zero"] = torch.empty((0,), dtype=torch.int32, device=dev)
    st["no_zero_f"] = torch.empty((0,), dtype=torch.float32, device=dev)
    st["no_zero_b"] = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    st["smem"] = 227 * 1024
    st["mod"].moe_init(st["smem"])
    st["attn_smem"] = ATTN_SMEM
    st["mod"].attn_init(st["attn_smem"])
    st["no_pf"] = torch.empty((0,), dtype=torch.uint8, device=dev)
    st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    _NSM[0] = st["nsm"]
    st["moe_dbg"] = torch.empty((0,), dtype=torch.int64, device=dev)
    st["moe_flags"] = 0
    st["attn_choice"] = None
    if PORT_ATTN:
        try:
            ok = _validate_attn(st, sorted(set(ATTN_FIXED.values())))  # correctness only: outputs vs FA3 + norm gate
            if all(v in ok for v in ATTN_FIXED.values()):
                st["attn_choice"] = dict(ATTN_FIXED)
        except Exception as exc:  # noqa: BLE001
            print("ATTN validation failed:", repr(exc)[:300], flush=True)
    return st


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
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
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "router_hilo_t": torch.cat((hi.t(), lo.t()), dim=1).contiguous(),
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        # high priority: the router chain's CTAs are scheduled ahead of the concurrent pooler's
        "side_stream": torch.cuda.Stream(device, priority=-1),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    state["vj"] = _vj_state(weights, device) if (PORT_ATTN or PORT_FFN) else None
    zst = {"nsm": torch.cuda.get_device_properties(device).multi_processor_count}  # josemiguel (att_top100): ZhimaoL fmha7
    _zh_prepare(zst)
    state["zh_st"] = zst if zst.get("zh") is not None else None
    if not PORT_FFN:
        state["moe"] = MoE(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"], weights["w2_sf"],
                           weights["w2_gs"])
    state["lt"] = _lt_prepare(state["dense"], device)
    state["pre_expert_nw"] = state["pre_expert_norm"]._get_effective_weight().float().contiguous()
    ext()
    del freqs
    torch.cuda.synchronize()
    return state


def _ffn_ours(data, state, attn_output, tokens):
    """v3pm's post-attention boundary, router, MoE and post-FFN boundary (fallback when PORT_FFN is off)."""
    dense = state["dense"]
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    with torch.cuda.stream(side_stream):
        if split_router:
            hilo = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
            logits = hilo[:, :N_EXPERTS] + hilo[:, N_EXPERTS:]
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    expert_input = _dense(state, "pooler", ffn_input, dense["pooler"])
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    expert_output = _experts(expert_input, topk_weights, topk_ids.to(torch.int32), data["local_start"], state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _dense(state, "unpooler", expert_output, dense["unpooler"])
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


def _ffn_vj(data, state, a, T):
    """josemiguel: vjeux's FFN half (boundaries, top-8, gather/plan, fused MoE, combine) around our dense GEMMs and our
    router GEMM. Every counter is zeroed in this call by the first boundary's block 0 (zb) before any kernel uses it."""
    vj = state["vj"]
    mod = vj["mod"]
    dense = state["dense"]
    dev = a.device
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    maxtiles = T * TOP_K // 32 + 64
    zlen = LOCAL_EXPERTS + 1 + maxtiles  # counts | work counter | per-tile GEMM1 done
    zb = torch.empty((zlen,), dtype=torch.int32, device=dev)
    rc = BND_RECOMPUTE and T >= BND_RC_MIN_T
    if rc:  # the first boundary keeps only the branch's rms factor; the second rebuilds the fp32 stream from it
        r1 = torch.empty((T,), dtype=torch.float32, device=dev)
        mod.boundary_rc(a, data["stream"], vj["a1"], vj["a1"], vj["b1"], vj["g_pre_ffn_norm"], data["stream"], h, 1, zb,
                        a, r1, vj["a1"], vj["b1"])  # (mode 1 writes no stream: sout is not touched)
    else:
        stream1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        mod.boundary(a, data["stream"], vj["a1"], vj["a1"], vj["b1"], vj["g_pre_ffn_norm"], stream1, h, False, zb)
    main, side = torch.cuda.current_stream(), state["side_stream"]
    side.wait_stream(main)
    with torch.cuda.stream(side):
        logits = torch.mm(h, state["router_hilo_t"], out_dtype=torch.float32)  # [T, 512] fp32: hi | lo partial logits
        ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        topw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
        lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        cnt = zb[:LOCAL_EXPERTS]
        mod.moe_route(logits, vj["router_bias"], data["local_start"], ids, topw, lid, pos, cnt, vj["no_zero"], vj["no_zero"])
    p = _dense(state, "pooler", h, dense["pooler"])
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (logits, ids, topw, lid, pos):
            tensor.record_stream(main)
    ex = _moe_forward(vj, p, lid, pos, cnt, T, zb=zb[LOCAL_EXPERTS:])
    moe = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _combine_kernel[(T,)](ex["y"], ex["rrow"], lid, topw, vj["ones32"], vj["g_post_expert_norm"], moe, H=D_EXPERT,
                          num_warps=COMBINE_NW_SMALL if T <= COMBINE_SMALL_T else 8)
    if T <= SLICED_UNPOOL_MAX_TOKENS:
        f = F.pad(_gemm(moe, dense["unpooler"][:UNPOOL_SLICE]), (0, HIDDEN - UNPOOL_SLICE))
    else:
        f = _dense(state, "unpooler", moe, dense["unpooler"])
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    if rc:
        mod.boundary_rc(f, data["stream"], vj["g_post_ffn_norm"], vj["a2"], vj["b2"], vj["g_next_pre_attn_norm"], stream2,
                        hidden, 2, vj["no_zero"], a, r1, vj["a1"], vj["b1"])
    else:
        mod.boundary(f, stream1, vj["g_post_ffn_norm"], vj["a2"], vj["b2"], vj["g_next_pre_attn_norm"], stream2, hidden,
                     True, vj["no_zero"])
    return hidden, stream2, ids


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    vj = state["vj"]
    qkv = _dense(state, "qkv_gate", data["attn_input"], dense["qkv_gate"])
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    q_fp8 = torch.empty((tokens, hq * d), dtype=torch.uint8, device=qkv.device)
    if vj is not None and tokens <= VJ_QKPREP_MAX_T:  # josemiguel: vjeux's CUDA q/k prep (PDL)
        vj["mod"].qk_prep(qkv, data["positions"], data["cache_loc"], vj["inv_freq"], q_fp8, k_cache.view(torch.uint8),
                          v_cache.view(torch.uint8), data["k_scale"], data["v_scale"], bool(cfg["rope_theta"]), scaled)
    else:
        ext().qk_prep(qkv, data["positions"].long(), state["cos_sin"], data["k_scale"].float().reshape(1),
                      data["v_scale"].float().reshape(1), data["cache_loc"].long(),
                      k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8), q_fp8,
                      1 if cfg["rope_theta"] else 0, 1 if scaled else 0, RMS_EPS)
    av = _attn_variant(vj, cfg) if vj is not None else None
    zst = state.get("zh_st")
    if zst is not None and _zh_ok(zst, cfg):  # josemiguel (att_top100): ZhimaoL fmha7 + fused norm * sigmoid(gate)
        o = _zh_attn(zst, data, q_fp8, qkv, cfg)
    elif av is not None:  # josemiguel: vjeux attention with the norm * sigmoid(gate) epilogue
        o = _attn_custom(vj, data, q_fp8, qkv, cfg, nsplit=_attn_splits(cfg, data, av), variant=av)
    else:
        window = cfg["window"]
        descale = {}
        if scaled:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        out = flash_attn_with_kvcache(
            q=q_fp8.view(FP8).view(tokens, hq, d), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _dense(state, "o", o, dense["o"])  # all-reduce: identity
    if PORT_FFN:
        return _ffn_vj(data, state, attn_output, tokens)
    return _ffn_ours(data, state, attn_output, tokens)
