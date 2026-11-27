# okc: problem=muse_prefill_layer
"""One Muse Spark decoder layer at prefill sizes: SGLang's layer (same modules, same order) with the routed experts on two custom wgmma grouped NVFP4
GEMMs (CUDA, tensor cores) instead of the two Marlin W4A16 GEMMs.

prepare() repacks this GPU's 32 experts into tiles in mma-fragment order (nibbles + E4M3 block scales, lossless; the nibble bytes in layout 2). kernel_fn() runs the
baseline's attention half unchanged (cuBLAS projections, FA3 over the FP8 cache); the block lists of the experts are built on the router's stream while the pooler runs,
then one kernel normalises the pooler's output and scatters the rows into the swizzled activation images, GEMM1 (gate / up with the SiLU * up epilogue fused: no
2 x [pairs, 8192] BF16 intermediate), GEMM2, and the fused per-expert RMSNorm * weight * sum."""

import os
import types
from pathlib import Path
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn

from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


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



# <<WG_SRC
_WG_SRC = r'''// wgmma grouped GEMMs for the Muse routed experts at prefill-size batches (hundreds to thousands of pairs per expert).
//
//   GEMM1 (GATEUP): inter[pair, n] = silu(gate) * up,  gate / up = x[token(pair)] @ W13[e][n / n + 4096]^T   (fp16 image out)
//   GEMM2:          y[pair, n]     = inter[pair] @ W2[e][n]^T                                              (bf16 rows out)
//
// Same data as tools/moe_fp4.cu (v5 family): the weights keep their 576-byte tiles (16 rows x 64 k: 512 bytes of E2M1 nibbles in mma-A-fragment
// order + 64 bytes of E4M3 block scales), stored [expert][feature group of 8 tiles][k-block][tile][gate/up][576 B]; the activations and the
// intermediate are "images" [block][k-block][row][128 B] with the 16-byte chunks of a row at c ^ (row & 7), i.e. exactly the 128-byte-swizzled
// K-major shared-memory layout of a wgmma B operand. What changes is the tensor-core instruction: a warpgroup dequantizes its 64 feature rows
// (one 16-row tile per warp) in registers - the mma.sync A fragment is the wgmma A-from-registers fragment of that warp's 16-row slice - and
// issues wgmma.m64nNk16 against the activation tile (the pairs of one block of one expert) straight from shared memory, so one dequantized fragment
// is used for N tokens by one instruction instead of 8 tokens by one mma.sync, and the tensor pipe is no longer limited by mma.sync's issue rate.
//
// A block holds up to 128 pairs; N = the number of its valid pairs rounded up to 32 (32 / 64 / 96 / 128), so the half-empty last block of an expert
// costs half the tensor work and the small batches are not tensor-bound on padding.
//
// CTA = a producer warpgroup (one thread issues the bulk copies of a stage: the activations of N pairs + the weight tiles of the tile's features) and
// two consumer warpgroups, a ring of S stages with full / empty mbarriers; persistent over the tiles (block x feature tile).
//
// Build flags (all optional): -DMOE_MARLIN_ROUND=1 rounds the epilogues like stock's Marlin path (the serving build); -DWG_STAGES1=n / -DWG_STAGES2=n ring depths
// (5 / 6); test and measurement switches that are off in the shipped build: -DMOE_FIXED_N=128 (every block at N = 128), -DMOE_ABL=bits (1: no epilogue, 2: dequantize the
// first k-block only, 4: consumers only release stages - timing ablations, wrong results), -DMOE_DBG=1 (per-CTA busy times and per-phase cycle counters of the consumers,
// read with moe_dbg_read / moe_phase_read) / 2 (+ an observer warp timestamping the arrival of every stage, moe_lat_read), -DMOE_PROBE (device code only, no torch headers:
// `nvcc -arch=sm_90a -DMOE_PROBE -Xptxas -v -cubin` shows ptxas messages such as the wgmma serialization C7513 in seconds).
// Exports: moe_gather_wg + moe_gemm1_wg (or moe_gemm1_wg_gather) + moe_gemm2_wg, moe_route_par (blocks of 128 pairs), moe_wg_set_sm_cap.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#ifndef MOE_PROBE  // -DMOE_PROBE: device code only (nvcc -arch=sm_90a -Xptxas -v -c, no torch headers) to look at ptxas messages quickly
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#endif

// 1: the epilogues round where stock's Marlin path rounds (the serving build passes -DMOE_MARLIN_ROUND=1 and MuseOkcExperts hands over the matching scales, which are
// bf16 values): GEMM1 gate and up are bf16(bf16(acc) * scale) with scale = 64 x the bf16 global scale of the gate (stock applies the gate's scale to the up half too), the
// SiLU product is rounded to bf16 (stored in the fp16 image: the bf16 value, shifted by an exact power of two against overflow), GEMM2 is bf16(bf16(acc) * scale).
// Same definitions as moe_fp4.cu, so the two chains round alike.
#ifndef MOE_MARLIN_ROUND
#define MOE_MARLIN_ROUND 0
#endif
#ifndef MOE_FIXED_N
#define MOE_FIXED_N 0  // test switch: every block runs at this N (128) instead of its own
#endif
#ifndef MOE_ABL
#define MOE_ABL 0  // timing ablation (bit 0: no epilogue, bit 1: dequantize the first k-block only, bit 2: no consumer work at all); results are wrong
#endif

#ifndef MOE_DBG
#define MOE_DBG 0  // 1: every CTA records its start / end time (globaltimer, ns) and tile count of the last launch (moe_dbg_read)
#endif

namespace {

#if MOE_DBG
__device__ unsigned long long g_dbg[3][256];
__device__ unsigned long long g_lat[2][132][4];  // [GEMM1 / GEMM2][CTA][sum of the request-to-arrival latencies of the stages, number of stages, maximum, sum of squares / 1024]
__device__ unsigned long long g_phase[2][132][2][9];  // [GEMM1 / GEMM2][CTA][warpgroup][apply + issue, shadow (stage wait + extraction), wait for the group, release (clock64 cycles), k-blocks, stage wait alone, stage age at the end of the wait (all), (waited ones), number of waited]
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;\n" : "=l"(t));
  return t;
}
#endif

#ifndef MOE_L2
#define MOE_L2 0  // 1: weight tiles in layout 2 (moe_fp4.cu dequant_step)
#endif
#ifndef WG_HOIST
#define WG_HOIST 0  // 1 (fp16 operands): the broadcast of the block scales ({s, s} / {s8, s8} as f16x2) is made in dq_load, in the shadow of the running wgmma group, not in dq_apply
#endif
// 1: bfloat16 operands for the tensor cores, as in moe_fp4.cu (-DMOE_BF16=1): the activation images are bf16, the weights are dequantized to bf16 from tiles in layout 3 (see dq_unscaled),
// wgmma .bf16, fp32 accumulation; the accumulators carry a factor 2^-63 (ACC_SCALE). 0: float16 operands.
#ifndef MOE_BF16
#define MOE_BF16 0
#endif
#if MOE_BF16
#define WG_DT ".bf16.bf16 "
typedef __nv_bfloat16 act_t;
#else
#define WG_DT ".f16.f16 "
typedef __half act_t;
#endif

constexpr int KDIM = 4096;           // hidden size = expert intermediate size
constexpr int KB_TOTAL = KDIM / 64;  // 64 k-blocks of 64
constexpr int TILE_B = 576;          // 512 weight bytes + 64 scale bytes
constexpr int TOPK = 8;
constexpr int WGRP = 8;              // feature tiles per group in the weight layout
constexpr int BSM = 128;             // pair rows per block (the largest N)
constexpr int ACT_B = BSM * 128;     // activation bytes of one k-block of a block

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// ---- mbarrier / bulk copy ----
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {  // the barrier counts this arrival when the thread's earlier cp.async copies have landed
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}

// ---- wgmma (A from registers, B from a shared-memory descriptor) ----
__device__ __forceinline__ uint64_t wgd(uint32_t addr, uint32_t layout, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)layout << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

// D[64 x N] (fp32, N / 2 registers per thread) += A[64 x 16] (fp16, registers) * B[16 x N] (fp16, K-major in shared memory), N = 32 / 64 / 96 / 128
template <int N>
__device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db);
template <>
__device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32" WG_DT "{"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
      "}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32" WG_DT "{"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
      "}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<96>(float (&d)[48], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32" WG_DT "{"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
      "}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32" WG_DT "{"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
      "}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}

// ---- dequantization (as moe_fp4.cu): E2M1 nibbles -> E4M3 byte -> f16x2, times the block scale * 64 ----
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t e4m3x2_hi_to_f16x2(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi; }\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t hmul2_rr(uint32_t a, uint32_t b) {  // f16x2 * f16x2 (the scale already broadcast to both halves)
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {lo, lo}; mul.rn.f16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {hi, hi}; mul.rn.f16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
#if !MOE_BF16
// One k16 step of a tile: w = the lane's 8 nibbles -> the unscaled f16x2 values u[0..3] of the A fragment registers a[0..3] (E2M1 as E4M3 bytes, converted);
// a[i] = u[i] * the block scale of the fragment row (u[0], u[2]: row g, u[1], u[3]: row g + 8). The two parts are separate because only the multiplications define
// registers that a wgmma reads: ptxas serializes every wgmma (C7513) if an instruction defines a wgmma input register while a wgmma group is in flight, but the
// unscaled values and the scales are free to be computed in the shadow of the group that is running.
__device__ __forceinline__ void dq_unscaled(uint32_t w, uint32_t (&u)[4]) {
#if MOE_L2  // layout 2 (moe_fp4.cu dequant_step): 5 integer ops per word instead of 7
  const uint32_t cx = w & 0x9C9C9C9Cu;
  const uint32_t cy = ((w << 2) & 0x8C8C8C8Cu) | ((w >> 2) & 0x10101010u);
#else
  const uint32_t cx = ((w << 2) & 0x1C1C1C1Cu) | ((w << 4) & 0x80808080u);
  const uint32_t cy = ((w >> 2) & 0x1C1C1C1Cu) | (w & 0x80808080u);
#endif
  u[0] = e4m3x2_to_f16x2(cx);
  u[2] = e4m3x2_hi_to_f16x2(cx);
  u[1] = e4m3x2_to_f16x2(cy);
  u[3] = e4m3x2_hi_to_f16x2(cy);
}
__device__ __forceinline__ void dq_apply(const uint32_t (&u)[4], uint32_t sc, uint32_t (&a)[4]) {
  a[0] = hmul2_lo(u[0], sc);
  a[2] = hmul2_lo(u[2], sc);
  a[1] = hmul2_hi(u[1], sc);
  a[3] = hmul2_hi(u[3], sc);
}
__device__ __forceinline__ uint32_t scale_step(uint2 s, int step) {  // step 0..3: bytes [2 step, 2 step + 1] of the lane's 8 scale bytes
  const uint32_t x = step < 2 ? s.x : s.y;
  return (step & 1) ? e4m3x2_hi_to_f16x2(x) : e4m3x2_to_f16x2(x);
}


#else
// bfloat16 operands, tiles in layout 3 (muse_moe_w4a16 prepare(), BF16_POS; see dequant_step in moe_fp4.cu): the nibble word w holds four bf16 pair registers, three of them one shift and one mask
// away; they are e2m1 x 2^-126 (zero and the subnormal 2^-127 included), the block scale arrives as bf16x2 {s_g, s_g8} * 2^63 and one bf16 multiply gives the weight x 2^-63.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {lo, lo}; mul.rn.bf16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {hi, hi}; mul.rn.bf16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void dq_unscaled(uint32_t w, uint32_t (&u)[4]) {
  u[0] = w & 0x81C081C0u;                                                                                 // a0: row g,   k 2t, 2t+1
  u[2] = (w << 3) & 0x81C081C0u;                                                                          // a2: row g,   k 2t+8, 2t+9
  u[1] = (w << 6) & 0x81C081C0u;                                                                          // a1: row g+8, k 2t, 2t+1
  u[3] = ((w << 1) & 0x80008000u) | ((w >> 5) & 0x01000100u) | ((w >> 4) & 0x00C000C0u);                 // a3: row g+8, k 2t+8, 2t+9
}
__device__ __forceinline__ void dq_apply(const uint32_t (&u)[4], uint32_t sc, uint32_t (&a)[4]) {
  a[0] = bmul2_lo(u[0], sc);
  a[2] = bmul2_lo(u[2], sc);
  a[1] = bmul2_hi(u[1], sc);
  a[3] = bmul2_hi(u[3], sc);
}
__device__ __forceinline__ uint32_t scale_step(uint2 s, int step) {  // step 0..3: bytes [2 step, 2 step + 1] of the lane's 8 scale bytes -> bf16x2 {s_g, s_g8} * 2^63 (positive normal E4M3 scales)
  const uint32_t x = step < 2 ? s.x : s.y;
  return __byte_perm(x, 0u, (step & 1) ? 0x4342 : 0x4140) * 16u + 0x5B805B80u;
}
#endif
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }

struct DqState {
  uint32_t ug[4][4], uu[4][4];  // unscaled f16x2 values of the two A tiles, per k16 step
  uint32_t sg[4], su[4];        // block scales {row g, row g + 8} as f16x2, per step
#if WG_HOIST && !MOE_BF16
  uint32_t sgl[4], sgh[4], sul[4], suh[4];  // the scales broadcast to both halves: {s_g, s_g}, {s_g8, s_g8}
#endif
};
// loads the lane's weight words / scales of a stage (offsets of the lane's two A tiles inside the stage's weight bytes) and prepares the unscaled values of its 4 k16 steps
__device__ __forceinline__ void dq_load(const uint8_t* wst, int offA, int offB, int lane, DqState& d) {
  const int g = lane >> 2;
  const uint4 wgc = *reinterpret_cast<const uint4*>(wst + offA + lane * 16);
  const uint2 sgc = *reinterpret_cast<const uint2*>(wst + offA + 512 + g * 8);
  const uint4 wuc = *reinterpret_cast<const uint4*>(wst + offB + lane * 16);
  const uint2 suc = *reinterpret_cast<const uint2*>(wst + offB + 512 + g * 8);
  const uint32_t wgs[4] = {wgc.x, wgc.y, wgc.z, wgc.w};
  const uint32_t wus[4] = {wuc.x, wuc.y, wuc.z, wuc.w};
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    dq_unscaled(wgs[step], d.ug[step]);
    dq_unscaled(wus[step], d.uu[step]);
    d.sg[step] = scale_step(sgc, step);
    d.su[step] = scale_step(suc, step);
#if WG_HOIST && !MOE_BF16
    d.sgl[step] = __byte_perm(d.sg[step], 0u, 0x1010);
    d.sgh[step] = __byte_perm(d.sg[step], 0u, 0x3232);
    d.sul[step] = __byte_perm(d.su[step], 0u, 0x1010);
    d.suh[step] = __byte_perm(d.su[step], 0u, 0x3232);
#endif
  }
}

// ---- epilogue helpers: 8x8 b16 matrices from accumulator fragments into shared memory (transposed), smem -> global bulk stores, named barriers ----
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }  // the stores have landed in global memory too
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {  // two fp32 -> the 16-bit pair of the activation images (fp16, or bf16 with MOE_BF16)
#if MOE_BF16
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
#else
  const __half2 h = __floats2half2_rn(lo, hi);
#endif
  return *reinterpret_cast<const uint32_t*>(&h);
}
// the epilogues multiply the fp32 accumulators by the expert's global scale and this: the dequantized weights carry 2^-6 (fp16, see moe_fp4.cu dequant_step) or 2^-63 (bf16)
constexpr float ACC_SCALE = MOE_BF16 ? 0x1p63f : 64.f;

template <int N>
__device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N)); }
template <int N>
__device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N)); }

// N of a block: its valid pairs (they come first in the block, the rest is padding with an id >= num_pairs) rounded up to 32
__device__ __forceinline__ int block_n(const int* __restrict__ sorted_ids, int blk, int num_pairs) {
  if (MOE_FIXED_N) return MOE_FIXED_N;
  const int* p = sorted_ids + blk * BSM;
  return p[96] < num_pairs ? 128 : (p[64] < num_pairs ? 96 : (p[32] < num_pairs ? 64 : 32));
}

// What the two consumer warpgroups of a CTA carry from tile to tile.
struct ConsCtx {
  uint8_t* smem;
  uint32_t base, stg, bar_full, bar_empty;  // shared-memory addresses: stage ring, epilogue staging, barriers
  uint64_t dB0;                             // B descriptor of stage 0, k16 step 0 (128-byte swizzle, 8-row groups 1024 bytes apart)
  int tid, cw, wi, lane, offA, offB;
  bool issuer;                              // the thread that issues the warpgroup's bulk stores
  uint32_t st, ph;                          // stage and parity of the next k-block to consume (the producer runs the same sequence)
  bool store_pending;                       // GEMM1: this warpgroup's staging image may still be read by a bulk store
};

// One tile for one consumer warpgroup: the 64 k-blocks (4 wgmma steps each, 8 wgmma with the two A tiles), then the epilogue.
// ptxas refuses to overlap a wgmma that reads A from registers with instructions that define the A registers of a later wgmma (C7513: every wgmma is then
// followed by a full wait), so the A registers of a k-block are multiplied out of the unscaled values only after the previous group has finished, and
// everything else of the next k-block (stage wait, shared loads, nibble extraction, conversions) runs while the current group is on the tensor cores.
// The other consumer warpgroup fills the tensor pipe meanwhile.
template <int N, bool GATEUP, int S, bool GATHER>
__device__ __forceinline__ void consume_tile(ConsCtx& c, int blk, int ft, int e, const float* __restrict__ gscale, const int* __restrict__ sorted_ids,
                                             void* __restrict__ out, int num_pairs) {
  constexpr int R = N / 2;    // accumulator registers per matrix
  constexpr int NQ = N / 32;  // groups of 32 pair rows
  constexpr int WB = WGRP * 2 * TILE_B;
  constexpr int STAGE = ACT_B + WB;
  float accg[R], accu[R];
#pragma unroll
  for (int i = 0; i < R; ++i) accg[i] = accu[i] = 0.f;
  DqState dq;
  mbar_wait(c.bar_full + c.st * 8, c.ph);
  if (GATHER) fence_proxy_async();  // the rows were written by cp.async (generic proxy), the wgmma reads them through the async proxy
  dq_load(c.smem + c.st * STAGE + ACT_B, c.offA, c.offB, c.lane, dq);
  uint32_t ag[4][4], au[4][4];
#if (MOE_ABL & 4)  // timing ablation: the consumers only wait for the stages and release them (the producer's feed rate alone)
  for (int kb = 0; kb < KB_TOTAL; ++kb) {
    mbar_wait(c.bar_full + c.st * 8, c.ph);
    const int cur = c.st;
    if (++c.st == S) { c.st = 0; c.ph ^= 1; }
    __syncwarp();
    if (c.lane == 0) mbar_arrive(c.bar_empty + cur * 8);
  }
  return;
#endif
#if MOE_DBG
  unsigned long long ph_t0 = 0, ph_acc[5] = {0, 0, 0, 0, 0}, ph_age[3] = {0, 0, 0};
#endif
  for (int kb = 0; kb < KB_TOTAL; ++kb) {
#if MOE_DBG
    ph_t0 = clock64();
#endif
#if (MOE_ABL & 2)  // timing ablation: the dequantization runs for the first k-block only (the tensor pipe and the feed see the same traffic)
    if (kb == 0)
#endif
    {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
#if WG_HOIST && !MOE_BF16
        ag[step][0] = hmul2_rr(dq.ug[step][0], dq.sgl[step]);
        ag[step][2] = hmul2_rr(dq.ug[step][2], dq.sgl[step]);
        ag[step][1] = hmul2_rr(dq.ug[step][1], dq.sgh[step]);
        ag[step][3] = hmul2_rr(dq.ug[step][3], dq.sgh[step]);
        au[step][0] = hmul2_rr(dq.uu[step][0], dq.sul[step]);
        au[step][2] = hmul2_rr(dq.uu[step][2], dq.sul[step]);
        au[step][1] = hmul2_rr(dq.uu[step][1], dq.suh[step]);
        au[step][3] = hmul2_rr(dq.uu[step][3], dq.suh[step]);
#else
        dq_apply(dq.ug[step], dq.sg[step], ag[step]);
        dq_apply(dq.uu[step], dq.su[step], au[step]);
#endif
      }
    }
    wg_fence();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const uint64_t db = c.dB0 + (uint64_t)(c.st * (STAGE >> 4)) + (uint64_t)(2 * step);
      wgmma_rs<N>(accg, ag[step][0], ag[step][1], ag[step][2], ag[step][3], db);
      wgmma_rs<N>(accu, au[step][0], au[step][1], au[step][2], au[step][3], db);
    }
    wg_commit();
#if MOE_DBG
    const unsigned long long ph_t1 = clock64();
#endif
    const int cur = c.st;
    if (++c.st == S) { c.st = 0; c.ph ^= 1; }
    if (kb + 1 < KB_TOTAL) {
#if MOE_DBG
      const unsigned long long ph_w0 = clock64();
#endif
      mbar_wait(c.bar_full + c.st * 8, c.ph);
#if MOE_DBG
      {
        const unsigned long long now = clock64();
        unsigned long long ts;
        asm volatile("ld.shared.u64 %0, [%1];\n" : "=l"(ts) : "r"(c.bar_empty + S * 8 + c.st * 8) : "memory");
        ph_acc[0] += now - ph_t1;  // the shadow part up to the end of the stage wait
        ph_age[0] += now - ts;
        if (now - ph_w0 > 40) { ph_age[1] += now - ts; ph_age[2] += 1; }
      }
#endif
      if (GATHER) fence_proxy_async();
#if !(MOE_ABL & 2)
      dq_load(c.smem + c.st * STAGE + ACT_B, c.offA, c.offB, c.lane, dq);
#endif
    }
#if MOE_DBG
    const unsigned long long ph_t2 = clock64();
#endif
    wg_wait<0>();  // the stage's activations have been read: hand it back to the producer
#if MOE_DBG
    const unsigned long long ph_t3 = clock64();
#endif
    __syncwarp();
    if (c.lane == 0) mbar_arrive(c.bar_empty + cur * 8);
#if MOE_DBG
    ph_acc[1] += ph_t1 - ph_t0;  // apply + fence + issue
    ph_acc[2] += ph_t2 - ph_t1;  // stage wait + extraction (the shadow)
    ph_acc[3] += ph_t3 - ph_t2;  // wait for the group
    ph_acc[4] += clock64() - ph_t3;  // release
#endif
  }
#if MOE_DBG
  if (c.tid == 128 + 128 * c.cw && blockIdx.x < 132) {
    for (int i = 0; i < 4; ++i) atomicAdd(&g_phase[GATEUP ? 0 : 1][blockIdx.x][c.cw][i], ph_acc[i + 1]);
    atomicAdd(&g_phase[GATEUP ? 0 : 1][blockIdx.x][c.cw][4], (unsigned long long)KB_TOTAL);
    atomicAdd(&g_phase[GATEUP ? 0 : 1][blockIdx.x][c.cw][5], ph_acc[0]);
    for (int i = 0; i < 3; ++i) atomicAdd(&g_phase[GATEUP ? 0 : 1][blockIdx.x][c.cw][6 + i], ph_age[i]);
  }
#endif

  // ---------------- epilogue (this warpgroup only; the other one keeps the tensor pipe busy)
#if (MOE_ABL & 1)
  {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < R; ++i) sum += accg[i] + accu[i];
    if (sum == 1234.5f) reinterpret_cast<float*>(out)[c.tid] = sum;
    return;
  }
#endif
  const uint32_t mystg = c.stg + c.cw * ACT_B;
  if (c.store_pending) {  // the previous tile's bulk store must have read the staging image before it is overwritten
    if (c.issuer) bulk_wait_read();
    named_bar(1 + c.cw, 128);
  }
  if (GATEUP) {
    // inter = silu(gate) * up as a fp16 image: this warpgroup's 64 features are k-block (2 ft + cw) of the intermediate. stmatrix.trans turns the
    // accumulator fragments (rows = features, columns = pairs) into pair rows of 8 features = the 16-byte chunks of the image; the rows of the
    // 128-byte swizzled layout are written in place and the N rows go out in one bulk store (rows of invalid pairs hold garbage nobody reads).
    const float gsg = gscale[2 * e] * ACC_SCALE, gsu = gscale[2 * e + 1] * ACC_SCALE;
    const float c_ex = -gsg * 1.44269504088896341f, c_v = gsg * gsu;  // silu(gate) * up = a_g a_u c_v / (1 + 2^(a_g c_ex)) for the raw accumulators a_g, a_u
#if MOE_MARLIN_ROUND
    const __nv_bfloat162 sg2 = __floats2bfloat162_rn(gsg, gsg), su2 = __floats2bfloat162_rn(gsu, gsu);
#endif
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int i0 = 4 * (4 * q + u) + 2 * h;
#if MOE_MARLIN_ROUND
          // the two accumulators of a pair, packed: bf16(bf16(acc) * scale) is one conversion and one bf16x2 multiply (the scales are bf16 values, the product of two is exact in fp32)
          const float2 gf = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(accg[i0], accg[i0 + 1]), sg2));
          const float2 uf = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(accu[i0], accu[i0 + 1]), su2));
          const float2 vf = __bfloat1622float2(__floats2bfloat162_rn(gf.x * rcp_approx(1.f + ex2_approx(gf.x * -1.44269504088896341f)) * uf.x,
                                                                      gf.y * rcp_approx(1.f + ex2_approx(gf.y * -1.44269504088896341f)) * uf.y));
          r[u] = pack_half2(vf.x, vf.y);
#else
          float v[2];
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
#if MOE_BF16  // (the raw accumulators carry 2^-63: their product would underflow, scale each first)
            const float gv = accg[i0 + cc] * gsg, uv = accu[i0 + cc] * gsu;
            v[cc] = gv * uv * rcp_approx(1.f + ex2_approx(gv * -1.44269504088896341f));
#else
            v[cc] = accg[i0 + cc] * accu[i0 + cc] * c_v * rcp_approx(1.f + ex2_approx(accg[i0 + cc] * c_ex));
#endif
          }
          r[u] = pack_half2(v[0], v[1]);
#endif
        }
        const int row = 32 * q + c.lane;  // pair row addressed by this lane (matrix u = lane / 8 covers pair groups 4 q + u)
        stmatrix_x4_trans(mystg + row * 128 + (((c.wi * 2 + h) ^ (row & 7)) << 4), r[0], r[1], r[2], r[3]);
      }
    }
    fence_proxy_async();
    named_bar(1 + c.cw, 128);
    if (c.issuer) bulk_s2g(reinterpret_cast<uint8_t*>(out) + ((size_t)blk * KB_TOTAL + 2 * ft + c.cw) * ACT_B, mystg, N * 128);
    c.store_pending = true;
  } else {
    // y = bf16 rows [pair][feature]: the 64 features of each of the two accumulators go through the staging image (pair rows of 128 bytes), then
    // 16-byte chunks of the rows of valid pairs are copied out (8 lanes = one 128-byte row segment)
    const float gs = gscale[e] * ACC_SCALE;
#if MOE_MARLIN_ROUND
    const __nv_bfloat162 gs2 = __floats2bfloat162_rn(gs, gs);
#endif
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (hh) named_bar(1 + c.cw, 128);  // the first half has been copied out of the staging image
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int idx = 4 * (4 * q + u) + 2 * h;
#if MOE_MARLIN_ROUND
            const __nv_bfloat162 b = __hmul2(hh ? __floats2bfloat162_rn(accu[idx], accu[idx + 1]) : __floats2bfloat162_rn(accg[idx], accg[idx + 1]), gs2);
#else
            const __nv_bfloat162 b = hh ? __floats2bfloat162_rn(accu[idx] * gs, accu[idx + 1] * gs) : __floats2bfloat162_rn(accg[idx] * gs, accg[idx + 1] * gs);
#endif
            r[u] = *reinterpret_cast<const uint32_t*>(&b);
          }
          const int row = 32 * q + c.lane;
          stmatrix_x4_trans(mystg + row * 128 + (((c.wi * 2 + h) ^ (row & 7)) << 4), r[0], r[1], r[2], r[3]);
        }
      }
      named_bar(1 + c.cw, 128);
      const int ch = c.tid & 7, r0 = (c.tid & 127) >> 3, feat = 256 * ft + 128 * c.cw + 64 * hh + 8 * ch;
#pragma unroll
      for (int pass = 0; pass < N / 16; ++pass) {
        const int row = r0 + 16 * pass;
        const int pid = sorted_ids[blk * BSM + row];
        if (pid < num_pairs) {
          uint4 v;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(mystg + row * 128 + ((ch ^ (row & 7)) << 4)));
          *reinterpret_cast<uint4*>(y + (size_t)pid * KDIM + feat) = v;
        }
      }
    }
    named_bar(1 + c.cw, 128);  // the staging image is free for the next tile
  }
}

// Persistent CTAs: tile = (block of up to BSM pairs of one expert, feature tile), tiles are dealt round-robin (feature tile fastest, so the CTAs that run at the
// same time share the activation tiles and, for the blocks of one expert, the weights in L2). GEMM1 tile = 128 features (gate and up) = 8 weight tiles of
// one feature group, GEMM2 tile = 256 features = two feature groups, so a stage always carries up to 16 KB of activations + 9216 bytes of weights. Each consumer
// warpgroup owns two m64 A tiles per k16 step (GEMM1: gate / up of 64 features, GEMM2: two times 64 of its 128 features) with N / 2 fp32 accumulators each.
// Tile schedule. block_order == nullptr: tile = CTA + k G (G = the grid), block = tile / TPB, feature tile = tile % TPB. Otherwise (the snake schedule) the tile ranks are dealt to the
// CTAs in snake order - round i hands the ranks i G .. i G + G - 1 to the CTAs 0 .. G - 1 for even i and G - 1 .. 0 for odd i - and rank r is feature tile r % TPB of block
// block_order[r / TPB], the blocks sorted by decreasing N (moe_route_par3): the big tiles go first and the small ones last, so the CTAs finish together (the static round-robin
// leaves 9-18% of the persistent grid idle at the tail at 753 / 3012 tokens: 7 or 8 tiles per CTA of very different cost). Producer and consumers derive the same sequence.
__device__ __forceinline__ int tile_rank(int it, int c, int g, bool snake) { return snake ? it * g + ((it & 1) ? g - 1 - c : c) : c + it * g; }

template <bool GATEUP, int S, bool GATHER>
__global__ void __launch_bounds__(384, 1)
moe_wg_kernel(const uint8_t* __restrict__ img, const uint8_t* __restrict__ wp, const float* __restrict__ gscale,
              const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids, const int* __restrict__ n_post,
              void* __restrict__ out, int num_pairs, const int* __restrict__ block_order) {
  constexpr int G = GATEUP ? 2 : 1;
  static_assert(GATEUP || !GATHER, "only GEMM1 can gather its activation rows (from x16, through the producer warpgroup) instead of reading an image");
  constexpr int TPB = GATEUP ? KDIM / 128 : KDIM / 256;  // tiles per block
  constexpr int WB = WGRP * 2 * TILE_B;                  // weight bytes of a stage (both modes)
  constexpr int STAGE = ACT_B + WB;
  static_assert(STAGE % 1024 == 0, "stage size");
  constexpr int STG_B = 2 * ACT_B;  // epilogue staging: one 16 KB image per consumer warpgroup
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t stg = base + S * STAGE;
  const uint32_t bar_full = stg + STG_B, bar_empty = bar_full + S * 8;

  const int tid = threadIdx.x;
  const int n_blocks = (n_post[0] + BSM - 1) / BSM;
  const int total = n_blocks * TPB;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(bar_full + s * 8, GATHER ? 1 + 128 : 1);  // the weights' bulk copy + (gather) one arrival per producer thread when its row copies have landed
      mbar_init(bar_empty + s * 8, 8);                    // one arrival per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if MOE_DBG >= 2
    asm volatile("st.volatile.shared.u32 [%0], %1;\n" ::"r"(bar_empty + 2 * S * 8), "r"(0) : "memory");
#endif
  }
  __syncthreads();

  if (tid < 128) {  // ---------------- producer warpgroup
    setmaxnreg_dec<40>();
#if MOE_DBG >= 2
    if (tid == 32 && !GATHER) {  // observer: timestamps the arrival of every stage (request time written by the producer)
      uint32_t ost = 0, oph = 0, it = 0;
      unsigned long long sum = 0, cnt = 0, mx = 0, sq = 0;
      for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
        const int blk = tile / TPB;
        if (expert_ids[blk] < 0) continue;
        for (int kb = 0; kb < KB_TOTAL; ++kb, ++it) {
          uint32_t issued;
          const unsigned long long t_spin = clock64();
          do {
            asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(issued) : "r"(bar_empty + 2 * S * 8) : "memory");
            if (clock64() - t_spin > 2000000000ull) { atomicAdd(&g_lat[GATEUP ? 0 : 1][blockIdx.x % 132][3], 1ull << 40 | (unsigned long long)it); return; }  // diagnostic: stuck waiting for a request
          } while (issued <= it);
          unsigned long long ts;
          asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(ts) : "r"(bar_empty + S * 8 + ost * 8) : "memory");
          uint32_t ok = 0;
          do {
            asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ok) : "r"(bar_full + ost * 8), "r"(oph) : "memory");
            if (clock64() - t_spin > 4000000000ull) { atomicAdd(&g_lat[GATEUP ? 0 : 1][blockIdx.x % 132][3], 2ull << 40 | (unsigned long long)it); return; }  // diagnostic: stuck waiting for a stage
          } while (!ok);
          const unsigned long long lat = clock64() - ts;
          sum += lat; ++cnt; mx = lat > mx ? lat : mx; sq += (lat >> 5) * (lat >> 5);
          if (++ost == S) { ost = 0; oph ^= 1; }
        }
      }
      if (blockIdx.x < 132) {
        atomicAdd(&g_lat[GATEUP ? 0 : 1][blockIdx.x][0], sum);
        atomicAdd(&g_lat[GATEUP ? 0 : 1][blockIdx.x][1], cnt);
        atomicMax(&g_lat[GATEUP ? 0 : 1][blockIdx.x][2], mx);
        atomicAdd(&g_lat[GATEUP ? 0 : 1][blockIdx.x][3], sq);
      }
      return;
    }
#endif
    uint32_t st = 0, ph = 0, round = 0;
    const int lane_p = tid & 31;
    const int chunk = tid & 7, row0 = tid >> 3;  // gather: this thread copies 16-byte chunk `chunk` of rows row0 + 16 i
    for (int it = 0;; ++it) {
      const int tile = tile_rank(it, blockIdx.x, gridDim.x, block_order != nullptr);
      if (tile >= total) break;
      const int blk = block_order != nullptr ? block_order[tile / TPB] : tile / TPB, ft = tile % TPB;
      const int e = expert_ids[blk];
      if (e < 0) continue;
      const int n = block_n(sorted_ids, blk, num_pairs);
      const uint8_t* wa = wp + (size_t)e * (G * (KDIM / 16) * KB_TOTAL * TILE_B) + (size_t)(GATEUP ? ft : 2 * ft) * KB_TOTAL * (GATEUP ? WB : WB / 2);
      const uint8_t* ximg = img + (size_t)blk * KB_TOTAL * ACT_B;  // image mode: the block's activation image
      uint32_t src_off[8];                                          // gather mode: element offset of the token row of each of the thread's rows, ~0 for padding
      if (GATHER) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int pid = sorted_ids[blk * BSM + row0 + 16 * i];
          src_off[i] = pid < num_pairs ? (uint32_t)(pid / TOPK) * KDIM + chunk * 8 : 0xFFFFFFFFu;
        }
      }
      for (int kb = 0; kb < KB_TOTAL; ++kb) {
        if (GATHER) {
          if (lane_p == 0 && (round > 0 || ph > 0)) mbar_wait(bar_empty + st * 8, (ph ^ 1) & 1);
          __syncwarp();
          const uint32_t dst = base + st * STAGE + row0 * 128 + ((chunk ^ (row0 & 7)) << 4);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (src_off[i] != 0xFFFFFFFFu) cp_async16(dst + i * 2048, reinterpret_cast<const act_t*>(img) + src_off[i] + kb * 64);
          cp_async_mbar_arrive(bar_full + st * 8);
          if (tid == 0) {
            mbar_expect_tx(bar_full + st * 8, WB);
            bulk_g2s(base + st * STAGE + ACT_B, wa + (size_t)kb * WB, WB, bar_full + st * 8);
          }
        } else if (tid == 0) {
          if (round > 0 || ph > 0) mbar_wait(bar_empty + st * 8, (ph ^ 1) & 1);  // the consumers have released this stage's previous contents
          mbar_expect_tx(bar_full + st * 8, n * 128 + WB);
#if MOE_DBG
          {
            unsigned long long ts = clock64();
            asm volatile("st.shared.u64 [%0], %1;\n" ::"r"(bar_empty + S * 8 + st * 8), "l"(ts) : "memory");
            if (MOE_DBG >= 2) {  // tell the observer warp that this stage has been requested (it_issued counts the requested stages)
              asm volatile("{ .reg .u32 c; ld.volatile.shared.u32 c, [%0]; add.u32 c, c, 1; st.volatile.shared.u32 [%0], c; }\n" ::"r"(bar_empty + 2 * S * 8) : "memory");
            }
          }
#endif
          bulk_g2s(base + st * STAGE, ximg + (size_t)kb * ACT_B, n * 128, bar_full + st * 8);
          if (GATEUP) {
            bulk_g2s(base + st * STAGE + ACT_B, wa + (size_t)kb * WB, WB, bar_full + st * 8);
          } else {  // the two feature groups of the tile: [k-block][tile][576] each
            bulk_g2s(base + st * STAGE + ACT_B, wa + (size_t)kb * (WB / 2), WB / 2, bar_full + st * 8);
            bulk_g2s(base + st * STAGE + ACT_B + WB / 2, wa + (size_t)(KB_TOTAL + kb) * (WB / 2), WB / 2, bar_full + st * 8);
          }
        }
        if (++st == S) { st = 0; ph ^= 1; round = 1; }
      }
    }
    return;
  }

  // ---------------- consumers: warpgroup cw (0 / 1), warp wi of it owns the 16-row slice wi of both of the warpgroup's m64 A tiles
  setmaxnreg_inc<232>();
  ConsCtx c;
  c.smem = smem; c.base = base; c.stg = stg; c.bar_full = bar_full; c.bar_empty = bar_empty;
  c.dB0 = wgd(base, 1, 16, 1024);
  c.tid = tid; c.cw = (tid - 128) >> 7; c.wi = (tid >> 5) & 3; c.lane = tid & 31;
  c.issuer = (tid & 127) == 0;
  c.offA = GATEUP ? (c.cw * 4 + c.wi) * (2 * TILE_B) : c.cw * (WB / 2) + c.wi * TILE_B;  // the lane's weight tiles inside the stage's weight bytes
  c.offB = c.offA + (GATEUP ? TILE_B : 4 * TILE_B);
  c.st = 0; c.ph = 0; c.store_pending = false;
#if MOE_DBG
  const unsigned long long t_start = gtimer();
  int n_tiles = 0;
#endif
  for (int it = 0;; ++it) {
    const int tile = tile_rank(it, blockIdx.x, gridDim.x, block_order != nullptr);
    if (tile >= total) break;
#if MOE_DBG
    ++n_tiles;
#endif
    const int blk = block_order != nullptr ? block_order[tile / TPB] : tile / TPB, ft = tile % TPB;
    const int e = expert_ids[blk];
    if (e < 0) continue;
    switch (block_n(sorted_ids, blk, num_pairs)) {
      case 128: consume_tile<128, GATEUP, S, GATHER>(c, blk, ft, e, gscale, sorted_ids, out, num_pairs); break;
      case 96: consume_tile<96, GATEUP, S, GATHER>(c, blk, ft, e, gscale, sorted_ids, out, num_pairs); break;
      case 64: consume_tile<64, GATEUP, S, GATHER>(c, blk, ft, e, gscale, sorted_ids, out, num_pairs); break;
      default: consume_tile<32, GATEUP, S, GATHER>(c, blk, ft, e, gscale, sorted_ids, out, num_pairs); break;
    }
  }
  if (c.issuer && c.store_pending) bulk_wait_all();
#if MOE_DBG
  if (tid == 128 && blockIdx.x < 256) {
    g_dbg[GATEUP ? 0 : 1][blockIdx.x] = gtimer() - t_start;
    g_dbg[2][blockIdx.x] = n_tiles;
  }
#endif
}

// x image for GEMM1: block b, row r <- x16[token of the r-th pair of the block], 16-byte chunks swizzled by row (rows of invalid pairs are left as they are)
__global__ void __launch_bounds__(256)
gather_img(const act_t* __restrict__ x16, const int* __restrict__ sorted_ids, const int* __restrict__ n_post, uint8_t* __restrict__ ximg, int num_pairs) {
  const int blk = blockIdx.x;
  if (blk * BSM >= n_post[0]) return;
  const int kb0 = blockIdx.y * 8;
  for (int q = threadIdx.x; q < 8 * BSM * 8; q += blockDim.x) {  // 8 k-blocks x BSM rows x 8 chunks
    const int kbl = q / (BSM * 8), r8 = q % (BSM * 8), row = r8 >> 3, c = r8 & 7;
    const int pid = sorted_ids[blk * BSM + row];
    if (pid >= num_pairs) continue;
    const int kb = kb0 + kbl;
    const uint4 v = *reinterpret_cast<const uint4*>(x16 + (size_t)(pid / TOPK) * KDIM + kb * 64 + c * 8);
    *reinterpret_cast<uint4*>(ximg + (((size_t)blk * KB_TOTAL + kb) * BSM + row) * 128 + ((c ^ (row & 7)) << 4)) = v;
  }
}

// ---- routing (blocks of BSM = 128 pairs): the outputs of routing_prep in moe_fp4.cu (local expert ids, expert-sorted pair ids padded to blocks, block -> expert, ----
// ---- n_post[0] = padded pair count, hand-off counters zeroed), built by several CTAs in three launches instead of one CTA (0.4 ms at 16K tokens, 20 us here) ----
constexpr int RT_CTAS_MAX = 64;
constexpr int RT_THREADS = 256;

// pass 1: local expert ids, per-CTA histogram of the experts over a slice of the pairs, and the initialisation of the outputs (spread over the grid)
__global__ void __launch_bounds__(RT_THREADS)
route_count(const int* __restrict__ topk_ids, int pairs, const int* __restrict__ ls_ptr, int per_cta, int max_blocks, int* __restrict__ local_ids,
            int* __restrict__ sorted_ids, int* __restrict__ block_experts, int* __restrict__ n_post, int* __restrict__ counts) {
  __shared__ int hist[32];
  const int tid = threadIdx.x;
  if (tid < 32) hist[tid] = 0;
  const int gtid = blockIdx.x * RT_THREADS + tid, gsz = gridDim.x * RT_THREADS;
  for (int i = gtid; i < max_blocks * BSM; i += gsz) sorted_ids[i] = pairs;  // padding sentinel
  for (int i = gtid; i < max_blocks; i += gsz) {
    block_experts[i] = -1;
    n_post[1 + i] = 0;
  }
  __syncthreads();
  const int local_start = ls_ptr[0];
  const int lo = blockIdx.x * per_cta, hi = min(pairs, lo + per_cta);
  for (int i = lo + tid; i < hi; i += RT_THREADS) {
    const int lid = topk_ids[i] - local_start;
    const bool loc = (unsigned)lid < 32u;
    local_ids[i] = loc ? lid : -1;
    if (loc) atomicAdd(&hist[lid], 1);
  }
  __syncthreads();
  if (tid < 32) counts[blockIdx.x * 32 + tid] = hist[tid];
}

// pass 2 (one CTA, warp e = expert e): offset of every CTA's slice inside the expert's pairs, blocks per expert, block -> expert, n_post[0]
__global__ void __launch_bounds__(1024)
route_scan(const int* __restrict__ counts, int ctas, int* __restrict__ base, int* __restrict__ block_experts, int* __restrict__ n_post) {
  __shared__ int nblk[32], start_blk[32];
  const int e = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int run = 0;
  for (int c0 = 0; c0 < ctas; c0 += 32) {
    const bool live = c0 + lane < ctas;
    const int v = live ? counts[(c0 + lane) * 32 + e] : 0;
    int inc = v;
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, d);
      if (lane >= d) inc += t;
    }
    if (live) base[(c0 + lane) * 32 + e] = run + inc - v;
    run += __shfl_sync(0xffffffffu, inc, 31);
  }
  if (lane == 0) nblk[e] = (run + BSM - 1) / BSM;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int nb = nblk[threadIdx.x];
    int inc = nb;
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, d);
      if (threadIdx.x >= d) inc += t;
    }
    start_blk[threadIdx.x] = inc - nb;
    if (threadIdx.x == 31) n_post[0] = inc * BSM;
    for (int b = 0; b < nb; ++b) block_experts[inc - nb + b] = threadIdx.x;
  }
  __syncthreads();
  for (int c0 = 0; c0 < ctas; c0 += 32)
    if (c0 + lane < ctas) base[(c0 + lane) * 32 + e] += start_blk[e] * BSM;
}

// pass 2 with the tile order: as route_scan, plus block_order[0 .. blocks): the blocks sorted by decreasing N (128, 96, 64, 32 - N = the valid pairs of the block rounded up to 32,
// as block_n), the order of the GEMM kernels' snake schedule (tile_rank). Stable: inside a class the blocks keep their order (expert, block), so the blocks of one expert stay
// adjacent and the CTAs that run together keep sharing weights in L2.
__global__ void __launch_bounds__(1024)
route_scan3(const int* __restrict__ counts, int ctas, int* __restrict__ base, int* __restrict__ block_experts, int* __restrict__ n_post, int* __restrict__ block_order) {
  __shared__ int nblk[32], start_blk[32], pairs_e[32], cls_cnt[32][4], cls_off[4];
  const int e = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int run = 0;
  for (int c0 = 0; c0 < ctas; c0 += 32) {
    const bool live = c0 + lane < ctas;
    const int v = live ? counts[(c0 + lane) * 32 + e] : 0;
    int inc = v;
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, d);
      if (lane >= d) inc += t;
    }
    if (live) base[(c0 + lane) * 32 + e] = run + inc - v;
    run += __shfl_sync(0xffffffffu, inc, 31);
  }
  if (lane == 0) {
    nblk[e] = (run + BSM - 1) / BSM;
    pairs_e[e] = run;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int nb = nblk[threadIdx.x];
    int inc = nb;
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, d);
      if (threadIdx.x >= d) inc += t;
    }
    start_blk[threadIdx.x] = inc - nb;
    if (threadIdx.x == 31) n_post[0] = inc * BSM;
    int cc[4] = {0, 0, 0, 0};
    for (int b = 0; b < nb; ++b) {
      block_experts[inc - nb + b] = threadIdx.x;
      const int valid = b + 1 < nb ? BSM : pairs_e[threadIdx.x] - BSM * (nb - 1);
      ++cc[valid > 96 ? 0 : valid > 64 ? 1 : valid > 32 ? 2 : 3];
    }
    for (int c = 0; c < 4; ++c) cls_cnt[threadIdx.x][c] = cc[c];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int c = 0; c < 4; ++c) {
      cls_off[c] = acc;
      for (int t = 0; t < 32; ++t) acc += cls_cnt[t][c];
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    int pos[4];
    for (int c = 0; c < 4; ++c) {
      pos[c] = cls_off[c];
      for (int t = 0; t < (int)threadIdx.x; ++t) pos[c] += cls_cnt[t][c];
    }
    const int nb = nblk[threadIdx.x];
    for (int b = 0; b < nb; ++b) {
      const int valid = b + 1 < nb ? BSM : pairs_e[threadIdx.x] - BSM * (nb - 1);
      block_order[pos[valid > 96 ? 0 : valid > 64 ? 1 : valid > 32 ? 2 : 3]++] = start_blk[threadIdx.x] + b;
    }
  }
  __syncthreads();
  for (int c0 = 0; c0 < ctas; c0 += 32)
    if (c0 + lane < ctas) base[(c0 + lane) * 32 + e] += start_blk[e] * BSM;
}

// pass 3: every pair of the slice goes to the next free slot of its expert (the order inside an expert is arbitrary, as in routing_prep)
__global__ void __launch_bounds__(RT_THREADS)
route_place(const int* __restrict__ local_ids, int pairs, int per_cta, const int* __restrict__ base, int* __restrict__ sorted_ids) {
  __shared__ int cursor[32];
  if (threadIdx.x < 32) cursor[threadIdx.x] = base[blockIdx.x * 32 + threadIdx.x];
  __syncthreads();
  const int lo = blockIdx.x * per_cta, hi = min(pairs, lo + per_cta);
  for (int i = lo + threadIdx.x; i < hi; i += RT_THREADS) {
    const int lid = local_ids[i];
    if (lid >= 0) sorted_ids[atomicAdd(&cursor[lid], 1)] = i;
  }
}

// pass 3 with the inverse map: pair_pos[pair] = the pair's slot in sorted_ids (block * BSM + row), -1 for the pairs of other GPUs' experts (moe_norm_scatter reads it)
__global__ void __launch_bounds__(RT_THREADS)
route_place2(const int* __restrict__ local_ids, int pairs, int per_cta, const int* __restrict__ base, int* __restrict__ sorted_ids, int* __restrict__ pair_pos) {
  __shared__ int cursor[32];
  if (threadIdx.x < 32) cursor[threadIdx.x] = base[blockIdx.x * 32 + threadIdx.x];
  __syncthreads();
  const int lo = blockIdx.x * per_cta, hi = min(pairs, lo + per_cta);
  for (int i = lo + threadIdx.x; i < hi; i += RT_THREADS) {
    const int lid = local_ids[i];
    int pos = -1;
    if (lid >= 0) {
      pos = atomicAdd(&cursor[lid], 1);
      sorted_ids[pos] = i;
    }
    pair_pos[i] = pos;
  }
}

// The pre-expert RMSNorm of the pooler's output fused with the gather of GEMM1's activation image: CTA t normalises token t (512 threads x 8 features of the 4096,
// y = bf16(x * rsqrt(mean(x^2) + eps) * w) as the ATen kernel rounds it, widened to the image's 16-bit type) and writes the row into the image slot of every local pair of
// the token (block pos / BSM, row pos % BSM, the 16-byte chunks of a k-block row at c ^ (row & 7) as gather_img lays them out). No x16 round trip and no gather launch.
__global__ void __launch_bounds__(512)
norm_scatter_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w, float eps, const int* __restrict__ pair_pos,
                    uint8_t* __restrict__ ximg) {
  __shared__ float red[16];
  const int tid = threadIdx.x;
  const size_t tok = blockIdx.x;
  const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + tid * 8);
  const uint4 v = *reinterpret_cast<const uint4*>(x + tok * KDIM + tid * 8);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float f[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(b2[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
    ss += t.x * t.x + t.y * t.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[i];
  const float rstd = rsqrtf(tot * (1.f / KDIM) + eps);
  uint4 o;
  uint32_t* o32 = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 w = __bfloat1622float2(w2[i]);
    const __nv_bfloat162 y = __floats2bfloat162_rn(f[2 * i] * rstd * w.x, f[2 * i + 1] * rstd * w.y);
#if MOE_BF16
    o32[i] = *reinterpret_cast<const uint32_t*>(&y);
#else
    const __half2 h = __float22half2_rn(__bfloat1622float2(y));
    o32[i] = *reinterpret_cast<const uint32_t*>(&h);
#endif
  }
  const int kb = tid >> 3, c = tid & 7;
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    const int pos = pair_pos[tok * TOPK + j];
    if (pos >= 0) {
      const int blk = pos >> 7, row = pos & (BSM - 1);  // BSM == 128
      *reinterpret_cast<uint4*>(ximg + (((size_t)blk * KB_TOTAL + kb) * BSM + row) * 128 + ((c ^ (row & 7)) << 4)) = o;
    }
  }
}

#ifdef MOE_PROBE
template __global__ void moe_wg_kernel<true, 5, false>(const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, void*, int, const int*);
template __global__ void moe_wg_kernel<true, 5, true>(const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, void*, int, const int*);
template __global__ void moe_wg_kernel<false, 6, false>(const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, void*, int, const int*);
#else
static int g_sm_cap = 0;  // > 0: the persistent grids use at most this many CTAs (SMs), e.g. to leave SMs to a collective that runs beside the experts
template <bool GATEUP, int S, bool GATHER = false>
void launch_wg(const at::Tensor& img, const at::Tensor& wp, const at::Tensor& gs, const at::Tensor& sorted_ids, const at::Tensor& expert_ids,
               const at::Tensor& n_post, at::Tensor& out, int64_t num_pairs, int64_t max_blocks, const int* block_order = nullptr) {
  constexpr int STAGE = ACT_B + WGRP * 2 * TILE_B;
  const int smem = 1024 + S * STAGE + 2 * ACT_B + 3 * S * 8 + 64;
  auto kfn = moe_wg_kernel<GATEUP, S, GATHER>;
  static int sms = 0;
  if (!sms) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  }
  constexpr int TPB = GATEUP ? KDIM / 128 : KDIM / 256;
  const int grid = (int)std::min<int64_t>(g_sm_cap > 0 ? std::min(sms, g_sm_cap) : sms, max_blocks * TPB);
  kfn<<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint8_t*>(img.data_ptr()), reinterpret_cast<const uint8_t*>(wp.data_ptr()),
                                                            gs.data_ptr<float>(), sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), n_post.data_ptr<int>(),
                                                            out.data_ptr(), (int)num_pairs, block_order);
}

#endif  // MOE_PROBE

}  // namespace

#ifndef MOE_PROBE
#ifndef WG_STAGES1
#define WG_STAGES1 5
#endif
#ifndef WG_STAGES2
#define WG_STAGES2 6
#endif

// blocks of BSM = 128 pairs (moe_prep with bsm = 128); img = the activation image (moe_gather_wg) / the intermediate image (written by GEMM1)
void moe_gemm1_wg(torch::Tensor ximg, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_post,
                  torch::Tensor inter_img, int64_t num_pairs, int64_t max_blocks) {
  launch_wg<true, WG_STAGES1>(ximg, wp, gs, sorted_ids, expert_ids, n_post, inter_img, num_pairs, max_blocks);
}
// the same GEMM1 with the activation rows gathered from x16 [bs, 4096] fp16 by the producer warpgroup (cp.async): no gather kernel and no activation image
void moe_gemm1_wg_gather(torch::Tensor x16, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_post,
                         torch::Tensor inter_img, int64_t num_pairs, int64_t max_blocks) {
  launch_wg<true, WG_STAGES1, true>(x16, wp, gs, sorted_ids, expert_ids, n_post, inter_img, num_pairs, max_blocks);
}
// the same GEMMs with the snake schedule over block_order (from moe_route_par3)
void moe_gemm1_wg_s(torch::Tensor ximg, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_post,
                    torch::Tensor inter_img, int64_t num_pairs, int64_t max_blocks, torch::Tensor block_order) {
  launch_wg<true, WG_STAGES1>(ximg, wp, gs, sorted_ids, expert_ids, n_post, inter_img, num_pairs, max_blocks, block_order.data_ptr<int>());
}
void moe_gemm2_wg_s(torch::Tensor inter_img, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_post,
                    torch::Tensor y, int64_t num_pairs, int64_t max_blocks, torch::Tensor block_order) {
  launch_wg<false, WG_STAGES2>(inter_img, wp, gs, sorted_ids, expert_ids, n_post, y, num_pairs, max_blocks, block_order.data_ptr<int>());
}
void moe_wg_set_sm_cap(int64_t n) { g_sm_cap = (int)n; }  // 0 = all SMs
void moe_gemm2_wg(torch::Tensor inter_img, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_post,
                  torch::Tensor y, int64_t num_pairs, int64_t max_blocks) {
  launch_wg<false, WG_STAGES2>(inter_img, wp, gs, sorted_ids, expert_ids, n_post, y, num_pairs, max_blocks);
}
#if MOE_DBG
torch::Tensor moe_lat_read() {  // [2, 132, 4] int64, see g_lat; cleared by the read
  auto t = torch::empty({2, 132, 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_lat, sizeof(unsigned long long) * 2 * 132 * 4);
  void* p = nullptr;
  cudaGetSymbolAddress(&p, g_lat);
  cudaMemset(p, 0, sizeof(unsigned long long) * 2 * 132 * 4);
  return t;
}
torch::Tensor moe_phase_read() {  // [2, 132, 2, 9] int64, see g_phase; the buffer is cleared by the read
  auto t = torch::empty({2, 132, 2, 9}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_phase, sizeof(unsigned long long) * 2 * 132 * 2 * 9);
  void* p = nullptr;
  cudaGetSymbolAddress(&p, g_phase);
  cudaMemset(p, 0, sizeof(unsigned long long) * 2 * 132 * 2 * 9);
  return t;
}
torch::Tensor moe_dbg_read() {  // [3, 256] int64: busy ns of the GEMM1 / GEMM2 CTAs of their last launches, tiles of the last one
  auto t = torch::empty({3, 256}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_dbg, sizeof(unsigned long long) * 3 * 256);
  return t;
}
#endif
// routing of the wgmma chain (bsm = 128): the same outputs as moe_prep / moe_route of moe_fp4.cu for bsm = 128, in about 20 us instead of 0.4 ms at 16K tokens
void moe_route_par(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post, int64_t bs,
                   torch::Tensor ls, int64_t max_blocks) {
  const int pairs = (int)bs * TOPK;
  const int ctas = std::max(1, std::min<int>(RT_CTAS_MAX, (pairs + 2047) / 2048));
  const int per_cta = (pairs + ctas - 1) / ctas;
  auto scratch = at::empty({2 * ctas * 32}, topk_ids.options().dtype(torch::kInt32));
  int* counts = scratch.data_ptr<int>();
  int* base = counts + ctas * 32;
  auto st = at::cuda::getCurrentCUDAStream();
  route_count<<<ctas, RT_THREADS, 0, st>>>(topk_ids.data_ptr<int>(), pairs, ls.data_ptr<int>(), per_cta, (int)max_blocks, local_ids.data_ptr<int>(),
                                           sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_post.data_ptr<int>(), counts);
  route_scan<<<1, 1024, 0, st>>>(counts, ctas, base, block_experts.data_ptr<int>(), n_post.data_ptr<int>());
  route_place<<<ctas, RT_THREADS, 0, st>>>(local_ids.data_ptr<int>(), pairs, per_cta, base, sorted_ids.data_ptr<int>());
}
// moe_route_par plus the inverse map pair_pos [bs * 8] (the slot of every pair in sorted_ids, -1 for the pairs of other GPUs' experts) for moe_norm_scatter
void moe_route_par2(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor pair_pos,
                    int64_t bs, torch::Tensor ls, int64_t max_blocks) {
  const int pairs = (int)bs * TOPK;
  const int ctas = std::max(1, std::min<int>(RT_CTAS_MAX, (pairs + 2047) / 2048));
  const int per_cta = (pairs + ctas - 1) / ctas;
  auto scratch = at::empty({2 * ctas * 32}, topk_ids.options().dtype(torch::kInt32));
  int* counts = scratch.data_ptr<int>();
  int* base = counts + ctas * 32;
  auto st = at::cuda::getCurrentCUDAStream();
  route_count<<<ctas, RT_THREADS, 0, st>>>(topk_ids.data_ptr<int>(), pairs, ls.data_ptr<int>(), per_cta, (int)max_blocks, local_ids.data_ptr<int>(),
                                           sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_post.data_ptr<int>(), counts);
  route_scan<<<1, 1024, 0, st>>>(counts, ctas, base, block_experts.data_ptr<int>(), n_post.data_ptr<int>());
  route_place2<<<ctas, RT_THREADS, 0, st>>>(local_ids.data_ptr<int>(), pairs, per_cta, base, sorted_ids.data_ptr<int>(), pair_pos.data_ptr<int>());
}
// moe_route_par2 plus block_order [max_blocks] (the blocks by decreasing N) for the snake schedule of moe_gemm1_wg_s / moe_gemm2_wg_s
void moe_route_par3(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor pair_pos,
                    torch::Tensor block_order, int64_t bs, torch::Tensor ls, int64_t max_blocks) {
  const int pairs = (int)bs * TOPK;
  const int ctas = std::max(1, std::min<int>(RT_CTAS_MAX, (pairs + 2047) / 2048));
  const int per_cta = (pairs + ctas - 1) / ctas;
  auto scratch = at::empty({2 * ctas * 32}, topk_ids.options().dtype(torch::kInt32));
  int* counts = scratch.data_ptr<int>();
  int* base = counts + ctas * 32;
  auto st = at::cuda::getCurrentCUDAStream();
  route_count<<<ctas, RT_THREADS, 0, st>>>(topk_ids.data_ptr<int>(), pairs, ls.data_ptr<int>(), per_cta, (int)max_blocks, local_ids.data_ptr<int>(),
                                           sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_post.data_ptr<int>(), counts);
  route_scan3<<<1, 1024, 0, st>>>(counts, ctas, base, block_experts.data_ptr<int>(), n_post.data_ptr<int>(), block_order.data_ptr<int>());
  route_place2<<<ctas, RT_THREADS, 0, st>>>(local_ids.data_ptr<int>(), pairs, per_cta, base, sorted_ids.data_ptr<int>(), pair_pos.data_ptr<int>());
}
// x [bs, 4096] bf16 (the pooler's output) -> the pre-expert RMSNorm * norm_w into GEMM1's activation image rows (see norm_scatter_kernel)
void moe_norm_scatter(torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor pair_pos, torch::Tensor ximg, int64_t bs) {
  norm_scatter_kernel<<<(unsigned)bs, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()), (float)eps, pair_pos.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(ximg.data_ptr()));
}
void moe_gather_wg(torch::Tensor x16, torch::Tensor sorted_ids, torch::Tensor n_post, torch::Tensor ximg, int64_t num_pairs, int64_t max_blocks) {
  gather_img<<<dim3(max_blocks, KB_TOTAL / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const act_t*>(x16.data_ptr()), sorted_ids.data_ptr<int>(), n_post.data_ptr<int>(), reinterpret_cast<uint8_t*>(ximg.data_ptr()),
      (int)num_pairs);
}
#endif  // MOE_PROBE
'''
# WG_SRC>>
N_EXPERTS = 256
TOP_K = 8
LOCAL = 32
H = 4096
POST_NORM_EPS = 1e-8
KB = H // 64  # k-blocks of 64
WG_BSM = 128  # pair rows of a block of the expert chain (tools/moe_wg.cu)

_WG_DECL = ("void moe_gemm1_wg(torch::Tensor ximg, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids,"
            " torch::Tensor n_post, torch::Tensor inter_img, int64_t num_pairs, int64_t max_blocks);"
            "void moe_gemm2_wg(torch::Tensor inter_img, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids,"
            " torch::Tensor n_post, torch::Tensor y, int64_t num_pairs, int64_t max_blocks);"
            "void moe_route_par2(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts,"
            " torch::Tensor n_post, torch::Tensor pair_pos, int64_t bs, torch::Tensor ls, int64_t max_blocks);"
            "void moe_norm_scatter(torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor pair_pos, torch::Tensor ximg, int64_t bs);"
            "void moe_route_par3(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts,"
            " torch::Tensor n_post, torch::Tensor pair_pos, torch::Tensor block_order, int64_t bs, torch::Tensor ls, int64_t max_blocks);"
            "void moe_gemm1_wg_s(torch::Tensor ximg, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids,"
            " torch::Tensor n_post, torch::Tensor inter_img, int64_t num_pairs, int64_t max_blocks, torch::Tensor block_order);"
            "void moe_gemm2_wg_s(torch::Tensor inter_img, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids, torch::Tensor expert_ids,"
            " torch::Tensor n_post, torch::Tensor y, int64_t num_pairs, int64_t max_blocks, torch::Tensor block_order);")
_WG = None
WG_FLAGS = ["-DMOE_L2=1"]  # the nibble bytes of the weight tiles are in layout 2 (_L2_LUT)


def _wg_ext():
    global _WG
    if _WG is None:
        import hashlib

        from torch.utils.cpp_extension import load_inline

        flags = os.environ.get("OKC_MOE_FLAGS", "").split() + list(WG_FLAGS)
        tag = hashlib.md5((_WG_SRC + _WG_DECL + " ".join(flags)).encode()).hexdigest()[:8]
        _WG = load_inline(name="okc_moe_wg_" + tag, cpp_sources=_WG_DECL, cuda_sources=_WG_SRC,
                          functions=["moe_gemm1_wg", "moe_gemm2_wg", "moe_route_par2", "moe_norm_scatter", "moe_route_par3", "moe_gemm1_wg_s", "moe_gemm2_wg_s"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags, verbose=os.environ.get("OKC_VERBOSE") == "1")
    return _WG


# Layout 2 of the nibble bytes (tools/moe_wg.cu under MOE_L2): the bits of every byte of a tile's nibbles are permuted by _L2_LUT so that the dequantization needs 5 integer
# ops per word instead of 7. Lossless (a bijection of the byte values), bit-identical results.
def _l2_byte_lut() -> torch.Tensor:
    b = torch.arange(256, dtype=torch.int32)
    lo, hi = b & 15, b >> 4
    bit = lambda v, i: (v >> i) & 1  # noqa: E731
    out = (bit(lo, 3) << 7) | (bit(lo, 2) << 4) | (bit(lo, 1) << 3) | (bit(lo, 0) << 2) | (bit(hi, 3) << 5) | (bit(hi, 2) << 6) | (bit(hi, 1) << 1) | bit(hi, 0)
    return out.to(torch.uint8)


_L2_LUT = _l2_byte_lut()


def _pack_matrix(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """One expert: packed E2M1 uint8 [R, K/2] + E4M3 scales [R, K/16] -> uint8 [R/16, K/64, 576] tiles.
    Tile = 512 bytes of nibbles (lane l = 4g + t owns 16 bytes: 4 k16-steps x u32 holding 8 nibbles
    nibble j = (row g + 8 (j & 1), k [2t, 2t+1, 2t+8, 2t+9][j >> 1])) + 64 bytes of scales ([g][step][row g, row g+8]); the nibble bytes in layout 2."""
    dev = w.device
    rows, kdim = w.shape[0], w.shape[1] * 2
    nb, kb = rows // 16, kdim // 64
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(nb, 16, kb, 4, 16)  # element 2i = low nibble
    g = torch.arange(8, device=dev)
    t = torch.arange(4, device=dev)
    j = torch.arange(8, device=dev)
    row = (8 * (j % 2))[None, None, :] + g[:, None, None]                               # [8, 1, 8]
    kk = torch.tensor([0, 1, 8, 9], device=dev)[j // 2][None, None, :] + 2 * t[None, :, None]  # [1, 4, 8]
    vals = nib[:, row, :, :, kk].to(torch.int32)  # [8 (g), 4 (t), 8 (j), nb, kb, 4 (step)]
    words = vals[:, :, 0]
    for jj in range(1, 8):
        words = words | (vals[:, :, jj] << (4 * jj))
    words = words.permute(2, 3, 0, 1, 4).reshape(nb, kb, 128).contiguous().view(torch.uint8).reshape(nb, kb, 512)
    words = _L2_LUT.to(dev)[words.long()]
    scales = sf.view(torch.uint8).reshape(nb, 2, 8, kb, 4).permute(0, 3, 2, 4, 1).reshape(nb, kb, 64)  # [g][step][row g, row g+8]
    return torch.cat([words, scales], dim=-1).contiguous()


def _to_layout(packed: torch.Tensor, g: int) -> torch.Tensor:
    """[E, g * 256 feature tiles, 64 k-blocks, 576] -> [E, 32 groups of 8 tiles, 64 k-blocks, 8 tiles, g, 576] (gate then up for g = 2):
    everything a CTA needs for one k-block is contiguous."""
    return packed.view(packed.shape[0], g, 32, 8, KB, 576).permute(0, 2, 4, 3, 1, 5).contiguous()


@triton.jit
def _post_norm_sum_kernel(x_ptr, w_ptr, s_ptr, out_ptr, ids_ptr, TOPK: tl.constexpr, H: tl.constexpr, eps,
                          BLOCK_H: tl.constexpr, PDLK: tl.constexpr):
    """Per token: sum over live slots of score * rmsnorm(y * w)."""
    tok = tl.program_id(0)
    if PDLK:
        tl.extra.cuda.gdc_launch_dependents()  # the unpooler behind us may launch and fetch its weights
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if PDLK:
        tl.extra.cuda.gdc_wait()  # y is the second GEMM's output (the scores and slot ids were complete before this grid launched)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        if tl.load(ids_ptr + tok * TOPK + k) >= 0:
            x = tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            y = x * w
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            acc += y * tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _post_norm_sum(y, topk_scores, norm_weight, eps, slot_ids, pdl=False):
    tokens, topk, hidden = y.shape
    out = torch.empty((tokens, hidden), dtype=y.dtype, device=y.device)
    block_h = triton.next_power_of_2(hidden)
    _post_norm_sum_kernel[(tokens,)](y, norm_weight, topk_scores, out, slot_ids, TOPK=topk, H=hidden, eps=eps,
                                     BLOCK_H=block_h, PDLK=pdl, launch_pdl=pdl, num_warps=8 if block_h >= 4096 else 4, num_stages=2)
    return out


def _max_blocks(num_pairs, bsm):
    """Most blocks (of bsm pairs of one expert) any routing of num_pairs pairs can fill, i.e. the rows the GEMM grids launch: no more than one
    block per pair, and once every local expert holds a pair, each further bsm pairs open at most one more."""
    return num_pairs if num_pairs <= LOCAL else LOCAL + (num_pairs - LOCAL) // bsm


SIDE_PRIO = True    # the router branch runs on a high-priority stream
ROUTER_CAT = True   # hi and lo router matrices as ONE GEMM (N = 512) and a sum, not two GEMMs
FA3_TUNE = False   # long prefill chunks: FA3 with 8 KV splits and no GQA packing: -3..5% in isolation, but kernel times inside the layer move by -1.5%..+1.5% (judge profiles): off
FA3_LONG = {"num_splits": 8, "pack_gqa": False}
SNAKE = True        # the persistent GEMM grids deal the tiles in snake order over the blocks sorted by decreasing N (tools/moe_wg.cu tile_rank): 90 -> 96% of the grid busy at 753 / 3012 tokens
SNAKE_MAX_TOKENS = 6000  # (at 16K tokens nearly all blocks are N = 128 and the grid is 99% busy already)
ROUTER_FIRST_MAX = 1536  # up to this many tokens the router GEMM runs ahead of the pooler (alone: the pooler is not slowed by sharing the SMs, the tail of the router branch is hidden)


def wg_alloc(bs, dev):
    """The routing buffers of the expert chain: block lists (moe_route_par2 fills them on the router's stream, beside the pooler), allocated on the layer's stream."""
    num_pairs = bs * TOP_K
    max_blocks = _max_blocks(num_pairs, WG_BSM)
    return {"max_blocks": max_blocks,
            "local_ids": torch.empty((bs, TOP_K), dtype=torch.int32, device=dev),
            "sorted_ids": torch.empty((max_blocks * WG_BSM,), dtype=torch.int32, device=dev),
            "block_experts": torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            "n_post": torch.empty((max_blocks + 1,), dtype=torch.int32, device=dev),
            "pair_pos": torch.empty((num_pairs,), dtype=torch.int32, device=dev),
            "block_order": torch.empty((max_blocks,), dtype=torch.int32, device=dev)}


def wg_route(rt, topk_ids, ls, bs):
    """Block lists for the routing topk_ids [bs, 8] (global expert ids) of the experts ls .. ls + 31 (ls: int32 tensor [1])."""
    if SNAKE and bs <= SNAKE_MAX_TOKENS:
        _wg_ext().moe_route_par3(topk_ids, rt["local_ids"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], rt["pair_pos"], rt["block_order"], bs, ls, rt["max_blocks"])
    else:
        _wg_ext().moe_route_par2(topk_ids, rt["local_ids"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], rt["pair_pos"], bs, ls, rt["max_blocks"])


def forward_wg(x, topk_weights, state, norm_w, pre_norm, rt):
    """The expert chain on wgmma: the pre-expert RMSNorm fused with the scatter of the rows into the swizzled activation images of the blocks, GEMM1 (gate / up,
    SiLU * up fused), GEMM2, post-norm sum. x: the pooler's output [bs, 4096] bf16; rt: wg_alloc() filled by wg_route()."""
    bs = x.shape[0]
    num_pairs = bs * TOP_K
    max_blocks = rt["max_blocks"]
    dev = x.device
    wg = _wg_ext()
    ximg = torch.empty((max_blocks, KB, WG_BSM, 128), dtype=torch.uint8, device=dev)
    inter = torch.empty((max_blocks, KB, WG_BSM, 128), dtype=torch.uint8, device=dev)
    y = torch.empty((num_pairs, H), dtype=torch.bfloat16, device=dev)
    wg.moe_norm_scatter(x, pre_norm[0], pre_norm[1], rt["pair_pos"], ximg, bs)
    if SNAKE and bs <= SNAKE_MAX_TOKENS:
        wg.moe_gemm1_wg_s(ximg, state["w13p"], state["gs13"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], inter, num_pairs, max_blocks, rt["block_order"])
        wg.moe_gemm2_wg_s(inter, state["w2p"], state["gs2"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], y, num_pairs, max_blocks, rt["block_order"])
    else:
        wg.moe_gemm1_wg(ximg, state["w13p"], state["gs13"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], inter, num_pairs, max_blocks)
        wg.moe_gemm2_wg(inter, state["w2p"], state["gs2"], rt["sorted_ids"], rt["block_experts"], rt["n_post"], y, num_pairs, max_blocks)
    return _post_norm_sum(y.view(bs, TOP_K, H), topk_weights, norm_w, POST_NORM_EPS, rt["local_ids"])


@triton.jit
def _qk_prep_kernel(QKV, Q_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, eps, stride_qkv, n_rows,
                    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr):
    """SGLang's fused QK norm (_qk_rms_norm_fwd_kernel with the FP8 KV store) without its "slot 0 is reserved" skip: one (token, head) row per lane; per-head RMS norm of q
    and k, interleaved RoPE (sliding layers), q out as FP8, the final k and the raw v stored as FP8 in the cache row of the token (the same roundings as the baseline's
    norm kernel + .to(FP8) casts + store_cache)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None] & (cols < D)[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)  # rope reads the bf16-rounded row
        partner_cols = cols ^ 1
        xp = tl.load(QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
        sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    x = x.to(QKV.dtype.element_ty).to(tl.float32)  # the baseline's norm kernel stores q and k as bf16, the FP8 casts follow
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)
    x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_v[:, None])
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


QK_FUSED = True  # one Triton kernel for the QK norm, RoPE, the FP8 casts and the cache store (5 launches in the baseline)


def _qk_prep(qkv, positions, cos_sin, k_cache, v_cache, cache_loc, rope, hq=16, hkv=2, d=64):
    """FP8 q [tokens, hq * d]; k and v of the tokens are written into the FP8 caches at cache_loc."""
    tokens = qkv.shape[0]
    q8 = torch.empty((tokens, hq * d), dtype=FP8, device=qkv.device)
    n_rows = tokens * (hq + 2 * hkv)
    block_m, num_warps = (4, 4) if n_rows < 1024 else (8, 4) if n_rows < 8192 else (16, 4) if n_rows < 65536 else (32, 4)
    _qk_prep_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv, q8, positions, cos_sin, k_cache.view(-1, hkv * d), v_cache.view(-1, hkv * d), cache_loc, RMS_EPS, qkv.stride(0), n_rows,
        NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BLOCK_M=block_m, HAS_ROPE=rope, num_warps=num_warps)
    return q8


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
    pre_expert = _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS)
    w13p = _to_layout(torch.stack([_pack_matrix(weights["w13"][e], weights["w13_sf"][e]) for e in range(LOCAL)]), 2)
    w2p = _to_layout(torch.stack([_pack_matrix(weights["w2"][e], weights["w2_sf"][e]) for e in range(LOCAL)]), 1)
    _wg_ext()
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_cat_t": torch.cat((hi.t(), lo.t()), dim=1).contiguous(),  # [8192, 512]: hi | lo, one GEMM instead of two
        "router": router.contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_w": pre_expert._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "w13p": w13p, "w2p": w2p,
        "gs13": weights["w13_gs"][:LOCAL].float().unsqueeze(1).repeat(1, 2).contiguous(),  # [LOCAL, 2]: gate, up
        "gs2": weights["w2_gs"][:LOCAL].float().contiguous(),
        "ls0": torch.zeros(1, dtype=torch.int32, device=device),
        "side_stream": torch.cuda.Stream(device),
        "side_stream_hi": torch.cuda.Stream(device, priority=-1),  # the router branch: its small GEMMs and kernels get the SMs ahead of the pooler's CTAs
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert, pre_expert),
    }
    del freqs
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward (as the baseline).
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    if QK_FUSED and not scaled:
        q8 = _qk_prep(qkv, data["positions"], state["cos_sin"], k_cache, v_cache, data["cache_loc"], bool(cfg["rope_theta"]), hq, hkv, d)
    else:
        if cfg["rope_theta"]:
            q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
        else:
            q, k = state["qk_norm"](qkv)
        v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                    k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                    data["cache_loc"], reserved_skip_index=-1)
        q8 = q.view(tokens, hq, d).to(FP8)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8.view(tokens, hq, d),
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
        **(FA3_LONG if FA3_TUNE and length >= 8192 else {}),
    )
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm(o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    main_stream = torch.cuda.current_stream()
    side_stream = state["side_stream_hi"] if SIDE_PRIO else state["side_stream"]
    rt = wg_alloc(tokens, ffn_input.device)
    router_first = ROUTER_FIRST_MAX >= tokens > ROUTER_FP32_MAX_TOKENS and ROUTER_CAT
    if router_first:  # small batches: the router GEMM alone (13 us) ahead of the pooler, the rest of the router branch beside the pooler; it is hidden behind the pooler's 66 us
        both = torch.mm(ffn_input, state["router_cat_t"], out_dtype=torch.float32)
    side_stream.wait_stream(main_stream)
    with torch.cuda.stream(side_stream):
        if split_router:
            if router_first:
                logits = both[:, :N_EXPERTS] + both[:, N_EXPERTS:]
            elif ROUTER_CAT:
                both = torch.mm(ffn_input, state["router_cat_t"], out_dtype=torch.float32)
                logits = both[:, :N_EXPERTS] + both[:, N_EXPERTS:]
            else:
                logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
                logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        wg_route(rt, topk_ids, data["local_start"], tokens)  # the block lists are built while the pooler is still running
    expert_input = _gemm(ffn_input, dense["pooler"])
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # The pre-expert RMSNorm is fused with the gather of the activation images; the experts take global ids and this GPU's first expert.
    expert_output = forward_wg(expert_input, topk_weights.to(torch.float32).contiguous(), state, state["post_expert_w"],
                               (state["pre_expert_w"], RMS_EPS), rt)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids

# draw 1028b e
