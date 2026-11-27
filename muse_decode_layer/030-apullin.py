# okc: problem=muse_decode_layer
"""decode_layer K41d (main thread) = K41ar + r261 proj_glue-002 (r223's K16: the 16-token pooler at carveout 100, so the 196 KB fused MoE and the router split can land beside its CTAs; host-only; ratchet KEPT: decode 16 +0.46% / +0.41%, headline +0.09% / +0.07%); muse_decode_layer/candidates/r261/ratchet/lanes/proj_glue/keeps/001_proj_glue-002.py.
""" + """decode_layer K41ar (main thread) = K41a + r263 (the T <= 8 pooler's carveout preference: decode 1 54 % = 196 KB so the router and the pooler keep their L1, verify 1 100 %; no device code changed; same-module A/B d1s +0.37 / d1f +0.33 us); muse_decode_layer/candidates/r263/.
""" + """decode_layer K41a (main thread) = K40 + r253 (the large window's release forms: hot / chord phase-1 ready counts as one elected red.release.gpu after a warp / CTA barrier, and two-step hot wgmma batches at G 9-13; bit-identical; r253 H200 gate jobs 004-005: verify 32 -0.6 to -0.8%, headline +0.2%); muse_decode_layer/candidates/r253/.
""" + """decode_layer K40 (main thread) = K39 + r245 lean (O2s: the T = 128 / 256 sliding o as olayer PDL secondaries; O1h: decode 32's o as a PDL secondary; bit-identical, prepare-proven; judge lab 128caad1 +0.23%) + r243 DF (fvn's softmax of tile t under PV(t - 1), bit-identical), purged with r247's purge.py; muse_decode_layer/candidates/k40/.
""" + """decode_layer K39 (main thread) = K38 + r244 E1 + E2 + V1 (the sliding slide kernels' post-wait chain: entry-copy addresses and the RoPE table before the grid wait, verify-1 K / V staging by the placing CTAs; bit-identical; r244 H200 gate job 012: headline +0.32% / +0.39% vs twin, decode 1 +0.9-1.0%, verify 1 +1.1-1.2%); muse_decode_layer/candidates/k39/.
""" + """With r247's purge of provably dead source (template instances the dispatch never selects, the arms only they compiled and the helpers nothing names; every kept kernel SASS-identical: muse_decode_layer/candidates/r247/README.md).
""" + """History before K39, compacted by r247 (newest first; each round's README under muse_decode_layer/candidates/):
K38 = K37 + r238 RF (lg_route's decode-128 hot / chord split re-fit at 1.050). K37 = K36 + r238 AF1 (the chord's
weight words as two 512-B planes, r225's chord-bank permutation in prepare). K36 = K35r + r239 UBM (the large MoE
path's bulk copies by elect.sync under warp-uniform branches). K35r = K35 + r227 (d1s R3wp + d16s R3fp71: the
owner-CTA diet). K35 = K34 + r234 (o pin at m = 256) + r222 (d1f Q4, v1f AF + AA). K34 = K33 + r229 L (evict_first on
the large MoE path's weight copies). K33 = K32 + r228 F (evict_first on the fused MoE's weight copies). K32 = K31 +
r226 TM1 (the fused MoE's DYN decode-16 / 32 phase 1 on four 17,664-B slots). K31 = K30p + r220 A23 (r216's DM 23
chord, R89_DEC = (1, 1, 1, 1), with purge4) + r219 K + J (the T <= 8 pooler and o at the largest shared-memory
carveout). K30 = K29 + r218 (F: flat_combine<true>'s early trigger; U: the verify-1 unpooler's four units in flight).
K29 = K28 + r208 (F2b at the d32s finalize, PW at v16s / v32s). K28 = K27 + r204's five launch edges at batch-1 full
attention (d1fpdl, d1fet4, fvnet4, bulket, ofst4).
""" + """With r217's purge of provably dead source (r198's purge2 re-derived for K28, plus the chord source r199's T1 left
unreferenced; every kept kernel SASS-identical: muse_decode_layer/candidates/r217/README.md, census.md), re-proven for
R89_DEC = (1, 1, 1, 1) by r220's purge4 (muse_decode_layer/candidates/r220/README.md). History
(newest first; each round's README under muse_decode_layer/candidates/ keeps the implementation and proofs):
K27 = K26a + r214 S1P (decode 9-16's fused MoE: r106's activation warp P1 for phase 1's copies only).
K26a = K25r + r200 SPLIT1 (r106's split producer at decode 1). K25r = K25 + r201: r185 / r186 F16 queries of the same
BF16 values (full_flat d16f / d32f; slide paths d1s / v1s) with the F1 fix; d16s keeps K24's E4M3 slide_decode.
K25 = K24 + r199 T1: the chord as lg6_chord (ring barriers once per CTA; cc_unit's consume, bytes and epilogue).
K24 = K23b + r183 riders A (v1f combine proxy fence), B (chord c2 grid wait), C (IEEE K-half merge).
K23b = K22 + r179 kqb2 (persistent K-half workspace). K22 = K21p + r176 coherent PDL loads + r177 staging.
K21p = K20 + r172 deterministic full-verify split tickets + r175 dead-source purge.
K20/K19 = K18cl + r171 route tail + r168 early triggers, router tiling and verify placement.
K18cl = K16 + sliding attention
  derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, Apache-2.0; notice, change list and license text in VJX_CUDA_SRC / the VJX license constant)
with deterministic slot merge, K16 new-K/V arithmetic, residency caps and L2 hints.
Earlier: r111 MoE consume revolutions; r89 lossless word bijections; r93 (codex:
the MIT recipe's 12-bit m32w unpooler at 32 tokens); r86 cuBLASLt proof-backed pins; r68 shared banks;
r60 full-verify combine; r59 slide prefetch; r58 hot experts; r56 query staging; r55 route PDL;
r54 boundaries; r51/r43 lossless projections; r48 native verify; r46 fused MoE; r44 compact cold experts;
r38 nearby fixes; r36 attention; r35 routing; r37 MoE; r34/r33 static scheduling and PDL.
Weights are packed losslessly; dequantization, E4M3 scales, FP32 accumulation, the BF16 SiLU intermediate and the
routed post-expert normalization are preserved. All fallback paths and precisions remain as in the control.
"""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from torch.utils.cpp_extension import load_inline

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
# (layer, tokens) -> (BLOCK_N, BLOCK_K, warps, stages) of _skinny_tc (bf16_v6's, judge-confirmed), else cuBLAS.
SKINNY_CFG = {
    ("qkv_gate", 16): (32, 512, 4, 4),
    ("o", 8): (64, 256, 4, 5), ("o", 16): (64, 256, 4, 5), ("o", 32): (64, 256, 4, 5),  # 5 stages: H200 pack 2
    ("pooler", 8): (32, 512, 4, 4), ("pooler", 16): (32, 512, 4, 4), ("pooler", 32): (32, 256, 4, 5),
}
GEMV_CFG = {8192: (1, 2048, 8, 3), 4096: (1, 1024, 8, 3), 1024: (4, 1024, 4, 1)}  # K -> (BLOCK_N, BLOCK_K, warps, stages)
ROUTER_CUBLAS_MIN_TOKENS = 64  # from here the router is one cuBLAS GEMM over [hi; lo] with FP32 output (dl_v30)
# r55: the 17-32-token router and routing (the pooler shares the SMs with them)
R75_ROUTE_MAX = 16  # r75a: PDL reduce + fused mark at 2..8; r75b (r81 v81b) extends to 16
R55_ROUTE_LO = 32  # r55: the routing changes apply at R55_ROUTE_LO-32 tokens
R55_ROUTER_BK = 128
R55_ROUTER_SPLIT = 16
R55_ROUTE_WARPS = 4
R55_ROUTE_PDL = 1
R55_ROUTE_MARK = 1
R55_ROUTE_FAST = 1
# r261mf: decode 32's router (_router_split_k, block_m 32, BLOCK_K 128: four K tiles per CTA, one CTA per SM) at four
# pipeline stages instead of two. At two, Triton 3.7 / sm_90a keeps one 24 KB tile buffer and waits for every tile
# (LDGSTS, then DEPBAR.LE SB0 0x0 before its LDSMs): four serial HBM round trips per CTA, on the chain router ->
# route8 -> READY that gates the d32 MoE's prologue. At four, the prologue puts tiles 0-2 in flight and the loop waits
# with DEPBAR.LE SB0 0x4 (two tiles still landing while one is consumed): about two round trips. Same tiles, same HMMA
# order (bit-identical partials); 64 registers either way; 72 KB of shared memory (210 KB with sk2's ~136 KB CTA on
# the SM's 228 KB split, where d32's router already lands, r252). Three stages would be exactly 48 KB beside the
# kernel's 1 KB .nv.shared section, below Triton's opt-in threshold (> 49152): four keeps clear of that edge. Decode 16
# keeps two stages: its 20 KB footprint is what lets the router sit beside the 16-token pooler (r168 cB, r124).
R261MF_ROUTER32_STAGES = 4
# rhv (router-hilo-verify1; the official rules, adopted Nov 4): the router's FP32 weights may run as a BF16 hi + lo
# pair with FP32 accumulation at any batch size, as SGLang does above 8 tokens (MuseSpark1xRouter.forward_split2: the
# BF16 hidden states times hi and times lo, FP32 out). So 2-8 tokens (verify 1, decode 8) take the 9-32-token router:
# _router_split_k on router_tiles at block_m 16, split 16, BLOCK_K 128, 4 warps, TRIGGER, then the same r171 route8
# tail on the same [16, T, 256] FP32 partials. It replaces the FP32 _router_fp32_split: 512 CTAs x 114-138 registers,
# two waves beside the T <= 8 pooler (r280), each CTA ~4 dependent load rounds and 8 L1 re-reads of x and w. At M = 8
# it is 128 CTAs (one wave), 50 registers and one 20 KB tile buffer at two stages (Triton 3.7, sm_90a); four stages
# keep three tiles in flight (DEPBAR.LE SB0 0x4) at 64 registers and 60 KB. The weight stream stays 8 MB (hi + lo is
# 4 B per weight, as the FP32 matrix). Its own constant so the lab can run 2 against 4 (decode 16 keeps 2: r168 cB).
RHV_ROUTER8_STAGES = 2
# rhv step 2: with the FP32 router gone at 2-8 tokens, the attention boundary there launches its ROUTER=false
# instance (bnd<16, 64, 2, false, false, false>, already in the r125 build) and stops writing the T x 32 KB FP32
# router copy nothing reads any more; 1 token keeps it for _router_gemv_fp32. 0 restores the copy (gates step 1 alone).
RHV_NO_ROUTER_COPY = 1
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


# ---------------------------------------------------------------- our kernels

BOUNDARY_CLUSTER_MAX = 32  # tokens; r54: H200-measured cluster policy up to here, single-CTA above
# r54: H200-measured cluster sizes (isolated, 1740 MHz, r54 job 004). SGLang's GB300 policy used 16/8/4/2 at
# M<=8/16/32/64; on the H200 c16 beats c4 at M=32 and single-CTA beats c2 at M=64.
BOUNDARY_CLUSTER_R54 = ((8, 16), (16, 8), (32, 16))
MOE_FUSED_MAX = 32  # tokens; the fused MoE kernel up to here (17-32 as virtual-expert slots of <= 16 pairs, MoE v27)
R179_KH = 0x102  # r179: chord phase-2 K-halves (lg_route's kh: S in eighths of a wave | gate << 8)
R261MF_FCTA = 512  # r261mf: the fused MoE's call-counter step (MOE_CUDA_SRC FCTA); every route_ready marker uses it
R261MF_UPD1_WORD = 2 * 3072 + 2 * (8 * 128 * 16 + 8 * 128)  # immutable unpooler pointer, beyond both tagged buffers
MOE_LARGE_MIN = 33  # the large-batch path from here (at 32 tokens Marlin measured slightly faster in this layer)
MOE_LARGE_MAX = 384  # the large path's token blocks: at most 4 x 96 tokens per expert
R68_BANKS = 2  # r68: the fused MoE's conflict-free shared-memory placement (BANKS in its source); see _r68_block_perm
R89_DEC = (1, 1, 1, 1)  # r216: chord pair-15 (was (1, 2, 1, 1) in dl_v128); dl_v96a: fused pair-15 on (r89's mb1: fused G1 x1.092, G2 x1.047); was (1, 2, 1, 0) in dl_v95 # r89: decode per consumer (hot, chord, chord scale pairs, fused): 0 today, 1 pair-15, 2 XOR-8; pairs 0 / 1. Drives the -DR89_* flags and _r89_repack (see _moe_prepare)
NCTA = 128
I = D_EXPERT
H = D_EXPERT

ATTN_CUDA_SRC = r"""
constexpr bool R177_S = true, R177_P = true, R177_L = true;
constexpr int R243_MODE = 2;
constexpr bool R185_QF16 = true;
constexpr bool R186_QF16_DECODE = true, R186_QF16_SLIDE2 = true, R186_QF16_ONE = true, R186_QF16_A35 = true;
constexpr bool R201_QF16_D16S = false;
constexpr bool R244_E1 = 1, R244_E2 = 1, R244_V1 = 1;
constexpr int R227_D1S_LOC = 1, R227_D1S_DIRECT = 2;
constexpr int R227_D16S_LOC = 2, R227_D16S_WARP = 1, R227_D16S_DIRECT = 2, R227_D16S_C71 = 1;
constexpr bool R261AS_A37 = true;

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace {
namespace cg = cooperative_groups;
using bf16 = __nv_bfloat16;
constexpr int D = 64, G = 8, LOCAL_STRIDE = 68, P_SHIFT = 8;

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fm_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fm_div(float a, float b) {
  float y;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float fm_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fm_sig(float g) { return fm_rcp(1.f + exp2_fast(-1.4426950408889634f * g)); }
template<int W> __device__ __forceinline__ float sum_group(float x) {
  #pragma unroll
  for (int s = W / 2; s; s >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, s);
  return x;
}
template<int W> __device__ __forceinline__ float max_group(float x) {
  #pragma unroll
  for (int s = W / 2; s; s >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
  return x;
}
__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void rope_sincos(float angle, float* sn, float* cs) {
  if (fabsf(angle) > 4194304.f) {
    sincosf(angle, sn, cs);
    return;
  }
  const int quadrant = __float2int_rn(angle * 0.63661977236758134308f);
  const float q = float(quadrant);
  float r = fmaf(q, -1.57079625129699707031f, angle);
  r = fmaf(q, -7.54978941586159635335e-8f, r);
  r = fmaf(q, -5.39030252995776476554e-15f, r);
  float s, c;
  __sincosf(r, &s, &c);
  switch (quadrant & 3) {
    case 0: *sn = s;  *cs = c;  break;
    case 1: *sn = c;  *cs = -s; break;
    case 2: *sn = -s; *cs = -c; break;
    default: *sn = -c; *cs = s;
  }
}
__device__ __forceinline__ uint8_t fp8(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(packed) : "f"(x));
  return uint8_t(packed);
}
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ uint32_t f16_pair(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t fp8x2_f16_lo(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t fp8x2_f16_hi(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi; }" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(a), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
// r166 (C): drop a consumed scratch line from L2 without its DRAM write-back (discard.global.L2: the 128 bytes read
__device__ __forceinline__ void r166_discard(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
__device__ __forceinline__ float2 load2(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
               : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float4 load4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void finish_warp(const float* partial, const float* stats,
    const bf16* qkv, bf16* out, float vscale, int row, int hq, int hkv,
    int splits, int xstride) {
  const int lane = threadIdx.x & 31, d = (lane & 15) * 4;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  float2 st0 = make_float2(-INFINITY, 0.f), st1 = st0;
  if (lane < splits) st0 = load2(st + lane * 2);
  if (lane + 32 < splits) st1 = load2(st + (lane + 32) * 2);
  const float m = max_group<32>(fmaxf(st0.x, st1.x));
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float denom = 0.f;
  #pragma unroll 4
  for (int base = 0; base < splits; base += 2) {
    const int s = base + lane / 16;
    const float ms = __shfl_sync(0xffffffffu, base < 32 ? st0.x : st1.x, s & 31);
    const float ls = __shfl_sync(0xffffffffu, base < 32 ? st0.y : st1.y, s & 31);
    const float w = s < splits && ls > 0.f ? exp2_fast(ms - m) : 0.f;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (s < splits) v = load4(pv + s * D + d);
    a.x = fmaf(w, v.x, a.x); a.y = fmaf(w, v.y, a.y);
    a.z = fmaf(w, v.z, a.z); a.w = fmaf(w, v.w, a.w);
    denom = fmaf(w, ls, denom);
  }
  a.x += __shfl_xor_sync(0xffffffffu, a.x, 16);
  a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
  a.z += __shfl_xor_sync(0xffffffffu, a.z, 16);
  a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
  denom += __shfl_xor_sync(0xffffffffu, denom, 16);
  const float scale = vscale / denom;
  a.x = round_bf16(a.x * scale); a.y = round_bf16(a.y * scale);
  a.z = round_bf16(a.z * scale); a.w = round_bf16(a.w * scale);
  const float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  const float inv = rsqrtf(sum_group<16>(sq) * (1.f / D) + 1e-5f);
  const bf16* gate = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D;
  if (lane < 16) {
    const bf16* g = gate + d;
    bf16* dst = out + int64_t(row) * D + d;
    dst[0] = __float2bfloat16_rn(a.x * inv / (1.f + __expf(-__bfloat162float(g[0]))));
    dst[1] = __float2bfloat16_rn(a.y * inv / (1.f + __expf(-__bfloat162float(g[1]))));
    dst[2] = __float2bfloat16_rn(a.z * inv / (1.f + __expf(-__bfloat162float(g[2]))));
    dst[3] = __float2bfloat16_rn(a.w * inv / (1.f + __expf(-__bfloat162float(g[3]))));
  }
}


template<int ROWS> __device__ __forceinline__ void full_qk(
    float (&c)[2 * ROWS], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (ROWS == 2) {} else {
    float pad0 = 0.f, pad1 = 0.f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(pad0), "+f"(pad1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}

template<int ROWS> __device__ __forceinline__ void r186_qk(
    float (&c)[2 * ROWS], const uint32_t (&a)[4 * ROWS], uint32_t b0, uint32_t b1) {
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t k = h ? b1 : b0, kl = fp8x2_f16_lo(k), kh = fp8x2_f16_hi(k);
    if constexpr (ROWS == 2) {
      asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[4 * h]), "r"(a[4 * h + 1]), "r"(a[4 * h + 2]), "r"(a[4 * h + 3]), "r"(kl), "r"(kh));
    } else {
      float pad0 = 0.f, pad1 = 0.f;
      asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(pad0), "+f"(pad1)
        : "r"(a[2 * h]), "r"(0u), "r"(a[2 * h + 1]), "r"(0u), "r"(kl), "r"(kh));
    }
  }
}

template<int ROWS> __device__ __forceinline__ void full_pv16(
    float (&c)[2 * ROWS], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (ROWS == 2) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    float pad0 = 0.f, pad1 = 0.f;
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(pad0), "+f"(pad1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ int pair_at(int row, int col) {
  return row * (2 * D) + (col ^ ((row & 7) * 16));
}

__device__ __forceinline__ void init_arrival(uint64_t* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.init.shared.b64 [%0], 256;" :: "r"(a) : "memory");
}
__device__ __forceinline__ void copy_arrive(uint64_t* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("cp.async.mbarrier.arrive.noinc.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void wait_arrival(uint64_t* p, unsigned phase) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  unsigned ready;
  do {
    asm volatile("{ .reg .pred done; "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%1], %2; "
                 "selp.u32 %0, 1, 0, done; }"
                 : "=r"(ready) : "r"(a), "r"(phase) : "memory");
  } while (!ready);
}
__device__ __forceinline__ uint32_t r148_su(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void r148_init(uint64_t* m, int bytes) {
  uint32_t b = r148_su(m);
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void r148_push(float* slot, int dst, uint64_t* mbx, float v0, float v1, float mm, float ll, int lane) {
  uint32_t rem, mb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(r148_su(slot)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mb) : "r"(r148_su(mbx)), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + lane * 4), "f"(v0), "r"(mb) : "memory");
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + (lane + 32) * 4), "f"(v1), "r"(mb) : "memory");
  if (lane == 0) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + D * 4), "f"(mm), "r"(mb) : "memory");
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + (D + 1) * 4), "f"(ll), "r"(mb) : "memory");
  }
}
__device__ __forceinline__ void r261as_push2(float* slot, int dst, uint64_t* mbx, float v0, float v1, float mm, float ll, int lane) {
  uint32_t rem, mb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(r148_su(slot)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mb) : "r"(r148_su(mbx)), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(rem + lane * 8), "f"(v0), "f"(v1), "r"(mb) : "memory");
  if (lane == 0)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(rem + D * 4), "f"(mm), "f"(ll), "r"(mb) : "memory");
}
__device__ __forceinline__ void r148_wait(uint64_t* mbox) {
  uint32_t b = r148_su(mbox), ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
  if (!ok) {
    uint64_t t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
      if (ok) break;
      uint64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > 20000000ull) __trap();
    } while (!ok);
  }
}
__device__ __forceinline__ void r227_loc_copy(int64_t* dst, const int64_t* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src)
               : "memory");
}

template<int L, int N, int R> struct FullShared {
  static constexpr int RING = R;
  union alignas(128) Arena {
    struct Tiles {
      alignas(16) uint8_t k[RING][N][2 * D];
      alignas(16) uint8_t v[RING + 1][N][2 * D];
    } tiles;
    float local[8][16][LOCAL_STRIDE];
  } arena;
  alignas(16) uint32_t qfrag[L == 8 ? 8 : 1][2][4][32];
  alignas(8) uint64_t ready[RING];
  float meta[8][16][2];
  alignas(16) int idx[2 * RING][N];
  alignas(16) uint8_t nk[2][D];
  alignas(16) uint8_t nv[2][D];
};

__device__ __forceinline__ void copy4(void* dst, const void* src, bool valid) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(a), "l"(src), "r"(valid ? 4 : 0) : "memory");
}

template<int L, int N, int PAGE, int R>
__device__ __forceinline__ void full_idx(FullShared<L, N, R>& sh, int u, const int* pt, int begin, int end, int page) {
  constexpr int IR = 2 * FullShared<L, N, R>::RING;
  for (int t = threadIdx.x; t < N; t += blockDim.x) {
    const int p = begin + t;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    copy4(&sh.idx[u % IR][t], pt + e, p < end);
  }
}

template<int L, int N, int PAGE, int R>
__device__ __forceinline__ void full_gather(FullShared<L, N, R>& sh, int slot, int u,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int begin, int end, int hkv, int pair, int page) {
  constexpr int RING = FullShared<L, N, R>::RING, IR = 2 * RING;
  const int tid = threadIdx.x, lane = tid & 31;
  full_idx<L, N, PAGE, R>(sh, u + RING, pt, begin + RING * N, end, page);
  #pragma unroll
  for (int t = tid / 8; t < N; t += 32) {
    const int p = begin + t, sector = lane & 7, col = sector * 16;
    const bool valid = p < end;
    const int entry = sh.idx[u % IR][t];
    int row;
    if constexpr (PAGE == 1) {}
    else if constexpr (PAGE == 64) row = entry * 64 + (p & 63);
    else row = entry * page + p % page;
    const int64_t off = (int64_t(row) * hkv + pair * 2) * D + col;
    copy16(&sh.arena.tiles.k[slot][0][0] + pair_at(t, col), kc + off, valid);
    copy16(&sh.arena.tiles.v[u % (RING + 1)][0][0] + pair_at(t, col), vc + off, valid);
  }
  copy_arrive(sh.ready + slot);
}

template<int L, int N, int PAGE, int R, bool FUSE, bool PDL = false>
__global__ __launch_bounds__(256, L == 1 ? 3 : 2) void full_split(
    const uint8_t* __restrict__ q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page,
    int table_stride, float sm_scale, const bf16* qkv, const int64_t* __restrict__ loc,
    const float* __restrict__ vsc, int xstride) {
  static_assert(!FUSE || L == 1, "fused preparation is decode-only");
  static_assert(N == 32 || (N == 64 && L == 1), "32-key tiles, or 64 at decode");
  constexpr int PARTS = L == 1 ? 2 : 1, COLPARTS = L == 1 ? 2 : 1;
  constexpr int KN = N / PARTS, SN = KN / 8, NC = 8 / COLPARTS;
  constexpr int ROWS = L == 1 ? 1 : 2, RING = FullShared<L, N, R>::RING;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, qr = L == 1 ? 0 : (warp % 4) * 16;
  const int key0 = L == 1 ? ((warp % 4) / COLPARTS) * KN : 0;
  const int column0 = L == 1 ? (warp % COLPARTS) * (D / COLPARTS) : 0;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  for (int i = tid; i < RING * N; i += blockDim.x) {
    const int p = begin + i;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    sh.idx[(i / N) % (2 * RING)][i % N] = p < end ? pt[e] : 0;
  }
  bool early = false;
  if constexpr (PDL) {
    __syncthreads();
    early = begin + N <= min(end, len - 1);
    if (early)
      full_gather<L, N, PAGE, R>(sh, 0, 0, kc, vc, pt, begin, end, hkv, pair, page);
    cudaGridDependencySynchronize();
  }
  int query_pos[ROWS];
  uint32_t qfrag[2][4] = {};
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) {
    const int j = qr / G + rr, head = (pair * 2 + kh) * G + lane / 4;
    query_pos[rr] = int(positions[int64_t(b) * L + j]);
    if constexpr (FUSE) {
      const bf16* src = qkv + (int64_t(b) * L + j) * xstride + head * D + (lane & 3) * 4;
      float x[16], sq = 0.f;
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + z * 16);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[z * 4] = __low2float(lo); x[z * 4 + 1] = __high2float(lo);
        x[z * 4 + 2] = __low2float(hi); x[z * 4 + 3] = __high2float(hi);
        #pragma unroll
        for (int e = 0; e < 4; ++e) sq = fmaf(x[z * 4 + e], x[z * 4 + e], sq);
      }
      const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        uint32_t packed = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) packed |= uint32_t(fp8(round_bf16(x[z * 4 + e] * inv))) << (8 * e);
        qfrag[z / 2][(z % 2) * 2 + rr] = packed;
      }
    }
  }
  const int p_new = query_pos[0];
  const bool owner = FUSE && p_new >= begin && p_new < end;
  if (owner && warp < 4) {
    const int h = warp & 1, kvh = pair * 2 + h;
    const int64_t tok = int64_t(b) * L;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        qkv + tok * xstride + (hq + (warp < 2 ? 0 : hkv) + kvh) * D + 2 * lane);
    float a = __low2float(x2), c = __high2float(x2);
    uint16_t packed;
    if (warp < 2) {
      const float inv = rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
      const float ki = 1.f / *ks;
      packed = uint16_t(fp8(round_bf16(a * inv) * ki)) | (uint16_t(fp8(round_bf16(c * inv) * ki)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nk[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(kc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    } else {
      const float vi = 1.f / *vsc;
      packed = uint16_t(fp8(a * vi)) | (uint16_t(fp8(c * vi)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nv[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(vc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    }
  }
  __syncthreads();
  float maxima[ROWS], sums[ROWS] = {};
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) maxima[rr] = -INFINITY;
  float acc[NC][2 * ROWS] = {};
  #pragma unroll
  for (int s = 0; s < RING; ++s)
    if (begin + s * N < end && !(PDL && early && s == 0))
      full_gather<L, N, PAGE, R>(sh, s, s, kc, vc, pt, begin + s * N, end, hkv, pair, page);
  for (int base = begin, tile = 0; base < end; base += N, ++tile) {
    const int slot = tile % RING, vslot = tile % (RING + 1);
    wait_arrival(sh.ready + slot, unsigned((tile / RING) & 1));
    if (owner && p_new >= base && p_new < base + N) {
      if (tid < 16) {
        const int t = p_new - base, h = (tid >> 2) & 1, c = tid & 3;
        uint8_t* dst = tid < 8 ? &sh.arena.tiles.k[slot][0][0] : &sh.arena.tiles.v[vslot][0][0];
        const uint8_t* src = tid < 8 ? &sh.nk[h][c * 16] : &sh.nv[h][c * 16];
        *reinterpret_cast<uint4*>(dst + pair_at(t, h * D + c * 16)) = *reinterpret_cast<const uint4*>(src);
      }
      __syncthreads();
    }
    float scores[SN][2 * ROWS] = {};
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t qa[4];
      #pragma unroll
      for (int f = 0; f < 4; ++f) {
        if constexpr (L == 8) {}
        else qa[f] = qfrag[kb][f];
      }
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        const int t = key0 + nb * 8 + lane / 4;
        const int col = kh * D + kb * 32 + (lane & 3) * 4;
        const uint8_t* k = &sh.arena.tiles.k[slot][0][0];
        const uint32_t k0 = *reinterpret_cast<const uint32_t*>(k + pair_at(t, col));
        const uint32_t k1 = *reinterpret_cast<const uint32_t*>(k + pair_at(t, col + 16));
        full_qk<ROWS>(scores[nb], qa, k0, k1);
      }
    }
    __syncthreads();
    if (base + RING * N < end)
      full_gather<L, N, PAGE, R>(sh, slot, tile + RING, kc, vc, pt, base + RING * N, end, hkv, pair, page);
    #pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + key0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= query_pos[rr] ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = maxima[rr] != -INFINITY ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = (m == -INFINITY ? 0.f : m) - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      if constexpr (L == 1 && N == 64)
        {}
      else
        sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < NC; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int kb = 0; kb < KN / 16; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      const int t = key0 + kb * 16 + (lane & 15);
      #pragma unroll
      for (int cc = 0; cc < NC / 4; ++cc) {
        const int chunk = kh * 4 + column0 / 16 + cc * 2 + (lane >> 4);
        uint32_t r[4];
        ldsm_x4_trans(r, vt + pair_at(t, chunk * 16));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
          const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
          full_pv16<ROWS>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
          full_pv16<ROWS>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) {
    const int r = lane / 4 + rr * 8;
    #pragma unroll
    for (int c = 0; c < NC / 2; ++c) {
      const int d = column0 + c * 16 + (lane & 3) * 4;
      sh.arena.local[warp][r][d] = acc[2 * c][rr * 2];
      sh.arena.local[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
      sh.arena.local[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
      sh.arena.local[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
    }
    float denom = sums[rr];
    if ((lane & 3) == 0) {
      sh.meta[warp][r][0] = maxima[rr];
      sh.meta[warp][r][1] = denom;
    }
  }
  __syncthreads();
  for (int r = warp; r < 2 * L * G; r += 8) {
    const int h = r / (L * G), lr = r % (L * G);
    const int w0 = h * 4 + (L == 1 ? 0 : lr / 16), sr = lr % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < PARTS; ++p) m = fmaxf(m, sh.meta[w0 + p * COLPARTS][sr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < PARTS; ++p) {
      const int w = w0 + p * COLPARTS;
      const float ls = sh.meta[w][sr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w][sr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w][sr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w + COLPARTS - 1][sr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = (b * L + lr / G) * hq + (pair * 2 + h) * G + lr % G;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
}

__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movm_trans(uint32_t x) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ int dec_perm(int g) { return ((g & 1) << 2) | (g >> 1); }

template<int PAGE>
__device__ __forceinline__ int dec_entry(const int* pt, int p, int end, int page) {
  const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
  return p < end ? __ldg(pt + e) : 0;
}
template<int PAGE>
__device__ __forceinline__ int dec_row(int entry, int p, int page) {
  if constexpr (PAGE == 1) return entry;
  else if constexpr (PAGE == 64) return entry * 64 + (p & 63);
  else return entry * page + p % page;
}
template<int PAGE, int R>
__device__ __forceinline__ void dec_gather(FullShared<1, 64, R>& sh, int kslot, int vslot, int e0, int e1,
    const uint8_t* kbase, int64_t vdelta, int p0, int end, int rstride, int page, int soff) {
  const int p1 = p0 + 32;
  const uint8_t* k0 = kbase + int64_t(dec_row<PAGE>(e0, p0, page)) * rstride;
  const uint8_t* k1 = kbase + int64_t(dec_row<PAGE>(e1, p1, page)) * rstride;
  uint8_t* kd = &sh.arena.tiles.k[kslot][0][0] + soff;
  uint8_t* vd = &sh.arena.tiles.v[vslot][0][0] + soff;
  copy16(kd, k0, p0 < end);
  copy16(vd, k0 + vdelta, p0 < end);
  copy16(kd + 32 * 2 * D, k1, p1 < end);
  copy16(vd + 32 * 2 * D, k1 + vdelta, p1 < end);
  copy_arrive(sh.ready + kslot);
}

template<int PAGE, int R, bool PDL = false>
__global__ __launch_bounds__(256, 3) void full_dec(
    const uint8_t* q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale) {
  constexpr int L = 1, N = 64, RING = R;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  bool dec_early = false;
  if constexpr (PDL) {
    __syncthreads();
    dec_early = begin + N <= min(end, len - 1);
  }
  const int query_pos = int(positions[b]);

  int e0, e1;
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, t0 = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  const int* ptn = pt + begin + t0;
  if constexpr (PDL) {
    if (dec_early) {
      int pe0, pe1;
      if constexpr (PAGE == 1) {
        pe0 = __ldg(ptn); pe1 = __ldg(ptn + 32);
      } else {
        pe0 = dec_entry<PAGE>(pt, begin + t0, end, page);
        pe1 = dec_entry<PAGE>(pt, begin + t0 + 32, end, page);
      }
      dec_gather<PAGE, R>(sh, 0, 0, pe0, pe1, kbase, vdelta, begin + t0, end, rstride, page, soff);
    }
    cudaGridDependencySynchronize();
  }
  uint32_t qb[4][2];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(q + (int64_t(b) * hq + (pair * 2 + kh) * G + g) * D + t4 * 16);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      qb[j][0] = fp8x2_f16_lo(w[j]);
      qb[j][1] = fp8x2_f16_hi(w[j]);
    }
  }
  __syncthreads();
  {
    int pe[RING + 1][2];
    #pragma unroll
    for (int s = 0; s <= RING; ++s) {
      if constexpr (PAGE == 1) {
        pe[s][0] = begin + s * N + t0 < end ? __ldg(ptn + s * N) : 0;
        pe[s][1] = begin + s * N + t0 + 32 < end ? __ldg(ptn + s * N + 32) : 0;
      } else {
        pe[s][0] = dec_entry<PAGE>(pt, begin + s * N + t0, end, page);
        pe[s][1] = dec_entry<PAGE>(pt, begin + s * N + t0 + 32, end, page);
      }
    }
    #pragma unroll
    for (int s = 0; s < RING; ++s)
      if (begin + s * N < end && !(PDL && dec_early && s == 0))
        dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
    e0 = pe[RING][0]; e1 = pe[RING][1];
    ptn += (RING + 1) * N;
  }
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  float acc[4][4] = {};
  float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
  float bias0 = INFINITY, bias1 = INFINITY;
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  for (int base = begin; base < end; base += N) {
    wait_arrival(sh.ready + slot, phase);
    const uint8_t* kt = &sh.arena.tiles.k[slot][0][0];
    const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
    const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
    float s[4] = {};
    {
      const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                qb[j][0], qb[j][1]);
    }
    __syncthreads();
    if (base + RING * N < end) {
      const int q0 = base + (RING + 1) * N + t0;
      int n0, n1;
      if constexpr (PAGE == 1) {
        n0 = q0 < end ? __ldg(ptn) : 0;
        n1 = q0 + 32 < end ? __ldg(ptn + 32) : 0;
        ptn += N;
      } else {
        n0 = dec_entry<PAGE>(pt, q0, end, page);
        n1 = dec_entry<PAGE>(pt, q0 + 32, end, page);
      }
      dec_gather<PAGE, R>(sh, slot, gvslot, e0, e1, kbase, vdelta, base + RING * N + t0, end, rstride, page, soff);
      e0 = n0; e1 = n1;
    }
    float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
    float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
    if (base + N > end || base + N - 1 > query_pos) {
      if (base + kr0 >= end || base + kr0 > query_pos) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
      if (base + kr1 >= end || base + kr1 > query_pos) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
    }
    if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
      float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
      }
      const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
      const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
      const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[c][0] *= a0; acc[c][2] *= a0;
        acc[c][1] *= a1; acc[c][3] *= a1;
      }
      sum0 *= a0; sum1 *= a1;
      mref0 = n0; mref1 = n1;
      bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
      bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
      x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
      x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
      x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
      x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
    }
    const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
    sum0 += p0 + p2; sum1 += p1 + p3;
    const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
      }
    }
    if (++slot == RING) { slot = 0; phase ^= 1u; }
    if (++vslot == RING + 1) vslot = 0;
    if (++gvslot == RING + 1) gvslot = 0;
  }
  __syncthreads();
  #pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
  }
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4][c * 16 + 2 * g]) = make_float2(acc[c][0], acc[c][2]);
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4 + 1][c * 16 + 2 * g]) = make_float2(acc[c][1], acc[c][3]);
  }
  if (g == 0) {
    sh.meta[warp][2 * t4][0] = mref0;
    sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
    sh.meta[warp][2 * t4 + 1][0] = mref1;
    sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
  }
  __syncthreads();
  for (int r = warp; r < 2 * G; r += 8) {
    const int h = r / G, lr = r % G, w0 = h * 4;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ls = sh.meta[w0 + p][lr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w0 + p][lr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w0 + p][lr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = b * hq + (pair * 2 + h) * G + lr;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}

__device__ __forceinline__ void r222_bf16x2(float& a, float& c) {
  const uint32_t p = bf16_pair(a, c);
  a = __uint_as_float(p << 16); c = __uint_as_float(p & 0xffff0000u);
}
__device__ __forceinline__ uint16_t r222_e4m3x2(float lo, float hi) {
  uint16_t p;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p) : "f"(lo), "f"(hi));
  return p;
}
__device__ __forceinline__ float fm_rcp_nr(float x) {
  const float r = fm_rcp(x);
  return fmaf(r, fmaf(-x, r, 1.f), r);
}
template<int PAGE, int R, bool PDL = false, bool FUSE = false>
__global__ __launch_bounds__(256, 3) void full_dec_fused(
    const uint8_t* q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale,
    const bf16* qkv = nullptr, const int64_t* loc = nullptr, const float* vsc = nullptr, int xstride = 0) {
  constexpr int L = 1, N = 64, RING = R, EARLY = 1;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  __syncthreads();
  const int query_pos = int(positions[b]);

  int e0, e1;
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, t0 = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  const int* ptn = pt + begin + t0;
  int pe[RING + 1][2];
  #pragma unroll
  for (int s = 0; s <= RING; ++s) {
    if constexpr (PAGE == 1) {
      pe[s][0] = begin + s * N + t0 < end ? __ldg(ptn + s * N) : 0;
      pe[s][1] = begin + s * N + t0 + 32 < end ? __ldg(ptn + s * N + 32) : 0;
    }
  }
  #pragma unroll
  for (int s = 0; s < EARLY; ++s)
    if (PDL && begin + (s + 1) * N <= min(end, len - 1))
      dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
  if constexpr (PDL) cudaGridDependencySynchronize();
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
  uint2 r222_qraw[4];
  if constexpr (FUSE) {
    const bf16* src = qkv + int64_t(b) * xstride + ((pair * 2 + kh) * G + g) * D + t4 * 4;
    #pragma unroll
    for (int z = 0; z < 4; ++z) r222_qraw[z] = *reinterpret_cast<const uint2*>(src + z * 16);
  }
  #pragma unroll
  for (int s = 0; s < RING; ++s)
    if (begin + s * N < end && !(PDL && s < EARLY && begin + (s + 1) * N <= min(end, len - 1)))
      dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
  e0 = pe[RING][0]; e1 = pe[RING][1];
  ptn += (RING + 1) * N;
    if constexpr (FUSE) {
      float x[16], sq = 0.f;
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint2 raw = r222_qraw[z];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[z * 4] = __low2float(lo); x[z * 4 + 1] = __high2float(lo);
        x[z * 4 + 2] = __low2float(hi); x[z * 4 + 3] = __high2float(hi);
        #pragma unroll
        for (int e = 0; e < 4; ++e) sq = fmaf(x[z * 4 + e], x[z * 4 + e], sq);
      }
      const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
      const int z = warp & 3;
      float xz[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) xz[e] = z == 0 ? x[e] : z == 1 ? x[4 + e] : z == 2 ? x[8 + e] : x[12 + e];
      float y0 = xz[0] * inv, y1 = xz[1] * inv, y2 = xz[2] * inv, y3 = xz[3] * inv;
      r222_bf16x2(y0, y1); r222_bf16x2(y2, y3);
      const uint32_t packed = uint32_t(r222_e4m3x2(y0, y1)) | (uint32_t(r222_e4m3x2(y2, y3)) << 16);
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sh.qfrag) +
        (kh * G + g) * D + z * 16 + t4 * 4) = packed;
    }
  const bool owner = FUSE && query_pos >= begin && query_pos < end;
  if (owner && warp < 4) {
    const int h = warp & 1, kvh = pair * 2 + h;
    const int64_t tok = int64_t(b);
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        qkv + tok * xstride + (hq + (warp < 2 ? 0 : hkv) + kvh) * D + 2 * lane);
    float a = __low2float(x2), c = __high2float(x2);
    uint16_t packed;
    if (warp < 2) {
      const float inv = rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
      const float ki = fm_rcp_nr(*ks);
      packed = uint16_t(fp8(round_bf16(a * inv) * ki)) | (uint16_t(fp8(round_bf16(c * inv) * ki)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nk[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(kc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    } else {
      const float vi = fm_rcp_nr(*vsc);
      packed = uint16_t(fp8(a * vi)) | (uint16_t(fp8(c * vi)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nv[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(vc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    }
  }
  if constexpr (FUSE) asm volatile("{ .reg .pred h0; setp.eq.u32 h0, %0, 0; @h0 bar.sync 1, 128; @!h0 bar.sync 2, 128; }" :: "r"(kh) : "memory");
  uint32_t qb[4][2];
  {
    const uint8_t* qs = FUSE ? reinterpret_cast<const uint8_t*>(sh.qfrag) + (kh * G + g) * D :
      q + (int64_t(b) * hq + (pair * 2 + kh) * G + g) * D;
    const uint4 raw = *reinterpret_cast<const uint4*>(qs + t4 * 16);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      qb[j][0] = fp8x2_f16_lo(w[j]);
      qb[j][1] = fp8x2_f16_hi(w[j]);
    }
  }
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  float acc[4][4] = {};
  float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
  float bias0 = INFINITY, bias1 = INFINITY;
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  for (int base = begin; base < end; base += N) {
    wait_arrival(sh.ready + slot, phase);
    if (owner && query_pos >= base && query_pos < base + N) {
      if (tid < 16) {
        const int t = query_pos - base, h = (tid >> 2) & 1, c = tid & 3;
        uint8_t* dst = tid < 8 ? &sh.arena.tiles.k[slot][0][0] : &sh.arena.tiles.v[vslot][0][0];
        const uint8_t* src = tid < 8 ? &sh.nk[h][c * 16] : &sh.nv[h][c * 16];
        *reinterpret_cast<uint4*>(dst + pair_at(t, h * D + c * 16)) = *reinterpret_cast<const uint4*>(src);
      }
      __syncthreads();
    }
    const uint8_t* kt = &sh.arena.tiles.k[slot][0][0];
    const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
    const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
    float s[4] = {};
    {
      const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                qb[j][0], qb[j][1]);
    }
    __syncthreads();
    if (base + RING * N < end) {
      const int q0 = base + (RING + 1) * N + t0;
      int n0, n1;
      if constexpr (PAGE == 1) {
        n0 = q0 < end ? __ldg(ptn) : 0; n1 = q0 + 32 < end ? __ldg(ptn + 32) : 0;
        ptn += N;
      }
      dec_gather<PAGE, R>(sh, slot, gvslot, e0, e1, kbase, vdelta, base + RING * N + t0, end, rstride, page, soff);
      e0 = n0; e1 = n1;
    }
    float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
    float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
    if (base + N > end || base + N - 1 > query_pos) {
      if (base + kr0 >= end || base + kr0 > query_pos) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
      if (base + kr1 >= end || base + kr1 > query_pos) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
    }
    if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
      float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
      }
      const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
      const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
      const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[c][0] *= a0; acc[c][2] *= a0;
        acc[c][1] *= a1; acc[c][3] *= a1;
      }
      sum0 *= a0; sum1 *= a1;
      mref0 = n0; mref1 = n1;
      bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
      bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
      x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
      x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
      x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
      x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
    }
    const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
    sum0 += p0 + p2; sum1 += p1 + p3;
    const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
      }
    }
    if (++slot == RING) { slot = 0; phase ^= 1u; }
    if (++vslot == RING + 1) vslot = 0;
    if (++gvslot == RING + 1) gvslot = 0;
  }
  __syncthreads();
  #pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
  }
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4][c * 16 + 2 * g]) = make_float2(acc[c][0], acc[c][2]);
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4 + 1][c * 16 + 2 * g]) = make_float2(acc[c][1], acc[c][3]);
  }
  if (g == 0) {
    sh.meta[warp][2 * t4][0] = mref0;
    sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
    sh.meta[warp][2 * t4 + 1][0] = mref1;
    sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
  }
  __syncthreads();
  for (int r = warp; r < 2 * G; r += 8) {
    const int h = r / G, lr = r % G, w0 = h * 4;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ls = sh.meta[w0 + p][lr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w0 + p][lr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w0 + p][lr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = b * hq + (pair * 2 + h) * G + lr;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
}

template<int R> struct VerifySharedV3 {
  static constexpr int N = 64;
  struct alignas(1024) Tiles {
    uint8_t k[R][N][2 * D];
    uint8_t v[R + 1][N][2 * D];
  } tiles;
  alignas(8) uint64_t ready[R];
  alignas(16) int idx[2 * R][N];
};
static_assert(sizeof(VerifySharedV3<3>) == 58 * 1024, "verify v3 three-stage layout");
static_assert(sizeof(VerifySharedV3<4>) == 75 * 1024, "verify v3 four-stage layout");

template<int PAGE, int R>
__device__ __forceinline__ void verify_v3_idx(VerifySharedV3<R>& sh, int u,
    const int* pt, int begin, int end, int page) {
  constexpr int N = VerifySharedV3<R>::N;
  if (threadIdx.x < N) {
    const int p = begin + threadIdx.x;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    copy4(&sh.idx[u % (2 * R)][threadIdx.x], pt + e, p < end);
  }
}

template<int PAGE, int R>
__device__ __forceinline__ void verify_v3_gather(VerifySharedV3<R>& sh, int u,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int begin, int end, int hkv, int pair, int page) {
  constexpr int N = VerifySharedV3<R>::N;
  const int tid = threadIdx.x, col = (tid & 7) * 16;
  verify_v3_idx<PAGE, R>(sh, u + R, pt, begin + R * N, end, page);
  #pragma unroll
  for (int t = tid / 8; t < N; t += 32) {
    const int p = begin + t, entry = sh.idx[u % (2 * R)][t];
    int row;
    if constexpr (PAGE == 1) {}
    else if constexpr (PAGE == 64) row = entry * 64 + (p & 63);
    else row = entry * page + p % page;
    const int64_t off = (int64_t(row) * hkv + pair * 2) * D + col;
    copy16(&sh.tiles.k[u % R][0][0] + pair_at(t, col), kc + off, p < end);
    copy16(&sh.tiles.v[u % (R + 1)][0][0] + pair_at(t, col), vc + off, p < end);
  }
  copy_arrive(sh.ready + u % R);
}

__device__ __forceinline__ uint64_t verify_v3_desc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

template<bool ADD>
__device__ __forceinline__ void verify_v3_qk(float (&c)[8][4],
    const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, %37, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
      "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
      "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
      "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "n"(int(ADD)) : "memory");
}

__device__ __forceinline__ void verify_v3_pv(float (&acc)[8][4],
    const uint32_t (&p)[4][4], const uint8_t* vt, int kh, int lane) {
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int t = kb * 16 + (lane & 15);
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int chunk = kh * 4 + cc * 2 + (lane >> 4);
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(t, chunk * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        full_pv16<2>(acc[cc * 4 + h * 2], p[kb], fp8x2_f16_lo(e), fp8x2_f16_hi(e));
        full_pv16<2>(acc[cc * 4 + h * 2 + 1], p[kb], fp8x2_f16_lo(o), fp8x2_f16_hi(o));
      }
    }
  }
}

__device__ __forceinline__ void verify_v3_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&sums)[2], float (&acc)[8][4], uint32_t (&p)[4][4]) {
  const bool unmasked = base + 64 <= end && base + 63 <= query_pos[0];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    float m = -INFINITY;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& s = scores[nb][rr * 2 + e];
        const int t = base + nb * 8 + (lane & 3) * 2 + e;
        s = unmasked || (t < end && t <= query_pos[rr]) ? s * scale : -INFINITY;
        m = fmaxf(m, s);
      }
    }
    m = fmaxf(maxima[rr], max_group<4>(m));
    const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
    const float mp = (m == -INFINITY ? 0.f : m) - P_SHIFT;
    float total = 0.f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& s = scores[nb][rr * 2 + e];
        s = exp2_fast(s - mp);
        total += s;
      }
    }
    maxima[rr] = m;
    sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
  }
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    p[kb][0] = f16_pair(scores[kb * 2][0], scores[kb * 2][1]);
    p[kb][1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
    p[kb][2] = f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]);
    p[kb][3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
  }
}

template<bool FIRST, int PAGE, int R>
__device__ __forceinline__ void verify_v3_step(VerifySharedV3<R>& sh,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int base, int end, int tile, int hkv, int pair, int page, int kh, int lane, float scale,
    const int (&query_pos)[2], uint32_t (&qa)[2][4],
    float (&maxima)[2], float (&sums)[2], float (&acc)[8][4], uint32_t (&p)[4][4]) {
  wait_arrival(sh.ready + tile % R, unsigned((tile / R) & 1));
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  float scores[8][4] = {};
  const uint8_t* kt = &sh.tiles.k[tile % R][0][0];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  verify_v3_qk<false>(scores, qa[0], verify_v3_desc(kt + kh * D));
  verify_v3_qk<true>(scores, qa[1], verify_v3_desc(kt + kh * D + 32));
  asm volatile("wgmma.commit_group.sync.aligned;\n"
               "wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
  if constexpr (!FIRST)
    verify_v3_pv(acc, p, &sh.tiles.v[(tile - 1) % (R + 1)][0][0], kh, lane);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb)
    asm volatile("" : "+r"(qa[kb][0]), "+r"(qa[kb][1]), "+r"(qa[kb][2]), "+r"(qa[kb][3]) :: "memory");
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb)
    #pragma unroll
    for (int f = 0; f < 4; ++f) asm volatile("" : "+f"(scores[nb][f]) :: "memory");
  __syncthreads();
  if (base + R * 64 < end)
    verify_v3_gather<PAGE, R>(sh, tile + R, kc, vc, pt, base + R * 64, end, hkv, pair, page);
  verify_v3_softmax(scores, base, end, lane, scale, query_pos, maxima, sums, acc, p);
}

template<int PAGE, int R>
__global__ __launch_bounds__(256, 2) void full_verify_v3(
    const uint8_t* __restrict__ q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale) {
  constexpr int N = 64, L = 8;
  extern __shared__ __align__(1024) uint8_t verify_v3_storage[];
  VerifySharedV3<R>& sh = *reinterpret_cast<VerifySharedV3<R>*>(verify_v3_storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = tid / 128, qr = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N, end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < R) init_arrival(sh.ready + tid);
  for (int i = tid; i < R * N; i += 256) {
    const int p0 = begin + i;
    const int e = PAGE == 1 ? p0 : PAGE == 64 ? (p0 >> 6) : p0 / page;
    sh.idx[i / N][i % N] = p0 < end ? pt[e] : 0;
  }
  int query_pos[2];
  uint32_t qa[2][4];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int j = qr / G + rr, head = (pair * 2 + kh) * G + lane / 4;
    query_pos[rr] = int(positions[int64_t(b) * L + j]);
    const uint8_t* src = q + ((int64_t(b) * L + j) * hq + head) * D;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int d = kb * 32 + (lane & 3) * 4;
      qa[kb][rr] = *reinterpret_cast<const uint32_t*>(src + d);
      qa[kb][2 + rr] = *reinterpret_cast<const uint32_t*>(src + d + 16);
    }
  }
  __syncthreads();
  float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
  float acc[8][4] = {};
  uint32_t p[4][4] = {};
  #pragma unroll
  for (int s = 0; s < R; ++s)
    if (begin + s * N < end)
      verify_v3_gather<PAGE, R>(sh, s, kc, vc, pt, begin + s * N, end, hkv, pair, page);
  if (begin < end)
    verify_v3_step<true, PAGE, R>(sh, kc, vc, pt, begin, end, 0, hkv, pair, page, kh, lane, scale,
                                 query_pos, qa, maxima, sums, acc, p);
  for (int base = begin + N, tile = 1; base < end; base += N, ++tile)
    verify_v3_step<false, PAGE, R>(sh, kc, vc, pt, base, end, tile, hkv, pair, page, kh, lane, scale,
                                  query_pos, qa, maxima, sums, acc, p);
  if (begin < end) {
    const int last_tile = (end - begin + N - 1) / N - 1;
    verify_v3_pv(acc, p, &sh.tiles.v[last_tile % (R + 1)][0][0], kh, lane);
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int row = (b * L + qr / G + rr) * hq + (pair * 2 + kh) * G + lane / 4;
    const int64_t off = (int64_t(row) * splits + split) * D;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = c * 16 + (lane & 3) * 4;
      *reinterpret_cast<float4*>(partial + off + d) = make_float4(
          acc[2 * c][rr * 2] * (1.f / (1 << P_SHIFT)),
          acc[2 * c + 1][rr * 2] * (1.f / (1 << P_SHIFT)),
          acc[2 * c][rr * 2 + 1] * (1.f / (1 << P_SHIFT)),
          acc[2 * c + 1][rr * 2 + 1] * (1.f / (1 << P_SHIFT)));
    }
    if ((lane & 3) == 0) {
      stats[(int64_t(row) * splits + split) * 2] = maxima[rr];
      stats[(int64_t(row) * splits + split) * 2 + 1] = sums[rr];
    }
  }
}

__device__ __forceinline__ uint64_t verify_v17_desc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

__device__ __forceinline__ int verify_v17_vat(int d, int key) {
  return d * 64 + (key ^ (((d >> 1) & 3) * 16));
}
__device__ __forceinline__ void verify_v17_stsm(uint8_t* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  const uint32_t addr = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ uint64_t verify_v17_vdesc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(32) << 32) | (uint64_t(2) << 62);
}

__device__ __forceinline__ float max16(const float (&s)[8][4], int rr) {
  float m[8];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) m[nb] = fmaxf(s[nb][rr * 2], s[nb][rr * 2 + 1]);
  #pragma unroll
  for (int w = 4; w; w >>= 1)
    #pragma unroll
    for (int i = 0; i < w; ++i) m[i] = fmaxf(m[i], m[i + w]);
  return m[0];
}

__device__ __forceinline__ void verify_v19_pv72(float (&c)[9][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
      "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
      "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
      "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
      "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}

__device__ __forceinline__ void verify_v19o_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0])) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr])) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const float alpha = maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}

__device__ __forceinline__ void r60_guard_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0])) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr])) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const bool changed = m != maxima[rr];
    const float alpha = !changed ? 1.f : maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    if (__any_sync(0xffffffffu, changed)) {
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
    }
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}


template<bool ADD> __device__ __forceinline__ void native_qk64ss(float (&c)[8][4],uint64_t ad,uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]), "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]), "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]), "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]), "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]), "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]), "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]), "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]) : "l"(ad), "l"(bd), "n"(int(ADD)) : "memory");
}

template<int R> struct NativeShared {
  alignas(1024) uint8_t k[R][64*128];
  alignas(1024) uint8_t v[R][64*128];
  alignas(1024) uint8_t vt[2][2][72*64];
  alignas(1024) uint8_t qq[2][64*64];
  alignas(8) uint64_t ready[R],empty[R],turn[2];
};
__device__ __forceinline__ void native_init(uint64_t* p,int n){
  const uint32_t addr=uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;"::"r"(addr),"r"(n):"memory");
}
__device__ __forceinline__ void native_release(uint64_t* p){
  const uint32_t addr=uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"::"r"(addr):"memory");
}
__device__ __forceinline__ void native_sync(int kh){
  asm volatile("{ .reg .pred h0; setp.eq.u32 h0, %0, 0; @h0 bar.sync 1, 128; @!h0 bar.sync 2, 128; }"::"r"(kh):"memory");
}

template<int R> struct R144Ring {
  unsigned slot,phase,buf;
  __device__ __forceinline__ void advance(){
    slot=slot+1==R?0u:slot+1; phase^=slot==0?1u:0u; buf^=1u;
  }
};
template<bool FIRST,bool GUARDED,bool GUARD,int R>
__device__ __forceinline__ void r144_step(NativeShared<R>& sh,int kh,R144Ring<R>& rg,
    uint64_t kd0,uint64_t vd0,uint64_t qd,int src_off,int dst0,int dst1,
    int base,int end,int lane,float scale,const int (&query_pos)[2],
    float (&maxima)[2],float (&acc)[9][4],uint32_t (&p)[2][4]){
  wait_arrival(sh.ready+rg.slot,rg.phase);
  asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
  float scores[8][4]={};
  const uint64_t kd=kd0+uint64_t(rg.slot*512);
  native_qk64ss<false>(scores,qd,kd); native_qk64ss<true>(scores,qd+2,kd+2);
  if constexpr(!FIRST){
    const uint64_t vd=vd0+uint64_t((rg.buf^1u)*576);
    verify_v19_pv72(acc,p[0],vd); verify_v19_pv72(acc,p[1],vd+2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
  const uint8_t* src=sh.v[rg.slot]+src_off; uint8_t* dst=sh.vt[rg.buf][kh];
  uint32_t raw[4];
  ldsm_x4_trans(raw,src);
  verify_v17_stsm(dst+dst0,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  ldsm_x4_trans(raw,src+4096);
  verify_v17_stsm(dst+dst1,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  #pragma unroll
  for(int nb=0;nb<9;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int nb=0;nb<8;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int kb=0;kb<2;++kb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
  }
  native_release(sh.empty+rg.slot);
  if constexpr(GUARDED){
    if constexpr(GUARD)r60_guard_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
  }else{
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const float m=fmaxf(maxima[rr],max_group<4>(max16(scores,rr))*scale);
      const bool changed=m!=maxima[rr];
      const float bias=float(P_SHIFT)-m;
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        scores[nb][rr*2]=exp2_fast(fmaf(scores[nb][rr*2],scale,bias));
        scores[nb][rr*2+1]=exp2_fast(fmaf(scores[nb][rr*2+1],scale,bias));
      }
      if constexpr(GUARD){
        if(__any_sync(0xffffffffu,changed)){
          const float alpha=!changed?1.f:exp2_fast(maxima[rr]-m);
          #pragma unroll
          for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=alpha;acc[nb][rr*2+1]*=alpha;}
          acc[8][rr*2]*=alpha;
        }
      }
      maxima[rr]=m;
    }
    #pragma unroll
    for(int kb=0;kb<2;++kb){
      #pragma unroll
      for(int h=0;h<2;++h){
        #pragma unroll
        for(int rr=0;rr<2;++rr){
          const int nb=kb*4+h*2; uint16_t p0,p1;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr*2]),"f"(scores[nb][rr*2+1]));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb+1][rr*2]),"f"(scores[nb+1][rr*2+1]));
          p[kb][h*2+rr]=uint32_t(p0)|(uint32_t(p1)<<16);
        }
      }
    }
  }
  native_sync(kh); rg.advance();
}
template<bool GUARDED>
__device__ __forceinline__ void r243_softmax(float (&scores)[8][4],int base,int end,int lane,float scale,
    const int (&query_pos)[2],float (&maxima)[2],float (&alpha)[2],bool (&moved)[2]){
  if constexpr(GUARDED){
    if (!(base + 64 <= end && base + 63 <= query_pos[0])) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr)
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb)
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int t = base + nb * 8 + (lane & 3) * 2 + e;
            if (!(t < end && t <= query_pos[rr])) scores[nb][rr * 2 + e] = -INFINITY;
          }
    }
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
      const bool changed = m != maxima[rr];
      alpha[rr] = !changed ? 1.f : maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
      const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
        scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
      }
      maxima[rr] = m;
      moved[rr] = __any_sync(0xffffffffu, changed);
    }
  }else{
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const float m=fmaxf(maxima[rr],max_group<4>(max16(scores,rr))*scale);
      const bool changed=m!=maxima[rr];
      const float bias=float(P_SHIFT)-m;
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        scores[nb][rr*2]=exp2_fast(fmaf(scores[nb][rr*2],scale,bias));
        scores[nb][rr*2+1]=exp2_fast(fmaf(scores[nb][rr*2+1],scale,bias));
      }
      moved[rr]=__any_sync(0xffffffffu,changed);
      if(moved[rr])alpha[rr]=!changed?1.f:exp2_fast(maxima[rr]-m);
      maxima[rr]=m;
    }
  }
}
__device__ __forceinline__ void r243_rescale(float (&acc)[9][4],const float (&alpha)[2],const bool (&moved)[2]){
  #pragma unroll
  for(int rr=0;rr<2;++rr){
    if(moved[rr]){
      #pragma unroll
      for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=alpha[rr];acc[nb][rr*2+1]*=alpha[rr];}
      acc[8][rr*2]*=alpha[rr];
    }
  }
}
__device__ __forceinline__ void r243_pack(const float (&scores)[8][4],uint32_t (&p)[2][4]){
  #pragma unroll
  for(int kb=0;kb<2;++kb){
    #pragma unroll
    for(int h=0;h<2;++h){
      #pragma unroll
      for(int rr=0;rr<2;++rr){
        const int nb=kb*4+h*2; uint16_t p0,p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr*2]),"f"(scores[nb][rr*2+1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb+1][rr*2]),"f"(scores[nb+1][rr*2+1]));
        p[kb][h*2+rr]=uint32_t(p0)|(uint32_t(p1)<<16);
      }
    }
  }
}
template<bool FIRST,bool GUARDED,int R,bool PP,bool DF>
__device__ __forceinline__ void r243_step(NativeShared<R>& sh,int kh,R144Ring<R>& rg,
    uint64_t kd0,uint64_t vd0,uint64_t qd,int src_off,int dst0,int dst1,
    int base,int end,int lane,float scale,const int (&query_pos)[2],
    float (&maxima)[2],float (&acc)[9][4],uint32_t (&p)[2][4],float (&alpha)[2],bool (&moved)[2],int it=0){
  wait_arrival(sh.ready+rg.slot,rg.phase);
  asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
  float scores[8][4]={};
  const uint64_t kd=kd0+uint64_t(rg.slot*512);
  native_qk64ss<false>(scores,qd,kd); native_qk64ss<true>(scores,qd+2,kd+2);
  if constexpr(DF){
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(!FIRST){
      r243_rescale(acc,alpha,moved);
      asm volatile("wgmma.fence.sync.aligned;":::"memory");
      const uint64_t vd=vd0+uint64_t((rg.buf^1u)*576);
      verify_v19_pv72(acc,p[0],vd); verify_v19_pv72(acc,p[1],vd+2);
      asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    }
  }else{
    if constexpr(!FIRST){
      const uint64_t vd=vd0+uint64_t((rg.buf^1u)*576);
      verify_v19_pv72(acc,p[0],vd); verify_v19_pv72(acc,p[1],vd+2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
  }
  const uint8_t* src=sh.v[rg.slot]+src_off; uint8_t* dst=sh.vt[rg.buf][kh];
  uint32_t raw[4];
  ldsm_x4_trans(raw,src);
  verify_v17_stsm(dst+dst0,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  ldsm_x4_trans(raw,src+4096);
  verify_v17_stsm(dst+dst1,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  constexpr bool SPLIT=DF&&!FIRST;
  if constexpr(SPLIT) asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
  else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  #pragma unroll
  for(int nb=0;nb<8;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
  }
  if constexpr(!SPLIT){
    #pragma unroll
    for(int nb=0;nb<9;++nb){
      #pragma unroll
      for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
    }
    #pragma unroll
    for(int kb=0;kb<2;++kb){
      #pragma unroll
      for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
    }
  }
  native_release(sh.empty+rg.slot);
  if constexpr(DF){
    r243_softmax<GUARDED>(scores,base,end,lane,scale,query_pos,maxima,alpha,moved);
    if constexpr(SPLIT){
      asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
      for(int nb=0;nb<9;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
      }
    }
    r243_pack(scores,p);
  }else if constexpr(GUARDED){
    r60_guard_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
  }else{
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const float m=fmaxf(maxima[rr],max_group<4>(max16(scores,rr))*scale);
      const bool changed=m!=maxima[rr];
      const float bias=float(P_SHIFT)-m;
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        scores[nb][rr*2]=exp2_fast(fmaf(scores[nb][rr*2],scale,bias));
        scores[nb][rr*2+1]=exp2_fast(fmaf(scores[nb][rr*2+1],scale,bias));
      }
      if(__any_sync(0xffffffffu,changed)){
        const float a=!changed?1.f:exp2_fast(maxima[rr]-m);
        #pragma unroll
        for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=a;acc[nb][rr*2+1]*=a;}
        acc[8][rr*2]*=a;
      }
      maxima[rr]=m;
    }
    r243_pack(scores,p);
  }
  native_sync(kh); rg.advance();
}
template<bool FILL> __device__ __forceinline__ int r172_part(int v, int B, int splits, int wbig, const int* lens, int tmode,
    int& b, int& split, int& len, int& begin, int& end, int& nt) {
  const bool fill = FILL;
  const int C = splits * B - (fill ? B / 2 : 0), nh = C >> 1, hs = splits >> 1;
  const bool srt = (tmode & 4) && B <= 32;
  int r = v % B;
  split = v / B;
  if (srt && (tmode & 8) && (splits & 1) == 0) {
    if (v < nh) { r = v / hs; split = v % hs; } else { const int u = C - 1 - v; r = u / hs; split = hs + u % hs; }
  }
  b = srt ? lens[r - 32] : r; len = lens[b];
  const int ns = splits - int(fill && r >= B / 2);
  const int nb = min(ns, max(0, (nh - r + B - 1) / B));
  const unsigned T = unsigned(len + 63) / 64u, G = unsigned(wbig * nb + 1000 * (ns - nb));
  const int s0 = min(split, nb), s1 = min(split + 1, nb);
  const int t0 = int(T * unsigned(wbig * s0 + 1000 * (split - s0)) / G);
  const int t1 = int(T * unsigned(wbig * s1 + 1000 * (split + 1 - s1)) / G);
  begin = t0 * 64; end = min(len, t1 * 64); nt = max(0, t1 - t0);
  return ns;
}
__device__ __forceinline__ int r172_ticket(int* __restrict__ tick, int me, int C, int tmode) {
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  bool front = false;
  if (smid < 256u) {
    unsigned long long* const w = reinterpret_cast<unsigned long long*>(tick) + smid;
    constexpr unsigned long long ARR = 1ull << 40, CMT = 1ull << 56, SUM = ARR - 1;
    const unsigned long long old = atomicAdd(w, ARR + (unsigned long long)(me + 1));
    const int k = int((old >> 40) & 0xffffu);
    if ((tmode & 3) == 1) {
      front = (k & 1) == 0;
    } else if ((k & 1) == 0) {
      const unsigned long long s0 = old & SUM, cur = atomicAdd(w, CMT - s0);
      front = int((cur >> 40) & 0xffffu) != k + 2 || int((cur & SUM) - s0) - me - 2 > me;
    } else {
      const int m = (k >> 1) + 1;
      if (int(old >> 56) < m) {
        unsigned long long cur = old;
        while (int(cur >> 56) < m) cur = atomicAdd(w, 0ull);
        front = int(cur & SUM) - me - 2 > me;
      }
    }
  }
  int* const q = tick + 512;
  return front ? atomicAdd(q, 1) : C - 1 - atomicAdd(q + 32, 1);
}
__device__ __forceinline__ uint64_t r261af_last_policy(bool last){
  uint64_t p;
  if(last)asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void r261af_st4(float* a,float4 v,uint64_t p){
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(p) : "memory");
}
__device__ __forceinline__ void r261af_st1(float* a,float v,uint64_t p){
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(p) : "memory");
}
__device__ __forceinline__ void r261af_st2(bf16* a,uint2 v,uint64_t p){
  asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;" :: "l"(a), "r"(v.x), "r"(v.y), "l"(p) : "memory");
}
__device__ __forceinline__ void r172_done(int* __restrict__ tick, int C) {
  const int lane = threadIdx.x & 31;
  int last = 0;
  if (lane == 0) {
    __threadfence();
    last = atomicAdd(tick + 576, 1) == C - 1;
  }
  if (__shfl_sync(0xffffffffu, last, 0)) {
    __threadfence();
    for (int i = lane; i < 512; i += 32) tick[i] = 0;
    if (lane == 0) { tick[512] = 0; tick[544] = 0; tick[576] = 0; }
  }
}

// r261af (attn_full-009): r152 / r177 L, the lean fvn producer (harvest rung 2), ported from r177/dl_r177.py.
__device__ __forceinline__ uint64_t r152_src(int e,unsigned rstride,const uint8_t* base){
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(e), "r"(rstride), "l"(base));
  return a;
}
template<int OFF> __device__ __forceinline__ void r152_cp(uint32_t dst,uint64_t src){
  asm volatile("cp.async.cg.shared.global [%0+%2], [%1], 16;" :: "r"(dst), "l"(src), "n"(OFF) : "memory");
}
template<int OFF> __device__ __forceinline__ void r152_wait(uint32_t bar,unsigned phase){
  unsigned ready;
  do {
    asm volatile("{ .reg .pred done; "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%1+%3], %2; "
                 "selp.u32 %0, 1, 0, done; }"
                 : "=r"(ready) : "r"(bar), "r"(phase), "n"(OFF) : "memory");
  } while (!ready);
}
template<int OFF> __device__ __forceinline__ void r152_arrive(uint32_t bar){
  asm volatile("cp.async.mbarrier.arrive.noinc.b64 [%0+%1];" :: "r"(bar), "n"(OFF) : "memory");
}
template<int S,int R>
__device__ __forceinline__ void r152_tile(uint32_t kd,uint32_t bar,unsigned phase,const int* ep,
    const int (&cur)[4],int (&nxt)[4],const uint8_t* kbase,const uint8_t* vbase,unsigned rstride){
  #pragma unroll
  for(int i=0;i<4;++i)nxt[i]=__ldg(ep+64*(S+1)+16*i);
  r152_wait<8*(R+S)>(bar,phase);
  r152_cp<S*8192>(kd,r152_src(cur[0],rstride,kbase));
  r152_cp<(R+S)*8192>(kd,r152_src(cur[0],rstride,vbase));
  r152_cp<S*8192+2048>(kd,r152_src(cur[1],rstride,kbase));
  r152_cp<(R+S)*8192+2048>(kd,r152_src(cur[1],rstride,vbase));
  r152_cp<S*8192+4096>(kd,r152_src(cur[2],rstride,kbase));
  r152_cp<(R+S)*8192+4096>(kd,r152_src(cur[2],rstride,vbase));
  r152_cp<S*8192+6144>(kd,r152_src(cur[3],rstride,kbase));
  r152_cp<(R+S)*8192+6144>(kd,r152_src(cur[3],rstride,vbase));
  r152_arrive<8*S>(bar);
}
template<int PAGE,int R,bool GUARD=true,bool PDL=false,bool FILL=false> __global__ __launch_bounds__(384,2) void full_verify_native(
const uint8_t* q,const int64_t* __restrict__ positions,
const int* __restrict__ lengths,const uint8_t* __restrict__ kc,
const uint8_t* __restrict__ vc,const int* __restrict__ table,
const float* __restrict__ ks,float* __restrict__ partial,float* __restrict__ stats,
int hq,int hkv,int page,int table_stride,float sm_scale,int wbig,int tmode,int* __restrict__ tick){
if constexpr(PAGE!=1){}else{
extern __shared__ __align__(1024) uint8_t storage[];
NativeShared<R>& sh=*reinterpret_cast<NativeShared<R>*>(storage);
const int tid=threadIdx.x,pair=blockIdx.y,splits=gridDim.x;
const int r261af_C=FILL?splits*int(gridDim.z)-(wbig>0?8:0):0;
if constexpr(FILL){if(int(blockIdx.x+splits*blockIdx.z)>=r261af_C)return;}
int b=blockIdx.z,split=blockIdx.x,len=0,begin=0,end=0,nt=0;
if(!(GUARD&&wbig>0)){
len=lengths[b];const int per=((len+63)/64+splits-1)/splits;
begin=split*per*64;end=min(len,begin+per*64);nt=max(0,(end-begin+63)/64);
}
int* const r172_sl=reinterpret_cast<int*>(storage+sizeof(NativeShared<R>))-1;
if constexpr(GUARD){
static_assert(offsetof(NativeShared<R>,turn)+2*sizeof(uint64_t)+97*sizeof(int)<=sizeof(NativeShared<R>),"r172 tail");
if(wbig>0){
if(tid==288){const int me=int(blockIdx.x+splits*blockIdx.z);
*r172_sl=tick!=nullptr&&(tmode&3)>0?r172_ticket(tick,me,FILL?r261af_C:splits*int(gridDim.z),tmode):me;}
else if(tid>=320){
const int B=int(gridDim.z),i=tid-320,L=i<B?lengths[i]:0;
if(i<B)r172_sl[i-64]=L;
if(tid<352&&(tmode&4)&&B<=32){
int rk=0;
for(int j=0;j<B;++j){const int lj=__shfl_sync(0xffffffffu,L,j);rk+=lj>L||(lj==L&&j<i);}
if(i<B)r172_sl[rk-96]=i;
}
}
}
}
if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
if(tid<2)native_init(sh.turn+tid,128);
for(int i=tid;i<2*2*8*16;i+=384){
const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
*reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
}
__syncthreads();
if constexpr(GUARD){if(wbig>0){
const int ns=r172_part<FILL>(*r172_sl,int(gridDim.z),splits,wbig,r172_sl-64,tmode,b,split,len,begin,end,nt);
if constexpr(FILL){if(ns<splits&&split==0&&tid<8*hq){
const int64_t z=(int64_t(b*8*hq+tid)*splits+16)*2;
stats[z]=-INFINITY;stats[z+1]=0.f;
}}
}}
const int* pt=table+int64_t(b)*table_stride;
const int warp=__shfl_sync(0xffffffffu,tid>>5,0);
if(PAGE==1?warp>=8:tid>=256){
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
const int gt=tid-256,col=(gt&7)*16;
const int k0=gt>>3;
const unsigned soff=unsigned(pair_at(k0,col)),rstride=unsigned(hkv)*64u;
const uint8_t* kbase=kc+pair*128+col;const uint8_t* vbase=vc+pair*128+col;
const int* ep=pt+begin+k0;int e[4];
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+k0+16*i<end?__ldg(ep+16*i):0;
int first=0;
if constexpr(PDL){
if(begin+64<=min(end,len-8)){
#pragma unroll
for(int i=0;i<4;++i){
copy16(sh.k[0]+soff+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(sh.v[0]+soff+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
copy_arrive(sh.ready);first=1;ep+=64;
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+64+k0+16*i<end?__ldg(ep+16*i):0;
}
cudaGridDependencySynchronize();
}
if constexpr(R177_L && PAGE==1 && R==5 && GUARD){
unsigned slot=first,ephase=1u;
int it=first;
auto step=[&](){
const int base=begin+it*64;int en[4];
if(base+128<=end){
#pragma unroll
for(int i=0;i<4;++i)en[i]=__ldg(ep+64+16*i);
}else{
#pragma unroll
for(int i=0;i<4;++i)en[i]=base+64+k0+16*i<end?__ldg(ep+64+16*i):0;
}
if(it>=R)wait_arrival(sh.empty+slot,ephase);
uint8_t* kd=sh.k[slot]+soff;uint8_t* vd=sh.v[slot]+soff;
if(base+64<=end){
#pragma unroll
for(int i=0;i<4;++i){
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
}else{
#pragma unroll
for(int i=0;i<4;++i){
const bool ok=base+k0+16*i<end;
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,ok);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,ok);
}
}
copy_arrive(sh.ready+slot);
#pragma unroll
for(int i=0;i<4;++i)e[i]=en[i];
ep+=64;slot=slot+1==R?0u:slot+1;ephase^=slot==0?1u:0u;
++it;
};
for(;it<nt&&it<R;)step();
if constexpr(R==5){
static_assert(offsetof(NativeShared<R>,v)==offsetof(NativeShared<R>,k)+R*8192,"r152 ring layout");
static_assert(offsetof(NativeShared<R>,empty)==offsetof(NativeShared<R>,ready)+R*8,"r152 barrier layout");
const int ntf=(end-begin)>>6;
if(it==R&&it+5<ntf){
const uint32_t kd=uint32_t(__cvta_generic_to_shared(sh.k[0]))+soff,bar=uint32_t(__cvta_generic_to_shared(sh.ready));
unsigned ph=0u;int f[4];
for(;it+5<ntf;it+=5){
r152_tile<0,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
r152_tile<1,R>(kd,bar,ph,ep,f,e,kbase,vbase,rstride);
r152_tile<2,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
r152_tile<3,R>(kd,bar,ph,ep,f,e,kbase,vbase,rstride);
r152_tile<4,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
#pragma unroll
for(int i=0;i<4;++i)e[i]=f[i];
ep+=320;ph^=1u;
}
ephase=ph;
}
}
for(;it<nt;)step();
}else{
unsigned slot=first,ephase=1u;
for(int it=first;it<nt;++it){
const int base=begin+it*64;int en[4];
if(base+128<=end){
#pragma unroll
for(int i=0;i<4;++i)en[i]=__ldg(ep+64+16*i);
}else{
#pragma unroll
for(int i=0;i<4;++i)en[i]=base+64+k0+16*i<end?__ldg(ep+64+16*i):0;
}
if(it>=R)wait_arrival(sh.empty+slot,ephase);
uint8_t* kd=sh.k[slot]+soff;uint8_t* vd=sh.v[slot]+soff;
if(base+64<=end){
#pragma unroll
for(int i=0;i<4;++i){
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
}else{
#pragma unroll
for(int i=0;i<4;++i){
const bool ok=base+k0+16*i<end;
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,ok);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,ok);
}
}
copy_arrive(sh.ready+slot);
#pragma unroll
for(int i=0;i<4;++i)e[i]=en[i];
ep+=64;slot=slot+1==R?0u:slot+1;ephase^=slot==0?1u:0u;
}
}
if constexpr (PDL&&GUARD) cudaTriggerProgrammaticLaunchCompletion();
if constexpr(GUARD){if(wbig>0&&tick!=nullptr&&(tmode&3)>0&&warp==9)r172_done(tick,FILL?r261af_C:splits*int(gridDim.z));}
}else{
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
if constexpr (PDL) cudaGridDependencySynchronize();
const int kh=PAGE==1?warp>>2:tid/128,wt=tid%128,lane=tid&31,qr=PAGE==1?(warp&3)*16:(wt/32)*16;
const float scale=sm_scale*(*ks)*1.4426950408889634f;
int query_pos[2];uint32_t qa[2][4];
#pragma unroll
for(int rr=0;rr<2;++rr){
const int j=qr/8+rr,head=(pair*2+kh)*8+lane/4,row=qr+lane/4+rr*8;
query_pos[rr]=int(positions[int64_t(b)*8+j]);
const uint8_t* qs=q+((int64_t(b)*8+j)*hq+head)*64;
#pragma unroll
for(int kb=0;kb<2;++kb){
const int d=kb*32+(lane&3)*4;
qa[kb][rr]=*reinterpret_cast<const uint32_t*>(qs+d);
qa[kb][2+rr]=*reinterpret_cast<const uint32_t*>(qs+d+16);
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d))=qa[kb][rr];
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d+16))=qa[kb][2+rr];
}
}
const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
native_sync(kh);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
int qmin=int(positions[int64_t(b)*8]);
#pragma unroll
for(int j=1;j<8;++j)qmin=min(qmin,int(positions[int64_t(b)*8+j]));
const int hot=min(nt,max(0,min(end,qmin+1)-begin)/64);
const int src_off=pair_at(lane,kh*64+qr),dim=qr+(lane&15);
const int dst0=verify_v17_vat(dim,lane&16),dst1=verify_v17_vat(dim,32+(lane&16));
R144Ring<R> rg{0u,0u,0u};
constexpr bool R243_ON=GUARD&&PAGE==1&&(R243_MODE&(1|2|128|256))!=0,R243_PP=R243_ON&&(R243_MODE&1),R243_DF=R243_ON&&(R243_MODE&2);
float r243_alpha[2]={1.f,1.f};bool r243_moved[2]={false,false};
if constexpr(R243_ON){
if(nt){
r243_step<true,true,R,R243_PP,R243_DF>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin,end,lane,scale,query_pos,maxima,acc,p,r243_alpha,r243_moved);
int it=1;
for(;it<hot;++it)
r243_step<false,false,R,R243_PP,R243_DF>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p,r243_alpha,r243_moved,it);
for(;it<nt;++it)
r243_step<false,true,R,R243_PP,R243_DF>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p,r243_alpha,r243_moved,it);
}
}else{
if(nt){
r144_step<true,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin,end,lane,scale,query_pos,maxima,acc,p);
int it=1;
for(;it<hot;++it)
r144_step<false,false,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p);
for(;it<nt;++it)
r144_step<false,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p);
}
}
if(nt){
asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
if constexpr(R243_DF){r243_rescale(acc,r243_alpha,r243_moved);asm volatile("wgmma.fence.sync.aligned;":::"memory");}
const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int nb=0;nb<9;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
}
#pragma unroll
for(int kb=0;kb<2;++kb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
}
}
const uint64_t r261af_pol=r261af_last_policy(splits==16&&(tmode&8)!=0);
#pragma unroll
for(int rr=0;rr<2;++rr){
const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
const int64_t off=(int64_t(row)*splits+split)*64;
#pragma unroll
for(int c=0;c<4;++c){
const int d=c*16+(lane&3)*4;
if(splits>=16)r261af_st2(reinterpret_cast<bf16*>(partial)+off+d,make_uint2(
bf16_pair(acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT))),
bf16_pair(acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT)))),r261af_pol);
else r261af_st4(partial+off+d,make_float4(
acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT)),
acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT))),r261af_pol);
}
if((lane&3)==0){
r261af_st1(stats+(int64_t(row)*splits+split)*2,maxima[rr],r261af_pol);
r261af_st1(stats+(int64_t(row)*splits+split)*2+1,acc[8][rr*2]*(1.f/(1<<P_SHIFT)),r261af_pol);
}
}
}
__syncthreads();
if constexpr (PDL&&GUARD) cudaTriggerProgrammaticLaunchCompletion();
}
}
struct R222Stage {
  alignas(16) uint8_t nk[2][8][64];
  alignas(16) uint8_t nv[2][8][64];
};
template<bool FIRST,bool GUARDED,bool GUARD,int R>
__device__ __forceinline__ void r222_step(NativeShared<R>& sh,int kh,R144Ring<R>& rg,
    uint64_t kd0,uint64_t vd0,uint64_t qd,int src_off,int dst0,int dst1,
    int base,int end,int lane,float scale,const int (&query_pos)[2],
    float (&maxima)[2],float (&acc)[9][4],uint32_t (&p)[2][4],
    const R222Stage* stg,const int64_t* positions,int bq,unsigned own,int own_lo,int own_hi){
  wait_arrival(sh.ready+rg.slot,rg.phase);
  if(own&&base<=own_hi&&base+64>own_lo){
    const int wt=threadIdx.x&127,j=wt>>3,ci=wt&7;
    if(wt<64&&((own>>j)&1u)){
      const int t=int(positions[int64_t(bq)*8+j])-base;
      if(t>=0&&t<64){
        uint8_t* dst=(ci<4?sh.k[rg.slot]:sh.v[rg.slot])+pair_at(t,kh*64+(ci&3)*16);
        const uint8_t* src=(ci<4?stg->nk[kh][j]:stg->nv[kh][j])+(ci&3)*16;
        *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    native_sync(kh);
  }
  asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
  float scores[8][4]={};
  const uint64_t kd=kd0+uint64_t(rg.slot*512);
  native_qk64ss<false>(scores,qd,kd); native_qk64ss<true>(scores,qd+2,kd+2);
  if constexpr(!FIRST){
    const uint64_t vd=vd0+uint64_t((rg.buf^1u)*576);
    verify_v19_pv72(acc,p[0],vd); verify_v19_pv72(acc,p[1],vd+2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
  const uint8_t* src=sh.v[rg.slot]+src_off; uint8_t* dst=sh.vt[rg.buf][kh];
  uint32_t raw[4];
  ldsm_x4_trans(raw,src);
  verify_v17_stsm(dst+dst0,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  ldsm_x4_trans(raw,src+4096);
  verify_v17_stsm(dst+dst1,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  #pragma unroll
  for(int nb=0;nb<9;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int nb=0;nb<8;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int kb=0;kb<2;++kb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
  }
  native_release(sh.empty+rg.slot);
  if constexpr(GUARDED){
    if constexpr(GUARD){}
    else verify_v19o_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
  }else{
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const float m=fmaxf(maxima[rr],max_group<4>(max16(scores,rr))*scale);
      const bool changed=m!=maxima[rr];
      const float bias=float(P_SHIFT)-m;
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        scores[nb][rr*2]=exp2_fast(fmaf(scores[nb][rr*2],scale,bias));
        scores[nb][rr*2+1]=exp2_fast(fmaf(scores[nb][rr*2+1],scale,bias));
      }
      if constexpr(GUARD){}else{
        if(__any_sync(0xffffffffu,changed)){
          const float alpha=!changed?1.f:exp2_fast(maxima[rr]-m);
          #pragma unroll
          for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=alpha;acc[nb][rr*2+1]*=alpha;}
          acc[8][rr*2]*=alpha;
        }
      }
      maxima[rr]=m;
    }
    #pragma unroll
    for(int kb=0;kb<2;++kb){
      #pragma unroll
      for(int h=0;h<2;++h){
        #pragma unroll
        for(int rr=0;rr<2;++rr){
          const int nb=kb*4+h*2; uint16_t p0,p1;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr*2]),"f"(scores[nb][rr*2+1]));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb+1][rr*2]),"f"(scores[nb+1][rr*2+1]));
          p[kb][h*2+rr]=uint32_t(p0)|(uint32_t(p1)<<16);
        }
      }
    }
  }
  native_sync(kh); rg.advance();
}
template<int R> __global__ __launch_bounds__(384,2) void full_verify_fused(
const int64_t* __restrict__ positions,const int* __restrict__ lengths,uint8_t* kc,uint8_t* vc,
const int* __restrict__ table,const float* __restrict__ ks,float* __restrict__ partial,float* __restrict__ stats,
int hq,int hkv,int nsm,int table_stride,float sm_scale,
const bf16* qkv,const int64_t* __restrict__ loc,const float* __restrict__ vsc,int xstride){
constexpr int PAGE=1;constexpr bool GUARD=false,PDL=true;constexpr int wbig=0,tmode=0;int* const tick=nullptr;
extern __shared__ __align__(1024) uint8_t storage[];
NativeShared<R>& sh=*reinterpret_cast<NativeShared<R>*>(storage);
const int tid=threadIdx.x,pair=blockIdx.y,splits=gridDim.x;
int b=blockIdx.z,split=blockIdx.x,len=0,begin=0,end=0,nt=0;
if(!(GUARD&&wbig>0)){
len=lengths[b];const int tl=(len+63)/64,per=(tl+splits-1)/splits;
const int ne=max(1,min(nsm,splits)),lc=max(per-1,0);
const int ec=max(lc,(tl-(splits-ne)*lc+ne-1)/ne);
const int t0=split<ne?split*ec:ne*ec+(split-ne)*lc;
begin=min(t0,tl)*64;end=min(len,(t0+(split<ne?ec:lc))*64);nt=max(0,(end-begin+63)/64);
}
int* const r172_sl=reinterpret_cast<int*>(storage+sizeof(NativeShared<R>))-1;
if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
if(tid<2)native_init(sh.turn+tid,128);
for(int i=tid;i<2*2*8*16;i+=384){
const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
*reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
}
__syncthreads();
const int* pt=table+int64_t(b)*table_stride;
const int warp=__shfl_sync(0xffffffffu,tid>>5,0);
if(PAGE==1?warp>=8:tid>=256){
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
const int gt=tid-256,col=(gt&7)*16;
const int k0=gt>>3;
const unsigned soff=unsigned(pair_at(k0,col)),rstride=unsigned(hkv)*64u;
const uint8_t* kbase=kc+pair*128+col;const uint8_t* vbase=vc+pair*128+col;
const int* ep=pt+begin+k0;int e[4];
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+k0+16*i<end?__ldg(ep+16*i):0;
int first=0;
if constexpr(PDL){
if(begin+64<=min(end,len-8)){
#pragma unroll
for(int i=0;i<4;++i){
copy16(sh.k[0]+soff+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(sh.v[0]+soff+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
copy_arrive(sh.ready);first=1;ep+=64;
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+64+k0+16*i<end?__ldg(ep+16*i):0;
}
cudaGridDependencySynchronize();
}
if constexpr(PDL&&!GUARD) cudaTriggerProgrammaticLaunchCompletion();
if constexpr(R177_L && PAGE==1 && R==5 && GUARD){}else{
unsigned slot=first,ephase=1u;
for(int it=first;it<nt;++it){
const int base=begin+it*64;int en[4];
if(base+128<=end){
#pragma unroll
for(int i=0;i<4;++i)en[i]=__ldg(ep+64+16*i);
}else{
#pragma unroll
for(int i=0;i<4;++i)en[i]=base+64+k0+16*i<end?__ldg(ep+64+16*i):0;
}
if(it>=R)wait_arrival(sh.empty+slot,ephase);
uint8_t* kd=sh.k[slot]+soff;uint8_t* vd=sh.v[slot]+soff;
if(base+64<=end){
#pragma unroll
for(int i=0;i<4;++i){
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
}else{
#pragma unroll
for(int i=0;i<4;++i){
const bool ok=base+k0+16*i<end;
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,ok);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,ok);
}
}
copy_arrive(sh.ready+slot);
#pragma unroll
for(int i=0;i<4;++i)e[i]=en[i];
ep+=64;slot=slot+1==R?0u:slot+1;ephase^=slot==0?1u:0u;
}
}
}else{
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
if constexpr (PDL) cudaGridDependencySynchronize();
if constexpr(PDL&&!GUARD) cudaTriggerProgrammaticLaunchCompletion();
const int kh=PAGE==1?warp>>2:tid/128,wt=tid%128,lane=tid&31,qr=PAGE==1?(warp&3)*16:(wt/32)*16;
const float scale=sm_scale*(*ks)*1.4426950408889634f;
int query_pos[2];
#pragma unroll
for(int rr=0;rr<2;++rr)query_pos[rr]=int(positions[int64_t(b)*8+qr/8+rr]);
uint32_t qraw[16];
#pragma unroll
for(int r=0;r<16;++r)qraw[r]=*reinterpret_cast<const uint32_t*>(qkv+(int64_t(b)*8+qr/8+r/8)*xstride+((pair*2+kh)*8+r%8)*D+2*lane);
#pragma unroll
for(int r=0;r<16;++r){
const __nv_bfloat162 q2=*reinterpret_cast<const __nv_bfloat162*>(&qraw[r]);
float a=__low2float(q2),c=__high2float(q2);
const float inv=rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
a*=inv;c*=inv;
r222_bf16x2(a,c);
const uint16_t pq=r222_e4m3x2(a,c);
*reinterpret_cast<uint16_t*>(sh.qq[kh]+verify_v17_vat(qr+r,2*lane))=pq;
}
R222Stage* const stg=reinterpret_cast<R222Stage*>(storage+sizeof(NativeShared<R>));
unsigned own=0u;int own_lo=0x7fffffff,own_hi=-1;
#pragma unroll
for(int j=0;j<8;++j){const int pj=int(positions[int64_t(b)*8+j]);if(pj>=begin&&pj<end){own|=1u<<j;own_lo=min(own_lo,pj);own_hi=max(own_hi,pj);}}
if(own){
const int kvh=pair*2+kh;
const float ki=fm_rcp_nr(*ks),vi=fm_rcp_nr(*vsc);
#pragma unroll
for(int jj=0;jj<2;++jj){
const int j=(warp&3)*2+jj;
if((own>>j)&1u){
const int64_t tok=int64_t(b)*8+j;
const bf16* ksrc=qkv+tok*xstride+(hq+kvh)*D;
float a=__bfloat162float(ksrc[2*lane]),c=__bfloat162float(ksrc[2*lane+1]);
const float inv=rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
a*=inv;c*=inv;
r222_bf16x2(a,c);
const uint16_t kp=r222_e4m3x2(a * ki,c * ki);
const bf16* vsrc=qkv+tok*xstride+(hq+hkv+kvh)*D;
const uint16_t vp=r222_e4m3x2(__bfloat162float(vsrc[2*lane]) * vi,__bfloat162float(vsrc[2*lane+1]) * vi);
const int64_t off=(loc[tok]*hkv+kvh)*D+2*lane;
*reinterpret_cast<uint16_t*>(kc+off)=kp;
*reinterpret_cast<uint16_t*>(vc+off)=vp;
*reinterpret_cast<uint16_t*>(&stg->nk[kh][j][2*lane])=kp;
*reinterpret_cast<uint16_t*>(&stg->nv[kh][j][2*lane])=vp;
}
}
}
const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
native_sync(kh);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
int qmin=int(positions[int64_t(b)*8]);
#pragma unroll
for(int j=1;j<8;++j)qmin=min(qmin,int(positions[int64_t(b)*8+j]));
const int hot=min(nt,max(0,min(end,qmin+1)-begin)/64);
const int src_off=pair_at(lane,kh*64+qr),dim=qr+(lane&15);
const int dst0=verify_v17_vat(dim,lane&16),dst1=verify_v17_vat(dim,32+(lane&16));
R144Ring<R> rg{0u,0u,0u};
if(nt){
r222_step<true,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin,end,lane,scale,query_pos,maxima,acc,p,stg,positions,b,own,own_lo,own_hi);
int it=1;
for(;it<hot;++it)
r222_step<false,false,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p,stg,positions,b,own,own_lo,own_hi);
for(;it<nt;++it)
r222_step<false,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p,stg,positions,b,own,own_lo,own_hi);
}
if(nt){
asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int nb=0;nb<9;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
}
#pragma unroll
for(int kb=0;kb<2;++kb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
}
}
#pragma unroll
for(int rr=0;rr<2;++rr){
const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
const int64_t off=(int64_t(row)*splits+split)*64;
#pragma unroll
for(int c=0;c<4;++c){
const int d=c*16+(lane&3)*4;
*reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(partial)+off+d)=make_uint2(
bf16_pair(acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT))),
bf16_pair(acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT))));
}
if((lane&3)==0)*reinterpret_cast<float2*>(stats+(int64_t(row)*splits+split)*2)=
make_float2(maxima[rr],acc[8][rr*2]*(1.f/(1<<P_SHIFT)));
}
}
__syncthreads();
}
template<int PAGE,int R,bool PDL=false,bool SECONDARY=false> void launch_full_verify_native(torch::Tensor q,torch::Tensor positions,
    torch::Tensor lengths,torch::Tensor kc,torch::Tensor vc,torch::Tensor table,torch::Tensor ks,
    torch::Tensor partial,torch::Tensor stats,int hq,int hkv,int page,float sm_scale,
    torch::Tensor tick,int64_t w1,int64_t w2,int64_t tmode){
  TORCH_CHECK(lengths.size(0)>=2, "verify native batch");
  TORCH_CHECK(partial.scalar_type()==(partial.size(1)>=16?at::kBFloat16:at::kFloat),"verify native: BF16 partial O at 16 / 17 splits, FP32 below (r261af)");
  auto kernel=partial.size(1)==17?full_verify_native<PAGE,R,true,PDL||SECONDARY,true>:
    full_verify_native<PAGE,R,true,PDL||SECONDARY>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(sizeof(NativeShared<R>))));
  const auto stream=at::cuda::getCurrentCUDAStream();
  static const int r172_nsm=[]{int d=0,n=0;cudaGetDevice(&d);cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,d);return n;}();
  const int r172_c=int(partial.size(1))*int(lengths.size(0))-(partial.size(1)==17&&lengths.size(0)==16?8:0);
  const int r172_w=(PAGE==1&&hkv==2&&lengths.size(0)>=2&&lengths.size(0)<=64&&partial.size(1)<=32&&r172_c>r172_nsm)?
    int(std::min<int64_t>(2000,r172_c>2*r172_nsm?w2:w1)):0;
  int* const r172_t=r172_w>0&&(tmode&3)>0&&tick.numel()>=640?tick.data_ptr<int>():nullptr;
  const int r172_m=int(tmode&7)|(r172_c>2*r172_nsm?8:0);
  if constexpr (PDL) {  // v27c: PDL launch at every B/page/ring
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1),hkv/2,lengths.size(0)); cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = sizeof(NativeShared<R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()),positions.data_ptr<int64_t>(),lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()),reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(),ks.data_ptr<float>(),reinterpret_cast<float*>(partial.data_ptr()),stats.data_ptr<float>(),hq,hkv,page,table.stride(0),sm_scale,r172_w,r172_m,r172_t));
  } else {
  kernel<<<dim3(partial.size(1),hkv/2,lengths.size(0)),384,sizeof(NativeShared<R>),stream>>>(
    reinterpret_cast<const uint8_t*>(q.data_ptr()),positions.data_ptr<int64_t>(),lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()),reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(),ks.data_ptr<float>(),reinterpret_cast<float*>(partial.data_ptr()),stats.data_ptr<float>(),hq,hkv,page,table.stride(0),sm_scale,r172_w,r172_m,r172_t);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(128) void full_combine(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int rows, int hq, int hkv, int splits, int xstride) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row < rows) finish_warp(partial, stats, qkv, out, *vs, row, hq, hkv, splits, xstride);
}

__device__ __forceinline__ int slide_at(int row, int chunk) {
  return row * D + ((chunk ^ ((row >> 1) & 3)) << 4);
}
template<int L, int SC> struct SlideShared {
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : 576);
  static constexpr int NW = L == 1 ? 8 : 4;
  static constexpr int ROWS = L == 1 ? G : 2 * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];
    } kv;
    struct Part {
      float acc[NW][8 * MRW][D + 4];
      float stat[NW][8 * MRW][2];
    } part;
  } arena;
  float inbox[RPC][SC][D + 2];
  uint32_t qfrag_s[L != 1 && (R186_QF16_SLIDE2 || R186_QF16_ONE) ? 16 : 8][32];
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  alignas(16) bf16 gate[RPC][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
  alignas(8) uint64_t r148_mbox;
  alignas(8) int64_t r227_cloc;
};

template<int L, int SC>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(L == 1 ? 256 : 128, 3) slide2(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = SlideShared<L, SC>;
  constexpr int KPC = SS::KPC, ROWS = SS::ROWS, RPC = SS::RPC, NW = SS::NW;
  constexpr int RG = 1, KP = NW, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  constexpr bool QF = R186_QF16_SLIDE2;
  constexpr int QW = QF && MR == 2 ? 8 : 4;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y % hkv, b = blockIdx.z;
  const int qbase = L == 1 ? 0 : (blockIdx.y / hkv) * ROWS;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += NW * 32) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + (qbase + r) / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + (qbase + rr) / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  const int seq = seqlens[b];
  const int p0 = int(pos[qbase / G]), plast = int(pos[(qbase + ROWS - 1) / G]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(qbase + rg * 16 + lane / 4 + rr * 8) / G]);
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (ROWS / G - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  const int begin = first + rank * chunk;
  const int end = min(begin + chunk + (rank == SC - 1 ? ROWS / G - 1 : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += NW)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  for (int j = warp; j < L; j += NW) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0 && qbase == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  uint32_t qfrag[2][QW] = {};
  if (warp == 0) {
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = (qbase + r) / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      if constexpr (QF) {
        #pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int d = z * 16 + (lane & 3) * 4 + e;
          float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
          if (rope) {
            const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
            a = old * cs - c * sn; c = old * sn + c * cs;
          }
          qfrag[z / 2][MR * (2 * (z % 2) + e / 2) + rr] = f16_pair(round_bf16(a), round_bf16(c));
        }
      }
    }
  }
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < QW; ++b) sh.qfrag_s[a * QW + b][lane] = qfrag[a][b];
  }
  __syncthreads();
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < QW; ++b) qfrag[a][b] = sh.qfrag_s[a * QW + b][lane];
  if (end > seq) {
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          if constexpr (QF) r186_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    float* dst = cluster.map_shared_rank(&sh.inbox[r % RPC][rank][0], r / RPC);
    dst[lane] = a0 * (1.f / (1 << P_SHIFT));
    dst[lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      dst[D] = m;
      dst[D + 1] = l;
    }
  }
  cluster.sync();
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + (qbase + r) / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}

template<int L, int SC, bool A35 = false>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(L == 1 ? 256 : 128, 3) slide2_one_pdl(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = SlideShared<L, SC>;
  constexpr bool R244_E1K = R244_E1 && (A35 || L != 1), R244_E2K = R244_E2 && (A35 || L != 1);
  constexpr int LOC = A35 && L == 1 && SC == 8 ? R227_D1S_LOC : 0;
  constexpr int DIRECT = A35 && L == 1 && SC == 8 ? R227_D1S_DIRECT : 0;
  constexpr int KPC = SS::KPC, ROWS = SS::ROWS, RPC = SS::RPC, NW = SS::NW;
  constexpr int RG = 1, KP = NW, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  constexpr bool QF = A35 ? R186_QF16_A35 : R186_QF16_ONE && L != 1;
  constexpr int QW = QF && MR == 2 ? 8 : 4;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  (void)cluster;
  r148_init(&sh.r148_mbox, SC * RPC * (D + 2) * 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y % hkv, b = blockIdx.z;
  const int qbase = L == 1 ? 0 : (blockIdx.y / hkv) * ROWS;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  const int seq = seqlens[b];
  const int p0 = int(pos[qbase / G]), plast = int(pos[(qbase + ROWS - 1) / G]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(qbase + rg * 16 + lane / 4 + rr * 8) / G]);
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;
  const float kinv = 1.f / kscale, vinv = 1.f / vscale;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (ROWS / G - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  constexpr int R261AS_XR = L == 1 ? SC - 1 : 1;
  constexpr int R261AS_EX = ROWS / G - 1;
  const int begin = first + rank * chunk + (rank > R261AS_XR ? R261AS_EX : 0);
  const int end = min(begin + chunk + (rank == R261AS_XR ? R261AS_EX : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  if constexpr (LOC == 2 && R177_S && L == 1) {
    if (tid == NW * 32 - 1 && begin < end && end > seq) r227_loc_copy(&sh.r227_cloc, loc + int64_t(b) * L);
  }
  constexpr int R244_NE = ((ROWS + 2 * L + RPC) * 8 + NW * 32 - 1) / (NW * 32);
  const bf16* r244_src[R244_E1K ? R244_NE : 1] = {};
  uint32_t r244_dst[R244_E1K ? R244_NE : 1] = {};
  if constexpr (R244_E1K) {
    #pragma unroll
    for (int k = 0; k < R244_NE; ++k) {
      const int i = tid + k * NW * 32;
      const int r = i / 8, c = (i % 8) * 8;
      const bf16* src = qkv;
      bf16* dst = &sh.qs[0][0];
      if (r < ROWS) {
        src = qkv + (int64_t(b) * L + (qbase + r) / G) * xstride + (kh * G + r % G) * D;
        dst = &sh.qs[r][0];
      } else if (r < ROWS + 2 * L) {
        const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
        src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
        dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
      } else {
        const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
        src = qkv + (int64_t(b) * L + (qbase + rr) / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
        dst = &sh.gate[g][0];
      }
      r244_src[k] = src + c;
      r244_dst[k] = i < (ROWS + 2 * L + RPC) * 8 ? uint32_t(__cvta_generic_to_shared(dst + c)) : 0u;
    }
  }
  if constexpr (R244_E2K) {
    if (rope)
      for (int j = warp; j < L; j += NW)
        rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  }
  if constexpr (!A35 && L == 8) cudaTriggerProgrammaticLaunchCompletion();
  asm volatile("" :: "f"(kinv), "f"(vinv));
  cudaGridDependencySynchronize();
  if constexpr (A35 || L != 8)
    cudaTriggerProgrammaticLaunchCompletion();
  if constexpr (R244_E1K) {
    #pragma unroll
    for (int k = 0; k < R244_NE; ++k)
      if (r244_dst[k] != 0u)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(r244_dst[k]), "l"(r244_src[k]) : "memory");
  }
  if constexpr (LOC == 1 && R177_S && L == 1) {
    static_assert((ROWS + 2 * L + RPC) * 8 <= NW * 32 - 1, "r227: the loc thread has no entry copy");
    if (tid == NW * 32 - 1 && begin < end && end > seq) r227_loc_copy(&sh.r227_cloc, loc + int64_t(b) * L);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if constexpr (R177_S && L == 1) {
    const bool r154_owner = begin < end && end > seq;
    if (r154_owner && warp == NW - 1) {
      const int j = 0;
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = fm_rsqrt(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    r222_bf16x2(k0, k1);
    const uint16_t kp = r222_e4m3x2(k0 * kinv, k1 * kinv);
    const uint16_t vp = r222_e4m3x2(__low2float(vb2) * vinv, __high2float(vb2) * vinv);
    if constexpr (DIRECT != 0) {
      const int r227_o = slide_at(seq - begin, lane >> 3) + ((2 * lane) & 15);
      *reinterpret_cast<uint16_t*>(sh.arena.kv.k + r227_o) = kp;
      *reinterpret_cast<uint16_t*>(sh.arena.kv.v + r227_o) = vp;
    }
      const int64_t off = ((LOC != 0 ? sh.r227_cloc : loc[int64_t(b) * L + j]) * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  } else {
  constexpr bool R244_V1L = R244_V1 && L != 1;
  const bool r244_need = !R244_V1L || end > seq || (rank == 0 && qbase == 0);
  for (int j = R244_V1L ? warp - 1 : warp; r244_need && (!R244_V1L || warp >= 1) && j < L;
       j += R244_V1L ? NW - 1 : NW) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = fm_rsqrt(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    r222_bf16x2(k0, k1);
    const uint16_t kp = r222_e4m3x2(k0 * kinv, k1 * kinv);
    const uint16_t vp = r222_e4m3x2(__low2float(vb2) * vinv, __high2float(vb2) * vinv);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0 && qbase == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  }
  uint32_t qfrag[2][QW] = {};
  if (warp == 0) {
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = (qbase + r) / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = fm_rsqrt(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    if constexpr (QF && A35) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(&sh.qs[r][16 * (lane & 3)]);
      const uint4 w1 = *reinterpret_cast<const uint4*>(&sh.qs[r][16 * (lane & 3) + 8]);
      const uint32_t wq[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = 16 * (lane & 3) + 2 * k;
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&wq[k]);
        float a = __low2float(p2) * inv, c = __high2float(p2) * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        r222_bf16x2(a, c);
        qfrag[k / 4][k % 4] = f16_pair(a, c);
      }
    } else {
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      if constexpr (QF) {
        #pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int d = z * 16 + (lane & 3) * 4 + e;
          float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
          if (rope) {
            const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
            a = old * cs - c * sn; c = old * sn + c * cs;
          }
          r222_bf16x2(a, c);
          qfrag[z / 2][MR * (2 * (z % 2) + e / 2) + rr] = f16_pair(a, c);
        }
      }
    }
    }
  }
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < QW; ++b) sh.qfrag_s[a * QW + b][lane] = qfrag[a][b];
  }
  __syncthreads();
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < QW; ++b) qfrag[a][b] = sh.qfrag_s[a * QW + b][lane];
  if constexpr (DIRECT == 2 && R177_S && L == 1) { if (end > seq) __syncthreads(); }
  if constexpr (DIRECT == 3 && R177_S && L == 1) __syncwarp();
  if (!(DIRECT != 0 && R177_S && L == 1) && end > seq) {
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  if constexpr (A35) {
    static_assert(L == 1 && SC == 8, "a35's geometry is decode-only, eight CTAs per cluster");
  uint32_t qb[4][2];
  if constexpr (L == 1 && SC == 8) {
    if constexpr (QF) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qb[j][0] = qfrag[j / 2][(j % 2) * 2];
        qb[j][1] = qfrag[j / 2][(j % 2) * 2 + 1];
      }
    }
  }
    const int g = lane >> 2, t4 = lane & 3;
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[4][4] = {};
    for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
      float scores[2][4] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int kr0 = c0 + kb * 16 + g, kr1 = kr0 + 8;
        const uint4 k0 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr0, t4));
        const uint4 k1 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr1, t4));
        const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w};
        const uint32_t w1[4] = {k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          mma_f16(scores[kb], fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]),
                  fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]), qb[j][0], qb[j][1]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int key = begin + kr0 + r * 8;
          const bool valid = key < end && key <= qpos[0] && key > qpos[0] - window;
          scores[kb][2 * r] = valid ? scores[kb][2 * r] * scale : -INFINITY;
          scores[kb][2 * r + 1] = valid ? scores[kb][2 * r + 1] * scale : -INFINITY;
        }
      }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = -INFINITY;
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          m = fmaxf(m, scores[kb][h]);
          m = fmaxf(m, scores[kb][h + 2]);
        }
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        m = fmaxf(maxima[h], m);
        const float alpha = sums[h] > 0.f ? exp2_fast(maxima[h] - m) : 0.f;
        const float mp = m - P_SHIFT;
        float total = 0.f;
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            float& s = scores[kb][h + 2 * r];
            s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
            total += s;
          }
        }
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          total += __shfl_xor_sync(0xffffffffu, total, o);
        maxima[h] = m;
        sums[h] = fmaf(alpha, sums[h], total * (1.f / (1 << P_SHIFT)));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          acc[c][h] *= alpha;
          acc[c][h + 2] *= alpha;
        }
      }
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint32_t b0 = movm_trans(f16_pair(scores[kb][0], scores[kb][1]));
        const uint32_t b1 = movm_trans(f16_pair(scores[kb][2], scores[kb][3]));
        const int vr = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(vr, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o),
                    fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
          }
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4][c * 16 + 2 * g]) =
          make_float2(acc[c][0], acc[c][2]);
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4 + 1][c * 16 + 2 * g]) =
          make_float2(acc[c][1], acc[c][3]);
    }
    if (g == 0) {
      sh.arena.part.stat[warp][2 * t4][0] = maxima[0];
      sh.arena.part.stat[warp][2 * t4][1] = sums[0];
      sh.arena.part.stat[warp][2 * t4 + 1][0] = maxima[1];
      sh.arena.part.stat[warp][2 * t4 + 1][1] = sums[1];
    }
  }
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; !A35 && c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          if constexpr (QF) r186_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    bool r261as_full = begin + c0 + 31 < end;
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr)
      r261as_full = r261as_full && begin + c0 + 31 <= qpos[rr] && begin + c0 > qpos[rr] - window;
    if (r261as_full) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb)
        #pragma unroll
        for (int e = 0; e < 2 * MR; ++e) scores[nb][e] *= scale;
    } else {
      #pragma unroll
      for (int rr = 0; rr < MR; ++rr)
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb)
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
            float& s = scores[nb][rr * 2 + e];
            s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          }
    }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) m = fmaxf(m, scores[nb][rr * 2 + e]);
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < (A35 ? 0 : MR); ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      const float2 av = *reinterpret_cast<const float2*>(&sh.arena.part.acc[w][lr][2 * lane]);
      a0 = fmaf(wt, av.x, a0);
      a1 = fmaf(wt, av.y, a1);
      l = fmaf(wt, ls, l);
    }
    const float r148_v0 = a0 * (1.f / (1 << P_SHIFT));
    const float r148_v1 = a1 * (1.f / (1 << P_SHIFT));
    r261as_push2(&sh.inbox[r % RPC][rank][0], r / RPC, &sh.r148_mbox, r148_v0, r148_v1, m, l, lane);
  }
  __syncthreads();
  r148_wait(&sh.r148_mbox);
  for (int i = warp; i < RPC; i += NW) {
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const float sg0 = fm_sig(__low2float(g2)), sg1 = fm_sig(__high2float(g2));
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = fm_div(vscale, denom);
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = fm_rsqrt(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const int64_t row = (int64_t(b) * L + (qbase + r) / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(x * inv * sg0, y * inv * sg1);
  }
}


__device__ __forceinline__ float r71_load_scale(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t r71_load_gate(const bf16* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float2 r71_load_partial(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float2 r261af_load_partial16(const float* p) {
  uint32_t u;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(u) : "l"(p) : "memory");
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

template<bool PDL = false, bool PB2 = false>
__global__ __launch_bounds__(PB2 ? 512 : 256) void r60_combine_bulk(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int splits, int xstride) {
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
  extern __shared__ __align__(128) uint8_t r60_storage[];
  float* staged=reinterpret_cast<float*>(r60_storage);
  uint64_t* bar=reinterpret_cast<uint64_t*>(r60_storage+65536);
  constexpr int NR = PB2 ? 2 : 1;
  __shared__ float weight[NR * 256], red[NR * 8][D], wmax[NR * 8], wden[NR * 8];
  const int tid = threadIdx.x, lane = tid & 31;
  const int hh = PB2 ? (tid >> 5) & 1 : 0, warp = PB2 ? tid >> 6 : tid >> 5;
  const int t = PB2 ? warp * 32 + lane : tid;
  const int row = PB2 ? 2 * blockIdx.x + hh : blockIdx.x;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(PB2 ? row >> 1 : row) * splits * D;
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) {
    cudaGridDependencySynchronize();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  if(tid==0){native_init(bar,1);asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");}
  __syncthreads();
  if(tid==0){
    uint32_t addr=uint32_t(__cvta_generic_to_shared(bar));
    uint32_t dst=uint32_t(__cvta_generic_to_shared(staged));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],65536;"::"r"(addr):"memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],65536,[%2];"::"r"(dst),"l"(pv),"r"(addr):"memory");
  }
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (t < splits) s2 = load2(st + t * 2);
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[hh * 8 + warp] = wm;
  __syncthreads();
  float m = wmax[hh * 8];
  #pragma unroll
  for (int w = 1; w < 8; ++w) m = fmaxf(m, wmax[hh * 8 + w]);
  const float w = t < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[hh * 256 + t] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[hh * 8 + warp] = wd;
  __syncthreads();
  wait_arrival(bar,0u);
  if constexpr (PB2) r166_discard(pv+tid*32);  // r166 (C): the staged pair's 512 lines
  else {r166_discard(pv+(2*tid)*32);r166_discard(pv+(2*tid+1)*32);}  // r166 (C): the staged row's 512 lines
  if(splits%16==0&&t<splits/16)r166_discard(st+t*32);
  float2 a=make_float2(0.f,0.f);
  #pragma unroll
  for(int i=0;i<32;++i){
    const int s=warp+i*8;
    float2 v;
    if constexpr (PB2) {
      const uint32_t u=reinterpret_cast<const uint32_t*>(staged)[(hh*256+s)*32+lane];
      v=make_float2(__uint_as_float(u<<16),__uint_as_float(u&0xffff0000u));
    } else v=*reinterpret_cast<const float2*>(staged+s*64+2*lane);
    float ws=weight[hh*256+s];a.x=fmaf(ws,v.x,a.x);a.y=fmaf(ws,v.y,a.y);
  }
  red[hh * 8 + warp][2 * lane] = a.x; red[hh * 8 + warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < 8; ++ww) { x += red[hh * 8 + ww][2 * lane]; y += red[hh * 8 + ww][2 * lane + 1]; denom += wden[hh * 8 + ww]; }
  const float scale = fm_div(vscale, denom);
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = fm_rsqrt(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv * fm_sig(__low2float(gate_pair)));
  dst[1] = __float2bfloat16_rn(y * inv * fm_sig(__high2float(gate_pair)));
}
__global__ __launch_bounds__(256) void full_combine_wide(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int splits, int xstride) {
  __shared__ float weight[256], red[8][D], wmax[8], wden[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  cudaTriggerProgrammaticLaunchCompletion();
  float2 v[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int s = warp + i * 8;
    v[i] = s < splits ? r71_load_partial(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int s = warp + i * 8;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < 8; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}

template<int S, bool PDL = false> __global__ __launch_bounds__(128) void r60_combine_warp(
    const float* __restrict__ partial,const float* __restrict__ stats,
    const bf16* __restrict__ qkv,bf16* __restrict__ out,const float* __restrict__ vs,
    int rows,int hq,int hkv,int xstride) {
  if constexpr (PDL) { if (gridDim.x <= 512u) cudaTriggerProgrammaticLaunchCompletion(); }
  int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
  if(row>=rows)return;
  constexpr bool PB=S>=16;
  const float* st=stats+int64_t(row)*S*2;
  const float* pv=partial+int64_t(row)*S*(PB?32:64);
  const float vscale = r71_load_scale(vs);
  const uint32_t gate_raw = r71_load_gate(qkv+int64_t(row/hq)*xstride+(hq+2*hkv)*64+(row%hq)*64+lane*2);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();
  float2 meta=lane<S?load2(st+lane*2):make_float2(-INFINITY,0.f);
  float2 v[S];
  #pragma unroll
  for(int s=0;s<S;++s){
    if constexpr(S==17){
      const bool live=s!=16||__shfl_sync(0xffffffffu,meta.y,16)>0.f;
      v[s]=live?(PB?r261af_load_partial16(pv+s*32+lane):r71_load_partial(pv+s*64+lane*2)):make_float2(0.f,0.f);
    }else v[s]=PB?r261af_load_partial16(pv+s*32+lane):r71_load_partial(pv+s*64+lane*2);
  }
  float m=max_group<32>(meta.x);
  float w=lane<S&&meta.y>0?exp2_fast(meta.x-m):0.f;
  float denom=sum_group<32>(w*meta.y);
  float x=0,y=0;
  #pragma unroll
  for(int s=0;s<S;++s){float a=__shfl_sync(0xffffffffu,w,s);x=fmaf(a,v[s].x,x);y=fmaf(a,v[s].y,y);}
  __syncwarp();  // r166 (C): every lane's partial and stats loads are consumed: drop the row's lines from L2
  for(int l=lane;l<(PB?S:2*S);l+=32)r166_discard(pv+l*32);
  if constexpr(S%16==0){if(lane<S/16)r166_discard(st+lane*32);}
  float sc,inv;
  if constexpr (PDL) sc=fm_div(vscale,denom); else sc=vscale/denom;
  x=round_bf16(x*sc);y=round_bf16(y*sc);
  const float ms=sum_group<32>(x*x+y*y)*(1.f/64)+1e-5f;
  if constexpr (PDL) inv=fm_rsqrt(ms); else inv=rsqrtf(ms);
  bf16* dst=out+int64_t(row)*64+lane*2;
  if constexpr (PDL) {
    dst[0]=__float2bfloat16_rn(x*inv*fm_sig(__low2float(gate_pair)));
    dst[1]=__float2bfloat16_rn(y*inv*fm_sig(__high2float(gate_pair)));
  } else {
    dst[0]=__float2bfloat16_rn(x*inv/(1.f+__expf(-__low2float(gate_pair))));
    dst[1]=__float2bfloat16_rn(y*inv/(1.f+__expf(-__high2float(gate_pair))));
  }
}

template<int SPLITS, bool PDL = false>
__global__ __launch_bounds__(128) void full_combine_fixed(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int unused_splits, int xstride) {
  constexpr int splits = SPLITS, W = 4;
  __shared__ float weight[W * 32], red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  float2 v[(SPLITS + W - 1) / W];
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    v[i] = s < splits ? r71_load_partial(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < W; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}


__global__ __launch_bounds__(128) void full_combine_small(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int unused_splits, int xstride) {
  constexpr int SPLITS = 16, W = 4;
  const int splits = unused_splits;
  __shared__ float weight[W * 32], red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < W; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  float2 v[(SPLITS + W - 1) / W];
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    v[i] = s < splits ? load2(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = *vs / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  const bf16* g = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane;
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__bfloat162float(g[0]))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__bfloat162float(g[1]))));
}


template<bool ROPE, bool PDL = false, bool QF16 = false>
__global__ __launch_bounds__(128) void prepare_full(
    const bf16* qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc,
    uint8_t* __restrict__ q, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const float* __restrict__ freq, int tokens, int hq, int hkv, int xstride) {
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
  const int lane = threadIdx.x & 31;
  const int u = blockIdx.x * 4 + threadIdx.x / 32;
  const int tok = u / (hq + hkv), h = u % (hq + hkv);
  float r261_ki = 1.f, r261_vi = 1.f;
  int64_t r261_slot = 0;
  if (h >= hq && u < tokens * (hq + hkv)) {
    const float kscale = *ks, vscale = *vs;
    r261_slot = loc[tok];
    r261_ki = 1.f / kscale; r261_vi = 1.f / vscale;
  }
  if constexpr (PDL) cudaGridDependencySynchronize();
  if (u >= tokens * (hq + hkv)) return;
  const bf16* src = qkv + int64_t(tok) * xstride + h * D;
  float a = __bfloat162float(src[2 * lane]), b = __bfloat162float(src[2 * lane + 1]);
  uint32_t r261_v = 0;
  if (h >= hq) r261_v = r71_load_gate(src + hkv * D + 2 * lane);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  a *= inv; b *= inv;
  if constexpr (ROPE) {
    float sn, cs;
    rope_sincos(float(positions[tok]) * freq[lane], &sn, &cs);
    const float old = a;
    a = old * cs - b * sn; b = old * sn + b * cs;
  }
  a = round_bf16(a); b = round_bf16(b);
  if (h < hq) {
    if constexpr (QF16) {
      *reinterpret_cast<uint32_t*>(q + ((int64_t(tok) * hq + h) * D + 2 * lane) * 2) = f16_pair(a, b);
    } else {
    const uint16_t p = uint16_t(fp8(a)) | (uint16_t(fp8(b)) << 8);
    *reinterpret_cast<uint16_t*>(q + (int64_t(tok) * hq + h) * D + 2 * lane) = p;
    }
  } else {
    const int kh = h - hq;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&r261_v);
    const float ki = r261_ki, vi = r261_vi;
    const uint16_t kp = uint16_t(fp8(a * ki)) | (uint16_t(fp8(b * ki)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(v) * vi)) |
      (uint16_t(fp8(__high2float(v) * vi)) << 8);
    const int64_t off = (r261_slot * hkv + kh) * D + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + off) = kp;
    *reinterpret_cast<uint16_t*>(vc + off) = vp;
  }
}

__device__ __forceinline__ float as_bf16(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float as_bf16(__half x) { return round_bf16(__half2float(x)); }
template<typename T>
__global__ __launch_bounds__(128) void post_full(const T* __restrict__ att,
    const bf16* __restrict__ qkv, bf16* __restrict__ out, int rows,
    int hq, int hkv, int xstride) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) return;
  const float a = as_bf16(att[int64_t(row) * D + 2 * lane]);
  const float b = as_bf16(att[int64_t(row) * D + 2 * lane + 1]);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  const bf16* g = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D;
  const uint32_t p = bf16_pair(
    a * inv / (1.f + __expf(-__bfloat162float(g[2 * lane]))),
    b * inv / (1.f + __expf(-__bfloat162float(g[2 * lane + 1]))));
  *reinterpret_cast<uint32_t*>(out + int64_t(row) * D + 2 * lane) = p;
}
template<int L, int SC> void launch_slide2(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide2<L, SC>;
  const int smem = int(sizeof(SlideShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(SC, hkv * (L == 1 ? 1 : 4), qkv.size(0)), SlideShared<L, SC>::NW * 32, smem, stream>>>(
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int L, int N, int PAGE, int R, bool FUSE = false, bool PDL = false> void launch_full_split(torch::Tensor q,
    torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor partial, torch::Tensor stats,
    int hq, int hkv, int page, float sm_scale, const bf16* qkv = nullptr, const int64_t* loc = nullptr,
    const float* vsc = nullptr, int xstride = 0) {
  auto kernel = full_split<L, N, PAGE, R, FUSE, PDL>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (sizeof(FullShared<L, N, R>) > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(sizeof(FullShared<L, N, R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1), hkv / 2, lengths.size(0)); cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = sizeof(FullShared<L, N, R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    FUSE ? nullptr : reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(),
    lengths.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, table.stride(0), sm_scale, qkv, loc, vsc, xstride));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int PAGE, int R, bool PDL = false> void launch_full_dec(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor partial,
    torch::Tensor stats, int hq, int hkv, int page, float sm_scale) {
  auto kernel = full_dec<PAGE, R, PDL>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (sizeof(FullShared<1, 64, R>) > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(sizeof(FullShared<1, 64, R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1), hkv / 2, lengths.size(0)); cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = sizeof(FullShared<1, 64, R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
    reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), table.data_ptr<int>(),
    ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(), hq, hkv, page, table.stride(0), sm_scale));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<class Kernel, class... Args>
void r91_secondary(Kernel kernel, dim3 grid, dim3 block, int smem,
                   cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem;
  cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

template<class Kernel>
int r167_cap_smem(Kernel kernel, int threads, int smem, int cap) {
  int dev = 0, optin = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes fa;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
  const int top = optin - int(fa.sharedSizeBytes);
  if (top <= smem) return smem;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, top));
  auto occ = [&](int s) {
    int o = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, kernel, threads, s));
    return o;
  };
  if (occ(smem) <= cap) return smem;
  const int otop = occ(top);
  if (otop < 1 || otop > cap) return smem;
  int lo = smem, hi = top;
  while (hi - lo > 128) {
    const int mid = (lo + hi) / 2 / 128 * 128;
    if (mid <= lo) break;
    if (occ(mid) > cap) lo = mid; else hi = mid;
  }
  return hi;
}

template<int PAGE, int R> void launch_full_verify_v3(torch::Tensor q, torch::Tensor positions,
    torch::Tensor lengths, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor partial, torch::Tensor stats, int hq, int hkv, int page, float sm_scale) {
  auto kernel = full_verify_v3<PAGE, R>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(VerifySharedV3<R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(partial.size(1), hkv / 2, lengths.size(0)), 256, sizeof(VerifySharedV3<R>), stream>>>(
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, table.stride(0), sm_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__device__ __forceinline__ uint64_t wg_desc(const void* p, int lbo, int sbo, int mode) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(lbo >> 4) << 16) | (uint64_t(sbo >> 4) << 32) |
         (uint64_t(mode) << 62);
}
__device__ __forceinline__ void wg_qk64(float (&c)[8][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3])
    ,
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]), "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]), "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]), "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}
template<int R, int C> __device__ __forceinline__ void wg_keep(float (&c)[R][C]) {
  #pragma unroll
  for (int i = 0; i < R; ++i)
    #pragma unroll
    for (int j = 0; j < C; ++j) asm volatile("" : "+f"(c[i][j]) :: "memory");
}
template<int R> __device__ __forceinline__ void wg_keep_u(uint32_t (&a)[R][4]) {
  #pragma unroll
  for (int i = 0; i < R; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
}


template<int L, int SC, int NW = 8> struct DecodeShared {
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : 576);
  static constexpr int ROWS = L * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];
      alignas(1024) uint16_t vh[L == 1 ? 8 : KPC * D];
    } kv;
    struct Part {
      float acc[NW][8 * MRW][D + 4];
      float stat[NW][8 * MRW][2];
    } part;
  } arena;
  float inbox[RPC][SC][D + 2];
  uint32_t qfrag_s[L == 1 ? 8 : 1][32];
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  alignas(16) bf16 gate[RPC][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
  alignas(8) uint64_t r148_mbox;
  alignas(8) int64_t r227_cloc;
};

__device__ __forceinline__ unsigned long long r147_timer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

static_assert(sizeof(SlideShared<1, 8>) == 37888 && sizeof(DecodeShared<1, 8, 4>) == 38912, "r227: the cache_loc slot must ride in the alignment padding");
template<int L, int SC, int NW = 8, int Q1 = 0, int ARM = 0>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(NW * 32, L == 1 ? 3 : 2) slide_decode(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = DecodeShared<L, SC, NW>;
  constexpr int LOC = ARM == 4 ? R227_D16S_LOC : 0, WARP = ARM == 4 ? R227_D16S_WARP : 0;
  constexpr int DIRECT = ARM == 4 ? R227_D16S_DIRECT : 0;
  constexpr int KPC = SS::KPC, ROWS = L * G, RPC = SS::RPC;
  constexpr int RG = L == 1 ? 1 : 4, KP = NW / RG, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  constexpr bool A37 = R261AS_A37 && L == 1 && SC == 8 && NW == 4 && Q1 == 1 && ARM == 4;
  constexpr bool QF = R186_QF16_DECODE && L == 1 && (ARM != 4 || R201_QF16_D16S) && !A37;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  (void)cluster;
  r148_init(&sh.r148_mbox, SC * RPC * (D + 2) * 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y, b = blockIdx.z;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  const int seq = seqlens[b];
  const int p0 = int(pos[0]), plast = int(pos[L - 1]);
  int qpos[MR];
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;
  const float kinv = 1.f / kscale, vinv = 1.f / vscale;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  const int kpc = min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ);
  const int begin = first + rank * kpc;
  const int end = min(begin + kpc, plast + 1);
  const int* pt = table + int64_t(b) * table_stride;
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  unsigned long long t0 = 0, phase = 0;
  if constexpr (ARM >= 3) {
    t0 = r147_timer();
    constexpr unsigned int ns = ARM == 3 ? 500 : ARM == 4 ? 600 : 700;
    phase = ((static_cast<unsigned int>((b * SC + rank) * 2654435761u) >> 29) * ns) / 8;
  }
  for (int i = 0; i < NP; ++i) {
    if constexpr (ARM >= 3) {
      constexpr unsigned long long ns = ARM == 3 ? 500 : ARM == 4 ? 600 : 700;
      if constexpr (ARM == 4) { if (i > 1) asm volatile("cp.async.wait_group 1;" ::: "memory"); }
      else if (i > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
      if constexpr (ARM != 6) {
        const unsigned long long due = t0 + phase + i * ns;
        while (r147_timer() < due) __nanosleep(64);
      }
    }
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
    if constexpr (ARM >= 3) asm volatile("cp.async.commit_group;" ::: "memory");
  }
  if constexpr (LOC == 2 && ARM == 4) {
    if (tid == NW * 32 - 1 && begin <= seq && seq < end) r227_loc_copy(&sh.r227_cloc, loc + int64_t(b) * L);
  }
  constexpr int R244_NE = ((ROWS + 2 * L + RPC) * 8 + NW * 32 - 1) / (NW * 32);
  const bf16* r244_src[R244_E1 ? R244_NE : 1] = {};
  uint32_t r244_dst[R244_E1 ? R244_NE : 1] = {};
  if constexpr (R244_E1) {
    #pragma unroll
    for (int k = 0; k < R244_NE; ++k) {
      const int i = tid + k * NW * 32;
      const int r = i / 8, c = (i % 8) * 8;
      const bf16* src = qkv;
      bf16* dst = &sh.qs[0][0];
      if (r < ROWS) {
        src = qkv + (int64_t(b) * L + r / G) * xstride + (kh * G + r % G) * D;
        dst = &sh.qs[r][0];
      } else if (r < ROWS + 2 * L) {
        const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
        src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
        dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
      } else {
        const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
        src = qkv + (int64_t(b) * L + rr / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
        dst = &sh.gate[g][0];
      }
      r244_src[k] = src + c;
      r244_dst[k] = i < (ROWS + 2 * L + RPC) * 8 ? uint32_t(__cvta_generic_to_shared(dst + c)) : 0u;
    }
  }
  if constexpr (R244_E2) {
    if (rope)
      for (int j = warp; j < L; j += NW)
        rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  }
  asm volatile("" :: "f"(kinv), "f"(vinv));
  cudaGridDependencySynchronize();
  if constexpr (ARM == 4) cudaTriggerProgrammaticLaunchCompletion();  // r168 (c): decode 16: o may launch now
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(rg * 16 + lane / 4 + rr * 8) / G]);
  if constexpr (R244_E1) {
    #pragma unroll
    for (int k = 0; k < R244_NE; ++k)
      if (r244_dst[k] != 0u)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(r244_dst[k]), "l"(r244_src[k]) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if ((WARP != 0 && ARM == 4) ? (warp == NW - 1 && begin <= seq && seq < end)
                              : (warp < L && (ARM == 0 || (begin <= seq && seq < end)))) {
    const int j = (WARP != 0 && ARM == 4) ? 0 : warp;
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = fm_rsqrt(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    r222_bf16x2(k0, k1);
    const uint16_t kp = r222_e4m3x2(k0 * kinv, k1 * kinv);
    const uint16_t vp = r222_e4m3x2(__low2float(vb2) * vinv, __high2float(vb2) * vinv);
    if constexpr (DIRECT != 0 && ARM == 4) {
      const int r227_o = slide_at(seq - begin, lane >> 3) + ((2 * lane) & 15);
      *reinterpret_cast<uint16_t*>(sh.arena.kv.k + r227_o) = kp;
      *reinterpret_cast<uint16_t*>(sh.arena.kv.v + r227_o) = vp;
    } else {
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    }
    if (ARM != 0 || rank == 0) {
      const int64_t off = (((LOC != 0 && ARM == 4) ? sh.r227_cloc : loc[int64_t(b) * L + j]) * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  uint32_t qfrag[2][4] = {};
  if (L != 1 || Q1 == 0 || warp == 0) {
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = r / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = fm_rsqrt(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      if constexpr (QF) {
        #pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int d = z * 16 + (lane & 3) * 4 + e;
          float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
          if (rope) {
            const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
            a = old * cs - c * sn; c = old * sn + c * cs;
          }
          r222_bf16x2(a, c);
          qfrag[z / 2][MR * (2 * (z % 2) + e / 2) + rr] = f16_pair(a, c);
        }
      } else {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        r222_bf16x2(a, c);
        packed |= uint32_t(r222_e4m3x2(a, c)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
      }
    }
  }
  if constexpr (A37) {
    uint32_t w[4] = {qfrag[0][0], qfrag[0][2], qfrag[1][0], qfrag[1][2]};
    uint32_t v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = __shfl_xor_sync(0xffffffffu, w[j ^ 1], 1);
      v[j] = ((lane ^ j) & 1) ? x : w[j];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = __shfl_xor_sync(0xffffffffu, v[j ^ 2], 2);
      const uint32_t packed = ((lane ^ j) & 2) ? x : v[j];
      sh.qfrag_s[2 * j][lane] = fp8x2_f16_lo(packed);
      sh.qfrag_s[2 * j + 1][lane] = fp8x2_f16_hi(packed);
    }
  } else if constexpr (L == 1 && Q1 == 1) {
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int b = 0; b < 4; ++b) sh.qfrag_s[a * 4 + b][lane] = qfrag[a][b];
  }
  }
  uint32_t qb[A37 ? 4 : 1][2] = {};
  __syncthreads();
  if constexpr (A37) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      qb[j][0] = sh.qfrag_s[2 * j][lane];
      qb[j][1] = sh.qfrag_s[2 * j + 1][lane];
    }
  } else if constexpr (L == 1 && Q1 == 1) {
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int b = 0; b < 4; ++b) qfrag[a][b] = sh.qfrag_s[a * 4 + b][lane];
  }
  if constexpr (DIRECT == 2 && ARM == 4) { if (end > seq) __syncthreads(); }
  if (!(DIRECT != 0 && ARM == 4) && end > seq) {
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }

  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int keys = kpc / KP, kbeg = part * keys;
  if constexpr (A37) {
    static_assert(KPC / KP == 64, "r261as: the A37 warp partition fits one 64-key tile");
    const int g = lane >> 2, t4 = lane & 3;
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[4][4] = {};
    const int kend = min(end, begin + kbeg + keys);
    if (begin + kbeg < kend) {
      const int c0 = kbeg;
      float scores[4][4] = {};
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int kr0 = c0 + kb * 16 + g, kr1 = kr0 + 8;
        const uint4 k0 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr0, t4));
        const uint4 k1 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr1, t4));
        const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w};
        const uint32_t w1[4] = {k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          mma_f16(scores[kb], fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]),
                  fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]), qb[j][0], qb[j][1]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int key = begin + kr0 + r * 8;
          const bool valid = key < kend;
          scores[kb][2 * r] = valid ? scores[kb][2 * r] * scale : -INFINITY;
          scores[kb][2 * r + 1] = valid ? scores[kb][2 * r + 1] * scale : -INFINITY;
        }
      }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = -INFINITY;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          m = fmaxf(m, scores[kb][h]);
          m = fmaxf(m, scores[kb][h + 2]);
        }
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float mp = m - P_SHIFT;
        float total = 0.f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            float& s = scores[kb][h + 2 * r];
            s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
            total += s;
          }
        }
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          total += __shfl_xor_sync(0xffffffffu, total, o);
        maxima[h] = m;
        sums[h] = total * (1.f / (1 << P_SHIFT));
      }
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint32_t b0 = movm_trans(f16_pair(scores[kb][0], scores[kb][1]));
        const uint32_t b1 = movm_trans(f16_pair(scores[kb][2], scores[kb][3]));
        const int vr = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(vr, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o),
                    fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
          }
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4][c * 16 + 2 * g]) =
          make_float2(acc[c][0], acc[c][2]);
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4 + 1][c * 16 + 2 * g]) =
          make_float2(acc[c][1], acc[c][3]);
    }
    if (g == 0) {
      sh.arena.part.stat[warp][2 * t4][0] = maxima[0];
      sh.arena.part.stat[warp][2 * t4][1] = sums[0];
      sh.arena.part.stat[warp][2 * t4 + 1][0] = maxima[1];
      sh.arena.part.stat[warp][2 * t4 + 1][1] = sums[1];
    }
  } else {
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
    if constexpr (L == 1) {
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          if constexpr (QF) r186_qk<MR>(scores[nb], qfrag[kb], k0, k1);
          else full_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          const bool r261as_in = L == 1 ? t < end : (t < end && t <= qpos[rr] && t > qpos[rr] - window);
          s = r261as_in ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (L == 1) {
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }
      }
    }
  }

  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
    if constexpr (L == 1) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    const float r148_v0 = a0 * (1.f / (1 << P_SHIFT));
    const float r148_v1 = a1 * (1.f / (1 << P_SHIFT));
    r148_push(&sh.inbox[r % RPC][rank][0], r / RPC, &sh.r148_mbox, r148_v0, r148_v1, m, l, lane);
  }
  if (warp < RPC) {
  r148_wait(&sh.r148_mbox);
  for (int i = warp; i < RPC; i += NW) {
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const float sg0 = fm_sig(__low2float(g2)), sg1 = fm_sig(__high2float(g2));
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = fm_div(vscale, denom);
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = fm_rsqrt(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const int64_t row = (int64_t(b) * L + r / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(x * inv * sg0, y * inv * sg1);
  }
  }
}

template<int L, int SC, int NW = 8, int Q1 = 0, int ARM = 0> void launch_slide_decode(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope, int cap = 0) {
  auto kernel = slide_decode<L, SC, NW, Q1, ARM>;
  int smem = int(sizeof(DecodeShared<L, SC, NW>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if constexpr (ARM == 4 && R227_D16S_C71 != 0)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 71));
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t cfg{}; cfg.gridDim=dim3(SC, hkv, qkv.size(0)); cfg.blockDim=NW * 32; cfg.dynamicSmemBytes=smem; cfg.stream=stream; cfg.attrs=&attr; cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int L, int SC> struct FusedShared {
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : SC == 4 ? 576 : 1088);
  static constexpr int ROWS = L * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];

    } kv;
    struct Part {
      float acc[8][8 * MRW][D + 4];
      float stat[8][8 * MRW][2];
    } part;
  } arena;
  float inbox[RPC][SC][D + 2];
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 gate[RPC][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
};


template<int L, int SC>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(256, L == 1 ? 3 : 2) slide4(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = FusedShared<L, SC>;
  constexpr int KPC = SS::KPC, ROWS = L * G, RPC = SS::RPC;
  constexpr int RG = L == 1 ? 1 : 4, KP = 8 / RG, MR = L == 1 ? 1 : 2, TILE = L == 1 ? 32 : 64, NB = TILE / 8, KQ = TILE * KP;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y, b = blockIdx.z;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += 256) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + r / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + rr / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  const int seq = seqlens[b];
  const int p0 = int(pos[0]), plast = int(pos[L - 1]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(rg * 16 + lane / 4 + rr * 8) / G]);

  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (L - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  const int begin = first + rank * chunk;
  const int end = min(begin + chunk + (rank == SC - 1 ? L - 1 : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  constexpr int NP = KPC / 64;
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + 64 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + 64 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += 8)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  for (int j = warp; j < L; j += 8) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  uint32_t qfrag[2][4] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = r / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        packed |= (uint32_t(fp8(round_bf16(a))) | (uint32_t(fp8(round_bf16(c))) << 8)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
    }
  }
  __syncthreads();
  if (end > seq) {
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += 256) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += TILE) {
    float scores[NB][2 * MR] = {};
    if constexpr (L == 1) {} else {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      wg_qk64(scores, qfrag[0], wg_desc(sh.arena.kv.k + c0 * D, 16, 512, 2));
      wg_qk64(scores, qfrag[1], wg_desc(sh.arena.kv.k + c0 * D + 32, 16, 512, 2));
      asm volatile("wgmma.commit_group.sync.aligned;\n"
                   "wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      wg_keep(scores); wg_keep_u(qfrag);
    }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < TILE / 16; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += 8) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    float* dst = cluster.map_shared_rank(&sh.inbox[r % RPC][rank][0], r / RPC);
    dst[lane] = a0 * (1.f / (1 << P_SHIFT));
    dst[lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      dst[D] = m;
      dst[D + 1] = l;
    }
  }
  cluster.sync();
  for (int i = warp; i < RPC; i += 8) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + r / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}
template<int L, int SC> void launch_slide4(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide4<L, SC>;
  const int smem = int(sizeof(FusedShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(SC, hkv, qkv.size(0)), 256, smem, stream>>>(
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int L, int SC> void launch_slide2_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide2_one_pdl<L, SC, L == 1>;
  const int smem = int(sizeof(SlideShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t cfg{}; cfg.gridDim=dim3(SC, hkv * (L == 1 ? 1 : 4), qkv.size(0)); cfg.blockDim=SlideShared<L, SC>::NW * 32; cfg.dynamicSmemBytes=smem; cfg.stream=stream; cfg.attrs=&attr; cfg.numAttrs=qkv.size(0) == 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int R> struct SlideNativeShared {
  alignas(1024) uint8_t k[R][64*128];
  alignas(1024) uint8_t v[R][64*128];
  alignas(1024) uint8_t vt[2][2][72*64];
  alignas(1024) uint8_t qq[2][64*64];
  alignas(8) uint64_t ready[R],empty[R],turn[2];
  int idx[R][64];
};
__device__ __forceinline__ void r60_guard_softmax_win(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2], int window,
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0] && base > query_pos[1] - window)) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr] && t > query_pos[rr] - window)) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const bool changed = m != maxima[rr];
    const float alpha = !changed ? 1.f : maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    if (__any_sync(0xffffffffu, changed)) {
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
    }
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}

template<int PAGE,int R,bool PDL=false> __global__ __launch_bounds__(384,2) void slide_native(
    const uint8_t* q,const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,const int* __restrict__ table,
    const float* __restrict__ ks,float* __restrict__ partial,float* __restrict__ stats,
    int hq,int hkv,int page,int table_stride,int window,float sm_scale){
  extern __shared__ __align__(1024) uint8_t storage[];
  SlideNativeShared<R>& sh=*reinterpret_cast<SlideNativeShared<R>*>(storage);
  const int tid=threadIdx.x,b=blockIdx.z,pair=blockIdx.y,split=blockIdx.x,splits=gridDim.x;
  const int p0=int(positions[int64_t(b)*8]),len=int(positions[int64_t(b)*8+7])+1,first=max(0,p0-window+1);
  const int per=((len-first+63)/64+splits-1)/splits;
  const int begin=first+split*per*64,end=min(len,begin+per*64),nt=max(0,(end-begin+63)/64);
  const int* pt=table+int64_t(b)*table_stride;
  if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
  if(tid<2)native_init(sh.turn+tid,128);
  for(int i=tid;i<2*2*8*16;i+=384){
    const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
    *reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
  }
  __syncthreads();
  if(tid>=256){
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
    const int gt=tid-256,col=(gt&7)*16;
    {
      constexpr int U=(R*64+127)/128;
      int e[U];
      #pragma unroll
      for(int u=0;u<U;++u){const int i=gt+u*128;e[u]=i<nt*64?dec_entry<PAGE>(pt,begin+i,end,page):0;}
      #pragma unroll
      for(int u=0;u<U;++u){const int i=gt+u*128;if(i<R*64)sh.idx[i/64][i%64]=e[u];}
    }
    asm volatile("bar.sync 3, 128;":::"memory");
    auto issue=[&](int it){
      const int slot=it%R;
      if(it>=R)wait_arrival(sh.empty+slot,unsigned(((it/R)-1)&1));
      const int base=begin+it*64;
      int row[4];
      #pragma unroll
      for(int u=0;u<4;++u)row[u]=dec_row<PAGE>(sh.idx[it][gt/8+16*u],base+gt/8+16*u,page);
      #pragma unroll
      for(int u=0;u<4;++u){
        const int key=gt/8+16*u,pos=base+key;
        const int64_t off=(int64_t(row[u])*hkv+pair*2)*64+col;
        copy16(sh.k[slot]+pair_at(key,col),kc+off,pos<end);
        copy16(sh.v[slot]+pair_at(key,col),vc+off,pos<end);
      }
      copy_arrive(sh.ready+slot);
    };
    int it=0;
    if constexpr (PDL) {
      for(;it<nt&&min(begin+it*64+64,end)<=p0;++it)issue(it);
      cudaGridDependencySynchronize();
    }
    for(;it<nt;++it)issue(it);
  }else{
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
    if constexpr (PDL) cudaGridDependencySynchronize();
    const int kh=tid/128,wt=tid%128,lane=tid&31,qr=(wt/32)*16;
    const float scale=sm_scale*(*ks)*1.4426950408889634f;
    int query_pos[2];uint32_t qa[2][4];
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const int j=qr/8+rr,head=(pair*2+kh)*8+lane/4,row=qr+lane/4+rr*8;
      query_pos[rr]=int(positions[int64_t(b)*8+j]);
      const uint8_t* qs=q+((int64_t(b)*8+j)*hq+head)*64;
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        const int d=kb*32+(lane&3)*4;
        qa[kb][rr]=*reinterpret_cast<const uint32_t*>(qs+d);
        qa[kb][2+rr]=*reinterpret_cast<const uint32_t*>(qs+d+16);
        *reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d))=qa[kb][rr];
        *reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d+16))=qa[kb][2+rr];
      }
    }
    const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
    const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
    float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
    native_sync(kh);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    for(int it=0;it<nt;++it){
      const int slot=it%R,buf=it&1,base=begin+it*64;
      wait_arrival(sh.ready+slot,unsigned((it/R)&1));
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
      float scores[8][4]={};
      const uint64_t kd=kd0+uint64_t(slot*(64*128/16));
      native_qk64ss<false>(scores,qd,kd);
      native_qk64ss<true>(scores,qd+2,kd+2);
      if(it){
        const uint64_t vd=vd0+uint64_t((buf^1)*(2*72*64/16));
        verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
      }
      asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
      const int dim0=(wt/32)*16;
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        uint32_t raw[4];
        ldsm_x4_trans(raw,sh.v[slot]+pair_at(lane+kb*32,kh*64+dim0));
        const int dim=dim0+(lane&15),key=kb*32+(lane&16);
        verify_v17_stsm(sh.vt[buf][kh]+verify_v17_vat(dim,key),
          prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
          prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
      for(int nb=0;nb<9;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
      }
      native_release(sh.empty+slot);
      r60_guard_softmax_win(scores,base,end,lane,scale,query_pos,window,maxima,acc,p);
      native_sync(kh);
    }
    if(nt){
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
      const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
      verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
      for(int nb=0;nb<9;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
      }
    }
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
      const int64_t off=(int64_t(row)*splits+split)*64;
      #pragma unroll
      for(int c=0;c<4;++c){
        const int d=c*16+(lane&3)*4;
        *reinterpret_cast<float4*>(partial+off+d)=make_float4(
          acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT)),
          acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT)));
      }
      if((lane&3)==0){
        stats[(int64_t(row)*splits+split)*2]=maxima[rr];
        stats[(int64_t(row)*splits+split)*2+1]=acc[8][rr*2]*(1.f/(1<<P_SHIFT));
      }
    }
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
  }
  __syncthreads();
}
template<int S> __global__ __launch_bounds__(128) void slide_combine_warp(
    const float* __restrict__ partial,const float* __restrict__ stats,
    const bf16* __restrict__ qkv,bf16* __restrict__ out,const float* __restrict__ vs,
    int rows,int hq,int hkv,int xstride) {
  int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
  if(row>=rows)return;
  const float* st=stats+int64_t(row)*S*2;
  const float* pv=partial+int64_t(row)*S*64;
  const float vscale = r71_load_scale(vs);
  const uint32_t gate_raw = r71_load_gate(qkv+int64_t(row/hq)*xstride+(hq+2*hkv)*64+(row%hq)*64+lane*2);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  cudaGridDependencySynchronize();
  float2 meta=lane<S?load2(st+lane*2):make_float2(-INFINITY,0.f);
  float2 v[S];
  #pragma unroll
  for(int s=0;s<S;++s)v[s]=r71_load_partial(pv+s*64+lane*2);
  float m=max_group<32>(meta.x);
  float w=lane<S&&meta.y>0?exp2_fast(meta.x-m):0.f;
  float denom=sum_group<32>(w*meta.y);
  float x=0,y=0;
  #pragma unroll
  for(int s=0;s<S;++s){float a=__shfl_sync(0xffffffffu,w,s);x=fmaf(a,v[s].x,x);y=fmaf(a,v[s].y,y);}
  __syncwarp();  // r166 (C): every lane's partial and stats loads are consumed: drop the row's lines from L2
  for(int l=lane;l<2*S;l+=32)r166_discard(pv+l*32);
  float sc=vscale/denom;
  x=round_bf16(x*sc);y=round_bf16(y*sc);
  float inv=rsqrtf(sum_group<32>(x*x+y*y)*(1.f/64)+1e-5f);
  bf16* dst=out+int64_t(row)*64+lane*2;
  dst[0]=__float2bfloat16_rn(x*inv/(1.f+__expf(-__low2float(gate_pair))));
  dst[1]=__float2bfloat16_rn(y*inv/(1.f+__expf(-__high2float(gate_pair))));
}

template<bool ROPE>
__global__ __launch_bounds__(128) void slide_prepare_pdl(
    const bf16* qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc,
    uint8_t* __restrict__ q, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const float* __restrict__ freq, int tokens, int hq, int hkv, int xstride) {
  cudaTriggerProgrammaticLaunchCompletion();
  cudaGridDependencySynchronize();
  const int lane = threadIdx.x & 31;
  const int u = blockIdx.x * 4 + threadIdx.x / 32;
  if (u >= tokens * (hq + hkv)) return;
  const int tok = u / (hq + hkv), h = u % (hq + hkv);
  const bf16* src = qkv + int64_t(tok) * xstride + h * D;
  float a = __bfloat162float(src[2 * lane]), b = __bfloat162float(src[2 * lane + 1]);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  a *= inv; b *= inv;
  if constexpr (ROPE) {
    float sn, cs;
    rope_sincos(float(positions[tok]) * freq[lane], &sn, &cs);
    const float old = a;
    a = old * cs - b * sn; b = old * sn + b * cs;
  }
  a = round_bf16(a); b = round_bf16(b);
  if (h < hq) {
    const uint16_t p = uint16_t(fp8(a)) | (uint16_t(fp8(b)) << 8);
    *reinterpret_cast<uint16_t*>(q + (int64_t(tok) * hq + h) * D + 2 * lane) = p;
  } else {
    const int kh = h - hq;
    const bf16* v = qkv + int64_t(tok) * xstride + (hq + hkv + kh) * D;
    const float ki = 1.f / *ks, vi = 1.f / *vs;
    const uint16_t kp = uint16_t(fp8(a * ki)) | (uint16_t(fp8(b * ki)) << 8);
    const uint16_t vp = uint16_t(fp8(__bfloat162float(v[2 * lane]) * vi)) |
      (uint16_t(fp8(__bfloat162float(v[2 * lane + 1]) * vi)) << 8);
    const int64_t off = (loc[tok] * hkv + kh) * D + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + off) = kp;
    *reinterpret_cast<uint16_t*>(vc + off) = vp;
  }
}

template<bool PDL> void launch_slide_native(torch::Tensor q, torch::Tensor positions, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor partial, torch::Tensor stats, int b, int hq,
    int hkv, int page, int window, float sm_scale) {
  auto kernel = slide_native<1, 5, PDL>;
  const int smem = int(sizeof(SlideNativeShared<5>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(partial.size(1), hkv / 2, b); cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr; cfg.numAttrs = PDL ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, int(table.stride(0)), window, sm_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<bool PDL, int S> void slide_native_chain(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor freq, torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int hq, int hkv, int page,
    int window, float sm_scale, bool head_pdl) {
  const int b = qkv.size(0), tokens = b * qkv.size(1), rows = tokens * hq;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (head_pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((tokens * (hq + hkv) + 3) / 4); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0;
    cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, slide_prepare_pdl<true>,
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, hq, hkv, int(qkv.stride(1))));
  } else {
    prepare_full<true, PDL><<<(tokens * (hq + hkv) + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, hq, hkv, int(qkv.stride(1)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_slide_native<PDL>(q, positions, kc, vc, table, ks, partial, stats, b, hq, hkv, page, window, sm_scale);
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((rows + 3) / 4); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, slide_combine_warp<S>, partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(),
      rows, hq, hkv, int(qkv.stride(1))));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
constexpr bool SLIDE_NATIVE_PDL = true;
template<int R> struct FlatShared {
  alignas(128) uint8_t k[R][64][2 * D];
  alignas(16) uint8_t v[R + 1][64][2 * D];
  float red[8][8][LOCAL_STRIDE];
  float meta[8][8][2];
  alignas(8) uint64_t ready[R];
  int S[65], L[64];
};
__device__ __forceinline__ int flat_cta(int t, int C, int T) { return int((unsigned(t + 1) * unsigned(C) - 1u) / unsigned(T)); }
template<int R, bool PDL, bool QF16 = false, int FIX = 0>
__global__ __launch_bounds__(256, 3) void full_flat(
    const uint8_t* q, const int64_t* __restrict__ positions, const int* __restrict__ lengths,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial, float* __restrict__ stats, int* __restrict__ hdr,
    int batch, int hq, int hkv, int table_stride, int kmax, float sm_scale) {
  constexpr int N = 64, RING = R;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FlatShared<R>& sh = *reinterpret_cast<FlatShared<R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int pair = blockIdx.y, c = blockIdx.x, C = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < batch; base += 32) {
      const int bb = base + lane;
      const int len = bb < batch ? lengths[bb] : 0;
      int x = (len + N - 1) / N;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (bb < batch) {
        sh.S[bb + 1] = carry + x;
        sh.L[bb] = min(len, int(positions[bb]) + 1);
      }
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) sh.S[0] = 0;
  }
  if (tid < RING) init_arrival(sh.ready + tid);
  __syncthreads();
  const int T = sh.S[batch];
  const int t0 = int(unsigned(c) * unsigned(T) / unsigned(C)), t1 = int(unsigned(c + 1) * unsigned(T) / unsigned(C));
  if (t0 >= t1) return;
  int b0 = 0;
  for (int base = 0; base < batch; base += 32)
    b0 += __popc(__ballot_sync(0xffffffffu, base + lane < batch && sh.S[base + lane + 1] <= t0));
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, trow = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  int pr = b0, pS = sh.S[b0], pE = sh.S[b0 + 1];
  auto entries = [&](int gt, int& e0, int& e1) {
    if (gt >= pE && pr + 1 < batch) { ++pr; pS = pE; pE = sh.S[pr + 1]; }
    const int p = (gt - pS) * N + trow, plen = lengths[pr];
    const int* ptab = table + int64_t(pr) * table_stride + p;
    e0 = gt < t1 && p < plen ? __ldg(ptab) : -1;
    e1 = gt < t1 && p + 32 < plen ? __ldg(ptab + 32) : -1;
  };
  auto gather = [&](int kslot, int vslot, int e0, int e1) {
    const uint8_t* k0 = kbase + int64_t(max(e0, 0)) * rstride;
    const uint8_t* k1 = kbase + int64_t(max(e1, 0)) * rstride;
    uint8_t* kd = &sh.k[kslot][0][0] + soff;
    uint8_t* vd = &sh.v[vslot][0][0] + soff;
    copy16(kd, k0, e0 >= 0);
    copy16(vd, k0 + vdelta, e0 >= 0);
    copy16(kd + 32 * 2 * D, k1, e1 >= 0);
    copy16(vd + 32 * 2 * D, k1 + vdelta, e1 >= 0);
    copy_arrive(sh.ready + kslot);
  };
  int e0, e1;
  int ne = 0;
  if constexpr (PDL) {
    ne = t0 < pE - 1;
    if (ne) {
      entries(t0, e0, e1);
      gather(0, 0, e0, e1);
    }
    cudaGridDependencySynchronize();
  }
  #pragma unroll
  for (int s = 0; s < RING; ++s) {
    if (t0 + s < t1 && s >= ne) {
      entries(t0 + s, e0, e1);
      gather(s, s, e0, e1);
    }
  }
  entries(t0 + RING, e0, e1);
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  int cb = b0, cS = sh.S[b0], cE = sh.S[b0 + 1], part = c - flat_cta(cS, C, T);
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  int u = t0;
  const int r168_tu = max(t0, t1 - 1 - RING);
  for (;;) {
    const int lim = sh.L[cb], seg_end = min(t1, cE);
    uint32_t qb[4][2];
    if constexpr (QF16) {
      const uint4* qh = reinterpret_cast<const uint4*>(q + ((int64_t(cb) * hq + (pair * 2 + kh) * G + g) * D + t4 * 16) * 2);
      const uint4 r0 = qh[0], r1 = qh[1];
      qb[0][0] = r0.x; qb[0][1] = r0.y; qb[1][0] = r0.z; qb[1][1] = r0.w;
      qb[2][0] = r1.x; qb[2][1] = r1.y; qb[3][0] = r1.z; qb[3][1] = r1.w;
      if constexpr (FIX == 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const __half2 x = __hadd2(*reinterpret_cast<const __half2*>(&qb[j][h]), __float2half2_rn(0.f));
            qb[j][h] = *reinterpret_cast<const uint32_t*>(&x);
          }
      }
    }
    float acc[4][4] = {};
    float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
    float bias0 = INFINITY, bias1 = INFINITY;
    for (; u < seg_end; ++u) {
      wait_arrival(sh.ready + slot, phase);
      const uint8_t* kt = &sh.k[slot][0][0];
      const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
      const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
      float s[4] = {};
      {
        const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                  qb[j][0], qb[j][1]);
      }
      __syncthreads();
      if (u + RING < t1) {
        gather(slot, gvslot, e0, e1);
        entries(u + RING + 1, e0, e1);
      }
      if constexpr (PDL) { if (u == r168_tu) cudaTriggerProgrammaticLaunchCompletion(); }
      const int base = (u - cS) * N;
      float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
      float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
      if (base + N > lim) {
        if (base + kr0 >= lim) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
        if (base + kr1 >= lim) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
      }
      if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
        float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
          m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }
        const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
        const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
        const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          acc[cc][0] *= a0; acc[cc][2] *= a0;
          acc[cc][1] *= a1; acc[cc][3] *= a1;
        }
        sum0 *= a0; sum1 *= a1;
        mref0 = n0; mref1 = n1;
        bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
        bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
        x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
        x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
        x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
        x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
      }
      const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
      sum0 += p0 + p2; sum1 += p1 + p3;
      const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
      const uint8_t* vt = &sh.v[vslot][0][0];
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        uint32_t r[4];
        ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
          const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
          mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
        }
      }
      if (++slot == RING) { slot = 0; phase ^= 1u; }
      if (++vslot == RING + 1) vslot = 0;
      if (++gvslot == RING + 1) gvslot = 0;
    }
    #pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
    }
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      *reinterpret_cast<float2*>(&sh.red[warp][2 * t4][cc * 16 + 2 * g]) = make_float2(acc[cc][0], acc[cc][2]);
      *reinterpret_cast<float2*>(&sh.red[warp][2 * t4 + 1][cc * 16 + 2 * g]) = make_float2(acc[cc][1], acc[cc][3]);
    }
    if (g == 0) {
      sh.meta[warp][2 * t4][0] = mref0;
      sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
      sh.meta[warp][2 * t4 + 1][0] = mref1;
      sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
    }
    __syncthreads();
    for (int rr = warp; rr < 2 * G; rr += 8) {
      const int h = rr / G, lr = rr % G, w0 = h * 4;
      float m = -INFINITY;
      #pragma unroll
      for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
      float a0 = 0.f, a1 = 0.f, denom = 0.f;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float ls = sh.meta[w0 + p][lr][1];
        const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
        a0 = fmaf(weight, sh.red[w0 + p][lr][lane], a0);
        a1 = fmaf(weight, sh.red[w0 + p][lr][lane + 32], a1);
        denom = fmaf(weight, ls, denom);
      }
      const int row = cb * hq + (pair * 2 + h) * G + lr;
      const int64_t off = (int64_t(row) * kmax + part) * D;
      reinterpret_cast<bf16*>(partial)[off + lane] = __float2bfloat16_rn(a0 * (1.f / (1 << P_SHIFT)));
      reinterpret_cast<bf16*>(partial)[off + lane + 32] = __float2bfloat16_rn(a1 * (1.f / (1 << P_SHIFT)));
      if (lane == 0) {
        stats[(int64_t(row) * kmax + part) * 2] = m;
        stats[(int64_t(row) * kmax + part) * 2 + 1] = denom;
      }
    }
    if (tid == 0 && part == 0 && pair == 0) hdr[cb] = flat_cta(cE - 1, C, T) - c + 1;
    if (u >= t1) break;
    ++cb; cS = cE; cE = sh.S[cb + 1]; part = 0;
  }
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}
__device__ __forceinline__ float2 r261af_ldp16(const bf16* p) {
  uint32_t u;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(u) : "l"(p) : "memory");
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
template<bool PDL = false>
__global__ __launch_bounds__(128) void flat_combine(
    const float* __restrict__ partial, const float* __restrict__ stats, const int* __restrict__ lengths,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int kmax, int xstride, int batch) {
  constexpr int W = 4, P = 8;
  __shared__ float red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * kmax * 2;
  const bf16* pv = reinterpret_cast<const bf16*>(partial) + int64_t(row) * kmax * D;
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  int n;
  {
    const int rb = row / hq;
    int tt = 0, tb = 0, te = 0;
    for (int base = 0; base < batch; base += 32) {
      const int j = base + lane, t = j < batch ? (lengths[j] + 63) / 64 : 0;
      tt += t; tb += j < rb ? t : 0; te += j <= rb ? t : 0;
    }
    tt = __reduce_add_sync(0xffffffffu, tt); tb = __reduce_add_sync(0xffffffffu, tb);
    te = __reduce_add_sync(0xffffffffu, te);
    n = min(kmax, max(0, flat_cta(te - 1, kmax, tt) - flat_cta(tb, kmax, tt) + 1));
  }
  if constexpr (PDL) cudaGridDependencySynchronize();
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
  float2 v[P], s2[P];
  const bf16* const pw = pv + warp * D + 2 * lane;
  #pragma unroll
  for (int i = 0; i < P; ++i) {
    const int s = warp + W * i;
    s2[i] = s < n ? load2(st + s * 2) : make_float2(-INFINITY, 0.f);
    v[i] = s < n ? r261af_ldp16(pw + i * (W * D)) : make_float2(0.f, 0.f);
  }
  float m = -INFINITY;
  #pragma unroll
  for (int i = 0; i < P; ++i) m = fmaxf(m, s2[i].x);
  for (int s = W * P + warp; s < n; s += W) m = fmaxf(m, load2(st + s * 2).x);
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  m = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  float2 a = make_float2(0.f, 0.f);
  float den = 0.f;
  #pragma unroll
  for (int i = 0; i < P; ++i) {
    const float w = s2[i].y > 0.f ? exp2_fast(s2[i].x - m) : 0.f;
    a.x = fmaf(w, v[i].x, a.x); a.y = fmaf(w, v[i].y, a.y); den = fmaf(w, s2[i].y, den);
  }
  for (int s = W * P + warp; s < n; s += W) {
    const float2 t = load2(st + s * 2), u = r261af_ldp16(pv + s * D + 2 * lane);
    const float w = t.y > 0.f ? exp2_fast(t.x - m) : 0.f;
    a.x = fmaf(w, u.x, a.x); a.y = fmaf(w, u.y, a.y); den = fmaf(w, t.y, den);
  }
  __syncwarp();  // r166 (C): this warp's slots are consumed: drop their partial lines from L2
  for (int s = warp + W * lane; s < n; s += 32 * W) r166_discard(pv + s * D);
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  if (lane == 0) wden[warp] = den;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = fm_div(vscale, denom);
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = fm_rsqrt(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv * fm_sig(__low2float(gate_pair)));
  dst[1] = __float2bfloat16_rn(y * inv * fm_sig(__high2float(gate_pair)));
}
}

void slide2_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw, int64_t cap) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && (qkv.size(1) == 1 || qkv.size(1) == 8) &&
              sc == 8 && (nw == 8 || (qkv.size(1) == 1 && nw == 4)), "Unsupported slide2 shape");
  if (qkv.size(1) == 1 && nw == 4) {
    if (qkv.size(0) == 16) {
      launch_slide_decode<1, 8, 4, 1, 4>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope, int(cap));
    } else {
    launch_slide_decode<1, 8, 4, 1>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope);
    }
    return;
  }
  #define SLIDE(LL, SS) launch_slide2<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  if (qkv.size(1) == 1) SLIDE(1, 8); else SLIDE(8, 8);
  #undef SLIDE
}

void slide2_pdl_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw, int64_t cap) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && (qkv.size(1) == 1 || qkv.size(1) == 8) &&
              qkv.size(0) == 1 && nw == 8 && sc == 8, "Unsupported slide2 shape");
  #define SLIDE(LL, SS) launch_slide2_pdl<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  if (qkv.size(1) == 1) SLIDE(1, 8); else SLIDE(8, 8);
  #undef SLIDE
}

void full_prepare(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int tokens = qkv.size(0) * qkv.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define PREPARE(R) prepare_full<R><<<(tokens * (hq + hkv) + 3) / 4, 128, 0, stream>>>( \
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), \
    reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()), \
    reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(), \
    tokens, hq, hkv, qkv.stride(1))
  if (rope) { PREPARE(true); } else { PREPARE(false); }
  #undef PREPARE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_post(torch::Tensor att, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (att.scalar_type() == at::kBFloat16)
    post_full<<<(rows + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const bf16*>(att.data_ptr()),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      rows, hq, hkv, qkv.stride(1));
  else {
    TORCH_CHECK(att.scalar_type() == at::kHalf, "Expected FA3 BF16/FP16 output");
    post_full<<<(rows + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const __half*>(att.data_ptr()),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      rows, hq, hkv, qkv.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_split_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t tile, int64_t ring) {
  c10::cuda::CUDAGuard guard(q.device());
  const int length = qkv.size(1), rows = qkv.size(0) * length * hq;
  const int splits = partial.size(1);
  TORCH_CHECK(hq == G * hkv && hkv % 2 == 0 && splits >= 8 && splits <= 256 &&
              (length == 1 || length == 8) && (tile == 32 || (tile == 64 && length == 1)) &&
              (ring == 4 || (ring == 12 && length == 1) || (tile == 64 && ring == 3)),
              "Unsupported full split-KV shape");
  #define WIDE(P) launch_full_dec<P, 3, true>(q, positions, lengths, kc, vc, table, ks, partial, stats, hq, hkv, page, sm_scale)
  if (length == 1 && tile == 64) {
    if (page == 1) WIDE(1); else if (page == 64) WIDE(64); else WIDE(0);
  }
  #undef WIDE
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (length == 1 && tile == 64 && (splits == 24 || splits == 48)) {
    if (splits == 24)
      r91_secondary(full_combine_fixed<24, true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(), stats.data_ptr<float>(),
        reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
        vs.data_ptr<float>(), int(hq), int(hkv), splits, int(qkv.stride(1)));
    else
      r91_secondary(full_combine_fixed<48, true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(), stats.data_ptr<float>(),
        reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
        vs.data_ptr<float>(), int(hq), int(hkv), splits, int(qkv.stride(1)));
  } else
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void full_flat_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor hdr, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv,
    double sm_scale, int64_t flat_fix) {
  c10::cuda::CUDAGuard guard(q.device());
  const int ctas = int(partial.size(1)), batch = int(lengths.size(0)), rows = int(qkv.size(0) * hq);
  TORCH_CHECK(batch <= 64 && ctas <= 528 && hq == G * hkv, "flat");
  const bool qf16 = R185_QF16 && q.scalar_type() == at::ScalarType::Half;
  TORCH_CHECK(qf16 && flat_fix, "flat q dtype");
  auto kernel = full_flat<3, true, true, 1>;
  constexpr int smem = sizeof(FlatShared<3>);
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  r91_secondary(kernel, dim3(ctas, int(hkv / 2)), dim3(256), smem, stream, (const uint8_t*)q.data_ptr(),
    positions.data_ptr<int64_t>(), lengths.data_ptr<int>(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hdr.data_ptr<int>(), batch, int(hq), int(hkv), int(table.stride(0)), ctas, float(sm_scale));
  r91_secondary(flat_combine<true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(),
    stats.data_ptr<float>(), lengths.data_ptr<int>(), (const bf16*)qkv.data_ptr(), (bf16*)out.data_ptr(),
    vs.data_ptr<float>(), int(hq), int(hkv), ctas, int(qkv.stride(1)), batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void full_verify_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page > 1 &&
              splits >= 1 && splits <= 256 && ring == 4, "Unsupported full verify shape");
  #define VERIFY(P, R) launch_full_verify_v3<P, R>(q, positions, lengths, kc, vc, table, ks, \
                                                 partial, stats, hq, hkv, page, sm_scale)
  if (page == 64) VERIFY(64, 4); else VERIFY(0, 4);
  #undef VERIFY
  const auto stream = at::cuda::getCurrentCUDAStream();
  full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_verify17_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page == 1 &&
              splits >= 1 && (splits <= 16 || (splits == 17 && qkv.size(0) == 16 && hkv == 2)) && ring == 5, "Unsupported full verify shape");
  const bool r177_p = R177_P && qkv.size(0)==32 && page==1 && ring==5 && splits==16 && hkv==2;
  if (r177_p) {
    launch_full_verify_native<1,5,false,true>(q, positions, lengths, kc, vc, table, ks,
      partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode);
  } else {
    launch_full_verify_native<1, 5>(q, positions, lengths, kc, vc, table, ks,
      partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode);
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define COMB(S) r60_combine_warp<S><<<(rows+3)/4, 128, 0, stream>>>(reinterpret_cast<float*>(partial.data_ptr()), stats.data_ptr<float>(), \
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), \
      vs.data_ptr<float>(), rows, hq, hkv, qkv.stride(1))
  if (splits == 8) { COMB(8); }
  else if (splits == 17) { COMB(17); }
  else if (splits == 16) {
    if (r177_p) r91_secondary(r60_combine_warp<16,true>, dim3((rows+3)/4), dim3(128), 0, stream,
      reinterpret_cast<float*>(partial.data_ptr()), stats.data_ptr<float>(), reinterpret_cast<const bf16*>(qkv.data_ptr()),
      reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), rows, hq, hkv, qkv.stride(1));
    else { COMB(16); }
  }
  else if (splits > 8 && splits < 16)
    full_combine_small<<<rows, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  else
    full_combine<<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), rows, hq, hkv, splits, qkv.stride(1));
  #undef COMB
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void slide4_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && qkv.size(1) == 8 &&
              sc == 2, "Unsupported slide4 shape");
  #define SLIDE4(LL, SS) launch_slide4<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  SLIDE4(8, 2);
  #undef SLIDE4
}

void full_fused_forward_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    double sm_scale) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = qkv.size(0) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 1 && hq == G * hkv && hkv % 2 == 0 && splits >= 8 && splits <= 256,
              "Unsupported fused full split-KV shape");
  const bf16* x = reinterpret_cast<const bf16*>(qkv.data_ptr());
  #define FUSED(P) launch_full_split<1, 32, P, 4, true, true>(qkv, positions, lengths, kc, vc, table, ks, partial, stats, \
      hq, hkv, page, sm_scale, x, loc.data_ptr<int64_t>(), vs.data_ptr<float>(), qkv.stride(1))
  if (page == 1) {
    auto kernel = full_dec_fused<1, 3, true, true>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    static const int smem = r167_cap_smem(kernel, 256, int(sizeof(FullShared<1, 64, 3>)), 2);
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    r91_secondary(kernel, dim3(splits, hkv / 2, lengths.size(0)), dim3(256), smem, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const uint8_t*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), table.data_ptr<int>(),
      ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(), int(hq), int(hkv), int(page),
      int(table.stride(0)), float(sm_scale), x, loc.data_ptr<int64_t>(), vs.data_ptr<float>(), int(qkv.stride(1)));
  } else if (page == 64) FUSED(64); else FUSED(0);
  #undef FUSED
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (page == 1 && splits == 256) {
    static const int bulk_smem = r167_cap_smem(r60_combine_bulk<true>, 256, 65544, 1);
    C10_CUDA_CHECK(cudaFuncSetAttribute(r60_combine_bulk<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bulk_smem));
    r91_secondary(r60_combine_bulk<true>, dim3(rows), dim3(256), bulk_smem, stream, partial.data_ptr<float>(),
      stats.data_ptr<float>(), x, reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), int(hq), int(hkv), splits,
      int(qkv.stride(1)));
  } else
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(), x,
      reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_prepare_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int tokens = qkv.size(0) * qkv.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define PREPARE(R) r91_secondary(prepare_full<R, true>, \
    dim3((tokens * (hq + hkv) + 3) / 4), dim3(128), 0, stream, \
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), \
    reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()), \
    reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(), \
    tokens, int(hq), int(hkv), int(qkv.stride(1)))
  const bool qf16 = R185_QF16 && q.scalar_type() == at::ScalarType::Half;
  TORCH_CHECK(!rope && (qf16 || q.scalar_type() == at::ScalarType::Float8_e4m3fn), "prepare q dtype");
  C10_CUDA_CHECK(cudaFuncSetAttribute(prepare_full<false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(prepare_full<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (qf16) {
    r91_secondary(prepare_full<false, true, true>, dim3((tokens * (hq + hkv) + 3) / 4), dim3(128), 0, stream,
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, int(hq), int(hkv), int(qkv.stride(1)));
  } else
  PREPARE(false);
  #undef PREPARE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_verify17_pdl_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page == 1 &&
              (splits == 16 || (splits == 17 && qkv.size(0) == 16 && hkv == 2)) && ring == 5, "Unsupported full verify shape");
  launch_full_verify_native<1, 5, true>(q, positions, lengths, kc, vc, table, ks,
    partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode);
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define COMB(S) r91_secondary(r60_combine_warp<S, true>, dim3((rows+3)/4), dim3(128), 0, stream, reinterpret_cast<float*>(partial.data_ptr()), stats.data_ptr<float>(), \
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), \
      vs.data_ptr<float>(), rows, int(hq), int(hkv), int(qkv.stride(1)))
  if (splits == 17) { COMB(17); } else { COMB(16); }
  #undef COMB
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void slide_native_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor q,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor freq,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    int64_t window, double sm_scale, bool head_pdl) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int splits = partial.size(1), rows = qkv.size(0) * qkv.size(1) * hq;
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page == 1 && window > 0 && window <= 2048 &&
              (splits == 7 || splits == 11) && (window + 7 + 63) / 64 <= splits * 5 && partial.size(0) == rows &&
              stats.size(0) == rows && stats.size(1) == splits && q.size(0) == qkv.size(0) * 8,
              "Unsupported slide_native shape");
  #define CHAIN(S) slide_native_chain<SLIDE_NATIVE_PDL, S>(qkv, positions, loc, q, kc, vc, table, ks, vs, freq, \
      partial, stats, out, hq, hkv, page, window, sm_scale, head_pdl)
  if (splits == 7) { CHAIN(7); } else { CHAIN(11); }
  #undef CHAIN
}

void full_verify_fused_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, double sm_scale) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(0) == 1 && qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && splits == 256 &&
              lengths.size(0) == 1, "Unsupported fused verify shape");
  TORCH_CHECK(partial.scalar_type() == at::kBFloat16 && rows % 2 == 0, "fused verify: BF16 partial O (r261af)");
  constexpr int R = 4;
  auto kernel = full_verify_fused<R>;
  const int smem = int(sizeof(NativeShared<R>) + sizeof(R222Stage));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  static const int r261af_nsm=[]{int d=0,n=0;cudaGetDevice(&d);cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,d);return n;}();
  r91_secondary(kernel, dim3(splits, hkv / 2, 1), dim3(384), smem, stream, positions.data_ptr<int64_t>(),
    lengths.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), reinterpret_cast<float*>(partial.data_ptr()), stats.data_ptr<float>(), int(hq), int(hkv), r261af_nsm,
    int(table.stride(0)), float(sm_scale), reinterpret_cast<const bf16*>(qkv.data_ptr()), loc.data_ptr<int64_t>(),
    vs.data_ptr<float>(), int(qkv.stride(1)));
  static const int bulk_smem = r167_cap_smem(r60_combine_bulk<true, true>, 512, 65544, 1);
  C10_CUDA_CHECK(cudaFuncSetAttribute(r60_combine_bulk<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bulk_smem));
  r91_secondary(r60_combine_bulk<true, true>, dim3(rows / 2), dim3(512), bulk_smem, stream, reinterpret_cast<const float*>(partial.data_ptr()),
    stats.data_ptr<float>(), reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
    vs.data_ptr<float>(), int(hq), int(hkv), splits, int(qkv.stride(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

ATTN_CPP_SRC = r"""
void slide2_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw, int64_t cap);
void full_prepare(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope);
void full_post(torch::Tensor att, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv);
void full_split_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t tile, int64_t ring);
void full_verify_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring);
void full_verify17_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode);
void slide4_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc);

void slide2_pdl_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw, int64_t cap);

void full_fused_forward_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    double sm_scale);

void full_prepare_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope);

void full_verify17_pdl_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode);

void slide_native_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor q,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor freq,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    int64_t window, double sm_scale, bool head_pdl);
void full_flat_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor hdr, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv,
    double sm_scale, int64_t flat_fix);
void full_verify_fused_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, double sm_scale);
"""

# FA3 BSD-3-Clause, Dao-AILab/flash-attention@bc52a40aef87dc54787c5a7d58fb102f420b1b9b
# Modified: 64x192 FP8 tile, intra-WG overlap off, exhaustive capped splits, forward-only binding.
import time
from pathlib import Path











_attn_module = None
_attn_workspace = {}
_r135_hdr = {}  # r135
R201_FLAT_FIX = 1  # r201: full_flat's F16 Q load through HADD2 (+0) at once (K24's schedule); 0: r185's
R201_D16S_CAP = 4  # r201: decode 16 sliding's residency cap (CTAs per SM, the E4M3 instance's); 0: none
R185_FLAT_QF16 = True  # r185: the flat path's q bank in F16 (BF16-rounded queries, exact); False = K22's E4M3


def FULL_SPLITS(b, hkv):
    """Key splits for the full split-KV kernel, shape-only (the device lengths set each split's range), measured on
    the H100: 256 for one request and KV-head pair (one wave of ~10-tile splits); with 64-key tiles (3 CTAs/SM)
    whole waves: 24 at B = 16, 48 at B = 32; below B16, r38 targets 384 CTAs."""
    pairs = b * (hkv // 2)
    if pairs == 1:
        return 256
    if b >= 32:
        return 48
    if b >= 16:
        return 24
    return min(64, max(4, (384 + pairs - 1) // pairs))


def _verify17_splits(b, hkv):
    if b == 1 and hkv == 2:
        return 256
    if b == 16 and hkv == 2:
        return 17  # r261af: 264 active parts in a 272-slot rectangular grid; eight slots are padding.
    # Two waves improve mixed request lengths; cap sixteen splits per KV pair.
    target = 512 if b >= 31 else 256
    return min(16, max(1, target // (b * (hkv // 2))))


def _verify17_ring(b, hkv):
    # Five stages retain two resident CTAs on H200; B1 keeps the short-loop control.
    return 4 if b == 1 else 5


# r172: full_verify_native's split table + per-SM ticket at verify full B 2-64 (when the grid has more CTAs than
# SMs). Weights per mille: R172_W1 for one-wave grids (<= 2 x SMs CTAs: v16f), R172_W2 for two waves (v32f);
# R172_TMODE 2 = pairs ranked by blockIdx, 1 = by arrival, 0 = the table by blockIdx; W1 = W2 = 0 is K19.
# r261af: W2 1800 (r243's rider: DF's faster consumer steps move the two-wave balance; v32f in-layer -0.3 to -0.6%)
R172_W1, R172_W2, R172_TMODE = 1500, 1800, 6
# r222: verify 1 full on full_verify_fused (prepare_full folded into the verify kernel: one kernel and one PDL edge
# fewer, the same bytes); False = full_prepare_pdl -> full_verify17_pdl_forward
R222_V1F_FUSED = True
# r261af (attn_full-014 = attn_full-005's chain): verify full on two-wave grids (B 31-32, 16 splits, one KV-head pair:
# v32f) behind a qkv GEMM that is not qkvbig: prepare and full_verify_native as the PDL chain (v16f's path; the same
# kernel instances, PDL launch attributes only), so the native kernel's prologue (r172's ticket atomics, page entries,
# first tile) overlaps prepare instead of starting after it. False = K41's plain launches there.
R261AF_CHAIN2W = True
# r261af (attn_full-052 = attn_full-051 / 035 / 040's change): verify 16 full's o (T = 128) on r245's olayer (prepare
# proves it bit-identical to the control's o, cuBLAS _gemm at T = 128, else the control runs) as a PDL secondary of
# r60_combine_warp<16, true>, which now triggers at entry, so o's launch and its weight ring hide under the combine
# (r245 O2 behind the sliding attention: o exposed 8.31 -> 6.46 us at v16s). False = cuBLAS after the combine.
R261AF_OL16F = True
_r172_tick = {}


def _attn_ext():
    global _attn_module
    if _attn_module is None:
        _attn_module = load_inline(
            name="okc_r244k35r_r243df_attn_p247_r261st002_r261st007_r261st012_r261au005_r261au012_r261au018_r261tr062b1_r261au024_r261au028_r261au032_r261tr085b1_r261au038", cpp_sources=ATTN_CPP_SRC, cuda_sources=ATTN_CUDA_SRC,
            functions=["full_fused_forward_pdl", "full_verify_fused_forward", "full_prepare_pdl", "full_verify17_pdl_forward", "slide2_pdl_forward", "slide2_forward", "full_prepare", "full_post", "full_split_forward", "full_flat_forward",
                       "full_verify_forward", "full_verify17_forward", "slide4_forward", "slide_native_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3"])
    return _attn_module


# r90 (claude seat): a3's sliding-verify chain (attn_v29c) for these verify-sliding batch sizes: B -> splits. <= 5
# tiles per split needs >= 7 splits for the 33-tile window (2,055 positions): 11 at B = 16 (176 CTAs x 3 tiles), 7 at
# B = 32 (224 CTAs x <= 5 tiles); two CTAs/SM hold 264. Other shapes keep the control's paths.
R90_SLIDE_NATIVE = {16: 11, 32: 7}
R90_HEAD_PDL = False  # v90c: the chain's head (prepare) as a PDL secondary of the qkv GEMM


def _r90_slide_native_splits(b, length, hkv, page, window, theta):
    if length != 8 or page != 1 or hkv % 2 or not theta or not 0 < window <= 2048:
        return 0
    return R90_SLIDE_NATIVE.get(b, 0)


def _r90_slide_native(data, qkv, splits, r155_qb=False):
    """prepare_full<true> -> slide_native<1,5> -> slide_combine_warp<splits> (PDL chain); q, partial, stats and out
    are scratch the chain overwrites in full."""
    cfg = data["config"]
    b, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page, window, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
    x = qkv.view(b, length, -1)
    key = (x.device, tuple(x.shape), tuple(x.stride()), hq, hkv, window, theta, "r90", splits)
    bank = _attn_workspace.get(key)
    if bank is None:
        out = torch.empty((b, length, hq * d), dtype=torch.bfloat16, device=x.device)
        freq = torch.tensor([theta ** (-i / d) for i in range(0, d, 2)], dtype=torch.float32, device=x.device)
        q = torch.empty((b * length, hq, d), dtype=torch.float8_e4m3fn, device=x.device)
        partial = torch.empty((b * length * hq, splits, d), dtype=torch.float32, device=x.device)
        stats = torch.empty((b * length * hq, splits, 2), dtype=torch.float32, device=x.device)
        bank = _attn_workspace[key] = (out, q, freq, partial, stats)
    out, q, freq, partial, stats = bank
    _attn_ext().slide_native_forward(x, data["positions"], data["cache_loc"], q, data["k_cache"], data["v_cache"],
                                     data["page_table"], data["k_scale"], data["v_scale"], freq, partial, stats, out,
                                     hq, hkv, page, window, cfg["sm_scale"] * cfg["qk_scale_factor"],
                                     R90_HEAD_PDL or r155_qb)  # r155: the head behind qkvbig's trigger
    return out.view(b * length, hq * d)


# ---- r161: the attention at decode 32 and verify 32 sliding, and (r164) verify 16 sliding, derived from
# vjeux/okc-2026 (Apache-2.0). VJX_CUDA_SRC carries the notice and the numbered list of our changes; the license text is
# VJX_APACHE_LICENSE_2_0 below. r161/tools/make_r161.py derives VJX_CUDA_SRC from the pinned upstream file (commit
# f35a41ee, sha256 5811d22b...a510e) by asserted edits; r164's change (10) (verify 16 sliding's launch) and r167's
# change (11) (a residency cap per launch: the shared-memory request only) on top. Every other shape runs K16's
# kernels, bit-identical.
VJX_APACHE_LICENSE_2_0 = r"""                                 Apache License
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

VJX_CUDA_SRC = r"""/* Attention kernel derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026), muse_attention_decode.py
 * at commit f35a41ee1c13e316dabbf772830d47b23b453393
 * (sha256 5811d22bb985092ba5a29a8f4c8e266de189399ee708d7b14efcb9c9bf5a510e).
 * Copyright (c) 2026 vjeux. Licensed under the Apache License, Version 2.0
 * (http://www.apache.org/licenses/LICENSE-2.0); the full text is VJX_APACHE_LICENSE_2_0 in this file.
 * SPDX-License-Identifier: Apache-2.0
 * Modified by team apullin (modifications Copyright (c) 2026 team apullin, Apache-2.0); changed regions carry
 * "apullin change (n)":
 * (1) a deterministic slot merge replaces the FP32 atomics; (2) the FA3 offset (fix B) replaces LAZYMAX;
 * (3) new K/V rows use K16's arithmetic, pinned FMA forms and x * (1 / scale); (4) IEEE division in the normalization and
 * the gate (withdrawn Nov 4: both use approximate division again, as upstream); (5) SPEC, ONE, cluster, flat q_len 1, W0
 * and the diagnostics removed, launch tables reduced;
 * (6) a page-table stride parameter; (7) per-shape plans and PDL attributes, the residency fallback in the caller;
 * (8) two partials per CTA on long flat segments (builds with the flat kernel only); (9) comments shortened;
 * (10) verify 16 sliding's launch: one CTA per SM, and an L2 prefetch kernel (a PDL secondary of the projection) that
 * brings the windows' page-table entries and old-key K/V rows into L2 while the projection runs;
 * (11) a residency cap for any instance (launch-time shared-memory request only; r167). */
/* apullin change (12): r198 removes the unused mode-32 prefetch and template arms that the per-request builds never instantiate. */
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: batch bound
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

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
  float* ws_o;          // apullin change (1): split slots, partials o [row][slot][64] (BF16 since r261as attn_sliding-144, relative to 2^m)
  float* ws_ml;         // apullin change (1): split slots, stats (m in log2 units, l relative to 2^m) [row][slot][2]
  int* ws_cnt;
  int B, Hq, Hkv, P, pt_stride, window, rope, n_splits, flat, ns;   // apullin change (6): pt_stride; (1): ns slots/row
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) {}
  else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// approximate reciprocal, division and reciprocal square root (FTZ; rcp / rsqrt within 1 ulp, div within 2 ulp)
__device__ __forceinline__ float fm_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fm_div(float a, float b) {
  float y;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float fm_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// apullin change (3): K16's helpers for the new K/V rows (its BF16 step, its E4M3 cast, its RoPE angle reduction)
__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
// Hopper RN E4M3 conversion; finite overflow saturates to +/-448.
__device__ __forceinline__ uint8_t fp8(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(packed) : "f"(x));
  return uint8_t(packed);
}
__device__ __forceinline__ void rope_sincos(float angle, float* sn, float* cs) {
  // Cody-Waite reduction mod pi/2 before the SFUs (accurate sincosf above 4194304)
  if (fabsf(angle) > 4194304.f) {
    sincosf(angle, sn, cs);
    return;
  }
  const int quadrant = __float2int_rn(angle * 0.63661977236758134308f);
  const float q = float(quadrant);
  float r = fmaf(q, -1.57079625129699707031f, angle);
  r = fmaf(q, -7.54978941586159635335e-8f, r);
  r = fmaf(q, -5.39030252995776476554e-15f, r);
  float s, c;
  __sincosf(r, &s, &c);
  switch (quadrant & 3) {
    case 0: *sn = s;  *cs = c;  break;
    case 1: *sn = c;  *cs = -s; break;
    case 2: *sn = -s; *cs = -c; break;
    default: *sn = -c; *cs = s;
  }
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

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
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

// apullin change (1): plain 16-byte / 8-byte global stores, the split slots' writers (no float atomics)
__device__ __forceinline__ void st_v4(float* a, float x, float y, float z, float w) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void st_v2(float* a, float x, float y) {
  asm volatile("st.global.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}



// ---- sm_90 warpgroup MMA helpers ----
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
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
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
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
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
// sigmoid for the output gate: upstream's approximate form (__fdividef), with FTZ (r261 newrules withdraws apullin change (4))
__device__ __forceinline__ float sigm(float x) {
  return fm_rcp(1.f + ex2(-1.4426950408889634f * x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (called right after the tile loop: the dependent grid may start once every CTA has issued it)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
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


template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// apullin change (1): the deterministic merge. Rows [r_lo, r_hi) of request-pair bp, over this call's slots only
// (splits 0 .. nact-1 hold keys; trailing splits wrote nothing this call, critic 1 F1), in slot order and in the same
// order in every lane of a row: M = max m_s over slots with l_s > 0, w_s = 2^(m_s - M), O = sum w_s o_s,
// L = sum w_s l_s, y = O * (v_scale / L), then rmsnorm * sigmoid(gate). 8 threads per row, 8 dims each; every slot's
// partials and stats and the gate row in one L2 round trip.
// r166 (C): drop a consumed slot line from L2 without its DRAM write-back (discard.global.L2; every call rewrites the
// slots it reads, critic 1 F1's nact bound).
__device__ __forceinline__ void r166_discard(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
// r261as (attn_sliding-144: attn_full-116 / 117's BF16 split partials ported to VJX; official rules: split-KV
// partials may be held in BF16, the stats and the merge stay FP32): a split slot holds its partial o (relative to
// 2^m) as 64 BF16 in natural dim order, one 128-byte line instead of the FP32 slot's two, so do_red stores half the
// bytes and fin_slots reads each slot with one 16-byte load per lane, widened back to FP32 exactly.
__device__ __forceinline__ __nv_bfloat16* r261as_slot(const Params& p, const int sr) {
  return reinterpret_cast<__nv_bfloat16*>(p.ws_o) + (ix_t)sr * 64;
}
__device__ __forceinline__ uint32_t r261as_bf2(const float a, const float b) {   // a -> low half, b -> high half
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 r261as_wide(const uint32_t w) {   // a BF16 pair back to FP32 (exact)
  return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
__device__ __forceinline__ void r261as_st4(void* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void r261as_st2(void* a, uint32_t x, uint32_t y) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(a), "r"(x), "r"(y) : "memory");
}
template <int L, int NT, int GP = 0>
__device__ __forceinline__ void fin_slots(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                          const int nact, const int r_lo, const int r_hi, const float* gs = nullptr) {
  constexpr int NS = 8;   // at most 8 slots per row (n_splits <= 8)
  int tid;   // a fresh copy of the thread index: no lane-derived value is shared with the tile loop (r157's pitfall)
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
  const int part = tid & 7;
#pragma unroll 1
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int rr = rbase + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const int sr0 = ((bp * L + j) * 16 + hh) * p.ns;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    // r261as (attn_sliding-058): one split statistic per lane (lane `part` holds slot `part`'s (m, l)); the row's
    // max and its slot weights come from the octet's shuffles, so the 8 (m, l) loads and 8 ex2 per lane become 1.
    float2 r261as_ml = make_float2(-INFINITY, 0.f);
    if (act && part < nact)
      r261as_ml = __ldcg(reinterpret_cast<const float2*>(p.ws_ml + (ix_t)(sr0 + part) * 2));
    uint4 xr[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      xr[s] = make_uint4(0u, 0u, 0u, 0u);   // BF16 zeros widen to 0.f, as the FP32 slots' zero fill did
      // r261as (attn_sliding-144): slot s is one 128-byte line of 64 BF16; lane `part` loads dims 8 * part ..
      // 8 * part + 7, in order, with one 16-byte load (the octet reads the whole line).
      if (act && s < nact) xr[s] = __ldcg(reinterpret_cast<const uint4*>(r261as_slot(p, sr0 + s) + part * 8));
    }
    float mx = r261as_ml.y > 0.f ? r261as_ml.x : -INFINITY;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1)
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d, 8));
    const float r261as_weight = r261as_ml.y > 0.f ? ex2(r261as_ml.x - mx) : 0.f;
    const float lsum = oct_sum(r261as_weight * r261as_ml.y);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const float w = __shfl_sync(0xffffffffu, r261as_weight, s, 8);   // slot s's weight, in slot order (deterministic)
      const float2 x0 = r261as_wide(xr[s].x), x1 = r261as_wide(xr[s].y), x2 = r261as_wide(xr[s].z), x3 = r261as_wide(xr[s].w);
      y[0] = fmaf(w, x0.x, y[0]); y[1] = fmaf(w, x0.y, y[1]); y[2] = fmaf(w, x1.x, y[2]); y[3] = fmaf(w, x1.y, y[3]);
      y[4] = fmaf(w, x2.x, y[4]); y[5] = fmaf(w, x2.y, y[5]); y[6] = fmaf(w, x3.x, y[6]); y[7] = fmaf(w, x3.y, y[7]);
    }
    __syncwarp();   // r166 (C): the row's 8 threads consumed its slot loads: drop the slots' partial lines from L2
    if (act && part < nact) r166_discard(r261as_slot(p, sr0 + part));   // r261as: one line per slot, one slot per lane
    const float inv = act ? fm_div(vscale, lsum) : 0.f;   // r261 newrules: approximate division again (apullin change (4) withdrawn)
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = oct_sum(ss);
    const float rn = fm_rsqrt(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = (GP && rbase == r_lo) ? gs[2 * e] : sigm(gt.x), s1 = (GP && rbase == r_lo) ? gs[2 * e + 1] : sigm(gt.y);   // r208 F2b
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
}


template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int slot_, const int chunk_, const int tb_ = 0) {   // apullin change (1): slot_
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), slot = UNI(slot_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request kernel is built once per launch mode, so each build carries only its own epilogue
  // (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 3 cooperative; 0 = flat kernels
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = (end - start + TILE - 1) / TILE;

  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.pt_stride;   // apullin change (6): the table's row stride
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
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
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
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
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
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

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
  }
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      float sv, cv;
      rope_sincos(float(seq + j) * S.ifreq[i], &sv, &cv);   // apullin change (3): K16's table
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float kinv = 1.f / kscale, vinv = 1.f / vscale;   // r261 newrules: the new-row staging multiplies by these
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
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
      const float r = fm_rsqrt(ss * (1.f / 64.f) + 1e-5f);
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
    const float r = fm_rsqrt(ss * (1.f / 64.f) + 1e-5f);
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
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (scout: quad order 0,2,1,3)
    if constexpr (WS) {} else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier

  if (has_new) {   // apullin change (3): K16's new-K/V arithmetic (QK-norm, RoPE, BF16, x / scale, E4M3), warp per
                   // (token, KV head) row, lane l holding dims 2l, 2l+1, from the rows staged above (no global load)
    const int wl = tidL & 31, wr = tidL >> 5;
#pragma unroll
    for (int rr = wr; rr < L * 2; rr += NT / 32) {   // row rr: token rr >> 1, KV head rr & 1
      const int jj = rr >> 1, hh = rr & 1;
      const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&S.kvst[rr * 64 + 2 * wl]);
      const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&S.kvst[(2 * L + rr) * 64 + 2 * wl]);
      float k0 = __low2float(kb2), k1 = __high2float(kb2);
      // the FMA forms pinned to K16's kernels (critic 1, F2): sum of squares, its butterfly, the norm's argument
      float ss = __fmaf_rn(k0, k0, __fmul_rn(k1, k1));
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = fm_rsqrt(__fmaf_rn(ss, 1.f / 64.f, 1e-5f));
      k0 = __fmul_rn(k0, inv);
      k1 = __fmul_rn(k1, inv);
      if (p.rope) {
        const float cc = S.cs[jj * 32 + wl], sn = S.sn[jj * 32 + wl], a = k0;
        k0 = __fmaf_rn(a, cc, -__fmul_rn(k1, sn));
        k1 = (L == 1) ? __fmaf_rn(k1, cc, __fmul_rn(a, sn))    // slide_decode<1,8,4,1,0>'s form (d32s)
                      : __fmaf_rn(a, sn, __fmul_rn(k1, cc));   // prepare_full<true,true>, slide_prepare_pdl<true> (v32s, v16s)
      }
      const uint16_t kp = uint16_t(fp8(round_bf16(k0) * kinv)) | (uint16_t(fp8(round_bf16(k1) * kinv)) << 8);   // r261 newrules: x * (1 / scale), exact at the tests' scales 1 and 2^-6
      const uint16_t vp = uint16_t(fp8(__low2float(vb2) * vinv)) | (uint16_t(fp8(__high2float(vb2) * vinv)) << 8);
      *reinterpret_cast<uint16_t*>(S.kn + jj * ROWB + hh * 64 + 2 * wl) = kp;
      *reinterpret_cast<uint16_t*>(S.vn + jj * ROWB + hh * 64 + 2 * wl) = vp;
      const int pos = seq + jj;
      if (pos >= start && pos < end) {   // one writer per row: the CTA whose key range holds the new token
        const int64_t row = S.cloc[jj];
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(cache_row(p.k_cache, p, row, (2 * pair + hh) * 64 + 2 * wl))) = kp;
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(cache_row(p.v_cache, p, row, (2 * pair + hh) * 64 + 2 * wl))) = vp;
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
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
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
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
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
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
      l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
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
  }
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {}
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed
    
    cp_wait<STAGES - 2>();
    __syncthreads();       // tile i landed; previous tile's PV done (V^T buffer free)
      
    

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
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {}
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    // r208 PW (apullin change (13)): this wait also covers the previous tile's PV wgmma, which stayed in flight
    // across the tile edge (wgmma groups complete in order); o, the row sums and P are fenced here
    {
      float* odw = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
    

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
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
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
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo - 8.f;   // apullin change (2): FA3's offset (max - 8): P <= 2^8
      dhi = (mhi == -INFINITY) ? 0.f : mhi - 8.f;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.75f || mhi > cr[1] + 8.75f))) {   // apullin change (2):
        // move only when some P would pass 2^8.75 = 430.5 < 432 (never saturates)
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(mlo - 8.f, cr[0]), nhi = fmaxf(mhi - 8.f, cr[1]);   // apullin change (2)
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
       // my turn for the exponentials
    
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
#undef EXQ
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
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
      
      
      // r208 PW: no wgmma wait at the tile's end: PV stays in flight across the tile edge
        
          // (!PVSPLIT)
     
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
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
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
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
  if (do_red) {   // apullin change (1): this split's (m, l, o) to its own slot with plain stores (no float atomics)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const int sr = ((bp * L + j) * 16 + hh) * p.ns + slot;   // [row][slot]
    __nv_bfloat16* so = r261as_slot(p, sr);   // r261as (attn_sliding-144): BF16 slot, natural dim order
    if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
      for (int c = 0; c < 2; ++c)   // r261as: the lane's dims 16*tig + 8*c + 0..7 as one 16-byte store
        r261as_st4(so + 16 * tig + 8 * c, r261as_bf2(o[mt][0][2 * hf + c], o[mt][1][2 * hf + c]),
                   r261as_bf2(o[mt][2][2 * hf + c], o[mt][3][2 * hf + c]), r261as_bf2(o[mt][4][2 * hf + c], o[mt][5][2 * hf + c]),
                   r261as_bf2(o[mt][6][2 * hf + c], o[mt][7][2 * hf + c]));
    } else {
      // natural dims (n-tile t, column c <-> dim 8t + 2tig + c): lane pairs (tig, tig ^ 1) swap packed BF16 pairs so
      // each lane holds 4 consecutive dims for one 8-byte store (even tig keeps t even, odd tig keeps t odd)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const uint32_t pa = r261as_bf2(o[mt][t][2 * hf], o[mt][t][2 * hf + 1]);           // dims 8t + 2tig + 0..1
        const uint32_t pb = r261as_bf2(o[mt][t + 1][2 * hf], o[mt][t + 1][2 * hf + 1]);   // dims 8t + 8 + 2tig + 0..1
        const uint32_t px = __shfl_xor_sync(0xffffffffu, odd ? pa : pb, 1);
        r261as_st2(so + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? px : pa, odd ? pb : px);
      }
    }
    if (tig == 0) st_v2(p.ws_ml + (ix_t)sr * 2, m_r[r], lsum);
  }
  }
  // ordering (apullin change (1)): the slot stores above, a CTA barrier, thread 0's acq_rel atomic (it releases every
  // thread's stores: cumulativity through bar.sync, as CUTLASS's semaphore release), the reader's acquire (the
  // atomic's return or an ld.acquire poll), a CTA barrier, then ld.global.cg of the slots
  csync<WS, NT>();
  float lad_gs[8];   // r208 F2b: this thread's first-pass gate sigmoids (the last-arriver path)
  if (M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (n_keys + chunk - 1) / chunk;    // splits with keys: apullin change (1), they bound the slot reads
    int R = (L * 16 + nact - 1) / nact;          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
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
    fin_slots<L, NT>(p, b, pair, bp, vscale, nact, r_lo, r_hi);   // apullin change (1)
    
  } else {
  // r208 F2b (apullin change (12)): the ticket / barrier atomic first, then this thread's first-pass gate
  // sigmoids (fin_slots' row / dims mapping, the same sigm()) under its round trip; fin_slots' first pass uses them
  const int mine2 = end - start;
  int old2 = 0;
  if (tid == 0)
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old2) : "l"(p.ws_cnt + bp), "r"(mine2) : "memory");
    {   // r208 F2: this thread's first-pass gate sigmoids
      const int rr = (0) + (tid >> 3);
      const bool act = rr < (L * 16);
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + (tid & 7) * 8) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        lad_gs[2 * e] = sigm(gt.x);
        lad_gs[2 * e + 1] = sigm(gt.y);
      }
    }
  if (tid == 0) S.flag = (old2 + mine2 == n_keys);
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: merge this call's slots, normalize, rmsnorm * sigmoid(gate), store (apullin change (1)) ----
  fin_slots<L, NT, 2>(p, b, pair, bp, vscale, (n_keys + chunk - 1) / chunk, 0, L * 16, lad_gs);   // nact bounds the reads
  if (tid == 0) p.ws_cnt[bp] = 0;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}


template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  // apullin change (5): the per-request grids only (SPEC, the clusters and the flat partitions are not in this build)
  static_assert(!FLAT, "this build carries the per-request kernels only");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  // grid (n_splits, B): request b, split s of its window / context
  const int split = blockIdx.x, b = blockIdx.y;
  const int seq = __ldg(p.seq_lens + b);
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  const int n_keys = seq + L - lo;
  // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys
  // and return here; ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI
  const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
  const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
  const int start = lo + split * chunk;
  const int end = min(seq + L, start + chunk);
  if (start >= end) return;
  segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split, chunk);
}

}  // namespace

// apullin change (7): the instances this build carries, the per-shape launch (plain or with the PDL attribute) and
// the residency check: a cooperative grid that cannot be resident at once is refused (the caller then runs K16's
// path), never downgraded to an instance that was not compiled. 0: <1,false,1> (d32s: last-arriver finalize),
// 1: <1,false,3> (the d32s coop arm), 2: <8,false,3> (v32s, v16s: cooperative finalize). apullin change (10): v16s
// launches instance 2 with mode bits 16 (one CTA per SM) and 32 (vjx_prefetch first).
typedef void (*VjxKern)(const Params);
static int vjx_occ[3] = {0, 0, 0};
static int vjx_nsm = 0;
static bool vjx_ready = false;
static int vjx_occ1 = 0, vjx_smem1 = 0;   // apullin change (10): instance 2 at one CTA per SM (v16s)
// apullin change (11): per instance and cap C (1..7), the smallest request at which at most C CTAs fit on an SM
// (0: the device cannot reach the cap) and the occupancy it gives (r167)
static int vjx_capsm[3][8] = {}, vjx_capocc[3][8] = {};

static VjxKern vjx_kern(int i) {
  return i == 0 ? attn_kernel<1, false, 1> : (i == 1 ? attn_kernel<1, false, 3> : attn_kernel<8, false, 3>);
}
static int vjx_smem(int i) { return (int)(i < 2 ? sizeof(Smem<1, false>) : sizeof(Smem<8, false>)) + 1024; }
static int vjx_threads(int i) { return i < 2 ? Cfg<1, false>::NTX : Cfg<8, false>::NTX; }

// shared-memory attributes and the occupancy queries: once, in prepare (never inside a capture)
void vjx_warm() {
  if (vjx_ready) return;
  for (int i = 0; i < 3; ++i) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(i), cudaFuncAttributeMaxDynamicSharedMemorySize, vjx_smem(i)));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&vjx_occ[i], vjx_kern(i), vjx_threads(i), vjx_smem(i)));
  }
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&vjx_nsm, cudaDevAttrMultiProcessorCount, dev));
  // apullin change (10): one CTA per SM: request more than half an SM's shared memory (the bytes past the struct are
  // never touched)
  int smsm = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  vjx_smem1 = smsm / 2 + 1024 > vjx_smem(2) ? smsm / 2 + 1024 : vjx_smem(2);
  C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(2), cudaFuncAttributeMaxDynamicSharedMemorySize, vjx_smem1));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&vjx_occ1, vjx_kern(2), vjx_threads(2), vjx_smem1));
  // apullin change (11): the residency caps. The dynamic limit goes to the opt-in maximum first (the occupancy query
  // answers 0 above the current limit); a launch still requests only its own size.
  int optin = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  for (int i = 0; i < 3; ++i) {
    cudaFuncAttributes fa;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, vjx_kern(i)));
    const int top = optin - (int)fa.sharedSizeBytes;
    if (top < vjx_smem(i)) continue;
    C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(i), cudaFuncAttributeMaxDynamicSharedMemorySize, top));
    auto occ = [&](int s) {
      int o = 0;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, vjx_kern(i), vjx_threads(i), s));
      return o;
    };
    const int otop = occ(top);
    for (int c = 1; c < 8; ++c) {
      int s = vjx_smem(i);
      if (occ(s) > c) {
        if (otop < 1 || otop > c) continue;   // unreachable: vjx_capsm stays 0 and the launch refuses the cap
        int lo = s, hi = top;
        while (hi - lo > 128) {
          const int mid = (lo + hi) / 2 / 128 * 128;
          if (mid <= lo) break;
          if (occ(mid) > c) lo = mid; else hi = mid;
        }
        s = hi;
      }
      vjx_capsm[i][c] = s;
      vjx_capocc[i][c] = occ(s);
    }
  }
  vjx_ready = true;
}

// One launch per attention call (page size 1, two KV heads, 16 query heads, head dim 64: the caller's guards).
// Returns 0 once launched; any other value means nothing ran (a shape or config refusal) and K16's path runs.
int64_t vjx_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_a, torch::Tensor ws_b,
                torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t window, int64_t rope, int64_t n_splits,
                int64_t mode, int64_t pdl, double scale_log2) {
  // apullin change (10): mode bits 16 (one CTA per SM) and 32 (vjx_prefetch first) on the cooperative q_len 8
  // instance (verify 16 sliding)
  const bool one = (mode & 16) != 0, pf = (mode & 32) != 0;
  const int base = (int)(mode & 15);
  // apullin change (11): mode bits 256 x C, a residency cap of C CTAs per SM on any instance (r167)
  const int cap = (int)((mode >> 8) & 7);
  const int64_t plain = mode & ~(int64_t)(7 << 8);
  const int i = L == 1 ? (plain == 3 ? 1 : (plain == 1 ? 0 : -1)) : ((L == 8 && base == 3 && (plain & ~63) == 0) ? 2 : -1);
  if (!vjx_ready || i < 0 || n_splits < 1 || n_splits > 8 || B < 1 || B > 4096) return 1;
  if (cap && (one || vjx_capsm[i][cap] == 0)) return 6;   // apullin change (11)
  if (qkv.numel() >= (1LL << 31) || page_table.numel() >= (1LL << 31) || out.numel() >= (1LL << 31) ||
      k_cache.numel() / 128 >= (1LL << 31) || k_cache.numel() != v_cache.numel() || ws_cnt.numel() < 32768)
    return 2;
  if ((long long)B * L * 16 * n_splits * 64 > ws_a.numel() || (long long)B * L * 16 * n_splits * 2 > ws_b.numel()) return 3;
  if ((long long)n_splits * B > (long long)(cap ? vjx_capocc[i][cap] : one ? vjx_occ1 : vjx_occ[i]) * vjx_nsm && base == 3)
    return 4;   // not all resident (apullin change (11): at the capped occupancy)
  if (pf && (window <= 0 || (long long)B * window >= (1LL << 31))) return 5;   // apullin change (10)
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
  p.ws_o = ws_a.data_ptr<float>();
  p.ws_ml = ws_b.data_ptr<float>();
  p.ns = (int)n_splits;
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = 16; p.Hkv = 2; p.P = 1; p.lp = 0;
  p.pt_stride = (int)page_table.stride(0);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = 0;
  p.ns_magic = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = 128; p.lrb = 7;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.scale_log2 = (float)scale_log2;
  p.coop = base == 3 ? 1 : 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)n_splits, (unsigned)B, 1u);
  cfg.blockDim = dim3((unsigned)vjx_threads(i), 1u, 1u);
  // apullin change (10): one CTA per SM; (11): a residency cap
  cfg.dynamicSmemBytes = (size_t)(cap ? vjx_capsm[i][cap] : one ? vjx_smem1 : vjx_smem(i));
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, vjx_kern(i), p));
  return 0;
}
"""

VJX_CPP_SRC = r"""
int64_t vjx_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_a, torch::Tensor ws_b,
                torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t window, int64_t rope, int64_t n_splits,
                int64_t mode, int64_t pdl, double scale_log2);
void vjx_warm();
"""

VJX_ON = True
# (batch, q_len, window) -> shape; page size 1, two KV heads, 16 query heads, head dim 64 (checked per call)
VJX_SHAPES = {(32, 1, 2048): 'd32s', (32, 8, 2048): 'v32s', (16, 8, 2048): 'v16s'}
# shape -> (splits per request, launch mode: 1 plain with a last-arriver finalize, 3 cooperative finalize, plus
# 16 one CTA per SM and 32 the L2 prefetch kernel first (r164), 256 x C at most C CTAs per SM (r167); PDL:
# True / False, or None = a PDL secondary only behind qkvbig, r155)
VJX_PLAN = {"d32s": (8, 513, True), "v32s": (4, 3, False), "v16s": (8, 19, None)}
VJX_OUT = {"d32s": (32, 1), "v32s": (32, 8), "v16s": (16, 8)}
VJX_SLOT_ROWS = 32768  # split slots per call: rows x slots, at most 4,096 rows x 8 slots
VJX_LOG2E = 1.4426950408889634
_vjx_box = {}
_vjx_state = None


def _vjx_ext():
    return load_inline(name="okc_vjx_r208lw_90a_p220_r261tr062b1_r261tr085b1_r261au038", cpp_sources=VJX_CPP_SRC, cuda_sources=VJX_CUDA_SRC,
                       functions=["vjx_run", "vjx_warm"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                       extra_cflags=["-O3"], verbose=False)


def _vjx_build():
    """prepare()'s build thread: never raises; a failed build keeps K16's attention."""
    try:
        _vjx_box["ext"] = _vjx_ext()
    except Exception as exc:  # noqa: BLE001
        _vjx_box["err"] = repr(exc)[-200:]


def _vjx_prepare(device):
    """Before any capture: warm the extension (shared-memory attributes, occupancy) and allocate everything a call
    uses: the split slots, the integer counters (zeroed once here; the kernel resets them itself), the out buffers and
    both RoPE tables (K16's recipe: theta^(-i/64) in Python doubles, rounded to FP32; zeros on full layers)."""
    global _vjx_state
    _vjx_state = None
    ext = _vjx_box.get("ext")
    if ext is None:
        print("R161_VJX off: " + _vjx_box.get("err", "no build")[-120:], flush=True)
        return None
    try:
        ext.vjx_warm()
        st = {"ext": ext,
              "freq": {float(ROPE_THETA): torch.tensor([ROPE_THETA ** (-i / 64) for i in range(0, 64, 2)],
                                                       dtype=torch.float32, device=device),
                       0.0: torch.zeros(32, dtype=torch.float32, device=device)},
              "ws_o": torch.zeros(VJX_SLOT_ROWS * 64, dtype=torch.float32, device=device),
              "ws_ml": torch.zeros(VJX_SLOT_ROWS * 2, dtype=torch.float32, device=device),
              "ws_cnt": torch.zeros(32768, dtype=torch.int32, device=device),
              "out": {k: torch.empty((b, n, 1024), dtype=torch.bfloat16, device=device) for k, (b, n) in VJX_OUT.items()}}
    except Exception as exc:  # noqa: BLE001
        print("R161_VJX off: " + repr(exc)[-120:], flush=True)
        return None
    _vjx_state = st
    print("R161_VJX on: " + (",".join(sorted(VJX_SHAPES.values())) or "none"), flush=True)
    return st


def _vjx_attention(data, qkv, r155_qb):
    """The gated attention output [T, 1024] at VJX_SHAPES (one launch: the new K/V rows, split attention, the
    deterministic slot merge, rmsnorm * sigmoid(gate)), or None, and K16's paths run. Shape and config checks only."""
    st = _vjx_state
    if st is None:
        return None
    cfg = data["config"]
    b, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    shape = VJX_SHAPES.get((b, length, window))
    if (shape is None or cfg["page_size"] != 1 or cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16
            or cfg["head_dim"] != 64):
        return None
    freq = st["freq"].get(float(cfg["rope_theta"]))
    sl, loc, pt, kc, vc = data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"]
    if (freq is None or qkv.dtype != torch.bfloat16 or tuple(qkv.shape) != (b * length, 2304) or not qkv.is_contiguous()
            or sl.dtype != torch.int32 or not sl.is_contiguous() or loc.dtype != torch.int64 or not loc.is_contiguous()
            or pt.dtype != torch.int32 or pt.dim() != 2 or pt.stride(1) != 1 or not kc.is_contiguous()
            or not vc.is_contiguous() or kc.element_size() != 1 or vc.element_size() != 1
            or kc.numel() >= 1 << 31 or pt.numel() >= 1 << 31):
        return None
    splits, mode, pdl = VJX_PLAN[shape]
    out = st["out"][shape]
    if tuple(out.shape) != (b, length, 1024):
        return None
    rc = st["ext"].vjx_run(qkv, sl, loc, kc, vc, pt, data["k_scale"], data["v_scale"], freq, out, st["ws_o"],
                           st["ws_ml"], st["ws_cnt"], b, length, window, 1 if cfg["rope_theta"] else 0, splits, mode,
                           int(bool(r155_qb) if pdl is None else pdl),
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * VJX_LOG2E)
    return out.view(b * length, 1024) if rc == 0 else None


def _attention(data, qkv, r155_qb=False):
    """The gated attention output [T, Hq*64] from the fused projection [T, 2304] (attention_decode v18 with r38 decode dispatch), or None
    for shapes it doesn't cover (the caller then runs SGLang's modules)."""
    cfg = data["config"]
    b, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page, window, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
    if d != 64 or hq != 8 * hkv or length not in (1, 8) or not 0 <= window <= 2048:
        return None
    if VJX_ON:  # r161: the vjeux-derived attention at VJX_SHAPES; None = K16's paths below
        o = _vjx_attention(data, qkv, r155_qb)
        if o is not None:
            return o
    r90_splits = _r90_slide_native_splits(b, length, hkv, page, window, theta)
    if r90_splits:  # r90: verify sliding on a3's native-ring chain (dispatch above)
        return _r90_slide_native(data, qkv, r90_splits, r155_qb)
    fused = bool(window) and (length == 1 or b * hkv <= 8)  # r25 small-batch verify
    # Full-layer decode uses split-KV at all batches; r38 covers B2-15 with a 384-CTA wave budget. Full-layer
    # verify at B = 1 keeps v10's gather kernel; B >= 2 uses r17b's FA3 64x192 retile (8/4 capped splits).
    split = not window and length == 1 and hkv % 2 == 0
    verify = not window and length == 8 and b == 1 and hkv % 2 == 0
    verify17 = not window and length == 8 and hkv % 2 == 0 and page == 1 and (b >= 5 or (b == 1 and hkv == 2))  # dl_v58h: native from B 5 (B 2-4 keep SGLang's FA3)
    retile = False  # dl_v58e: the vendored FA3 retile build is gone; these nearby shapes take SGLang's FA3 below
    pipe = bool(window) and length == 8 and 32 < b * hkv < 96
    x = qkv.view(b, length, -1)
    many = b * (hkv // 2) > 1
    tile = (64 if many else 32) if split else 0  # 64-key tiles, three ring stages, for several requests
    splits = FULL_SPLITS(b, hkv) if split else 0
    flat = split and many and page == 1 and 16 <= b <= 64  # r135
    if flat:
        splits = 3 * torch.cuda.get_device_properties(x.device).multi_processor_count
    if verify:  # two resident 256-thread CTAs/SM: one wave of splits
        splits = min(256, max(1, 256 // (b * (hkv // 2))))
    if verify17:
        splits = _verify17_splits(b, hkv)
    qf16 = flat and R185_FLAT_QF16  # r185: the flat path's F16 q bank (its own key)
    key = (x.device, tuple(x.shape), tuple(x.stride()), hq, hkv, window, theta, fused, pipe, split, tile, verify, verify17, retile, qf16)
    bank = _attn_workspace.get(key)
    if bank is None:
        out = torch.empty((b, length, hq * d), dtype=torch.bfloat16, device=x.device)
        # Config constants and fully overwritten scratch only; nothing derived from an input is kept.
        freq = torch.tensor([theta ** (-i / d) for i in range(0, d, 2)] if theta else [0.0] * 32,
                            dtype=torch.float32, device=x.device)
        if fused:
            bank = (out, freq)
        elif split or verify or verify17:
            q = torch.empty((b * length, hq, d), dtype=torch.float16 if qf16 else torch.float8_e4m3fn, device=x.device)
            # r261af: full_verify_native holds its split partial O in BF16 at 16 / 17 splits (v16f / v32f; official
            # rules), merged by r60_combine_warp<16 / 17> in FP32; so does verify 1 full (full_verify_fused_forward,
            # the only user of this key at b == 1, merged by r60_combine_bulk<true, true>); the stats and every other
            # path stay FP32
            pb16 = verify17 and ((b >= 2 and splits >= 16) or (b == 1 and R222_V1F_FUSED))
            partial = torch.empty((b * length * hq, splits, d), dtype=torch.bfloat16 if pb16 else torch.float32, device=x.device)
            stats = torch.empty((b * length * hq, splits, 2), dtype=torch.float32, device=x.device)
            bank = (out, q, freq, partial, stats)
        else:
            q = torch.empty((b * length, hq, d), dtype=torch.float8_e4m3fn, device=x.device)
            bank = (out, q, freq)
        _attn_workspace[key] = bank
    ext = _attn_ext()
    if pipe:
        out, q, freq = bank
        ext.slide4_forward(x, data["positions"], data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"],
                           data["page_table"], data["k_scale"], data["v_scale"], freq, out,
                           hq, hkv, page, window, cfg["qk_scale_factor"], cfg["sm_scale"], bool(theta), 2)
        return out.view(b * length, hq * d)
    if fused:
        out, freq = bank
        sc, nw = (8, 4) if length == 1 and b >= 8 else (8, 8)
        slide_fn = ext.slide2_pdl_forward if b == 1 else ext.slide2_forward  # r66: verify 1 too
        slide_fn(x, data["positions"], data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"],
                           data["page_table"], data["k_scale"], data["v_scale"], freq, out,
                           hq, hkv, page, window, cfg["qk_scale_factor"], cfg["sm_scale"], bool(theta),
                           sc, nw, R201_D16S_CAP)
        return out.view(b * length, hq * d)
    if split or verify or verify17:
        out, q, freq, partial, stats = bank
    else:
        out, q, freq = bank
    if split and b * (hkv // 2) == 1:  # one request: the preparation runs inside the split kernel
        ext.full_fused_forward_pdl(x, data["positions"], data["cache_loc"], data["cache_seqlens"], data["k_cache"],
                               data["v_cache"], data["page_table"], data["k_scale"], data["v_scale"], partial, stats,
                               out, hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out.view(b * length, hq * d)
    if verify17 and b == 1 and R222_V1F_FUSED:  # r222: prepare_full folded into the verify kernel
        ext.full_verify_fused_forward(x, data["positions"], data["cache_loc"], data["cache_seqlens"], data["k_cache"],
                                      data["v_cache"], data["page_table"], data["k_scale"], data["v_scale"],
                                      partial, stats, out, hq, hkv, cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out.view(b * length, hq * d)
    chain17 = verify17 and (b == 1 or r155_qb or (R261AF_CHAIN2W and b >= 31 and hkv == 2 and splits == 16))  # r261af
    prepare_fn = ext.full_prepare_pdl if (split and many) or chain17 else ext.full_prepare  # dl_v94: PDL chain at verify 1 only (verify 16/32 full read -0.24 / -0.37% with it, r91 lab)
    prepare_fn(x, data["positions"], data["cache_loc"], q, data["k_cache"], data["v_cache"],
                     data["k_scale"], data["v_scale"], freq, hq, hkv, bool(theta))
    if flat:
        hdr = _r135_hdr.get((x.device, b))
        if hdr is None:
            hdr = _r135_hdr[(x.device, b)] = torch.zeros((b,), dtype=torch.int32, device=x.device)
        ext.full_flat_forward(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                              data["page_table"], data["k_scale"], data["v_scale"], partial, stats, hdr, x, out,
                              hq, hkv, cfg["sm_scale"] * cfg["qk_scale_factor"], R201_FLAT_FIX)
        return out.view(b * length, hq * d)
    if split:
        ext.full_split_forward(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                               data["page_table"], data["k_scale"], data["v_scale"], partial, stats, x, out,
                               hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"], tile, 3 if many else 4)
        return out.view(b * length, hq * d)
    if verify or verify17:
        fn = (ext.full_verify17_pdl_forward if chain17 else ext.full_verify17_forward) if verify17 else ext.full_verify_forward  # dl_v94; r155 tf: the PDL chain behind qkvbig
        tick = ()
        if verify17:  # r172: the ticket counters (zero at rest: every launch returns them to zero)
            t = _r172_tick.get((x.device, b))
            if t is None:
                t = _r172_tick[(x.device, b)] = torch.zeros((640,), dtype=torch.int32, device=x.device)
            tick = (t, R172_W1, R172_W2, R172_TMODE)
        fn(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                                data["page_table"], data["k_scale"], data["v_scale"], partial, stats, x, out,
                                hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"], _verify17_ring(b, hkv) if verify17 else 4,
                                *tick)
        return out.view(b * length, hq * d)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(b, hkv))
    att = flash_attn_with_kvcache(
        q=q, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(att, tuple):
        att = att[0]
    ext.full_post(att, x, out, hq, hkv)
    return out.view(b * length, hq * d)


@triton.jit
def _rmsnorm_gain(X, G, Y, N: tl.constexpr, EPS: tl.constexpr):
    # One row per program: y = bf16(x * rsqrt(mean(x^2) + eps) * g), in FP32, g = 1 + w precomputed in FP32.
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    tl.store(Y + row * N + cols, (x * r * tl.load(G + cols)).to(tl.bfloat16))


def _pre_expert_norm(x, gain):
    y = torch.empty_like(x)
    _rmsnorm_gain[(x.shape[0],)](x, gain, y, x.shape[1], RMS_EPS, num_warps=4)
    return y


R109_FUSE_MIN = 192  # r109 V1: fused norm+gather at T >= 192 (pooler chain last; step 1).


@triton.jit
def _rmsnorm_gain_gather(X, G, Y, N: tl.constexpr, EPS: tl.constexpr, FLATPOS, GATHERED):
    # r109 V1: _rmsnorm_gain's exact row program (same tl.sum, same block, num_warps 4)
    # plus lg_gather_fp's stores. y is stored to Y and to GATHERED[flatpos] for each
    # of the token's 8 pairs with flatpos >= 0. Bit-identical by construction.
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    y = (x * r * tl.load(G + cols)).to(tl.bfloat16)
    tl.store(Y + row * N + cols, y)
    for s in tl.static_range(8):
        pos = tl.load(FLATPOS + row * 8 + s)
        if pos >= 0:
            tl.store(GATHERED + pos * N + cols, y)


def _pre_expert_norm_gather(pooled, gain, flatpos, expert_input, gathered):
    # r109 V1: fused norm+gather, launched on the main stream after the join.
    _rmsnorm_gain_gather[(pooled.shape[0],)](pooled, gain, expert_input, pooled.shape[1], RMS_EPS,
                                              flatpos, gathered, num_warps=4)
    return expert_input, gathered


# r261ml (ml-016 at T = 256): _rmsnorm_gain_gather with G and the 8 flatpos loaded with the row. Bit-identical.
@triton.jit
def _r261ml_norm_gather(X, G, Y, N: tl.constexpr, EPS: tl.constexpr, FLATPOS, GATHERED):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols).to(tl.float32)
    g = tl.load(G + cols)
    k = tl.arange(0, 8)
    pv = tl.load(FLATPOS + row * 8 + k)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    y = (x * r * g).to(tl.bfloat16)
    # r261ml: no Y store: both classes read GATHERED (chord<1> too, by position), so Y has no reader (~half the stores).
    for s in tl.static_range(8):
        pos = tl.sum(tl.where(k == s, pv, 0), axis=0)
        if pos >= 0:
            tl.store(GATHERED + pos * N + cols, y)


# r136: the pre-expert norm (_rmsnorm_gain's row program) places its pairs; lg_route (table only) leaves the critical
# path. Position = rank in (local expert, pair) order: lg_route's off[e] + the expert's earlier pairs (pair order
# within an expert, not atomic order: rows are independent). Writes pair_tok, flatpos, with GATHER the gathered rows.
# r261ml (ml-065, after ml-034 / -050's (T, 2)): grid (T, 4): program (row, h) places the row's pairs 2h, 2h + 1, so the
# token with the most local pairs runs at most two serial rank reductions + row stores per CTA instead of eight (four
# CTAs per SM; the row, gain and id lines are shared through the SM's L1). Every program forms the row's y with the same
# code (bit-identical); Y (no GATHER only) is stored once, by h = 0.
@triton.jit
def _r136_norm_place(X, XS, G, Y, N: tl.constexpr, EPS: tl.constexpr, IDS, LS, NP, NPB: tl.constexpr,
                     GATHER: tl.constexpr, NORM: tl.constexpr, F32: tl.constexpr, GATHERED, PAIR_TOK, FLATPOS):
    # F32: X is the merged GEMM's FP32 output (rows XS apart), rounded to BF16 first (r128's _r128_norm)
    row = tl.program_id(0)
    h = tl.program_id(1)
    cols = tl.arange(0, N)
    x = tl.load(X + row * XS + cols)
    # r261ml: the gain, local_start and every pair's expert id load with the row, ahead of the norm's CTA reduction,
    # whose barriers held each a dependent L2 round trip behind it (G, then LS / IDS). Same values, same arithmetic.
    if NORM:
        g = tl.load(G + cols)
    ls = tl.load(LS)
    q = tl.arange(0, NPB)
    eq = tl.load(IDS + q, mask=q < NP, other=-1) - ls
    if F32:
        x = x.to(tl.bfloat16)
    if NORM:
        x = x.to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
        y = (x * r * g).to(tl.bfloat16)
    else:  # a pooler that folded the norm (none from 33 tokens today)
        y = x
    if not GATHER:  # r261ml: with GATHER both classes read GATHERED (chord<1> by position), so Y has no reader
        if h == 0:
            tl.store(Y + row * N + cols, y)
    kq = tl.where((eq >= 0) & (eq < 32) & (q < NP), eq * NPB + q, 1 << 30)  # every local pair's (expert, pair) key
    for s2 in tl.static_range(2):
        s = h * 2 + s2
        e = tl.load(IDS + row * 8 + s) - ls
        if (e >= 0) & (e < 32):
            p = tl.sum((kq < e * NPB + row * 8 + s).to(tl.int32), axis=0)
            tl.store(FLATPOS + row * 8 + s, p)
            tl.store(PAIR_TOK + p, row)
            if GATHER:
                tl.store(GATHERED + p * N + cols, y)
        else:
            tl.store(FLATPOS + row * 8 + s, -1)


def _gemv_cfg(k):
    """(BLOCK_N, BLOCK_K, warps, stages) of the 1-token GEMV for a K (H100 sweep + bf16_v3 on the judge, dl_v34)."""
    return GEMV_CFG.get(k, (1, min(2048, k), 8, 3))


@triton.jit
def _skinny_tc(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, X_ROW_STRIDE, BLOCK_M: tl.constexpr,
               BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # y[m, n] = x[m, :] . w[n, :] for all m < M (padded to BLOCK_M) and BLOCK_N columns, over the whole K (dl_v35).
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",  # r55: the norm may go resident
                              constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X + rows[:, None] * X_ROW_STRIDE + (k0 + kk)[None, :], mask=rows[:, None] < M, other=0.0)
        w = tl.load(W + cols[:, None] * K + (k0 + kk)[None, :], mask=cols[:, None] < N, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _skinny_tc_fused(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, X_ROW_STRIDE, G, S,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # v41: y = bf16(p * g) with p = bf16(x . w), plus each row's sum(p^2) into S (FP32 atomics).
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    kk = tl.arange(0, BLOCK_K)
    g = tl.load(G + cols, mask=cols < N, other=1.0)  # dl_v46c: issued before the K loop
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                              constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X + rows[:, None] * X_ROW_STRIDE + (k0 + kk)[None, :], mask=rows[:, None] < M, other=0.0)
        w = tl.load(W + cols[:, None] * K + (k0 + kk)[None, :], mask=cols[:, None] < N, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    p = acc.to(tl.bfloat16)
    pf = p.to(tl.float32)
    q = (pf * g[None, :]).to(tl.bfloat16)
    tl.store(Y + rows[:, None] * N + cols[None, :], q, mask=(rows[:, None] < M) & (cols[None, :] < N))
    sq = tl.where((rows[:, None] < M) & (cols[None, :] < N), pf * pf, 0.0)
    tl.atomic_add(S + rows, tl.sum(sq, axis=1), mask=rows < M)


@triton.jit
def _unpooler_gemv_fused(X, W, Y, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         G, S):
    # v41: 1-token pooler: y = bf16(p * g), p = bf16(accum), plus sum(p^2) into S[0].
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    g = tl.load(G + cols, mask=cols < N, other=1.0)  # dl_v46c: issued before the K loop (H100: -1.5 us at 1 token)
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                              constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + kk
        x = tl.load(X + k, k < K, 0).to(tl.float32)
        w = tl.load(W + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0,
                    cache_modifier=".cg").to(tl.float32)
        acc = tl.fma(x[None, :], w, acc)
    pf = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + cols, (pf * g).to(tl.bfloat16), mask=cols < N)
    tl.atomic_add(S, tl.sum(tl.where(cols < N, pf * pf, 0.0), axis=0))


def _nearby_skinny_cfg(layer, tokens):
    # Preserve every scored configuration; reuse a masked 16/32-row tile
    # for nearby small batches. No activation or context inspection.
    cfg = SKINNY_CFG.get((layer, tokens))
    if cfg is not None:
        return cfg
    if layer == "o" and 2 <= tokens < 16:
        return (64, 256, 4, 5)
    if layer == "pooler" and 2 <= tokens < 32:
        return (32, 512, 4, 4)
    return None


def _proj(x, w, layer=None, r30=None, w12=None, w12t=None, pf=None):
    if x.shape[0] == 128 and layer == "qkv_gate" and r30 is not None:
        out = _r150_project(x, r30.get("_r150"))
        if out is not None:
            return out
    out = _r93_project(x, r30.get("r93") if r30 is not None else None, layer)
    if out is not None:
        return out
    if x.shape[0] in (128, 256) and layer == "qkv_gate" and r30 is not None:
        projected = _r99b_project(x, r30.get("_r99b"), layer)
        if projected is not None:
            return projected
    if x.shape[0] == 256 and layer == "o" and r30 is not None:
        projected = _r234_project(x, r30.get("_r234"), layer)
        if projected is not None:
            return projected
    out = w12t_project(x, w12t, layer)
    if out is not None:
        return out
    out = w12_project(x, w12, layer, pf=pf)
    if out is not None:
        return out
    if r30 is not None:
        out=_r30_project(x,r30,layer,w.shape[0])
        if out is not None:return out
    """x @ w.T: at 1 token an FP32-accumulating GEMV (one output row per program, no split-K reduce), else cuBLAS."""
    if x.shape[0] != 1:
        cfg = _nearby_skinny_cfg(layer, x.shape[0])
        if cfg is None or x.stride(1) != 1:
            return _gemm(x, w)
        n, k = w.shape
        bn, bk, nw, ns = cfg
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        _skinny_tc[(triton.cdiv(n, bn),)](x, w, out, x.shape[0], n, k, x.stride(0), BLOCK_M=max(16, triton.next_power_of_2(x.shape[0])),
                                          BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns)
        return out
    n, k = w.shape
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    bn, bk, nw, ns = _gemv_cfg(k)
    _unpooler_gemv[(triton.cdiv(n, bn),)](x, w, out, n, k, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns, PDL_CONSUMER=layer=="o", PDL_PRODUCER=layer=="qkv_gate", launch_pdl=layer=="o")
    return out


def _pooler_proj(x, w, gain, normbuf, r30=None, w12=None, w12t=None):
    out = _r224_pooler(x, r30.get("r224") if r30 is not None else None, gain, normbuf)  # r267: exactly 32 tokens
    if out is not None:
        return out, True
    out = w12t_project(x, w12t, "pooler", gain, normbuf)
    if out is not None:
        return out, True
    out = w12_project(x, w12, "pooler", gain, normbuf)
    if out is not None:
        return out, True
    if r30 is not None:
        if x.shape[0]<=MOE_FUSED_MAX:
            out=_r30_project(x,r30,"pooler",w.shape[0],gain,normbuf)
            if out is not None:return out,True
        else:
            out=_r30_project(x,r30,"pooler",w.shape[0])
            if out is not None:return out,False
    """Pooler with the pre-expert norm folded (v41): (q, True) up to 32 tokens on the GEMV/skinny path
    (q = bf16(p*g), sum(p^2) accumulated into normbuf); else (p, False) via _proj."""
    m = x.shape[0]
    if m == 1:
        n, k = w.shape
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        bn, bk, nw, ns = _gemv_cfg(k)
        _unpooler_gemv_fused[(triton.cdiv(n, bn),)](x, w, out, n, k, BLOCK_N=bn, BLOCK_K=bk, G=gain, S=normbuf,
                                                   num_warps=nw, num_stages=ns)
        return out, True
    cfg = _nearby_skinny_cfg("pooler", m)
    if cfg is None or x.stride(1) != 1:
        return _proj(x, w, "pooler"), False
    n, k = w.shape
    bn, bk, nw, ns = cfg
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _skinny_tc_fused[(triton.cdiv(n, bn),)](x, w, out, m, n, k, x.stride(0), gain, normbuf,
                                            BLOCK_M=max(16, triton.next_power_of_2(m)), BLOCK_N=bn, BLOCK_K=bk,
                                            num_warps=nw, num_stages=ns)
    return out, True


MOE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cuda.h>
#include <stdexcept>
#include <string>
#include <algorithm>

#ifndef EPI_WARP
#define EPI_WARP 1
#endif
#ifndef DYN
#define DYN 1
#endif
#ifndef PFIN
#define PFIN 1
#endif
#ifndef SEPI2
#define SEPI2 0
#endif
#ifndef MAX_FUSED_TOKENS
#define MAX_FUSED_TOKENS 32
#endif
#ifndef FUSED32_GMAX
#define FUSED32_GMAX 2
#endif
#ifndef FUSED_CPS
#define FUSED_CPS 2
#endif
#ifndef FST0
#define FST0 5
#endif
#ifndef FST1
#define FST1 4
#endif
#ifndef FST2
#define FST2 3
#endif
#ifndef PDL_TRIG
#define PDL_TRIG 0
#endif
#ifndef R261MF_ETRIG
#define R261MF_ETRIG 1
#endif
#ifndef KROT
#define KROT 1
#endif
#ifndef EREL
#define EREL 1
#endif

// r140 (Council r140, claude seat): r116's activation-copy packaging (c) on the split producer (r106 S) and the consumer
#define R140_FA2_ON (GMAX == 2)
#define R140_FX1_ON (GMAX == 2 && DYN && VIRTUAL)
#ifndef HF
#define HF 0
#endif
#ifndef BANKS
#define BANKS 0
#endif
static_assert(BANKS >= 0 && BANKS <= 2, "BANKS is 0, 1 or 2");

#ifndef R226_TM1
#define R226_TM1 1
#endif

static_assert(MAX_FUSED_TOKENS == 16 || MAX_FUSED_TOKENS == 32, "fused threshold must be 16 or 32");
static_assert(FUSED32_GMAX == 1 || FUSED32_GMAX == 2, "decode-32 slot group count must be 1 or 2");

namespace {

constexpr int TOPK = 8;
constexpr int NLOCAL = 32;
constexpr int NCTA = 128;
constexpr int FCTA = 512;
constexpr int R284_TG_MODE = 2;
constexpr int FSS = FUSED_CPS == 1 ? 2 : 1;
template <int GMAX, int SS> constexpr int fused_ctas() { return SS == 1 ? (GMAX == 2 ? 132 : NCTA) * FUSED_CPS : NCTA; }
constexpr int NCONS = 8;
constexpr int NTHREADS = (NCONS + 1) * 32;
constexpr int GROUPS = 128;
constexpr int QD = 16;
constexpr int MAXP = 32 * TOPK;
constexpr int SLOTS = 32, TOKC = 64 * SLOTS, TOKS = 32, ECNT_PARITY = TOKC + TOKS * 32;
constexpr int R261MF_UPD1_WORD = 2 * ECNT_PARITY + 2 * (TOPK * GROUPS * 16 + TOPK * GROUPS);
constexpr int R140_GCLAIM = 62, R140_GDONE = 63;
static_assert((MAXP + 15 * NLOCAL) / 16 < R140_GCLAIM && R140_GDONE < 64,
              "r140: the gather's counters must never be a slot's phase-1 counter");
constexpr int WBLOCK = 9216;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t b = smem_u32(bar);
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  }
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy)
               : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf16x2_mul_lo(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf16x2_mul_hi(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float r_tanh_apx(float x){float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;}
__device__ __forceinline__ uint32_t scale_pair(uint8_t code) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
  float f = __half2float(*reinterpret_cast<__half*>(&hr)) * 9.223372036854775808e18f;
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b)) * 0x10001u;
}
__device__ __forceinline__ void dequant_word(uint32_t q, uint32_t (&b)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  b[0] = (q << 6) & P;
  b[1] = (q << 2) & P;
  b[2] = __funnelshift_r(q, q, 4) & P;
  b[3] = (q & 0x81808180u) | ((q >> 8) & 0x00400040u);
}

#ifndef R111_REV
#define R111_REV 1
#endif
#ifndef R89_HOT
#define R89_HOT 0
#endif
#ifndef R89_CHORD
#define R89_CHORD 0
#endif
#ifndef R89_CHORD_PR
#define R89_CHORD_PR 0
#endif
#ifndef R89_FUSED
#define R89_FUSED 0
#endif
static_assert(R89_HOT >= 0 && R89_HOT <= 2 && R89_CHORD >= 0 && R89_CHORD <= 2 && R89_FUSED >= 0 && R89_FUSED <= 2 &&
              (R89_CHORD_PR == 0 || R89_CHORD_PR == 1), "r89: decode modes are 0, 1 or 2; R89_CHORD_PR is 0 or 1");

__device__ __forceinline__ void dequant_pair(uint32_t q0, uint32_t q1, uint32_t (&a)[4], uint32_t (&b)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  uint32_t t;
  asm("prmt.b32 %0, %1, %2, 0x6341;" : "=r"(t) : "r"(q0), "r"(q1));
  a[0] = (q0 << 6) & P;  a[1] = __funnelshift_r(q0, q0, 4) & P;  a[2] = (q0 << 2) & P;  a[3] = t & P;
  b[0] = __funnelshift_r(q1, q1, 2) & P;  b[1] = (q1 << 4) & P;  b[2] = __funnelshift_r(q1, q1, 6) & P;
  b[3] = (q0 ^ q1) & P;
}
template <int DEC>
__device__ __forceinline__ void r89_dequant2(uint32_t q0, uint32_t q1, uint32_t (&a)[4], uint32_t (&b)[4]) {
  if constexpr (DEC == 1) {
    dequant_pair(q0, q1, a, b);
  }
}


template <int NSLOT>
struct Shared {
  int counts[NLOCAL], running[NLOCAL], cost_prefix[2][NSLOT + 1];
  int n_touched, lo1, hi1, lo2, hi2;
  int expert[NSLOT], off[NSLOT + 1];
};

template <int GMAX, int NT, int NSLOT, bool VIRTUAL>
__device__ void build_routing(int id0, int n_pairs, int local_start, Shared<NSLOT>& sh,
                              int16_t* flatpos, int16_t* pair_tok, int8_t* ids_s) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  static_assert(NT >= 32 * TOPK, "r261mf: build_routing takes one routing pair per thread");
  if (tid < n_pairs) {
    int e = id0 - local_start;
    if (e < 0 || e >= NLOCAL) e = -1;
    ids_s[tid] = static_cast<int8_t>(e);
    if (e >= 0) atomicAdd(&sh.counts[e], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int c = sh.counts[lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int total_pairs = __shfl_sync(0xffffffffu, incl, 31);
#if HF
#else
    sh.running[lane] = incl - c;
    if constexpr (VIRTUAL) {
      constexpr int CAP = GMAX * 8, PER_EXPERT = 32 / CAP;
      const int nsl = (c + CAP - 1) / CAP;
      int sincl = nsl;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, sincl, d);
        if (lane >= d) sincl += v;
      }
      const int sbase = sincl - nsl;
#pragma unroll
      for (int j = 0; j < PER_EXPERT; ++j) {
        if (j < nsl) {
          sh.expert[sbase + j] = lane;
          sh.off[sbase + j] = incl - c + j * CAP;
        }
      }
      if (lane == 31) {
        sh.n_touched = sincl;
        sh.off[sincl] = incl;
      }
    } else {
      const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
      const int idx = __popc(touched & lanemask_lt());
      if (c > 0) {
        sh.expert[idx] = lane;
        sh.off[idx] = incl - c;
      }
      if (lane == 31) {
        const int n = __popc(touched);
        sh.n_touched = n;
        sh.off[n] = incl;
      }
    }
    (void)total_pairs;
#endif
    __syncwarp();
    for (int base = 0; base < n_pairs; base += 32) {
      const int p = base + lane;
      const int e = p < n_pairs ? ids_s[p] : -1;
      const uint32_t same = __match_any_sync(0xffffffffu, e);
      const int rank = __popc(same & lanemask_lt());
      const int pos = e >= 0 ? sh.running[e] + rank : -1;
      __syncwarp();
      if (e >= 0 && rank == 0) sh.running[e] += __popc(same);
      __syncwarp();
      if (p < n_pairs) {
        flatpos[p] = static_cast<int16_t>(pos);
        if (pos >= 0) pair_tok[pos] = static_cast<int16_t>(p / TOPK);
      }
    }
    __syncwarp();
  }
  __syncthreads();
}

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#ifdef OKC_TIMELINE
#define STAMP(i) do { if (threadIdx.x == 0) tl[blockIdx.x * 8 + (i)] = globaltimer(); } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

__device__ __forceinline__ unsigned long long ld_acquire(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void r284_st_tag(unsigned long long* p, uint32_t data, uint32_t tag) {
  const unsigned long long w = (static_cast<unsigned long long>(tag) << 32) | data;
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ void r284_ld_tag2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];\n" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ bool r284_tagged(unsigned long long w, uint32_t tag) {
  return static_cast<uint32_t>(w >> 32) == tag;
}
__device__ __forceinline__ int ld_acquire_s32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int GMAX, int SS>
struct Cfg {
  static constexpr int NC = 8 * SS;
  static constexpr int NTHREADS = (NC + 1) * 32;
  static constexpr int MMAX = GMAX * 8;
  static constexpr int XB1 = SS * 512, XB2 = SS * 1024;
  static constexpr int XROW1 = XB1 + 16, XROW2 = XB2 + 16;
  static constexpr int WB = SS * WBLOCK;
  static constexpr int STAGE = (WB + MMAX * XROW2 + 127) / 128 * 128;
  static constexpr int NACC = GMAX >= 4 ? 1 : 4 / GMAX;
  static constexpr int PARTS1 = 2 * SS, PARTS2 = 4 * SS;
  static constexpr int RED_FLOATS = ((PARTS1 - 1) * 4 > (PARTS2 - 1) * 2 ? (PARTS1 - 1) * 4 : (PARTS2 - 1) * 2) * 32 * GMAX * 4;
  static constexpr int EPI_FLOATS = 2 * NC * GMAX * 32 * 4;
};

__device__ __forceinline__ void pin_offsets(int& a, int& b, int& c) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c));
}

template <int NC>
__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NC * 32)); }

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}

__device__ __forceinline__ int r111_poll(volatile int* qhead, const int* uq, int tail) {
  while (__shfl_sync(0xffffffffu, *qhead, 0) <= tail) {}
  __threadfence_block();
  return __shfl_sync(0xffffffffu, uq[tail % QD], 0);
}

#define R74_PRMT_SEL(h) ((h) == 0 ? 0x4240u : 0x4341u)

template <int GMAX, int G, bool FASTSCALE, int NACC, int DEC>
__device__ __forceinline__ void consume_stage_r89(uint32_t w, uint32_t scp, uint32_t xs, int xrow,
                                                  float (&acc)[GMAX][NACC][4]) {
  const uint4 wa = lds128(w), wb = lds128(w + (BANKS ? 512 : 16));
  const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  const uint32_t scb = lds32(scp);
  uint32_t sc[4];
  uint32_t sp2[2];
  if constexpr (FASTSCALE) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t c;
      asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(scb), "r"(0u), "r"(R74_PRMT_SEL(h)));
      sp2[h] = c * 0x10u + 0x5B805B80u;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t code = (scb >> (8 * j)) & 0xFFu;
      sc[j] = scale_pair(static_cast<uint8_t>(code));
    }
  }
  uint32_t xw[G][16];
#pragma unroll
  for (int gi = 0; gi < G; ++gi) {
    const uint32_t xp = xs + gi * 8 * xrow;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 u = lds128(xp + 16 * (BANKS >= 2 ? (v & 1) + 8 * (v >> 1) : v));
      xw[gi][4 * v] = u.x; xw[gi][4 * v + 1] = u.y; xw[gi][4 * v + 2] = u.z; xw[gi][4 * v + 3] = u.w;
    }
  }
#pragma unroll
  for (int k2 = 0; k2 < 8; k2 += 2) {
    uint32_t ap[2][4];
    r89_dequant2<DEC>(words[k2], words[k2 + 1], ap[0], ap[1]);
#pragma unroll
    for (int k = k2; k < k2 + 2; ++k) {
      uint32_t (&a)[4] = ap[k - k2];
      if constexpr (FASTSCALE) {
        const uint32_t p = sp2[k < 4 ? 0 : 1];
        a[0] = bf16x2_mul_lo(a[0], p);
        a[2] = bf16x2_mul_lo(a[2], p);
        a[1] = bf16x2_mul_hi(a[1], p);
        a[3] = bf16x2_mul_hi(a[3], p);
      } else {
        const uint32_t sa = sc[k < 4 ? 0 : 1], sb = sc[k < 4 ? 2 : 3];
        a[0] = bf16x2_mul(a[0], sa);
        a[2] = bf16x2_mul(a[2], sa);
        a[1] = bf16x2_mul(a[1], sb);
        a[3] = bf16x2_mul(a[3], sb);
      }
#pragma unroll
      for (int gi = 0; gi < G; ++gi) mma_bf16(acc[gi][k % NACC], a[0], a[1], a[2], a[3], xw[gi][2 * k], xw[gi][2 * k + 1]);
    }
  }
}

template <int GMAX, int G, bool FASTSCALE, int NACC, int NS, int STAGES, int STAGE>
__device__ __forceinline__ void consume_unit(uint64_t* full, uint64_t* empty, int& slot,
                                             uint32_t& parity, int woff, int soff, int xoff, int xrow, int lane,
                                             float (&acc)[GMAX][NACC][4]) {
#pragma unroll 1
  for (int c = 0; c < NS; ++c) {
    mbar_wait(&full[slot], parity);
    const uint32_t so = static_cast<uint32_t>(slot * STAGE);
#if R89_FUSED
    consume_stage_r89<GMAX, G, FASTSCALE, NACC, R89_FUSED>(so + woff, so + soff, so + xoff, xrow, acc);
#endif
    if constexpr (GMAX == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (FASTSCALE) {
      mbar_arrive(&empty[slot]);
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
    }
    if (++slot == STAGES) {
      slot = 0;
      parity ^= 1u;
    }
  }
}

__device__ __forceinline__ void mbar_wait_uni(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n R111_WAIT:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " vote.sync.all.pred p, p, 0xffffffff;\n"
      " @!p bra.uni R111_WAIT;\n}\n"
      :
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
}
__device__ __forceinline__ void r226_cross(uint64_t* empty1, int& cross, uint32_t ps) {
  if (cross < 3) {
    mbar_wait(&empty1[cross], ps);
    mbar_wait(&empty1[cross + 1], ps);
    ++cross;
  }
}

template <int GMAX, int G, int NACC, int STAGE>
__device__ __forceinline__ void consume_slot(uint64_t* full, uint64_t* empty, int s, uint32_t parity, int woff, int soff,
                                             int xoff, int xrow, float (&acc)[GMAX][NACC][4]) {
  mbar_wait_uni(&full[s], parity);
  const uint32_t so = static_cast<uint32_t>(s * STAGE);
#if R89_FUSED
  consume_stage_r89<GMAX, G, true, NACC, R89_FUSED>(so + woff, so + soff, so + xoff, xrow, acc);
#endif
  if constexpr (GMAX == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  mbar_arrive(&empty[s]);
}

template <int GMAX, int G, int NACC, int NS, int STAGES, int STAGE>
__device__ __forceinline__ void consume_unit_rev(uint64_t* full, uint64_t* empty, int& slot, uint32_t& parity,
                                                 int woff, int soff, int xoff, int xrow, float (&acc)[GMAX][NACC][4]) {
  int rem = NS;
#pragma unroll 1
  while (true) {
    if (slot == 0) {
#pragma unroll 1
      while (rem >= STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s)
          consume_slot<GMAX, G, NACC, STAGE>(full, empty, s, parity, woff, soff, xoff, xrow, acc);
        parity ^= 1u;
        rem -= STAGES;
      }
      if (rem == 0) break;
    }
    if constexpr (NS % STAGES == 0) {
      __builtin_unreachable();
    }
    const int end = min(STAGES, slot + rem);
    rem -= end - slot;
#pragma unroll 1
    do {
      consume_slot<GMAX, G, NACC, STAGE>(full, empty, slot, parity, woff, soff, xoff, xrow, acc);
    } while (++slot < end);
    if (slot == STAGES) {
      slot = 0;
      parity ^= 1u;
    }
    if (rem == 0) break;
  }
}

template <int GMAX, bool FASTSCALE, int NACC, int NS, int STAGES, int STAGE, bool REV = false>
__device__ __forceinline__ void consume_unit_g(int groups, uint64_t* full, uint64_t* empty,
                                               int& slot, uint32_t& parity, int woff, int soff, int xoff, int xrow,
                                               int lane, float (&acc)[GMAX][NACC][4]) {
  static_assert(!REV || FASTSCALE, "r111: consume_unit_rev is the FAST path");
  if constexpr (GMAX > 1) groups = __reduce_max_sync(0xffffffffu, groups);
#define OKC_UNIT(GG) do { \
    if constexpr (REV) consume_unit_rev<GMAX, GG, NACC, NS, STAGES, STAGE>(full, empty, slot, parity, woff, soff, xoff, \
                                                                           xrow, acc); \
    else consume_unit<GMAX, GG, FASTSCALE, NACC, NS, STAGES, STAGE>(full, empty, slot, parity, woff, soff, xoff, xrow, \
                                                                    lane, acc); \
  } while (0)
  if (GMAX == 1 || groups <= 1) OKC_UNIT(1);
  else if (GMAX == 2 || groups == 2) OKC_UNIT(GMAX >= 2 ? 2 : 1);
  else if (GMAX == 3 || groups == 3) OKC_UNIT(GMAX >= 3 ? 3 : 1);
  else OKC_UNIT(GMAX >= 4 ? 4 : 1);
#undef OKC_UNIT
}

template <int GMAX, int NC>
__device__ __forceinline__ void publish_unit(float* stg, uint64_t* epi_full, uint64_t* epi_empty, int& unit,
                                             int warp, int lane, const float (&tot)[GMAX][4]) {
  const int b = unit & 1;
  mbar_wait(&epi_empty[b], ((unit >> 1) & 1) ^ 1u);
  float4* dst = reinterpret_cast<float4*>(stg) + (b * NC + warp) * GMAX * 32 + lane;
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi)
    dst[gi * 32] = make_float4(tot[gi][0], tot[gi][1], tot[gi][2], tot[gi][3]);
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_full[b]);
  ++unit;
}

template <int PHASE, int GMAX, int SS, bool FASTSCALE, int NSLOT, int TGE = 0>
__device__ __forceinline__ void epilogue_unit(const float* stg, uint64_t* epi_full, uint64_t* epi_empty, int unit,
                                              int q, const Shared<NSLOT>& sh, int lane, const float* gs1, const float* gs2,
                                              const float* normw, __nv_bfloat16* inter, __nv_bfloat16* ybuf,
                                              int* ecount, float* ss, const int16_t* pair_tok,
                                              const float* tok_scale, unsigned long long* r284_tgw = nullptr,
                                              uint32_t r284_tag = 0u, float* r284_ys = nullptr) {
  static_assert(TGE == 0 || (SS == 2 && GMAX == 1), "r284 (TG): decode 1 only (one pair per unit)");
  using C = Cfg<GMAX, SS>;
  constexpr int NT = PHASE == 1 ? 4 : 2, NP = PHASE == 1 ? C::PARTS1 : C::PARTS2;
  const int b = unit & 1, slot = q >> 7, grp = q & 127;
  const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
  const int g = lane >> 2, t = lane & 3;
  constexpr bool E1 = FASTSCALE || SS == 1, NWPF = E1 && PHASE == 2 && GMAX == 1;
  float gsraw = 0.f;
  if constexpr (E1) gsraw = PHASE == 1 ? __ldg(gs1 + e) : __ldg(gs2 + e);
  const float nw00 = NWPF ? __ldg(normw + grp * 32 + g) : 0.f, nw01 = NWPF ? __ldg(normw + grp * 32 + g + 8) : 0.f;
  const float nw10 = NWPF ? __ldg(normw + grp * 32 + 16 + g) : 0.f, nw11 = NWPF ? __ldg(normw + grp * 32 + 24 + g) : 0.f;
  constexpr bool R261MF_D1E = !DYN && PHASE == 1 && SS == 2 && GMAX == 1 && TGE == 0;
  constexpr bool R261MF_D2E = PHASE == 2 && (TGE & 2) != 0;
  float r261mf_s = 0.f;
  (void)r261mf_s;
  if constexpr (R261MF_D1E) r261mf_s = tok_scale[pair_tok[pos0]];
  mbar_wait(&epi_full[b], (unit >> 1) & 1u);
  const float4* src = reinterpret_cast<const float4*>(stg) + b * C::NC * GMAX * 32 + lane;
  if constexpr (!E1) gsraw = PHASE == 1 ? gs1[e] : gs2[e];
  const float gs = gsraw * 9.223372036854775808e18f;
  if constexpr (EREL == 2 || (EREL == 1 && SS == 2) || (DYN && GMAX == 1 && SS == 1)) {
    float4 vv[NT][GMAX];
#pragma unroll
    for (int tile = 0; tile < NT; ++tile)
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
        float4 v = src[(tile * GMAX + gi) * 32];
#pragma unroll
        for (int r = 1; r < NP; ++r) {
          const float4 p = src[((r * NT + tile) * GMAX + gi) * 32];
          v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        vv[tile][gi] = v;
      }
    __syncwarp();
    if (lane == 0) mbar_arrive(&epi_empty[b]);
    uint32_t r284_ib[NT] = {};
    (void)r284_ib;
    float ssq[GMAX][2];
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) { ssq[gi][0] = 0.f; ssq[gi][1] = 0.f; }
    constexpr int NTS = (R261MF_D1E || R261MF_D2E) ? 0 : NT;
#pragma unroll
    for (int tile = 0; tile < NTS; ++tile) {
      const int r0 = grp * 32 + tile * (PHASE == 1 ? 8 : 16) + g, r1 = r0 + 8;
      float n0 = 0.f, n1 = 0.f;
      if constexpr (PHASE == 2) { if constexpr (NWPF) { n0 = (tile ? nw10 : nw00) * gs; n1 = (tile ? nw11 : nw01) * gs; } else { n0 = normw[r0] * gs; n1 = normw[r1] * gs; } }
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
        const float val[4] = {vv[tile][gi].x, vv[tile][gi].y, vv[tile][gi].z, vv[tile][gi].w};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < m_e) {
            const long long row = static_cast<long long>(pos0 + i) * 4096;
            if constexpr (PHASE == 1) {
              const float s = tok_scale[pair_tok[pos0 + i]];
              const float gate = val[j] * gs * s, up = val[2 + j] * gs * s;
              if constexpr (R140_FA2_ON)
                {}
              else if constexpr ((TGE & 1) != 0)
                r284_ib[tile] = __bfloat16_as_ushort(__float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up));
              else
                inter[row + r0] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
            } else {
              const __nv_bfloat16 b0 = __float2bfloat16_rn(val[j] * n0);
              const __nv_bfloat16 b1 = __float2bfloat16_rn(val[2 + j] * n1);
              ybuf[row + r0] = b0;
              ybuf[row + r1] = b1;
              const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
              ssq[gi][j] += f0 * f0 + f1 * f1;
              if constexpr ((TGE & 2) != 0) {
                r284_ys[(pos0 + i) * 32 + (r0 - grp * 32)] = f0;
                r284_ys[(pos0 + i) * 32 + (r1 - grp * 32)] = f1;
              }
            }
          }
        }
      }
    }
    if constexpr (PHASE == 2 && !R261MF_D2E) {
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          float v = i < m_e ? ssq[gi][j] : 0.f;
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          v += __shfl_xor_sync(0xffffffffu, v, 16);
          if constexpr ((TGE & 2) != 0) {
            if (i < m_e && g == 0) r284_st_tag(r284_tgw + TOPK * GROUPS * 16 + (pos0 + i) * GROUPS + grp, __float_as_uint(v), r284_tag);
          } else {
            if (i < m_e && g == 0) atomicAdd(ss + pos0 + i, v);
          }
        }
      }
    }
    if constexpr (PHASE == 1 && (TGE & 1) != 0) {
#pragma unroll
      for (int tile = 0; tile < NT; ++tile) {
        const uint32_t hi = __shfl_down_sync(0xffffffffu, r284_ib[tile], 4);
        if (t == 0 && (g & 1) == 0)
          r284_st_tag(r284_tgw + (static_cast<long long>(pos0) * GROUPS + grp) * 16 + tile * 4 + (g >> 1),
                      r284_ib[tile] | (hi << 16), r284_tag);
      }
      return;
    }
    if constexpr (R261MF_D2E) {
      float v = 0.f;
      if (t == 0) {
        const long long row = static_cast<long long>(pos0) * 4096;
#pragma unroll
        for (int tile = 0; tile < NT; ++tile) {
          const int r0 = grp * 32 + tile * 16 + g, r1 = r0 + 8;
          const float n0 = (NWPF ? (tile ? nw10 : nw00) : normw[r0]) * gs;
          const float n1 = (NWPF ? (tile ? nw11 : nw01) : normw[r1]) * gs;
          const __nv_bfloat16 b0 = __float2bfloat16_rn(vv[tile][0].x * n0);
          const __nv_bfloat16 b1 = __float2bfloat16_rn(vv[tile][0].z * n1);
          ybuf[row + r0] = b0; ybuf[row + r1] = b1;
          const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
          v += f0 * f0 + f1 * f1;
          r284_ys[pos0 * 32 + (r0 - grp * 32)] = f0;
          r284_ys[pos0 * 32 + (r1 - grp * 32)] = f1;
        }
      }
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      if (lane == 0) r284_st_tag(r284_tgw + TOPK * GROUPS * 16 + pos0 * GROUPS + grp, __float_as_uint(v), r284_tag);
      return;
    }
    if constexpr (R261MF_D1E) {
      if (t == 0) {
        const long long row = static_cast<long long>(pos0) * 4096;
#pragma unroll
        for (int tile = 0; tile < NT; ++tile) {
          const float gate = vv[tile][0].x * gs * r261mf_s, up = vv[tile][0].z * gs * r261mf_s;
          inter[row + grp * 32 + tile * 8 + g] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
        }
      }
    }
    __threadfence();
    __syncwarp();
    if constexpr (PHASE == 1) {
      if (lane == 0) atomicAdd(ecount + SLOTS * slot, 1);
    } else {
      if (lane < m_e) atomicAdd(ecount + TOKC + TOKS * pair_tok[pos0 + lane], 1);
    }
    return;
  }
#if PFIN
  float ssp[GMAX][2];
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi) { ssp[gi][0] = 0.f; ssp[gi][1] = 0.f; }
#endif
#pragma unroll 1
  for (int tile = 0; tile < NT; ++tile) {
    const int r0 = grp * 32 + tile * (PHASE == 1 ? 8 : 16) + g, r1 = r0 + 8;
    float n0 = 0.f, n1 = 0.f;
    if constexpr (PHASE == 2) { if constexpr (NWPF) { n0 = (tile ? nw10 : nw00) * gs; n1 = (tile ? nw11 : nw01) * gs; } else { n0 = normw[r0] * gs; n1 = normw[r1] * gs; } }
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) {
      float4 v = src[(tile * GMAX + gi) * 32];
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        const float4 p = src[((r * NT + tile) * GMAX + gi) * 32];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      const float val[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = gi * 8 + 2 * t + j;
        if (i < m_e) {
          const long long row = static_cast<long long>(pos0 + i) * 4096;
          if constexpr (PHASE == 1) {
            const float s = tok_scale[pair_tok[pos0 + i]];
            const float gate = val[j] * gs * s, up = val[2 + j] * gs * s;
            if constexpr (R140_FA2_ON)
              inter[(static_cast<long long>(r0 / (C::XB2 / 2)) * MAXP + pos0 + i) * (C::XROW2 / 2) + r0 % (C::XB2 / 2)] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
            else
              inter[row + r0] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          } else {
#if PFIN
            const __nv_bfloat16 b0 = __float2bfloat16_rn(val[j] * n0);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(val[2 + j] * n1);
            ybuf[row + r0] = b0;
            ybuf[row + r1] = b1;
            const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
            ssp[gi][j] += f0 * f0 + f1 * f1;
#endif
          }
        }
      }
    }
  }
#if PFIN
  if constexpr (PHASE == 2) {
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = gi * 8 + 2 * t + j;
        float v = i < m_e ? ssp[gi][j] : 0.f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (i < m_e && g == 0) atomicAdd(ss + pos0 + i, v);
      }
    }
  }
#endif
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_empty[b]);
  __threadfence();
  __syncwarp();
  if constexpr (PHASE == 1) {
    if (lane == 0) atomicAdd(ecount + SLOTS * slot, 1);
  } else {
    if (lane < m_e) atomicAdd(ecount + TOKC + TOKS * pair_tok[pos0 + lane], 1);
  }
}

template<int STAGES>
__device__ __forceinline__ void advance_ring(int& slot, int& empty_parity) {
  if (++slot == STAGES) { slot = 0; empty_parity ^= 1; }
}

template <int GMAX, int SS, bool VIRTUAL>
constexpr bool r214_s1p() {
  return DYN && SS == 1 && GMAX == 2 && !VIRTUAL;
}
template <int GMAX, int SS, bool VIRTUAL>
constexpr bool r106_split() {
  return (SS == 1 && ((GMAX == 2 && VIRTUAL) || (DYN && GMAX == 1 && !VIRTUAL))) || (SS == 2 && GMAX == 1 && !VIRTUAL) ||
         r214_s1p<GMAX, SS, VIRTUAL>();
}

template <int GMAX, int SS, int STAGES, bool FASTSCALE, bool VIRTUAL = false, bool EPI = (EPI_WARP != 0)>
__global__ void __launch_bounds__((Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI) + int(EPI && SEPI2)) * 32, SS == 1 ? FUSED_CPS : 1)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
          const uint8_t* __restrict__ w1, const float* __restrict__ gs1, const uint8_t* __restrict__ w2,
          const float* __restrict__ gs2, const float* __restrict__ normw, __nv_bfloat16* __restrict__ inter,
          __nv_bfloat16* __restrict__ ybuf, int* __restrict__ ecount, __nv_bfloat16* __restrict__ out,
          unsigned long long* __restrict__ counter, int* __restrict__ dyn, float* __restrict__ norm_ss,
          int fuse_norm, float* __restrict__ ss0,
          float* __restrict__ ss1, int M, const int* __restrict__ local_start_ptr, unsigned long long* __restrict__ prof, const unsigned long long* __restrict__ route_ready) {
  static_assert(PFIN, "r46: the per-token finish reads the phase-2 epilogue's per-pair sums of squares");
  const int local_start = *local_start_ptr;
  using C = Cfg<GMAX, SS>;
  constexpr int NC = C::NC, MMAX = C::MMAX, STAGE = C::STAGE, NACC = C::NACC;
  constexpr bool SPLIT = r106_split<GMAX, SS, VIRTUAL>();
  constexpr bool S1P = r214_s1p<GMAX, SS, VIRTUAL>();
  constexpr bool TMR = R226_TM1 && DYN && SS == 1 && GMAX == 2 && STAGES == 3;
  constexpr int STAGES1 = TMR ? 4 : STAGES, STAGE1 = TMR ? C::WB + C::MMAX * C::XROW1 : STAGE;
  static_assert(!TMR || (STAGES1 * STAGE1 <= STAGES * STAGE && STAGE1 % 128 == 0 && (16 / SS) % STAGES1 == 0 &&
                         STAGES == 3 && STAGES1 == 4 && STAGE <= 2 * STAGE1 && 2 * STAGE <= 3 * STAGE1),
                "r226: TM1's small ring: large slot L overlaps small slots L and L + 1 only (L = 0, 1; L = 2 ends past "
                "small slot 3, over bytes phase 1 never uses)");
  constexpr int P1W = NC + 1 + int(EPI) + int(EPI && SEPI2);
  constexpr int THREADS = (NC + 1 + int(SPLIT) + int(EPI) + int(EPI && SEPI2)) * 32;
  constexpr int CTAS = fused_ctas<GMAX, SS>();
  constexpr bool EPI2 = EPI && SEPI2;
  constexpr bool R261MF_D1B_S = !DYN && SS == 2 && GMAX == 1 && !VIRTUAL && SPLIT && EPI2;
  constexpr bool R261MF_SCALE_HANDOFF = (DYN && SS == 1 && EPI) || R261MF_D1B_S;
  constexpr bool R284_TG = SS == 2 && GMAX == 1 && !VIRTUAL && !DYN && EPI2;
  constexpr bool R284_TGH = R284_TG && (R284_TG_MODE & 1) != 0, R284_TGT = R284_TG && (R284_TG_MODE & 2) != 0;
  constexpr bool R261MF_UPD1 = !DYN && GMAX == 1 && SS == 2 && !VIRTUAL && R284_TGT;
  constexpr bool R284_TGR = R284_TGH && (R284_TG_MODE & 4) != 0;
  static_assert(FCTA >= CTAS, "r261mf: every CTA arrives at least once");
  const unsigned long long ARRIVE = FCTA / CTAS + (FCTA % CTAS != 0 && static_cast<int>(blockIdx.x) < FCTA % CTAS ? 1 : 0);
  constexpr int NSLOT = VIRTUAL ? NLOCAL * (32 / (GMAX * 8)) : NLOCAL;
  static_assert(NSLOT <= 64, "r46: phase-2 slot counters live at ecount[64..127] of each parity");
  constexpr int NS1 = 16 / SS, NS2 = 8 / SS;
  constexpr bool PIN_OFFS = FASTSCALE || SS == 1;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* const full1 = TMR ? empty + STAGES : full;
  uint64_t* const empty1 = TMR ? full1 + STAGES1 : empty;
  Shared<NSLOT>& sh = *reinterpret_cast<Shared<NSLOT>*>(empty + STAGES + (TMR ? 2 * STAGES1 : 0));
  uint64_t* epi_full = reinterpret_cast<uint64_t*>(&sh + 1);
  uint64_t* epi_empty = epi_full + 2;
  float* stg = reinterpret_cast<float*>(epi_full + (EPI ? 4 : 0));
  float* red = stg;
  float* fin = stg + (EPI ? C::EPI_FLOATS : C::RED_FLOATS);
  int16_t* flatpos = reinterpret_cast<int16_t*>(fin + NC);
  int16_t* pair_tok = flatpos + M * TOPK;
  int8_t* ids_s = reinterpret_cast<int8_t*>(pair_tok + M * TOPK);
  int* uq = reinterpret_cast<int*>(ids_s + M * TOPK);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + (DYN ? QD : 0));
  int* psel = reinterpret_cast<int*>(const_cast<int*>(qhead) + (DYN ? 1 : 0));
  float* tok_scale = reinterpret_cast<float*>(psel + (PFIN ? 1 : 0));
  float* const r284_ys = tok_scale + 32;
  (void)r284_ys;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int n_pairs = M * TOPK;
  unsigned long long* tl = prof + 2 * NCTA * FUSED_CPS * 9 * 2;
  unsigned long long rr;
  {
    unsigned long long c;
    do {
      c = ld_relaxed(counter);
      rr = ld_acquire(route_ready);
    } while (rr <= c);
  }
  const int id0 = tid < n_pairs ? __ldcg(topk_ids + tid) : 0;
  const unsigned long long base = rr - FCTA;
  const int par = static_cast<int>((base / FCTA) & 1ULL);
  unsigned long long* const r284_tgi = reinterpret_cast<unsigned long long*>(ecount + 2 * ECNT_PARITY);
  unsigned long long* const r284_tgs = r284_tgi + TOPK * GROUPS * 16;
  const uint32_t r284_tag = static_cast<uint32_t>(base / FCTA) * 2u + 1u;
  (void)r284_tgi; (void)r284_tgs; (void)r284_tag;
  int* const dynp = dyn + par * 2;
#if DYN
  int claim0 = -1;
  if (fuse_norm && warp == NC && lane == 0) claim0 = atomicAdd(dynp, 1);
#endif
  if (tid < NLOCAL) sh.counts[tid] = 0;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1 + int(SPLIT && !S1P));
      mbar_init(&empty[s], FASTSCALE ? NC * 32 : NC);
    }
    if constexpr (TMR)
      for (int s = 0; s < STAGES1; ++s) {
        mbar_init(&full1[s], 1 + int(SPLIT && !S1P));
        mbar_init(&empty1[s], FASTSCALE ? NC * 32 : NC);
      }
    if constexpr (EPI) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        mbar_init(&epi_full[b], NC);
        mbar_init(&epi_empty[b], 1);
      }
    }
#if DYN
    *qhead = 0;
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  int* const ecnt = ecount + par * ECNT_PARITY;
  STAMP(0);
  build_routing<GMAX, THREADS, NSLOT, VIRTUAL>(id0, n_pairs, local_start, sh, flatpos, pair_tok, ids_s);
  STAMP(1);
  int pdl_q0 = -1;
  if (fuse_norm) {
    if (warp == NC) {
      const int total = sh.n_touched * GROUPS;
#if DYN
      if (lane == 0) { pdl_q0 = claim0; uq[0] = pdl_q0 < total ? pdl_q0 : -1; __threadfence_block(); *qhead = 1; }
#else
      pdl_q0 = static_cast<int>(blockIdx.x);
#endif
      __syncwarp();
      pdl_q0 = __shfl_sync(0xffffffffu, pdl_q0, 0);
      if (pdl_q0 < total) {
        const int slot = pdl_q0 >> 7, grp = pdl_q0 & 127;
        const int e = sh.expert[slot], m_e = sh.off[slot + 1] - sh.off[slot];
        const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
        const int rot = KROT ? (grp & (NS1 - 1)) : 0;
        const uint64_t wpol = l2_evict_first();
        for (int c = 0; c < STAGES; ++c) {
          mbar_wait(&empty1[c], 1);
          if (lane == 0) { mbar_expect_tx(&full1[c], C::WB + (SPLIT && !S1P ? 0 : m_e * C::XB1)); bulk_g2s(smem + c * STAGE1, src + static_cast<long long>((c + rot) & (NS1 - 1)) * C::WB, C::WB, &full1[c], wpol); }
        }
      }
    }
    cudaGridDependencySynchronize();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if constexpr (!SPLIT)
    if (warp == NC && pdl_q0 < sh.n_touched * GROUPS) {
      const int slot = pdl_q0 >> 7, grp = pdl_q0 & 127;
      const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;
      __syncwarp();
      if (lane < m_e) {
        const long long my_row = pair_tok[pos0 + lane];
        for (int c = 0; c < STAGES; ++c)
          bulk_g2s(smem + c * STAGE1 + C::WB + lane * C::XROW1, x + my_row * 4096 + ((c + rot) & (NS1 - 1)) * (C::XB1 / 2),
                   C::XB1, &full1[c]);
      }
    }
  }
  if (tid < 32) {
    float s = 1.0f;
    if (fuse_norm && tid < M) s = rsqrtf(norm_ss[tid] * (1.f / 4096.f) + 1e-5f);
    tok_scale[tid] = s;
  }
  if constexpr (R261MF_SCALE_HANDOFF) {
    if (warp == 0) {
      __syncwarp();
      if constexpr (R261MF_D1B_S) asm volatile("bar.arrive 5, 96;\n" ::: "memory");
      else asm volatile("bar.arrive 5, 64;\n" ::: "memory");
    }
  } else {
    __syncthreads();
  }
  if (!R261MF_SCALE_HANDOFF && tid == 0) {
    const unsigned long long old = atomicAdd(counter, ARRIVE);
    if (old + ARRIVE == base + FCTA)
      for (int i = 0; i < 32; ++i) norm_ss[i] = 0.f;
  }
  float* ss = (par ? ss1 : ss0);
  if (blockIdx.x == 0) {
    float* other = (par ? ss0 : ss1);
    int* other_cnt = ecount + (par ^ 1) * ECNT_PARITY;
    for (int i = tid; i < MAXP; i += THREADS) other[i] = 0.f;
    if (tid < 64) other_cnt[SLOTS * tid] = 0;
    if (tid < 32) other_cnt[TOKC + TOKS * tid] = 0;
    if (tid < 2) dyn[(par ^ 1) * 2 + tid] = 0;
  }

  const int r284_nu = (sh.n_touched * GROUPS - static_cast<int>(blockIdx.x) + CTAS - 1) / CTAS;
  (void)r284_nu;
  if constexpr (SPLIT) {
    if (warp == P1W) {
      unsigned long long r261mf_upd1 = 0;
      if constexpr (R261MF_UPD1)
        if (lane == 0) r261mf_upd1 = ld_relaxed(reinterpret_cast<const unsigned long long*>(ecount + R261MF_UPD1_WORD));
      int it = 0, ring_slot = 0, ring_empty_parity = 1;
      int p1cross = 0;
      uint32_t p1ps = 0;
#if DYN
      int tail = 0;
#endif
      const int total = sh.n_touched * GROUPS;
      int ready = -1;
      const __nv_bfloat16* xg = inter + 260 * 4096;
      const int* const gdone = ecnt + SLOTS * R140_GDONE;
      const int nch = sh.off[sh.n_touched] * NS1;
      bool xg_ready = false;
      (void)gdone; (void)nch;
      {
        constexpr int phase = 1;
#if !DYN
        for (int q = blockIdx.x; q < total; q += CTAS) {
#else
        while (true) {
          int q = 0;
          if (lane == 0) {
            while (*qhead <= tail) {}
            __threadfence_block();
            q = uq[tail % QD];
          }
          __syncwarp();
          q = __shfl_sync(0xffffffffu, q, 0);
          ++tail;
          if (q == (phase == 1 ? -1 : -2)) break;
#endif
          const int slot = q >> 7, grp = q & 127;
          const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
          const int ns = phase == 1 ? NS1 : NS2;
          const int rot = KROT ? (grp & (ns - 1)) : 0;
          const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
          bool xgu = false;
          if constexpr (phase == 1 && R140_FX1_ON) {
            if (!xg_ready) {
              int done = 0;
              if (lane == 0) done = ld_acquire_s32(gdone);
              if (__shfl_sync(0xffffffffu, done, 0) >= nch) {
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
                xg_ready = true;
              }
            }
            xgu = xg_ready;
          }
          (void)xgu;
          for (int c = 0; c < ns; ++c, ++it,
               advance_ring<phase == 1 ? STAGES1 : STAGES>(ring_slot, ring_empty_parity)) {
            const int s = ring_slot, kc = (c + rot) & (ns - 1);
            mbar_wait(&(phase == 1 ? empty1 : empty)[s], ring_empty_parity);
            uint8_t* stage = smem + s * (phase == 1 ? STAGE1 : STAGE);
            if (!S1P && lane == 0) {
              mbar_expect_tx(&(phase == 1 ? full1 : full)[s], m_e * (phase == 1 ? (xgu ? C::XROW1 : C::XB1) : (R140_FA2_ON ? C::XROW2 : C::XB2)));
            }
            if (phase == 2 && ready != slot) {
              if (lane == 0) {
                while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
              }
              __syncwarp();
              ld_acquire_s32(ecnt + SLOTS * slot);
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              ready = slot;
            }
            __syncwarp();
            if (phase == 1 ? xgu : R140_FA2_ON) {
              if (lane == 0) {
                if (phase == 1)
                  bulk_g2s(stage + C::WB, xg + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW1 / 2), m_e * C::XROW1, &(phase == 1 ? full1 : full)[s]);
                else
                  bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &(phase == 1 ? full1 : full)[s]);
              }
            } else if (lane < m_e) {
              if (phase == 1)
                bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &(phase == 1 ? full1 : full)[s]);
              else
                bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2), C::XB2, &(phase == 1 ? full1 : full)[s]);
            }
          }
        }
      }
      if constexpr (TMR) {
        p1ps = static_cast<uint32_t>(ring_empty_parity);
        ring_slot = 0;
        ring_empty_parity = 1;
      }
      if constexpr (R284_TGH) {
        const int nst = r284_nu * NS2;
        unsigned long long wa[16], wb[16];
        auto src_of = [&](int i) -> const unsigned long long* {
          const int q = static_cast<int>(blockIdx.x) + (i / NS2) * CTAS;
          const int slot = q >> 7, grp = q & 127;
          const int kc = ((i % NS2) + (KROT ? (grp & (NS2 - 1)) : 0)) & (NS2 - 1);
          return r284_tgi + (static_cast<long long>(sh.off[slot]) * GROUPS + 32 * kc) * 16 + 16 * lane;
        };
        auto issue = [&](unsigned long long (&w)[16], const unsigned long long* p) {
#pragma unroll
          for (int v = 0; v < 8; ++v) r284_ld_tag2(p + 2 * v, w[2 * v], w[2 * v + 1]);
        };
        auto settle_put = [&](unsigned long long (&w)[16], int i, unsigned long long (&w2)[16]) {
          const unsigned long long* p = src_of(i);
          const unsigned long long* p2 = i + 1 < nst ? src_of(i + 1) : p;
          (void)p2; (void)w2;
          while (true) {
            bool ok = true;
#pragma unroll
            for (int v = 0; v < 16; ++v) ok = ok && r284_tagged(w[v], r284_tag);
            if (__all_sync(0xffffffffu, ok)) break;
#pragma unroll
            for (int v = 0; v < 8; ++v)
              if (!r284_tagged(w[2 * v], r284_tag) || !r284_tagged(w[2 * v + 1], r284_tag))
                r284_ld_tag2(p + 2 * v, w[2 * v], w[2 * v + 1]);
            if constexpr (R284_TGR) {
              if (i + 1 < nst) {
#pragma unroll
                for (int v = 0; v < 8; ++v)
                  if (!r284_tagged(w2[2 * v], r284_tag) || !r284_tagged(w2[2 * v + 1], r284_tag))
                    r284_ld_tag2(p2 + 2 * v, w2[2 * v], w2[2 * v + 1]);
              }
            }
          }
          const int s = ring_slot;
          mbar_wait(&empty[s], ring_empty_parity);
          const uint32_t dst = smem_u32(smem + s * STAGE + C::WB) + 64 * lane;
#pragma unroll
          for (int v = 0; v < 4; ++v)
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + 16 * v), "r"(static_cast<uint32_t>(w[4 * v])),
                         "r"(static_cast<uint32_t>(w[4 * v + 1])), "r"(static_cast<uint32_t>(w[4 * v + 2])),
                         "r"(static_cast<uint32_t>(w[4 * v + 3])) : "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(&full[s]);
          ++it;
          advance_ring<STAGES>(ring_slot, ring_empty_parity);
        };
        if (nst > 0) issue(wa, src_of(0));
        for (int i = 0; i < nst; i += 2) {
          if (i + 1 < nst) issue(wb, src_of(i + 1));
          settle_put(wa, i, wb);
          if (i + 1 < nst) {
            if (i + 2 < nst) issue(wa, src_of(i + 2));
            settle_put(wb, i + 1, wa);
          }
        }
      } else if constexpr (!S1P) {
        constexpr int phase = 2;
#if !DYN
        for (int q = blockIdx.x; q < total; q += CTAS) {
#else
        while (true) {
          int q = 0;
          if (lane == 0) {
            while (*qhead <= tail) {}
            __threadfence_block();
            q = uq[tail % QD];
          }
          __syncwarp();
          q = __shfl_sync(0xffffffffu, q, 0);
          ++tail;
          if (q == (phase == 1 ? -1 : -2)) break;
#endif
          const int slot = q >> 7, grp = q & 127;
          const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
          const int ns = phase == 1 ? NS1 : NS2;
          const int rot = KROT ? (grp & (ns - 1)) : 0;
          const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
          bool xgu = false;
          (void)xgu;
          for (int c = 0; c < ns; ++c, ++it,
               advance_ring<phase == 1 ? STAGES1 : STAGES>(ring_slot, ring_empty_parity)) {
            const int s = ring_slot, kc = (c + rot) & (ns - 1);
            if constexpr (TMR && phase == 2) r226_cross(empty1, p1cross, p1ps);
            mbar_wait(&(phase == 1 ? empty1 : empty)[s], ring_empty_parity);
            uint8_t* stage = smem + s * (phase == 1 ? STAGE1 : STAGE);
            if (!S1P && lane == 0) {
              mbar_expect_tx(&(phase == 1 ? full1 : full)[s], m_e * (phase == 1 ? (xgu ? C::XROW1 : C::XB1) : (R140_FA2_ON ? C::XROW2 : C::XB2)));
            }
            if (phase == 2 && ready != slot) {
              if (lane == 0) {
                while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
              }
              __syncwarp();
              ld_acquire_s32(ecnt + SLOTS * slot);
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              ready = slot;
            }
            __syncwarp();
            if (phase == 1 ? xgu : R140_FA2_ON) {
              if (lane == 0) {
                if (phase == 1)
                  bulk_g2s(stage + C::WB, xg + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW1 / 2), m_e * C::XROW1, &(phase == 1 ? full1 : full)[s]);
                else
                  bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &(phase == 1 ? full1 : full)[s]);
              }
            } else if (lane < m_e) {
              if (phase == 1)
                bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &(phase == 1 ? full1 : full)[s]);
              else
                bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2), C::XB2, &(phase == 1 ? full1 : full)[s]);
            }
          }
        }
      }
      if constexpr (R261MF_UPD1) {
        if (lane == 0 && ready >= 0 && M == 1 && gridDim.x == 128 && r261mf_upd1) {
          const unsigned long long p = r261mf_upd1 + static_cast<unsigned long long>(blockIdx.x) * 65536ULL;
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], 32768;\n"
                       "cp.async.bulk.prefetch.L2.global [%1], 32768;\n" :: "l"(p), "l"(p + 32768ULL) : "memory");
        }
      }
      return;
    }
  }

  if (warp == NC) {
    const uint64_t wpol = l2_evict_first();
    int it = 0;
    int ring_slot = 0, ring_empty_parity = 1;
#if DYN
    const int total = sh.n_touched * GROUPS;
    int head = fuse_norm ? 1 : 0;
    int nxt1 = pdl_q0;
    constexpr bool R261MF_V1P2C = DYN && GMAX == 1 && SS == 1 && SPLIT && !S1P && !VIRTUAL;
    int nxt2 = R261MF_V1P2C ? -1 : 0;
    if (!fuse_norm && lane == 0) {
      nxt1 = atomicAdd(dynp, 1);
      uq[head % QD] = nxt1 < total ? nxt1 : -1;
      __threadfence_block();
      *qhead = head + 1;
      ++head;
    }
    __syncwarp();
    while (true) {
      int q = __shfl_sync(0xffffffffu, nxt1, 0);
      if (q >= total) break;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
      const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;
      {
        const int s = ring_slot;
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty1[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE1;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full1[s], C::WB + (SPLIT && !S1P ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(rot) * C::WB, C::WB, &full1[s], wpol);
        }
        __syncwarp();
        ++it;
        advance_ring<STAGES1>(ring_slot, ring_empty_parity);
      }
      if (lane == 0) {
        nxt1 = atomicAdd(dynp, 1);
        uq[head % QD] = nxt1 < total ? nxt1 : -1;
        __threadfence_block();
        *qhead = head + 1;
        ++head;
        if constexpr (R261MF_V1P2C)
          if (nxt1 >= total) nxt2 = atomicAdd(dynp + 1, 1);
      }
      for (int c = 1; c < NS1; ++c, ++it, advance_ring<STAGES1>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS1 - 1);
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty1[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE1;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full1[s], C::WB + (SPLIT && !S1P ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full1[s], wpol);
        }
        __syncwarp();
      }
    }
    int ready = -1;
    int cross = 0;
    uint32_t ps = 0;
    if constexpr (TMR) {
      ps = static_cast<uint32_t>(ring_empty_parity);
      ring_slot = 0;
      ring_empty_parity = 1;
    }
    if (lane == 0) {
      if constexpr (R261MF_V1P2C) {
        if (nxt2 < 0) nxt2 = atomicAdd(dynp + 1, 1);
      } else {
        nxt2 = atomicAdd(dynp + 1, 1);
      }
      uq[head % QD] = nxt2 < total ? nxt2 : -2;
      __threadfence_block();
      *qhead = head + 1;
      ++head;
    }
    __syncwarp();
    while (true) {
      int q = __shfl_sync(0xffffffffu, nxt2, 0);
      if (q >= total) break;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w2 + (static_cast<long long>(e) * GROUPS + grp) * 8 * WBLOCK;
      const int rot = KROT ? (grp & (NS2 - 1)) : 0;
      {
        const int s = ring_slot;
        if constexpr (TMR) r226_cross(empty1, cross, ps);
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT && !S1P ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(rot) * C::WB, C::WB, &full[s], wpol);
        }
        if constexpr (!SPLIT || S1P)
        if (ready != slot) {
          if (lane == 0) {
            while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
          }
          __syncwarp();
          ld_acquire_s32(ecnt + SLOTS * slot);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          ready = slot;
        }
        __syncwarp();
        if constexpr ((!SPLIT || S1P) && R140_FA2_ON) {
          if (lane == 0)
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(rot) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT || S1P) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + rot * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
        ++it;
        advance_ring<STAGES>(ring_slot, ring_empty_parity);
      }
      if (lane == 0) {
        nxt2 = atomicAdd(dynp + 1, 1);
        uq[head % QD] = nxt2 < total ? nxt2 : -2;
        __threadfence_block();
        *qhead = head + 1;
        ++head;
      }
      for (int c = 1; c < NS2; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS2 - 1);
        if constexpr (TMR) r226_cross(empty1, cross, ps);
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT && !S1P ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s], wpol);
        }
        __syncwarp();
        if constexpr ((!SPLIT || S1P) && R140_FA2_ON) {
          if (lane == 0)
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT || S1P) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
      }
    }
    if constexpr (R261MF_ETRIG && GMAX == 1 && SS == 1 && !VIRTUAL) {
      if (lane == 0) cudaTriggerProgrammaticLaunchCompletion();
    }
    return;
#else
    const int total = sh.n_touched * GROUPS;
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
      const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;
      for (int c = 0; c < NS1; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS1 - 1);
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT && !S1P ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s], wpol);
        }
        __syncwarp();
        if constexpr (!SPLIT)
        if (lane < m_e && !(fuse_norm && it < STAGES))
          bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &full[s]);
      }
    }
    int ready = -1;
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w2 + (static_cast<long long>(e) * GROUPS + grp) * 8 * WBLOCK;
      const int rot = KROT ? (grp & (NS2 - 1)) : 0;
      for (int c = 0; c < NS2; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS2 - 1);
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT && !S1P ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s], wpol);
        }
        if constexpr (!SPLIT || S1P)
        if (ready != slot) {
          if (lane == 0) {
            while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
          }
          __syncwarp();
          ld_acquire_s32(ecnt + SLOTS * slot);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          ready = slot;
        }
        __syncwarp();
        if constexpr ((!SPLIT || S1P) && R140_FA2_ON) {
          if (lane == 0)
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT || S1P) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
      }
    }
    return;
#endif
  }

  if constexpr (EPI) {
    if (warp == NC + 1) {
      int unit = 0;
      if constexpr (R140_FX1_ON) {
        constexpr int GB = 4;
        const int npos = sh.off[sh.n_touched], nch = npos * NS1;
        int* const gclaim = ecnt + SLOTS * R140_GCLAIM;
        int* const gdone = ecnt + SLOTS * R140_GDONE;
        __nv_bfloat16* xgw = inter + 260 * 4096;
        while (true) {
          int base = 0;
          if (lane == 0) base = atomicAdd(gclaim, GB);
          base = __shfl_sync(0xffffffffu, base, 0);
          if (base >= nch) break;
          const int n = min(GB, nch - base);
          uint4 v[GB];
#pragma unroll
          for (int k = 0; k < GB; ++k) {
            if (k < n) {
              const int ch = base + k, kc = ch / npos, pos = ch - kc * npos;
              v[k] = reinterpret_cast<const uint4*>(x + static_cast<long long>(pair_tok[pos]) * 4096 + kc * (C::XB1 / 2))[lane];
            }
          }
#pragma unroll
          for (int k = 0; k < GB; ++k) {
            if (k < n) {
              const int ch = base + k, kc = ch / npos, pos = ch - kc * npos;
              reinterpret_cast<uint4*>(xgw + (static_cast<long long>(kc) * MAXP + pos) * (C::XROW1 / 2))[lane] = v[k];
            }
          }
          __threadfence();
          __syncwarp();
          if (lane == 0) atomicAdd(gdone, n);
        }
      }
      if constexpr (R261MF_SCALE_HANDOFF) {
        if constexpr (R261MF_D1B_S) asm volatile("bar.sync 5, 96;\n" ::: "memory");
        else asm volatile("bar.sync 5, 64;\n" ::: "memory");
        if (lane == 0) {
          const unsigned long long old = atomicAdd(counter, ARRIVE);
          if (old + ARRIVE == base + FCTA)
            for (int i = 0; i < 32; ++i) norm_ss[i] = 0.f;
        }
      }
#if DYN
      int tail = 0, qe = 0;
      qe = r111_poll(qhead, uq, tail);
      while (qe != -1) {
        ++tail;
        if (M > 1 || (unit & 1) == 0 || !EPI2)
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        qe = r111_poll(qhead, uq, tail);
      }
      ++tail;
      qe = r111_poll(qhead, uq, tail);
      while (qe != -2) {
        ++tail;
        if (M > 1 || (unit & 1) == 0 || !EPI2)
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        qe = r111_poll(qhead, uq, tail);
      }
#else
      const int total = sh.n_touched * GROUPS;
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if (M > 1 || (unit & 1) == 0 || !EPI2)
          epilogue_unit<1, GMAX, SS, FASTSCALE, NSLOT, (R284_TGH ? 1 : 0)>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale, r284_tgi, r284_tag, r284_ys + ((q & 127) / CTAS) * TOPK * 32);
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if (M > 1 || (unit & 1) == 0 || !EPI2)
          epilogue_unit<2, GMAX, SS, FASTSCALE, NSLOT, (R284_TGT ? 2 : 0)>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale, r284_tgi, r284_tag, r284_ys + ((q & 127) / CTAS) * TOPK * 32);
#endif
      if constexpr (R284_TGT) {
        if (r284_nu >= 2) { __syncwarp(); asm volatile("bar.arrive 2, 64;\n" ::: "memory"); }
      }
      return;
    }
  }

  if constexpr (EPI2) {
    if (warp == NC + 2) {
      if constexpr (R261MF_D1B_S) asm volatile("bar.sync 5, 96;\n" ::: "memory");
      if (M > 1) return;
      int unit = 0;
#if DYN
      int tail = 0, qe = 0;
      if (lane == 0) {
        while (*qhead <= tail) {}
        __threadfence_block();
        qe = uq[tail % QD];
      }
      __syncwarp();
      qe = __shfl_sync(0xffffffffu, qe, 0);
      while (qe != -1) {
        ++tail;
        if ((unit & 1) == 1)
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        if (lane == 0) {
          while (*qhead <= tail) {}
          __threadfence_block();
          qe = uq[tail % QD];
        }
        __syncwarp();
        qe = __shfl_sync(0xffffffffu, qe, 0);
      }
      ++tail;
      if (lane == 0) {
        while (*qhead <= tail) {}
        __threadfence_block();
        qe = uq[tail % QD];
      }
      __syncwarp();
      qe = __shfl_sync(0xffffffffu, qe, 0);
      while (qe != -2) {
        ++tail;
        if ((unit & 1) == 1)
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        if (lane == 0) {
          while (*qhead <= tail) {}
          __threadfence_block();
          qe = uq[tail % QD];
        }
        __syncwarp();
        qe = __shfl_sync(0xffffffffu, qe, 0);
      }
#else
      const int total = sh.n_touched * GROUPS;
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if ((unit & 1) == 1)
          epilogue_unit<1, GMAX, SS, FASTSCALE, NSLOT, (R284_TGH ? 1 : 0)>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale, r284_tgi, r284_tag, r284_ys + ((q & 127) / CTAS) * TOPK * 32);
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if ((unit & 1) == 1)
          epilogue_unit<2, GMAX, SS, FASTSCALE, NSLOT, (R284_TGT ? 2 : 0)>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale, r284_tgi, r284_tag, r284_ys + ((q & 127) / CTAS) * TOPK * 32);
#endif
      if constexpr (R284_TGT) {
        const int npos = sh.off[sh.n_touched];
        const float twv = lane < TOPK ? __ldcg(topk_w + lane) : 0.f;
        float r261mf_sum = 0.f;
        if (r284_nu >= 2) asm volatile("bar.sync 2, 64;\n" ::: "memory");
        for (int p0 = 0; p0 < npos; p0 += 4) {
          unsigned long long w[4][4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const unsigned long long* src = r284_tgs + (p0 + k) * GROUPS + 4 * lane;
            if (p0 + k < npos) {
              r284_ld_tag2(src, w[k][0], w[k][1]);
              r284_ld_tag2(src + 2, w[k][2], w[k][3]);
            } else {
              w[k][0] = w[k][1] = w[k][2] = w[k][3] = static_cast<unsigned long long>(r284_tag) << 32;
            }
          }
          while (true) {
            bool ok = true;
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
              for (int i = 0; i < 4; ++i) ok = ok && r284_tagged(w[k][i], r284_tag);
            if (__all_sync(0xffffffffu, ok)) break;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const unsigned long long* src = r284_tgs + (p0 + k) * GROUPS + 4 * lane;
              if (!r284_tagged(w[k][0], r284_tag) || !r284_tagged(w[k][1], r284_tag)) r284_ld_tag2(src, w[k][0], w[k][1]);
              if (!r284_tagged(w[k][2], r284_tag) || !r284_tagged(w[k][3], r284_tag)) r284_ld_tag2(src + 2, w[k][2], w[k][3]);
            }
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float s = __uint_as_float(static_cast<uint32_t>(w[k][0]));
            s += __uint_as_float(static_cast<uint32_t>(w[k][1]));
            s += __uint_as_float(static_cast<uint32_t>(w[k][2]));
            s += __uint_as_float(static_cast<uint32_t>(w[k][3]));
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
            if (lane == p0 + k && p0 + k < npos) r261mf_sum = s;
          }
        }
        __syncwarp();
        const int r261mf_pos = lane < TOPK ? flatpos[lane] : -1;
        const float r261mf_ss = __shfl_sync(0xffffffffu, r261mf_sum, r261mf_pos >= 0 ? r261mf_pos : 0);
        const float r261mf_sc = twv * rsqrtf(r261mf_ss * (1.f / 4096.f) + 1e-8f);
        for (int m = 0; static_cast<int>(blockIdx.x) + m * CTAS < GROUPS; ++m) {
          const int grp = static_cast<int>(blockIdx.x) + m * CTAS;
          float accv = 0.f;
#pragma unroll
          for (int s = 0; s < TOPK; ++s) {
            const float sc = __shfl_sync(0xffffffffu, r261mf_sc, s);
            const int pos = flatpos[s];
            if (pos < 0) continue;
            accv += sc * r284_ys[(m * TOPK + pos) * 32 + lane];
          }
          out[grp * 32 + lane] = __float2bfloat16_rn(accv);
        }
      }
      return;
    }
  }

  const int g = lane >> 2, t = lane & 3;
  const int sub = warp >> 3, w8 = warp & 7;
  float acc[GMAX][NACC][4];
  int rslot = 0;
  uint32_t rpar = 0;
  int epi_unit = 0;
#if DYN
  int ctail1 = 0;
#endif
  {
    const int tile = w8 & 3, res = w8 >> 2, widx = res * 4 + tile, part = sub * 2 + res;
    const int woff = sub * WBLOCK + widx * 1024 + lane * (BANKS ? 16 : 32), soff = sub * WBLOCK + 8192 + widx * 128 + lane * 4;
    const int xoff = C::WB + part * 256 + t * (BANKS >= 2 ? 32 : 64) + g * C::XROW1;
    int fw = static_cast<int>(smem_u32(smem)) + woff, fs = static_cast<int>(smem_u32(smem)) + soff,
        fx = static_cast<int>(smem_u32(smem)) + xoff;
    if constexpr (PIN_OFFS) pin_offsets(fw, fs, fx);
#if DYN
    int q1 = 0;
    q1 = r111_poll(qhead, uq, ctail1);
    while (q1 != -1) {
      ++ctail1;
      const int q = q1;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#else
    const int total = sh.n_touched * GROUPS;
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#endif
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int a = 0; a < NACC; ++a) acc[gi][a][0] = acc[gi][a][1] = acc[gi][a][2] = acc[gi][a][3] = 0.f;
      consume_unit_g<GMAX, FASTSCALE, NACC, NS1, STAGES1, STAGE1, R111_REV && SS == 1 && FASTSCALE>(groups, full1, empty1,
                                                                rslot, rpar, fw, fs, fx, C::XROW1, lane, acc);
      float tot[GMAX][4];
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int a = 0; a < NACC; ++a) v += acc[gi][a][k];
          tot[gi][k] = v;
        }
      if constexpr (EPI) {
        publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      }
#if DYN
      q1 = r111_poll(qhead, uq, ctail1);
    }
    ++ctail1;
#else
    }
#endif
  }
  STAMP(2);
  STAMP(3);
  if constexpr (TMR) {
    rslot = 0;
    rpar = 0;
  }
  {
    const int tile = w8 & 1, res = w8 >> 1, widx = res * 2 + tile, part = sub * 4 + res;
    const int woff = sub * WBLOCK + widx * 1024 + lane * (BANKS ? 16 : 32), soff = sub * WBLOCK + 8192 + widx * 128 + lane * 4;
    const int xoff = C::WB + part * 256 + t * (BANKS >= 2 ? 32 : 64) + g * C::XROW2;
    int fw = static_cast<int>(smem_u32(smem)) + woff, fs = static_cast<int>(smem_u32(smem)) + soff,
        fx = static_cast<int>(smem_u32(smem)) + xoff;
    if constexpr (PIN_OFFS) pin_offsets(fw, fs, fx);
#if DYN
    int ctail2 = ctail1, q2 = 0;
    q2 = r111_poll(qhead, uq, ctail2);
    while (q2 != -2) {
      ++ctail2;
      const int q = q2;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#else
    const int total = sh.n_touched * GROUPS;
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#endif
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int a = 0; a < NACC; ++a) acc[gi][a][0] = acc[gi][a][1] = acc[gi][a][2] = acc[gi][a][3] = 0.f;
      consume_unit_g<GMAX, FASTSCALE, NACC, NS2, STAGES, STAGE, R111_REV && SS == 1 && FASTSCALE>(groups, full, empty,
                                                                rslot, rpar, fw, fs, fx, C::XROW2, lane, acc);
      float tot[GMAX][4];
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int a = 0; a < NACC; ++a) v += acc[gi][a][k];
          tot[gi][k] = v;
        }
      if constexpr (EPI) {
        publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      }
#if DYN
      q2 = r111_poll(qhead, uq, ctail2);
    }
#else
    }
#endif
  }
  STAMP(4);
#if PDL_TRIG == 0
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
  if constexpr (!R284_TGT) {
    constexpr bool R261MF_V1FP = DYN && GMAX == 1 && SS == 1 && !VIRTUAL;
    const int cpt = (R261MF_V1FP || M * 4096 > CTAS * NC * 32) ? 2 : 1;
    const int fc = NC * 32 * cpt, ncb = 4096 / fc;
    const int nitems = M * ncb;
    for (int item = blockIdx.x; item < nitems; item += CTAS) {
      const int tok = item / ncb, col = (item - tok * ncb) * fc + tid * cpt;
      int nloc = 0;
#pragma unroll
      for (int s = 0; s < TOPK; ++s) nloc += flatpos[tok * TOPK + s] >= 0;
      if (nloc > 0) {
        const int* cnt = ecnt + TOKC + TOKS * tok;
        if (tid == 0) {
          while (ld_acquire_s32(cnt) < nloc * GROUPS) __nanosleep(64);
        }
        consumers_sync<NC>();
        ld_acquire_s32(cnt);
      }
      if (cpt == 1) {
        float accv = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = __ldcg(topk_w + p) * rsqrtf(__ldcg(ss + pos) * (1.f / 4096.f) + 1e-8f);
          const float yv = __bfloat162float(__ldcg(ybuf + static_cast<long long>(pos) * 4096 + col));
          accv += sc * yv;
        }
        out[static_cast<long long>(tok) * 4096 + col] = __float2bfloat16_rn(accv);
      } else {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = __ldcg(topk_w + p) * rsqrtf(__ldcg(ss + pos) * (1.f / 4096.f) + 1e-8f);
          const float2 yv = __bfloat1622float2(
              __ldcg(reinterpret_cast<const __nv_bfloat162*>(ybuf + static_cast<long long>(pos) * 4096 + col)));
          a0 += sc * yv.x;
          a1 += sc * yv.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<long long>(tok) * 4096 + col) = __floats2bfloat162_rn(a0, a1);
      }
    }
  }
  STAMP(5);
  STAMP(6);
}

template <int GMAX, int SS, int STAGES, bool VIRTUAL = false, bool EPI = (EPI_WARP != 0)>
size_t fused_smem(int M) {
  using C = Cfg<GMAX, SS>;
  constexpr int NSLOT = VIRTUAL ? NLOCAL * (32 / (GMAX * 8)) : NLOCAL;
  constexpr bool TMR = R226_TM1 && DYN && SS == 1 && GMAX == 2 && STAGES == 3;
  return STAGES * C::STAGE + (2 * STAGES + (TMR ? 8 : 0) + (EPI ? 4 : 0)) * sizeof(uint64_t) + sizeof(Shared<NSLOT>) +
         ((EPI ? C::EPI_FLOATS : C::RED_FLOATS) + C::NC) * sizeof(float) +
         2 * static_cast<size_t>(M) * TOPK * sizeof(int16_t) + static_cast<size_t>(M) * TOPK +
         (DYN ? QD * sizeof(int) + sizeof(int) : 0) + (PFIN ? sizeof(int) : 0) + 32 * sizeof(float) +
         ((SS == 2 && GMAX == 1 && !VIRTUAL && !DYN && EPI && SEPI2 && (R284_TG_MODE & 2) != 0) ?
          static_cast<size_t>((GROUPS / fused_ctas<GMAX, SS>()) * TOPK * 32 + TOPK) * sizeof(float) : 0);
}

template <int GMAX, int SS, int STAGES, bool FAST, bool VIRTUAL = false>
void launch_fused(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
                  const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
                  torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& ecount, torch::Tensor& out, torch::Tensor& counter,
                  torch::Tensor& dyn, torch::Tensor& norm_ss, int fuse_norm, torch::Tensor& ss0, torch::Tensor& ss1, torch::Tensor& prof, const int* local_start, const unsigned long long* route_ready) {
  const int M = x.size(0);
  auto k = moe_fused<GMAX, SS, STAGES, FAST, VIRTUAL>;
  const size_t sm = fused_smem<GMAX, SS, STAGES, VIRTUAL>(M);
  TORCH_CHECK(sm <= static_cast<size_t>((228 / (SS == 1 ? FUSED_CPS : 1) - 1) * 1024), "fused shared memory exceeds the per-CTA budget");
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  constexpr int CTAS = fused_ctas<GMAX, SS>();
  if constexpr (SS == 1 && FUSED_CPS > 1) {
    static int checked = 0;
    if (!checked) {
      int per_sm = 0, sms = 0, dev = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI_WARP != 0) + int(EPI_WARP != 0 && SEPI2)) * 32, sm);
      TORCH_CHECK(per_sm * sms >= CTAS, "fused kernel: ", per_sm, " CTAs per SM x ", sms, " SMs < ", CTAS);
      checked = 1;
    }
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = CTAS; cfg.blockDim = (Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI_WARP != 0) + int(EPI_WARP != 0 && SEPI2)) * 32;
  cfg.dynamicSmemBytes = sm; cfg.stream = at::cuda::getCurrentCUDAStream();
  if (fuse_norm) { cfg.attrs = &attr; cfg.numAttrs = 1; }
  auto launch_error = cudaLaunchKernelEx(&cfg, k,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), topk_w.data_ptr<float>(),
      w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), normw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()),
      ecount.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<unsigned long long*>(counter.data_ptr()), dyn.data_ptr<int>(),
      norm_ss.data_ptr<float>(), fuse_norm,
      ss0.data_ptr<float>(), ss1.data_ptr<float>(), M, local_start,
      reinterpret_cast<unsigned long long*>(prof.data_ptr()), route_ready);
  TORCH_CHECK(launch_error == cudaSuccess, cudaGetErrorString(launch_error));
}

template <bool FAST>
void dispatch(int M, const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
              const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
              torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& ecount, torch::Tensor& out, torch::Tensor& counter,
              torch::Tensor& dyn, torch::Tensor& norm_ss, int fuse_norm, torch::Tensor& ss0, torch::Tensor& ss1, torch::Tensor& prof, const int* local_start, const unsigned long long* route_ready) {
  TORCH_CHECK(M <= 32, "fused path supports at most 32 tokens");
  if (M == 1)
    launch_fused<1, 2, FST0, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else if (M <= 8)
    launch_fused<1, FSS, FST1, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else if (M <= 16)
    launch_fused<2, FSS, FST2, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else {
#if FUSED32_GMAX == 1
#else
    launch_fused<2, FSS, FST2, FAST, true>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
#endif
  }
}


__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem_dst)), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive_noinc(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}


#ifndef LG_V33
#define LG_V33 1
#endif
#ifndef LG_HOT_MODE
#define LG_HOT_MODE 1
#endif
#ifndef LG_HOT_MIN_G
#define LG_HOT_MIN_G 2
#endif
#ifndef LG_BIG_BLOCK
#define LG_BIG_BLOCK 1
#endif
#ifndef LG_HOT_RATE
#define LG_HOT_RATE 125
#endif
#ifndef LG_WG_DEPTH
#define LG_WG_DEPTH 2
#endif
#ifndef LG_WG_CHUNK_BATCH
#define LG_WG_CHUNK_BATCH 2
#endif
#ifndef LG_PRMT
#define LG_PRMT 0
#endif
#ifndef LG_DESC_INC
#define LG_DESC_INC 0
#endif
#ifndef LG_DEPTH_SMALL
#define LG_DEPTH_SMALL 0
#endif
#ifndef LG_DEPTH_SMALL_G
#define LG_DEPTH_SMALL_G 6
#endif
#ifndef LG_NODRAIN
#define LG_NODRAIN 0
#endif
#ifndef LG_H2_RELEASE
#define LG_H2_RELEASE 0
#endif
#ifndef LG_HOT_WSCALE
#define LG_HOT_WSCALE 100
#endif
#if LG_HOT_WSCALE == 100
#define LG_HOT_UNIT_COST(g) (660 + 30 * (g))
#endif
#ifndef CC_REFILL_FIRST
#define CC_REFILL_FIRST 0
#endif
#ifndef LG_INGATHER
#define LG_INGATHER 0
#endif
#ifndef LG_GATHER_FP
#define LG_GATHER_FP 0
#endif
#ifndef LG_DESC64
#define LG_DESC64 0
#endif
#if LG_INGATHER
#else
#define LG_GATHER_PARAMS
#endif
#ifndef LG_COLD_PRUNE
#define LG_COLD_PRUNE 1
#endif
#define LG_WG (LG_HOT_MODE != 0)
#ifndef LG_V33_TMA
#define LG_V33_TMA 1
#endif
#ifndef LG_V33_TMA_MIN_G
#define LG_V33_TMA_MIN_G 4
#endif
#ifndef LG_V33_T4_G
#define LG_V33_T4_G 0
#endif
#ifndef LG_DYN
#define LG_DYN 1
#endif
#ifndef LG_ROWS
#define LG_ROWS 256
#endif
#ifndef LG_SPLIT_G
#define LG_SPLIT_G 0
#endif
static_assert(LG_ROWS == 128 || LG_ROWS == 256, "large rows must be 128 or 256");
constexpr int LG_UNIT_ROWS = LG_DYN ? LG_ROWS : 256;
constexpr bool LG_SPLIT = LG_DYN && LG_ROWS == 256 && LG_SPLIT_G > 0;
constexpr bool LG_V33_ON = LG_V33 && LG_UNIT_ROWS == 256 && !LG_SPLIT;
constexpr int LG_NC = LG_UNIT_ROWS / 32, LG_THREADS = (LG_NC + 1) * 32;
constexpr int LG_GMAX = 12, LG_TOK = LG_GMAX * 8;
constexpr int LG_W = LG_UNIT_ROWS * 72;
constexpr int LG_XROW = 272;
constexpr int LG_SLOT = LG_W + LG_TOK * LG_XROW;
constexpr int LG_STAGES = 5;
constexpr int LG_CHUNKS = 32;
#ifndef LG_LATE_CLAIM
#define LG_LATE_CLAIM 8
#endif
constexpr int LG_MAXCTA = 160;
constexpr int LG_MAXBLK = 4 * NLOCAL;
constexpr int LG_QD = 4;
constexpr int LG_SMEM = LG_STAGES * LG_SLOT + 2 * LG_STAGES * sizeof(uint64_t)
                      + (LG_DYN ? (LG_QD + 1) * sizeof(int) : 0);
#ifndef OKC_COST_BASE
#define OKC_COST_BASE 2
#endif
constexpr int LG_COST_BASE = OKC_COST_BASE;


#ifndef LG_POOL_MODEL
#define LG_POOL_MODEL 1
#endif

constexpr int LG_HOT_GMAX = LG_BIG_BLOCK ? 13 : 12;
constexpr int LG_HOT_SLOT = LG_W + LG_HOT_GMAX * 8 * 256;
constexpr int LG_HOT_SMEM = LG_STAGES * LG_HOT_SLOT + 2 * LG_STAGES * sizeof(uint64_t)
                         + (LG_QD + 1 + LG_NC) * sizeof(int);
#ifndef CC_CTAS
#define CC_CTAS 4
#endif
constexpr int LG_KH_MAX = 264, LG_KH_SLOT4 = 768;
struct LgTab {
  int cold_done[LG_MAXBLK];
  int hot_blocks, hot_claim[2], hot_ctas, cold_ctas;
  int phase_hot_ctas[2], phase_cold_ctas[2];
  int hot_min_g, elastic_phase2;
  int n_blocks;
  int blk_e[LG_MAXBLK], blk_pos0[LG_MAXBLK], blk_ntok[LG_MAXBLK];
  int range[2][LG_MAXCTA + 1];
  int order[LG_MAXBLK];
  int claim[2];
  int n_pairs, nunits[2], unit_end[2][LG_MAXBLK];
  int done[2][LG_SPLIT ? LG_MAXBLK * 32 * 8 : 1];
};
constexpr int LG_KH_TICKET = 64, LG_KH_PART_BYTE = 4096;
constexpr long long LG_KH_BUF_BYTES = LG_KH_PART_BYTE + 16LL * LG_KH_MAX * 2 * LG_KH_SLOT4;

__device__ __forceinline__ int lg_kh_units(int kh, bool pool, int hot, int hw, int cw, int h, int ncta, int workers,
                                           float cold_bw_factor) {
  const int gate = (kh >> 8) & 3;
  if (gate == 0 || (gate == 2 && pool)) {
    const float ht = hot && h ? __fdividef(float(((hot * 16 + h - 1) / h) * hw), float(hot)) : 0.f;
    const float ct = ncta > h ? __fdividef(float(16 * cw), float(ncta - h)) : 0.f;
    if (!(ct * cold_bw_factor > ht)) return 0;
  }
  return min((kh >> 16) ? (kh >> 16) : workers * (kh & 255) / 8, LG_KH_MAX);
}

__device__ __forceinline__ void lg_publish_head(volatile int* p, int head) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(smem_u32(const_cast<int*>(p))), "r"(head) : "memory");
}
__device__ __forceinline__ int lg_acquire_head(volatile int* p) {
  int head;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(head) : "r"(smem_u32(const_cast<int*>(p))) : "memory");
  return head;
}

__device__ __forceinline__ int lg_bucket(int groups) {
  return groups <= 4 ? groups : groups <= 6 ? 6 : groups <= 8 ? 8 : 12;
}

__device__ __forceinline__ int lg_cost(int ntok) {
  const int groups = (ntok + 7) >> 3;
  return LG_COST_BASE + lg_bucket(groups);
}

constexpr int R261ML_H2G_128 = 80, R261ML_H2G_256 = 64;
__host__ __device__ __forceinline__ int r261ml_hgrid(int m, int ncta) {
  const int g = m == 256 ? R261ML_H2G_256 : m == 128 ? R261ML_H2G_128 : ncta;
  return g < ncta ? g : ncta;
}

#ifndef LG_ROUTE_V2
#define LG_ROUTE_V2 1
#endif

#if LG_ROUTE_V2
static_assert(LG_DYN && !LG_SPLIT && LG_HOT_MODE == 1 && LG_POOL_MODEL == 1 && LG_UNIT_ROWS == 256,
              "lg_route v2 implements the v39 row-unit configuration only");
#ifndef LGR_NT
#define LGR_NT 1024
#endif
constexpr int LGR_THREADS = LGR_NT;
constexpr int LGR_MAX_PAIRS = 384 * TOPK;
constexpr int LGR_PER = (LGR_MAX_PAIRS + LGR_THREADS - 1) / LGR_THREADS;
constexpr int LGR_PW = (LG_MAXCTA + 31) / 32;
static_assert(LG_MAXBLK == 4 * NLOCAL && LGR_PW <= 32 && LGR_THREADS >= 256 && LGR_THREADS % 128 == 0, "lg_route v2 shape");
constexpr int R238_RF_PERMILLE = 1050;
__device__ __forceinline__ int r238_refit(int h, int n_pairs, int ncta) {
  if (n_pairs != 128 * TOPK || h <= 0 || h >= ncta) return h;
  return min(ncta - 1, max(1, (h * R238_RF_PERMILLE + 500) / 1000));
}
__global__ void __launch_bounds__(LGR_THREADS) lg_route(const int* __restrict__ topk_ids, int n_pairs, int local_start,
                                                        const int* __restrict__ local_start_ptr, int ncta,
                                                        float cold_bw_factor, LgTab* __restrict__ tab,
                                                        int* __restrict__ pair_tok, int* __restrict__ flatpos,
                                                        int kh = 0, int* __restrict__ kh_hdr = nullptr) {
  __shared__ int counts[NLOCAL], off[NLOCAL], running[NLOCAL];
  __shared__ int s_e[LG_MAXBLK], s_pos0[LG_MAXBLK], s_ntok[LG_MAXBLK];
  __shared__ __align__(16) int s_cost[LG_MAXBLK + 4];
  __shared__ int s_sum[8];
  __shared__ unsigned long long best[2][LGR_PW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ls = local_start_ptr ? *local_start_ptr : local_start;
  if (tid < LG_MAXBLK) tab->cold_done[tid] = 0;
  if (kh_hdr && tid < LG_KH_MAX) kh_hdr[LG_KH_TICKET + tid] = 0;
  if (tid < NLOCAL) { counts[tid] = 0; running[tid] = 0; }
  int ev[LGR_PER];
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    ev[k] = p < n_pairs ? topk_ids[p] : 0;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    ev[k] = p < n_pairs ? ev[k] - ls : -1;
    if (ev[k] >= 0 && ev[k] < NLOCAL) atomicAdd(&counts[ev[k]], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int c = counts[lane];
    int max_g = (c + 7) / 8;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      max_g = max(max_g, __shfl_xor_sync(0xffffffffu, max_g, d));
    const int hot_min_g = max_g <= 6 ? 2 : 4;
    const int nbl = LG_HOT_MODE && LG_BIG_BLOCK && n_pairs >= 128 * TOPK ? (c + 103) / 104 : (c + LG_TOK - 1) / LG_TOK;
    int incl = c, bincl = nbl;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d), w = __shfl_up_sync(0xffffffffu, bincl, d);
      if (lane >= d) { incl += v; bincl += w; }
    }
    off[lane] = incl - c;
    const int nblk = __shfl_sync(0xffffffffu, bincl, 31);
    int hot = 0, hc = 0, cc = 0, hw = 0, cw = 0;
    const int base = nbl <= 1 ? c : nbl == 2 ? c >> 1 : nbl == 3 ? c / 3 : c >> 2, rem = c - base * nbl;
    for (int j = 0; j < nbl; ++j) {
      const int n = base + (j < rem ? 1 : 0), first = j * base + min(j, rem);
      const int bi = bincl - nbl + j, g = (n + 7) / 8;
      s_e[bi] = lane;
      s_pos0[bi] = incl - c + first;
      s_ntok[bi] = n;
      s_cost[bi] = lg_cost(n) + (LG_HOT_MODE && n_pairs >= 128 * TOPK && g >= hot_min_g ? 1024 : 0);
      if (g >= hot_min_g) { ++hot; hc += LG_COST_BASE + g; hw += LG_HOT_UNIT_COST(g); }
      else { cc += lg_cost(n); cw += 460 + 100 * lg_bucket(g); }
    }
    if (lane < 4 && nblk + lane < LG_MAXBLK + 4) s_cost[nblk + lane] = -1;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      hot += __shfl_xor_sync(0xffffffffu, hot, d);
      hc += __shfl_xor_sync(0xffffffffu, hc, d);
      cc += __shfl_xor_sync(0xffffffffu, cc, d);
      hw += __shfl_xor_sync(0xffffffffu, hw, d);
      cw += __shfl_xor_sync(0xffffffffu, cw, d);
    }
    if (lane == 0) {
      s_sum[0] = nblk; s_sum[1] = hot_min_g; s_sum[2] = hot; s_sum[3] = hc; s_sum[4] = cc; s_sum[5] = hw; s_sum[6] = cw;
    }
  }
  __syncthreads();
  const int nblk = s_sum[0], hot_min_g = s_sum[1], hot = s_sum[2], hw = s_sum[5], cw = s_sum[6];
  if (warp < LGR_PW && n_pairs >= 128 * TOPK && hot_min_g == 2) {
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
      const int rows = ph == 0 ? 32 : 16;
      const int h = tid + 1;
      unsigned cb = ~0u;
      if (h <= ncta && hot && (!cw || h < ncta)) {
        const int waves = (hot * rows + h - 1) / h;
        const float ht = __fdividef(float(waves * hw), float(hot));
        const float ct = cw ? __fdividef(float(rows * cw), float(ncta - h)) : 0.f;
        cb = __float_as_uint(fmaxf(ht, ct));
      }
      const unsigned mn = __reduce_min_sync(0xffffffffu, cb);
      const unsigned bal = __ballot_sync(0xffffffffu, cb == mn);
      if (lane == 0)
        best[ph][warp] = mn == ~0u ? ~0ull
                                   : (static_cast<unsigned long long>(mn) << 32) | unsigned(warp * 32 + __ffs(bal));
    }
    asm volatile("bar.sync 1, %0;" :: "n"(LGR_PW * 32) : "memory");
    if (warp == 0 && lane < 2) {
      unsigned long long key = best[lane][0];
#pragma unroll
      for (int w = 1; w < LGR_PW; ++w) key = min(key, best[lane][w]);
      const int h = hot ? int(key & 0xffffffffull) : 0;
      int hs = r238_refit(h, n_pairs, ncta);
      if (lane == 1) hs = min(hs, r261ml_hgrid(n_pairs / TOPK, ncta));
      tab->phase_hot_ctas[lane] = hs;
      tab->phase_cold_ctas[lane] = ncta - hs;
      if (lane == 1 && kh_hdr) kh_hdr[0] = lg_kh_units(kh, true, hot, hw, cw, h, ncta, CC_CTAS * (ncta - h), cold_bw_factor);
    }
  }
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    if (p < n_pairs && pair_tok) {
      const int e = ev[k];
      int pos = -1;
      if (e >= 0 && e < NLOCAL) {
        pos = off[e] + atomicAdd(&running[e], 1);
        pair_tok[pos] = p / TOPK;
      }
      flatpos[p] = pos;
    }
  }
  {
    const int i = tid - LGR_THREADS / 2;
    if (i >= 0 && i < nblk) {
      const int cost = s_cost[i];
      int rank = 0;
      for (int j = 0; j < nblk; j += 4) {
        const int4 c4 = *reinterpret_cast<const int4*>(s_cost + j);
        rank += (c4.x > cost || (c4.x == cost && j < i)) + (c4.y > cost || (c4.y == cost && j + 1 < i))
              + (c4.z > cost || (c4.z == cost && j + 2 < i)) + (c4.w > cost || (c4.w == cost && j + 3 < i));
      }
      tab->order[rank] = i;
    }
  }
  if (tid >= LGR_THREADS - LG_MAXBLK) {
    const int i = tid - (LGR_THREADS - LG_MAXBLK);
    if (i < nblk) {
      tab->blk_e[i] = s_e[i];
      tab->blk_pos0[i] = s_pos0[i];
      tab->blk_ntok[i] = s_ntok[i];
    }
  } else if (tid == LGR_THREADS - LG_MAXBLK - 1) {
    const int hc = s_sum[3], cc = s_sum[4];
    tab->hot_min_g = hot_min_g;
    tab->n_blocks = nblk;
    tab->claim[0] = tab->claim[1] = 0;
    tab->nunits[0] = nblk * (8192 / LG_UNIT_ROWS);
    tab->nunits[1] = nblk * (4096 / LG_UNIT_ROWS);
    tab->n_pairs = n_pairs;
    tab->hot_blocks = hot;
    tab->hot_claim[0] = tab->hot_claim[1] = 0;
    int h = hc ? (ncta * hc * 100 + (hc * 100 + cc * LG_HOT_RATE) / 2)
                   / (hc * 100 + cc * LG_HOT_RATE) : 0;
    if (hc && cc) h = max(1, min(ncta - 1, h));
    const int hs = min(hot_min_g != 2 ? r238_refit(h, n_pairs, ncta) : h, r261ml_hgrid(n_pairs / TOPK, ncta));
    tab->hot_ctas = hs;
    tab->cold_ctas = ncta - hs;
    int el = 0;
    if (hot_min_g == 4 && hot && cw && h && h < ncta) {
      const float ht = __fdividef(float(((hot * 32 + h - 1) / h) * hw), float(hot));
      const float ct = __fdividef(float(32 * cw), float(ncta - h));
      el = ct * cold_bw_factor > 1.10f * ht;
    }
    tab->elastic_phase2 = el;
    if (kh_hdr && (n_pairs < 128 * TOPK || hot_min_g != 2))
      kh_hdr[0] = lg_kh_units(kh, false, hot, hw, cw, h, ncta, el ? ncta * CC_CTAS : CC_CTAS * (ncta - h),
                                  cold_bw_factor);
  }
}
#endif

template <int PH>
__device__ __forceinline__ void lg_decode(const LgTab* tab, int u, int& blk, int& rb, int& half, int& chunks) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  if (!LG_DYN) { blk = u / RB; rb = u % RB; half = 0; chunks = LG_CHUNKS; return; }
  if (!LG_SPLIT) { blk = tab->order[u / RB]; rb = u % RB; half = 0; chunks = LG_CHUNKS; return; }
  int lo = 0, hi = tab->n_blocks;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (u >= tab->unit_end[PH - 1][mid]) lo = mid + 1;
    else hi = mid;
  }
  blk = tab->order[lo];
  const int within = u - (lo ? tab->unit_end[PH - 1][lo - 1] : 0);
  const bool split = LG_SPLIT && lg_bucket((tab->blk_ntok[blk] + 7) / 8) >= LG_SPLIT_G;
  rb = within / (split ? 2 : 1);
  half = split ? within % 2 : 0;
  chunks = split ? LG_CHUNKS / 2 : LG_CHUNKS;
}

struct __align__(64) LgMapsV33 { CUtensorMap map[7]; };

inline LgMapsV33 lg_maps_v33(void* base, int nrows) {
  LgMapsV33 maps;
  const uint64_t dims[2] = {4096, static_cast<uint64_t>(nrows)};
  const uint64_t strides[1] = {8192};
  const uint32_t element_strides[2] = {1, 1};
  const int groups[7] = {1, 2, 3, 4, 6, 8, 12};
  for (int j = 0; j < 7; ++j) {
    const uint32_t box[2] = {136, static_cast<uint32_t>(groups[j] * 8)};
    const CUresult r = cuTensorMapEncodeTiled(&maps.map[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base,
      dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("v33 cuTensorMapEncodeTiled failed: " + std::to_string(int(r)));
  }
  return maps;
}

#if LG_GATHER_FP
__global__ void __launch_bounds__(256) lg_gather_fp(const uint4* __restrict__ x, const int* __restrict__ flatpos,
                                                    int n_pairs, uint4* __restrict__ gathered) {
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), p = w >> 2, lane = threadIdx.x & 31;
  if (p >= n_pairs) return;
  const int pos = flatpos[p];
  if (pos < 0) return;
  const uint4* src = x + static_cast<long long>(p / TOPK) * 512 + (w & 3) * 128 + lane;
  uint4* dst = gathered + static_cast<long long>(pos) * 512 + (w & 3) * 128 + lane;
  uint4 v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = src[k * 32];
#pragma unroll
  for (int k = 0; k < 4; ++k) dst[k * 32] = v[k];
}
#endif

struct __align__(64) LgHotMaps { CUtensorMap wg[LG_HOT_GMAX - 1]; };
inline LgHotMaps lg_hot_maps(void* base, int nrows) {
  LgHotMaps maps;
  for (int j = 0; j < LG_HOT_GMAX - 1; ++j) {
    const uint64_t dims[3] = {64, static_cast<uint64_t>(nrows), 64};
    const uint64_t strides[2] = {8192, 128};
    const uint32_t es[3] = {1, 1, 1};
    const uint32_t box[3] = {64, static_cast<uint32_t>((j + 2) * 8), 2};
    const CUresult r = cuTensorMapEncodeTiled(&maps.wg[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("v42 hot map: " + std::to_string(int(r)));
  }
  return maps;
}
#if LG_WG
__device__ __forceinline__ void lg_tma_wg(void* dst,const CUtensorMap* map,int chunk,int row,uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {%2, %3, %4}], [%5];\n" :: "r"(smem_u32(dst)), "l"(map), "r"(0), "r"(row), "r"(chunk*2), "r"(smem_u32(bar)) : "memory");
}
#endif




template <int G, int NACC, bool FASTSCALE>
__device__ __forceinline__ void lg_consume(const uint8_t* slot, int wofs, int sofs, int lane,
                                           float (&acc)[2][G][NACC][4]) {
  const int g = lane >> 2, t = lane & 3;
  uint32_t words[2][8], sc[2][4];
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const uint4* wp = reinterpret_cast<const uint4*>(slot + wofs + tile * 1024 + lane * 32);
    const uint4 wa = wp[0], wb = wp[1];
    words[tile][0] = wa.x; words[tile][1] = wa.y; words[tile][2] = wa.z; words[tile][3] = wa.w;
    words[tile][4] = wb.x; words[tile][5] = wb.y; words[tile][6] = wb.z; words[tile][7] = wb.w;
    const uint32_t scb = *reinterpret_cast<const uint32_t*>(slot + sofs + tile * 128 + lane * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t code = (scb >> (8 * j)) & 0xFFu;
      sc[tile][j] = FASTSCALE ? code * 0x100010u + 0x5B805B80u : scale_pair(static_cast<uint8_t>(code));
    }
  }
  const uint8_t* xs = slot + LG_W + g * LG_XROW + t * 64;
#pragma unroll
  for (int sp = 0; sp < 4; ++sp) {
    uint32_t a[2][2][4];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile)
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        dequant_word(words[tile][2 * sp + st], a[tile][st]);
        const uint32_t sa = sc[tile][sp < 2 ? 0 : 1], sb = sc[tile][sp < 2 ? 2 : 3];
        a[tile][st][0] = bf16x2_mul(a[tile][st][0], sa);
        a[tile][st][2] = bf16x2_mul(a[tile][st][2], sa);
        a[tile][st][1] = bf16x2_mul(a[tile][st][1], sb);
        a[tile][st][3] = bf16x2_mul(a[tile][st][3], sb);
      }
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      const uint4 v = *reinterpret_cast<const uint4*>(xs + gi * 8 * LG_XROW + sp * 16);
      mma_bf16(acc[0][gi][0], a[0][0][0], a[0][0][1], a[0][0][2], a[0][0][3], v.x, v.y);
      mma_bf16(acc[1][gi][0], a[1][0][0], a[1][0][1], a[1][0][2], a[1][0][3], v.x, v.y);
      mma_bf16(acc[0][gi][NACC - 1], a[0][1][0], a[0][1][1], a[0][1][2], a[0][1][3], v.z, v.w);
      mma_bf16(acc[1][gi][NACC - 1], a[1][1][0], a[1][1][1], a[1][1][2], a[1][1][3], v.z, v.w);
    }
  }
}

template <int PH, int G, bool FASTSCALE>
__device__ __forceinline__ void lg_unit(uint8_t* smem, uint64_t* full, uint64_t* empty, int& it, int wofs, int sofs,
                                        int lane, int warp, int e, int pos0, int ntok, int rb,
                                        const float* __restrict__ gs, const float* __restrict__ normw,
                                        __nv_bfloat16* __restrict__ outbuf, int blk, int half, int chunks,
                                        LgTab* __restrict__ tab, float* __restrict__ partial) {
  constexpr int NACC = G >= 3 ? 1 : 2;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][G][NACC][4];
#pragma unroll
  for (int tile = 0; tile < 2; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int a = 0; a < NACC; ++a) acc[tile][gi][a][0] = acc[tile][gi][a][1] = acc[tile][gi][a][2] = acc[tile][gi][a][3] = 0.f;
  for (int c = 0; c < chunks; ++c, ++it) {
    const int s = it % LG_STAGES;
    mbar_wait(&full[s], (it / LG_STAGES) & 1);
    lg_consume<G, NACC, FASTSCALE>(smem + s * LG_SLOT, wofs, sofs, lane, acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  if constexpr (NACC == 2) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[tile][gi][0][k] += acc[tile][gi][1][k];
  }
  if (LG_SPLIT && chunks < LG_CHUNKS) {}
  const float gsc = gs[e] * 9.223372036854775808e18f;
  if (PH == 1) {
    const int grp = rb * (LG_NC / 2) + (warp >> 1);
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int col = grp * 32 + (2 * (warp & 1) + tile) * 8 + g;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const float gate = acc[tile][gi][0][j] * gsc, up = acc[tile][gi][0][2 + j] * gsc;
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          }
        }
    }
  } else {
    const int grp = rb * LG_NC + warp;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = grp * 32 + tile * 16 + g, r1 = r0 + 8;
      const float n0 = normw[r0] * gsc, n1 = normw[r1] * gsc;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r0] = __float2bfloat16_rn(acc[tile][gi][0][j] * n0);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r1] = __float2bfloat16_rn(acc[tile][gi][0][2 + j] * n1);
          }
        }
    }
  }
}

#if LG_WG && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__device__ __forceinline__ void lg_wg_keep_a(uint32_t (&a)[2][4]) {
  asm volatile("" : "+r"(a[0][0]), "+r"(a[0][1]), "+r"(a[0][2]), "+r"(a[0][3]),
                    "+r"(a[1][0]), "+r"(a[1][1]), "+r"(a[1][2]), "+r"(a[1][3]) :: "memory");
}
template<int G>
__device__ __forceinline__ void lg_wg_keep_c(float (&acc)[2][G][4]) {
#pragma unroll
  for (int tile = 0; tile < 2; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(acc[tile][gi][j]) :: "memory");
}
__device__ __forceinline__ uint64_t lg_wg_desc(const void* p) {
  return uint64_t(smem_u32(p) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
template<bool FAST, int DEC>
__device__ __forceinline__ void lg_wg_unpack_r89(const uint32_t (&words)[2][8], const uint32_t (&sc)[2][4], int step,
                                                 uint32_t (&a)[2][4]) {
  r89_dequant2<DEC>(words[0][step], words[1][step], a[0], a[1]);
#pragma unroll
  for(int tile=0;tile<2;++tile) {
#if LG_PRMT
    if constexpr (FAST) {
      const uint32_t k = step % 4;
      uint32_t c;
      asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(sc[tile][step/4]), "r"(sc[tile][2+step/4]),
          "r"(k | (8u + k) << 4 | (4u + k) << 8 | (12u + k) << 12));
      const uint32_t pair = c * 0x10u + 0x5B805B80u;
      a[tile][0]=bf16x2_mul_lo(a[tile][0],pair);a[tile][2]=bf16x2_mul_lo(a[tile][2],pair);
      a[tile][1]=bf16x2_mul_hi(a[tile][1],pair);a[tile][3]=bf16x2_mul_hi(a[tile][3],pair);
      continue;
    }
#endif
    const uint32_t tc=(sc[tile][step/4]>>(8*(step%4)))&255u;
    const uint32_t bc=(sc[tile][2+step/4]>>(8*(step%4)))&255u;
    const uint32_t sa=FAST?tc*0x100010u+0x5B805B80u:scale_pair(uint8_t(tc));
    const uint32_t sb=FAST?bc*0x100010u+0x5B805B80u:scale_pair(uint8_t(bc));
    a[tile][0]=bf16x2_mul(a[tile][0],sa);a[tile][2]=bf16x2_mul(a[tile][2],sa);
    a[tile][1]=bf16x2_mul(a[tile][1],sb);a[tile][3]=bf16x2_mul(a[tile][3],sb);
  }
}
template<int G, int D = LG_WG_DEPTH>
__device__ __forceinline__ void lg_wg_batch(float (&acc)[2][G][4], uint32_t (&a)[2][4], uint64_t b) {
  static_assert(G < 0, "r253 HB2BIG: retired; every G takes lg_wg_batch2's two-step batches (depth 4)");
}
#define R253_F4(t, g) "+f"(acc[t][g][0]), "+f"(acc[t][g][1]), "+f"(acc[t][g][2]), "+f"(acc[t][g][3])
#define R253_R8(v) "+r"(v[0][0]), "+r"(v[0][1]), "+r"(v[0][2]), "+r"(v[0][3]), "+r"(v[1][0]), "+r"(v[1][1]), "+r"(v[1][2]), "+r"(v[1][3])
template<int G, int D = LG_WG_DEPTH>
__device__ __forceinline__ void lg_wg_batch2(float (&acc)[2][G][4],
                                             uint32_t (&a0)[2][4], uint32_t (&a1)[2][4],
                                             uint64_t b0, uint64_t b1) {
  static_assert(G >= 2 && G <= 13, "r127: batch2 (r253 HB2BIG: G 9-13 too)");
  static_assert(D == 4, "r127: two-step batches need 4 A buffers with wait-1");
  if constexpr (G == 2) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, %32, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %32, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%24,%25,%26,%27}, %33, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%28,%29,%30,%31}, %33, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %34;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 3) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%24,%25,%26,%27}, %40, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%28,%29,%30,%31}, %40, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%32,%33,%34,%35}, %41, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%36,%37,%38,%39}, %41, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %42;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 4) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%32,%33,%34,%35}, %48, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %48, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%40,%41,%42,%43}, %49, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %49, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %50;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 5) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%40,%41,%42,%43}, %56, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%44,%45,%46,%47}, %56, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%48,%49,%50,%51}, %57, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%52,%53,%54,%55}, %57, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %58;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 6) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%48,%49,%50,%51}, %64, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%52,%53,%54,%55}, %64, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%56,%57,%58,%59}, %65, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%60,%61,%62,%63}, %65, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %66;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 7) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%56,%57,%58,%59}, %72, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%60,%61,%62,%63}, %72, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%64,%65,%66,%67}, %73, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%68,%69,%70,%71}, %73, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %74;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 8) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %80, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%68,%69,%70,%71}, %80, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%72,%73,%74,%75}, %81, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%76,%77,%78,%79}, %81, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %82;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");

  else if constexpr (G == 9) asm volatile("wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%72,%73,%74,%75}, %88, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, {%76,%77,%78,%79}, %88, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%80,%81,%82,%83}, %89, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, {%84,%85,%86,%87}, %89, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"
    : R253_F4(0,0),R253_F4(0,1),R253_F4(0,2),R253_F4(0,3),R253_F4(0,4),R253_F4(0,5),R253_F4(0,6),R253_F4(0,7),R253_F4(0,8),R253_F4(1,0),R253_F4(1,1),R253_F4(1,2),R253_F4(1,3),R253_F4(1,4),R253_F4(1,5),R253_F4(1,6),R253_F4(1,7),R253_F4(1,8),R253_R8(a0),R253_R8(a1) : "l"(b0), "l"(b1) : "memory");
  else if constexpr (G == 10) asm volatile("wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%80,%81,%82,%83}, %96, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%84,%85,%86,%87}, %96, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%88,%89,%90,%91}, %97, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%92,%93,%94,%95}, %97, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"
    : R253_F4(0,0),R253_F4(0,1),R253_F4(0,2),R253_F4(0,3),R253_F4(0,4),R253_F4(0,5),R253_F4(0,6),R253_F4(0,7),R253_F4(0,8),R253_F4(0,9),R253_F4(1,0),R253_F4(1,1),R253_F4(1,2),R253_F4(1,3),R253_F4(1,4),R253_F4(1,5),R253_F4(1,6),R253_F4(1,7),R253_F4(1,8),R253_F4(1,9),R253_R8(a0),R253_R8(a1) : "l"(b0), "l"(b1) : "memory");
  else if constexpr (G == 11) asm volatile("wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%88,%89,%90,%91}, %104, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, {%92,%93,%94,%95}, %104, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%96,%97,%98,%99}, %105, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, {%100,%101,%102,%103}, %105, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"
    : R253_F4(0,0),R253_F4(0,1),R253_F4(0,2),R253_F4(0,3),R253_F4(0,4),R253_F4(0,5),R253_F4(0,6),R253_F4(0,7),R253_F4(0,8),R253_F4(0,9),R253_F4(0,10),R253_F4(1,0),R253_F4(1,1),R253_F4(1,2),R253_F4(1,3),R253_F4(1,4),R253_F4(1,5),R253_F4(1,6),R253_F4(1,7),R253_F4(1,8),R253_F4(1,9),R253_F4(1,10),R253_R8(a0),R253_R8(a1) : "l"(b0), "l"(b1) : "memory");
  else if constexpr (G == 12) asm volatile("wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%96,%97,%98,%99}, %112, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, {%100,%101,%102,%103}, %112, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%104,%105,%106,%107}, %113, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, {%108,%109,%110,%111}, %113, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"
    : R253_F4(0,0),R253_F4(0,1),R253_F4(0,2),R253_F4(0,3),R253_F4(0,4),R253_F4(0,5),R253_F4(0,6),R253_F4(0,7),R253_F4(0,8),R253_F4(0,9),R253_F4(0,10),R253_F4(0,11),R253_F4(1,0),R253_F4(1,1),R253_F4(1,2),R253_F4(1,3),R253_F4(1,4),R253_F4(1,5),R253_F4(1,6),R253_F4(1,7),R253_F4(1,8),R253_F4(1,9),R253_F4(1,10),R253_F4(1,11),R253_R8(a0),R253_R8(a1) : "l"(b0), "l"(b1) : "memory");
  else if constexpr (G == 13) asm volatile("wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, {%104,%105,%106,%107}, %120, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, {%108,%109,%110,%111}, %120, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, {%112,%113,%114,%115}, %121, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, {%116,%117,%118,%119}, %121, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"
    : R253_F4(0,0),R253_F4(0,1),R253_F4(0,2),R253_F4(0,3),R253_F4(0,4),R253_F4(0,5),R253_F4(0,6),R253_F4(0,7),R253_F4(0,8),R253_F4(0,9),R253_F4(0,10),R253_F4(0,11),R253_F4(0,12),R253_F4(1,0),R253_F4(1,1),R253_F4(1,2),R253_F4(1,3),R253_F4(1,4),R253_F4(1,5),R253_F4(1,6),R253_F4(1,7),R253_F4(1,8),R253_F4(1,9),R253_F4(1,10),R253_F4(1,11),R253_F4(1,12),R253_R8(a0),R253_R8(a1) : "l"(b0), "l"(b1) : "memory");
}
#undef R253_F4
#undef R253_R8

template<int PH, int G, bool FAST>
__device__ __forceinline__ void lg_unit_wg(uint8_t* smem, uint64_t* full, uint64_t* empty, int& it,
    int lane, int warp, int e, int pos0, int ntok, int rb,
    const float* __restrict__ gs, const float* __restrict__ normw, __nv_bfloat16* __restrict__ outbuf,
    int chunks, int* ready = nullptr, int unit_seq = 0) {
  constexpr int D = (LG_DEPTH_SMALL > 0 && G <= LG_DEPTH_SMALL_G) ? LG_DEPTH_SMALL : ((G >= 2 && G <= 13) ? 4 : LG_WG_DEPTH);
  static_assert(D == 2 || D == 4 || D == 8, "WGMMA depth");
  const int wofs = (warp >> 2) * 8192 + (warp & 3) * 1024;
  const int sofs = LG_UNIT_ROWS * 64 + (warp >> 2) * 1024 + (warp & 3) * 128;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][G][4] = {};
#if !LG_NODRAIN
  uint32_t a[D][2][4] = {};
#endif
  lg_wg_keep_c<G>(acc);
#if LG_NODRAIN
#else
  for (int c = 0; c < chunks; c += LG_WG_CHUNK_BATCH) {
    constexpr int CB = LG_WG_CHUNK_BATCH;
#endif
#pragma unroll
    for (int cj = 0; cj < CB; ++cj, ++it) {
      const int s = it % LG_STAGES;
      mbar_wait(&full[s], (it / LG_STAGES) & 1);
      const uint8_t* slot = smem + s * LG_HOT_SLOT;
      uint32_t words[2][8],sc[2][4];
#pragma unroll
      for(int tile=0;tile<2;++tile) {
        const uint4* wp=reinterpret_cast<const uint4*>(slot+wofs+tile*4096+lane*32);
        const uint4 w0=wp[0],w1=wp[1];
        words[tile][0]=w0.x;words[tile][1]=w0.y;words[tile][2]=w0.z;words[tile][3]=w0.w;
        words[tile][4]=w1.x;words[tile][5]=w1.y;words[tile][6]=w1.z;words[tile][7]=w1.w;
        const uint4 sf=*reinterpret_cast<const uint4*>(slot+sofs+tile*512+(lane>>2)*16);
        sc[tile][0]=sf.x;sc[tile][1]=sf.y;sc[tile][2]=sf.z;sc[tile][3]=sf.w;
      }
#if LG_DESC_INC
      const uint32_t dlo = uint32_t(lg_wg_desc(slot + LG_W));
#if LG_DESC64
      const uint64_t dbase = lg_wg_desc(slot + LG_W);
#endif
#endif
      if constexpr (D == 4) {
#if LG_NODRAIN
#error "r127 batch2 needs the CB drain (NODRAIN untested with wait-1 pairs)"
#endif
#pragma unroll
        for (int step = 0; step < 8; step += 2) {
#if R89_HOT
          lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step, a[step % D]);
          lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step + 1, a[(step + 1) % D]);
#endif
#if LG_DESC_INC
#if LG_DESC64
          const uint64_t b0 = dbase + uint64_t((step / 4) * 64 * G + (step % 4) * 2);
          const uint64_t b1 = dbase + uint64_t(((step + 1) / 4) * 64 * G + ((step + 1) % 4) * 2);
#endif
#endif
          lg_wg_batch2<G, D>(acc, a[step % D], a[(step + 1) % D], b0, b1);
          lg_wg_keep_a(a[step % D]);
          lg_wg_keep_a(a[(step + 1) % D]);
        }
      } else {
#pragma unroll
      for (int step = 0; step < 8; ++step) {
#if R89_HOT
        lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step, a[step % D]);
#endif
#if LG_DESC_INC
#if LG_DESC64
        const uint64_t b = dbase + uint64_t((step / 4) * 64 * G + (step % 4) * 2);
#endif
#endif
        lg_wg_batch<G, D>(acc, a[step % D], b);
        lg_wg_keep_a(a[(step + 1) % D]);
      }
      }
#if !LG_NODRAIN
      if (cj) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[(it - 1) % LG_STAGES]);
      }
#endif
    }
#if !LG_NODRAIN
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < D; ++j) lg_wg_keep_a(a[j]);
    lg_wg_keep_c<G>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[(it - 1) % LG_STAGES]);
#endif
  }
  const float gsc = gs[e] * 9.223372036854775808e18f;
  if (PH == 1) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int col = rb * (LG_UNIT_ROWS / 2) + ((warp >> 2) * 8 + (warp & 3) + tile * 4) * 8 + g;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          {
            const float h = acc[tile][gi][j] * (0.5f * gsc), up = acc[tile][gi][2 + j] * gsc;
            __nv_bfloat16 r239_v = __float2bfloat16_rn(fmaf(h, r_tanh_apx(h), h) * up);
            unsigned short r239_vb = *reinterpret_cast<unsigned short*>(&r239_v);
            asm volatile("" : "+h"(r239_vb));
            if (i < ntok) reinterpret_cast<unsigned short*>(outbuf)[static_cast<long long>(pos0 + i) * 4096 + col] = r239_vb;
          }
        }
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = rb * LG_UNIT_ROWS + ((warp >> 2) * 8 + (warp & 3) + tile * 4) * 16 + g, r1 = r0 + 8;
      const float n0 = normw[r0] * gsc, n1 = normw[r1] * gsc;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          {
            __nv_bfloat16 r239_v0 = __float2bfloat16_rn(acc[tile][gi][j] * n0), r239_v1 = __float2bfloat16_rn(acc[tile][gi][2 + j] * n1);
            unsigned short r239_b0 = *reinterpret_cast<unsigned short*>(&r239_v0), r239_b1 = *reinterpret_cast<unsigned short*>(&r239_v1);
            asm volatile("" : "+h"(r239_b0), "+h"(r239_b1));
            if (i < ntok) {
              reinterpret_cast<unsigned short*>(outbuf)[static_cast<long long>(pos0 + i) * 4096 + r0] = r239_b0;
              reinterpret_cast<unsigned short*>(outbuf)[static_cast<long long>(pos0 + i) * 4096 + r1] = r239_b1;
            }
          }
        }
    }
  }
#if LG_H2_RELEASE
  if constexpr (PH == 1) {
    __syncwarp();
    if (lane == 0) lg_publish_head(reinterpret_cast<volatile int*>(ready) + warp, unit_seq);
  }
#endif
}

#endif


#ifndef CC_WARPS
#define CC_WARPS 4
#endif
#ifndef CC_CTAS
#define CC_CTAS 4
#endif
#ifndef CC_STAGES
#define CC_STAGES 4
#endif
#ifndef CC_MIN_CTAS
#define CC_MIN_CTAS 4
#endif
#ifndef CC_INTERLEAVED
#define CC_INTERLEAVED 0
#endif
#ifndef CC_ONE_BARRIER
#define CC_ONE_BARRIER 1
#endif
#ifndef CC_ROW_TILE
#define CC_ROW_TILE 256
#endif
#ifndef CC_DIRECT
#define CC_DIRECT 0
#endif
#ifndef CC_TMA
#define CC_TMA 0
#endif
#ifndef CC_K_TILE
#define CC_K_TILE 64
#endif
#ifndef CC_WRING
#define CC_WRING 0
#endif
constexpr int CC_ROWS = CC_ROW_TILE, CC_K = CC_K_TILE, CC_W = CC_ROWS * CC_K * 9 / 16;
constexpr int CC_CHUNKS = 4096 / CC_K;
constexpr int CC_XROW = CC_K * 2 + 16, CC_GMAX = 3;
constexpr int CC_SLOT = CC_W + CC_GMAX * 8 * CC_XROW;
constexpr int CC_ASLOT = CC_GMAX * 8 * CC_XROW;
constexpr int CC_BAR_OFF = CC_WRING ? CC_WRING * CC_W + CC_STAGES * CC_ASLOT : CC_STAGES * CC_SLOT;
constexpr int CC_UNIT_OFF = CC_BAR_OFF + (CC_WRING ? CC_WRING + CC_STAGES : CC_STAGES) * 8;
constexpr int CC_SMEM = CC_UNIT_OFF + 16;
constexpr int CC_THREADS = CC_WARPS * 32, CC_TILES = CC_ROWS / 16 / CC_WARPS;
static_assert(LG_KH_SLOT4 == CC_TILES * CC_GMAX * CC_THREADS && CC_CHUNKS % 2 == 0, "r179: K-half slots");





template<int G>
__device__ __forceinline__ void cc_activations(uint8_t* dst, const uint8_t* act,
                                             int c, int ntok, const uint32_t* offsets) {
#pragma unroll
  for (int j = 0; j < (G * 8 * CC_K / 8 + CC_THREADS - 1) / CC_THREADS; ++j) {
    const int q = threadIdx.x + j * CC_THREADS;
    const int row = q / (CC_K / 8), seg = q % (CC_K / 8);
    if (q < G * CC_K && row < ntok)
      cp_async16(dst + CC_W + row * CC_XROW + seg * 16,
                 act + offsets[j] + c * CC_K * 2 + seg * 16);
  }
}



constexpr int CC6_DESC = (CC_UNIT_OFF + 16 + 15) / 16 * 16;
constexpr int CC6_ST = CC6_DESC + 32 * 4;
constexpr int CC6_SMEM = CC6_ST + 16 * 8;
static_assert(CC_STAGES == 3 && CC_TMA && CC_INTERLEAVED && !CC_DIRECT && CC_K == 128 && CC_GMAX == 3 &&
              CC_THREADS == 128 && CC_REFILL_FIRST && (R89_CHORD || R89_CHORD_PR),
              "r199: v6 is written for the K23b chord configuration");







__device__ __forceinline__ uint4 lds128m(uint32_t a) {
  uint4 v;
  asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64m(uint32_t a) {
  uint2 v;
  asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t lds32m(uint32_t a) {
  uint32_t v;
  asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}


template<int G, int NACC, bool FAST, int DEC, bool PR>
__device__ __forceinline__ void cc16_consume_lds(uint32_t sb, uint32_t wofs, uint32_t sofs, uint32_t xofs,
                                             float (&acc)[CC_TILES][G][NACC][4]) {
  static_assert(CC_INTERLEAVED && CC_TILES == 2, "r89: the chord pairs tiles 2w and 2w + 1 of the interleaved packing");
  static_assert(!PR || (FAST && CC_K == 128), "r89: the PRMT scale pairs take FAST codes and 128-K chunks");
  uint32_t words[CC_TILES][CC_K / 16], scales[CC_TILES][CC_K / 32];
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
#pragma unroll
    for (int j = 0; j < CC_K / 64; ++j) {
      const uint4 w = lds128m(sb + wofs + tile * (8 * CC_K) + j * 512);
      words[tile][j * 4] = w.x; words[tile][j * 4 + 1] = w.y;
      words[tile][j * 4 + 2] = w.z; words[tile][j * 4 + 3] = w.w;
    }
    static_assert(CC_K == 128, "r216 LDSA: 32-bit scale words");
    const uint32_t packed = lds32m(sb + sofs + tile * CC_K);
    if constexpr (PR) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t c;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(packed), "r"(0u), "r"(R74_PRMT_SEL(h)));
        scales[tile][h] = c * 0x10u + 0x5B805B80u;
      }
    } else {
#pragma unroll
      for (int j = 0; j < CC_K / 32; ++j) {
        const uint32_t code = (packed >> (8 * j)) & 255u;
        scales[tile][j] = FAST ? code * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(code));
      }
    }
  }
#pragma unroll
  for (int step = 0; step < CC_K / 16; ++step) {
    uint32_t b[G][2];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      const uint2 v = lds64m(sb + xofs + gi * 8 * CC_XROW + step * 8);
      b[gi][0] = v.x; b[gi][1] = v.y;
    }
    uint32_t ap[CC_TILES][4];
    r89_dequant2<DEC>(words[0][step], words[1][step], ap[0], ap[1]);
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile) {
      uint32_t (&a)[4] = ap[tile];
      if constexpr (PR) {
        const uint32_t p = scales[tile][step / 4];
        a[0] = bf16x2_mul_lo(a[0], p); a[2] = bf16x2_mul_lo(a[2], p);
        a[1] = bf16x2_mul_hi(a[1], p); a[3] = bf16x2_mul_hi(a[3], p);
      } else {
        a[0] = bf16x2_mul(a[0], scales[tile][step / 4]); a[2] = bf16x2_mul(a[2], scales[tile][step / 4]);
        a[1] = bf16x2_mul(a[1], scales[tile][CC_K / 64 + step / 4]); a[3] = bf16x2_mul(a[3], scales[tile][CC_K / 64 + step / 4]);
      }
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        mma_bf16(acc[tile][gi][step % NACC], a[0], a[1], a[2], a[3], b[gi][0], b[gi][1]);
    }
  }
}

__device__ __forceinline__ uint32_t r239_elect() {
  uint32_t p;
  asm volatile("{\n .reg .pred e;\n elect.sync _|e, 0xffffffff;\n selp.u32 %0, 1, 0, e;\n}\n" : "=r"(p));
  return p;
}
__device__ __forceinline__ void r239_cp16p(void* smem_dst, const void* gmem_src, uint32_t valid) {
  asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16;\n}\n"
               ::"r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(valid) : "memory");
}
template<int G>
__device__ __forceinline__ void cc39_act(uint8_t* dst, const uint8_t* abase, int c, int dofs, const uint32_t* offsets,
                                         unsigned okm) {
  const uint8_t* src = abase + c * (CC_K * 2);
#pragma unroll
  for (int j = 0; j < (G * 8 * CC_K / 8 + CC_THREADS - 1) / CC_THREADS; ++j)
    r239_cp16p(dst + dofs + j * (CC_THREADS / (CC_K / 8)) * CC_XROW, src + offsets[j], (okm >> j) & 1u);
}

__device__ __forceinline__ void r261ml_wait_u32(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  }
}

template<int PH, int G, bool FAST, bool KH, bool B1, bool CA, int ST, bool SP>
__device__ __forceinline__ void lg6_unit(uint8_t* smem, const uint8_t* wsrc,
    const __nv_bfloat16* act, const int* pair_tok, int pos0, int ntok, int rb, int e,
    const float* gs, const float* normw, __nv_bfloat16* out, bool first, int* ready,
    float4* kpart, int half, int* ticket,
    int c0, bool streamed, int& tmp, LgTab* tab, int hi, int kh, int hot_blocks, const uint8_t* w,
    const __nv_bfloat16* act0, uint64_t wpol) {
  constexpr int NACC = G >= 3 ? 1 : 2;
  constexpr int NCH = KH ? CC_CHUNKS / 2 : CC_CHUNKS;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wu = __shfl_sync(0xffffffffu, int(threadIdx.x >> 5), 0);
  static_assert(CC_TILES * 16 == 32, "r261ml EH: one normw row per lane");
  const float r261ml_gs = gs[e];
  float r261ml_nw = 0.f;
  if constexpr (PH == 2) r261ml_nw = normw[rb * CC_ROWS + warp * (CC_TILES * 16) + lane];
  const int hk = hi + kh;
  float acc[CC_TILES][G][NACC][4] = {};
  static_assert(!(CA && PH == 1), "r261ml: chord<1> reads the gathered rows; CA's token prefetch needs act = x");
  uint32_t rows[(G * CC_K + CC_THREADS - 1) / CC_THREADS];
#pragma unroll
  for (int j = 0; j < (G * CC_K + CC_THREADS - 1) / CC_THREADS; ++j) {
    const int row = (threadIdx.x + j * CC_THREADS) / (CC_K / 8);
    rows[j] = row < ntok ? uint32_t(pos0 + row) * 8192u : 0;
  }
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + CC_STAGES * CC_SLOT);
  const int s0 = c0 % CC_STAGES, s1 = (c0 + 1) % CC_STAGES;
  if (!streamed) {
    if (wu == 0) {
      if (r239_elect()) {
          mbar_expect_tx(full + s0, CC_W);
          bulk_g2s(smem + s0 * CC_SLOT, wsrc, CC_W, full + s0, wpol);
          if constexpr (PH == 2) {
            mbar_expect_tx(full + s1, CC_W);
            bulk_g2s(smem + s1 * CC_SLOT, wsrc + CC_W, CC_W, full + s1, wpol);
          }
      }
    }
    if constexpr (PH == 2) {
      int completed;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(completed) : "l"(ready) : "memory");
      } while (completed < 8192 / CC_ROWS);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    cc_activations<G>(smem + s0 * CC_SLOT, reinterpret_cast<const uint8_t*>(act), 0, ntok, rows);
    cp_async_arrive_noinc(full + s0);
    if constexpr (PH == 1) {
      if (wu == 0) {
        if (r239_elect()) {
            mbar_expect_tx(full + s1, CC_W);
            bulk_g2s(smem + s1 * CC_SLOT, wsrc + CC_W, CC_W, full + s1, wpol);
        }
      }
    }
    cc_activations<G>(smem + s1 * CC_SLOT, reinterpret_cast<const uint8_t*>(act), 1, ntok, rows);
    cp_async_arrive_noinc(full + s1);
  }
  const uint8_t* wb = wsrc - c0 * CC_W;
  const uint8_t* ab = reinterpret_cast<const uint8_t*>(act) - c0 * (CC_K * 2);
  const int cend = c0 + NCH;
  constexpr int NB = CA ? (ST == 1 ? 8 : 7) : 0;
  if constexpr (B1 && !CA && ST == 0) {
    constexpr int DM = 23;
    int c = c0;
    int s = c % CC_STAGES;
    uint32_t par = uint32_t(c / CC_STAGES) & 1u;
    int ns = s == 0 ? CC_STAGES - 1 : s - 1;
    const int aq = threadIdx.x, arow = aq / (CC_K / 8), aseg = aq % (CC_K / 8);
    const uint8_t* abase = ab + aseg * 16;
    const int adofs = CC_W + arow * CC_XROW + aseg * 16;
    unsigned aok = 0;
#pragma unroll
    for (int j = 0; j < (G * 8 * CC_K / 8 + CC_THREADS - 1) / CC_THREADS; ++j) {
      const int q = threadIdx.x + j * CC_THREADS, row = q / (CC_K / 8);
      if (q < G * CC_K && row < ntok) aok |= 1u << j;
    }
    (void)abase; (void)adofs; (void)aok;
    const uint32_t lsb = smem_u32(smem);
    const uint32_t lwofs = (warp * CC_TILES) * (8 * CC_K) + lane * 16;
    const uint32_t lsofs = CC_ROWS * (CC_K / 2) + (warp * CC_TILES) * CC_K + lane * (CC_K / 32);
    const uint32_t lxofs = CC_W + (lane >> 2) * CC_XROW + (lane & 3) * (CC_K / 2);
    (void)lsb; (void)lwofs; (void)lsofs; (void)lxofs;
    const int cmain = PH == 2 ? cend - (CC_STAGES - 1) : cend;
#pragma unroll 1
    for (; c < cmain; ++c) {
      const int rs = (DM & 2) ? s : c % CC_STAGES;
      const uint32_t rpar = (DM & 2) ? par : uint32_t(c / CC_STAGES) & 1u;
      const int rns = (DM & 2) ? ns : (c + CC_STAGES - 1) % CC_STAGES;
      const uint32_t r261ml_fw = smem_u32(full + rs);
      __syncthreads();
      const int next = c + CC_STAGES - 1;
      if (PH == 2 || next < cend) {
        uint8_t* dst = smem + rns * CC_SLOT;
        if (wu == 0) {
          if (r239_elect()) {
              mbar_expect_tx(full + rns, CC_W);
              bulk_g2s(dst, wb + next * CC_W, CC_W, full + rns, wpol);
          }
        }
        {
          if constexpr ((DM & 32) != 0) {}
          else if constexpr ((DM & 4) != 0) cc39_act<G>(dst, abase, next, adofs, rows, aok);
          cp_async_arrive_noinc(full + rns);
        }
      }
      r261ml_wait_u32(r261ml_fw, rpar);
      if constexpr ((DM & 16) != 0) {
        cc16_consume_lds<G, NACC, FAST, R89_CHORD, R89_CHORD_PR != 0 && FAST>(lsb + rs * CC_SLOT, lwofs, lsofs, lxofs, acc);
      }
      if constexpr ((DM & 2) != 0) {
        ns = s;
        if (++s == CC_STAGES) { s = 0; par ^= 1u; }
      }
    }
    if constexpr (PH == 2) {
#pragma unroll 1
      for (; c < cend; ++c) {
        const int rs = (DM & 2) ? s : c % CC_STAGES;
        const uint32_t rpar = (DM & 2) ? par : uint32_t(c / CC_STAGES) & 1u;
        const uint32_t r261ml_fw = smem_u32(full + rs);
        __syncthreads();
        r261ml_wait_u32(r261ml_fw, rpar);
        if constexpr ((DM & 16) != 0) {
          cc16_consume_lds<G, NACC, FAST, R89_CHORD, R89_CHORD_PR != 0 && FAST>(lsb + rs * CC_SLOT, lwofs, lsofs, lxofs, acc);
        }
        if constexpr ((DM & 2) != 0) {
          if (++s == CC_STAGES) { s = 0; par ^= 1u; }
        }
      }
    }
  }
  if constexpr (NACC == 2) {
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[tile][gi][0][j] += acc[tile][gi][1][j];
  }
  if constexpr (KH) {
    static_assert(PH == 2, "r179: K-halves split phase 2 only");
    int r261ml_t = 0;
    if (threadIdx.x == 0) { const int t = atomicAdd(ticket, 1); r261ml_t = t; }
    float4* mine = kpart + half * LG_KH_SLOT4 + threadIdx.x;
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        mine[(tile * G + gi) * CC_THREADS] = make_float4(acc[tile][gi][0][0], acc[tile][gi][0][1], acc[tile][gi][0][2],
                                                          acc[tile][gi][0][3]);
    __syncthreads();
    volatile int* arrived = reinterpret_cast<volatile int*>(smem + CC_UNIT_OFF) + 1;
    if (threadIdx.x == 0) {
      if (r261ml_t == 0) {
        asm volatile("red.release.gpu.global.add.s32 [%0], 2;" :: "l"(ticket) : "memory");
      } else {
        int seen;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(ticket) : "memory");
        } while (seen < 4);
        *ticket = 0;
        __threadfence();
      }
      *arrived = r261ml_t;
    }
    __syncthreads();
    if (!*arrived) return;
    const float4* other = kpart + (half ^ 1) * LG_KH_SLOT4 + threadIdx.x;
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        float4 o;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(o.x), "=f"(o.y), "=f"(o.z), "=f"(o.w)
                     : "l"(other + (tile * G + gi) * CC_THREADS) : "memory");
        // r183 (C): IEEE adds in this --use_fast_math unit (FADD, not FADD.FTZ): equal unless a value is subnormal.
        asm("add.rn.f32 %0, %0, %1;" : "+f"(acc[tile][gi][0][0]) : "f"(o.x));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(acc[tile][gi][0][1]) : "f"(o.y));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(acc[tile][gi][0][2]) : "f"(o.z));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(acc[tile][gi][0][3]) : "f"(o.w));
      }
  }
  const float gsc = r261ml_gs * 9.223372036854775808e18f;
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const int ti = rb * (CC_ROWS / 16) + warp * CC_TILES + tile;
    const int r0 = PH == 1 ? ti * 8 + (lane >> 2) : ti * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    float n0 = 0, n1 = 0;
    if constexpr (PH == 2) {
      n0 = __shfl_sync(0xffffffffu, r261ml_nw, tile * 16 + (lane >> 2)) * gsc;
      n1 = __shfl_sync(0xffffffffu, r261ml_nw, tile * 16 + (lane >> 2) + 8) * gsc;
    }
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = gi * 8 + 2 * (lane & 3) + j;
        {
          const long long off = static_cast<long long>(pos0 + row) * 4096;
          if constexpr (PH == 1) {
            const float gate = acc[tile][gi][0][j] * gsc;
            const float up = acc[tile][gi][0][j + 2] * gsc;
            __nv_bfloat16 r239_v = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
            unsigned short r239_b = *reinterpret_cast<unsigned short*>(&r239_v);
            asm volatile("" : "+h"(r239_b));
            if (row < ntok) reinterpret_cast<unsigned short*>(out)[off + r0] = r239_b;
          } else {
            __nv_bfloat16 r239_v0 = __float2bfloat16_rn(acc[tile][gi][0][j] * n0), r239_v1 = __float2bfloat16_rn(acc[tile][gi][0][j + 2] * n1);
            unsigned short r239_b0 = *reinterpret_cast<unsigned short*>(&r239_v0), r239_b1 = *reinterpret_cast<unsigned short*>(&r239_v1);
            asm volatile("" : "+h"(r239_b0), "+h"(r239_b1));
            if (row < ntok) {
              reinterpret_cast<unsigned short*>(out)[off + r0] = r239_b0;
              reinterpret_cast<unsigned short*>(out)[off + r1] = r239_b1;
            }
          }
        }
      }
  }
  if constexpr (PH == 1) {
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(ready) : "memory");
  }
}

template<int PH, bool FAST, bool B1, bool CA, int ST, bool SP, int TAG>
__global__ void __launch_bounds__(CC_THREADS) __maxnreg__(PH == 1 ? 108 : 123)
lg6_chord(const uint8_t* __restrict__ w, const float* __restrict__ gs,
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ pair_tok,
    LgTab* __restrict__ tab, const float* __restrict__ normw,
    __nv_bfloat16* __restrict__ out, float* partial, const __grid_constant__ LgMapsV33 maps) {
  static_assert((!CA || B1) && (ST == 0 || CA) && ST >= 0 && ST <= 2 && TAG >= 0,
                "r199: the rungs are cumulative; TAG makes null twins");
  constexpr int RB = (PH == 1 ? 8192 : 4096) / CC_ROWS;
  const int hi = (tab->n_blocks - tab->hot_blocks) * RB;
  const int kh = PH == 2 && partial ? min(*reinterpret_cast<const int*>(partial), hi) : 0;
  const int cap = PH == 2 && tab->elastic_phase2 ? int(gridDim.x) :
    CC_CTAS * (LG_POOL_MODEL && tab->hot_min_g == 2 ? tab->phase_cold_ctas[PH - 1] : tab->cold_ctas);
  int r261ml_hmg = 0;
  if constexpr (PH == 2 && LG_POOL_MODEL) {
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(r261ml_hmg) : "l"(&tab->hot_min_g) : "memory");
  }
  const bool r261ml_x = PH == 2 && kh > 0 && LG_POOL_MODEL && r261ml_hmg == 2 && int(blockIdx.x) >= cap;
  if (int(blockIdx.x) >= cap && !r261ml_x) return;
  extern __shared__ __align__(128) uint8_t smem[];
  int* unit = reinterpret_cast<int*>(smem + CC_UNIT_OFF);
  int* nd = reinterpret_cast<int*>(smem + CC6_DESC);
  if constexpr (PH == 1) { if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion(); }
  const int hot_blocks = tab->hot_blocks;
  int tmp = 0;
  if constexpr (B1) {
    if (threadIdx.x == 0) {
      uint64_t* full = reinterpret_cast<uint64_t*>(smem + CC_STAGES * CC_SLOT);
#pragma unroll
      for (int s = 0; s < CC_STAGES; ++s) mbar_init(full + s, 1 + CC_THREADS);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  const uint64_t wpol = l2_evict_first();
  bool first = true, streamed = false;
  int c0 = 0;
  const int c0z = !B1 && TAG == 2 && blockIdx.x > 0x7ffffff0u ? 1 : 0;
  if constexpr (PH == 2) {
    if (r261ml_x) {
      if (threadIdx.x == 0) {
        int seen = 0;
        while (seen < hi - kh) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(tab->claim + 1) : "memory");
          __nanosleep(1024);
        }
      }
      __syncthreads();
    }
  }
  for (;;) {
    int v;
    if constexpr (CA) {} else {
      if (threadIdx.x == 0) *unit = atomicAdd(tab->claim + PH - 1, 1);
      __syncthreads();
      v = *unit;
    }
    const int q = v - (hi - kh);
    if (v >= hi + kh) break;
    const int u = PH == 2 && q >= 0 ? hi - kh + (q >> 1) : v;
    const int blk = CA ? nd[1] : tab->order[u / RB + tab->hot_blocks], rb = u % RB;
    const int e = CA ? nd[2] : tab->blk_e[blk], pos0 = CA ? nd[3] : tab->blk_pos0[blk];
    const int ntok = CA ? nd[4] : tab->blk_ntok[blk];
    const uint8_t* wsrc = w + 2LL * NLOCAL * RB * CC_CHUNKS * CC_W
      + (static_cast<long long>(e) * RB + rb) * CC_CHUNKS * CC_W;
#define LG6_UNIT(GG, KK, WS, AA, KP, HH, TK) lg6_unit<PH, GG, FAST, KK, B1, CA, ST, SP>(smem, WS, AA, pair_tok, pos0, \
    ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk], KP, HH, TK, B1 ? c0 : c0z, streamed, tmp, tab, hi, kh, \
    hot_blocks, w, act, wpol)
    if (PH == 2 && q >= 0) {
      const int h = q & 1;
      const uint8_t* ws = wsrc + h * (CC_CHUNKS / 2) * CC_W;
      const __nv_bfloat16* ah = act + h * (CC_CHUNKS / 2) * CC_K;
      float4* kp = reinterpret_cast<float4*>(reinterpret_cast<char*>(partial) + LG_KH_PART_BYTE) + (q >> 1) * 2 * LG_KH_SLOT4;
      int* tk = reinterpret_cast<int*>(partial) + LG_KH_TICKET + (q >> 1);
      if constexpr (PH == 2) {
        if (ntok <= 8) LG6_UNIT(1, true, ws, ah, kp, h, tk);
        else if (ntok <= 16) LG6_UNIT(2, true, ws, ah, kp, h, tk);
        else LG6_UNIT(3, true, ws, ah, kp, h, tk);
      }
      c0 = (c0 + CC_CHUNKS / 2) % 6;
    } else {
      if (ntok <= 8) LG6_UNIT(1, false, wsrc, act, nullptr, 0, nullptr);
      else if (ntok <= 16) LG6_UNIT(2, false, wsrc, act, nullptr, 0, nullptr);
      else LG6_UNIT(3, false, wsrc, act, nullptr, 0, nullptr);
      c0 = (c0 + CC_CHUNKS) % 6;
    }
#undef LG6_UNIT
    first = false;
    streamed = ST != 0;
    if constexpr (!CA) __syncthreads();
  }
  if constexpr (PH == 2) { if (threadIdx.x == 0) cudaGridDependencySynchronize(); }
}

template <int PH, bool FASTSCALE>
__global__ void __launch_bounds__(LG_THREADS, 1)
lg_gemm(const uint8_t* __restrict__ w, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ act,
        const int* __restrict__ pair_tok, LgTab* __restrict__ tab, const float* __restrict__ normw,
        __nv_bfloat16* __restrict__ outbuf, float* __restrict__ partial) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LG_STAGES * LG_SLOT);
  uint64_t* empty = full + LG_STAGES;
  int* uq = reinterpret_cast<int*>(empty + LG_STAGES);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + LG_QD);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lo = LG_DYN ? 0 : tab->range[PH - 1][blockIdx.x];
  const int hi = LG_DYN ? tab->nunits[PH - 1] : tab->range[PH - 1][blockIdx.x + 1];
  if (tid == 0) {
    if (LG_DYN) *qhead = 0;
    for (int s = 0; s < LG_STAGES; ++s) {
      mbar_init(&full[s], 1 + 32);
      mbar_init(&empty[s], LG_NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp == LG_NC) {
    const int seg = lane & 15, half = lane >> 4;
    int it = 0;
    int head = 0, next = lo;
#if LG_DYN
    if (lane == 0) {
      next = atomicAdd(tab->claim + PH - 1, 1);
      uq[head % LG_QD] = next < hi ? next : -1;
      lg_publish_head(qhead, ++head);
    }
#endif
    for (int serial = lo; ; ++serial) {
      const int u = LG_DYN ? __shfl_sync(0xffffffffu, next, 0) : serial;
      if (u >= hi) break;
      int blk, rb, kh, chunks;
      lg_decode<PH>(tab, u, blk, rb, kh, chunks);
      const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
      uint32_t roff[LG_TOK / 2];
#pragma unroll
      for (int j = 0; j < LG_TOK / 2; ++j) {
        const int row = half + 2 * j;
        roff[j] = row < ntok ? static_cast<uint32_t>(PH == 1 ? pair_tok[pos0 + row] : pos0 + row) * 8192u : 0u;
      }
      const bool natural = false;
      const uint8_t* bank = w + (natural ? static_cast<long long>(NLOCAL) * RB * LG_CHUNKS * LG_W : 0);
      const uint8_t* wsrc = bank + (static_cast<long long>(e) * RB + rb) * LG_CHUNKS * LG_W;
      for (int c = 0; c < chunks; ++c, ++it) {
        const int s = it % LG_STAGES;
        mbar_wait(&empty[s], ((it / LG_STAGES) & 1) ^ 1);
        uint8_t* slot = smem + s * LG_SLOT;
        if (lane == 0) {
          mbar_expect_tx(&full[s], LG_W);
          bulk_g2s(slot, wsrc + static_cast<long long>(c + kh * (LG_CHUNKS / 2)) * LG_W, LG_W, &full[s]);
        }
        const uint8_t* abase = reinterpret_cast<const uint8_t*>(act) + (c + kh * (LG_CHUNKS / 2)) * 256 + seg * 16;
        uint8_t* sbase = slot + LG_W + half * LG_XROW + seg * 16;
#pragma unroll
        for (int j = 0; j < LG_TOK / 2; ++j) {
          if (2 * j >= ntok) break;
          if (half + 2 * j < ntok) cp_async16(sbase + 2 * j * LG_XROW, abase + roff[j]);
        }
        cp_async_arrive_noinc(&full[s]);
#if LG_DYN
        if (c == 0) {
          if (lane == 0) {
            next = atomicAdd(tab->claim + PH - 1, 1);
            uq[head % LG_QD] = next < hi ? next : -1;
            lg_publish_head(qhead, ++head);
          }
          __syncwarp();
        }
#endif
      }
    }
    return;
  }

  const int wofs = PH == 1 ? (warp >> 1) * 4096 + (warp & 1) * 2048 : warp * 2048;
  const int sofs = LG_UNIT_ROWS * 64 + (PH == 1 ? (warp >> 1) * 512 + (warp & 1) * 256 : warp * 256);
  int it = 0;
  int tail = 0;
  for (int serial = lo; ; ++serial) {
    int u = serial;
#if LG_DYN
    if (lane == 0) {
      while (lg_acquire_head(qhead) <= tail) {}
      u = uq[tail % LG_QD];
    }
    u = __shfl_sync(0xffffffffu, u, 0);
    ++tail;
    if (u < 0) break;
#endif
    int blk, rb, kh, chunks;
    lg_decode<PH>(tab, u, blk, rb, kh, chunks);
    const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
    const int groups = (ntok + 7) >> 3;
#define LG_UNIT(GB) do { \
    lg_unit<PH, GB, FASTSCALE>(smem, full, empty, it, wofs, sofs, lane, warp, e, pos0, ntok, rb, gs, normw, outbuf, blk, kh, chunks, tab, partial); \
  } while (0)
    if (groups <= 1) LG_UNIT(1);
    else if (groups <= 2) LG_UNIT(2);
    else if (groups <= 3) LG_UNIT(3);
    else if (groups <= 4) LG_UNIT(4);
    else if (groups <= 6) LG_UNIT(6);
    else if (groups <= 8) LG_UNIT(8);
    else LG_UNIT(12);
#undef LG_UNIT
  }
}

#if LG_WG
template <int PH, bool FASTSCALE>
__global__ void __launch_bounds__(384, 1)
lg_gemm_hot(const uint8_t* __restrict__ w, const float* __restrict__ gs,
            LgTab* __restrict__ tab, const float* __restrict__ normw,
            __nv_bfloat16* __restrict__ outbuf, const __grid_constant__ LgHotMaps maps LG_GATHER_PARAMS) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  const int cap = PH == 2 && tab->elastic_phase2 ? min(int(gridDim.x), tab->hot_blocks * RB) :
    LG_POOL_MODEL && tab->hot_min_g == 2 ? tab->phase_hot_ctas[PH - 1] : tab->hot_ctas;
  if (blockIdx.x >= cap) return;
  const int hi = tab->hot_blocks * RB;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LG_STAGES * LG_HOT_SLOT);
  uint64_t* empty = full + LG_STAGES;
  int* uq = reinterpret_cast<int*>(empty + LG_STAGES);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + LG_QD);
  volatile int* r261ml_pub = qhead + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    *qhead = 0;
    if constexpr (PH == 1) for (int k = 0; k < LG_NC; ++k) r261ml_pub[k] = 0;
    for (int s = 0; s < LG_STAGES; ++s) {
      mbar_init(&full[s], LG_INGATHER == 2 && PH == 1 ? 1 + 32 : 1);
      mbar_init(&empty[s], LG_NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr(PH == 1) { if(tid == 0) cudaTriggerProgrammaticLaunchCompletion(); }
  __syncthreads();
  if (warp >= LG_NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
    if (warp > LG_NC) {
#if LG_H2_RELEASE
      if constexpr (PH == 1) {
        if (warp == LG_NC + 1) {
          int ptail = 0;
          for (;;) {
            int u;
            if (lane == 0) {
              while (lg_acquire_head(qhead) <= ptail) {}
              u = uq[ptail % LG_QD];
            }
            u = __shfl_sync(0xffffffffu, u, 0);
            ++ptail;
            if (u < 0) break;
            const int blk = tab->order[u / RB];
            for (int w = 0; w < LG_NC; ++w)
              while (lg_acquire_head(r261ml_pub + w) < ptail) __nanosleep(64);
            if (lane == 0)
              asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(&tab->cold_done[blk]), "r"(LG_NC) : "memory");
          }
          return;
        }
      }
#endif
      return;
    }
    const uint64_t wpol = l2_evict_first();
    int it = 0, head = 0, next = 0;
    if (lane == 0) {
      next = atomicAdd(tab->hot_claim + PH - 1, 1);
      uq[head % LG_QD] = next < hi ? next : -1;
      lg_publish_head(qhead, ++head);
    }
    for (;;) {
      const int u = __shfl_sync(0xffffffffu, next, 0);
      if (u >= hi) break;
      const int blk = tab->order[u / RB], rb = u % RB;
      const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk];
#if LG_INGATHER
#else
      const int g = (tab->blk_ntok[blk] + 7) / 8;
#endif
      const uint8_t* bank = w + static_cast<long long>(NLOCAL) * RB * LG_CHUNKS * LG_W;
      const uint8_t* wsrc = bank + (static_cast<long long>(e) * RB + rb) * LG_CHUNKS * LG_W;
      const int c_end = LG_CHUNKS;
      for (int c = 0; c < c_end; ++c, ++it) {
        const int s = it % LG_STAGES;
        mbar_wait(&empty[s], ((it / LG_STAGES) & 1) ^ 1);
        uint8_t* slot = smem + s * LG_HOT_SLOT;
        if (r239_elect()) {
#if LG_INGATHER == 2
#else
          mbar_expect_tx(&full[s], LG_W + g * 8 * 256);
#endif
          bulk_g2s(slot, wsrc + static_cast<long long>(c) * LG_W, LG_W, &full[s], wpol);
        }
        if constexpr(PH == 2) {
#if LG_H2_RELEASE
          if (c == 0 && lane == 0) {
            const int* rdy = &tab->cold_done[blk];
            int done;
            do {
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(done) : "l"(rdy) : "memory");
            } while (done < (8192 / LG_UNIT_ROWS) * LG_NC);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
#endif
        }
        if (lane == 0) {
#if LG_INGATHER == 2
#else
          lg_tma_wg(slot + LG_W, &maps.wg[g - 2], c, pos0, &full[s]);
#endif
          if (c == c_end - LG_LATE_CLAIM) {
            next = atomicAdd(tab->hot_claim + PH - 1, 1);
            uq[head % LG_QD] = next < hi ? next : -1;
            lg_publish_head(qhead, ++head);
          }
        }
      }
    }
#if LG_H2_RELEASE
    if constexpr (PH == 2) { if (lane == 0) cudaGridDependencySynchronize(); }
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
  int it = 0, tail = 0;
  for (;;) {
    int u = 0;
    if (lane == 0) {
      while (lg_acquire_head(qhead) <= tail) {}
      u = uq[tail % LG_QD];
    }
    u = __shfl_sync(0xffffffffu, u, 0);
    ++tail;
    if (u < 0) break;
    const int blk = tab->order[u / RB], rb = u % RB;
    const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
#define HOT_UNIT(G) lg_unit_wg<PH, G, FASTSCALE>(smem, full, empty, it, lane, warp, e, pos0, ntok, rb, gs, normw, outbuf, LG_CHUNKS, PH == 1 ? const_cast<int*>(r261ml_pub) : &tab->cold_done[blk], tail)
    switch ((ntok + 7) / 8) {
      case 2: HOT_UNIT(2); break;
      case 3: HOT_UNIT(3); break;
      case 4: HOT_UNIT(4); break;
      case 5: HOT_UNIT(5); break;
      case 6: HOT_UNIT(6); break;
      case 7: HOT_UNIT(7); break;
      case 8: HOT_UNIT(8); break;
      case 9: HOT_UNIT(9); break;
      case 10: HOT_UNIT(10); break;
      case 11: HOT_UNIT(11); break;
      case 12: HOT_UNIT(12); break;
#if LG_BIG_BLOCK
      case 13: HOT_UNIT(13); break;
#endif
    }
#undef HOT_UNIT
    __syncwarp();
  }
}
#endif


__global__ void __launch_bounds__(256, 2) lg_finish(const int* __restrict__ flatpos, const float* __restrict__ topk_w,
                                                 const __nv_bfloat16* __restrict__ ybuf, __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[8][TOPK];
  int pos[TOPK];
  float wgt[TOPK];
  uint4 yreg[TOPK][2];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    wgt[s] = __ldcg(topk_w + tok * TOPK + s);
    if (pos[s] >= 0) {
      const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
      yreg[s][0] = yp[0];
      yreg[s][1] = yp[1];
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float ss = 0.f;
    if (pos[s] >= 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 u = yreg[s][h];
        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (lane == 0) red[warp][s] = ss;
  }
  __syncthreads();
  float accv[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += red[wi][s];
    const float scale = wgt[s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
    const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = yp[h];
      const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
        accv[h * 8 + 2 * q] += scale * f.x;
        accv[h * 8 + 2 * q + 1] += scale * f.y;
      }
    }
  }
  uint32_t packed[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 16);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  op[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

__global__ void __launch_bounds__(256) lg_finish_single(const int* __restrict__ flatpos, const float* __restrict__ topk_w,
                                                 const __nv_bfloat16* __restrict__ ybuf, __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[8][TOPK];
  int pos[TOPK];
  float wgt[TOPK];
  uint4 yreg[TOPK][2];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    wgt[s] = topk_w[tok * TOPK + s];
    if (pos[s] >= 0) {
      const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
      yreg[s][0] = yp[0];
      yreg[s][1] = yp[1];
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float ss = 0.f;
    if (pos[s] >= 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 u = yreg[s][h];
        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (lane == 0) red[warp][s] = ss;
  }
  __syncthreads();
  float accv[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += red[wi][s];
    const float scale = wgt[s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = yreg[s][h];
      const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
        accv[h * 8 + 2 * q] += scale * f.x;
        accv[h * 8 + 2 * q + 1] += scale * f.y;
      }
    }
  }
  uint32_t packed[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 16);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  op[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

// r261ml (I-ml-0038): r166 (C)'s last-reader discard carried to the large path's scratch (discard.global.L2: the
__device__ __forceinline__ void r261ml_discard(int pos, unsigned long long a) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ge.s32 q, %0, 0;\n\t@q discard.global.L2 [%1], 128;\n\t}" :: "r"(pos), "l"(a)
               : "memory");
}

template <int MINB>
__global__ void __launch_bounds__(512, MINB) lg_finish_single(const int* __restrict__ flatpos, const float* __restrict__ topk_w,
                                                 const __nv_bfloat16* __restrict__ ybuf, __nv_bfloat16* __restrict__ out,
                                                 const __nv_bfloat16* r261ml_xp, const __nv_bfloat16* r261ml_inter) {
  static_assert(TOPK * 64 == 512, "r261ml discards: one thread per (pair, 128-byte line) of a 4096-wide BF16 row");
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][TOPK];
  __shared__ __align__(16) float s_scale[TOPK];
  int pos[TOPK];
  const float wgt = tid < TOPK ? __ldcg(topk_w + tok * TOPK + tid) : 0.f;
  uint4 yreg[TOPK][1];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(max(pos[s], 0)) * 4096 + tid * 8);
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ge.s32 p, %4, 0;\n\t"
                 "@p ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n\t}"
                 : "=r"(yreg[s][0].x), "=r"(yreg[s][0].y), "=r"(yreg[s][0].z), "=r"(yreg[s][0].w)
                 : "r"(pos[s]), "l"(yp));
  }
  const int r261ml_p = r261ml_xp != nullptr ? flatpos[tok * TOPK + (tid >> 6)] : -1;
  const unsigned long long r261ml_line = static_cast<unsigned long long>(max(r261ml_p, 0)) * 8192 + (tid & 63) * 128;
  r261ml_discard(r261ml_p, reinterpret_cast<unsigned long long>(r261ml_xp) + r261ml_line);
  r261ml_discard(r261ml_p, reinterpret_cast<unsigned long long>(r261ml_inter) + r261ml_line);
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float ss = 0.f;
    if (pos[s] >= 0) {
#pragma unroll
      for (int h = 0; h < 1; ++h) {
        const uint4 u = yreg[s][h];
        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = make_float2(__uint_as_float(wv[q] << 16), __uint_as_float(wv[q] & 0xffff0000u));
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (lane == 0) red[warp][s] = ss;
  }
  __syncthreads();
  r261ml_discard(r261ml_p, reinterpret_cast<unsigned long long>(ybuf) + r261ml_line);
  if (tid < TOPK) {
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 16; ++wi) tot += red[wi][tid];
    s_scale[tid] = wgt * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
  }
  __syncthreads();
  float scale[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) scale[s] = s_scale[s];
  float accv[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
#pragma unroll
    for (int h = 0; h < 1; ++h) {
      const uint4 u = yreg[s][h];
      const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = make_float2(__uint_as_float(wv[q] << 16), __uint_as_float(wv[q] & 0xffff0000u));
        accv[h * 8 + 2 * q] += scale[s] * f.x;
        accv[h * 8 + 2 * q + 1] += scale[s] * f.y;
      }
    }
  }
  uint32_t packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 8);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

template <bool FAST>
void launch_large(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
                  const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
                  torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& out, torch::Tensor& tab,
                  torch::Tensor& pair_tok, torch::Tensor& flatpos, torch::Tensor& partial,
                  int local_start, const int* ls_ptr, bool routed, const torch::Tensor& pregathered) {
  const int M = x.size(0);
  const auto* gpu_props = at::cuda::getCurrentDeviceProperties();
  const int ncta = std::min(gpu_props->multiProcessorCount, LG_MAXCTA);
  const float cold_bw_factor = gpu_props->totalGlobalMem >= (120ull << 30) ? 0.70f : 1.0f;
  auto stream = at::cuda::getCurrentCUDAStream();
  LgTab* tp = reinterpret_cast<LgTab*>(tab.data_ptr());
  TORCH_CHECK(M <= 384, "the large path takes at most MOE_LARGE_MAX tokens");
  TORCH_CHECK(!partial.numel() || partial.numel() * 4 >= LG_KH_BUF_BYTES, "r179: K-half workspace too small");
  if (!routed)
    lg_route<<<1, LGR_THREADS, 0, stream>>>(ids.data_ptr<int>(), M * TOPK, local_start, ls_ptr, ncta, cold_bw_factor, tp,
                                     pair_tok.data_ptr<int>(), flatpos.data_ptr<int>(), 0,
                                     partial.numel() ? reinterpret_cast<int*>(partial.data_ptr()) : nullptr);
  if constexpr (LG_V33_ON && LG_V33_TMA) {
    if (M >= 128) {
      const bool have_preg = pregathered.defined() && pregathered.numel() > 0;
      auto gathered = have_preg ? pregathered : torch::empty_like(inter);
      auto* xp = reinterpret_cast<__nv_bfloat16*>(gathered.data_ptr());
      const auto maps1 = lg_maps_v33(xp, M * TOPK);
      const auto maps2 = lg_maps_v33(inter.data_ptr(), M * TOPK);
#if LG_INGATHER
#else
#define LG_GATHER_ARGS1
#define LG_GATHER_ARGS2
#if LG_GATHER_FP
      if (!have_preg) {
        lg_gather_fp<<<(M * TOPK + 1) / 2, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x.data_ptr()),
          flatpos.data_ptr<int>(), M * TOPK, reinterpret_cast<uint4*>(xp));
      }
#endif
#endif

#if LG_WG
      static_assert(LG_DYN && LG_UNIT_ROWS == 256 && !LG_SPLIT, "split worker needs v39 row units");
      const auto hm1 = lg_hot_maps(xp, M * TOPK);
      const auto hm2 = lg_hot_maps(inter.data_ptr(), M * TOPK);
#if LG_HOT_MODE == 3
#else
      auto h1 = lg_gemm_hot<1, FAST>;
      auto h2 = lg_gemm_hot<2, FAST>;
      auto c1 = lg6_chord<1, FAST, true, false, 0, false, 0>;
      auto c2 = lg6_chord<2, FAST, true, false, 0, false, 0>;
      cudaFuncSetAttribute(h1, cudaFuncAttributeMaxDynamicSharedMemorySize, LG_HOT_SMEM);
      cudaFuncSetAttribute(h2, cudaFuncAttributeMaxDynamicSharedMemorySize, LG_HOT_SMEM);
      cudaFuncSetAttribute(c1, cudaFuncAttributeMaxDynamicSharedMemorySize, CC6_SMEM);
      cudaFuncSetAttribute(c2, cudaFuncAttributeMaxDynamicSharedMemorySize, CC6_SMEM);
      auto hs = LG_HOT_MODE == 1 ? at::cuda::getStreamFromPool(false, x.get_device()) : stream;
      if (LG_HOT_MODE == 1 && hs == stream) hs = at::cuda::getStreamFromPool(false, x.get_device());
      at::cuda::CUDAEvent ready, joined;
      if (LG_HOT_MODE == 1) { ready.record(stream); ready.block(hs); }
      h1<<<ncta, 384, LG_HOT_SMEM, hs>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), tp,
        nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), hm1 LG_GATHER_ARGS1);
      cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
      cudaLaunchConfig_t hcfg{}; hcfg.gridDim=r261ml_hgrid(M, ncta); hcfg.blockDim=384; hcfg.dynamicSmemBytes=LG_HOT_SMEM; hcfg.stream=hs; hcfg.attrs=&attr; hcfg.numAttrs=1;
      auto herr=cudaLaunchKernelEx(&hcfg,h2,w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), tp,
        normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), hm2 LG_GATHER_ARGS2);
      TORCH_CHECK(herr==cudaSuccess,cudaGetErrorString(herr));
      c1<<<ncta * CC_CTAS, CC_THREADS, CC6_SMEM, stream>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(),
        xp, pair_tok.data_ptr<int>(), tp,
        nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), partial.data_ptr<float>(), maps1);
      cudaLaunchConfig_t ccfg{}; ccfg.gridDim=ncta * CC_CTAS; ccfg.blockDim=CC_THREADS; ccfg.dynamicSmemBytes=CC6_SMEM; ccfg.stream=stream; ccfg.attrs=&attr; ccfg.numAttrs=1;
      auto cerr=cudaLaunchKernelEx(&ccfg,c2,w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), pair_tok.data_ptr<int>(), tp,
        normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), partial.data_ptr<float>(), maps2);
      TORCH_CHECK(cerr==cudaSuccess,cudaGetErrorString(cerr));
      if (LG_HOT_MODE == 1) { joined.record(hs); joined.block(stream); }
#endif
#endif
      if (M <= 2 * ncta)
        lg_finish_single<2><<<M, 512, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          M == 128 ? xp : nullptr, M == 128 ? reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()) : nullptr);
      else
      lg_finish<<<M, 256, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      return;
    }
  }
  const size_t sm = LG_SMEM;
  auto k1 = lg_gemm<1, FAST>;
  auto k2 = lg_gemm<2, FAST>;
  cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  k1<<<ncta, LG_THREADS, sm, stream>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(),
                                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), pair_tok.data_ptr<int>(), tp,
                                       nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), partial.data_ptr<float>());
  k2<<<ncta, LG_THREADS, sm, stream>>>(w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(),
                                       reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), pair_tok.data_ptr<int>(), tp,
                                       normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), partial.data_ptr<float>());
  lg_finish<<<M, 256, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(),
                                   reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
                                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

}

#ifndef OKC_FAST
#define OKC_FAST 1
#endif
constexpr bool kFast = OKC_FAST != 0;

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor ecount, torch::Tensor out, torch::Tensor counter, torch::Tensor dyn, torch::Tensor norm_ss, int64_t fuse_norm, torch::Tensor ss0,
                 torch::Tensor ss1, torch::Tensor prof, torch::Tensor route_ready, torch::Tensor local_start, bool fast_scales) {
  TORCH_CHECK(fast_scales == kFast, "this build has the other scale path");
  const int M = x.size(0);
  const int* ls = local_start.data_ptr<int>();
  dispatch<kFast>(M, x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, static_cast<int>(fuse_norm), ss0, ss1, prof, ls, reinterpret_cast<const unsigned long long*>(route_ready.data_ptr()));
}

void moe_large(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
               torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
               torch::Tensor out, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos, torch::Tensor partial, torch::Tensor local_start,
               bool fast_scales, bool routed, torch::Tensor pregathered) {
  TORCH_CHECK(fast_scales == kFast, "this build has the other scale path");
  launch_large<kFast>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, out, tab, pair_tok, flatpos, partial,
                      0, local_start.data_ptr<int>(), routed, pregathered);
}

void moe_large_route(torch::Tensor ids, int64_t m, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos,
                     torch::Tensor local_start, torch::Tensor kh_buf, int64_t kh) {
  TORCH_CHECK(!kh_buf.numel() || kh_buf.numel() * kh_buf.element_size() >= LG_KH_BUF_BYTES, "r179: K-half workspace too small");
  const auto* gpu_props = at::cuda::getCurrentDeviceProperties();
  const int ncta = std::min(gpu_props->multiProcessorCount, LG_MAXCTA);
  const float cold_bw_factor = gpu_props->totalGlobalMem >= (120ull << 30) ? 0.70f : 1.0f;
  TORCH_CHECK(m <= 384, "lg_route: at most MOE_LARGE_MAX tokens");
  int r136_smem = 0;
  if (!pair_tok.numel()) {
    static int opt = -1;
    if (opt < 0) {
      cudaFuncAttributes a{};
      const int dyn = cudaFuncGetAttributes(&a, lg_route) == cudaSuccess
                          ? static_cast<int>(gpu_props->sharedMemPerBlockOptin) - static_cast<int>(a.sharedSizeBytes) : 0;
      opt = dyn > 0 && cudaFuncSetAttribute(lg_route, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn) == cudaSuccess ? dyn : 0;
    }
    r136_smem = opt;
  }
  lg_route<<<1, LGR_THREADS, r136_smem, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(),
      static_cast<int>(m) * TOPK, 0, local_start.data_ptr<int>(), ncta, cold_bw_factor,
      reinterpret_cast<LgTab*>(tab.data_ptr()), pair_tok.numel() ? pair_tok.data_ptr<int>() : nullptr,
      flatpos.numel() ? flatpos.data_ptr<int>() : nullptr, static_cast<int>(kh),
      kh_buf.numel() ? reinterpret_cast<int*>(kh_buf.data_ptr()) : nullptr);
}

__global__ void mark_routing_ready_kernel(unsigned long long* ready, const unsigned long long* counter) {
  if (threadIdx.x == 0) { const auto next = ld_acquire(counter) / FCTA * FCTA + FCTA; __threadfence(); atomicExch(ready, next); }
}
void mark_routing_ready(torch::Tensor ready, torch::Tensor counter) {
  mark_routing_ready_kernel<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<unsigned long long*>(ready.data_ptr()), reinterpret_cast<const unsigned long long*>(counter.data_ptr()));
}
int64_t large_tab_bytes() { return sizeof(LgTab); }
"""

MOE_CPP_SRC = """
void mark_routing_ready(torch::Tensor, torch::Tensor);
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor ecount, torch::Tensor out, torch::Tensor counter, torch::Tensor dyn, torch::Tensor norm_ss, int64_t fuse_norm, torch::Tensor ss0,
                 torch::Tensor ss1, torch::Tensor prof, torch::Tensor route_ready, torch::Tensor local_start, bool fast_scales);
void moe_large(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
               torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
               torch::Tensor out, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos, torch::Tensor partial, torch::Tensor local_start,
               bool fast_scales, bool routed, torch::Tensor pregathered);
void moe_large_route(torch::Tensor ids, int64_t m, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos,
                     torch::Tensor local_start, torch::Tensor kh_buf, int64_t kh);
int64_t large_tab_bytes();
int64_t max_fused_tokens();
"""

_moe_module = None
_moe_module_static = None
_moe_fast = True


def _moe_ext(fast=None):
    """The MoE kernels, built with the one scale path prepare() chose from the weights."""
    global _moe_module, _moe_fast
    if _moe_module is None:
        if fast is not None:
            _moe_fast = fast
        _moe_module = load_inline(
            name=((((((((((((f"okc_dl_r106s_moe_b{R68_BANKS}_r89{''.join(map(str, R89_DEC))}_f{int(_moe_fast)}_dl_k18cl_p175_k23b_r183_k25_r200s1_r214_r216dm23_p220_r226t_r228f_r229l_r239ubm_r238af1_r238rf1050_r253_p247_k41q")[:190] + "_r261tr035")[:190] + "_r261st043")[:190] + "_r261st088")[:190] + "_r261au026")[:190] + "_r261au028")[:190] + "_r261au030")[:190] + "_r261st009")[:190] + "_r261au032")[:190] + "_r261au034")[:190] + "_r261au035")[:190] + "_r261au039")[:190] + "_r261au042", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC,
            functions=["moe_forward", "moe_large", "moe_large_route", "large_tab_bytes", "mark_routing_ready"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                               f"-DOKC_FAST={int(_moe_fast)}", f"-DBANKS={R68_BANKS}", "-DLG_V33=1", "-DLG_V33_TMA=1", "-DLG_V33_TMA_MIN_G=4", "-DLG_V33_T4_G=0",
                               "-DLG_HOT_MODE=1", "-DLG_HOT_MIN_G=4", "-DLG_BIG_BLOCK=1", "-DLG_HOT_RATE=145", "-DLG_WG_DEPTH=2",
                               "-DLG_WG_CHUNK_BATCH=2", "-DLG_COLD_PRUNE=1", '-DCC_WARPS=4', '-DCC_CTAS=4', '-DCC_STAGES=3', '-DCC_MIN_CTAS=4', '-DCC_INTERLEAVED=1', '-DCC_ROW_TILE=128', '-DCC_DIRECT=0', '-DCC_TMA=1', '-DCC_K_TILE=128', '-DLG_PRMT=1', '-DLG_DESC_INC=1', '-DLG_H2_RELEASE=1', '-DCC_REFILL_FIRST=1', '-DLG_GATHER_FP=1', '-DLG_DESC64=1', f"-DR89_HOT={R89_DEC[0]}", f"-DR89_CHORD={R89_DEC[1]}", f"-DR89_CHORD_PR={R89_DEC[2]}", f"-DR89_FUSED={R89_DEC[3]}"], extra_ldflags=["-lcuda"])
    return _moe_module


def _moe_ext_static(fast=None):
    """Strided-static twin, with a second epilogue warp active only at M==1."""
    global _moe_module_static, _moe_fast
    if _moe_module_static is None:
        if fast is not None:
            _moe_fast = fast
        _moe_module_static = load_inline(
            name=(((((((((((f"okc_dl_r106s_moe_static_b{R68_BANKS}_r89{''.join(map(str, R89_DEC))}_f{int(_moe_fast)}_dl_k18cl_p175_k23b_r183_k25_r200s1_r214_r216dm23_p220_r226t_r228f_r229l_r239ubm_r238af1_r238rf1050_r253_p247_r284tgq")[:190] + "_r261st043")[:190] + "_r261st088")[:190] + "_r261au026")[:190] + "_r261au028")[:190] + "_r261au030")[:190] + "_r261st009")[:190] + "_r261au032")[:190] + "_r261au034")[:190] + "_r261au035")[:190] + "_r261au039")[:190] + "_r261au042", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC,
            functions=["moe_forward", "moe_large", "moe_large_route", "large_tab_bytes", "mark_routing_ready"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                               f"-DOKC_FAST={int(_moe_fast)}", f"-DBANKS={R68_BANKS}", "-DLG_V33=1", "-DLG_V33_TMA=1", "-DLG_V33_TMA_MIN_G=4", "-DLG_V33_T4_G=0",
                               "-DLG_HOT_MODE=1", "-DLG_HOT_MIN_G=4", "-DLG_BIG_BLOCK=1", "-DLG_HOT_RATE=145", "-DLG_WG_DEPTH=2",
                               "-DLG_WG_CHUNK_BATCH=2", "-DLG_COLD_PRUNE=1", '-DCC_WARPS=4', '-DCC_CTAS=4', '-DCC_STAGES=3', '-DCC_MIN_CTAS=4', '-DCC_INTERLEAVED=1', '-DCC_ROW_TILE=128', '-DCC_DIRECT=0', '-DCC_TMA=1', '-DCC_K_TILE=128', '-DLG_PRMT=1', '-DLG_DESC_INC=1', '-DLG_H2_RELEASE=1', '-DCC_REFILL_FIRST=1', '-DLG_GATHER_FP=1', '-DLG_DESC64=1', f"-DR89_HOT={R89_DEC[0]}", f"-DR89_CHORD={R89_DEC[1]}", f"-DR89_CHORD_PR={R89_DEC[2]}", f"-DR89_FUSED={R89_DEC[3]}", "-DDYN=0", "-DSEPI2=1"], extra_ldflags=["-lcuda"])
    return _moe_module_static


def _codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> uint8 [..., K] of E2M1 codes (element 2i in the low nibble)."""
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)


# Word bit positions of each code's (m, e0, e1, s), in register order: row g K+0, K+1 | row g+8 K+0, K+1 |
# row g K+2, K+3 | row g+8 K+2, K+3 (low / high BF16 of each pair). Decoded by dequant_word.
_BITS = ((0, 1, 2, 9), (16, 17, 18, 25), (4, 5, 6, 13), (20, 21, 22, 29),
         (10, 11, 12, 19), (26, 27, 28, 3), (14, 7, 8, 15), (30, 23, 24, 31))


def _tiles(codes: torch.Tensor, sf: torch.Tensor):
    """One expert's weights in tiles of 16 rows (rows already in tile order): codes uint8 [T*16, 4096],
    scales [T*16, 256]. Returns words uint8 [T, 32 chunks, 1024] and scales uint8 [T, 32 chunks, 128].

    The mma A fragment of lane (g, t) at k16 step s of chunk c covers rows g and g+8 at K
    128c + 32t + 4s + (0..3): one 32-bit word whose four BF16-pair registers (row g K+0/1, row g+8 K+0/1,
    row g K+2/3, row g+8 K+2/3) have their code bits (m, e0, e1, s) at _BITS (see dequant_word). A lane's
    8 words per chunk are contiguous (32 B), then the next lane's. Its 4 scale bytes: row g blocks 2t, 2t+1, row g+8 blocks
    2t, 2t+1 (blocks of the chunk)."""
    tiles = codes.shape[0] // 16
    v = codes.view(tiles, 2, 8, 32, 4, 8, 4).to(torch.int64)  # [tile, top/bottom, g, chunk, t, s, i]
    top, bot = v[:, 0], v[:, 1]
    words = torch.zeros_like(top[..., 0])  # [tile, g, chunk, t, s]
    for code, bits in zip((top[..., 0], top[..., 1], bot[..., 0], bot[..., 1],
                           top[..., 2], top[..., 3], bot[..., 2], bot[..., 3]), _BITS):
        for j, pos in enumerate(bits):  # code bit j: m, e0, e1, s
            words |= ((code >> j) & 1) << pos
    words = words.where(words < 2**31, words - 2**32).to(torch.int32)
    words = words.permute(0, 2, 1, 3, 4).reshape(tiles, 32, 256).view(torch.uint8)  # [tile, chunk, lane, s]
    sc = sf.view(torch.uint8).view(tiles, 2, 8, 32, 4, 2).permute(0, 3, 2, 4, 1, 5).reshape(tiles, 32, 128)
    return words, sc


def _large_layout(w: torch.Tensor, groups: int, stages: int, res: int, tiles: int) -> torch.Tensor:
    """The large-batch path's layout from the fused kernel's stage blocks ([expert][128 groups][stages][9216 B],
    each block [res][tile][1 KB] words then [res][tile][128 B] scales): [expert][row block][32 chunks][18432 B],
    a chunk being [group][tile][1 KB] words then [group][tile][128 B] scales for the row block's `groups` groups
    at one K chunk (stage, res). The same bytes, reordered."""
    E = w.shape[0]
    rbs = 128 // groups
    v = w.view(E, rbs, groups, stages, 9216)
    words = v[..., :8192].reshape(E, rbs, groups, stages, res, tiles, 1024).permute(0, 1, 3, 4, 2, 5, 6)
    scales = v[..., 8192:].reshape(E, rbs, groups, stages, res, tiles, 128).permute(0, 1, 3, 4, 2, 5, 6)
    return torch.cat((words.reshape(E, rbs, stages * res, groups * tiles * 1024),
                      scales.reshape(E, rbs, stages * res, groups * tiles * 128)), dim=-1).contiguous()


def _tiles_natural(codes: torch.Tensor, sf: torch.Tensor):
    """Natural-K packing for the mma.sync large consumer (lossless, same 9-op _BITS positions).

    Lane (g, t), k16 step s holds rows g/g+8 at K = 128c + 16s + {2t, 2t+1, 2t+8, 2t+9},
    the mma.sync A-fragment order, so dequant_word feeds mma.sync directly. Scales are
    [tile, chunk, g, top/bottom, step] (128 B), shared across t."""
    tiles = codes.shape[0] // 16
    v = codes.view(tiles, 2, 8, 32, 8, 2, 4, 2).to(torch.int64)  # [tile,tb,g,chunk,step,half,t,pair]
    top, bot = v[:, 0], v[:, 1]
    c0 = top[..., 0, :, 0]
    c1 = top[..., 0, :, 1]
    c2 = bot[..., 0, :, 0]
    c3 = bot[..., 0, :, 1]
    c4 = top[..., 1, :, 0]
    c5 = top[..., 1, :, 1]
    c6 = bot[..., 1, :, 0]
    c7 = bot[..., 1, :, 1]
    words = torch.zeros_like(c0)  # [tile, g, chunk, step, t]
    for code, bits in zip((c0, c1, c2, c3, c4, c5, c6, c7), _BITS):
        for j, pos in enumerate(bits):
            words |= ((code >> j) & 1) << pos
    words = words.where(words < 2**31, words - 2**32).to(torch.int32)
    words = words.permute(0, 2, 1, 4, 3).reshape(tiles, 32, 256).view(torch.uint8)
    sc = sf.view(torch.uint8).view(tiles, 2, 8, 32, 8).permute(0, 3, 2, 1, 4).reshape(tiles, 32, 128)
    return words, sc


def _large_layout_natural(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Sixteen natural-K 16-row tiles per 256-row block; one contiguous 18 KB chunk: 16 KB words, 2 KB scales."""
    rbs = words.shape[0] // 16
    w = words.view(rbs, 16, 32, 1024).permute(0, 2, 1, 3).reshape(rbs, 32, 16384)
    sc = scales.view(rbs, 16, 32, 128).permute(0, 2, 1, 3).reshape(rbs, 32, 2048)
    return torch.cat((w, sc), dim=-1).contiguous()



def _v33_large_banks(weights, w1, w2, order13, enabled=True):
    """Original bank followed by the natural-K bank; shared verbatim with decode_layer.

    The second bank is addressed only by v33 multi-group units. Everything
    derived from weights is prepared once; activations/routing remain timed.
    """
    w1L = _large_layout(w1, 4, 16, 2, 4)
    w2L = _large_layout(w2, 8, 8, 4, 2)
    if enabled:
        w1N, w2N = torch.empty_like(w1L), torch.empty_like(w2L)
        for e in range(w1.shape[0]):
            words, sc = _tiles_natural(_codes(weights["w13"][e])[order13], weights["w13_sf"][e][order13])
            w1N[e] = _large_layout_natural(words, sc)
            words, sc = _tiles_natural(_codes(weights["w2"][e]), weights["w2_sf"][e])
            w2N[e] = _large_layout_natural(words, sc)
        w1L, w2L = torch.cat((w1L, w1N), dim=0), torch.cat((w2L, w2N), dim=0)
    return w1L, w2L



def _chord_bank(w):
    """The original lossless bank supplies the 128-K compact pipeline."""
    E = w.shape[0] // 2
    original = w[:E]
    R = original.shape[1]
    words = original[..., :16384]
    scales = original[..., 16384:]
    words = words.reshape(E, R, 32, 2, 8192).permute(0, 1, 3, 2, 4).reshape(E, R * 2, 32, 8192)
    scales = scales.reshape(E, R, 32, 2, 1024).permute(0, 1, 3, 2, 4).reshape(E, R * 2, 32, 1024)
    bank = torch.cat((words, scales), dim=-1).contiguous().reshape_as(original)
    return torch.cat((w, bank), dim=0)


def _r68_block_perm(banks, dev):
    """r68: the byte gather (new byte i = old byte perm[i]) that turns one 9216-B stage block of _tiles' layout
    (8 x 1 KB of words, lane l's 8 words at l * 32; then 8 x 128 B of scales, lane l's 4 bytes at l * 4) into the
    placement consume_stage reads with BANKS = banks.
    1: each warp's words as two 512-B planes, plane h holding lane l's words 4h..4h+3 at h * 512 + l * 16, so a
       quarter-warp's 16-byte loads cover 128 contiguous bytes. Every lane gets the same words: bit-identical.
    2: also lane (g, t)'s k16 step s = 4h + s' covers K 64h + 16t + 4s' + 0..3 of the chunk (scale blocks t and 4 + t)
       instead of 32t + 4s: it takes the old word of lane 4g + 2h + t / 2, step 4 (t % 2) + s', and its scale byte
       2 tb + h holds block 4h + t. The products are the same; the MMAs sum them in other groups."""
    perm = torch.arange(9216, dtype=torch.int64)
    if banks:
        widx = torch.arange(8).view(8, 1, 1, 1, 1)
        h = torch.arange(2).view(1, 2, 1, 1, 1)
        lane = torch.arange(32).view(1, 1, 32, 1, 1)
        sp = torch.arange(4).view(1, 1, 1, 4, 1)
        byte = torch.arange(4).view(1, 1, 1, 1, 4)
        g, t = lane // 4, lane % 4
        src_lane = 4 * g + 2 * h + t // 2 if banks >= 2 else lane
        src_step = 4 * (t % 2) + sp if banks >= 2 else 4 * h + sp
        perm[:8192] = (widx * 1024 + src_lane * 32 + src_step * 4 + byte).flatten()
        if banks >= 2:
            lane = torch.arange(32).view(1, 32, 1, 1)
            g, t = lane // 4, lane % 4
            tb, h = torch.arange(2).view(1, 1, 2, 1), torch.arange(2).view(1, 1, 1, 2)
            perm[8192:] = (8192 + torch.arange(8).view(8, 1, 1, 1) * 128 + (4 * g + 2 * h + t // 2) * 4 + 2 * tb +
                           t % 2).flatten()
    assert torch.equal(perm.sort().values, torch.arange(9216)), "r68: the stage-block gather must be a permutation"
    return perm.to(dev)

def _r89_p15(Q0, Q1):
    """r89 pair-15 repack of today's word pairs (int64 holding uint32 values): the words dequant_pair decodes into
    dequant_word(Q0) and dequant_word(Q1). GF(2)-linear with rank 64: a lossless bijection on the pair's 64 bits."""
    q0 = ((Q0 >> 26 & 0x8) ^ (Q0 >> 8 & 0x00800080) ^ (Q0 >> 6 & 0x00702070) ^ (Q0 & 0x42074207)
          ^ (Q0 << 6 & 0x1C081C00) ^ (Q0 << 8 & 0x80008000) ^ (Q0 << 26 & 0x20000000)
          ^ (Q1 & 0x01800180) ^ (Q1 << 8 & 0x01000100))
    q1 = ((Q0 >> 8 & 0x00810081) ^ (Q0 >> 6 & 0x00400040) ^ (Q0 << 8 & 0x80008000) ^ (Q1 >> 24 & 0x2)
          ^ (Q1 >> 8 & 0x00400040) ^ (Q1 >> 2 & 0x081C081C) ^ (Q1 & 0x80008000) ^ (Q1 << 2 & 0x70207020)
          ^ (Q1 << 8 & 0x07020700))
    return q0, q1

def _r89_x8(w):
    """r89 XOR-8 repack of today's words (int64 holding uint32 values): the word dequant_word_x8 decodes into
    dequant_word(w). Flips bits 7, 8, 14, 15, 23 and 30 as functions of the word: a bijection (rank 32)."""
    d = ((w >> 8 & (1 << 23)) | ((w >> 8 ^ w >> 16) & (1 << 15)) | ((w >> 8 ^ w >> 16 ^ w >> 24) & (1 << 7))
         | (w << 8 & ((1 << 30) | (1 << 14))) | (w >> 8 & (1 << 8)))
    return w ^ d

def _r89_repack(bank, nbytes, shape, axis, dec):
    """r89: repack the code words of every chunk of one bank in place (prepare only, once per bank): the first nbytes
    of each chunk (the scale bytes after them are never touched), as int32 words viewed [..., *shape], where axis
    (size 2) holds the two words a consumer decodes together. dec 1: pair-15 on each pair; dec 2: XOR-8 on every
    word. Words are widened to int64 and masked to 32 bits (an int32 >> is arithmetic)."""
    for e in range(bank.shape[0]):
        v = bank[e][..., :nbytes].contiguous().view(torch.int32)
        w = v.to(torch.int64) & 0xFFFFFFFF
        if dec == 1:
            w = w.view(*w.shape[:-1], *shape)
            ax = axis - len(shape)
            q0, q1 = _r89_p15(w.select(ax, 0), w.select(ax, 1))
            w = torch.stack((q0, q1), dim=ax).reshape(v.shape)
        else:
            w = _r89_x8(w)
        bank[e][..., :nbytes] = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).view(torch.uint8)


def _r261mf_prepare_upd1(state):
    """P1's hint targets only the immutable BF16 slice used by the decode-1 Triton unpooler."""
    w = state["dense"]["unpooler"]
    p = 0
    if (w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (8192, 4096)
            and w.data_ptr() % 16 == 0 and ("unpooler", 1) not in W12_PLAN and ("unpooler", 1) not in W12T_PLAN):
        p = w.data_ptr()
    state["moe"]["ecount"][R261MF_UPD1_WORD:R261MF_UPD1_WORD + 2].view(torch.int64).fill_(p)


def _moe_prepare(weights):
    """The 32 local experts in the fused kernel's stage blocks (a lossless reorder of the NVFP4 codes and scales)."""
    dev = weights["w13"].device
    w1 = torch.empty((LOCAL_EXPERTS, 128, 16, 9216), dtype=torch.uint8, device=dev)  # [expert, unit, stage, block]
    w2 = torch.empty((LOCAL_EXPERTS, 128, 8, 9216), dtype=torch.uint8, device=dev)
    pair = torch.arange(I, device=dev).view(I // 8, 8)
    order13 = torch.cat((pair, pair + I), dim=1).flatten()  # tile j: gate rows 8j..8j+7, then their up rows
    for e in range(LOCAL_EXPERTS):
        words, sc = _tiles(_codes(weights["w13"][e])[order13], weights["w13_sf"][e][order13])  # 512 tiles
        w1[e] = torch.cat((words.view(128, 4, 16, 2, 1024).permute(0, 2, 3, 1, 4).reshape(128, 16, 8192),
                           sc.view(128, 4, 16, 2, 128).permute(0, 2, 3, 1, 4).reshape(128, 16, 1024)), dim=-1)
        words, sc = _tiles(_codes(weights["w2"][e]), weights["w2_sf"][e])  # 256 tiles of 16 rows
        w2[e] = torch.cat((words.view(128, 2, 8, 4, 1024).permute(0, 2, 3, 1, 4).reshape(128, 8, 8192),
                           sc.view(128, 2, 8, 4, 128).permute(0, 2, 3, 1, 4).reshape(128, 8, 1024)), dim=-1)
    # The one-IMAD scale conversion is exact for finite, positive, normal E4M3 codes; anything else takes the
    # hardware-conversion path instead.
    sfs = torch.cat((weights["w13_sf"].reshape(-1), weights["w2_sf"].reshape(-1))).view(torch.uint8)
    fast = bool(((sfs & 0x78) != 0).all() & ((sfs & 0x80) == 0).all() & (sfs != 0x7F).all())
    w1L, w2L = _v33_large_banks(weights, w1, w2, order13, True)
    w1L, w2L = _chord_bank(w1L), _chord_bank(w2L)
    # r68: the large banks above read 32-B lane groups, so they are built from _tiles' layout first; then the fused
    # banks take consume_stage's conflict-free placement (a byte permutation of every stage block).
    if R68_BANKS:
        perm = _r68_block_perm(R68_BANKS, dev)
        for e in range(LOCAL_EXPERTS):
            w1[e] = w1[e].index_select(2, perm)
            w2[e] = w2[e].index_select(2, perm)
    # r89: the consumers' cheaper decodes read repacked code words (R89_DEC; the scale bytes stay): the hot consumer's
    # natural bank (tiles j, j + 4 of each 18 KB chunk, j in 0-3 and 8-11), the chord's bank (tiles 2w, 2w + 1 of each
    # 9 KB chunk), and the fused stage blocks after the r68 placement (words 2m, 2m + 1). The original bank
    # [0:LOCAL_EXPERTS] (lg_gemm, 33-127 tokens) is never repacked. Each bank exactly once.
    hot, chord, _, fused = R89_DEC
    if hot:
        for wl in (w1L, w2L):
            _r89_repack(wl[LOCAL_EXPERTS:2 * LOCAL_EXPERTS], 16384, (2, 2, 4, 256), 1, hot)
    if chord:
        for wl in (w1L, w2L):
            cb = wl[2 * LOCAL_EXPERTS:3 * LOCAL_EXPERTS]
            _r89_repack(cb.view(LOCAL_EXPERTS, -1, 9216), 8192, (4, 2, 256), 1, chord)
            # r225 F1 (r238 AF1): each chunk's words as two 512-B planes per tile (lane l's words 4h..4h+3 at
            # h * 512 + l * 16; r68's _r68_block_perm(1) word part), tiles 2w and 2w + 1 alike; the scale bytes stay.
            # In place.
            for e in range(LOCAL_EXPERTS):
                ce = cb[e].view(-1, 9216)
                ce[:, :8192] = ce[:, :8192].reshape(-1, 8, 32, 2, 16).permute(0, 1, 3, 2, 4).reshape(-1, 8192)
    if fused:
        for wf in (w1, w2):
            _r89_repack(wf, 8192, (1024, 2), 1, fused)
    return {
        "w1": w1, "gs1": weights["w13_gs"].float().contiguous(),
        "w2": w2, "gs2": weights["w2_gs"].float().contiguous(),
        "w1L": w1L, "w2L": w2L,
        "normw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "fast_scales": fast,
        "kh_buf": torch.zeros((6492160 // 4,), dtype=torch.float32, device=dev),  # r179 v2: the K-half workspace
        "route_ready": torch.zeros(1, dtype=torch.int64, device=dev),
        "counter": torch.zeros(1, dtype=torch.int64, device=dev),  # r46: call counter; every call adds exactly FCTA, each CTA once it has read the pooler sums (no barrier B)
        "ecount": torch.zeros(R261MF_UPD1_WORD + 2, dtype=torch.int32, device=dev),  # r46 parity counters + r284 tagged words; immutable unpooler pointer in the final 8 bytes
        "dyn": torch.zeros(4, dtype=torch.int32, device=dev),  # r46: unit claim counters [parity][phase]; the kernel clears the idle parity
        "normbuf": torch.zeros((MOE_FUSED_MAX,), dtype=torch.float32, device=dev),  # v41: pooler sums, reset by the kernel
        "ss0": torch.zeros((MOE_FUSED_MAX * TOP_K,), dtype=torch.float32, device=dev),  # per-pair sums of squares,
        "ss1": torch.zeros((MOE_FUSED_MAX * TOP_K,), dtype=torch.float32, device=dev),  # by call parity
        "prof": torch.zeros((2 * 2 * NCTA * 9 * 2 + 2 * NCTA * 8,), dtype=torch.int64, device=dev),  # 256 fused CTAs
    }


def _moe_fused(x, topk_weights, topk_ids, local_start, moe, fuse_norm=0):
    tokens = x.shape[0]
    dev = x.device
    # r140 (FA2 / FX1, 9-32 tokens): inter holds the stage-major intermediate (8 x 256 rows of 520 elements) and then x
    # gathered by pair (16 x 256 rows of 264 elements): 524 rows of 4096.
    inter = torch.empty((max(tokens * TOP_K, 524) if tokens > 8 else tokens * TOP_K, I), dtype=torch.bfloat16, device=dev)
    ybuf = torch.empty((tokens * TOP_K, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, H), dtype=torch.bfloat16, device=dev)
    (_moe_ext_static() if tokens == 1 else _moe_ext()).moe_forward(x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
                           moe["w1"], moe["gs1"], moe["w2"], moe["gs2"], moe["normw"], inter, ybuf, moe["ecount"], out,
                           moe["counter"], moe["dyn"], moe["normbuf"], fuse_norm, moe["ss0"], moe["ss1"], moe["prof"], moe["route_ready"],
                           local_start.to(torch.int32).contiguous(), moe["fast_scales"])
    return out


def _moe_large_buffers(tokens, dev):
    """The routing table and pair maps lg_route writes (dl_v57r: allocated before the side-stream fork)."""
    n_pairs = tokens * TOP_K
    return (torch.empty((_moe_ext().large_tab_bytes(),), dtype=torch.uint8, device=dev),
            torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            torch.empty((n_pairs,), dtype=torch.int32, device=dev))


def _moe_large(x, topk_weights, topk_ids, local_start, moe, routed=None, pregathered=None):
    tokens = x.shape[0]
    dev = x.device
    ext = _moe_ext()
    n_pairs = tokens * TOP_K
    inter = torch.empty((n_pairs, I), dtype=torch.bfloat16, device=dev)
    ybuf = torch.empty((n_pairs, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, H), dtype=torch.bfloat16, device=dev)
    tab, pair_tok, flatpos = routed if routed is not None else _moe_large_buffers(tokens, dev)
    partial = moe["kh_buf"]  # r179 v2: the chord phase-2 K-half workspace (S, tickets, partial sums)
    # r109 V1: pregathered is the fused kernel's gathered buffer (V33 only); empty means gather inside.
    preg = pregathered if pregathered is not None else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    ext.moe_large(x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
                  moe["w1L"], moe["gs1"], moe["w2L"], moe["gs2"], moe["normw"], inter, ybuf, out, tab, pair_tok, flatpos,
                  partial, local_start.to(torch.int32).contiguous(), moe["fast_scales"], routed is not None, preg.contiguous())
    return out


@triton.jit
def _router_gemv_fp32(X, W, Y, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr,
                      TRIGGER: tl.constexpr = False):
    # One token: one CTA per expert row, the whole row in one vectorized load.
    if TRIGGER:
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    row = tl.program_id(0)
    kk = tl.arange(0, BLOCK_K)
    x = tl.load(X + kk, kk < K, 0).to(tl.float32)
    w = tl.load(W + row * K + kk, (row < N) & (kk < K), 0, cache_modifier=".cg")
    tl.store(Y + row, tl.sum(x * w, axis=0), row < N)


# rhv: no longer launched (2-8 tokens run _router_split_k on the hi/lo tiles, RHV_ROUTER8_STAGES); kept as the revert.
@triton.jit
def _router_fp32_split(X, W, P, T: tl.constexpr, N: tl.constexpr, K: tl.constexpr, TP: tl.constexpr,
                       ROWS: tl.constexpr, KSPLIT: tl.constexpr, BLOCK_K: tl.constexpr, TRIGGER: tl.constexpr = False):
    if TRIGGER:
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    # 2..8 tokens, FP32 FMAs. grid (N / ROWS, K / KSPLIT): each CTA reads its ROWS x KSPLIT weight block once
    # and applies it to every token (the (token, row) pairs re-read their rows from L1); a second kernel sums
    # the K slices.
    p = tl.arange(0, TP * ROWS)
    tok = p // ROWS
    row = tl.program_id(0) * ROWS + p % ROWS
    kbase = tl.program_id(1) * KSPLIT
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((TP * ROWS, BLOCK_K), tl.float32)
    for k0 in range(0, KSPLIT, BLOCK_K):
        k = kbase + k0 + kk
        x = tl.load(X + tok[:, None] * K + k[None, :], tok[:, None] < T, 0.0)
        w = tl.load(W + row[:, None] * K + k[None, :])
        acc += x * w
    tl.store(P + tl.program_id(1) * T * N + tok * N + row, tl.sum(acc, axis=1), tok < T)


@triton.jit
def _router_split_k(
    X, W, P,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    X_ROW_STRIDE: tl.constexpr, X_COL_STRIDE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, TRIGGER: tl.constexpr = False,
):
    if TRIGGER:  # r55: reduce_route may go resident now; it reads nothing before its griddepcontrol.wait
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n_tile = tl.program_id(1)
    cols = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    pair_cols = tl.arange(0, 2 * BLOCK_N)
    split = tl.program_id(2)
    blocks_per_split: tl.constexpr = tl.cdiv(K, SPLIT_K * BLOCK_K)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, 2 * BLOCK_N), 0.0, tl.float32)
    for block in range(blocks_per_split):
        k = (split * blocks_per_split + block) * BLOCK_K + kk
        a = tl.load(X + rows[:, None] * X_ROW_STRIDE + k[None, :] * X_COL_STRIDE,
                    (rows[:, None] < M) & (k[None, :] < K), 0)
        # The B tile is contiguous in the repacked tensor; its columns are hi_0, lo_0, hi_1, lo_1, ...
        b = tl.load(W + n_tile * K * (2 * BLOCK_N) + k[:, None] * (2 * BLOCK_N) + pair_cols[None, :],
                    k[:, None] < K, 0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    paired = tl.reshape(acc, (BLOCK_M, BLOCK_N, 2))
    result = tl.sum(paired, axis=2)
    dst = P + split * M * N + rows[:, None] * N + cols[None, :]
    tl.store(dst, result, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _unpooler_gemv(X, W, Y, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PDL_CONSUMER: tl.constexpr=False, PDL_PRODUCER: tl.constexpr=False):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    w0 = tl.load(W + cols[:, None] * K + kk[None, :], (cols[:, None] < N) & (kk[None, :] < K), 0,
                 cache_modifier=".cg").to(tl.float32)
    if PDL_PRODUCER:
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;",
                                 "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    if PDL_CONSUMER:
        tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;",
                                 "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + kk
        x = tl.load(X + k, k < K, 0).to(tl.float32)
        if block == 0:
            w = w0
        else:
            w = tl.load(W + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0,
                        cache_modifier=".cg").to(tl.float32)
        acc = tl.fma(x[None, :], w, acc)
    tl.store(Y + cols, tl.sum(acc, axis=1), cols < N)


def _router_tiles(router):
    """[N/32, K, 32, 2] BF16: for each 32-expert tile, every K row holds (hi, lo) of each expert."""
    n, k = router.shape
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return torch.stack((hi, lo), dim=-1).reshape(n // 32, 32, k, 2).permute(0, 2, 1, 3).contiguous()


@triton.jit
def _reduce_route(P, BIAS, WEIGHT, IDS,
                  T: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr,
                  MULT: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr):
    token = tl.program_id(0)
    e = tl.arange(0, N)
    split = tl.arange(0, SPLIT)
    p = tl.load(P + split[:, None] * T * N + token * N + e[None, :])
    logits = tl.sum(p, axis=0)
    scores = 1.0 / (1.0 + tl.exp(-(logits * MULT)))
    keys = scores + tl.load(BIAS + e)
    slots = tl.arange(0, 8)
    chosen_weights = tl.full((8,), 0.0, tl.float32)
    chosen_ids = tl.full((8,), 0, tl.int32)
    total = 0.0
    for i in tl.static_range(8):
        mx = tl.max(keys, 0)
        winner = tl.min(tl.where(keys == mx, e, 2147483647), 0)
        selected = tl.sum(tl.where(e == winner, scores, 0.0), 0)
        total += selected
        chosen_weights = tl.where(slots == i, selected, chosen_weights)
        chosen_ids = tl.where(slots == i, winner, chosen_ids)
        keys = tl.where(e == winner, -float('inf'), keys)
    factor = SCALE / (total + EPS)
    tl.store(WEIGHT + token * 8 + slots, chosen_weights * factor)
    tl.store(IDS + token * 8 + slots, chosen_ids)


@triton.jit
def _reduce_route_r55(P, BIAS, WEIGHT, IDS, READY, COUNTER, TICKET,
                      T: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr,
                      MULT: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr,
                      PDL: tl.constexpr, MARK: tl.constexpr, FCTA: tl.constexpr, FAST: tl.constexpr,
                      EARLY: tl.constexpr = False):
    # r75 EARLY: the bias is immutable routing state. The preceding call has finished and this call's MoE
    # cannot increment COUNTER before READY's release, so every program reads the same call base here.
    # Only the partials depend on the router. The 32-token r55 path retains its original late reads.
    token = tl.program_id(0)
    e = tl.arange(0, N)
    if EARLY:
        bias = tl.load(BIAS + e)
        c = tl.atomic_add(COUNTER, 0, sem="acquire", scope="gpu")
    if PDL:
        tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
    token = tl.program_id(0)
    e = tl.arange(0, N)
    split = tl.arange(0, SPLIT)
    p = tl.load(P + split[:, None] * T * N + token * N + e[None, :])
    logits = tl.sum(p, axis=0)
    scores = 1.0 / (1.0 + tl.exp(-(logits * MULT)))
    if EARLY:
        keys = scores + bias
    else:
        keys = scores + tl.load(BIAS + e)
    slots = tl.arange(0, 8)
    chosen_weights = tl.full((8,), 0.0, tl.float32)
    chosen_ids = tl.full((8,), 0, tl.int32)
    total = 0.0
    if FAST:
        # One packed int64 max per pick: (order-preserving key bits, N-1-index), so equal keys go to the lowest index
        # exactly as max-then-min-index does; then one vector gather of the 8 winners' scores, summed in pick order.
        kb = keys.to(tl.int32, bitcast=True)
        kb = kb ^ ((kb >> 31) & 0x7FFFFFFF)
        packed = (kb.to(tl.int64) << 32) | (N - 1 - e).to(tl.int64)
        for i in tl.static_range(8):
            winner = (N - 1 - (tl.max(packed, 0) & 0xFFFFFFFF)).to(tl.int32)
            chosen_ids = tl.where(slots == i, winner, chosen_ids)
            packed = tl.where(e == winner, -9223372036854775807 - 1, packed)
        chosen_weights = tl.sum(tl.where(e[None, :] == chosen_ids[:, None], scores[None, :], 0.0), axis=1)
        for i in tl.static_range(8):
            total += tl.sum(tl.where(slots == i, chosen_weights, 0.0), 0)
    else:
        for i in tl.static_range(8):
            mx = tl.max(keys, 0)
            winner = tl.min(tl.where(keys == mx, e, 2147483647), 0)
            selected = tl.sum(tl.where(e == winner, scores, 0.0), 0)
            total += selected
            chosen_weights = tl.where(slots == i, selected, chosen_weights)
            chosen_ids = tl.where(slots == i, winner, chosen_ids)
            keys = tl.where(e == winner, -float('inf'), keys)
    factor = SCALE / (total + EPS)
    tl.store(WEIGHT + token * 8 + slots, chosen_weights * factor)
    tl.store(IDS + token * 8 + slots, chosen_ids)
    if MARK:
        tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1)
        tl.debug_barrier()
        ticket = tl.atomic_add(TICKET, 1, sem="acq_rel", scope="gpu")
        if ticket == T - 1:
            if not EARLY:
                c = tl.atomic_add(COUNTER, 0, sem="acquire", scope="gpu")
            tl.atomic_xchg(READY, c // FCTA * FCTA + FCTA, sem="release", scope="gpu")
            tl.atomic_xchg(TICKET, 0, sem="relaxed", scope="gpu")


def reduce_route(partial, routing, num_warps=4):
    split, tokens, n = partial.shape
    weights = torch.empty((tokens, 8), dtype=torch.float32, device=partial.device)
    ids = torch.empty((tokens, 8), dtype=torch.int32, device=partial.device)
    _reduce_route[(tokens,)](partial, routing.expert_bias, weights, ids,
                            tokens, n, split, routing.router_output_multiplier,
                            routing.route_scale, routing.router_score_division_eps,
                            num_warps=num_warps, enable_fp_fusion=False)
    return weights, ids


@triton.jit
def _r75_hilo_route(BOTH, BIAS, WEIGHT, IDS, N: tl.constexpr,
                    MULT: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr):
    # One warp owns a token. The cuBLAS output stays hi|lo; this replaces torch.add and routing only.
    token = tl.program_id(0)
    e = tl.arange(0, N)
    hi = tl.load(BOTH + token * (2 * N) + e)
    lo = tl.load(BOTH + token * (2 * N) + N + e)
    logits = hi + lo  # one FP32 add, with enable_fp_fusion=False at the plain launch
    scores = 1.0 / (1.0 + tl.exp(0.0 - logits * MULT))
    keys = scores + tl.load(BIAS + e)
    slots = tl.arange(0, 8)
    chosen_ids = tl.full((8,), 0, tl.int32)
    kb = keys.to(tl.int32, bitcast=True)
    kb = kb ^ ((kb >> 31) & 0x7FFFFFFF)
    packed = (kb.to(tl.int64) << 32) | (N - 1 - e).to(tl.int64)
    for i in tl.static_range(8):
        winner = (N - 1 - (tl.max(packed, 0) & 0xFFFFFFFF)).to(tl.int32)
        chosen_ids = tl.where(slots == i, winner, chosen_ids)
        packed = tl.where(e == winner, -9223372036854775807 - 1, packed)
    chosen_weights = tl.sum(tl.where(e[None, :] == chosen_ids[:, None], scores[None, :], 0.0), axis=1)
    total = 0.0
    for i in tl.static_range(8):
        total += tl.sum(tl.where(slots == i, chosen_weights, 0.0), 0)
    factor = SCALE / (total + EPS)
    tl.store(WEIGHT + token * 8 + slots, chosen_weights * factor)
    tl.store(IDS + token * 8 + slots, chosen_ids)


def _r75_routes(partial, state):
    split, tokens, n = partial.shape
    routing, moe = state["routing"], state["moe"]
    weights = torch.empty((tokens, 8), dtype=torch.float32, device=partial.device)
    ids = torch.empty((tokens, 8), dtype=torch.int32, device=partial.device)
    if _r171_route_tail(partial, state, weights, ids):  # r171: the CUDA tail, proven bit-identical
        return weights, ids
    _reduce_route_r55[(tokens,)](partial, routing.expert_bias, weights, ids, moe["route_ready"],
                                 moe["counter"], state["r55_ticket"], tokens, n, split,
                                 routing.router_output_multiplier, routing.route_scale,
                                 routing.router_score_division_eps, PDL=True, MARK=True, FCTA=R261MF_FCTA,
                                 FAST=True, EARLY=True, num_warps=4,
                                 enable_fp_fusion=False, launch_pdl=True)
    return weights, ids


# r136 (claude seat): the verify route (64+ tokens), one CUDA warp per token, bit-identical to _r75_hilo_route: Triton's
# FP32 instructions for the scores (no FMA), its packed int64 keys (score, then lower expert); each lane sorts its 8,
# 8 redux.sync.max rounds pop the heads (ties: lowest lane = lower experts). prepare() proves ids and weight bits.
R136_ROUTE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define F_ 0xffffffffu
typedef long long i64;
__device__ __forceinline__ float r136_add(float a, float b) { float c; asm("add.rn.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b)); return c; }
#define CE_(a, b) { const i64 x_ = k[a] > k[b] ? k[a] : k[b], y_ = k[a] > k[b] ? k[b] : k[a]; k[a] = x_; k[b] = y_; }
__global__ void __launch_bounds__(32) r136_route_k(const float* __restrict__ both, int stride, const float* __restrict__ bias,
                                                  float* __restrict__ weight, int* __restrict__ ids) {
  __shared__ __align__(16) float sc[256];
  const int lane = threadIdx.x, t = blockIdx.x, e0 = lane * 8;
  const float* row = both + static_cast<i64>(t) * stride + e0;
  float h[8], l[8], b[8], s[8];
  i64 k[8];
#pragma unroll
  for (int j = 0; j < 8; j += 4) {
    *reinterpret_cast<float4*>(h + j) = *reinterpret_cast<const float4*>(row + j);
    *reinterpret_cast<float4*>(l + j) = *reinterpret_cast<const float4*>(row + 256 + j);
    *reinterpret_cast<float4*>(b + j) = *reinterpret_cast<const float4*>(bias + e0 + j);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float x = r136_add(h[j], l[j]);
    asm("mul.rn.f32 %0,%0,0f3E3504F3;\n\tsub.rn.f32 %0,0f00000000,%0;\n\tmul.rn.f32 %0,%0,0f3FB8AA3B;\n\t"
        "ex2.approx.f32 %0,%0;\n\tadd.rn.f32 %0,%0,0f3F800000;\n\tdiv.full.f32 %0,0f3F800000,%0;" : "+f"(x));
    s[j] = x;
    const int kb = __float_as_int(r136_add(x, b[j]));
    k[j] = static_cast<i64>((static_cast<unsigned long long>(static_cast<unsigned>(kb ^ ((kb >> 31) & 0x7fffffff))) << 32)
                            | static_cast<unsigned>(255 - e0 - j));
  }
  *reinterpret_cast<float4*>(sc + e0) = *reinterpret_cast<float4*>(s);
  *reinterpret_cast<float4*>(sc + e0 + 4) = *reinterpret_cast<float4*>(s + 4);
  CE_(0, 1) CE_(2, 3) CE_(4, 5) CE_(6, 7) CE_(0, 2) CE_(1, 3) CE_(4, 6) CE_(5, 7) CE_(1, 2) CE_(5, 6)  // Batcher's 8-sort
  CE_(0, 4) CE_(1, 5) CE_(2, 6) CE_(3, 7) CE_(2, 4) CE_(3, 5) CE_(1, 2) CE_(3, 4) CE_(5, 6)
  int id = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int kh = static_cast<int>(k[0] >> 32), m = __reduce_max_sync(F_, kh);
    const int wl = __ffs(__ballot_sync(F_, kh == m)) - 1;
    const int ew = __shfl_sync(F_, 255 - static_cast<int>(k[0] & 0xff), wl);
    id = lane == i ? ew : id;
    const bool pop = lane == wl;
#pragma unroll
    for (int j = 0; j < 7; ++j) k[j] = pop ? k[j + 1] : k[j];
    k[7] = pop ? static_cast<i64>(0x8000000000000000ull) : k[7];
  }
  __syncwarp();
  const float w = lane < 8 ? sc[id] : 0.f;
  float tot = 0.f, f;  // 0 + w0 + ... + w7, the control's order
#pragma unroll
  for (int i = 0; i < 8; ++i) tot = r136_add(tot, __shfl_sync(F_, w, i));
  asm("add.rn.f32 %1,%1,0f26901D7D;\n\tdiv.full.f32 %0,0f3F800000,%1;" : "=f"(f), "+f"(tot));
  if (lane < 8) {
    asm("mul.rn.f32 %0,%0,%1;" : "+f"(f) : "f"(w));
    weight[t * 8 + lane] = f;
    ids[t * 8 + lane] = id;
  }
}
void r136_route(torch::Tensor both, int64_t stride, torch::Tensor bias, torch::Tensor weight, torch::Tensor ids) {
  TORCH_CHECK(both.dtype() == torch::kFloat32 && bias.numel() == 256 && stride % 4 == 0 && both.stride(1) == 1);
  r136_route_k<<<weight.size(0), 32, 0, at::cuda::getCurrentCUDAStream()>>>(both.data_ptr<float>(), static_cast<int>(stride),
      bias.data_ptr<float>(), weight.data_ptr<float>(), ids.data_ptr<int>());
}
"""
_r136_box = {}


def _r136_build():
    try:
        _r136_box["ext"] = load_inline(
            name="r136_route_" + hashlib.sha256(R136_ROUTE_CUDA.encode()).hexdigest()[:12],
            cpp_sources="#include <torch/extension.h>\nvoid r136_route(torch::Tensor, int64_t, torch::Tensor, torch::Tensor, torch::Tensor);",
            cuda_sources=R136_ROUTE_CUDA, functions=["r136_route"], with_cuda=True, verbose=False,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    except Exception as exc:  # noqa: BLE001
        _r136_box["err"] = repr(exc)[-200:]


def _r136_prepare(state):
    ext, rt, dev = _r136_box.get("ext"), state["routing"], state["router"].device
    if ext is None or (rt.route_scale, rt.router_output_multiplier, rt.router_score_division_eps) != (1.0, 0.1767766952966369, 1e-15):
        print("R136_ROUTE off: " + _r136_box.get("err", "constants"), flush=True)
        return None
    g = torch.Generator(device=dev).manual_seed(136)
    rows = []
    for t in (64, 128, 256, 384):  # random logits (lo ~ 2^-9 hi); negative keys
        m = torch.randn((t, 512), generator=g, device=dev) * 2.0
        m[:, 256:] *= 2.0 ** -9
        rows += [(m, rt.expert_bias), (m, torch.randn(256, generator=g, device=dev) * 0.3 - 1.5)]
    m = torch.randn((256, 512), generator=g, device=dev) * 2.0
    m[:, 256:] = 0
    b = torch.randn(256, generator=g, device=dev) * 0.02
    for c, d in ((5, 7), (77, 200), (8, 9), (0, 255), (31, 32)):  # exact key ties: equal logits and biases
        m[:, c] += 6.0
        m[:, d], b[d] = m[:, c], b[c]
    rows.append((m.clone(), b))
    m[:64, :256] = 0.37  # every key equal
    m[64:128, :256] = torch.where(m[64:128, :256] > 0, 300.0, -300.0)  # scores exactly 0 / 1
    m[128:192, :256] = -470.0 - 32.0 * torch.rand((64, 256), generator=g, device=dev)  # div.full's range edge
    m[192:, :256] = torch.where(m[192:, :256].abs() > 2.5, m[192:, :256] * float("inf"), m[192:, :256])  # +-inf
    rows.append((m, torch.full((256,), 0.01, device=dev)))
    try:
        for m, b in rows:
            t = m.shape[0]
            w = torch.empty((2, t, 8), device=dev)
            i = torch.empty((2, t, 8), dtype=torch.int32, device=dev)
            _r75_hilo_route[(t,)](m, b, w[0], i[0], 256, rt.router_output_multiplier, rt.route_scale,
                                  rt.router_score_division_eps, num_warps=1, enable_fp_fusion=False)
            ext.r136_route(m, 512, b, w[1], i[1])
            if not (torch.equal(i[0], i[1]) and torch.equal(w[0].view(torch.int32), w[1].view(torch.int32))):
                raise RuntimeError("differs from _r75_hilo_route")
    except Exception as exc:  # noqa: BLE001
        print("R136_ROUTE off: " + repr(exc)[-200:], flush=True)
        return None
    print("R136_ROUTE on: bit-identical on %d proof rows" % sum(m.shape[0] for m, _ in rows), flush=True)
    return ext


R171_ROUTE_CUDA = r"""
// r171: the 1-8 token routing tail as one warp per token (replaces the 4-warp Triton _reduce_route_r55 with
// FAST, EARLY, PDL, MARK, FCTA 256): bit for bit the control's arithmetic, without its ~28 CTA barriers.
//   logits[e] = the 16 split partials P[s][t][e] folded in the order of the running Triton's reduction, which
//     prepare() proves (the [16, 256] tile sits in warps [2, 2], so a thread holds the 8 splits of one parity):
//     ORDER 2 (Triton 3.8, the judge's): per parity a pairwise tree ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
//       over its splits a_i = 2i + parity, then even + odd;
//     ORDER 1 (Triton 3.7): per parity the splits in order, then even + odd;
//     ORDER 0: all 16 in order (an unspecialized build's layout).
//   score = 1 / (1 + 2^((0 - logits * MULT) * log2 e))  (mul.rn, sub.rn, mul.rn, ex2.approx, add.rn, div.full)
//   key = score + bias, picked by (order-preserving key bits << 32 | 255 - e): the highest key, the lowest expert
//     on equal keys (r136's lane-sorted heads + 8 redux.sync.max rounds)
//   weight_i = score_i * (SCALE / (0 + w_0 + ... + w_7 + EPS))  (pick-order sum, add.rn, div.full, mul.rn)
// Then the r55 publication, less its fence.acq_rel (r261mf): the per-call ticket; the last token's warp publishes
// READY = c / FCTA * FCTA + FCTA (c = COUNTER read with acquire before the grid wait) and resets the ticket.
// P is NOT __restrict__: the router grid writes it while this PDL secondary is already resident, so its loads must
// stay coherent ones after the grid wait (a read-only LDG.CONSTANT served stale partials in a CUDA graph on Thor).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define R171_F 0xffffffffu
typedef long long r171_i64;
__device__ __forceinline__ float r171_add(float a, float b) { float c; asm("add.rn.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b)); return c; }
__device__ __forceinline__ float r171_mul(float a, float b) { float c; asm("mul.rn.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b)); return c; }
#define R171_CE(a, b) { const r171_i64 x_ = k[a] > k[b] ? k[a] : k[b], y_ = k[a] > k[b] ? k[b] : k[a]; k[a] = x_; k[b] = y_; }

// r261mf (moe_fused-071, S8 = moe_fused-032 re-gated): minBlocks 1. With __launch_bounds__(32) alone ptxas budgets
// 72 registers and issues the 32 partial LDG.128 in ~5 dependent batches (the fold's adds free registers for the next)
// and the bias after them; at minBlocks 1 all 34 loads are in flight at once (~160 registers, no spills): one L2
// round trip before the fold. Same instructions, fold order and publication, bit-identical. 032 read verify 1 +0.11%
// while the T <= 8 pooler still co-bound the MoE start; since r261pg-055's W12 decoder that pooler ends earlier, so
// route8's span is verify 1's critical path (r280's junction model: S8 pays once the pooler side is faster).
template <int ORDER>
__global__ void __launch_bounds__(32, 1) r171_route8(const float* P, const float* __restrict__ bias,
    float* __restrict__ weight, int* __restrict__ ids, unsigned long long* ready, const unsigned long long* counter,
    int* ticket, int T, float mult, float scale, float eps, unsigned long long fcta, int pdl) {
  __shared__ __align__(16) float sc[256];
  const int lane = threadIdx.x, t = blockIdx.x, e0 = lane * 8;
  // EARLY (as the control): the immutable bias and this call's counter base, before the grid dependency wait.
  float b[8];
  *reinterpret_cast<float4*>(b) = *reinterpret_cast<const float4*>(bias + e0);
  *reinterpret_cast<float4*>(b + 4) = *reinterpret_cast<const float4*>(bias + e0 + 4);
  unsigned long long c = 0;
  if (lane == 0) asm volatile("ld.global.gpu.acquire.b64 %0, [%1];" : "=l"(c) : "l"(counter) : "memory");
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const float* row = P + static_cast<size_t>(t) * 256 + e0;
  const size_t step = static_cast<size_t>(T) * 256;
  float x[8], o[8];
  float4 q0 = *reinterpret_cast<const float4*>(row), q1 = *reinterpret_cast<const float4*>(row + 4);
  x[0] = q0.x; x[1] = q0.y; x[2] = q0.z; x[3] = q0.w; x[4] = q1.x; x[5] = q1.y; x[6] = q1.z; x[7] = q1.w;
  if constexpr (ORDER == 0) {
#pragma unroll
    for (int s = 1; s < 16; ++s) {
      const float4 a = *reinterpret_cast<const float4*>(row + s * step), d = *reinterpret_cast<const float4*>(row + s * step + 4);
      x[0] = r171_add(x[0], a.x); x[1] = r171_add(x[1], a.y); x[2] = r171_add(x[2], a.z); x[3] = r171_add(x[3], a.w);
      x[4] = r171_add(x[4], d.x); x[5] = r171_add(x[5], d.y); x[6] = r171_add(x[6], d.z); x[7] = r171_add(x[7], d.w);
    }
  } else if constexpr (ORDER == 2) {
    float a[16][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[0][j] = x[j];
#pragma unroll
    for (int s = 1; s < 16; ++s) {
      const float4 u = *reinterpret_cast<const float4*>(row + s * step), d = *reinterpret_cast<const float4*>(row + s * step + 4);
      a[s][0] = u.x; a[s][1] = u.y; a[s][2] = u.z; a[s][3] = u.w; a[s][4] = d.x; a[s][5] = d.y; a[s][6] = d.z; a[s][7] = d.w;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float t[2];
#pragma unroll
      for (int par = 0; par < 2; ++par)
        t[par] = r171_add(r171_add(r171_add(a[par][j], a[par + 2][j]), r171_add(a[par + 4][j], a[par + 6][j])),
                          r171_add(r171_add(a[par + 8][j], a[par + 10][j]), r171_add(a[par + 12][j], a[par + 14][j])));
      x[j] = r171_add(t[0], t[1]);
    }
  } else {
    q0 = *reinterpret_cast<const float4*>(row + step); q1 = *reinterpret_cast<const float4*>(row + step + 4);
    o[0] = q0.x; o[1] = q0.y; o[2] = q0.z; o[3] = q0.w; o[4] = q1.x; o[5] = q1.y; o[6] = q1.z; o[7] = q1.w;
#pragma unroll
    for (int s = 2; s < 16; ++s) {
      const float4 a = *reinterpret_cast<const float4*>(row + s * step), d = *reinterpret_cast<const float4*>(row + s * step + 4);
      float* acc = (s & 1) ? o : x;
      acc[0] = r171_add(acc[0], a.x); acc[1] = r171_add(acc[1], a.y); acc[2] = r171_add(acc[2], a.z); acc[3] = r171_add(acc[3], a.w);
      acc[4] = r171_add(acc[4], d.x); acc[5] = r171_add(acc[5], d.y); acc[6] = r171_add(acc[6], d.z); acc[7] = r171_add(acc[7], d.w);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = r171_add(x[j], o[j]);
  }
  float s8[8];
  r171_i64 k[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = r171_mul(x[j], mult);
    asm("sub.rn.f32 %0,0f00000000,%0;\n\tmul.rn.f32 %0,%0,0f3FB8AA3B;\n\tex2.approx.f32 %0,%0;\n\t"
        "add.rn.f32 %0,%0,0f3F800000;\n\tdiv.full.f32 %0,0f3F800000,%0;" : "+f"(v));
    s8[j] = v;
    const int kb = __float_as_int(r171_add(v, b[j]));
    k[j] = static_cast<r171_i64>((static_cast<unsigned long long>(static_cast<unsigned>(kb ^ ((kb >> 31) & 0x7fffffff))) << 32)
                                 | static_cast<unsigned>(255 - e0 - j));
  }
  *reinterpret_cast<float4*>(sc + e0) = *reinterpret_cast<float4*>(s8);
  *reinterpret_cast<float4*>(sc + e0 + 4) = *reinterpret_cast<float4*>(s8 + 4);
  R171_CE(0, 1) R171_CE(2, 3) R171_CE(4, 5) R171_CE(6, 7) R171_CE(0, 2) R171_CE(1, 3) R171_CE(4, 6) R171_CE(5, 7)
  R171_CE(1, 2) R171_CE(5, 6) R171_CE(0, 4) R171_CE(1, 5) R171_CE(2, 6) R171_CE(3, 7) R171_CE(2, 4) R171_CE(3, 5)
  R171_CE(1, 2) R171_CE(3, 4) R171_CE(5, 6)
  int id = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int kh = static_cast<int>(k[0] >> 32), m = __reduce_max_sync(R171_F, kh);
    const int wl = __ffs(__ballot_sync(R171_F, kh == m)) - 1;
    const int ew = __shfl_sync(R171_F, 255 - static_cast<int>(k[0] & 0xff), wl);
    id = lane == i ? ew : id;
    const bool pop = lane == wl;
#pragma unroll
    for (int j = 0; j < 7; ++j) k[j] = pop ? k[j + 1] : k[j];
    k[7] = pop ? static_cast<r171_i64>(0x8000000000000000ull) : k[7];
  }
  __syncwarp();
  const float w = lane < 8 ? sc[id] : 0.f;
  float tot = 0.f, f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot = r171_add(tot, __shfl_sync(R171_F, w, i));
  tot = r171_add(tot, eps);
  asm("div.full.f32 %0,%1,%2;" : "=f"(f) : "f"(scale), "f"(tot));
  if (lane < 8) {
    weight[t * 8 + lane] = r171_mul(w, f);
    ids[t * 8 + lane] = id;
  }
  // r261mf (moe_fused-029 = -024's fence drop + -027's T <= 16 trigger): no fence.acq_rel before the ticket (r253
  // HRELR's form): __syncwarp orders lanes 1-7's stores before lane 0, whose acq_rel ticket add is a release
  // cumulative over them (one gpu-scope MEMBAR group fewer per warp)
  __syncwarp();
  if (lane == 0) {
    int tk;
    asm volatile("atom.global.gpu.acq_rel.add.u32 %0, [%1], 1;" : "=r"(tk) : "l"(ticket) : "memory");
    if (tk == T - 1) {
      // r261mf (2-8 tokens, verify 1): the fused MoE is this grid's PDL dependent (r218's edge map). Every other CTA
      // has taken its ticket and exits, so trigger here: the MoE launches while READY's release and the ticket reset
      // drain instead of after this grid completes. Its CTAs spin on route_ready (acquire) as before; READY lands
      // ~0.3 us after this, well inside their launch latency. No data rides the trigger.
      // r261mf (moe_fused-027): also at 16 tokens (decode 16, route8 since moe_fused-012); moe_fused-026 / -027
      // measured decode 16 +0.21 / +0.24% with the trigger there; 32 tokens (decode 32, beside the skinny pooler)
      // stays untriggered (-026).
      if (T <= 16) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      unsigned long long old;
      const unsigned long long next = c / fcta * fcta + fcta;
      asm volatile("atom.global.gpu.release.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(ready), "l"(next) : "memory");
      int o2;
      asm volatile("atom.global.gpu.relaxed.exch.b32 %0, [%1], 0;" : "=r"(o2) : "l"(ticket) : "memory");
    }
  }
}

void r171_route(torch::Tensor partial, torch::Tensor bias, torch::Tensor weight, torch::Tensor ids, torch::Tensor ready,
                torch::Tensor counter, torch::Tensor ticket, double mult, double scale, double eps, int64_t fcta,
                int64_t order, bool pdl) {
  const int T = static_cast<int>(partial.size(1));
  TORCH_CHECK(partial.dtype() == torch::kFloat32 && partial.size(0) == 16 && partial.size(2) == 256 && partial.is_contiguous()
              && T >= 1 && T <= 32 && bias.numel() == 256, "r171_route: [16, T <= 32, 256] FP32 partials");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(T);
  cfg.blockDim = dim3(32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  auto fn = order == 0 ? r171_route8<0> : order == 1 ? r171_route8<1> : r171_route8<2>;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, partial.data_ptr<float>(), bias.data_ptr<float>(), weight.data_ptr<float>(),
                                    ids.data_ptr<int>(), reinterpret_cast<unsigned long long*>(ready.data_ptr()),
                                    reinterpret_cast<const unsigned long long*>(counter.data_ptr()), ticket.data_ptr<int>(), T,
                                    static_cast<float>(mult), static_cast<float>(scale), static_cast<float>(eps),
                                    static_cast<unsigned long long>(fcta), pdl ? 1 : 0));
}
"""


# r171: the 2-8 token routing tail as one CUDA warp per token (R171_ROUTE_CUDA below), replacing the 4-warp Triton
# _reduce_route_r55 (FAST, EARLY, PDL, MARK, FCTA 256: 7.5 us standalone on the H200, ~28 CTA barriers) bit for bit:
# the same split fold, score, key, pick and weight instructions and the same READY / ticket publication. prepare()
# runs both on adversarial partials and on graph replays of the router chain and turns it on only if ids, weight bits,
# READY and the ticket reset all agree, choosing the fold order that matches this machine's Triton build (ORDER 2:
# Triton 3.8's per-parity pairwise trees; ORDER 1: Triton 3.7's per-parity sums in order; ORDER 0: all 16 in order);
# otherwise the Triton reduce stays (R171_ROUTE off).
_r171_route_box = {}


def _r171_route_build():
    try:
        _r171_route_box["ext"] = load_inline(
            name="r171_route_" + hashlib.sha256(R171_ROUTE_CUDA.encode()).hexdigest()[:12],
            cpp_sources="#include <torch/extension.h>\nvoid r171_route(torch::Tensor, torch::Tensor, torch::Tensor, "
                        "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, double, int64_t, "
                        "int64_t, bool);",
            cuda_sources=R171_ROUTE_CUDA, functions=["r171_route"], with_cuda=True, verbose=False,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    except Exception as exc:  # noqa: BLE001
        _r171_route_box["err"] = repr(exc)[-200:]


def _r171_route_prepare(state):
    ext, rt, dev = _r171_route_box.get("ext"), state["routing"], state["router"].device
    if ext is None:
        print("R171_ROUTE off: " + _r171_route_box.get("err", "no extension"), flush=True)
        return None
    consts = (rt.router_output_multiplier, rt.route_scale, rt.router_score_division_eps)
    g = torch.Generator(device=dev).manual_seed(171)

    def make_cases(ts, g):
        cases = []
        for t in ts:
            for kind in range(8):
                p = torch.randn((16, t, 256), generator=g, device=dev)
                b = rt.expert_bias if kind < 2 else torch.randn(256, generator=g, device=dev) * (0.3 if kind == 2 else 0.01)
                if kind == 1:
                    p = p * torch.exp(torch.randn((16, t, 256), generator=g, device=dev) * 3)  # wide partial magnitudes
                elif kind == 3:  # exact key ties: equal logits and biases on expert pairs
                    p[:, :, 1::2] = p[:, :, 0::2]
                    b = b.clone()
                    b[1::2] = b[0::2]
                elif kind == 4:
                    p = p * 1e-6
                elif kind == 5:  # integer partials, zero bias: many equal logits
                    p, b = p.round(), torch.zeros(256, device=dev)
                elif kind == 6:
                    p = p * 1e3  # scores saturating at 0 / 1, div.full's range edge
                elif kind == 7:
                    p = torch.full((16, t, 256), 0.37, device=dev)  # every key equal
                cases.append((p.contiguous(), b.contiguous()))
        return cases
    cases = make_cases((2, 7, 8), g)

    def run(fn, p, b):
        t = p.shape[1]
        w = torch.empty((t, 8), device=dev)
        i = torch.empty((t, 8), dtype=torch.int32, device=dev)
        ready = torch.zeros(1, dtype=torch.int64, device=dev)
        counter = torch.full((1,), 3 * 256 + 17, dtype=torch.int64, device=dev)
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        fn(p, b, w, i, ready, counter, ticket)
        return w, i, ready, ticket

    def tri(p, b, w, i, ready, counter, ticket):
        _reduce_route_r55[(p.shape[1],)](p, b, w, i, ready, counter, ticket, p.shape[1], 256, 16, *consts, PDL=True,
                                         MARK=True, FCTA=256, FAST=True, EARLY=True, num_warps=4,
                                         enable_fp_fusion=False, launch_pdl=True)

    def agree(r, c):
        return (torch.equal(r[1], c[1]) and torch.equal(r[0].view(torch.int32), c[0].view(torch.int32))
                and torch.equal(r[2], c[2]) and torch.equal(r[3], c[3]))
    try:
        refs = [run(tri, p, b) for p, b in cases]
        for order in (2, 1, 0):
            same = True
            for (p, b), r in zip(cases, refs):
                c = run(lambda *a: ext.r171_route(*a, *consts, 256, order, True), p, b)
                if not agree(r, c):
                    same = False
                    break
            if same:
                bad = _r171_route_chain(state, ext, tri, consts, order, g)
                if bad:
                    print("R171_ROUTE off: the graph chain differs on %d of 8 replays" % bad, flush=True)
                    return None
                print("R171_ROUTE on: order %d, bit-identical on %d proof rows and 8 graph replays of the router chain (%s)" % (
                    order, sum(p.shape[1] for p, _ in cases), consts), flush=True)
                # r261mf: decode 16's tail (the same Triton call at T = 16 in _r75_routes), proven on its own cases with
                # this order; a miss or an error keeps the Triton reduce at 16 tokens and the CUDA tail at 2-8.
                try:
                    wide = [agree(run(tri, p, b), run(lambda *a: ext.r171_route(*a, *consts, 256, order, True), p, b))
                            for p, b in make_cases((16, 16), torch.Generator(device=dev).manual_seed(261))]
                    state["r261mf_route16"] = all(wide)
                    print("R261MF_ROUTE16 %s: order %d, bit-identical on %d of %d 16-token cases" % (
                        "on" if all(wide) else "off", order, sum(wide), len(wide)), flush=True)
                except Exception as exc:  # noqa: BLE001
                    state["r261mf_route16"] = False
                    print("R261MF_ROUTE16 off: " + repr(exc)[-200:], flush=True)
                # r261mf: decode 32's tail, proven against the exact Triton call _router_routes makes at T = 32 (EARLY
                # off, the R55_* flags, FCTA R261MF_FCTA) on its own cases with this order; a miss keeps that reduce.
                try:
                    def tri32(p, b, w, i, ready, counter, ticket):
                        _reduce_route_r55[(p.shape[1],)](p, b, w, i, ready, counter, ticket, p.shape[1], 256, 16, *consts,
                                                         PDL=bool(R55_ROUTE_PDL), MARK=bool(R55_ROUTE_MARK),
                                                         FCTA=R261MF_FCTA, FAST=bool(R55_ROUTE_FAST),
                                                         num_warps=R55_ROUTE_WARPS, enable_fp_fusion=False,
                                                         launch_pdl=bool(R55_ROUTE_PDL))
                    wide = [agree(run(tri32, p, b), run(lambda *a: ext.r171_route(*a, *consts, R261MF_FCTA, order, True), p, b))
                            for p, b in make_cases((32, 32), torch.Generator(device=dev).manual_seed(262))]
                    state["r261mf_route32"] = (all(wide) and bool(R55_ROUTE_PDL) and bool(R55_ROUTE_MARK)
                                               and R55_ROUTER_SPLIT == 16 and R55_ROUTE_LO <= 32)
                    print("R261MF_ROUTE32 %s: order %d, bit-identical on %d of %d 32-token cases" % (
                        "on" if state["r261mf_route32"] else "off", order, sum(wide), len(wide)), flush=True)
                except Exception as exc:  # noqa: BLE001
                    state["r261mf_route32"] = False
                    print("R261MF_ROUTE32 off: " + repr(exc)[-200:], flush=True)
                return order
    except Exception as exc:  # noqa: BLE001
        print("R171_ROUTE off: " + repr(exc)[-200:], flush=True)
        return None
    print("R171_ROUTE off: no fold order matches the Triton reduce", flush=True)
    return None


def _r171_route_chain(state, ext, tri, consts, order, g):
    """The router GEMV (TRIGGER) -> its PDL secondary, captured in a CUDA graph and replayed on fresh inputs, the tail
    against the Triton reduce (ids, weight bits, READY, ticket): the in-chain race an eager proof cannot see."""
    rt, w_r = state["routing"], state["router"]
    n, k = w_r.shape
    dev = w_r.device
    x = torch.zeros((8, k), dtype=torch.bfloat16, device=dev)  # rhv: the BF16 ffn_input the 2-8-token router reads
    sides = []
    for use in (False, True):
        bufs = (torch.empty((16, 8, n), device=dev), torch.empty((8, 8), device=dev),
                torch.empty((8, 8), dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int64, device=dev),
                torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int32, device=dev))

        def body(use=use, bufs=bufs):
            p, w, i, ready, counter, ticket = bufs
            # rhv: _router_routes' exact 8-token router call (block_m 16, split 16, BLOCK_K 128, 4 warps, TRIGGER)
            _router_split_k[(1, n // 32, 16)](x, state["router_tiles"], p, 8, n, k, x.stride(0), x.stride(1),
                                              SPLIT_K=16, BLOCK_M=16, BLOCK_N=32, BLOCK_K=128, num_warps=4,
                                              num_stages=RHV_ROUTER8_STAGES, TRIGGER=True)
            if use:
                ext.r171_route(p, rt.expert_bias, w, i, ready, counter, ticket, *consts, 256, order, True)
            else:
                tri(p, rt.expert_bias, w, i, ready, counter, ticket)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        sides.append((graph, bufs))
    bad = 0
    for _ in range(8):
        x.normal_(generator=g)
        got = []
        for graph, (_, w, i, ready, _, ticket) in sides:
            graph.replay()
            got.append((w.view(torch.int32).clone(), i.clone(), ready.clone(), ticket.clone()))
        bad += not all(torch.equal(a, b) for a, b in zip(*got))
    torch.cuda.synchronize()
    return bad


def _r261mf_route1_prepare(state):
    """I-mf-0178: prove route8 against SGLang at T=1; retain only the zero-split workspace."""
    rt, router = state["routing"], state["router"]
    order = state.get("r171_route")
    if order is None: return None
    ext = _r171_route_box["ext"]
    consts = (rt.router_output_multiplier, rt.route_scale, rt.router_score_division_eps)
    n, k = router.shape
    dev = router.device
    try:
        p = torch.zeros((16, 1, n), dtype=torch.float32, device=dev)
        w = torch.empty((1, 8), device=dev)
        ids = torch.empty((1, 8), dtype=torch.int32, device=dev)
        ready, counter = (torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(2))
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        x, logits = (torch.empty((1, k), device=dev), torch.empty((1, n), device=dev))
        g = torch.Generator(device=dev).manual_seed(261174)
        def same(lg):
            rw, ri = rt(None, lg, TOP_K, True)
            return (ri.dtype == ids.dtype and rw.dtype == w.dtype and torch.equal(ri, ids)
                    and torch.equal(rw.contiguous().view(torch.int32), w.view(torch.int32)))
        for kind in range(8):
            p[0].normal_(generator=g)
            if kind == 1: p[0].mul_(torch.exp(torch.randn((1, n), generator=g, device=dev) * 3))
            elif kind == 2: p[0].mul_(1e-6)
            elif kind == 3: p[0].mul_(1e3)
            elif kind == 4: p[0].round_()
            elif kind == 5: p[0].fill_(0.37)
            elif kind == 6: p[0, :, 1::2] = p[0, :, 0::2]
            elif kind == 7: p[0].zero_(); p[0, :, 1::2] = -0.0
            ext.r171_route(p, rt.expert_bias, w, ids, ready, counter, ticket, *consts, R261MF_FCTA, order, False)
            if not same(p[0]): raise ValueError("SGLang logits proof differs")
        def body():
            _router_gemv_fp32[(n,)](x, router, p, n, k, BLOCK_K=triton.next_power_of_2(k), num_warps=4, TRIGGER=True)
            ext.r171_route(p, rt.expert_bias, w, ids, ready, counter, ticket, *consts, R261MF_FCTA, order, True)
        x.zero_()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): body()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): body()
        for j in range(8):
            x.normal_(generator=g)
            c = (0, 17, 3 * R261MF_FCTA + 17, (1 << 32) + 17)[j % 4]
            counter.fill_(c); graph.replay()
            _router_gemv_fp32[(n,)](x, router, logits, n, k, BLOCK_K=triton.next_power_of_2(k), num_warps=4)
            if not (same(logits) and torch.equal(ready, torch.full_like(ready, c // R261MF_FCTA * R261MF_FCTA + R261MF_FCTA))
                    and torch.equal(ticket, torch.zeros_like(ticket))): raise ValueError("graph chain proof differs")
        p.zero_()  # Splits 1..15 are immutable +0; split 0 is overwritten inside every timed call.
        print("R261MF_ROUTE1 on: SGLang ids/weight bits, signed zeros, and 8 fresh graph replays agree", flush=True)
        return p
    except Exception as exc:  # noqa: BLE001 - only decode 1 falls back on a proof failure
        print("R261MF_ROUTE1 off: " + repr(exc)[-200:], flush=True)
        return None


def _r171_route_tail(partial, state, weights, ids):
    """The CUDA tail when proven (state["r171_route"] = its fold order); False keeps the Triton reduce."""
    order = state.get("r171_route")
    if order is None or not (partial.shape[1] <= 8 or (partial.shape[1] == 16 and state.get("r261mf_route16"))
                             or (partial.shape[1] == 32 and state.get("r261mf_route32"))):
        return False
    routing, moe = state["routing"], state["moe"]
    _r171_route_box["ext"].r171_route(partial, routing.expert_bias, weights, ids, moe["route_ready"], moe["counter"],
                                      state["r55_ticket"], routing.router_output_multiplier, routing.route_scale,
                                      routing.router_score_division_eps, R261MF_FCTA, order, True)
    return True


def _router_routes(ffn_input, router_input, state, tokens):
    n, k = state["router"].shape
    out = torch.empty((tokens, n), dtype=torch.float32, device=ffn_input.device)
    if tokens == 1:
        partial = state.get("r261mf_route1")
        if partial is not None:
            _router_gemv_fp32[(n,)](router_input, state["router"], partial, n, k,
                                    BLOCK_K=triton.next_power_of_2(k), num_warps=4, TRIGGER=True)
            return _r75_routes(partial, state)
        _router_gemv_fp32[(n,)](router_input, state["router"], out, n, k, BLOCK_K=triton.next_power_of_2(k),
                                num_warps=4)
    elif tokens >= ROUTER_CUBLAS_MIN_TOKENS:
        both = torch.mm(ffn_input, state["router_hilo"].t(), out_dtype=torch.float32)  # [tokens, 2n]: hi | lo
        routing = state["routing"]
        weights = torch.empty((tokens, 8), dtype=torch.float32, device=both.device)
        ids = torch.empty((tokens, 8), dtype=torch.int32, device=both.device)
        if state.get("r136") is not None:  # r136 (r168 R): the CUDA route, proven bit-identical in prepare()
            state["r136"].r136_route(both, 2 * n, routing.expert_bias, weights, ids)
            return weights, ids
        _r75_hilo_route[(tokens,)](both, routing.expert_bias, weights, ids, n,
                                   routing.router_output_multiplier, routing.route_scale,
                                   routing.router_score_division_eps,
                                   num_warps=1, enable_fp_fusion=False)
        return weights, ids
    else:  # 2-63 tokens; rhv: 2-8 too (BF16 hi + lo, FP32 accumulation, as SGLang above 8 tokens)
        block_m = min(256, max(16, triton.next_power_of_2(tokens)))
        split_k = R55_ROUTER_SPLIT if R55_ROUTE_LO <= tokens <= 32 else 16
        partial = torch.empty((split_k, tokens, n), dtype=torch.float32, device=ffn_input.device)
        _router_split_k[(triton.cdiv(tokens, block_m), n // 32, split_k)](
            ffn_input, state["router_tiles"], partial, tokens, n, k, ffn_input.stride(0), ffn_input.stride(1),
            SPLIT_K=split_k, BLOCK_M=block_m, BLOCK_N=32,
            BLOCK_K=(R55_ROUTER_BK if R55_ROUTE_LO <= tokens <= 32 else (128 if block_m == 16 else 256)) if block_m <= 32 else 128,  # r168 (cB)
            num_warps=8 if block_m >= 64 else 4,
            num_stages=R261MF_ROUTER32_STAGES if tokens == 32 else (RHV_ROUTER8_STAGES if tokens <= 8 else 2),  # r261mf, rhv
            TRIGGER=(tokens <= R75_ROUTE_MAX) or (R55_ROUTE_PDL and R55_ROUTE_LO <= tokens <= 32))
        if tokens <= R75_ROUTE_MAX:
            return _r75_routes(partial, state)
        if R55_ROUTE_LO <= tokens <= 32:
            routing, moe = state["routing"], state["moe"]
            weights = torch.empty((tokens, 8), dtype=torch.float32, device=partial.device)
            ids = torch.empty((tokens, 8), dtype=torch.int32, device=partial.device)
            if _r171_route_tail(partial, state, weights, ids):  # r261mf: the CUDA tail at 32 tokens, proven at prepare
                return weights, ids
            _reduce_route_r55[(tokens,)](partial, routing.expert_bias, weights, ids, moe["route_ready"],
                                         moe["counter"], state["r55_ticket"], tokens, n, split_k,
                                         routing.router_output_multiplier, routing.route_scale,
                                         routing.router_score_division_eps, PDL=bool(R55_ROUTE_PDL),
                                         MARK=bool(R55_ROUTE_MARK), FCTA=R261MF_FCTA, FAST=bool(R55_ROUTE_FAST),
                                         num_warps=R55_ROUTE_WARPS,
                                         enable_fp_fusion=False, launch_pdl=bool(R55_ROUTE_PDL))
            return weights, ids
        return reduce_route(partial, state["routing"], 4)
    return state["routing"](None, out, TOP_K, True)

def _gemm(x, w, r30=None, layer=None):
    if r30 is not None:
        out=_r30_project(x,r30,layer,w.shape[0])
        if out is not None:return out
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


def _build_in_thread(fn):
    """Start one extension build in a thread (nvcc runs in a subprocess, so builds overlap); join() re-raises."""
    import threading
    box = {}

    def run():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on join
            box["exc"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()

    def join():
        t.join()
        if "exc" in box:
            raise box["exc"]
    return join


def prepare(weights):
    prepare_start = time.perf_counter()
    # The retile (~115 s) and attention builds overlap the weight preparation and the MoE build (dl_v37). Every exit
    # path drains both build threads; the first error is the one raised.
    joins = [_build_in_thread(_attn_ext), _build_in_thread(_w12_ext), _build_in_thread(_w12t_ext),
             _build_in_thread(_r86_build),  # r86: never raises; a failed build keeps the control's paths
             _build_in_thread(_r125_ext),  # r125: the boundary kernel (a failed build raises, like the others)
             _build_in_thread(_vjx_build),  # r161: never raises; a failed build keeps K16's attention
             _build_in_thread(_r136_build),  # r136 (r168 R): never raises; a failed build keeps the Triton route
             _build_in_thread(_r171_route_build),  # r171: never raises; a failed build keeps the Triton reduce
             _build_in_thread(_r224_build)]  # r267: never raises; a failed build keeps the skinny
    try:
        state = _prepare_main(weights)
    except BaseException:
        for join in joins:
            try:
                join()
            except BaseException:  # noqa: BLE001 - the main thread's error wins
                pass
        raise
    errors = []
    for join in joins:
        try:
            join()
        except BaseException as exc:  # noqa: BLE001 - drain both before raising
            errors.append(exc)
    if errors:
        raise errors[0]
    state["r86"] = _r86_prepare(state)  # r86: pins proven against FP64 in place, else None
    state["r136"] = _r136_prepare(state)  # r136 (r168 R): the CUDA route if proven bit-identical, else None
    state["r171_route"] = _r171_route_prepare(state)  # r171: the CUDA tail's fold order if proven, else None
    _vjx_prepare(weights["qkv_gate"].device)  # r161: slots, counters, out buffers, RoPE tables; before any capture
    # 12-bit projection streams: packed, then proven bit-exact through the kernel's own decode path; a matrix that
    # does not fit the window (or fails the proof) keeps its BF16 path.
    state["w12"], report = w12_prepare(state["dense"])
    state["w12t"], report_t = w12t_prepare(state["dense"])
    state["r93"] = _r93_prepare(state["dense"])
    state["r30"]["r93"] = state["r93"]
    state["r99b"] = _r99b_prepare(state)
    state["r30"]["_r99b"] = state["r99b"]
    state["r234"] = _r234_prepare(state)
    state["r30"]["_r234"] = state["r234"]
    state["r30"]["_r150"] = _r150_prepare(weights)
    state["r30"]["r224"] = _r224_prepare(state)  # r267: the 32-token sk2 pooler proven in place, else None
    state["r30"]["_r245ol"] = _r245_ol_prepare(state)  # r245 O2: None unless bit-identical to the control's o path
    print("R51_W12T " + " ".join(f"{name}:exact={r['exact']},escapes={r['escapes']},base={r['base']}"
                                 for name, r in report_t.items()), flush=True)
    print("R43_W12 " + " ".join(f"{name}:exact={r['exact']},escapes={r['escapes']},base={r['base']}"
                                for name, r in report.items()), flush=True)
    state["r261mf_route1"] = _r261mf_route1_prepare(state)  # Allocate the constant splits after all existing buffers.
    torch.cuda.synchronize()
    print(f"R17B_PREPARE seconds={time.perf_counter() - prepare_start:.3f}", flush=True)
    return state


def _prepare_main(weights):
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
        "router_hi_t": hi.t().contiguous(),
        "router_hilo": torch.cat((hi, lo), dim=0).contiguous(),  # [512, 8192]: one cuBLAS GEMM at 64+ tokens
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "pre_expert_gain": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "moe": _moe_prepare(weights),
        "router_tiles": _router_tiles(router),
        "r55_ticket": torch.zeros(1, dtype=torch.int32, device=device),  # r55: _reduce_route_r55 call ticket (self-resetting)
        "side_stream": torch.cuda.Stream(device, priority=-100),  # clamped to the highest priority
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    _r261mf_prepare_upd1(state)
    del freqs
    # Compile the static twin concurrently with the DYN build and dense
    # setup, while the existing retile/attention build threads run.
    fast = state["moe"]["fast_scales"]
    join_static = _build_in_thread(lambda: _moe_ext_static(fast))
    try:
        _moe_ext(fast)
        state["r30"] = _r30_prepare_dense(state["dense"])
    except BaseException:
        try:
            join_static()
        except BaseException:
            pass
        raise
    join_static()
    # r76 v76b: cache the boundary weights now so the prefetch pointers are stable for the timed path.
    state["attn_boundary"]._ensure_cached_weights(torch.bfloat16)
    state["ffn_boundary"]._ensure_cached_weights(torch.bfloat16)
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


try:  # SGLang's cluster-per-row boundary kernel (muse_spark_v12, the baseline's commit)
    from sglang.kernels.ops.muse_spark_v12.norm_residual import (
        _cluster_num_threads as _r54_ct,
        _cluster_size_for_shape as _boundary_cluster_size,
        fused_norm_residual as _fused_norm_residual,
    )
except ImportError:
    _fused_norm_residual = None
    _r54_ct = None


# r125: SGLang's cluster boundary kernel, copied exactly (same arithmetic and reduction order, so the outputs are
# bit-identical), with the producer-independent loads before griddepcontrol.wait, and the dependents triggered at
# entry from R125_TRIG_MIN_M rows (the pooler then launches and primes while o and the boundary run; below that, the
# early pooler and MoE starve the side-stream router: r125 job 004, verify 1 +6 us per layer).
R125_BND_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace r265a {
constexpr int HID = 8192;
constexpr int R265_DSMEM = 81920;
constexpr unsigned long long R265_ROWS1 = 0ull, R265_ROWS2 = 256ull;
constexpr int R265_XWM = 2;
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ unsigned to_sh(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
  return v;
}
template <int W>
__device__ __forceinline__ float wsumw(float v) {
#pragma unroll
  for (int m = W / 2; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, W);
  return v;
}

template <int N>
__device__ __forceinline__ float vtree(const float* w) {  // the xor butterfly over lanes 0..N-1 (N a power of 2)
  if constexpr (N == 1) {
    return w[0];
  } else {
    float a[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) a[i] = w[i] + w[i + N / 2];
    return vtree<N / 2>(a);
  }
}

struct Params {
  const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* new_stream; float* router;
  const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
  float post_eps, pre_eps;
};

// muse_spark_norm_residual_cluster (SGLang, muse_spark_v12/norm_residual.cuh) for H = 8192, channel-wise gates and a
// pre-norm weight, one 8-element pack per thread. PRE 1: gates and weights load before griddepcontrol.wait; PRE 2:
// the residual stream too (only where it does not come from the PDL chain). The dependents launch at entry.
template <int CL, int NT, int PRE, bool INSCALE, bool ROUTER, bool TRIG>
__global__ void __launch_bounds__(NT) bnd(const __grid_constant__ Params p) {
  static_assert(HID == CL * NT * 8, "one pack per thread");
  constexpr int NW = NT / 32;
  constexpr bool XWB = ((INSCALE ? 2 : 1) & R265_XWM) != 0 && !TRIG;   // r265: this boundary (below R125_TRIG_MIN_M rows) takes the XW exchange
  struct RedC { float warp_sums[4][NW]; alignas(16) float partials[CL][4]; alignas(8) uint64_t barrier; };
  struct RedX { alignas(16) float wpart[CL * NW][4]; alignas(8) uint64_t barrier; };
  using Red = std::conditional_t<XWB, RedX, RedC>;
  __shared__ Red red;
  const int rank = (int)cooperative_groups::this_cluster().block_rank(), row = blockIdx.x / CL, t = threadIdx.x;
  const int idx = (rank * NT + t) * 8;
  const long long e = (long long)row * HID + idx;
  if (t == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(to_sh(&red.barrier)), "r"(1));
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(to_sh(&red.barrier)), "r"(XWB ? CL * NW * 16 : (CL - 1) * 16));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const float4 a0 = *reinterpret_cast<const float4*>(p.alpha + idx), a1 = *reinterpret_cast<const float4*>(p.alpha + idx + 4);
  const float4 b0 = *reinterpret_cast<const float4*>(p.beta + idx), b1 = *reinterpret_cast<const float4*>(p.beta + idx + 4);
  const uint4 rv = *reinterpret_cast<const uint4*>(p.pre_w + idx);
  uint4 pv = make_uint4(0u, 0u, 0u, 0u);
  if (INSCALE) pv = *reinterpret_cast<const uint4*>(p.post_w + idx);
  float4 s0, s1;
  if (PRE >= 2) { s0 = *reinterpret_cast<const float4*>(p.stream + e); s1 = *reinterpret_cast<const float4*>(p.stream + e + 4); }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint4 bv = *reinterpret_cast<const uint4*>(p.branch + e);
  if (PRE < 2) { s0 = *reinterpret_cast<const float4*>(p.stream + e); s1 = *reinterpret_cast<const float4*>(p.stream + e + 4); }
  const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
  const __nv_bfloat16* pp = reinterpret_cast<const __nv_bfloat16*>(&pv);
  const float ss[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  const float aa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float be[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float val[8], res[8], v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = __bfloat162float(bb[i]);
    if (INSCALE) v = bf(v * __bfloat162float(pp[i]));
    val[i] = v;
    res[i] = aa[i] * ss[i];
    const float sc = be[i] * v;
    v0 = fmaf(v, v, v0); v1 = fmaf(res[i], res[i], v1); v2 = fmaf(res[i], sc, v2); v3 = fmaf(sc, sc, v3);
  }
  if (!TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // SGLang's place: after the first pass
  const int lane = t & 31, wi = t >> 5;
  v0 = wsum32(v0); v1 = wsum32(v1); v2 = wsum32(v2); v3 = wsum32(v3);
  if constexpr (XWB) {
  // r265 XW: every warp pushes its four warp sums to every CTA of the cluster (itself included), so no CTA-level
  // smem round precedes the exchange; each thread then forms the CTA sums in the cluster kernel's own order (the
  // second wsum32 over NW warp sums is vtree<NW>), and the same CL-lane tree over the others: bit-identical.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (lane < CL) {
    unsigned rd, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(to_sh(&red.wpart[rank * NW + wi][0])), "r"(lane));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(to_sh(&red.barrier)), "r"(lane));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(rd), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(rb) : "memory");
  }
  {
    unsigned ready = 0;
    while (!ready) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
                   "selp.b32 %0, 1, 0, p;\n\t}" : "=r"(ready) : "r"(to_sh(&red.barrier)) : "memory");
    }
  }
  const int slot = t & (CL - 1);
  float own[4], oth[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float wo[NW], wt[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) { wo[i] = red.wpart[rank * NW + i][k]; wt[i] = red.wpart[slot * NW + i][k]; }
    own[k] = vtree<NW>(wo);
    oth[k] = slot != rank ? vtree<NW>(wt) : 0.0f;
  }
  float t0 = wsumw<CL>(oth[0]), t1 = wsumw<CL>(oth[1]), t2 = wsumw<CL>(oth[2]), t3 = wsumw<CL>(oth[3]);
  v0 = own[0] + t0; v1 = own[1] + t1; v2 = own[2] + t2; v3 = own[3] + t3;
  } else {
  if (lane == 0) { red.warp_sums[0][wi] = v0; red.warp_sums[1][wi] = v1; red.warp_sums[2][wi] = v2; red.warp_sums[3][wi] = v3; }
  __syncthreads();
  v0 = wsum32(lane < NW ? red.warp_sums[0][lane] : 0.0f);
  v1 = wsum32(lane < NW ? red.warp_sums[1][lane] : 0.0f);
  v2 = wsum32(lane < NW ? red.warp_sums[2][lane] : 0.0f);
  v3 = wsum32(lane < NW ? red.warp_sums[3][lane] : 0.0f);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (t < CL && t != rank) {
    unsigned rd, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(to_sh(&red.partials[rank][0])), "r"(t));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(to_sh(&red.barrier)), "r"(t));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(rd), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(rb) : "memory");
  }
  {
    unsigned ready = 0;
    while (!ready) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
                   "selp.b32 %0, 1, 0, p;\n\t}" : "=r"(ready) : "r"(to_sh(&red.barrier)) : "memory");
    }
  }
  const int slot = t & (CL - 1);
  float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
  if (slot != rank) {
    const float4 q = reinterpret_cast<const float4*>(red.partials)[slot];
    t0 = q.x; t1 = q.y; t2 = q.z; t3 = q.w;
  }
  t0 = wsumw<CL>(t0); t1 = wsumw<CL>(t1); t2 = wsumw<CL>(t2); t3 = wsumw<CL>(t3);
  v0 += t0; v1 += t1; v2 += t2; v3 += t3;
  }
  const float post_rstd = rsqrtf(v0 * (1.0f / HID) + p.post_eps);
  const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, v3, 2.0f * v2), v1);
  const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / HID) + p.pre_eps);
  const __nv_bfloat16* rr = reinterpret_cast<const __nv_bfloat16*>(&rv);
  float xo[8], ns[8];
  __align__(16) __nv_bfloat16 ob[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float nb = bf(val[i] * post_rstd);
    ns[i] = fmaf(be[i], nb, res[i]);
    xo[i] = ns[i] * pre_rstd;
    xo[i] *= __bfloat162float(rr[i]);
    ob[i] = __float2bfloat16_rn(xo[i]);
  }
  *reinterpret_cast<uint4*>(p.out + e) = *reinterpret_cast<const uint4*>(ob);
  *reinterpret_cast<float4*>(p.new_stream + e) = make_float4(ns[0], ns[1], ns[2], ns[3]);
  *reinterpret_cast<float4*>(p.new_stream + e + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
  if (ROUTER) {
    *reinterpret_cast<float4*>(p.router + e) = make_float4(xo[0], xo[1], xo[2], xo[3]);
    *reinterpret_cast<float4*>(p.router + e + 4) = make_float4(xo[4], xo[5], xo[6], xo[7]);
  }
}

template <int CL, int NT, int PRE, bool INSCALE, bool ROUTER, bool TRIG>
void go(const Params& p, int rows, cudaStream_t st) {
  auto kern = bnd<CL, NT, PRE, INSCALE, ROUTER, TRIG>;
  static bool ready = false;
  if (!ready) {
    if (CL > 8) TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess, "r125: cluster attr");
    ready = true;
  }
  // r265: rows listed in R265_ROWS1 / 2 take R265_DSMEM bytes of (unused) dynamic shared memory: at most two CTAs per SM,
  // so a 128-CTA boundary spreads over ~64 SMs instead of packing 6-8 per SM on ~16-46 (job 004's placement). The
  // attribute is set on the first such launch only, so other instantiations keep their attributes untouched.
  const bool r265_cap = rows < 64 && (((INSCALE ? R265_ROWS2 : R265_ROWS1) >> rows) & 1ull);
  static bool smem_ready = false;
  if (r265_cap && !smem_ready) {
    if (R265_DSMEM > 48 * 1024)
      TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, R265_DSMEM) == cudaSuccess, "r265: smem");
    smem_ready = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(rows * CL); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = r265_cap ? R265_DSMEM : 0; cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 2;
  { const cudaError_t r265e = cudaLaunchKernelEx(&cfg, kern, p); TORCH_CHECK(r265e == cudaSuccess, "r125: boundary launch: ", cudaGetErrorString(r265e)); }
}
}  // namespace r265a

void r125_boundary(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor new_stream, at::Tensor router,
                   at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps,
                   double pre_eps, bool inscale, bool want_router, int64_t cluster, int64_t pre, bool trig) {
  c10::cuda::CUDAGuard guard(branch.device());
  TORCH_CHECK(branch.size(1) == r265a::HID && branch.is_contiguous() && stream.is_contiguous(), "r125: shape");
  TORCH_CHECK(alpha.numel() == r265a::HID && beta.numel() == r265a::HID && pre_w.numel() == r265a::HID, "r125: gates");
  r265a::Params p{};
  p.branch = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
  p.stream = stream.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.new_stream = new_stream.data_ptr<float>();
  p.router = want_router ? router.data_ptr<float>() : nullptr;
  p.post_w = inscale ? reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()) : nullptr;
  p.pre_w = reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr());
  p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
  p.post_eps = (float)post_eps; p.pre_eps = (float)pre_eps;
  const int rows = (int)branch.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
#define R125_GO(CL, NT, PRE, INS, RT) \
  do { if (trig) r265a::go<CL, NT, PRE, INS, RT, true>(p, rows, st); else r265a::go<CL, NT, PRE, INS, RT, false>(p, rows, st); } while (0)
  if (inscale) {   // post_ffn (input scale, weight) -> next pre_attn: the stream is the attention boundary's output
    TORCH_CHECK(!want_router && pre == 1, "r125: ffn boundary");
    if (cluster == 16) R125_GO(16, 64, 1, true, false);
    else if (cluster == 8) R125_GO(8, 128, 1, true, false);
    else TORCH_CHECK(false, "r125: cluster");
  } else {         // post_attn (no weight) -> pre_ffn: the stream is the layer's input
    TORCH_CHECK(pre == 2, "r125: attn boundary");
    if (cluster == 16) {
      if (want_router) R125_GO(16, 64, 2, false, true); else R125_GO(16, 64, 2, false, false);
    } else if (cluster == 8) {
      if (want_router) R125_GO(8, 128, 2, false, true); else R125_GO(8, 128, 2, false, false);
    } else TORCH_CHECK(false, "r125: cluster");
  }
#undef R125_GO
}
"""
R125_BND_CPP = """void r125_boundary(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor new_stream, at::Tensor router, at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps, bool inscale, bool want_router, int64_t cluster, int64_t pre, bool trig);"""
_r125_module = None
R125_TRIG_MIN_M = 9  # rows from which the dependents launch at entry (below: after the first pass, as SGLang)


def _r125_ext():
    global _r125_module
    if _r125_module is None:
        _r125_module = load_inline(
            name="r125_bnd_" + hashlib.sha256(R125_BND_CUDA.encode()).hexdigest()[:12], cpp_sources=R125_BND_CPP,
            cuda_sources=R125_BND_CUDA, functions=["r125_boundary"], extra_cflags=["-O3", "-fno-gnu-unique"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"], with_cuda=True)
    return _r125_module


def _boundary(mod, stream, branch, branch_dtype=torch.bfloat16, router_dtype=None):
    """FusedPostNormResidualPreNorm's JIT path with a cluster of CTAs per row (SGLang enables it only on sm_100)."""
    if (_fused_norm_residual is None or branch.numel() == 0 or branch.shape[0] > BOUNDARY_CLUSTER_MAX
            or not mod.jit_selected()
            or not mod._triton_supported(stream, branch, branch_dtype, router_dtype, None)):
        return mod(stream, branch, branch_dtype=branch_dtype, router_dtype=router_dtype)
    mod._ensure_cached_weights(branch_dtype)
    # r54: H200-measured cluster size; fall back to SGLang's shape policy if H is not divisible for the chosen size.
    m = branch.shape[0]
    cluster = _boundary_cluster_size(mod._hidden_size, m)
    for limit, want in BOUNDARY_CLUSTER_R54:
        if m <= limit:
            cluster = want
            break
    while cluster > 1 and _r54_ct is not None and _r54_ct(mod._hidden_size, cluster) is None:
        cluster //= 2
    if (_r125_module is not None and cluster in (8, 16) and mod._hidden_size == 8192 and mod._use_residual_gate
            and mod._pre_norm.has_weight and mod._cc_alpha.numel() == 8192
            and mod._post_norm.has_weight == mod._post_norm_is_input_scale):
        inscale = bool(mod._post_norm_is_input_scale)
        output, new_stream = torch.empty_like(branch), torch.empty_like(stream)
        router = torch.empty_like(stream) if router_dtype is not None else None
        _r125_module.r125_boundary(
            branch, stream, output, new_stream, router if router is not None else mod._cc_empty_fp32,
            mod._cc_post_weight, mod._cc_pre_weight, mod._cc_alpha, mod._cc_beta, mod._post_norm.eps,
            mod._pre_norm.eps, inscale, router is not None, cluster, 1 if inscale else 2, m >= R125_TRIG_MIN_M)
        return output, new_stream, router
    return _fused_norm_residual(
        branch, stream, mod._post_norm.eps, mod._pre_norm.eps,
        post_norm_is_input_scale=mod._post_norm_is_input_scale,
        post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,
        pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,
        alpha=mod._cc_alpha if mod._use_residual_gate else None,
        beta=mod._cc_beta if mod._use_residual_gate else None,
        want_router=router_dtype is not None, pre_norm_bf16=False,
        cluster_size=cluster)


@triton.jit
def _unpooler_gemv_padded(X, W, Y, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                          HID: tl.constexpr, ZB: tl.constexpr,
                          PF_STREAM, PF_ALPHA, PF_BETA, PF_PRE, PF_POST):
    # _unpooler_gemv over this GPU's N-row slice; the programs past it store the zeros of the rest of the row, ZB each.
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    if tl.program_id(0) * BLOCK_N >= N:
        z = N + (tl.program_id(0) - N // BLOCK_N) * ZB + tl.arange(0, ZB)
        tl.store(Y + z, tl.zeros((ZB,), tl.float32).to(tl.bfloat16), z < HID)
    else:
        kk = tl.arange(0, BLOCK_K)
        acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
        w0 = tl.load(W + cols[:, None] * K + kk[None, :],
                     (cols[:, None] < N) & (kk[None, :] < K), 0, cache_modifier=".cg").to(tl.float32)
        # r76 v76b: prefetch norm2's inputs into L2, one thread total, before the wait (1 token).
        if tl.program_id(0) == 0:
            tl.inline_asm_elementwise(
                "{ .reg .u32 tid; mov.u32 tid, %tid.x; .reg .pred p; setp.eq.u32 p, tid, 0; @p cp.async.bulk.prefetch.L2.global [$1], 32768; mov.u32 $0, 0; }",
                constraints="=r,l", args=[PF_STREAM], dtype=tl.int32, is_pure=False, pack=1)
            tl.inline_asm_elementwise(
                "{ .reg .u32 tid; mov.u32 tid, %tid.x; .reg .pred p; setp.eq.u32 p, tid, 0; @p cp.async.bulk.prefetch.L2.global [$1], 32768; mov.u32 $0, 0; }",
                constraints="=r,l", args=[PF_ALPHA], dtype=tl.int32, is_pure=False, pack=1)
            tl.inline_asm_elementwise(
                "{ .reg .u32 tid; mov.u32 tid, %tid.x; .reg .pred p; setp.eq.u32 p, tid, 0; @p cp.async.bulk.prefetch.L2.global [$1], 32768; mov.u32 $0, 0; }",
                constraints="=r,l", args=[PF_BETA], dtype=tl.int32, is_pure=False, pack=1)
            tl.inline_asm_elementwise(
                "{ .reg .u32 tid; mov.u32 tid, %tid.x; .reg .pred p; setp.eq.u32 p, tid, 0; @p cp.async.bulk.prefetch.L2.global [$1], 16384; mov.u32 $0, 0; }",
                constraints="=r,l", args=[PF_PRE], dtype=tl.int32, is_pure=False, pack=1)
            tl.inline_asm_elementwise(
                "{ .reg .u32 tid; mov.u32 tid, %tid.x; .reg .pred p; setp.eq.u32 p, tid, 0; @p cp.async.bulk.prefetch.L2.global [$1], 16384; mov.u32 $0, 0; }",
                constraints="=r,l", args=[PF_POST], dtype=tl.int32, is_pure=False, pack=1)
        tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", constraints="=r",
                                  args=[], dtype=tl.int32, is_pure=False, pack=1)
        # r124: the final norm (PDL) may become resident now, during this grid's last wave, instead of at its end.
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;", constraints="=r",
                                  args=[], dtype=tl.int32, is_pure=False, pack=1)
        for block in range(tl.cdiv(K, BLOCK_K)):
            k = block * BLOCK_K + kk
            x = tl.load(X + k, k < K, 0).to(tl.float32)
            if block == 0:
                w = w0
            else:
                w = tl.load(W + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0,
                            cache_modifier=".cg").to(tl.float32)
            acc = tl.fma(x[None, :], w, acc)
        tl.store(Y + cols, tl.sum(acc, axis=1), cols < N)


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = w12t_project(data["attn_input"], state.get("w12t"), "qkv_gate_sw") if tokens == 16 and length == 1 and cfg["window"] else None
    if batch == 1 and length == 8:
        qkv = w12t_project(data["attn_input"], state.get("w12t"), "qkv_gate_v1")
    r155_qb = None
    if qkv is None and tokens == 128:  # r155: _proj's own first call at T = 128 (r150's qkvbig), kept as a flag
        r155_qb = qkv = _r150_project(data["attn_input"], state["r30"].get("_r150"))
    if qkv is None:
        qkv = _proj(data["attn_input"], dense["qkv_gate"], "qkv_gate", state["r30"], state.get("w12"), state.get("w12t"))
    o = _attention(data, qkv, r155_qb is not None)
    if o is not None:
        # r76 v76b: o (W12 MODE 0, 1/8/16 tokens) prefetches norm1's inputs (PF=1); post empty for attn (unused).
        _am = state["attn_boundary"]
        _pf_o = (data["stream"], _am._cc_alpha, _am._cc_beta, _am._cc_pre_weight, _am._cc_post_weight) if tokens in (1, 8, 16) else None
        if tokens == 16 and _pf_o is not None:  # r261pg-143 (I-pg-0066): o@16 (PF 10) targets the d16 pooler's stream
            _pp = (state.get("w12t") or {}).get("pooler_c3w4")
            _pf_o = (_pf_o[0], _pf_o[1], _pf_o[2], _pf_o[3], _pp["stream"] if _pp is not None else _pf_o[4])
        # r124: batch 1 (decode 1 / verify 1) runs o's paced instance (plan key "o_b1"); every other shape the control's.
        attn_output = w12_project(o, state.get("w12"), "o_b1" if cfg["window"] else "o_b1f", pf=_pf_o) if batch == 1 else None
        if attn_output is None and (cfg["window"] or (R261AF_OL16F and length == 8 and tokens == 128)):  # r245 O2: olayer as a PDL secondary behind the sliding attention; r261af: and behind verify 16 full's combine
            attn_output = _r245_ol_project(o, state["r30"].get("_r245ol"), "o")
        r245_o32 = ((state.get("r93") or {}).get("plans") or {}).get("o") if tokens == 32 else None
        if r245_o32 is not None:  # r245 O1h: b2o's PDL instance by layer type (weights before the wait when sliding)
            r245_o32["r245_id"] = 1 if cfg["window"] else 2
        if attn_output is None:
            attn_output = _proj(o, dense["o"], "o", state["r30"], state.get("w12"), state.get("w12t"), pf=_pf_o)  # all-reduce: identity
    else:
        attn_output = _sglang_attention(data, qkv, state)
    return _ffn(data, state, attn_output)


def _sglang_attention(data, qkv, state):
    """SGLang's attention modules (FusedQKNorm, store_cache, FA3, FusedRMSNormGate), then the o projection."""
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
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
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    # r76 v76b: o prefetches norm1's inputs (PF=1) at 1/8/16 tokens; 32 stays out.
    _am = state["attn_boundary"]
    _pf_o = (data["stream"], _am._cc_alpha, _am._cc_beta, _am._cc_pre_weight, _am._cc_post_weight) if tokens in (1, 8, 16) else None
    if tokens == 16 and _pf_o is not None:  # r261pg-143 (I-pg-0066): o@16 (PF 10) targets the d16 pooler's stream
        _pp = (state.get("w12t") or {}).get("pooler_c3w4")
        _pf_o = (_pf_o[0], _pf_o[1], _pf_o[2], _pf_o[3], _pp["stream"] if _pp is not None else _pf_o[4])
    return _proj(o, dense["o"], "o", state["r30"], state.get("w12"), state.get("w12t"), pf=_pf_o)  # all-reduce: identity


def _ffn(data, state, attn_output):
    cfg = data["config"]
    tokens = cfg["tokens"]
    dense = state["dense"]
    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > (1 if RHV_NO_ROUTER_COPY else ROUTER_FP32_MAX_TOKENS)  # rhv step 2: the FP32 copy only at 1 token
    ffn_input, stream, router_input = _boundary(
        state["attn_boundary"], data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # The router and routing run on a high-priority side stream, captured first, overlapping the pooler and the
    # pre-expert norm on the main one.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    large = MOE_LARGE_MIN <= tokens <= MOE_LARGE_MAX and tokens > MOE_FUSED_MAX
    routed = _moe_large_buffers(tokens, ffn_input.device) if large else None  # owned by the main stream
    local_i32 = data["local_start"].to(torch.int32).contiguous() if large else None
    r136_place = large and ROUTER_CUBLAS_MIN_TOKENS <= tokens < R109_FUSE_MIN  # r136 (r168 R): the norm places the pairs
    side_stream.wait_stream(main_stream)
    with torch.cuda.stream(side_stream):
        topk_weights, topk_ids = _router_routes(ffn_input, router_input, state, tokens)
        if tokens <= MOE_FUSED_MAX:
            if not (2 <= tokens <= R75_ROUTE_MAX or (tokens == 1 and state.get("r261mf_route1") is not None)
                    or (R55_ROUTE_MARK and R55_ROUTE_LO <= tokens <= 32)):  # r55 / route8 mark READY
                _moe_ext().mark_routing_ready(state["moe"]["route_ready"], state["moe"]["counter"])
        elif large and r136_place:  # r136: lg_route builds the table only
            r136_ev = torch.cuda.Event()
            r136_ev.record()
            none = torch.empty((0,), dtype=torch.int32, device=ffn_input.device)
            _moe_ext().moe_large_route(topk_ids.to(torch.int32).contiguous(), tokens, routed[0], none, none, local_i32, state["moe"]["kh_buf"], R179_KH)
        elif large:  # dl_v57r: the large path's routing table, off the critical path
            _moe_ext().moe_large_route(topk_ids.to(torch.int32).contiguous(), tokens, *routed, local_i32, state["moe"]["kh_buf"], R179_KH)
    pooled, fused = _r86_project(ffn_input, state, "pooler"), False  # r86: the pin at 128 / 256 tokens
    if pooled is None:
        pooled, fused = _pooler_proj(ffn_input, dense["pooler"], state["pre_expert_gain"], state["moe"]["normbuf"],state["r30"], state.get("w12"), state.get("w12t"))
    # r109 V1: at T >= 192 the pooler chain ends last, so defer the norm past the join
    # and fuse it with the gather (needs flatpos from moe_large_route).
    r109_fuse = large and not fused and tokens >= R109_FUSE_MIN
    if r136_place:  # r136 (r168 R): after the route (event), beside lg_route
        n_pool = dense["pooler"].shape[0]
        expert_input = torch.empty((tokens, n_pool), dtype=torch.bfloat16, device=pooled.device)
        r109_gathered = None
        if tokens >= 128:
            r109_gathered = torch.empty((tokens * TOP_K, n_pool), dtype=torch.bfloat16, device=pooled.device)
        main_stream.wait_event(r136_ev)
        _r136_norm_place[(tokens, 4)](pooled, pooled.stride(0), state["pre_expert_gain"], expert_input, n_pool, RMS_EPS,  # r261ml (ml-065): (T, 4)
                                    topk_ids, local_i32, tokens * TOP_K, triton.next_power_of_2(tokens * TOP_K),
                                    tokens >= 128, not fused, pooled.dtype == torch.float32,
                                    expert_input if r109_gathered is None else r109_gathered, routed[1], routed[2],
                                    num_warps=4)
    elif r109_fuse:
        expert_input = torch.empty_like(pooled)
        r109_gathered = torch.empty((tokens * TOP_K, pooled.shape[1]), dtype=torch.bfloat16, device=pooled.device)
    else:
        expert_input = pooled if fused else _pre_expert_norm(pooled, state["pre_expert_gain"])
        r109_gathered = None
    main_stream.wait_stream(side_stream)
    if r109_fuse:
        _r261ml_norm_gather[(pooled.shape[0],)](pooled, state["pre_expert_gain"], expert_input, pooled.shape[1],
            RMS_EPS, routed[2], r109_gathered, num_warps=4)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
    # all-reduce: identity
    if tokens <= MOE_FUSED_MAX:
        expert_output = _moe_fused(expert_input, topk_weights, topk_ids, data["local_start"],
                                   state["moe"], 1 if fused else 0)
    elif MOE_LARGE_MIN <= tokens <= MOE_LARGE_MAX:
        expert_output = _moe_large(expert_input, topk_weights, topk_ids, local_i32,
                                   state["moe"], routed, r109_gathered)
    else:
        local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
        expert_output = _experts(expert_input, topk_weights, local_ids, state)
    # r76 v76b: unpooler prefetches norm2's inputs (PF=2, ffn boundary, all 5 buffers); stream is norm1's output.
    _fm = state["ffn_boundary"]
    _pf_u = (stream, _fm._cc_alpha, _fm._cc_beta, _fm._cc_pre_weight, _fm._cc_post_weight) if tokens in (1, 8, 16) else None
    ffn_output = w12t_project(expert_output, state.get("w12t"), "unpooler")  # r51: ring kernel where planned
    if ffn_output is None:
        ffn_output = w12_project(expert_output, state.get("w12"), "unpooler", pf=_pf_u)  # <= 8 tokens: slice + zeros
    if ffn_output is not None:
        pass
    elif tokens == 1:
        ffn_output = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=expert_output.device)  # all-gather: identity
        _, bk, nw, ns = _gemv_cfg(D_EXPERT)
        _unpooler_gemv_padded[(UNPOOL_SLICE + triton.cdiv(HIDDEN - UNPOOL_SLICE, 1024),)](
            expert_output, dense["unpooler"], ffn_output, UNPOOL_SLICE, D_EXPERT, BLOCK_N=1, BLOCK_K=bk,
            HID=HIDDEN, ZB=1024, PF_STREAM=_pf_u[0], PF_ALPHA=_pf_u[1], PF_BETA=_pf_u[2], PF_PRE=_pf_u[3],
            PF_POST=_pf_u[4], num_warps=nw, num_stages=ns, launch_pdl=True)
    elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE],state["r30"],"unpooler")
        ffn_output = unpooled if unpooled.shape[1] == HIDDEN else F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _r234_project(expert_output, state.get("r234"), "unpooler") if tokens == 256 else None
        if ffn_output is None:
            ffn_output = _r99b_project(expert_output, state["r99b"], "unpooler") if tokens in (128, 256) else None
        if ffn_output is None:
            ffn_output = _r93_project(expert_output, state["r93"], "unpooler")
        if ffn_output is None:
            ffn_output = _r86_project(expert_output, state, "unpooler")  # r86: the NN route at 128 tokens
        if ffn_output is None:
            ffn_output = _gemm(expert_output, dense["unpooler"],state["r30"],"unpooler")

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = _boundary(state["ffn_boundary"], stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids

R30_CPP_SRC = r"""
#include <torch/extension.h>
at::Tensor r30_map(at::Tensor,int64_t,int64_t,int64_t,int64_t);
void r30_pack(at::Tensor,at::Tensor);
void r30_setup(int64_t);
void r30_run(at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t);
void r30_fused(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t);
"""
CUDA_SRC = r"""

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
namespace r30 {
namespace cg = cooperative_groups;
inline void check(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
inline CUtensorMap weight_map(const void* p,int n,int k,int r,int ck) {
  CUtensorMap map;const int q=ck==32?32:64;
  uint64_t dims[3] = {uint64_t(q),uint64_t(n),uint64_t(k/q)};
  uint64_t strides[2] = {uint64_t(q*2),uint64_t(n)*q*2};
  uint32_t box[3] = {uint32_t(q),uint32_t(r),uint32_t(ck/q)}, elem[3]={1,1,1};
  auto e = cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(p),dims,strides,box,elem,
    CU_TENSOR_MAP_INTERLEAVE_NONE,q==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if(e != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled error "+std::to_string(int(e)));
  return map;
}

inline CUtensorMap activation_map(const void* p,int m,int k,int xs,int t,int q=64) {
 CUtensorMap map;uint64_t dims[2]={uint64_t(k),uint64_t(m)},stride[1]={uint64_t(xs)*2};
 uint32_t box[2]={uint32_t(q),uint32_t(t)},elem[2]={1,1};
 auto e=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(p),dims,stride,box,elem,
  CU_TENSOR_MAP_INTERLEAVE_NONE,q==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 if(e!=CUDA_SUCCESS)throw std::runtime_error("activation map error "+std::to_string(int(e)));return map;
}
__device__ __forceinline__ uint32_t su(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void init(uint64_t* b,int n) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(b)),"r"(n):"memory");
}
__device__ __forceinline__ void wait(uint64_t* b,int phase) {
 uint32_t d; do { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" : "=r"(d) : "r"(su(b)),"r"(phase):"memory"); }while(!d);
}
__device__ __forceinline__ void arrive(uint64_t* b) {
 asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];" :: "r"(su(b)):"memory");
}
__device__ __forceinline__ void tma(void* dst,const CUtensorMap* map,int row,int kb,uint64_t* b,int bytes,int expected=-1) {
 asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" :: "r"(su(b)),"r"(expected<0?bytes:expected):"memory");
 asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];" :: "r"(su(dst)),"l"(map),"r"(0),"r"(row),"r"(kb),"r"(su(b)):"memory");
}

__device__ __forceinline__ void tma_x(void* dst,const CUtensorMap* map,int col,int row,uint64_t* b) {
 asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" :: "r"(su(dst)),"l"(map),"r"(col),"r"(row),"r"(su(b)):"memory");
}
template<int Q=64> __device__ __forceinline__ uint64_t desc(const void* p) {
 return uint64_t(su(p)>>4) | (uint64_t(1)<<16) | (uint64_t(Q)<<32) | (uint64_t(Q==64?1:2)<<62);
}

template<int Q> __global__ void pack_q(const uint4* w,uint4* p,int n,int k){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(n)*k/8;i+=size_t(gridDim.x)*blockDim.x){
  int seg=i%(Q/8),row=(i/(Q/8))%n,kb=i/((Q/8)*n);p[i]=w[size_t(row)*(k/8)+kb*(Q/8)+seg];
 }
}

}



namespace r30 {
template<int N> __device__ __forceinline__ void mma(float (&c)[N/2],uint64_t a,uint64_t b);
// Generated inline PTX; N is the token tile extent.
template<> __device__ __forceinline__ void mma<8>(float (&c)[4],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<16>(float (&c)[8],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<32>(float (&c)[16],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<64>(float (&c)[32],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<72>(float (&c)[36],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<128>(float (&c)[64],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<144>(float (&c)[72],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]),"+f"(c[64]),"+f"(c[65]),"+f"(c[66]),"+f"(c[67]),"+f"(c[68]),"+f"(c[69]),"+f"(c[70]),"+f"(c[71]) : "l"(a),"l"(b):"memory");
}
template<> __device__ __forceinline__ void mma<256>(float (&c)[128],uint64_t a,uint64_t b) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]),"+f"(c[64]),"+f"(c[65]),"+f"(c[66]),"+f"(c[67]),"+f"(c[68]),"+f"(c[69]),"+f"(c[70]),"+f"(c[71]),"+f"(c[72]),"+f"(c[73]),"+f"(c[74]),"+f"(c[75]),"+f"(c[76]),"+f"(c[77]),"+f"(c[78]),"+f"(c[79]),"+f"(c[80]),"+f"(c[81]),"+f"(c[82]),"+f"(c[83]),"+f"(c[84]),"+f"(c[85]),"+f"(c[86]),"+f"(c[87]),"+f"(c[88]),"+f"(c[89]),"+f"(c[90]),"+f"(c[91]),"+f"(c[92]),"+f"(c[93]),"+f"(c[94]),"+f"(c[95]),"+f"(c[96]),"+f"(c[97]),"+f"(c[98]),"+f"(c[99]),"+f"(c[100]),"+f"(c[101]),"+f"(c[102]),"+f"(c[103]),"+f"(c[104]),"+f"(c[105]),"+f"(c[106]),"+f"(c[107]),"+f"(c[108]),"+f"(c[109]),"+f"(c[110]),"+f"(c[111]),"+f"(c[112]),"+f"(c[113]),"+f"(c[114]),"+f"(c[115]),"+f"(c[116]),"+f"(c[117]),"+f"(c[118]),"+f"(c[119]),"+f"(c[120]),"+f"(c[121]),"+f"(c[122]),"+f"(c[123]),"+f"(c[124]),"+f"(c[125]),"+f"(c[126]),"+f"(c[127]) : "l"(a),"l"(b):"memory");
}

template<int N> __device__ __forceinline__ void keep(float (&c)[N]) {
 #pragma unroll
 for(int i=0;i<N;++i)asm volatile("" : "+f"(c[i]) :: "memory");
}
template<int T,int R,int CK,int D,int S,int WG=1,bool NORMAL=false> struct Cfg {
 static constexpr int RT=(R+63)/64,PERWG=NORMAL?((T+63)/64+WG-1)/WG:(RT+WG-1)/WG,NT=WG*128+32,ACC=NORMAL?R/2:T/2;
 static constexpr int Q=CK==32?32:64,WB=R*CK*2,XPAD=((T*CK*2+1023)/1024)*1024;
 // Pad the final weight slice so the last m64 can read unused rows safely.
 static constexpr int WPAD=((WB+(NORMAL?0:(RT*64-R)*Q*2)+1023)/1024)*1024;
 static constexpr int SLOT=WPAD+XPAD,PART=T*R*4,RING=D*SLOT+2*D*8,SMEM=RING>PART?RING:PART;
};
template<int T,int R,int CK,int D,int S,int WG,bool BULK,bool XTMA,bool NORMAL>
__device__ __forceinline__ void issue_weight(uint8_t* sm,uint64_t* full,uint64_t* empty,
 const CUtensorMap* map,const uint8_t* packed,int chunks,int row,int kbeg,int it) {
 using C=Cfg<T,R,CK,D,S,WG,NORMAL>;int slot=it%D;
 wait(empty+slot,((it/D)&1)^1);
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 if((threadIdx.x&31)==0){
  if constexpr(BULK){}
  else tma(sm+slot*C::SLOT,map,row,kbeg+it*(CK/C::Q),full+slot,C::WB,C::WB+(XTMA?T*CK*2:0));
 }
}

__device__ __forceinline__ float4 peer4(const float* p,int rank) {
 uint32_t a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(a):"r"(su(p)),"r"(rank));
 float4 v;asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;
}

__device__ __forceinline__ void peer_store4(float* p,int rank,float4 v) {
 uint32_t a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(a):"r"(su(p)),"r"(rank));
 asm volatile("st.shared::cluster.v4.f32 [%0],{%1,%2,%3,%4};" :: "r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
}
__device__ __forceinline__ void store4(__nv_bfloat16* p,float4 v) {
 __nv_bfloat162 a=__floats2bfloat162_rn(v.x,v.y),b=__floats2bfloat162_rn(v.z,v.w);
 *reinterpret_cast<uint2*>(p)=make_uint2(*reinterpret_cast<uint32_t*>(&a),*reinterpret_cast<uint32_t*>(&b));
}

// Exactly the pooler rounding boundary used by the control's fused epilogue:
// p = BF16(FP32 split sum), q = BF16(float(p) * gain), norm += sum(float(p)^2).
template<int R,int NT,bool FUSED>
__device__ __forceinline__ void finish(float* part,__nv_bfloat16* y,const float* gain,float* norm,
 int tile,int row,int mt,int n) {
 int tid=threadIdx.x;
 if constexpr(FUSED){}else{
  for(int vi=tid;vi<mt*R/4;vi+=NT){int i=vi*4;store4(y+size_t(tile+i/R)*n+row+i%R,*reinterpret_cast<float4*>(part+i));}
 }
}
template<int T,int R,int CK,int D,int S,int WG=1,int PIPE=2,bool BULK=false,bool XTMA=true,bool FUSED=false,bool NORMAL=false>
__global__ void __launch_bounds__(Cfg<T,R,CK,D,S,WG,NORMAL>::NT)
gemm(const __grid_constant__ CUtensorMap map,const __grid_constant__ CUtensorMap xmap,const uint8_t* packed,const __nv_bfloat16* __restrict__ x,
 __nv_bfloat16* __restrict__ y,int m,int n,int k,int xs,const float* gain,float* norm) {
 using C=Cfg<T,R,CK,D,S,WG,NORMAL>;
 extern __shared__ __align__(1024) uint8_t sm[];
 uint64_t* full=reinterpret_cast<uint64_t*>(sm+D*C::SLOT),*empty=full+D;
 float* part=reinterpret_cast<float*>(sm);
 int tid=threadIdx.x,rank=blockIdx.x%S,unit=blockIdx.x/S,tiles=(m+T-1)/T;
 int row=m<=T?unit*R:(unit/tiles)*R,tile=m<=T?0:(unit%tiles)*T;
 int chunks=k/(S*CK),kbeg=rank*(k/S/C::Q),mt=min(T,m-tile);
 const __nv_bfloat16* xx=x+size_t(tile)*xs;
 const bool pdl_consumer=(n==1024 && k==4096)||(n==8192 && k==4096);
 if(tid==0){for(int s=0;s<D;++s){init(full+s,XTMA?1:33);init(empty+s,WG*128);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
 float acc[C::PERWG][C::ACC];
 __syncthreads();
 if(tid>=WG*128) {
  int prime=min(chunks,D);
  // Queue every first-ring weight load before issuing the activation copies.
  for(int it=0;it<prime;++it)issue_weight<T,R,CK,D,S,WG,BULK,XTMA,NORMAL>(sm,full,empty,&map,packed,chunks,row,kbeg,it);
  __syncwarp();
  if constexpr(T==32){if((tid&31)==0 && n==8192 && k==4096)cudaTriggerProgrammaticLaunchCompletion();}  // r55
  // Weight copies depend only on immutable weights. Activations are read
  // through TMA only after the producer's complete writes are visible.
  if(pdl_consumer){cudaGridDependencySynchronize();asm volatile("fence.proxy.async.global;" ::: "memory");}
  for(int it=0;it<prime;++it){
   if constexpr(XTMA){if((tid&31)==0)for(int kb=0;kb<CK/C::Q;++kb)tma_x(sm+(it%D)*C::SLOT+C::WPAD+kb*T*C::Q*2,&xmap,kbeg*C::Q+it*CK+kb*C::Q,tile,full+it%D);}
  }
  for(int it=prime;it<chunks;++it){issue_weight<T,R,CK,D,S,WG,BULK,XTMA,NORMAL>(sm,full,empty,&map,packed,chunks,row,kbeg,it);__syncwarp();if constexpr(XTMA){if((tid&31)==0)for(int kb=0;kb<CK/C::Q;++kb)tma_x(sm+(it%D)*C::SLOT+C::WPAD+kb*T*C::Q*2,&xmap,kbeg*C::Q+it*CK+kb*C::Q,tile,full+it%D);}
  }
 } else {
  int wg=tid/128;
  #pragma unroll
  for(int r=0;r<C::PERWG;++r)
   #pragma unroll
   for(int j=0;j<C::ACC;++j)acc[r][j]=0;
  #pragma unroll
  for(int r=0;r<C::PERWG;++r)keep(acc[r]);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  const uint64_t shared_desc=desc<C::Q>(sm);
  for(int it=0;it<chunks;++it) {
   int slot=it%D;wait(full+slot,(it/D)&1);uint64_t stage_desc=shared_desc+uint64_t(slot)*(C::SLOT/16);
   #pragma unroll
   for(int kb=0;kb<CK/C::Q;++kb) {
    #pragma unroll
    for(int kk=0;kk<C::Q/16;++kk) {
     uint64_t bd=stage_desc+(C::WPAD/16)+kb*T*C::Q/8+kk*2;
     #pragma unroll
     for(int r=0;r<C::PERWG;++r) {
      int rr=wg*C::PERWG+r;
      if constexpr(NORMAL){}else{
       if(rr<C::RT)mma<T>(acc[r],stage_desc+kb*R*C::Q/8+rr*C::Q*8+kk*2,bd);
      }
     }
    }
   }
   asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
   if(it>=PIPE){
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(PIPE):"memory");
    arrive(empty+(it-PIPE)%D);
   }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  #pragma unroll
  for(int r=0;r<C::PERWG;++r)keep(acc[r]);
  for(int it=max(0,chunks-PIPE);it<chunks;++it)arrive(empty+it%D);
 }
 // All WGMMA reads and all producer writes finish before reusing the ring.
 __syncthreads();
 if(tid<WG*128){
  int wg=tid/128,wt=tid%128,lane=tid%32;
  #pragma unroll
  for(int r=0;r<C::PERWG;++r) {
   int rr=(wg*C::PERWG+r)*64+(wt/32)*16+lane/4;
   #pragma unroll
   for(int g=0;g<(NORMAL?R:T)/8;++g)
    #pragma unroll
    for(int h=0;h<2;++h)
     #pragma unroll
     for(int e=0;e<2;++e) {
      int col=g*8+(lane%4)*2+e,rout=rr+h*8;
      if constexpr(NORMAL){}
      else {if(rout<R)part[col*R+rout]=acc[r][g*4+h*2+e];}
     }
  }
 }
 __syncthreads();
 if constexpr(S>1) {
  auto cluster=cg::this_cluster();cluster.sync();
  // Each block owns disjoint 4-value stripes. Every output sums split 0..S-1.
  // A stripe's owner is its only reader, so it may replace that stripe at rank 0.
  for(int vi=rank*C::NT+tid;vi<mt*R/4;vi+=S*C::NT){
   int i=vi*4;float4 sum=rank==0?*reinterpret_cast<float4*>(part+i):peer4(part+i,0);
   #pragma unroll
   for(int s=1;s<S;++s){float4 v=s==rank?*reinterpret_cast<float4*>(part+i):peer4(part+i,s);sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;}
   if(rank==0)*reinterpret_cast<float4*>(part+i)=sum;else peer_store4(part+i,0,sum);
  }
  cluster.sync();
  if(rank==0)finish<R,C::NT,FUSED>(part,y,gain,norm,tile,row,mt,n);
  // Remote readers finish before any peer block can release its shared allocation.
  cluster.sync();
 } else {
  finish<R,C::NT,FUSED>(part,y,gain,norm,tile,row,mt,n);
 }
}
template<int T,int R,int CK,int D,int S,int WG=1,int PIPE=2,bool BULK=false,bool XTMA=true,bool FUSED=false,bool NORMAL=false>
inline void launch(const CUtensorMap& map,const __nv_bfloat16* x,__nv_bfloat16* y,int m,int n,int k,int xs,cudaStream_t st,const uint8_t* packed=nullptr,const float* gain=nullptr,float* norm=nullptr) {
 using C=Cfg<T,R,CK,D,S,WG,NORMAL>;auto fn=gemm<T,R,CK,D,S,WG,PIPE,BULK,XTMA,FUSED,NORMAL>;
 check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,C::SMEM));
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(n/R*S*((m+T-1)/T),1);cfg.blockDim=C::NT;cfg.dynamicSmemBytes=C::SMEM;cfg.stream=st;
 cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=S;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
 if constexpr(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
 if(k==4096 && (n==1024||n==8192)){int ai=cfg.numAttrs;attr[ai].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[ai].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;++cfg.numAttrs;}
 auto xmap=activation_map(x,m,k,xs,T,C::Q);
 check(cudaLaunchKernelEx(&cfg,fn,map,xmap,packed,x,y,m,n,k,xs,gain,norm));
}
}

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
at::Tensor r30_map(at::Tensor p,int64_t n,int64_t k,int64_t r,int64_t ck){
 auto map=r30::weight_map(p.data_ptr(),n,k,r,ck);
 auto t=at::empty({int64_t(sizeof(CUtensorMap))},at::TensorOptions().dtype(at::kByte).device(at::kCPU));
 std::memcpy(t.data_ptr(),&map,sizeof(map));return t;
}
void r30_pack(at::Tensor w,at::Tensor p){
 auto st=at::cuda::getCurrentCUDAStream();
 if(p.size(2)==32)r30::pack_q<32><<<256,256,0,st>>>((const uint4*)w.data_ptr(),(uint4*)p.data_ptr(),w.size(0),w.size(1));
 else r30::pack_q<64><<<256,256,0,st>>>((const uint4*)w.data_ptr(),(uint4*)p.data_ptr(),w.size(0),w.size(1));
 r30::check(cudaGetLastError());
}
void r30_setup(int64_t id){switch(id){
case 0: r30::check(cudaFuncSetAttribute(r30::gemm<8,64,128,4,4,1,0,false,true,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,r30::Cfg<8,64,128,4,4,1,false>::SMEM));break;
case 1: r30::check(cudaFuncSetAttribute(r30::gemm<8,64,128,6,8,1,2,false,true,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,r30::Cfg<8,64,128,6,8,1,false>::SMEM));break;
case 2: r30::check(cudaFuncSetAttribute(r30::gemm<16,64,128,6,1,1,2,false,true,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,r30::Cfg<16,64,128,6,1,1,false>::SMEM));break;
case 3: r30::check(cudaFuncSetAttribute(r30::gemm<32,64,128,6,1,1,2,false,true,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,r30::Cfg<32,64,128,6,1,1,false>::SMEM));break;
default:throw std::runtime_error("bad r30 config");}}
void r30_impl(at::Tensor x,at::Tensor p,at::Tensor map,at::Tensor y,int64_t id,const float* gain,float* norm){
 c10::cuda::CUDAGuard guard(x.device());
 CUtensorMap desc;std::memcpy(&desc,map.data_ptr(),sizeof(desc));
 auto st=at::cuda::getCurrentCUDAStream();
 auto xx=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());auto yy=reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
 int m=x.size(0),n=y.size(1),k=x.size(1),xs=x.stride(0);
 switch(id){
case 0:r30::launch<8,64,128,4,4,1,0,false,true,false,false>(desc,xx,yy,m,n,k,xs,st);break;
case 1:r30::launch<8,64,128,6,8,1,2,false,true,false,false>(desc,xx,yy,m,n,k,xs,st);break;
case 2:r30::launch<16,64,128,6,1,1,2,false,true,false,false>(desc,xx,yy,m,n,k,xs,st);break;
case 3:r30::launch<32,64,128,6,1,1,2,false,true,false,false>(desc,xx,yy,m,n,k,xs,st);break;
default:throw std::runtime_error("bad r30 config");}
 r30::check(cudaGetLastError());}
void r30_run(at::Tensor x,at::Tensor p,at::Tensor map,at::Tensor y,int64_t id){r30_impl(x,p,map,y,id,nullptr,nullptr);}
void r30_fused(at::Tensor x,at::Tensor p,at::Tensor map,at::Tensor y,at::Tensor gain,at::Tensor norm,int64_t id){r30_impl(x,p,map,y,id,gain.data_ptr<float>(),norm.data_ptr<float>());}
"""

from torch.utils.cpp_extension import load_inline
_r30_module = None

def _r30_ext():
    global _r30_module
    if _r30_module is None:
        _r30_module = load_inline(name="r55_r30_trig_p247",cpp_sources=R30_CPP_SRC,cuda_sources=CUDA_SRC,
            functions=["r30_map","r30_pack","r30_setup","r30_run","r30_fused"],
            extra_cflags=["-O3"],extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
            extra_ldflags=["-lcuda"],with_cuda=True,verbose=False)
    return _r30_module

R30_CONFIGS = [[8, 64, 128, 4, 4, 1, 0, False], [8, 64, 128, 6, 8, 1, 2, False], [16, 64, 128, 6, 1, 1, 2, False], [32, 64, 128, 6, 1, 1, 2, False]]
R30_DISPATCH = {('qkv_gate', 8): 0, ('unpooler', 8): 1, ('unpooler', 16): 2, ('unpooler', 32): 3}

def _r30_prepare_dense(dense):
    ext=_r30_ext()
    plans={};packed={}
    for (layer,m),cid in R30_DISPATCH.items():
        t,r,ck,d,sp,wg,pipe,*normal=R30_CONFIGS[cid]
        w=dense[layer];n=1024 if layer=="unpooler" and m<=8 else w.shape[0];k=w.shape[1]
        if n%r or k%(sp*ck):continue
        q=32 if ck==32 else 64
        key=(layer,q)
        if key not in packed:
            p=torch.empty((k//q,w.shape[0],q),device=w.device,dtype=w.dtype)
            ext.r30_pack(w,p);packed[key]=p
        plans[layer,cid]=(packed[key],ext.r30_map(packed[key],w.shape[0],k,r,ck))
        ext.r30_setup(cid)
    return plans

def _r30_project(x,plans,layer,n,gain=None,norm=None):
    m,k=x.shape;cid=R30_DISPATCH.get((layer,m))
    # The existing TMA kernels zero-pad incomplete token tiles and mask
    # their output stores. Plans contain immutable, losslessly packed weights.
    if cid is None:
        if layer == "qkv_gate" and 2 <= m < 8:
            cid = 0
        elif layer == "unpooler":
            if 2 <= m < 8:
                cid = 1
            elif 8 < m < 16:
                cid = 2
            elif 16 < m < 32:
                cid = 3
    if cid is None or (layer,cid) not in plans or x.stride(1)!=1 or x.stride(0)%8:
        return None
    t,r,ck,d,sp,wg,pipe,*normal=R30_CONFIGS[cid]
    p,map=plans[layer,cid]
    if n%r or n>p.shape[1] or k!=p.shape[0]*p.shape[2]:return None
    out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    if gain is None:_r30_ext().r30_run(x,p,map,out,cid)
    else:_r30_ext().r30_fused(x,p,map,out,gain,norm,cid)
    return out


# Lossless 12-bit BF16 weights decoded in registers, feeding a register-direct swap-AB mma.sync GEMV (r43, claude).
#
# Technique credit: the 12-bit window format (low byte kept, 3-bit index into an 8-wide window of the exponent's upper
# 7 bits plus the sign, per-warp escape lists patched in registers), the register-direct swap-AB m16n8k16 GEMV with
# weights pre-permuted into A-fragment order, and the in-kernel cluster split-K follow NathenFernandes/muse-bf16-proj
# @86aff75 (MIT). This file is our own code: its own nibble/sign layout (11 ops per 8 weights), escape encoding,
# stream geometry, reduction, PDL placement and the decode-path exactness proof.

W12_SRC_TEMPLATE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace w12 {
namespace cg = cooperative_groups;

inline void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("w12: ") + cudaGetErrorString(e)); }

// Packed weights are immutable for the kernel's whole life: read-only path, no L1 allocation.
__device__ __forceinline__ uint4 ld_weights(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// Activations come from the previous kernel: coherent loads, issued only after griddepcontrol.wait.
__device__ __forceinline__ uint4 ld_act(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// One lane's 32 weights of a 16-row x 64-k unit, three 16-byte words: low bytes of values 0-15, of values 16-31,
// and one code word per k16 step q. r261pg-055 ports m32w's additive decode: indices 0..3 occupy each byte's
// low nibble, indices 4..7 its high nibble; signs sit at bits (7,15,23,31,11,19,27,3). Rotate right by 4 to
// align the second group. T0 repeats the window base in every byte: base + index <= 127, so no byte carries.
// Value v is half v%2 of A-fragment register v/2 = 4q + r. 9 integer ops per 8 weights; same escape XORs.
__device__ __forceinline__ void decode_unit(const uint4 (&w)[3], uint32_t T0, uint32_t T1, uint32_t (&A)[16]) {
  const uint32_t lo[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
  const uint32_t cw[4] = {w[2].x, w[2].y, w[2].z, w[2].w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t c = cw[q];
    uint32_t rotated;
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(c));
    const uint32_t h0 = (c & 0x87878787u) + T0;
    const uint32_t h1 = (rotated & 0x87878787u) + T0;
    A[4 * q + 0] = prmt(lo[2 * q], h0, 0x5140u);
    A[4 * q + 1] = prmt(lo[2 * q], h0, 0x7362u);
    A[4 * q + 2] = prmt(lo[2 * q + 1], h1, 0x5140u);
    A[4 * q + 3] = prmt(lo[2 * q + 1], h1, 0x7362u);
  }
}

// Escape entry: seq << 17 | lane << 12 | register << 8 | half << 7 | XOR of the high byte's 7 exponent bits.
template <bool R261PG_PREDICATED = false>
__device__ __forceinline__ void patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 15u, x = (e & 0x7Fu) << (((e >> 7) & 1u) ? 24 : 8);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if constexpr (R261PG_PREDICATED) {
      // r261pg-082: retain -080's small-token gain without changing the MT=2 instances.
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, %3; @p xor.b32 %0, %0, %1; }"
                   : "+r"(A[r]) : "r"(x), "r"(reg), "r"(uint32_t(r)));
    } else if (reg == uint32_t(r)) A[r] ^= x;
  }
}

// Applies every escape of unit `useq` (warp-uniform walk over the warp's sorted list, one entry per lane).
template <bool R261PG_PREDICATED = false>
__device__ __forceinline__ void patch_unit(uint32_t (&A)[16], uint32_t useq, uint32_t& nxt, int& ep, uint32_t my_e, int lane) {
  while ((nxt >> 17) == useq) {
    if (lane == int((nxt >> 12) & 31u)) patch<R261PG_PREDICATED>(A, nxt);
    ++ep;
    nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
  }
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Output slot idx holds one lane's m16n8 accumulator: rows g, g+8 of its 16-row tile, tokens 2t, 2t+1 of n-tile nn.
// MODE 1 (pooler): p = bf16(acc), y = bf16(float(p) * gain), norm[token] += sum over rows of float(p)^2.
template <int MT, int MODE>
__device__ __forceinline__ void emit(int idx, float4 v, int row0, __nv_bfloat16* __restrict__ y,
                                     const float* __restrict__ gain, float* __restrict__ norm, int m, int ldo) {
  const int lane = idx & 31, rest = idx >> 5, nn = rest % MT, tile = rest / MT;
  const int row = row0 + tile * 16 + (lane >> 2), tok = nn * 8 + 2 * (lane & 3);
  if constexpr (MODE == 1) {} else {
    if (tok < m) {
      y[size_t(tok) * ldo + row] = __float2bfloat16_rn(v.x);
      y[size_t(tok) * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      y[size_t(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      y[size_t(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

// r76 v76a: MODE-1 emit with gain in a shared stash filled before the PDL wait (same math, LDS, no LDG).
template <int MT>
__device__ __forceinline__ void emit_pre(int idx, float4 v, int row0, __nv_bfloat16* __restrict__ y,
                                         const float* stash, float* __restrict__ norm, int m, int ldo) {
  const int lane = idx & 31, rest = idx >> 5, nn = rest % MT, tile = rest / MT;
  const int row = row0 + tile * 16 + (lane >> 2), tok = nn * 8 + 2 * (lane & 3);
  const float p0 = bf16_round(v.x), p1 = bf16_round(v.y), p2 = bf16_round(v.z), p3 = bf16_round(v.w);
  const int s = tile * 16 + (lane >> 2);
  const float g0 = stash[s], g1 = stash[s + 8];
  if (tok < m) {
    y[size_t(tok) * ldo + row] = __float2bfloat16_rn(p0 * g0);
    y[size_t(tok) * ldo + row + 8] = __float2bfloat16_rn(p2 * g1);
  }
  if (tok + 1 < m) {
    y[size_t(tok + 1) * ldo + row] = __float2bfloat16_rn(p1 * g0);
    y[size_t(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(p3 * g1);
  }
  float s0 = p0 * p0 + p2 * p2, s1 = p1 * p1 + p3 * p3;
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  }
  if ((lane >> 2) == 0) {
    if (tok < m) atomicAdd(norm + tok, s0);
    if (tok + 1 < m) atomicAdd(norm + tok + 1, s1);
  }
}

#ifndef R124_PACE_NS
#define R124_PACE_NS 1000
#endif
#ifndef R124_NOPRIME_O
#define R124_NOPRIME_O 0
#endif
// r124: the global nanosecond timer, for paced priming.
__device__ __forceinline__ uint64_t r124_gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// r76 v76b: fire-and-forget L2 prefetch (no shared, no completion to wait on).
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

// y[t, r] = sum_k x[t, k] W[r, k] for t < m <= 8 MT. CTA: WR x WK warps; warp (wr, wk) owns RT 16-row tiles and KU
// consecutive 64-wide k units of its split; S CTAs of a cluster split K and reduce through DSMEM. ST weight stages and
// XS activation stages ride in registers. MODE 0: BF16 out; 1: pooler epilogue; 2: BF16 out plus zero columns
// [n, ldo) (the unpooler slice's all-gather).
template <int MT, int RT, int ST, int XS, int WR, int WK, int KU, int S, int MODE>
__global__ void __launch_bounds__(WR * WK * 32, (WR * WK * 32 <= 256) ? 2 : 1)
gemv(const uint4* __restrict__ wq, const uint32_t* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
     __nv_bfloat16* __restrict__ y, const float* __restrict__ gain, float* __restrict__ norm,
     int m, int xs, int ldo, int n, uint32_t T0, uint32_t T1) {
  static_assert(KU % ST == 0 && ST % XS == 0, "stage counts");
  constexpr int NW = WR * WK, NT = NW * 32, SLOTS = WR * RT * MT * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? int(blockIdx.x % S) : 0, rb = int(blockIdx.x / S);
  const int gw = int(blockIdx.x) * NW + warp;
  const int kb0 = (rank * WK + wk) * KU;
  const uint4* wp = wq + size_t(gw) * (KU * RT * 3 * 32) + lane;

  uint4 w[ST][RT][3];
#pragma unroll
  for (int s = 0; s < ST; ++s)
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < 3; ++l) w[s][j][l] = ld_weights(wp + ((s * RT + j) * 3 + l) * 32);
  const uint32_t my_e = __ldg(esc + size_t(gw) * 32 + lane);
  // r76 v76a: MODE-1 gain stash (<=128 B, after red) filled before the wait; emit_pre reads it via LDS.
  extern __shared__ float4 red[];
  if constexpr (MODE == 1) {
    constexpr int ROWS = WR * RT * 16;
    static_assert(ROWS * 4 <= 128, "gain stash fits");
    static_assert(ROWS <= WR * WK * 32, "one row per thread");
    float* stash_fill = reinterpret_cast<float*>(red + WK * SLOTS);
    const int row0_pre = rb * ROWS;
    if (tid < ROWS) {
      stash_fill[tid] = __ldg(gain + row0_pre + tid);
    }
  }
  // The weights never depend on the previous kernel: they are in flight before the dependency wait, and the
  // dependents may launch once every CTA has issued them.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const __nv_bfloat16* xr[MT];
#pragma unroll
  for (int nn = 0; nn < MT; ++nn) xr[nn] = x + size_t(min(nn * 8 + g, m - 1)) * xs + size_t(kb0) * 64 + t * 16;
  uint4 xv[XS][MT][2];
#pragma unroll
  for (int s = 0; s < XS; ++s)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn) {
      xv[s][nn][0] = ld_act(xr[nn] + s * 64);
      xv[s][nn][1] = ld_act(xr[nn] + s * 64 + 8);
    }
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][nn][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;

#pragma unroll 1
  for (int i0 = 0; i0 < KU; i0 += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int it = i0 + s;
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) decode_unit(w[s][j], T0, T1, A[j]);
      if (it + ST < KU) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < 3; ++l) w[s][j][l] = ld_weights(wp + (((it + ST) * RT + j) * 3 + l) * 32);
      }
#pragma unroll
      for (int j = 0; j < RT; ++j) patch_unit<(MT == 1)>(A[j], uint32_t(it * RT + j), nxt, ep, my_e, lane);
      const int xsl = s % XS;
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int nn = 0; nn < MT; ++nn) {
          const uint4 u = xv[xsl][nn][0], v = xv[xsl][nn][1];
          mma(acc[j][nn], &A[j][0], u.x, u.y);
          mma(acc[j][nn], &A[j][4], u.z, u.w);
          mma(acc[j][nn], &A[j][8], v.x, v.y);
          mma(acc[j][nn], &A[j][12], v.z, v.w);
        }
      if (it + XS < KU) {
#pragma unroll
        for (int nn = 0; nn < MT; ++nn) {
          xv[xsl][nn][0] = ld_act(xr[nn] + (it + XS) * 64);
          xv[xsl][nn][1] = ld_act(xr[nn] + (it + XS) * 64 + 8);
        }
      }
    }
  }

  extern __shared__ float4 red[];
  // r261pg-092: the MT=1/RT=1 reducer owns the first partial; keep it in registers.
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn)
      if (!(MT == 1 && RT == 1 && S == 1) || wk != 0)
        red[wk * SLOTS + ((wr * RT + j) * MT + nn) * 32 + lane] =
            make_float4(acc[j][nn][0], acc[j][nn][1], acc[j][nn][2], acc[j][nn][3]);
  __syncthreads();
  const int row0 = rb * (WR * RT * 16);
  if constexpr (S == 1) {
    if constexpr (MODE == 1) {
      const float* stash_rd = reinterpret_cast<const float*>(red + WK * SLOTS);
      for (int idx = tid; idx < SLOTS; idx += NT) {
        float4 v;
        if constexpr (MT == 1 && RT == 1)
          v = make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
        else v = red[idx];
#pragma unroll
        for (int k = 1; k < WK; ++k) add4(v, red[k * SLOTS + idx]);
        emit_pre<MT>(idx, v, row0, y, stash_rd, norm, m, ldo);
        if constexpr (MT == 1 && RT == 1) break;  // one reducer slot per lane
      }
    } else {
      for (int idx = tid; idx < SLOTS; idx += NT) {
        float4 v;
        if constexpr (MT == 1 && RT == 1)
          v = make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
        else v = red[idx];
#pragma unroll
        for (int k = 1; k < WK; ++k) add4(v, red[k * SLOTS + idx]);
        emit<MT, MODE>(idx, v, row0, y, gain, norm, m, ldo);
        if constexpr (MT == 1 && RT == 1) break;  // one reducer slot per lane
      }
    }
  }
}

// r76 v76b: gemv with L2 prefetch of the next norm's cold inputs (o: PF=1 norm1, unpooler: PF=2 norm2).
// y[t, r] = sum_k x[t, k] W[r, k] for t < m <= 8 MT. CTA: WR x WK warps; warp (wr, wk) owns RT 16-row tiles and KU
// consecutive 64-wide k units of its split; S CTAs of a cluster split K and reduce through DSMEM. ST weight stages and
// XS activation stages ride in registers. MODE 0: BF16 out; 1: pooler epilogue; 2: BF16 out plus zero columns
// [n, ldo) (the unpooler slice's all-gather).
template <int MT, int RT, int ST, int XS, int WR, int WK, int KU, int S, int MODE, int PF>
__global__ void __launch_bounds__(WR * WK * 32, (WR * WK * 32 <= 256) ? 2 : 1)
__maxnreg__((MODE == 0 && PF >= 6 && ST == KU && MT == 1) ? (PF == 6 ? 96 : 88) :
            (MODE == 0 && (PF == 1 || PF == 10) && MT == 2 && RT == 1 && ST == 2 && KU == 4 && S == 1) ? 120 :
            (MODE == 2 && ST == KU && XS == ST && MT == 1) ? 104 : 255)  // r261pg-155 (I-pg-0083 = 146 leg S): slice 104 x 512
gemv_pf(const uint4* __restrict__ wq, const uint32_t* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
     __nv_bfloat16* __restrict__ y, const float* __restrict__ gain, float* __restrict__ norm,
     int m, int xs, int ldo, int n, uint32_t T0, uint32_t T1,
     const void* pf_stream, const void* pf_alpha, const void* pf_beta, const void* pf_pre, const void* pf_post) {
  // r261pg-096: fixed slice shape lets the unpooler retain its first partial too.
  // Expose them to the compiler for the padding division, row clamps and output addresses.
  if constexpr (MODE == 2) { m = 8; n = 1024; ldo = 8192; }
  static_assert(KU % ST == 0 && ST % XS == 0, "stage counts");
  constexpr int NW = WR * WK, NT = NW * 32, SLOTS = WR * RT * MT * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? int(blockIdx.x % S) : 0, rb = int(blockIdx.x / S);
  const int gw = int(blockIdx.x) * NW + warp;
  const int kb0 = (rank * WK + wk) * KU;
  const uint4* wp = wq + size_t(gw) * (KU * RT * 3 * 32) + lane;

  uint4 w[ST][RT][3];
  // r124: o at batch 1 (plan key o_b1: MODE 0, PF 3, MT 1) paces its pre-wait weight stages (r113 section 3): stage s of a warp
  // goes out no earlier than t0 + phase + s * R124_PACE_NS, the phase spread over one pace by a hash of the global
  // warp index, so the attention's latency chain sees a trickle instead of a 6 MB burst. R124_NOPRIME_O instead
  // issues them after the wait (the reference point: no priming at all).
  constexpr bool R124_PACED = R124_PACE_NS > 0 && MODE == 0 && (PF == 3 || PF >= 6) && MT == 1;
  constexpr bool R124_LATE = R124_NOPRIME_O && MODE == 0 && (PF == 3 || PF >= 6) && MT == 1;
  uint64_t r124_t0 = 0, r124_phase = 0;
  if constexpr (R124_PACED) {
    r124_t0 = r124_gtimer();
    r124_phase = uint64_t((uint32_t(gw) * 2654435761u) >> 22) * uint64_t(R124_PACE_NS) / 1024u;
  }
  if constexpr (!R124_LATE) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if constexpr (R124_PACED) {
        const uint64_t due = r124_t0 + r124_phase + uint64_t(s) * uint64_t(R124_PACE_NS);
        while (r124_gtimer() < due) __nanosleep(64);
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < 3; ++l) w[s][j][l] = ld_weights(wp + ((s * RT + j) * 3 + l) * 32);
    }
  }
  const uint32_t my_e = __ldg(esc + size_t(gw) * 32 + lane);
  // r76 v76a: MODE-1 gain stash (<=128 B, after red) filled before the wait; emit_pre reads it via LDS.
  extern __shared__ float4 red[];
  // r76 v76b: prefetch the next norm's cold inputs into L2, one thread total, before the wait.
  // All ranges are 16-B aligned, multiples of 16 B, inside their tensors (proof 4).
  if (blockIdx.x == 0 && tid == 0) {
    prefetch_l2(pf_stream, uint32_t(m * 8192 * 4));
    prefetch_l2(pf_alpha, 8192u * 4u);
    prefetch_l2(pf_beta, 8192u * 4u);
    prefetch_l2(pf_pre, 8192u * 2u);
    if constexpr (PF == 2) prefetch_l2(pf_post, 8192u * 2u);
  }
  // The weights never depend on the previous kernel: they are in flight before the dependency wait, and the
  // dependents may launch once every CTA has issued them.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // r261pg (proj_glue-044): the verify-1 unpooler slice (MODE 2 with ST == KU: every unit of the warp is in flight
  // before the wait) decodes and patches all of its units here, between the trigger and the wait, while the MoE
  // drains; after the wait only the x loads, the mmas and the reduction remain. Same decode, the same escape walk
  // (units in order) and the same mma order: bit-identical. Every other gemv_pf instance compiles as before.
  // r261pg (I-pg-0038, proj_glue-052 / -101's PF 6 at verify 1): o at 8 tokens (ST == KU == 4) keeps PF 3's pacing
  // and carveout and decodes + patches its first units here: PF 6 (full layers, 96 registers) units 0-2, PF 7
  // (sliding layers, 88 registers, so the v1s boundary still fits beside two o CTAs) units 0-1. The rest are
  // decoded after the wait, the escape walk resumed below.
  // r261pg (I-pg-0045): o at 16 tokens (MT 2, ST 2 of KU 4, PF 1: decode 16 sliding + full) decodes and patches its
  // two primed units here too, with its loop's own patch variant; its two-pass k loop is unrolled so the pre-decoded
  // units are known at compile time, and the unit 2-3 refills issue right after the x loads. Bit-identical.
  constexpr bool R261PG_PD16 = MODE == 0 && (PF == 1 || PF == 10) && MT == 2 && RT == 1 && ST == 2 && KU == 4 && S == 1;
  constexpr bool R261PG_PREDEC = (ST == KU && MT == 1 &&
      ((MODE == 2 && XS == ST) || (MODE == 0 && PF >= 6 && !R124_LATE))) || R261PG_PD16;
  constexpr int R261PG_PD = !R261PG_PREDEC ? 0 : (MODE == 2 || R261PG_PD16) ? ST : PF == 7 ? 2 : ST - 1;
  constexpr int R261PG_UNR = R261PG_PD16 ? KU / ST : 1;
  uint32_t r261pg_A[R261PG_PD > 0 ? R261PG_PD : 1][RT][16];
  uint32_t pnxt = 0;
  int pep = 0;
  if constexpr (R261PG_PREDEC) {
    pnxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll
    for (int s = 0; s < R261PG_PD; ++s)
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        decode_unit(w[s][j], T0, T1, r261pg_A[s][j]);
        patch_unit<!R261PG_PD16>(r261pg_A[s][j], uint32_t(s * RT + j), pnxt, pep, my_e, lane);
      }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const __nv_bfloat16* xr[MT];
#pragma unroll
  for (int nn = 0; nn < MT; ++nn) xr[nn] = x + size_t(min(nn * 8 + g, m - 1)) * xs + size_t(kb0) * 64 + t * 16;
  uint4 xv[XS][MT][2];
#pragma unroll
  for (int s = 0; s < XS; ++s)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn) {
      xv[s][nn][0] = ld_act(xr[nn] + s * 64);
      xv[s][nn][1] = ld_act(xr[nn] + s * 64 + 8);
    }
  if constexpr (MODE == 2) {  // r261pg-155 (I-pg-0083 = 146 leg S): zero columns after the x loads, one predicated store per thread
    constexpr int R261PG_SLICE_CTAS = 1024 / (16 * RT * WR) * S;
    static_assert(8 * ((8192 - 1024) / 8) <= R261PG_SLICE_CTAS * NT, "one zero word per thread");
    const int per_row = (ldo - n) / 8, total = m * per_row, i = int(blockIdx.x) * NT + tid;
    if (i < total) {
      const int tok = i / per_row, col = n + (i - tok * per_row) * 8;
      *reinterpret_cast<uint4*>(y + size_t(tok) * ldo + col) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][nn][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  if constexpr (R261PG_PREDEC) {  // resume the escape walk after the units patched before the wait
    nxt = pnxt;
    ep = pep;
  }
  // r261pg-155 (I-pg-0083 = 146 leg S): the slice staged every unit and x, so its mmas split into two 8-deep HMMA chains (fixed FP32 order)
  constexpr bool R261PG_SL2 = MODE == 2 && R261PG_PREDEC;
  if constexpr (R261PG_SL2) {
    static_assert(ST % 2 == 0 && XS == ST && KU == ST && R261PG_PD == ST, "two chains over fully staged units");
    float acc2[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int nn = 0; nn < MT; ++nn)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc2[j][nn][c] = 0.f;
#pragma unroll
    for (int oi = 0; oi < ST; ++oi) {
      const int s = (oi & 1) * (ST / 2) + (oi >> 1);
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int nn = 0; nn < MT; ++nn) {
          const uint4 u = xv[s][nn][0], v = xv[s][nn][1];
          float (&d)[4] = s < ST / 2 ? acc[j][nn] : acc2[j][nn];
          mma(d, &r261pg_A[s][j][0], u.x, u.y);
          mma(d, &r261pg_A[s][j][4], u.z, u.w);
          mma(d, &r261pg_A[s][j][8], v.x, v.y);
          mma(d, &r261pg_A[s][j][12], v.z, v.w);
        }
    }
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int nn = 0; nn < MT; ++nn)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][nn][c] += acc2[j][nn][c];
  }

#pragma unroll (R261PG_UNR)
  for (int i0 = 0; i0 < (R261PG_SL2 ? 0 : KU); i0 += ST) {  // r261pg-155: the slice's mmas ran above
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int it = i0 + s;
      const int r261pg_u = R261PG_PD16 ? it : s;  // the pre-decoded unit index (KU == ST elsewhere: it == s)
      uint32_t A[RT][16];
      if (R261PG_PREDEC && r261pg_u < R261PG_PD) {  // r261pg (proj_glue-044): decoded and patched before the wait
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int q = 0; q < 16; ++q) A[j][q] = r261pg_A[r261pg_u < R261PG_PD ? r261pg_u : 0][j][q];
      } else {
#pragma unroll
        for (int j = 0; j < RT; ++j) decode_unit(w[s][j], T0, T1, A[j]);
      }
      if (it + ST < KU) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < 3; ++l) w[s][j][l] = ld_weights(wp + (((it + ST) * RT + j) * 3 + l) * 32);
      }
      if (!R261PG_PREDEC || r261pg_u >= R261PG_PD) {
#pragma unroll
        for (int j = 0; j < RT; ++j) patch_unit<(MT == 1 && !(MODE == 0 && ST == 2))>(A[j], uint32_t(it * RT + j), nxt, ep, my_e, lane);
      }
      const int xsl = s % XS;
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int nn = 0; nn < MT; ++nn) {
          const uint4 u = xv[xsl][nn][0], v = xv[xsl][nn][1];
          mma(acc[j][nn], &A[j][0], u.x, u.y);
          mma(acc[j][nn], &A[j][4], u.z, u.w);
          mma(acc[j][nn], &A[j][8], v.x, v.y);
          mma(acc[j][nn], &A[j][12], v.z, v.w);
        }
      if (it + XS < KU) {
#pragma unroll
        for (int nn = 0; nn < MT; ++nn) {
          xv[xsl][nn][0] = ld_act(xr[nn] + (it + XS) * 64);
          xv[xsl][nn][1] = ld_act(xr[nn] + (it + XS) * 64 + 8);
        }
      }
    }
  }

  // r261pg-155 (I-pg-0083 = 146 leg P): o at 8 tokens (PF 7 sliding, PF 6 full) prefetches the T <= 8 pooler's first post-wait refills (units 2-5 of every pooler_w4 warp, 6.3 MB) while HBM idles under norm1. o CTA c pairs with pooler CTA c (both grids 256 CTAs); pooler_w4 warp (c, w) owns 49,152 B at pf_post, units 2-5 at +3072 (6,144 B). Fire-and-forget hint from warps 2-5: bit-identical.
  if constexpr (MODE == 0 && MT == 1 && (PF == 6 || PF == 7) && WR * WK == 8) {
    if (warp >= 2 && warp < 6 && lane == 0)
      prefetch_l2(static_cast<const char*>(pf_post) + (size_t(blockIdx.x) * 4 + (warp - 2)) * 49152u + 3072u, 6144u);
  }
  // r261pg-143 (I-pg-0066): decode-16 o (PF 10 = PF 1 + this) L2-prefetches the 16-token pooler's first
  // post-wait refills (units 3-5 of every pooler_c3w4 warp, 4.7 MB) while HBM idles between o and the pooler's
  // wait. o CTA c pairs with pooler CTA c (both grids are 256 CTAs); pooler warp (c, w) owns 49,152 B at
  // pf_post, units 3-5 at +4608 (4,608 B). Fire-and-forget hint from warps 4-7 (idle in the MT-2 tail):
  // bit-identical. 119's spelling (bulk-L2 prefetch, same offset form).
  if constexpr (PF == 10 && MT == 2) {
    if (warp >= 4 && lane == 0)
      prefetch_l2(static_cast<const char*>(pf_post) + (size_t(blockIdx.x) * 4 + (warp - 4)) * 49152u + 4608u, 4608u);
  }

  extern __shared__ float4 red[];
  // r261pg-092: the MT=1/RT=1 reducer owns the first partial; keep it in registers.
  // r261pg (I-pg-0061 leg B = I-pg-0058, proj_glue-097's o hunk): o at 16 tokens (MT 2, RT 1, PF 1): k-warps 0 / 1 reduce token tile
  // 0 / 1 of their own row tile and keep that tile's own K partial in registers. K order stays 0, 1, ..., WK-1.
  constexpr bool R261PG_OWN = MT == 2 && RT == 1 && S == 1 && MODE == 0 && (PF == 1 || PF == 10);
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn)
      if ((!(MT == 1 && RT == 1 && S == 1) || wk != 0) && (!R261PG_OWN || wk != nn))
        red[wk * SLOTS + ((wr * RT + j) * MT + nn) * 32 + lane] =
            make_float4(acc[j][nn][0], acc[j][nn][1], acc[j][nn][2], acc[j][nn][3]);
  __syncthreads();
  const int row0 = rb * (WR * RT * 16);
  if constexpr (S == 1) {
    if constexpr (R261PG_OWN) {
      if (wk < 2) {
        const int idx = (wr * 2 + wk) * 32 + lane;
        float4 v = wk == 0 ? make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]) : red[idx];
        const float4 p1 = wk == 1 ? make_float4(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3]) : red[SLOTS + idx];
        add4(v, p1);
#pragma unroll
        for (int k = 2; k < WK; ++k) add4(v, red[k * SLOTS + idx]);
        emit<MT, MODE>(idx, v, row0, y, gain, norm, m, ldo);
      }
    } else if constexpr (MODE == 1) {} else {
      for (int idx = tid; idx < SLOTS; idx += NT) {
        float4 v;
        if constexpr (MT == 1 && RT == 1)
          v = make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
        else v = red[idx];
#pragma unroll
        for (int k = 1; k < WK; ++k) add4(v, red[k * SLOTS + idx]);
        emit<MT, MODE>(idx, v, row0, y, gain, norm, m, ldo);
        if constexpr (MT == 1 && RT == 1) break;  // one reducer slot per lane
      }
    }
  }
}

// Exactness proof: the same stream walk, decode_unit and patch_unit as gemv, writing each decoded weight back to its
// natural [n, k] position so prepare() can compare it bit for bit with the original BF16 matrix.
template <int RT, int WR, int WK, int KU, int S>
__global__ void unpack(const uint4* __restrict__ wq, const uint32_t* __restrict__ esc, uint32_t* __restrict__ out,
                       int k, uint32_t T0, uint32_t T1) {
  constexpr int NW = WR * WK;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? int(blockIdx.x % S) : 0, rb = int(blockIdx.x / S);
  const int gw = int(blockIdx.x) * NW + warp, tile0 = (rb * WR + wr) * RT, kb0 = (rank * WK + wk) * KU;
  const uint4* wp = wq + size_t(gw) * (KU * RT * 3 * 32) + lane;
  const uint32_t my_e = esc[size_t(gw) * 32 + lane];
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  for (int it = 0; it < KU; ++it) {
    uint32_t A[RT][16];
#pragma unroll
    for (int j = 0; j < RT; ++j) {
      uint4 w[3];
#pragma unroll
      for (int l = 0; l < 3; ++l) w[l] = ld_weights(wp + ((it * RT + j) * 3 + l) * 32);
      decode_unit(w, T0, T1, A[j]);
    }
#pragma unroll
    for (int j = 0; j < RT; ++j) patch_unit(A[j], uint32_t(it * RT + j), nxt, ep, my_e, lane);
#pragma unroll
    for (int j = 0; j < RT; ++j) {
      const int tile = tile0 + j, kb = kb0 + it;
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const size_t row = size_t(tile) * 16 + g + 8 * (r & 1);
          const size_t col = size_t(kb) * 64 + t * 16 + q * 4 + 2 * (r >> 1);
          out[(row * k + col) / 2] = A[j][4 * q + r];
        }
    }
  }
}

template <int MT, int RT, int ST, int XS, int WR, int WK, int KU, int S, int MODE>
void launch(const uint4* wq, const uint32_t* esc, const __nv_bfloat16* x, __nv_bfloat16* y, const float* gain,
            float* norm, int m, int xs, int ldo, int n, uint32_t T0, uint32_t T1, bool pdl, cudaStream_t st) {
  constexpr int NT = WR * WK * 32, SMEM_BASE = WK * WR * RT * MT * 32 * 16;
  constexpr int SMEM = SMEM_BASE + (MODE == 1 ? 128 : 0);  // r76 v76a: MODE-1 gain stash (<=128 B)
  static_assert(SMEM <= 48 * 1024, "w12 reduction buffer");
  if (n % (16 * RT * WR) || m < 1 || m > 8 * MT) throw std::runtime_error("w12: bad shape for this kernel");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n / (16 * RT * WR) * S);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[3];
  int na = 0;
  if (S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = S; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if constexpr (MODE == 1 && MT == 1 && WR * WK == 4) {
    // r219 (K): the T <= 8 pooler runs with the largest shared-memory carveout, so the fused MoE after it (192 KB at
    // decode 1, 2 x 97 KB at verify 1) can land beside its CTAs as it drains: a 2 KB kernel otherwise gets a small
    // carveout, and an SM holding its CTAs takes no MoE CTA until it drains, whatever the registers allow.
    // r263 (job 005, the same-module A/B on the H200): at decode 1 the MoE (640 threads x 84 registers) does not fit
    // beside two pooler CTAs by registers, so the configuration buys no co-residency there and a smaller one gives
    // the router and the pooler their L1 back: decode 1 at 54 % (196 KB), verify 1 at 100 % (228 KB).
    attr[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[na].val.sharedMemCarveout = m == 1 ? 54 : 100;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  check(cudaLaunchKernelEx(&cfg, gemv<MT, RT, ST, XS, WR, WK, KU, S, MODE>, wq, esc, x, y, gain, norm, m, xs, ldo, n,
                           T0, T1));
}

// r76 v76b: launch for gemv_pf (o/unpooler prefetch).
template <int MT, int RT, int ST, int XS, int WR, int WK, int KU, int S, int MODE, int PF>
void launch_pf(const uint4* wq, const uint32_t* esc, const __nv_bfloat16* x, __nv_bfloat16* y, const float* gain,
            float* norm, int m, int xs, int ldo, int n, uint32_t T0, uint32_t T1, bool pdl, cudaStream_t st,
            const void* pf_stream, const void* pf_alpha, const void* pf_beta, const void* pf_pre, const void* pf_post) {
  if constexpr (MODE == 2) {
    if (m != 8 || n != 1024 || ldo != 8192) throw std::runtime_error("w12: bad slice shape");
  }
  constexpr int NT = WR * WK * 32, SMEM_BASE = WK * WR * RT * MT * 32 * 16;
  constexpr int SMEM = SMEM_BASE + (MODE == 1 ? 128 : 0);  // r76 v76a: MODE-1 gain stash (<=128 B)
  static_assert(SMEM <= 48 * 1024, "w12 reduction buffer");
  if (n % (16 * RT * WR) || m < 1 || m > 8 * MT) throw std::runtime_error("w12: bad shape for this kernel");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n / (16 * RT * WR) * S);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[3];
  int na = 0;
  if (S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = S; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if constexpr (MODE == 0 && MT == 1 && (PF == 3 || PF >= 6)) {
    // r219 (J): o at T <= 8 runs with the largest shared-memory carveout as well. An SM keeps the configuration of the
    // first CTA that lands on it while idle, for as long as any CTA stays resident there; the boundary lands beside
    // o's CTAs and the pooler beside the boundary's, so without this the pooler runs under o's configuration on those
    // SMs and the fused MoE cannot land beside it (K). o's activations are 2 KB per token: the 28 KB L1 left suffices.
    attr[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[na].val.sharedMemCarveout = 100;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  check(cudaLaunchKernelEx(&cfg, gemv_pf<MT, RT, ST, XS, WR, WK, KU, S, MODE, PF>, wq, esc, x, y, gain, norm, m, xs, ldo, n,
                           T0, T1, pf_stream, pf_alpha, pf_beta, pf_pre, pf_post));
}

template <int RT, int WR, int WK, int KU, int S>
void launch_unpack(const uint4* wq, const uint32_t* esc, uint32_t* out, int n, int k, uint32_t T0, uint32_t T1,
                   cudaStream_t st) {
  if (n % (16 * RT * WR) || k != S * WK * KU * 64) throw std::runtime_error("w12: bad unpack shape");
  unpack<RT, WR, WK, KU, S><<<n / (16 * RT * WR) * S, WR * WK * 32, 0, st>>>(wq, esc, out, k, T0, T1);
  check(cudaGetLastError());
}
}  // namespace w12

void w12_gemv(int64_t id, at::Tensor wq, at::Tensor esc, at::Tensor x, at::Tensor y, at::Tensor gain,
              at::Tensor norm, int64_t n, int64_t ldo, int64_t t0, int64_t t1, bool pdl,
              at::Tensor pf_stream, at::Tensor pf_alpha, at::Tensor pf_beta, at::Tensor pf_pre, at::Tensor pf_post) {
  c10::cuda::CUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  auto wqp = reinterpret_cast<const uint4*>(wq.data_ptr());
  auto escp = reinterpret_cast<const uint32_t*>(esc.data_ptr());
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  auto gp = gain.data_ptr<float>();
  auto np = norm.data_ptr<float>();
  const void* pf0p = pf_stream.data_ptr();
  const void* pf1p = pf_alpha.data_ptr();
  const void* pf2p = pf_beta.data_ptr();
  const void* pf3p = pf_pre.data_ptr();
  const void* pf4p = pf_post.data_ptr();
  const int m = int(x.size(0)), xs = int(x.stride(0));
  const uint32_t T0 = uint32_t(t0), T1 = uint32_t(t1);
  switch (id) {
%GEMV_CASES%
    default: throw std::runtime_error("w12: unknown kernel id");
  }
}

void w12_unpack(int64_t id, at::Tensor wq, at::Tensor esc, at::Tensor out, int64_t t0, int64_t t1) {
  c10::cuda::CUDAGuard guard(wq.device());
  auto st = at::cuda::getCurrentCUDAStream();
  auto wqp = reinterpret_cast<const uint4*>(wq.data_ptr());
  auto escp = reinterpret_cast<const uint32_t*>(esc.data_ptr());
  auto op = reinterpret_cast<uint32_t*>(out.data_ptr());
  const int n = int(out.size(0)), k = int(out.size(1));
  const uint32_t T0 = uint32_t(t0), T1 = uint32_t(t1);
  switch (id) {
%UNPACK_CASES%
    default: throw std::runtime_error("w12: unknown geometry id");
  }
}
"""

W12_CPP_SRC = r"""
#include <torch/extension.h>
void w12_gemv(int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, bool, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
void w12_unpack(int64_t, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
"""

W12_HIDDEN = 8192
# Stream geometry per packed copy: (matrix, leading rows, k, RT, WR, WK, KU, S). One packed copy serves every token
# count planned on it.
W12_GEOMS = {
    "qkv_gate": ("qkv_gate", 2304, 8192, 1, 1, 8, 16, 1),        # 144 CTAs x 8 warps, 16 units per warp
    "o": ("o", 8192, 1024, 1, 2, 4, 4, 1),                       # 256 CTAs x 8 warps, 4 units per warp
    "pooler": ("pooler", 4096, 8192, 1, 1, 8, 16, 1),            # 256 CTAs x 8 warps
    "unpooler": ("unpooler", 8192, 4096, 1, 2, 4, 16, 1),        # 256 CTAs x 8 warps
    "slice_s1": ("unpooler", 1024, 4096, 1, 1, 16, 4, 1),        # rows 0-1023: 64 CTAs x 16 warps
    "pooler_w4": ("pooler", 4096, 8192, 1, 1, 4, 32, 1),         # 256 CTAs x 4 warps: register room for the router
    "pooler_w2": ("pooler", 4096, 8192, 1, 1, 2, 64, 1),         # 256 CTAs x 2 warps
    "qkv_w4": ("qkv_gate", 2304, 8192, 1, 1, 4, 32, 1),          # 144 CTAs x 4 warps
    "unpooler_w4": ("unpooler", 8192, 4096, 1, 1, 4, 16, 1),     # 512 CTAs x 4 warps: fits beside the MoE's CTAs
    "o_w4": ("o", 8192, 1024, 1, 1, 4, 4, 1),                    # 512 CTAs x 4 warps
}
# (layer, tokens) -> (geometry, MT, ST, XS, MODE, PDL launch, PF). Only the scored small token counts: every
# other count keeps the control's dispatch. PF: r76 v76b L2 prefetch of the next norm (0: none, 1: norm1 attn, 2: norm2 ffn).
W12_PLAN = {
    ("qkv_gate", 1): ("qkv_gate", 1, 2, 2, 0, False, 0),
    ("qkv_gate", 8): ("qkv_gate", 1, 2, 2, 0, False, 0),
    ("qkv_gate", 16): ("qkv_gate", 2, 2, 2, 0, False, 0),
    ("o", 1): ("o", 1, 2, 2, 0, True, 1),
    ("o", 8): ("o", 1, 2, 2, 0, True, 1),
    ("o", 16): ("o", 2, 2, 2, 0, True, 10),  # r261pg-143 (I-pg-0066): PF 1 + the d16 pooler-refill prefetch
    ("pooler", 1): ("pooler_w4", 1, 2, 2, 1, True, 0),
    ("pooler", 8): ("pooler_w4", 1, 2, 2, 1, True, 0),  # r81: XS 2, so the 8-token pooler runs the decode-1 kernel
    ("pooler", 16): ("pooler_w4", 2, 2, 1, 1, True, 0),
    ("unpooler", 8): ("slice_s1", 1, 4, 4, 2, True, 2),  # r218 (U): ST 4, XS 4
    ("unpooler", 16): ("unpooler", 2, 2, 2, 0, True, 2),
}
# Compiled but not dispatched unless a plan names them (variants of one build).
W12_EXTRA = [
]
# r124: o at batch 1 (decode 1 / verify 1) runs the paced instance (PF 3 = PF 1 + pacing).
# r204: o at batch 1 with ST 4 (every weight unit of each warp in flight before the wait, paced as before; same
# arithmetic and order) at 8 tokens (verify 1 sliding and full) and on full layers at 1 token (decode 1 full, plan
# key o_b1f); decode 1 sliding keeps ST 2 (ST 4 read 0 / +0.3 us there, r204 job 003).
# r261pg (I-pg-0038): verify 1's o decodes its first weight units before the wait: full layers on PF 6 (units 0-2,
# 96 registers: proj_glue-052 / -101), sliding layers on PF 7 (88 registers; r285 t8 now launches it at the attention's
# start, so its pre-wait window is as long as the full layers').
W12_PLAN.update({("o_b1", 1): ("o", 1, 2, 2, 0, True, 3), ("o_b1", 8): ("o", 1, 4, 2, 0, True, 7)})
W12_PLAN.update({("o_b1f", 1): ("o", 1, 4, 2, 0, True, 3), ("o_b1f", 8): ("o", 1, 4, 2, 0, True, 6)})
W12_SIGN_BITS = (7, 15, 23, 31, 11, 19, 27, 3)  # r261pg-055: m32w additive decode layout
W12_ESC_CAP = 32


def _w12_kernel_key(plan):
    if len(plan) == 7:
        geom, mt, st, xs, mode, _, pf = plan
    else:
        geom, mt, st, xs, mode, _ = plan
        pf = 0
    rt, wr, wk, ku, s = W12_GEOMS[geom][3:]
    return (mt, rt, st, xs, wr, wk, ku, s, mode, pf)


def _w12_tables():
    """Kernel instantiations and geometries compiled (fixed when the extension is built)."""
    if _W12_TABLES:
        return _W12_TABLES[0]
    plans = list(W12_PLAN.values()) + list(W12_EXTRA)
    return sorted({_w12_kernel_key(p) for p in plans}), sorted({p[0] for p in plans})


_W12_TABLES = []


def _w12_source():
    kernels, geoms = _w12_tables()
    def _case(i, key):
        *base, mode, pf = key  # (mt, rt, st, xs, wr, wk, ku, s, mode, pf)
        if pf == 0:
            return (f"    case {i}: w12::launch<{','.join(map(str, base + [mode]))}>"
                    f"(wqp, escp, xp, yp, gp, np, m, xs, int(ldo), int(n), T0, T1, pdl, st); break;")
        return (f"    case {i}: w12::launch_pf<{','.join(map(str, key))}>"
                f"(wqp, escp, xp, yp, gp, np, m, xs, int(ldo), int(n), T0, T1, pdl, st, "
                f"pf0p, pf1p, pf2p, pf3p, pf4p); break;")
    gemv = "\n".join(_case(i, key) for i, key in enumerate(kernels))
    unpack = "\n".join(
        f"    case {i}: w12::launch_unpack<{','.join(map(str, W12_GEOMS[name][3:]))}>(wqp, escp, op, n, k, T0, T1, st); break;"
        for i, name in enumerate(geoms))
    return W12_SRC_TEMPLATE.replace("%GEMV_CASES%", gemv).replace("%UNPACK_CASES%", unpack)


_w12_module = None


def _w12_ext(verbose=False):
    global _w12_module
    if _w12_module is None:
        tables = _w12_tables()
        _W12_TABLES.append(tables)
        _w12_module = load_inline(
            name="r263_w12_k54_100_p247_r261au007_r261st055_r261au023_r261au025_r261au029_r261au032_r261au038_r261au040", cpp_sources=W12_CPP_SRC, cuda_sources=_w12_source(),
            functions=["w12_gemv", "w12_unpack"], extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
            + (["-Xptxas=-v"] if verbose else []),
            with_cuda=True, verbose=verbose)
    return _w12_module


def _w12_i32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


def _w12_units(w):
    """BF16 [n, k] -> int64 [n/16, k/64, 32 lanes, 32 values] of bit patterns in m16n8k16 A-fragment order: lane
    (g, t) value q*8 + r*2 + e is row 16R + g + 8(r & 1), column 64C + 16t + 4q + 2(r >> 1) + e."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _w12_pack(w, geom):
    """The 12-bit stream of w for one geometry: dict(stream, esc, t0, t1, base, escapes) or None when w does not fit
    (a warp with more than W12_ESC_CAP escapes)."""
    _, n, k, rt, wr, wk, ku, s = geom
    if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16:
        return None
    dev = w.device
    v = _w12_units(w)
    R, C = v.shape[:2]
    e7 = (v >> 8) & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    base = int(hist.unfold(0, 8, 1).sum(1).argmax())  # prepare-time only: the densest 8-wide window
    d = e7 - base
    inw = (d >= 0) & (d < 8)
    idx = torch.where(inw, d, torch.zeros_like(d)).view(R, C, 32, 4, 8)
    sg = ((v >> 15) & 1).view(R, C, 32, 4, 8)
    code = ((idx << torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev))
            | (sg << torch.tensor(W12_SIGN_BITS, device=dev))).sum(-1)
    code = _w12_i32(code).contiguous().view(torch.uint8).view(R, C, 32, 16)
    lo = (v & 0xFF).to(torch.uint8)
    data = torch.stack((lo[..., :16], lo[..., 16:], code), dim=2).contiguous()  # [R, C, 3, 32, 16]
    del code, lo, idx, sg, d
    nw = wr * wk
    G = (n // (16 * rt * wr)) * s * nw
    gw = torch.arange(G, device=dev)
    cta, wi = gw // nw, gw % nw
    rb, rank = cta // s, cta % s
    wri, wki = wi % wr, wi // wr
    tile = ((rb * wr + wri) * rt).view(G, 1, 1) + torch.arange(rt, device=dev).view(1, 1, rt)
    kb = ((rank * wk + wki) * ku).view(G, 1, 1) + torch.arange(ku, device=dev).view(1, ku, 1)
    unit = (tile * C + kb).reshape(-1)  # (warp, k step, row tile) order
    stream = data.view(R * C, 1536)[unit].contiguous()
    del data
    er, ec, el, ev = (~inw).nonzero(as_tuple=True)
    x7 = e7[er, ec, el, ev] ^ base
    rb_e, rem = er // (wr * rt), er % (wr * rt)
    wr_e, j_e = rem // rt, rem % rt
    rank_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    wk_e, it_e = rem2 // ku, rem2 % ku
    g_e = (rb_e * s + rank_e) * nw + wk_e * wr + wr_e
    seq = it_e * rt + j_e
    entry = (seq << 17) | (el << 12) | ((ev >> 1) << 8) | ((ev & 1) << 7) | x7
    esc = torch.full((G, W12_ESC_CAP), -1, dtype=torch.int64, device=dev)
    if entry.numel():
        order = torch.argsort(g_e * (1 << 20) + seq)
        g_s = g_e[order]
        if int(torch.bincount(g_s, minlength=G).max()) > W12_ESC_CAP:
            return None
        pos = torch.arange(g_s.numel(), device=dev) - torch.searchsorted(g_s, g_s)
        esc[g_s, pos] = entry[order]
    t0 = base * 0x01010101  # r261pg-055: four independent byte additions reconstruct the exponent and sign
    t1 = 0  # retained in the binding; the additive decoder needs only t0
    return {"stream": stream, "esc": _w12_i32(esc).contiguous(), "t0": t0, "t1": t1, "base": base,
            "escapes": int(entry.numel()), "n": n, "k": k}


def _w12_prove(ext, w, pk, geom_name):
    """Bit-exact proof through the kernel's own decode path: unpack every weight and compare with the original."""
    n, k = w.shape
    want = w.contiguous().view(torch.int16)
    out = torch.bitwise_not(want)  # every element starts wrong
    ext.w12_unpack(_w12_tables()[1].index(geom_name), pk["stream"], pk["esc"], out, pk["t0"], pk["t1"])
    torch.cuda.synchronize()
    return bool(torch.equal(out, want))


def w12_prepare(dense):
    """Packs and proves every geometry the plan uses; a matrix that does not fit (or fails the proof) is left out
    and keeps the BF16 path. Returns (state, report)."""
    ext = _w12_ext()
    state, report = {}, {}
    for name in sorted({p[0] for p in W12_PLAN.values()}):
        geom = W12_GEOMS[name]
        w = dense[geom[0]][:geom[1]]
        pk = _w12_pack(w, geom)
        ok = pk is not None and _w12_prove(ext, w, pk, name)
        report[name] = {"packed": pk is not None, "exact": ok,
                        "escapes": pk["escapes"] if pk else None, "base": pk["base"] if pk else None,
                        "bytes": pk["stream"].numel() + pk["esc"].numel() * 4 if pk else None,
                        "bf16_bytes": w.numel() * 2}
        if ok:
            pk["dummy"] = torch.zeros(1, dtype=torch.float32, device=w.device)
            state[name] = pk
        del pk
    return state, report


def w12_project(x, w12, layer, gain=None, norm=None, pf=None):
    """x @ W.T through the 12-bit kernel when (layer, tokens) has a plan and the matrix proved exact, else None.
    MODE 1 returns the pooler epilogue's q (and adds sum(p^2) into norm); MODE 2 returns [m, 8192] with zeros
    past the slice. pf: r76 v76b (stream, alpha, beta, pre, post) for PF!=0, else None (dummy, ignored)."""
    if w12 is None:
        return None
    m = x.shape[0]
    plan = W12_PLAN.get((layer, m))
    if plan is None:
        return None
    geom, _, _, _, mode, pdl, pf_flag = plan
    pk = w12.get(geom)
    if pk is None or (mode == 1) != (gain is not None):
        return None
    if (x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != pk["k"] or x.stride(1) != 1
            or x.stride(0) % 8 or x.data_ptr() % 16):
        return None
    if pf_flag and pf is None:
        return None  # prefetch pointers required; fall back rather than prefetch invalid
    if pf_flag in (6, 7):  # r261pg-155 (I-pg-0083 = 146 leg P): verify-1 o's post-k-loop hint targets the T <= 8 pooler
        pp = w12.get("pooler_w4")
        pf_post = None if pp is None else pp["stream"]
        if (pf_post is None or pf_post.data_ptr() % 16
                or pf_post.numel() * pf_post.element_size() < 50331648):
            return None
        pf = (pf[0], pf[1], pf[2], pf[3], pf_post)
    n = pk["n"]
    ldo = W12_HIDDEN if mode == 2 else n
    out = torch.empty((m, ldo), dtype=torch.bfloat16, device=x.device)
    g = gain if mode == 1 else pk["dummy"]
    nb = norm if mode == 1 else pk["dummy"]
    if pf_flag:
        pf_stream, pf_alpha, pf_beta, pf_pre, pf_post = pf
        if pf_flag == 10 and (pf_post.numel() < 50331648 or pf_post.data_ptr() % 16):  # r261pg-143 (I-pg-0066)
            return None  # o's post-k-loop prefetch targets the d16 pooler's packed stream; fall back if invalid
    else:
        pf_stream = pf_alpha = pf_beta = pf_pre = pf_post = pk["dummy"]
    _w12_ext().w12_gemv(_w12_tables()[0].index(_w12_kernel_key(plan)), pk["stream"], pk["esc"], x, out, g, nb, n, ldo,
                        pk["t0"], pk["t1"], pdl, pf_stream, pf_alpha, pf_beta, pf_pre, pf_post)
    return out
# ---- r51: ring-fed 12-bit projections ----

W12T_SRC_TEMPLATE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace w12t {
namespace cg = cooperative_groups;

inline void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("w12t: ") + cudaGetErrorString(e)); }

__device__ __forceinline__ uint32_t su(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint4 lds(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(su(p)));
  return v;
}
// Activations come from the previous kernel: coherent loads, issued only after griddepcontrol.wait.
__device__ __forceinline__ uint4 ld_act(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// r261pg-057: m32w's lossless additive decoder for the W12T ring. Each code word interleaves offsets 0..3
// in byte-low nibbles and offsets 4..7 in byte-high nibbles; signs occupy (7,15,23,31,11,19,27,3).
// T0 repeats the window base in every byte. Base + offset <= 127, so adding it cannot carry across bytes.
// The three 16-byte words, A-fragment order and escape XORs stay the same: 9 integer ops per 8 weights.
// The 72-register pooler keeps the table decoder; additive decoding made that instance spill.
template <bool ADDITIVE>
__device__ __forceinline__ void decode_unit(const uint4 (&w)[3], uint32_t T0, uint32_t T1, uint32_t (&A)[16]) {
  const uint32_t lo[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
  const uint32_t cw[4] = {w[2].x, w[2].y, w[2].z, w[2].w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t c = cw[q];
    uint32_t h0, h1;
    if constexpr (ADDITIVE) {
      uint32_t rotated;
      asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(c));
      h0 = (c & 0x87878787u) + T0;
      h1 = (rotated & 0x87878787u) + T0;
    } else {
      const uint32_t cm = c & 0x77777777u;
      h0 = prmt(T0, T1, cm) | ((c << 4) & 0x80808080u);
      h1 = prmt(T0, T1, cm >> 16) | (c & 0x80808080u);
    }
    A[4 * q + 0] = prmt(lo[2 * q], h0, 0x5140u);
    A[4 * q + 1] = prmt(lo[2 * q], h0, 0x7362u);
    A[4 * q + 2] = prmt(lo[2 * q + 1], h1, 0x5140u);
    A[4 * q + 3] = prmt(lo[2 * q + 1], h1, 0x7362u);
  }
}

// Escape entry: seq << 17 | lane << 12 | register << 8 | half << 7 | XOR of the high byte's 7 exponent bits.
template <bool R261PG_PREDICATED = false>
__device__ __forceinline__ void patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 15u, x = (e & 0x7Fu) << (((e >> 7) & 1u) ? 24 : 8);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if constexpr (R261PG_PREDICATED) {
      // r261pg-082: retain -080's small-token gain without changing the MT=2 instances.
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, %3; @p xor.b32 %0, %0, %1; }"
                   : "+r"(A[r]) : "r"(x), "r"(reg), "r"(uint32_t(r)));
    } else if (reg == uint32_t(r)) A[r] ^= x;
  }
}

// Applies every escape of unit `useq` (warp-uniform walk over the warp's sorted list, one entry per lane).
template <bool R261PG_PREDICATED = false>
__device__ __forceinline__ void patch_unit(uint32_t (&A)[16], uint32_t useq, uint32_t& nxt, int& ep, uint32_t my_e, int lane) {
  while ((nxt >> 17) == useq) {
    if (lane == int((nxt >> 12) & 31u)) patch<R261PG_PREDICATED>(A, nxt);
    ++ep;
    nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
  }
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Output slot idx holds one lane's m16n8 accumulator: rows g, g+8 of its 16-row tile, tokens 2t, 2t+1 of n-tile nn.
// MODE 1 (pooler): p = bf16(acc), y = bf16(float(p) * gain), norm[token] += sum over rows of float(p)^2.
template <int MT, int MODE>
__device__ __forceinline__ void emit(int idx, float4 v, int row0, __nv_bfloat16* __restrict__ y,
                                     const float* __restrict__ gain, float* __restrict__ norm, int m, int ldo) {
  const int lane = idx & 31, rest = idx >> 5, nn = rest % MT, tile = rest / MT;
  const int row = row0 + tile * 16 + (lane >> 2), tok = nn * 8 + 2 * (lane & 3);
  if constexpr (MODE == 1) {} else {
    if (tok < m) {
      y[size_t(tok) * ldo + row] = __float2bfloat16_rn(v.x);
      y[size_t(tok) * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      y[size_t(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      y[size_t(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

// r76 v76a: MODE-1 emit with gain preloaded before the PDL wait (same math, no loads).
template <int MT>
__device__ __forceinline__ void emit_pre(int idx, float4 v, int row0, __nv_bfloat16* __restrict__ y,
                                         float g0, float g1, float* __restrict__ norm, int m, int ldo) {
  const int lane = idx & 31, rest = idx >> 5, nn = rest % MT, tile = rest / MT;
  const int row = row0 + tile * 16 + (lane >> 2), tok = nn * 8 + 2 * (lane & 3);
  const float p0 = bf16_round(v.x), p1 = bf16_round(v.y), p2 = bf16_round(v.z), p3 = bf16_round(v.w);
  if (tok < m) {
    y[size_t(tok) * ldo + row] = __float2bfloat16_rn(p0 * g0);
    y[size_t(tok) * ldo + row + 8] = __float2bfloat16_rn(p2 * g1);
  }
  if (tok + 1 < m) {
    y[size_t(tok + 1) * ldo + row] = __float2bfloat16_rn(p1 * g0);
    y[size_t(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(p3 * g1);
  }
  float s0 = p0 * p0 + p2 * p2, s1 = p1 * p1 + p3 * p3;
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  }
  if ((lane >> 2) == 0) {
    if (tok < m) atomicAdd(norm + tok, s0);
    if (tok + 1 < m) atomicAdd(norm + tok + 1, s1);
  }
}

// Self-fed variant: every warp streams its own units (r43's warp-major stream) through a private D-slot ring with its
// own barriers; lane 0 refills a slot right after the warp has read it. No producer warp, no cross-warp barriers.
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

template <int MT, int RT, int WR, int WK, int KU, int S, int D, int XS, int MODE, int MINB, int MECH, int SW = 0>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
__maxnreg__((MECH == 1 && MODE == 0 && RT == 1 && WR == 1 && XS == 2) ? (MT == 1 ? 64 : 88) : 255)
gemv_sf(const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ y, const float* __restrict__ gain, float* __restrict__ norm,
        uint32_t* __restrict__ pout, int m, int xs, int ldo, int k, uint32_t T0, uint32_t T1) {
  constexpr int NW = WR * WK, NT = NW * 32, SLOTS = WR * RT * MT * 32, UB = RT * 1536;
  constexpr int RING = NW * D * UB, RED = WK * SLOTS * 16, BODY = RING > RED ? RING : RED;
  static_assert(KU % XS == 0, "activation stages");
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? int(blockIdx.x % S) : 0, rb = int(blockIdx.x / S);
  const int gw = int(blockIdx.x) * NW + warp;
  const int kb0 = (rank * WK + wk) * KU;
  static_assert(MECH == 0 || KU >= D, "cp.async ring depth");
  uint8_t* ring = sm + warp * D * UB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + BODY) + warp * D;
  const uint8_t* src = wq + size_t(gw) * KU * UB;
  constexpr int PRIME = KU < D ? KU : D;
  if constexpr (MECH == 0) {} else {
    // Each lane copies (and later reads back) only its own 16-byte words: no barrier, only its own groups.
#pragma unroll
    for (int s = 0; s < PRIME; ++s) {
#pragma unroll
      for (int q = 0; q < 3 * RT; ++q) cp16(ring + s * UB + q * 512 + lane * 16, src + size_t(s) * UB + q * 512 + lane * 16);
      cp_commit();
    }
  }
  const uint32_t my_e = __ldg(esc + size_t(gw) * 32 + lane);
  // r76 v76a: MODE-1 gain (immutable) joins the weights in flight before the wait; emit_pre uses these registers.
  constexpr int MAXP = (SLOTS + NT - 1) / NT > 0 ? (SLOTS + NT - 1) / NT : 1;
  float g0_pre[MAXP], g1_pre[MAXP];
  if constexpr (MODE == 1) {
    if constexpr (S == 1) {
      int kk = 0;
      for (int idx = tid; idx < SLOTS; idx += NT, ++kk) {
        const int lane_p = idx & 31, rest_p = idx >> 5, tile_p = rest_p / MT;
        const int row_p = rb * (WR * RT * 16) + tile_p * 16 + (lane_p >> 2);
        g0_pre[kk] = __ldg(gain + row_p);
        g1_pre[kk] = __ldg(gain + row_p + 8);
      }
    }
  }
  if constexpr (MODE != 3) {
    // The weights never depend on the previous kernel: the first ring is in flight before the dependency wait.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const __nv_bfloat16* xr[MT];
  uint4 xv[XS][MT][2];
  if constexpr (MODE != 3) {
#pragma unroll
    for (int nn = 0; nn < MT; ++nn) xr[nn] = x + size_t(min(nn * 8 + g, m - 1)) * xs + size_t(kb0) * 64 + t * 16;
#pragma unroll
    for (int s = 0; s < XS; ++s)
#pragma unroll
      for (int nn = 0; nn < MT; ++nn) {
        xv[s][nn][0] = ld_act(xr[nn] + s * 64);
        xv[s][nn][1] = ld_act(xr[nn] + s * 64 + 8);
      }
  }
  // r261pg (I-pg-0095): the 16-token pooler (pooler_c3w4: MT 2, MODE 1) carries its two x refill pointers across units,
  // pinned, so ptxas cannot rebuild xr[nn] + (it + XS) * 64 from SR_TID.X before every x refill (r290's PC profile: 38%
  // of the pooler's warp samples sit on the unit's first HMMA, waiting for that refill's x). Same addresses, same loads.
  constexpr bool R261PG_XCARRY = MECH == 1 && MT == 2 && MODE == 1;
  const __nv_bfloat16* r261pg_xp[MT];
  if constexpr (R261PG_XCARRY) {
#pragma unroll
    for (int nn = 0; nn < MT; ++nn) r261pg_xp[nn] = xr[nn] + XS * 64;
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int nn = 0; nn < MT; ++nn)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][nn][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  // r261pg (I-pg-0061 leg A = I-pg-0001, proj_glue-102's hunk): advance the odd QKV refill; MT=1 frees two A fragments, then also decodes/patches odd.
  // Both slots keep their original wait/commit order; wb lives only within this XS group.
  constexpr bool R261PG_ODD_EARLY = MECH == 1 && MODE == 0 && RT == 1 && WR == 1 && XS == 2;
#pragma unroll 1
  for (int i0 = 0; i0 < KU; i0 += XS) {
    uint4 wb[RT][3];
    uint32_t r261pg_B[RT][16];
#pragma unroll
    for (int s = 0; s < XS; ++s) {
      const int it = i0 + s;
      const int slot = it % D;
      if constexpr (MECH == 0) {}
      else if (!R261PG_ODD_EARLY || s == 0) cp_wait<D - 1>();
      uint4 w[RT][3];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < 3; ++l)
          w[j][l] = R261PG_ODD_EARLY && s == 1 ? wb[j][l] :
              lds(ring + slot * UB + (j * 3 + l) * 512 + lane * 16);
      uint32_t A[RT][16];
      if constexpr (MODE == 4) {} else {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          if (R261PG_ODD_EARLY && MT == 1 && s == 1) {
#pragma unroll
            for (int q = 0; q < 16; ++q) A[j][q] = r261pg_B[j][q];
          } else decode_unit<!(WR == 1 && WK == 4 && KU == 32)>(w[j], T0, T1, A[j]);
        }
      }
      // The decoded registers hold every word of the slot (the loads completed): refill it with unit it + D.
      if constexpr (MECH == 0) {} else if (!R261PG_ODD_EARLY || s == 0) {
        if (it + D < KU) {
#pragma unroll
          for (int q = 0; q < 3 * RT; ++q)
            cp16(ring + slot * UB + q * 512 + lane * 16, src + size_t(it + D) * UB + q * 512 + lane * 16);
        }
        cp_commit();
      }
      if constexpr (R261PG_ODD_EARLY && MT != 1) {
        if (s == 0) {
          cp_wait<D - 1>();
          const int odd_slot = (it + 1) % D;
#pragma unroll
          for (int l = 0; l < 3; ++l)
            wb[0][l] = lds(ring + odd_slot * UB + l * 512 + lane * 16);
          if (it + 1 + D < KU) {
#pragma unroll
            for (int q = 0; q < 3; ++q)
              cp16(ring + odd_slot * UB + q * 512 + lane * 16, src + size_t(it + 1 + D) * UB + q * 512 + lane * 16);
          }
          cp_commit();
        }
      }
      if (!(R261PG_ODD_EARLY && MT == 1) || s == 0) {
#pragma unroll
        for (int j = 0; j < RT; ++j) patch_unit<(MT == 1 && MODE != 3)>(A[j], uint32_t(it * RT + j), nxt, ep, my_e, lane);
      }
      if constexpr (MODE == 3) {
        const int tile0 = (rb * WR + wr) * RT, kb = kb0 + it;
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const size_t row = size_t(tile0 + j) * 16 + g + 8 * (r & 1);
              const size_t col = size_t(kb) * 64 + t * 16 + q * 4 + 2 * (r >> 1);
              pout[(row * k + col) / 2] = A[j][4 * q + r];
            }
      } else {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int nn = 0; nn < MT; ++nn) {
            const uint4 u = xv[s][nn][0], v = xv[s][nn][1];
            mma(acc[j][nn], &A[j][0], u.x, u.y);
            mma(acc[j][nn], &A[j][4], u.z, u.w);
            if constexpr (R261PG_ODD_EARLY && MT == 1) {
              if (s == 0) {
                cp_wait<D - 1>();
                const int odd_slot = (it + 1) % D;
#pragma unroll
                for (int l = 0; l < 3; ++l)
                  wb[0][l] = lds(ring + odd_slot * UB + l * 512 + lane * 16);
                decode_unit<!(WR == 1 && WK == 4 && KU == 32)>(wb[0], T0, T1, r261pg_B[0]);
                if (it + 1 + D < KU) {
#pragma unroll
                  for (int q = 0; q < 3; ++q)
                    cp16(ring + odd_slot * UB + q * 512 + lane * 16, src + size_t(it + 1 + D) * UB + q * 512 + lane * 16);
                }
                cp_commit();
                patch_unit<true>(r261pg_B[0], uint32_t((it + 1) * RT), nxt, ep, my_e, lane);
              }
            }
            mma(acc[j][nn], &A[j][8], v.x, v.y);
            mma(acc[j][nn], &A[j][12], v.z, v.w);
          }
        if constexpr (R261PG_XCARRY) {
          if (it + XS < KU) {
#pragma unroll
            for (int nn = 0; nn < MT; ++nn) {
              xv[s][nn][0] = ld_act(r261pg_xp[nn]);
              xv[s][nn][1] = ld_act(r261pg_xp[nn] + 8);
            }
          }
          // Unconditional advance: a pointer past the row's last unit is never dereferenced.
#pragma unroll
          for (int nn = 0; nn < MT; ++nn) r261pg_xp[nn] += 64;
          asm volatile("" : "+l"(r261pg_xp[0]), "+l"(r261pg_xp[1]));
        } else if (it + XS < KU) {
#pragma unroll
          for (int nn = 0; nn < MT; ++nn) {
            xv[s][nn][0] = ld_act(xr[nn] + (it + XS) * 64);
            xv[s][nn][1] = ld_act(xr[nn] + (it + XS) * 64 + 8);
          }
        }
      }
    }
  }
  if constexpr (MECH == 1) cp_wait<0>();
  if constexpr (MODE != 3) {
    // Every warp consumed its whole ring (so every copy landed): the shared memory is free for the reduction.
    __syncthreads();
    float4* red = reinterpret_cast<float4*>(sm);
    // r261pg-092: the MT=1/RT=1 reducer owns the first partial; keep it in registers.
    // r261pg (I-pg-0061 leg B = I-pg-0058, proj_glue-097's W12T hunk): at MT 2 / RT 1 (the 16-token unpooler, WR 2;
    // the pooler only with WR 1, where idx == tid keeps its preloaded gains) k-warps 0 / 1 reduce token tile 0 / 1 and
    // keep its own K partial in registers. K order stays 0, 1, ..., WK-1. The MT-2 qkv keeps leg A's loop only: with
    // both legs it spilled 8+8 B at the 88-register cap, so its tail is excluded (WR 1 in MODE 0).
    constexpr bool R261PG_OWN = MT == 2 && RT == 1 && S == 1 && ((MODE == 0 && WR == 2) || (MODE == 1 && WR == 1));
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int nn = 0; nn < MT; ++nn)
        if ((!(MT == 1 && RT == 1 && S == 1) || wk != 0) && (!R261PG_OWN || wk != nn))
          red[wk * SLOTS + ((wr * RT + j) * MT + nn) * 32 + lane] =
              make_float4(acc[j][nn][0], acc[j][nn][1], acc[j][nn][2], acc[j][nn][3]);
    __syncthreads();
    const int row0 = rb * (WR * RT * 16);
    if constexpr (S == 1) {
      if constexpr (R261PG_OWN) {
        if (wk < 2) {
          const int idx = (wr * 2 + wk) * 32 + lane;
          float4 v = wk == 0 ? make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]) : red[idx];
          const float4 p1 = wk == 1 ? make_float4(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3]) : red[SLOTS + idx];
          add4(v, p1);
#pragma unroll
          for (int q = 2; q < WK; ++q) add4(v, red[q * SLOTS + idx]);
          if constexpr (MODE == 1) emit_pre<MT>(idx, v, row0, y, g0_pre[0], g1_pre[0], norm, m, ldo);
          else emit<MT, MODE>(idx, v, row0, y, gain, norm, m, ldo);
        }
      } else if constexpr (MODE == 1) {
        int kk = 0;
        for (int idx = tid; idx < SLOTS; idx += NT, ++kk) {
          float4 v;
          if constexpr (MT == 1 && RT == 1)
            v = make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
          else v = red[idx];
#pragma unroll
          for (int q = 1; q < WK; ++q) add4(v, red[q * SLOTS + idx]);
          emit_pre<MT>(idx, v, row0, y, g0_pre[kk], g1_pre[kk], norm, m, ldo);
          if constexpr (MT == 1 && RT == 1) break;  // one reducer slot per lane
        }
      } else {
        for (int idx = tid; idx < SLOTS; idx += NT) {
          float4 v;
          if constexpr (MT == 1 && RT == 1)
            v = make_float4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
          else v = red[idx];
#pragma unroll
          for (int q = 1; q < WK; ++q) add4(v, red[q * SLOTS + idx]);
          emit<MT, MODE == 4 ? 0 : MODE>(idx, v, row0, y, gain, norm, m, ldo);
          if constexpr (MT == 1 && RT == 1) break;  // one reducer slot per lane
        }
      }
    }
  }
}

template <int MT, int RT, int WR, int WK, int KU, int S, int D, int XS, int MODE, int MINB, int MECH, int SW = 0>
void launch_sf(const uint8_t* wq, const uint32_t* esc, const __nv_bfloat16* x, __nv_bfloat16* y, const float* gain,
               float* norm, uint32_t* pout, int m, int xs, int k, int ldo, int n, uint32_t T0, uint32_t T1, bool pdl,
               cudaStream_t st) {
  constexpr int NW = WR * WK, UB = RT * 1536, RING = NW * D * UB, RED = WK * WR * RT * MT * 32 * 16;
  constexpr int SMEM = (RING > RED ? RING : RED) + NW * D * 8;
  static_assert(SMEM <= 227 * 1024, "w12t self-fed ring");
  if (n % (16 * RT * WR) || k != S * WK * KU * 64 || m < 1 || m > 8 * MT) throw std::runtime_error("w12t: bad shape for this kernel");
  auto fn = gemv_sf<MT, RT, WR, WK, KU, S, D, XS, MODE, MINB, MECH, SW>;
  if constexpr (SW) check(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, SW == 2 ? 100 : SW == 3 ? 77 : 71));
  check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n / (16 * RT * WR) * S);
  cfg.blockDim = dim3(NW * 32);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = S; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl && MODE != 3) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  check(cudaLaunchKernelEx(&cfg, fn, wq, esc, x, y, gain, norm, pout, m, xs, ldo, k, T0, T1));
}

}  // namespace w12t

void w12t_gemv(int64_t id, at::Tensor wq, at::Tensor esc, at::Tensor x, at::Tensor y, at::Tensor gain,
               at::Tensor norm, int64_t n, int64_t ldo, int64_t t0, int64_t t1, bool pdl) {
  c10::cuda::CUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  auto wqp = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  auto escp = reinterpret_cast<const uint32_t*>(esc.data_ptr());
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  auto gp = gain.data_ptr<float>();
  auto np = norm.data_ptr<float>();
  const int m = int(x.size(0)), xs = int(x.stride(0)), k = int(x.size(1));
  const uint32_t T0 = uint32_t(t0), T1 = uint32_t(t1);
  switch (id) {
%GEMV_CASES%
    default: throw std::runtime_error("w12t: unknown kernel id");
  }
}

void w12t_unpack(int64_t id, at::Tensor wq, at::Tensor esc, at::Tensor out, int64_t t0, int64_t t1) {
  c10::cuda::CUDAGuard guard(wq.device());
  auto st = at::cuda::getCurrentCUDAStream();
  auto wqp = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  auto escp = reinterpret_cast<const uint32_t*>(esc.data_ptr());
  auto op = reinterpret_cast<uint32_t*>(out.data_ptr());
  const int n = int(out.size(0)), k = int(out.size(1));
  const uint32_t T0 = uint32_t(t0), T1 = uint32_t(t1);
  switch (id) {
%UNPACK_CASES%
    default: throw std::runtime_error("w12t: unknown geometry id");
  }
}
"""

W12T_CPP_SRC = r"""
#include <torch/extension.h>
void w12t_gemv(int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, bool);
void w12t_unpack(int64_t, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
"""

# Stream geometry per packed copy: (matrix, leading rows, k, RT, WR, WK, KU, S, D, KIND). KIND "ring": a producer warp
# feeds every consumer warp's unit of a k step as one bulk copy per stage (stream order CTA, k step, warp, row tile),
# activations in registers; "ringx": the same plus one TMA'd activation tile per k group in each stage, shared by the
# WR warps of that group; "sf": self-fed, each warp streams its own units through a private ring (stream order CTA,
# warp, k step, row tile: r43's).
W12T_GEOMS = {
    "qkv_c4": ("qkv_gate", 2304, 8192, 1, 1, 8, 16, 1, 4, "cpa"),
    "pooler_c3w4": ("pooler", 4096, 8192, 1, 1, 4, 32, 1, 3, "cpa"),
}
# (layer, tokens) -> (geometry, MT, XS, MODE, PDL launch, MINB).
# r81 v81c: the 16-token pooler with two activation stages in registers (XS 2), capped at 72 registers (MINB 7)
# so that two of its CTAs still fit beside two decode-16 MoE CTAs.
# r261pg (I-pg-0095 on I-pg-0091 = proj_glue-159): MINB 7 -> 6, so the cap rises from 72 to 80 registers and the
# carried x pointers (gemv_sf's R261PG_XCARRY) stay live without spills. Co-residency is unchanged: two 128-thread
# pooler CTAs at 80 plus one ~352-thread MoE CTA at 72 still fit 2 + 1 per SM, as at 72.
W12T_PLAN = {('qkv_gate', 1): ('qkv_c4', 1, 2, 0, False, 2), ('qkv_gate', 8): ('qkv_c4', 1, 2, 0, False, 2), ('pooler', 16): ('pooler_c3w4', 2, 2, 1, True, 6)}
# Compiled but not dispatched unless a plan names them.
W12T_EXTRA = []
# r115 v115h: v115f + the 16-token unpooler through the depth-2 cp.async ring (bit-identical; no r76 norm2 prefetch)
W12T_GEOMS.update({'qkv_c2': ('qkv_gate', 2304, 8192, 1, 1, 8, 16, 1, 2, 'cpa'), 'unpooler_c2': ('unpooler', 8192, 4096, 1, 2, 4, 16, 1, 2, 'cpa')})
W12T_PLAN.update({('qkv_gate', 1): ('qkv_c2', 1, 2, 0, False, 2), ('qkv_gate', 16): ('qkv_c2', 2, 2, 0, False, 2), ('unpooler', 16): ('unpooler_c2', 2, 2, 0, True, 2)})
# r147: a separate ring instance for 16-token sliding layers; unchanged packed layout.
W12T_GEOMS['qkv_c2_sw100'] = W12T_GEOMS['qkv_c2']
W12T_PLAN[('qkv_gate_v1', 8)] = ('qkv_c2_sw100', 1, 2, 0, False, 2)
W12T_GEOMS['qkv_c2_sw'] = W12T_GEOMS['qkv_c2']
W12T_PLAN[('qkv_gate_sw', 16)] = ('qkv_c2_sw', 2, 2, 0, False, 2)
W12T_SIGN_BITS = (3, 11, 19, 27, 7, 15, 23, 31)  # code-word bit of value i's sign (see decode_unit)
W12T_ESC_CAP = 32
# r261pg (r223 K16): the 16-token pooler at carveout 100 (SW 2), r219's K carried from the T <= 8 pooler, so the
# 196 KB fused MoE and _router_split_k can land beside its CTAs (its own 164 KB split blocks them). Host-only.
# r261pg (proj_glue-011 / -017, r263's c196 rule at T = 16): right-sized to the 196 KB configuration (SW 3 =
# preference 77): the router and the MoE still land beside it, and every kernel on its SMs keeps 60 KB of L1, not 28.
R261PG_GEOM_SW = {"qkv_c2_sw100": 2, "qkv_c2_sw": 1, "pooler_c3w4": 3}


def _w12t_kernel_key(plan):
    geom, mt, xs, mode, _, minb = plan
    rt, wr, wk, ku, s, d, kind = W12T_GEOMS[geom][3:]
    if kind in ("sf", "cpa"):
        return ("sf", mt, rt, wr, wk, ku, s, d, xs, mode, minb, 1 if kind == "cpa" else 0, R261PG_GEOM_SW.get(geom, 0))
    if kind in ("wg", "wgt"):
        return ("wg", mt, wr // 4, ku, s, d, mode, minb, "true" if kind == "wgt" else "false")
    return ("ring", mt, rt, wr, wk, ku, s, d, "true" if kind in ("ringx", "ringxt") else "false", xs, mode, minb,
            "true" if kind in ("ringt", "ringxt") else "false")


def _w12t_unpack_key(geom):
    rt, wr, wk, ku, s, d, kind = W12T_GEOMS[geom][3:]
    if kind in ("sf", "cpa"):
        return ("sf", 1, rt, wr, wk, ku, s, d, 1, 3, 1, 1 if kind == "cpa" else 0)
    if kind in ("wg", "wgt"):
        return ("wg", 1, wr // 4, ku, s, d, 3, 1, "true" if kind == "wgt" else "false")
    return ("ring", 1, rt, wr, wk, ku, s, d, "false", 1, 3, 1, "true" if kind in ("ringt", "ringxt") else "false")


_W12T_TABLES = []


def _w12t_tables():
    """Kernel instantiations and geometries compiled (fixed when the extension is built)."""
    if _W12T_TABLES:
        return _W12T_TABLES[0]
    plans = list(W12T_PLAN.values()) + list(W12T_EXTRA)
    return sorted({_w12t_kernel_key(p) for p in plans}), sorted({p[0] for p in plans})


def _w12t_launch(key):
    fn = {"sf": "launch_sf", "wg": "launch_wg"}.get(key[0], "launch")
    return f"w12t::{fn}<{','.join(map(str, key[1:]))}>"


def _w12t_source():
    kernels, geoms = _w12t_tables()
    gemv = "\n".join(
        f"    case {i}: {_w12t_launch(key)}(wqp, escp, xp, yp, gp, np, nullptr, m, xs, k, int(ldo), int(n), T0, T1, pdl, st); break;"
        for i, key in enumerate(kernels))
    unpack = "\n".join(
        f"    case {i}: {_w12t_launch(_w12t_unpack_key(name))}(wqp, escp, nullptr, nullptr, nullptr, nullptr, op, 1, k, k, k, n, T0, T1, false, st); break;"
        for i, name in enumerate(geoms))
    return W12T_SRC_TEMPLATE.replace("%GEMV_CASES%", gemv).replace("%UNPACK_CASES%", unpack)


_w12t_module = None


def _w12t_ext(verbose=False):
    global _w12t_module
    if _w12t_module is None:
        tables = _w12t_tables()
        _W12T_TABLES.append(tables)
        _w12t_module = load_inline(
            name="okc_dl_r177q_w12t_ext_p247_r261pg002_r261st009_r261st055_r261au023_r261au025_r261au038_r261au043", cpp_sources=W12T_CPP_SRC, cuda_sources=_w12t_source(),
            functions=["w12t_gemv", "w12t_unpack"], extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
            + (["-Xptxas=-v"] if verbose else []),
            extra_ldflags=["-lcuda"], with_cuda=True, verbose=verbose)
    return _w12t_module


def _w12t_i32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


def _w12t_units(w):
    """BF16 [n, k] -> int64 [n/16, k/64, 32 lanes, 32 values] of bit patterns in m16n8k16 A-fragment order: lane
    (g, t) value q*8 + r*2 + e is row 16R + g + 8(r & 1), column 64C + 16t + 4q + 2(r >> 1) + e."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _w12t_units_wg(w):
    """As _w12t_units, but k16 step q of a unit covers columns 16q..16q+15 in mma's canonical k order (wgmma reads
    the activation tile from shared memory in that order): lane (g, t) value q*8 + r*2 + e is row 16R + g + 8(r & 1),
    column 64C + 16q + 8(r >> 1) + 2t + e."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _w12t_pack(w, geom):
    """The 12-bit ring stream of w for one geometry: dict(stream, esc, t0, t1, base, escapes) or None when w does not
    fit (a consumer warp with more than W12T_ESC_CAP escapes). r43's unit encoding and escape lists; the unit order
    is [CTA][k step][consumer warp][row tile] for the producer-fed rings, [CTA][warp][k step][row tile] (r43's) for
    the self-fed one."""
    _, n, k, rt, wr, wk, ku, s, _, kind = geom
    if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or n % (16 * rt * wr) or k != s * wk * ku * 64:
        return None
    dev = w.device
    v = _w12t_units_wg(w) if kind in ("wg", "wgt") else _w12t_units(w)
    R, C = v.shape[:2]
    e7 = (v >> 8) & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    base = int(hist.unfold(0, 8, 1).sum(1).argmax())  # prepare-time only: the densest 8-wide window
    d = e7 - base
    inw = (d >= 0) & (d < 8)
    idx = torch.where(inw, d, torch.zeros_like(d)).view(R, C, 32, 4, 8)
    sg = ((v >> 15) & 1).view(R, C, 32, 4, 8)
    additive = not (wr == 1 and wk == 4 and ku == 32)  # match gemv_sf's decoder; pooler retains its cap
    nib = (0, 8, 16, 24, 4, 12, 20, 28) if additive else tuple(range(0, 32, 4))
    signs = (7, 15, 23, 31, 11, 19, 27, 3) if additive else W12T_SIGN_BITS
    code = ((idx << torch.tensor(nib, device=dev)) | (sg << torch.tensor(signs, device=dev))).sum(-1)
    code = _w12t_i32(code).contiguous().view(torch.uint8).view(R, C, 32, 16)
    lo = (v & 0xFF).to(torch.uint8)
    data = torch.stack((lo[..., :16], lo[..., 16:], code), dim=2).contiguous()  # [R, C, 3, 32, 16]
    del code, lo, idx, sg, d
    nw = wr * wk
    ctas = (n // (16 * rt * wr)) * s
    cta = torch.arange(ctas, device=dev).view(ctas, 1, 1, 1)
    if kind in ("sf", "cpa"):  # (CTA, warp, k step, row tile)
        wi = torch.arange(nw, device=dev).view(1, nw, 1, 1)
        it = torch.arange(ku, device=dev).view(1, 1, ku, 1)
    else:  # (CTA, k step, warp, row tile)
        it = torch.arange(ku, device=dev).view(1, ku, 1, 1)
        wi = torch.arange(nw, device=dev).view(1, 1, nw, 1)
    j = torch.arange(rt, device=dev).view(1, 1, 1, rt)
    rb, rank = cta // s, cta % s
    tile = (rb * wr + wi % wr) * rt + j
    kb = (rank * wk + wi // wr) * ku + it
    unit = (tile * C + kb).reshape(-1)
    stream = data.view(R * C, 1536)[unit].contiguous()
    del data
    er, ec, el, ev = (~inw).nonzero(as_tuple=True)
    x7 = e7[er, ec, el, ev] ^ base
    rb_e, rem = er // (wr * rt), er % (wr * rt)
    wr_e, j_e = rem // rt, rem % rt
    rank_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    wk_e, it_e = rem2 // ku, rem2 % ku
    g_e = (rb_e * s + rank_e) * nw + wk_e * wr + wr_e
    seq = it_e * rt + j_e
    entry = (seq << 17) | (el << 12) | ((ev >> 1) << 8) | ((ev & 1) << 7) | x7
    G = ctas * nw
    esc = torch.full((G, W12T_ESC_CAP), -1, dtype=torch.int64, device=dev)
    if entry.numel():
        order = torch.argsort(g_e * (1 << 20) + seq)
        g_s = g_e[order]
        if int(torch.bincount(g_s, minlength=G).max()) > W12T_ESC_CAP:
            return None
        pos = torch.arange(g_s.numel(), device=dev) - torch.searchsorted(g_s, g_s)
        esc[g_s, pos] = entry[order]
    t0 = base * 0x01010101 if additive else base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = 0 if additive else (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    return {"stream": stream, "esc": _w12t_i32(esc).contiguous(), "t0": t0, "t1": t1, "base": base,
            "escapes": int(entry.numel()), "n": n, "k": k}


def _w12t_prove(ext, w, pk, geom_name):
    """Bit-exact proof through the kernel's own ring and decode path: every weight unpacked and compared."""
    want = w.contiguous().view(torch.int16)
    out = torch.bitwise_not(want)  # every element starts wrong
    ext.w12t_unpack(_w12t_tables()[1].index(geom_name), pk["stream"], pk["esc"], out, pk["t0"], pk["t1"])
    torch.cuda.synchronize()
    return bool(torch.equal(out, want))


def w12t_prepare(dense):
    """Packs and proves every geometry the plan uses; a matrix that does not fit (or fails the proof) is left out
    and keeps its previous path. Returns (state, report)."""
    ext = _w12t_ext()
    state, report = {}, {}
    for name in _w12t_tables()[1]:
        geom = W12T_GEOMS[name]
        w = dense[geom[0]][:geom[1]]
        pk = _w12t_pack(w, geom)
        ok = pk is not None and _w12t_prove(ext, w, pk, name)
        report[name] = {"packed": pk is not None, "exact": ok,
                        "escapes": pk["escapes"] if pk else None, "base": pk["base"] if pk else None}
        if ok:
            pk["dummy"] = torch.zeros(1, dtype=torch.float32, device=w.device)
            state[name] = pk
        del pk
    return state, report


def w12t_project(x, w12t, layer, gain=None, norm=None, plan=None):
    """x @ W.T through the ring kernel when (layer, tokens) has a plan and the matrix proved exact, else None.
    MODE 1 returns the pooler epilogue's q (and adds sum(p^2) into norm)."""
    if w12t is None:
        return None
    m = x.shape[0]
    if plan is None:
        plan = W12T_PLAN.get((layer, m))
    if plan is None:
        return None
    geom, _, _, mode, pdl, _ = plan
    pk = w12t.get(geom)
    if pk is None or (mode == 1) != (gain is not None):
        return None
    if (x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != pk["k"] or x.stride(1) != 1
            or x.stride(0) % 8 or x.data_ptr() % 16):
        return None
    n = pk["n"]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    g = gain if mode == 1 else pk["dummy"]
    nb = norm if mode == 1 else pk["dummy"]
    _w12t_ext().w12t_gemv(_w12t_tables()[0].index(_w12t_kernel_key(plan)), pk["stream"], pk["esc"], x, out, g, nb,
                          n, n, pk["t0"], pk["t1"], pdl)
    return out


# r39: immutable BF16 weight stages, prefetched inside each timed projection.
R39_CPP_SRC = '#include <torch/extension.h>\nat::Tensor r39_map(at::Tensor,int64_t,int64_t,int64_t,int64_t);\nvoid r39_pack(at::Tensor,at::Tensor,int64_t,int64_t,int64_t,bool);\nvoid r39_run(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t,bool);\n'
R39_CUDA_SRC = '\n\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cooperative_groups.h>\n#include <cstdint>\n#include <cstdio>\n#include <stdexcept>\nnamespace r39 {\nnamespace cg = cooperative_groups;\ninline void check(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }\ninline CUtensorMap weight_map(const void* p,int n,int k,int r,int ck) {\n  CUtensorMap map;const int q=ck==32?32:64;\n  uint64_t dims[3] = {uint64_t(q),uint64_t(n),uint64_t(k/q)};\n  uint64_t strides[2] = {uint64_t(q*2),uint64_t(n)*q*2};\n  uint32_t box[3] = {uint32_t(q),uint32_t(r),uint32_t(ck/q)}, elem[3]={1,1,1};\n  auto e = cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(p),dims,strides,box,elem,\n    CU_TENSOR_MAP_INTERLEAVE_NONE,q==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  if(e != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled error "+std::to_string(int(e)));\n  return map;\n}\n\ninline CUtensorMap activation_map(const void* p,int m,int k,int xs,int t,int q=64) {\n CUtensorMap map;uint64_t dims[2]={uint64_t(k),uint64_t(m)},stride[1]={uint64_t(xs)*2};\n uint32_t box[2]={uint32_t(q),uint32_t(t)},elem[2]={1,1};\n auto e=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(p),dims,stride,box,elem,\n  CU_TENSOR_MAP_INTERLEAVE_NONE,q==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n if(e!=CUDA_SUCCESS)throw std::runtime_error("activation map error "+std::to_string(int(e)));return map;\n}\n__device__ __forceinline__ uint32_t su(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }\n__device__ __forceinline__ void init(uint64_t* b,int n) {\n asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(b)),"r"(n):"memory");\n}\n__device__ __forceinline__ void wait(uint64_t* b,int phase) {\n uint32_t d; do { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" : "=r"(d) : "r"(su(b)),"r"(phase):"memory"); }while(!d);\n}\n__device__ __forceinline__ void arrive(uint64_t* b) {\n asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];" :: "r"(su(b)):"memory");\n}\n\n__device__ __forceinline__ void tma_x(void* dst,const CUtensorMap* map,int col,int row,uint64_t* b) {\n asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" :: "r"(su(dst)),"l"(map),"r"(col),"r"(row),"r"(su(b)):"memory");\n}\ntemplate<int Q=64> __device__ __forceinline__ uint64_t desc(const void* p) {\n return uint64_t(su(p)>>4) | (uint64_t(1)<<16) | (uint64_t(Q)<<32) | (uint64_t(Q==64?1:2)<<62);\n}\n\ntemplate<int Q> __global__ void pack_q(const uint4* w,uint4* p,int n,int k){\n for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(n)*k/8;i+=size_t(gridDim.x)*blockDim.x){\n  int seg=i%(Q/8),row=(i/(Q/8))%n,kb=i/((Q/8)*n);p[i]=w[size_t(row)*(k/8)+kb*(Q/8)+seg];\n }\n}\n__device__ __forceinline__ void bulk(void* dst,const void* src,int bytes,uint64_t* b,int expected=-1) {\n asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" :: "r"(su(b)),"r"(expected<0?bytes:expected):"memory");\n asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" :: "r"(su(dst)),"l"(src),"r"(bytes),"r"(su(b)):"memory");\n}\n// Exact BF16 bit permutation into contiguous, already swizzled TMA stages.\n__global__ void pack_stage(const uint4* w,uint4* p,int n,int k,int r,int ck,int splits) {\n int chunks=k/(splits*ck),wb=r*ck/8;\n for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(n)*k/8;i+=size_t(gridDim.x)*blockDim.x){\n  int q=i%wb,seg=q%8,row=(q/8)%r,kb=q/(8*r),chunk=(i/wb)%chunks,item=i/(wb*chunks);\n  int rb=item/splits,sp=item%splits,col=sp*(k/splits)+chunk*ck+kb*64+(seg^((kb*r+row)&7))*8;\n  p[i]=w[size_t(rb*r+row)*(k/8)+col/8];\n }\n}\n\n}\n\n\n\nnamespace r39 {\ntemplate<int N> __device__ __forceinline__ void mma(float (&c)[N/2],uint64_t a,uint64_t b);\n// Generated inline PTX; N is the token tile extent.\ntemplate<> __device__ __forceinline__ void mma<8>(float (&c)[4],uint64_t a,uint64_t b) {\n asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "l"(a),"l"(b):"memory");\n}\ntemplate<> __device__ __forceinline__ void mma<16>(float (&c)[8],uint64_t a,uint64_t b) {\n asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]) : "l"(a),"l"(b):"memory");\n}\ntemplate<> __device__ __forceinline__ void mma<32>(float (&c)[16],uint64_t a,uint64_t b) {\n asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]) : "l"(a),"l"(b):"memory");\n}\n\ntemplate<int N> __device__ __forceinline__ void keep(float (&c)[N]) {\n #pragma unroll\n for(int i=0;i<N;++i)asm volatile("" : "+f"(c[i]) :: "memory");\n}\ntemplate<int T,int R,int CK,int D,int S,int WG=1,bool NORMAL=false> struct Cfg {\n static constexpr int RT=(R+63)/64,PERWG=NORMAL?((T+63)/64+WG-1)/WG:(RT+WG-1)/WG,NT=WG*128+32,ACC=NORMAL?R/2:T/2;\n static constexpr int Q=CK==32?32:64,WB=R*CK*2,XPAD=((T*CK*2+1023)/1024)*1024;\n // Pad the final weight slice so the last m64 can read unused rows safely.\n static constexpr int WPAD=((WB+(NORMAL?0:(RT*64-R)*Q*2)+1023)/1024)*1024;\n static constexpr int SLOT=WPAD+XPAD,PART=T*R*4,RING=D*SLOT+2*D*8,SMEM=RING>PART?RING:PART;\n static constexpr int RECV_OFF=((RING+8+15)/16)*16,RECV=(S-1)*WG*128*PERWG*ACC*4;\n static constexpr int SMEM_LEAN=RECV_OFF+RECV>SMEM?RECV_OFF+RECV:SMEM;\n};\ntemplate<int T,int R,int CK,int D,int S,int WG,bool BULK,bool XTMA,bool NORMAL>\n__device__ __forceinline__ void issue_weight(uint8_t* sm,uint64_t* full,uint64_t* empty,\n const CUtensorMap* map,const uint8_t* packed,int chunks,int row,int kbeg,int it) {\n using C=Cfg<T,R,CK,D,S,WG,NORMAL>;int slot=it%D;\n wait(empty+slot,((it/D)&1)^1);\n asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n if((threadIdx.x&31)==0){\n  if constexpr(BULK)bulk(sm+slot*C::SLOT,packed+((size_t(row/R)*S+(blockIdx.x%S))*chunks+it)*C::WB,C::WB,full+slot,C::WB+(XTMA?T*CK*2:0));\n }\n}\n\n__device__ __forceinline__ float4 peer4(const float* p,int rank) {\n uint32_t a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(a):"r"(su(p)),"r"(rank));\n float4 v;asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;\n}\n\n__device__ __forceinline__ void peer_store4(float* p,int rank,float4 v) {\n uint32_t a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(a):"r"(su(p)),"r"(rank));\n asm volatile("st.shared::cluster.v4.f32 [%0],{%1,%2,%3,%4};" :: "r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");\n}\n__device__ __forceinline__ void store4(__nv_bfloat16* p,float4 v) {\n __nv_bfloat162 a=__floats2bfloat162_rn(v.x,v.y),b=__floats2bfloat162_rn(v.z,v.w);\n *reinterpret_cast<uint2*>(p)=make_uint2(*reinterpret_cast<uint32_t*>(&a),*reinterpret_cast<uint32_t*>(&b));\n}\n\n// Exactly the pooler rounding boundary used by the control\'s fused epilogue:\n// p = BF16(FP32 split sum), q = BF16(float(p) * gain), norm += sum(float(p)^2).\ntemplate<int R,int NT,bool FUSED>\n__device__ __forceinline__ void finish(float* part,__nv_bfloat16* y,const float* gain,float* norm,\n int tile,int row,int mt,int n) {\n int tid=threadIdx.x;\n if constexpr(FUSED){\n  for(int tok=tid/32;tok<mt;tok+=NT/32){\n   float sq=0;int lane=tid&31;\n   for(int col=lane*4;col<R;col+=128){\n    float4 v=*reinterpret_cast<float4*>(part+tok*R+col);\n    float4 g=*reinterpret_cast<const float4*>(gain+row+col);\n    float a=__bfloat162float(__float2bfloat16_rn(v.x)),b=__bfloat162float(__float2bfloat16_rn(v.y));\n    float c=__bfloat162float(__float2bfloat16_rn(v.z)),d=__bfloat162float(__float2bfloat16_rn(v.w));\n    sq+=a*a+b*b+c*c+d*d;\n    store4(y+size_t(tile+tok)*n+row+col,make_float4(a*g.x,b*g.y,c*g.z,d*g.w));\n   }\n   #pragma unroll\n   for(int off=16;off>0;off>>=1)sq+=__shfl_down_sync(0xffffffffu,sq,off);\n   if(lane==0)atomicAdd(norm+tile+tok,sq);\n  }\n }else{\n  for(int vi=tid;vi<mt*R/4;vi+=NT){int i=vi*4;store4(y+size_t(tile+i/R)*n+row+i%R,*reinterpret_cast<float4*>(part+i));}\n }\n}\ntemplate<int T,int R,int CK,int D,int S,int WG=1,int PIPE=2,bool BULK=false,bool XTMA=true,bool FUSED=false,bool NORMAL=false,bool LEAN=false>\n__global__ void __launch_bounds__(Cfg<T,R,CK,D,S,WG,NORMAL>::NT)\ngemm(const __grid_constant__ CUtensorMap map,const __grid_constant__ CUtensorMap xmap,const uint8_t* packed,const __nv_bfloat16* __restrict__ x,\n __nv_bfloat16* __restrict__ y,int m,int n,int k,int xs,const float* gain,float* norm,int ys) {\n using C=Cfg<T,R,CK,D,S,WG,NORMAL>;\n extern __shared__ __align__(1024) uint8_t sm[];\n uint64_t* full=reinterpret_cast<uint64_t*>(sm+D*C::SLOT),*empty=full+D;\n float* part=reinterpret_cast<float*>(sm);\n int tid=threadIdx.x,rank=blockIdx.x%S,unit=blockIdx.x/S,tiles=(m+T-1)/T;\n if(ys>n){for(int vi=blockIdx.x*C::NT+tid;vi<m*(ys-n);vi+=gridDim.x*C::NT){int tok=vi/(ys-n),col=vi%(ys-n);y[size_t(tok)*ys+n+col]=__float2bfloat16_rn(0.f);}}\n int row=m<=T?unit*R:(unit/tiles)*R,tile=m<=T?0:(unit%tiles)*T;\n int chunks=k/(S*CK),kbeg=rank*(k/S/C::Q),mt=min(T,m-tile);\n const __nv_bfloat16* xx=x+size_t(tile)*xs;\n const bool pdl_consumer=true;\n if(tid==0){for(int s=0;s<D;++s){init(full+s,XTMA?1:33);init(empty+s,WG*128);}\n  if constexpr(LEAN&&S>1)init(reinterpret_cast<uint64_t*>(sm+C::RING),(S-1)*WG*128);\n  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}\n float acc[C::PERWG][C::ACC];\n __syncthreads();\n if constexpr(LEAN&&S>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");\n if(tid>=WG*128) {\n  int prime=min(chunks,D);\n  // Queue every first-ring weight load before issuing the activation copies.\n  for(int it=0;it<prime;++it)issue_weight<T,R,CK,D,S,WG,BULK,XTMA,NORMAL>(sm,full,empty,&map,packed,chunks,row,kbeg,it);\n  __syncwarp();\n  if((tid&31)==0 && ((n==2304 && k==8192) || FUSED))cudaTriggerProgrammaticLaunchCompletion();\n  // Weight copies depend only on immutable weights. Activations are read\n  // through TMA only after the producer\'s complete writes are visible.\n  if(pdl_consumer){cudaGridDependencySynchronize();asm volatile("fence.proxy.async.global;" ::: "memory");}\n  for(int it=0;it<prime;++it){\n   if constexpr(XTMA){if((tid&31)==0)for(int kb=0;kb<CK/C::Q;++kb)tma_x(sm+(it%D)*C::SLOT+C::WPAD+kb*T*C::Q*2,&xmap,kbeg*C::Q+it*CK+kb*C::Q,tile,full+it%D);}\n  }\n  for(int it=prime;it<chunks;++it){issue_weight<T,R,CK,D,S,WG,BULK,XTMA,NORMAL>(sm,full,empty,&map,packed,chunks,row,kbeg,it);__syncwarp();if constexpr(XTMA){if((tid&31)==0)for(int kb=0;kb<CK/C::Q;++kb)tma_x(sm+(it%D)*C::SLOT+C::WPAD+kb*T*C::Q*2,&xmap,kbeg*C::Q+it*CK+kb*C::Q,tile,full+it%D);}\n  }\n } else {\n  int wg=tid/128;\n  #pragma unroll\n  for(int r=0;r<C::PERWG;++r)\n   #pragma unroll\n   for(int j=0;j<C::ACC;++j)acc[r][j]=0;\n  #pragma unroll\n  for(int r=0;r<C::PERWG;++r)keep(acc[r]);\n  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n  const uint64_t shared_desc=desc<C::Q>(sm);\n  for(int it=0;it<chunks;++it) {\n   int slot=it%D;wait(full+slot,(it/D)&1);uint64_t stage_desc=shared_desc+uint64_t(slot)*(C::SLOT/16);\n   #pragma unroll\n   for(int kb=0;kb<CK/C::Q;++kb) {\n    #pragma unroll\n    for(int kk=0;kk<C::Q/16;++kk) {\n     uint64_t bd=stage_desc+(C::WPAD/16)+kb*T*C::Q/8+kk*2;\n     #pragma unroll\n     for(int r=0;r<C::PERWG;++r) {\n      int rr=wg*C::PERWG+r;\n      if constexpr(NORMAL){}else{\n       if(rr<C::RT)mma<T>(acc[r],stage_desc+kb*R*C::Q/8+rr*C::Q*8+kk*2,bd);\n      }\n     }\n    }\n   }\n   asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n   if(it>=PIPE){\n    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(PIPE):"memory");\n    arrive(empty+(it-PIPE)%D);\n   }\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n  #pragma unroll\n  for(int r=0;r<C::PERWG;++r)keep(acc[r]);\n  for(int it=max(0,chunks-PIPE);it<chunks;++it)arrive(empty+it%D);\n }\n\n if constexpr(LEAN&&S>1){\n  // r55: one-way DSMEM split-K reduction (see r55_src.py).\n  asm volatile("barrier.cluster.wait.aligned;":::"memory");\n  uint64_t* rbar=reinterpret_cast<uint64_t*>(sm+C::RING);\n  float* recv=reinterpret_cast<float*>(sm+C::RECV_OFF);\n  constexpr int PER=C::PERWG*C::ACC;\n  if(rank!=0){\n   if(tid<WG*128){\n    uint32_t dst,rb;\n    asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dst):"r"(su(recv+((rank-1)*WG*128+tid)*PER)),"r"(0));\n    #pragma unroll\n    for(int r=0;r<C::PERWG;++r)\n     #pragma unroll\n     for(int j=0;j<C::ACC;j+=4)\n      asm volatile("st.shared::cluster.v4.f32 [%0],{%1,%2,%3,%4};" :: "r"(dst+(r*C::ACC+j)*4),"f"(acc[r][j]),"f"(acc[r][j+1]),"f"(acc[r][j+2]),"f"(acc[r][j+3]):"memory");\n    asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(rb):"r"(su(rbar)),"r"(0));\n    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _,[%0];" :: "r"(rb):"memory");\n   }\n   return;\n  }\n  // Rank 0: every WGMMA read and producer write of the ring is complete past this barrier.\n  __syncthreads();\n  if(tid<WG*128){\n   uint32_t done;\n   do{asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" : "=r"(done):"r"(su(rbar)),"r"(0):"memory");}while(!done);\n   #pragma unroll\n   for(int s=0;s<S-1;++s){\n    const float* src=recv+(s*WG*128+tid)*PER;\n    #pragma unroll\n    for(int r=0;r<C::PERWG;++r)\n     #pragma unroll\n     for(int j=0;j<C::ACC;j+=4){float4 v=*reinterpret_cast<const float4*>(src+r*C::ACC+j);acc[r][j]+=v.x;acc[r][j+1]+=v.y;acc[r][j+2]+=v.z;acc[r][j+3]+=v.w;}\n   }\n   int wg=tid/128,wt=tid%128,lane=tid%32;\n   #pragma unroll\n   for(int r=0;r<C::PERWG;++r) {\n    int rr=(wg*C::PERWG+r)*64+(wt/32)*16+lane/4;\n    #pragma unroll\n    for(int g=0;g<(NORMAL?R:T)/8;++g)\n     #pragma unroll\n     for(int h=0;h<2;++h)\n      #pragma unroll\n      for(int e=0;e<2;++e) {\n       int col=g*8+(lane%4)*2+e,rout=rr+h*8;\n       if constexpr(NORMAL){}\n       else {if(rout<R)part[col*R+rout]=acc[r][g*4+h*2+e];}\n      }\n   }\n  }\n  __syncthreads();\n  finish<R,C::NT,FUSED>(part,y,gain,norm,tile,row,mt,ys);\n  return;\n }\n // All WGMMA reads and all producer writes finish before reusing the ring.\n __syncthreads();\n if(tid<WG*128){\n  int wg=tid/128,wt=tid%128,lane=tid%32;\n  #pragma unroll\n  for(int r=0;r<C::PERWG;++r) {\n   int rr=(wg*C::PERWG+r)*64+(wt/32)*16+lane/4;\n   #pragma unroll\n   for(int g=0;g<(NORMAL?R:T)/8;++g)\n    #pragma unroll\n    for(int h=0;h<2;++h)\n     #pragma unroll\n     for(int e=0;e<2;++e) {\n      int col=g*8+(lane%4)*2+e,rout=rr+h*8;\n      if constexpr(NORMAL){}\n      else {if(rout<R)part[col*R+rout]=acc[r][g*4+h*2+e];}\n     }\n  }\n }\n __syncthreads();\n if constexpr(S>1) {\n  auto cluster=cg::this_cluster();cluster.sync();\n  // Each block owns disjoint 4-value stripes. Every output sums split 0..S-1.\n  // A stripe\'s owner is its only reader, so it may replace that stripe at rank 0.\n  for(int vi=rank*C::NT+tid;vi<mt*R/4;vi+=S*C::NT){\n   int i=vi*4;float4 sum=rank==0?*reinterpret_cast<float4*>(part+i):peer4(part+i,0);\n   #pragma unroll\n   for(int s=1;s<S;++s){float4 v=s==rank?*reinterpret_cast<float4*>(part+i):peer4(part+i,s);sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;}\n   if(rank==0)*reinterpret_cast<float4*>(part+i)=sum;else peer_store4(part+i,0,sum);\n  }\n  cluster.sync();\n  if(rank==0)finish<R,C::NT,FUSED>(part,y,gain,norm,tile,row,mt,ys);\n  // Remote readers finish before any peer block can release its shared allocation.\n  cluster.sync();\n } else {\n  finish<R,C::NT,FUSED>(part,y,gain,norm,tile,row,mt,ys);\n }\n}\ntemplate<int T,int R,int CK,int D,int S,int WG=1,int PIPE=2,bool BULK=false,bool XTMA=true,bool FUSED=false,bool NORMAL=false,bool LEAN=false>\ninline void launch(const CUtensorMap& map,const __nv_bfloat16* x,__nv_bfloat16* y,int m,int n,int k,int xs,cudaStream_t st,const uint8_t* packed=nullptr,const float* gain=nullptr,float* norm=nullptr,int ys=0) {\n using C=Cfg<T,R,CK,D,S,WG,NORMAL>;auto fn=gemm<T,R,CK,D,S,WG,PIPE,BULK,XTMA,FUSED,NORMAL,LEAN>;\n constexpr int SMEM=LEAN?C::SMEM_LEAN:C::SMEM;\n check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(n/R*S*((m+T-1)/T),1);cfg.blockDim=C::NT;cfg.dynamicSmemBytes=SMEM;cfg.stream=st;\n cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=S;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;\n if constexpr(S>1){cfg.attrs=attr;cfg.numAttrs=1;}\n if(true){int ai=cfg.numAttrs;attr[ai].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[ai].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;++cfg.numAttrs;}\n auto xmap=activation_map(x,m,k,xs,T,C::Q);\n check(cudaLaunchKernelEx(&cfg,fn,map,xmap,packed,x,y,m,n,k,xs,gain,norm,ys?ys:n));\n}\n}\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <cstring>\nat::Tensor r39_map(at::Tensor p,int64_t n,int64_t k,int64_t r,int64_t ck){\n auto map=r39::weight_map(p.data_ptr(),n,k,r,ck);\n auto t=at::empty({int64_t(sizeof(CUtensorMap))},at::TensorOptions().dtype(at::kByte).device(at::kCPU));\n std::memcpy(t.data_ptr(),&map,sizeof(map));return t;\n}\nvoid r39_pack(at::Tensor w,at::Tensor p,int64_t r,int64_t ck,int64_t splits,bool bulk){\n auto st=at::cuda::getCurrentCUDAStream();\n if(bulk)r39::pack_stage<<<256,256,0,st>>>((const uint4*)w.data_ptr(),(uint4*)p.data_ptr(),w.size(0),w.size(1),r,ck,splits);\n else r39::pack_q<64><<<256,256,0,st>>>((const uint4*)w.data_ptr(),(uint4*)p.data_ptr(),w.size(0),w.size(1));\n r39::check(cudaGetLastError());\n}\nvoid r39_run(at::Tensor x,at::Tensor p,at::Tensor map,at::Tensor y,at::Tensor gain,at::Tensor norm,int64_t id,bool fused){\n c10::cuda::CUDAGuard guard(x.device());CUtensorMap desc;std::memcpy(&desc,map.data_ptr(),sizeof(desc));\n auto st=at::cuda::getCurrentCUDAStream();auto xx=(const __nv_bfloat16*)x.data_ptr();auto yy=(__nv_bfloat16*)y.data_ptr();\n int m=x.size(0),ys=y.size(1),k=x.size(1),n=(k==4096 && m<=8)?1024:ys,xs=x.stride(0);auto packed=(const uint8_t*)p.data_ptr();\n const float* gg=fused?gain.data_ptr<float>():nullptr;float* nn=fused?norm.data_ptr<float>():nullptr;\n switch(id){\ncase 0: r39::launch<16,36,128,10,2,1,2,true,true,false,false,false>(desc,xx,yy,m,n,k,xs,st,packed,gg,nn,ys);break;\ncase 1: r39::launch<32,36,128,10,2,1,2,true,true,false,false,false>(desc,xx,yy,m,n,k,xs,st,packed,gg,nn,ys);break;\ncase 2: r39::launch<8,32,256,5,1,1,2,true,true,true,false,false>(desc,xx,yy,m,n,k,xs,st,packed,gg,nn,ys);break;\ncase 3: r39::launch<8,64,256,5,4,1,2,true,true,false,false,false>(desc,xx,yy,m,n,k,xs,st,packed,gg,nn,ys);break;\ncase 4: r39::launch<32,36,128,10,2,1,1,true,true,false,false,true>(desc,xx,yy,m,n,k,xs,st,packed,gg,nn,ys);break;\ndefault:throw std::runtime_error("bad r39 configuration");}\nr39::check(cudaGetLastError());}\n'
R39_CONFIGS = [[16, 36, 128, 10, 2, 1, 2, True, True, False], [32, 36, 128, 10, 2, 1, 2, True, True, False], [8, 32, 256, 5, 1, 1, 2, True, True, True], [8, 64, 256, 5, 4, 1, 2, True, True, False], [32, 36, 128, 10, 2, 1, 1, True, True, False]]
# r55: id 4 = id 1's geometry with the LEAN cluster split-K epilogue (one DSMEM push, one remote arrive)
R39_DISPATCH = {('qkv_gate', 16): 0, ('qkv_gate', 32): 4, ('pooler', 1): 2, ('unpooler', 8): 3}
_r39_module = None

def _r39_ext():
    global _r39_module
    if _r39_module is None:
        _r39_module = load_inline(name='r55_lean_b6ac713570f3_p247', cpp_sources=R39_CPP_SRC,
            cuda_sources=R39_CUDA_SRC, functions=["r39_map", "r39_pack", "r39_run"],
            extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_ldflags=["-lcuda"], with_cuda=True, verbose=False)
    return _r39_module

_r39_control_prepare_dense = _r30_prepare_dense
_r39_control_project = _r30_project

def _r30_prepare_dense(dense):
    plans = _r39_control_prepare_dense(dense)
    ext = _r39_ext()
    packed = {}
    selected = {}
    dummy = torch.empty((0,), dtype=torch.float32, device=dense["pooler"].device)
    for (layer, tokens), cid in R39_DISPATCH.items():
        t,r,ck,d,sp,wg,pipe,bulk,xtma,fused = R39_CONFIGS[cid]
        w = dense[layer]
        if layer == "unpooler" and tokens <= SLICED_UNPOOL_MAX_TOKENS:
            w = w[:UNPOOL_SLICE]
        n,k = w.shape
        if n%r or k%(sp*ck):
            continue
        key = (layer,n,r,ck,sp,bulk)
        if key not in packed:
            pp = torch.empty((k//64,n,64), dtype=w.dtype, device=w.device)
            ext.r39_pack(w,pp,r,ck,sp,bulk)
            packed[key] = pp
        pp = packed[key]
        selected[(layer,cid)] = (pp,ext.r39_map(pp,n,k,r,ck),dummy)
    plans["r39"] = selected
    return plans

def _r30_project(x,plans,layer,n,gain=None,norm=None):
    m,k = x.shape
    bucket = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else m
    cid = R39_DISPATCH.get((layer,bucket))
    selected = plans.get("r39",{})
    if cid is not None and (layer,cid) in selected and x.stride(1)==1 and x.stride(0)%8==0:
        pp,mp,dummy = selected[(layer,cid)]
        if n==pp.shape[1] and k==pp.shape[0]*64:
            out = torch.empty((m,HIDDEN if layer == "unpooler" and m<=8 else n), dtype=torch.bfloat16, device=x.device)
            fused = gain is not None
            _r39_ext().r39_run(x,pp,mp,out,gain if fused else dummy,norm if fused else dummy,cid,fused)
            return out
    return _r39_control_project(x,plans,layer,n,gain,norm)


# ---------------------------------------------------------------- r86: our cuBLASLt pins (Council r86, claude seat)
# b1's mechanism (muse_bf16_proj/candidates/b1, after r57's): a pin is a sealed tuple that SELECTS one of this
# machine's own cuBLASLt heuristic results. It is queried at its source shape under its preferences, matched on all
# nine algo-config attributes, re-bound to the layer's (m, n) by AlgoCheck when it came from a neighbouring shape,
# behind a cuBLASLt version check and a proof against FP64 in prepare(); anything else keeps the control's path.
# Operands stay BF16, accumulation FP32, the output rounds to BF16 once: cuBLAS's own algorithms. Pins exist only
# where the result feeds neither the KV cache nor routing: the pooler (beside the router, after the boundary) and
# the unpooler (after the MoE), at exactly 128 and 256 tokens; every other token count runs the control's code.
R86_LT_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>

namespace r86lt {
struct Slot {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo;
  size_t ws = 0;
  int a_is_x = 0, layout = 0, fp32 = 0;
  int64_t m = 0, n = 0, k = 0;
};
static std::vector<Slot> g_slots;

static bool ok(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; }

static void destroy(Slot& s) {
  if (s.op) cublasLtMatmulDescDestroy(s.op);
  if (s.a) cublasLtMatrixLayoutDestroy(s.a);
  if (s.b) cublasLtMatrixLayoutDestroy(s.b);
  if (s.c) cublasLtMatrixLayoutDestroy(s.c);
  s.op = nullptr; s.a = s.b = s.c = nullptr;
}

static bool mk_layout(cublasLtMatrixLayout_t* L, cudaDataType_t t, int64_t rows, int64_t cols, int64_t ld, bool row) {
  if (!ok(cublasLtMatrixLayoutCreate(L, t, rows, cols, ld))) return false;
  if (row) {
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    if (!ok(cublasLtMatrixLayoutSetAttribute(*L, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)))) return false;
  }
  return true;
}

// out[m, n] (row-major) = x[m, k] (row-major) @ W[n, k]^T. W is given [n, k] row-major ("W") or pre-transposed
// [k, n] row-major ("Wt"). Layouts:
//   0: col-major, A = W (op T), B = x, D [n, m] col-major          (torch.mm's own mapping)
//   1: col-major, A = Wt (op N), B = x, D [n, m] col-major
//   2: row-order, A = x [m, k], B = W [n, k] (op T), D [m, n] row-order
//   3: row-order, A = x [m, k], B = Wt [k, n], D [m, n] row-order
//   4: A = x seen col-major [k, m] (op T), B = W seen col-major [k, n], D [m, n] row-order
//   5: A = x seen col-major [k, m] (op T), B = Wt seen col-major [n, k] (op T), D [m, n] row-order
static bool describe(Slot& s, int64_t m, int64_t n, int64_t k, int fp32, int layout) {
  s.m = m; s.n = n; s.k = k; s.fp32 = fp32; s.layout = layout;
  cudaDataType_t dt = fp32 ? CUDA_R_32F : CUDA_R_16BF;
  if (!ok(cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F))) return false;
  cublasOperation_t ta = CUBLAS_OP_N, tb = CUBLAS_OP_N;
  bool good = true;
  switch (layout) {
    case 0: ta = CUBLAS_OP_T; s.a_is_x = 0;
      good = mk_layout(&s.a, CUDA_R_16BF, k, n, k, false) && mk_layout(&s.b, CUDA_R_16BF, k, m, k, false)
          && mk_layout(&s.c, dt, n, m, n, false); break;
    case 1: s.a_is_x = 0;
      good = mk_layout(&s.a, CUDA_R_16BF, n, k, n, false) && mk_layout(&s.b, CUDA_R_16BF, k, m, k, false)
          && mk_layout(&s.c, dt, n, m, n, false); break;
    case 2: tb = CUBLAS_OP_T; s.a_is_x = 1;
      good = mk_layout(&s.a, CUDA_R_16BF, m, k, k, true) && mk_layout(&s.b, CUDA_R_16BF, n, k, k, true)
          && mk_layout(&s.c, dt, m, n, n, true); break;
    case 3: s.a_is_x = 1;
      good = mk_layout(&s.a, CUDA_R_16BF, m, k, k, true) && mk_layout(&s.b, CUDA_R_16BF, k, n, n, true)
          && mk_layout(&s.c, dt, m, n, n, true); break;
    case 4: ta = CUBLAS_OP_T; s.a_is_x = 1;
      good = mk_layout(&s.a, CUDA_R_16BF, k, m, k, false) && mk_layout(&s.b, CUDA_R_16BF, k, n, k, false)
          && mk_layout(&s.c, dt, m, n, n, true); break;
    case 5: ta = CUBLAS_OP_T; tb = CUBLAS_OP_T; s.a_is_x = 1;
      good = mk_layout(&s.a, CUDA_R_16BF, k, m, k, false) && mk_layout(&s.b, CUDA_R_16BF, n, k, n, false)
          && mk_layout(&s.c, dt, m, n, n, true); break;
    default: good = false;
  }
  good = good && ok(cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)))
              && ok(cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  return good;
}

static int64_t rd(const cublasLtMatmulAlgo_t* a, cublasLtMatmulAlgoConfigAttributes_t attr) {
  size_t need = 0;
  if (!ok(cublasLtMatmulAlgoConfigGetAttribute(a, attr, nullptr, 0, &need)) || need == 0 || need > 8) return -1;
  uint64_t v = 0;
  size_t w = 0;
  if (!ok(cublasLtMatmulAlgoConfigGetAttribute(a, attr, &v, need, &w))) return -1;
  if (need == 2) return int64_t(uint16_t(v));
  if (need == 4) return int64_t(int32_t(uint32_t(v)));
  return int64_t(v);
}

static const cublasLtMatmulAlgoConfigAttributes_t kAttrs[9] = {
    CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

static std::vector<int64_t> row_of(int64_t slot, const Slot& s, float waves) {
  std::vector<int64_t> r = {slot, int64_t(s.ws), int64_t(waves * 1000.f)};
  for (int i = 0; i < 9; ++i) r.push_back(rd(&s.algo, kAttrs[i]));
  return r;
}
}  // namespace r86lt

int64_t lt_version() { return int64_t(cublasLtGetVersion()); }

// Heuristic query: one stored slot per result. Row: [slot, ws, waves*1000, id, tile, splitk, red, swz, custom,
// stages, inner, cluster]. A failed query returns [[-code]].
std::vector<std::vector<int64_t>> lt_query(int64_t m, int64_t n, int64_t k, int64_t fp32, int64_t layout,
                                           int64_t req, int64_t ws_max, int64_t red_mask) {
  using namespace r86lt;
  std::vector<std::vector<int64_t>> out;
  Slot base;
  if (!describe(base, m, n, k, int(fp32), int(layout))) { destroy(base); return {{-1}}; }
  cublasLtMatmulPreference_t pref = nullptr;
  if (!ok(cublasLtMatmulPreferenceCreate(&pref))) { destroy(base); return {{-2}}; }
  uint64_t wsb = uint64_t(ws_max);
  uint32_t mask = uint32_t(red_mask);
  bool good = ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)))
      && ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
  std::vector<cublasLtMatmulHeuristicResult_t> res(size_t(req > 0 ? req : 1));
  int got = 0;
  cublasStatus_t st = CUBLAS_STATUS_INVALID_VALUE;
  if (good) st = cublasLtMatmulAlgoGetHeuristic(at::cuda::getCurrentCUDABlasLtHandle(), base.op, base.a, base.b,
                                                base.c, base.c, pref, int(res.size()), res.data(), &got);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS) { destroy(base); return {{-100 - int64_t(st)}}; }
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > size_t(ws_max)) continue;
    Slot s;
    if (!describe(s, m, n, k, int(fp32), int(layout))) { destroy(s); continue; }
    s.algo = res[i].algo;
    s.ws = res[i].workspaceSize;
    g_slots.push_back(s);
    out.push_back(row_of(int64_t(g_slots.size() - 1), s, res[i].wavesCount));
  }
  destroy(base);
  return out;
}

// AlgoCheck of a stored algo against the same problem at another m (and n, if n > 0): [status, ws]; with keep, a new
// slot bound to that problem (same algo handle) is stored and returned as a third element.
std::vector<int64_t> lt_rebind(int64_t slot, int64_t m, int64_t n, int64_t keep) {
  using namespace r86lt;
  if (slot < 0 || slot >= int64_t(g_slots.size())) return {-1};
  const Slot& src = g_slots[size_t(slot)];
  Slot s;
  if (!describe(s, m, n > 0 ? n : src.n, src.k, src.fp32, src.layout)) { destroy(s); return {-2}; }
  s.algo = src.algo;
  cublasLtMatmulHeuristicResult_t r;
  std::memset(&r, 0, sizeof(r));
  cublasStatus_t st = cublasLtMatmulAlgoCheck(at::cuda::getCurrentCUDABlasLtHandle(), s.op, s.a, s.b, s.c, s.c,
                                              &s.algo, &r);
  std::vector<int64_t> out = {int64_t(st), int64_t(r.workspaceSize)};
  if (st == CUBLAS_STATUS_SUCCESS && keep) {
    s.ws = r.workspaceSize;
    g_slots.push_back(s);
    out.push_back(int64_t(g_slots.size() - 1));
  } else {
    destroy(s);
  }
  return out;
}

// y = x @ W^T (+ beta * y): w is W [n, k] or Wt [k, n] as the slot's layout needs; y [m, n] row-major.
void lt_run(int64_t slot, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws, double beta) {
  using namespace r86lt;
  TORCH_CHECK(slot >= 0 && slot < int64_t(g_slots.size()), "r86lt: bad slot");
  Slot& s = g_slots[size_t(slot)];
  TORCH_CHECK(ws.numel() >= int64_t(s.ws), "r86lt: workspace too small");
  TORCH_CHECK(x.size(0) == s.m && x.size(1) == s.k && y.size(0) == s.m && y.size(1) == s.n, "r86lt: shape");
  const float alpha = 1.f, bt = float(beta);
  const void* A = s.a_is_x ? x.data_ptr() : w.data_ptr();
  const void* B = s.a_is_x ? w.data_ptr() : x.data_ptr();
  cublasStatus_t st = cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), s.op, &alpha, A, s.a, B, s.b, &bt,
                                     y.data_ptr(), s.c, y.data_ptr(), s.c, &s.algo, ws.data_ptr(), size_t(ws.numel()),
                                     at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "r86lt: cublasLtMatmul status ", int(st));
}
"""
R86_LT_VERSION = 130101  # the judge's cuBLASLt (r57's sealed version; b1's lab 1, job 4e7e19568f514ab5)
# (layer, tokens) -> [layout, source m, source n, max workspace, reduction mask, the nine algo attributes (id, tile,
# split-K, reduction, swizzle, custom option, stages, inner shape, cluster shape)]: b1's lab-1 winners on the judge's
# H200 (plan_v17a.json; kept by bf16_v17a's judge check 28446e3bbfc24d34). pooler 128: nvjet 64x64 tile, 1x2
# cluster, NN on the pre-transposed weight (b1: 20.16 us vs 24.86 for cuBLAS's default); pooler 256: 144x64 tile,
# 1x4 cluster, TN (26.30 vs 30.59). Neither splits K, and neither needs a workspace.
R86_PINS = {
    ("pooler", 128): [1, 96, 4096, 0, 7, [66, 15, 1, 0, 0, 3, 35, 0, 5]],
    ("pooler", 256): [0, 512, 2048, 0, 7, [66, 183, 1, 0, 0, 2, 35, 0, 8]],
}
# (layer, tokens): torch.mm on the losslessly pre-transposed weight, i.e. cuBLAS's own heuristic on the NN problem
# (b1's lab 1: unpooler 128 17.95 us vs 19.14 for the TN default).
R86_MM_NN = (("unpooler", 128),)
R86_WS_BYTES = 1 << 20

_r86_module = None
_r86_box = {}


def _r86_lt_ext():
    global _r86_module
    if _r86_module is None:
        _r86_module = load_inline(name="r86_lt_pins_v1", cpp_sources=R86_LT_CPP_SRC,
                                  functions=["lt_version", "lt_query", "lt_rebind", "lt_run"], with_cuda=True,
                                  extra_ldflags=["-lcublasLt"], extra_cflags=["-O2"], verbose=False)
    return _r86_module


def _r86_build():
    """prepare()'s build thread: never raises; a failed build keeps every control path."""
    try:
        _r86_box["ext"] = _r86_lt_ext()
    except Exception as exc:  # noqa: BLE001
        _r86_box["err"] = repr(exc)[-200:]


def _r86_proof_input(m, k, seed):
    """Random activations with probe rows (one power of two: the output row is a weight column, exact in FP32)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device="cuda")
    for r in range(0, m, 7):
        x[r].zero_()
        x[r, (37 * r + 11) % k] = 8.0
    return x.to(torch.bfloat16)


def _r86_close(out, x, w, tol=3e-3, probe_tol=1e-6):
    """Rel L2 against FP64 within tol, every row within 5 tol (checks.py's floor), probe rows within probe_tol."""
    ref = x.double() @ w.double().t()
    d = out.double() - ref
    if not bool(torch.isfinite(d).all()):
        return False
    rn = ref.norm(dim=-1)
    if float(d.norm() / ref.norm().clamp(min=1e-30)) > tol:
        return False
    if float((d.norm(dim=-1) / torch.maximum(rn, 0.1 * rn.mean()).clamp(min=1e-30)).max()) > 5 * tol:
        return False
    probe = (x != 0).sum(-1) == 1
    return not bool(probe.any()) or float((d[probe].norm(dim=-1) / rn[probe].clamp(min=1e-30)).max()) <= probe_tol


def _r86_slot(ext, m, n, k, pin):
    """The pinned heuristic result for (m, n, k): queried at its source shape under its preferences, matched on all
    nine algo-config attributes, re-bound to (m, n) when it came from another shape. None if absent."""
    layout, src_m, src_n, wsp, mask, tup = pin
    for r in ext.lt_query(src_m, src_n, k, 0, layout, 64, wsp, mask):
        if r[0] < 0:
            return None
        if tuple(r[3:]) == tuple(tup):
            if (src_m, src_n) == (m, n):
                return r[0] if r[1] <= R86_WS_BYTES else None
            rb = ext.lt_rebind(r[0], m, n, 1)
            return rb[2] if len(rb) == 3 and rb[0] == 0 and rb[1] <= R86_WS_BYTES else None
    return None


def _r86_prepare(state):
    """Pins and NN routes proven in place, or None (the control's paths). Prints one short report line."""
    report = {}
    r86 = {"pins": {}, "nn": {}}
    try:
        with torch.no_grad():
            ext = _r86_box.get("ext")
            dense = state["dense"]
            if ext is None:
                report["lt"] = _r86_box.get("err", "no build")[:60]
            elif int(ext.lt_version()) != R86_LT_VERSION:
                report["lt"] = "version %d" % int(ext.lt_version())
            else:
                r86["ext"] = ext
                r86["ws"] = torch.empty((R86_WS_BYTES,), dtype=torch.uint8, device="cuda")
                wts = {}
                for (layer, m), pin in R86_PINS.items():
                    w = dense[layer]
                    n, k = w.shape
                    slot = _r86_slot(ext, m, n, k, pin)
                    if slot is None:
                        continue
                    if pin[0] in (1, 3, 5) and layer not in wts:
                        wts[layer] = w.t().contiguous()  # a lossless BF16 transpose
                    wl = wts[layer] if pin[0] in (1, 3, 5) else w
                    x = _r86_proof_input(m, k, 8600 + m)
                    y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                    ext.lt_run(slot, x, wl, y, r86["ws"], 0.0)
                    if _r86_close(y, x, w):
                        r86["pins"][(layer, m)] = (slot, wl, n, k)
            for layer, m in R86_MM_NN:
                w = dense[layer]
                wt = w.t().contiguous()  # a lossless BF16 transpose
                x = _r86_proof_input(m, w.shape[1], 8700 + m)
                if _r86_close(torch.mm(x, wt), x, w):
                    r86["nn"][(layer, m)] = wt
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - any failure keeps every control path
        report["err"] = repr(exc)[:80]
        r86 = {"pins": {}, "nn": {}}
    report["pins"] = ",".join("%s%d" % key for key in r86["pins"])
    report["nn"] = ",".join("%s%d" % key for key in r86["nn"])
    print("R86 " + " ".join("%s=%s" % kv for kv in report.items()), flush=True)
    return r86 if (r86["pins"] or r86["nn"]) else None


def _r86_project(x, state, layer):
    """x @ W^T through this layer's pin or NN route at x's token count, else None (the caller's control path)."""
    r86 = state.get("r86")
    if r86 is None:
        return None
    m = x.shape[0]
    pin = r86["pins"].get((layer, m))
    wt = r86["nn"].get((layer, m))
    if pin is None and wt is None:
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0):
        return None
    if pin is not None:
        slot, wl, n, k = pin
        if x.shape[1] != k:
            return None
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        r86["ext"].lt_run(slot, x, wl, y, r86["ws"], 0.0)
        return y
    if x.shape[1] != wt.shape[0]:
        return None
    return torch.mm(x, wt)


# ---- r93 projection-only recipe port ----
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Projection kernels derived from NathenFernandes/muse-bf16-proj@86aff75.

import hashlib

R93_W_CUDA = '// dd_cap2_b_\n\n\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define D __device__ __forceinline__\nD uint32_t addr(void* p) { return uint32_t(__cvta_generic_to_shared(p)); }\nD void waitbar(uint32_t b,int p) {\n  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(p) : "memory");\n}\nD void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }\nD uint64_t desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }\nD void tma(uint32_t d,const void* map,int k,int row,uint32_t b,uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(k),"r"(row),"r"(b),"l"(pol) : "memory");\n}\nD uint4 ldw(const uint4* p,uint64_t policy) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p),"l"(policy));\n  return v;\n}\nD uint32_t prmt(uint32_t a,uint32_t b,uint32_t s) {\n  uint32_t d;asm("prmt.b32 %0,%1,%2,%3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;\n}\nD void dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t* a) {\n  uint32_t rotated;\n  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));\n  const uint32_t low_high = (C & 0x87878787u) + T0;\n  const uint32_t high_high = (rotated & 0x87878787u) + T0;\n  a[0] = prmt(L0, low_high, 0x5140u);\n  a[1] = prmt(L0, low_high, 0x7362u);\n  a[2] = prmt(L1, high_high, 0x5140u);\n  a[3] = prmt(L1, high_high, 0x7362u);\n}\nD void patch(uint32_t* a,uint32_t e) {\n  uint32_t reg=(e>>8)&31u,xr=(e&127u)<<(8+((e>>7)&1u)*16);\n  #pragma unroll\n  for(int r=0;r<16;r++) {\n    // r261pg-090: carry the kept W12 predicated escape correction to decode 32.\n    asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, %3; @p xor.b32 %0, %0, %1; }"\n                 : "+r"(a[r]) : "r"(xr), "r"(reg), "r"(uint32_t(r)));\n  }\n}\n\nD void mma32(float* d,uint32_t* a,uint64_t b) {asm volatile("wgmma.fence.sync.aligned; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %32, 1, 1, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %33, 1, 1, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%24,%25,%26,%27}, %34, 1, 1, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%28,%29,%30,%31}, %35, 1, 1, 1, 0; wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(a[4]),"r"(a[5]),"r"(a[6]),"r"(a[7]),"r"(a[8]),"r"(a[9]),"r"(a[10]),"r"(a[11]),"r"(a[12]),"r"(a[13]),"r"(a[14]),"r"(a[15]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6) : "memory");}\n\ntemplate<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>\n__global__ __launch_bounds__(128*WK,CAP) void m32w_gemm(\n    const __grid_constant__ CUtensorMap tx,const uint4* __restrict__ w,\n    const uint32_t* __restrict__ esc,__nv_bfloat16* out,int m,int n,int k,int split,uint32_t t0,uint32_t t1) {\n  if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();\n  extern __shared__ __align__(1024) uint8_t sm[];\n  constexpr int RW=R/16,NT=128*WK,RP=R+4,SB=BN*128,WS=(Q*(SB+8)+1023)/1024*1024,NL=C12?3:4;\n  int tid=threadIdx.x,wg=tid/128,warp=tid%128/32,lane=tid%32;\n  uint32_t base0=addr(sm),base=base0+wg*WS,full=base+Q*SB;\n  int rank=blockIdx.x%split,nt=blockIdx.x/split,mt=blockIdx.y;\n  int kb0=(k/64)*(rank*WK+wg)/(split*WK),nkb=(k/64)*(rank*WK+wg+1)/(split*WK)-kb0;\n  uint64_t pw,px;\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(pw));\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(px));\n  if(tid%128==0) {\n    for(int s=0;s<Q;s++)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  auto loadx=[&](int i) {\n    if(tid%128==0 && i<nkb) {\n      int s=i%Q;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");\n      tma(base+s*SB,&tx,(kb0+i)*64,mt*BN,full+s*8,px);\n    }\n  };\n  #pragma unroll\n  uint32_t e0=0xffffffffu,e1=0xffffffffu,nxt=0xffffffffu;int ep=0;\n  if(C12 && warp<RW) {\n    const uint32_t* el=esc+((nt*split*WK+rank*WK+wg)*RW+warp)*64;\n    e0=el[lane];e1=el[lane+32];nxt=__shfl_sync(0xffffffffu,e0,0);\n  }\n  uint4 raw[PF][NL]={};\n  auto load=[&](int slot,int i) {\n    if(i<nkb && warp<RW) {\n      const uint4* src=w+((long)(nt*(k/64)+kb0+i)*RW+warp)*NL*32+lane;\n      #pragma unroll\n      for(int l=0;l<NL;l++)raw[slot][l]=ldw(src+l*32,pw);\n    }\n  };\n  #pragma unroll\n  for(int p=0;p<PF;p++)load(p,p);\n  cudaGridDependencySynchronize();\n  asm volatile("fence.proxy.async.global;" ::: "memory");\n  for(int s=0;s<Q;s++)loadx(s);\n  float acc[BN/2];\n  #pragma unroll\n  for(int j=0;j<BN/2;j++)asm volatile("mov.b32 %0,0;":"=f"(acc[j]));\n  #pragma unroll 1\n  for(int ib=0;ib<nkb;ib+=PF) {\n    #pragma unroll\n    for(int p=0;p<PF;p++) {\n      int i=ib+p;if(i>=nkb)break;\n      uint32_t a[16];\n      if constexpr(C12) {\n        dec(raw[p][0].x,raw[p][0].y,raw[p][2].x,t0,t1,a);\n        dec(raw[p][0].z,raw[p][0].w,raw[p][2].y,t0,t1,a+4);\n        dec(raw[p][1].x,raw[p][1].y,raw[p][2].z,t0,t1,a+8);\n        dec(raw[p][1].z,raw[p][1].w,raw[p][2].w,t0,t1,a+12);\n      } else {\n        #pragma unroll\n        for(int l=0;l<4;l++) {\n          a[4*l]=raw[p][l].x;a[4*l+1]=raw[p][l].y;a[4*l+2]=raw[p][l].z;a[4*l+3]=raw[p][l].w;\n        }\n      }\n      load(p,i+PF);\n      if constexpr(C12) {\n        while((nxt>>18)==uint32_t(i)) {\n          if(lane==int((nxt>>13)&31u))patch(a,nxt);\n          ++ep;\n          uint32_t ev=ep<32?e0:e1;\n          nxt=__shfl_sync(0xffffffffu,ev,ep&31);\n          if(ep>=64)nxt=0xffffffffu;\n        }\n      }\n      int s=i%Q;\n      waitbar(full+s*8,(i/Q)&1);\n      #pragma unroll\n      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");\n      if constexpr(BN==32)mma32(acc,a,desc(base+s*SB));\n      #pragma unroll\n      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");\n      loadx(i+Q);\n    }\n  }\n  __syncthreads();\n  if(tid%128==0) {\n    for(int s=0;s<Q;s++)asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");\n  }\n  __syncthreads();\n  int row=warp*16+lane/4,col=2*(lane%4);\n  #pragma unroll\n  for(int j=0;j<BN/8;j++) {\n    #pragma unroll\n    for(int h=0;h<2;h++) {\n      if(warp>=RW)continue;\n      ((float*)sm)[(wg*BN+col+8*j)*RP+row+8*h]=acc[4*j+2*h];\n      ((float*)sm)[(wg*BN+col+8*j+1)*RP+row+8*h]=acc[4*j+2*h+1];\n    }\n  }\n  __syncthreads();\n  if(split>1)cluster_sync();\n  for(int q=tid+rank*NT;q<BN*(R/4);q+=NT*split) {\n    int token=q/(R/4),row=(q%(R/4))*4;\n    if(mt*BN+token>=m)continue;\n    float4 sum=make_float4(0,0,0,0);\n    for(int pp=0;pp<split*WK;pp++) {\n      int s=pp/WK;\n      uint32_t remote=base0+((pp%WK*BN+token)*RP+row)*4;\n      if(split>1)asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(remote),"r"(s));\n      float4 v;\n      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(remote):"memory");\n      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;\n    }\n    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);\n    *(uint2*)(out+(long)(mt*BN+token)*n+nt*R+row)=make_uint2(*(uint32_t*)&lo,*(uint32_t*)&hi);\n  }\n  __syncthreads();\n  if(split>1)cluster_sync();\n}\n\n\nusing EncodeFn=decltype(&cuTensorMapEncodeTiled);\nint map(CUtensorMap* tm,const void* ptr,int rows,int k,int box) {\n  static EncodeFn encode=nullptr;\n  if(!encode) {cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);}\n  uint64_t dims[]={uint64_t(k),uint64_t(rows)},stride[]={uint64_t(k)*2};uint32_t b[]={64,uint32_t(box)},es[]={1,1};\n  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n}\n\n\ntemplate<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>\nint launch_t(const void* x,const void* w,const void* e,void* out,int m,int n,int k,int split,uint64_t tab,cudaStream_t st) {\n  CUtensorMap tx;int rc=map(&tx,x,m,k,BN);if(rc)return rc;\n  constexpr int a=WK*((Q*(BN*128+8)+1023)/1024*1024),b=WK*BN*(R+4)*4,smem=a>b?a:b;\n  auto kern=m32w_gemm<BN,R,WK,PF,Q,C12,CAP>;\n  static bool ready=false;\n  if(!ready) {\n    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));if(rc)return rc;\n    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;\n    ready=true;\n  }\n  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((n/R)*split,(m+BN-1)/BN);cfg.blockDim=dim3(128*WK);cfg.dynamicSmemBytes=smem;cfg.stream=st;\n  cudaLaunchAttribute pdl={}; pdl.id=cudaLaunchAttributeProgrammaticStreamSerialization; pdl.val.programmaticStreamSerializationAllowed=1;\n  cfg.attrs=&pdl; cfg.numAttrs=1;\n  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};\n  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}\n  return int(cudaLaunchKernelEx(&cfg,kern,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,m,n,k,split,uint32_t(tab),uint32_t(tab>>32)));\n}\nint launch(int id,uint64_t x,uint64_t w,uint64_t e,uint64_t out,int m,int n,int k,int split,uint64_t tab,uint64_t st) {\n  switch(id) {case 0: return launch_t<32,64,4,2,2,true,1>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,split,tab,(cudaStream_t)st);\ncase 1: return launch_t<32,64,4,2,2,false,1>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,split,tab,(cudaStream_t)st);}\n  return -1;\n}\nint info(int id){cudaFuncAttributes fa={};switch(id){case 0:cudaFuncGetAttributes(&fa,m32w_gemm<32,64,4,2,2,true,1>);break;\ncase 1:cudaFuncGetAttributes(&fa,m32w_gemm<32,64,4,2,2,false,1>);break;}return fa.numRegs*10000+fa.localSizeBytes;}\n'
R93_W_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,int,int,int,uint64_t,uint64_t);\nint info(int);\n'

def dd_decodediet_tt_mw__to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def dd_decodediet_tt_mw__to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def dd_decodediet_tt_mw_sm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = dd_decodediet_tt_mw__to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def dd_decodediet_tt_mw_sm_c12_bytes(v):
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
    code = dd_decodediet_tt_mw__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def dd_decodediet_tt_mw_sm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_sm_c12_bytes, used to prove the packing is exact."""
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

def dd_decodediet_tt_mw_sm_table(base):
    return base * 16843009

def dd_decodediet_tt_mw_pack_weight(w, r, wk, split, compressed=True):
    n, k = w.shape
    total = wk * split
    rw = r // 16
    if w.dtype != torch.bfloat16 or r not in (32, 64) or n % r or k % 64 or (k // 64 < total):
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)
    esc = torch.full((n // r * total * rw, 64), -1, dtype=torch.int32, device=w.device)
    table, max_esc, escapes = (0, 0, 0)
    if compressed:
        data, b, entries = dd_decodediet_tt_mw_sm_c12_bytes(v)
        if not torch.equal(dd_decodediet_tt_mw_sm_c12_unpack(data, b, entries), v):
            return None
        table = dd_decodediet_tt_mw_sm_table(b) & 18446744073709551615
        er, ec, el, ev, xor7 = entries
        escapes = er.numel()
        if escapes:
            boundaries = torch.tensor([k // 64 * s // total for s in range(1, total)], device=w.device)
            rank = torch.bucketize(ec, boundaries, right=True)
            seq = ec - k // 64 * rank // total
            group = (er // rw * total + rank) * rw + er % rw
            max_esc = int(torch.bincount(group, minlength=esc.shape[0]).max())
            if max_esc > 64 or int(seq.max()) >= (1 << 14) - 1:
                return None
            order = torch.argsort(group * (1 << 14) + seq)
            gs = group[order]
            ss = seq[order]
            pos = torch.arange(len(gs), device=w.device) - torch.searchsorted(gs, gs)
            entry = ss.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | xor7[order].long()
            esc[gs, pos] = dd_decodediet_tt_mw__to_i32(entry)
    else:
        data = dd_decodediet_tt_mw_sm_bf16_bytes(v)
    payload = data.view(n // r, rw, k // 64, -1).permute(0, 2, 1, 3).contiguous().view(-1)
    return dict(w=payload, esc=esc, table=table, r=r, wk=wk, split=split, compressed=compressed, n=n, k=k, escapes=escapes, max_esc=max_esc, pack_exact=True)

def dd_decodediet_tt_mw_launch_raw(ext, idx, pk, x, out):
    return ext.launch(idx, x.data_ptr(), pk['w'].data_ptr(), pk['esc'].data_ptr(), out.data_ptr(), x.shape[0], pk['n'], pk['k'], pk['split'], pk['table'], torch.cuda.current_stream().cuda_stream)

def dd_decodediet_tt_mw_verify_onehot(ext, idx, pk, w, m=32):
    n, k = w.shape
    eye = torch.eye(k, device=w.device, dtype=torch.bfloat16)
    out = torch.empty((k, n), device=w.device, dtype=torch.bfloat16)
    for start in range(0, k, m):
        if dd_decodediet_tt_mw_launch_raw(ext, idx, pk, eye[start:start + m], out[start:start + m]):
            return False
    return bool(torch.equal(out.view(torch.int16), w.T.contiguous().view(torch.int16)))


# r104: qkv (m32x_q, 12-bit) and o (b2o) at 32 tokens, recipe port.
R93_Q_CUDA = r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define IFD __device__ __forceinline__
IFD int4 q_ldw(const int4* p) { int4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
IFD uint4 q_ldx(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
IFD uint32_t q_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// 8 weights: low bytes L0/L1, exponent offsets and signs in C, the window base repeated in T0's bytes.
IFD void q_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  // r261pg-058: m32w's byte-wise reconstruction, before PRMT: two mask/add pairs instead of four.
  // base <= 120 and offset <= 7, so each signed high byte is <= 255 and cannot carry into its neighbor.
  const uint32_t h0 = (C & 0x87878787u) + T0, h1 = (hi & 0x87878787u) + T0;
  a[0] = q_prmt(L0, h0, 0x5140u); a[1] = q_prmt(L0, h0, 0x7362u); a[2] = q_prmt(L1, h1, 0x5140u); a[3] = q_prmt(L1, h1, 0x7362u);
}
__device__ __noinline__ void m32x_q_never(void* p) { asm volatile("trap;"); }
// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
IFD void q_order(int m, void* p) { uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t)); if ((t & (uint32_t)m) == 0x7fffffffu) m32x_q_never(p); }
IFD uint32_t q_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t q_mapa(uint32_t a, uint32_t r) { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d; }
IFD bool q_try(uint32_t bar) { uint32_t ok; asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory"); return ok != 0; }
IFD void q_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD uint64_t q_time() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// The recipe's m32x_q, its used instance only (12-bit, K split over 4 warps x 4 CTAs).
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,(NTMAX==128?5:3)) m32x_q_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m, int, int, int, int, int, uint32_t T0, uint32_t, uint32_t, uint32_t) {
  if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
  const int N = CN, K = CK, WK = CWK, KU = CKU, S = CS, NL = 3, OWN = 32;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gw = (blockIdx.y * (CN / 16) + blockIdx.x) * WK + warp, c0 = (blockIdx.y * WK + warp) * KU;
  const uint32_t bar = q_smem(&s_bar);
  uint32_t rank, my_e;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1) : "memory");
  __syncthreads();
  if (tid == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((S - 1) * WK * 512u) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(my_e) : "l"(esc + (size_t)gw * 32 + lane));
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const size_t sstride = (size_t)(CN / 16) * S * WK * (NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4 w[3];
#pragma unroll
  for (int l = 0; l < NL; ++l) w[l] = q_ldw(wq + l * 32);
  q_order(m, outp);
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    uint32_t b[MT][8], A[16];
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
      const uint4 z0 = q_ldx(xp), z1 = q_ldx(xp + 8);
      b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w; b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
    }
    q_order(m, outp);
    q_dec(w[0].x, w[0].y, w[2].x, T0, A + 0);
    q_dec(w[0].z, w[0].w, w[2].y, T0, A + 4);
    q_dec(w[1].x, w[1].y, w[2].z, T0, A + 8);
    q_dec(w[1].z, w[1].w, w[2].w, T0, A + 12);
    if (si + 1 < KU) {
#pragma unroll
      for (int l = 0; l < NL; ++l) w[l] = q_ldw(wq + (size_t)(si + 1) * sstride + l * 32);
    }
    q_order(m, outp);
    // escape: seq << 18 | lane << 13 | register << 8 | half << 7 | xor7
    if ((nxt >> 18) == (uint32_t)si) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) {
          const uint32_t reg = (nxt >> 8) & 31u, xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
          for (int r = 0; r < 16; ++r) {
            // r261pg-090: same lossless correction as the kept small-token path.
            asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, %3; @p xor.b32 %0, %0, %1; }"
                         : "+r"(A[r]) : "r"(xr), "r"(reg), "r"(uint32_t(r)));
          }
        }
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == (uint32_t)si);
    }
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
            : "r"(A[4 * q]), "r"(A[4 * q + 1]), "r"(A[4 * q + 2]), "r"(A[4 * q + 3]), "r"(b[n][2 * q]), "r"(b[n][2 * q + 1]));
  }
  float4* recv = reinterpret_cast<float4*>(smem);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
  for (int n = 0; n < MT; n++) {
    float4* dst = recv + (rank * WK + warp) * OWN + lane;
    const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    if (rank == n) *dst = v;
    else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                      ::"r"(q_mapa(q_smem(dst), n)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(q_mapa(bar, n)) : "memory");
  }
  __syncthreads();
  if (!q_try(bar)) {  // bounded wait
    const uint64_t t0 = q_time();
    while (!q_try(bar)) if (q_time() - t0 > 20000000ull) __trap();
  }
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1), row = blockIdx.x * 16 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr (MT == S && RT == 1) {
    // r261pg-098: all four warps finish one scalar per thread; contiguous
    // shared reads retain the original 0..S*WK-1 addition order per output.
    if (tid < 4 * OWN) {
      float v = 0.f;
#pragma unroll
      for (int p = 0; p < S * WK; ++p)
        v += reinterpret_cast<const float*>(recv)[p * OWN * 4 + tid];
      const int ln = tid >> 2, c = tid & 3;
      const int tok = rank * 8 + 2 * (ln & 3) + (c & 1);
      const int row = blockIdx.x * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[size_t(tok) * N + row] = __float2bfloat16_rn(v);
    }
  } else {
    for (int idx = tid; idx < OWN; idx += 128) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < S * WK; ++p) q_add4(v, recv[(size_t)p * OWN + idx]);
      const int rest = idx >> 5;
      emit((rest / (MT / S) * MT + rest % (MT / S) * S + rank) * 32 + (idx & 31), v);
    }
  }
}
// inst 0, query 0 only (r93's glue)
int m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m32x_q_gemv<1,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>;
  if (inst) return -99;
  if (query || N != 2304 || K != 8192 || WR != 1 || WK != 4 || KU != 8 || S != 4) return -12;
  if (m < 1 || m > 32) return -5;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    int dev = 0, optin = 0;
    cudaFuncAttributes fa;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = optin - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if (8192 > max_dyn) return -6;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 4; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
  cudaLaunchConfig_t lc = {dim3(144, 4, 1), dim3(128, 1, 1), 8192, (cudaStream_t)stream, at, 2};
  cudaLaunchKernelEx(&lc, kern, (const int4*)wp, (const __nv_bfloat16*)x, (void*)out, (const uint32_t*)esc, m, N, K, WR, WK, KU,
                     (uint32_t)t01, (uint32_t)((uint64_t)t01 >> 32), (uint32_t)u01, (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
"""
R93_Q_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint m32x_q_launch(int,int64_t,int64_t,int64_t,int64_t,int,int,int,int,int,int,int,int64_t,int64_t,int64_t,int);\n'

_Q12_CAP = 32  # escapes per warp
_Q12_NIB, _Q12_POS = (0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3)  # decode 5: offset, sign bits

def _q12_bytes(v):
    """Units -> (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7)); exact for every BF16 pattern."""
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
    nib = torch.tensor(_Q12_NIB, device=dev).long()
    pos = torch.tensor(_Q12_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = dd_decodediet_tt_mw__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return (data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base))

def tt_v10_m32x_m32x_pack_format(w, fmt, layout=0, decode=5):
    """12-bit A-fragment units of BF16 [n, k] (fmt 1, layout 0, decode 5 only); prepare's one-hot run proves them."""
    if fmt != 1 or layout != 0 or decode != 5:
        return None
    n, k = w.shape
    v = (w.contiguous().view(torch.int16).to(torch.int32) & 65535).view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    data, base, esc = _q12_bytes(v.permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32))
    return {'data': data, 't01': base * 0x01010101, 'u01': 0, 'esc': esc, 'fmt': 1, 'n_esc': int(esc[0].numel())}

def tt_v10_m32x_m32x_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists (rt = wr = 1), or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    if rt != 1 or wr != 1 or C != s * wk * ku:
        return None
    G = R * s * wk
    dev = data.device
    gw = torch.arange(G, device=dev).view(1, G, 1)
    cta, warp = (gw // wk, gw % wk)
    idx = (cta % R * C + (cta // R * wk + warp) * ku + torch.arange(ku, device=dev).view(ku, 1, 1)).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _Q12_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'][0].numel():
        er, ec, el, ev, x7 = pk['esc']
        rem = ec % (wk * ku)
        g_e = (ec // (wk * ku) * R + er) * wk + rem // ku
        seq = rem % ku
        if int(torch.bincount(g_e, minlength=G).max()) > _Q12_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        entry = seq_s.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = dd_decodediet_tt_mw__to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

R93_O_CUDA = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\n"
    "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 start, %%globaltimer;\n"
    "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\n"
    "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\n"
    "DONE: }" :: "r"(b), "r"(ph) : "memory");
}
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
#define OL_F4(i) "+f"(a[i]),"+f"(a[i+1]),"+f"(a[i+2]),"+f"(a[i+3])
OD void ol_mma32(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;" : OL_F4(0),OL_F4(4),OL_F4(8),OL_F4(12) : "l"(w),"l"(x));
}
// The recipe's b2o, its used configuration only.
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int PDLW=0>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void r3_o32_o_direct_a_ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
  constexpr int T=BN*TW,R=64;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load_w=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
  };
  auto load_x=[&](int i) {
    int s=i%ST;
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto load=[&](int i) { load_w(i); load_x(i); };
  if(tid==0) {
    #pragma unroll
    for(int s=0;s<ST;s++) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr(PDLW == 1) {
      // r245 O1: the weights (immutable) before the grid wait, the activations after it behind the async-proxy fence
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_w(i);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load_x(i);
    } else if constexpr(PDLW == 2) {
      // r245 O1h (full layers): every load after the grid wait
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load(i);
    } else {
      #pragma unroll
      for(int i=0;i<ST && i<IT;i++) load(i);
    }
  }
  __syncthreads();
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
      ol_mma32(a,aw,ax);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    int done=i-1;
    if(done>=0 && done+ST<IT && tid%128==0) load(done+ST);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  #pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
  int row=(tid%128/32)*16+(tid%32)/4;
  int col=2*(tid%4);
  #pragma unroll
  for(int j=0;j<BN/8;j++) {
    #pragma unroll
    for(int h=0;h<2;h++) {
      int token=mt*T+(tid/128)*BN+col+8*j;
      if(token<m) out[(long)token*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h]);
      if(token+1<m) out[(long)(token+1)*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h+1]);
    }
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
static int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,CUtensorMapL2promotion promo=CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {  // r166 (C): promo
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(rows),16},stride[]={2048,128};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,promo,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// id 0, query 0 only (r93's glue)
int r3_o32_o_direct_a_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int BN=32,BK=128,ST=8,SMEM=ST*((64+BN)*BK*2+16);
  auto fn=r3_o32_o_direct_a_ol_projection<BN,BK,ST,1,1,1,1>;
  auto fnp=r3_o32_o_direct_a_ol_projection<BN,BK,ST,1,1,1,1,1>;  // r245 O1
  auto fnq=r3_o32_o_direct_a_ol_projection<BN,BK,ST,1,1,1,1,2>;  // r245 O1 ladder: PDL launch only
  if(id<0||id>2) return -99;
  if(query) return -12;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    rc=cudaFuncSetAttribute(fnp,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    rc=cudaFuncSetAttribute(fnq,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    // r261pg (r223 O32, proj_glue-012 / -017): the PDL instances (decode 32's o) at carveout 100, so norm1's boundary
    // CTAs all land beside live o CTAs (228 KB) instead of two per SM at o's own 196 KB split. TMA-fed: no L1 use.
    rc=cudaFuncSetAttribute(fnp,cudaFuncAttributePreferredSharedMemoryCarveout,100);if(rc)return rc;
    rc=cudaFuncSetAttribute(fnq,cudaFuncAttributePreferredSharedMemoryCarveout,100);if(rc)return rc;
    configured=true;
  }
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,CU_TENSOR_MAP_L2_PROMOTION_L2_128B);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,BN,BK);if(rc)return rc;
  if(id==0) {
    fn<<<dim3(8192/64,(m+BN-1)/BN),128,SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
    return int(cudaGetLastError());
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(8192/64,(m+BN-1)/BN);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=SMEM;
  cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute pdl[1];pdl[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=pdl;cfg.numAttrs=1;
  return int(cudaLaunchKernelEx(&cfg,id==1?fnp:fnq,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m));
}
"""
R93_O_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def b2o_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()


def _r93_q_ext():
    if "q" not in _r93_modules:
        _r93_modules["q"] = load_inline("r93_q_" + hashlib.sha256(R93_Q_CUDA.encode()).hexdigest()[:12], R93_Q_CPP,
            cuda_sources=R93_Q_CUDA, functions=["m32x_q_launch"], no_implicit_headers=True,
            with_pytorch_error_handling=False, extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r93_modules["q"]


def _r93_o_ext():
    if "o" not in _r93_modules:
        _r93_modules["o"] = load_inline("r93_o_" + hashlib.sha256(R93_O_CUDA.encode()).hexdigest()[:12], R93_O_CPP,
            cuda_sources=R93_O_CUDA, functions=["r3_o32_o_direct_a_ol_launch"], no_implicit_headers=True,
            with_pytorch_error_handling=False, extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r93_modules["o"]


R93_VARIANT = "r104"
R245_O32 = 1  # r245 O1: the 32-token o as a PDL secondary (weights before its grid wait); 0 = the control's plain launch


_r93_modules = {}


def _r93_w_ext():
    if "w" not in _r93_modules:
        _r93_modules["w"] = load_inline("r93_w_" + hashlib.sha256(R93_W_CUDA.encode()).hexdigest()[:12], R93_W_CPP,
            cuda_sources=R93_W_CUDA, functions=["launch", "info"], no_implicit_headers=True,
            with_pytorch_error_handling=False, extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r93_modules["w"]


def b2p_tt_v10_m32x_m32x_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0, gain=None, norm=None):
    wr, wk, ku, split = cfg
    m, k = x.shape
    return ext.r3_pool32_pooler_d9_cap2_a_m32x_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(),
        sp['esc'].data_ptr(), m, n, k, wr, wk, ku, split, sp['t01'], sp['u01'],
        torch.cuda.current_stream().cuda_stream, query, gain.data_ptr() if gain is not None else 0,
        norm.data_ptr() if norm is not None else 0)


def _r93_run(plan, x, out, gain=None, norm=None):
    kind, ext = plan['kind'], plan['ext']
    if kind == 'w':
        rc = dd_decodediet_tt_mw_launch_raw(ext, plan['idx'], plan, x, out)
    elif kind == 'p':
        rc = b2p_tt_v10_m32x_m32x_launch_raw(ext, plan['idx'], plan, x, out, plan['n'], plan['cfg'], gain=gain, norm=norm)
    elif kind == 'q':
        wr, wk, ku, split = plan['cfg']
        rc = ext.m32x_q_launch(plan['idx'], plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(),
            x.shape[0], plan['n'], plan['k'], wr, wk, ku, split, plan['t01'], plan['u01'], torch.cuda.current_stream().cuda_stream, 0)
    else:
        rc = ext.r3_o32_o_direct_a_ol_launch(plan.get('r245_id', R245_O32), x.data_ptr(), plan['w'].data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f'r93 {kind} launch failed: {rc}')


def _r93_onehot(plan, weight):
    """Every k through the exact serving kernel, with its real packing and escape stream."""
    if plan['kind'] == 'w':
        return dd_decodediet_tt_mw_verify_onehot(plan['ext'], plan['idx'], plan, weight, 32)
    n, k = weight.shape
    eye = torch.eye(k, device=weight.device, dtype=torch.bfloat16)
    got = torch.empty((k, n), device=weight.device, dtype=torch.bfloat16)
    for i in range(0, k, 32):
        _r93_run(plan, eye[i:i+32], got[i:i+32])
    return bool(torch.equal(got.view(torch.int16), weight.t().contiguous().view(torch.int16)))


def _r93_random(plan, weight, seed=9301):
    """BF16 output against rounded FP64, and the fused pooler against its raw projection."""
    n, k = weight.shape
    gen = torch.Generator(device=weight.device).manual_seed(seed)
    errors = []
    for m in (17, 32, 33) if plan['kind'] == 'w' else (9, 17, 32):
        x = torch.randn((m,k), device=weight.device, generator=gen).to(torch.bfloat16)
        x[-1].zero_(); x[-1,(seed*131+m)%k] = 16.0
        ref = (x.double() @ weight.double().t()).to(torch.bfloat16).double()
        out = torch.empty((m,n), device=weight.device, dtype=torch.bfloat16)
        _r93_run(plan,x,out)
        diff = out.double()-ref
        row = diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
        err = float(diff.norm()/ref.norm())
        if not bool(torch.isfinite(out).all()) or err > 0.0025 or float(row.max()) > 0.01 or float(row[-1]) > 0.00025:
            return None
        errors.append(err)
        if plan['kind'] == 'p':
            gain = (1+0.1*torch.randn((n,), device=weight.device, generator=gen)).float()
            norm = torch.zeros((m,), device=weight.device)
            fused = torch.empty_like(out)
            _r93_run(plan,x,fused,gain,norm)
            if not torch.equal(fused.view(torch.int16),(out.float()*gain).to(torch.bfloat16).view(torch.int16)):
                return None
            expected = out.float().square().sum(1)
            if not torch.allclose(norm,expected,rtol=2e-6,atol=1e-5):
                return None
    return max(errors)


def _r93_prepare(dense):
    state = {'plans': {}, 'report': {}}
    layers = [('unpooler','w')]
    if R93_VARIANT in ('c', 'r104'):
        layers += [('qkv_gate','q'),('o','o')]
    for layer,kind in layers:
        weight = dense[layer]
        if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (9,0):
            continue
        try:
            if kind == 'w':
                ext = _r93_w_ext()
            elif kind == 'p':
                ext = _r93_p_ext()
            elif kind == 'q':
                ext = _r93_q_ext()
            else:
                ext = _r93_o_ext()
            for fmt in (1,0) if kind != 'o' else (0,):
                if kind == 'w':
                    pk = dd_decodediet_tt_mw_pack_weight(weight,64,4,1,fmt==1)
                    idx = 0 if fmt==1 else 1
                    if pk is None or ext.info(idx)%10000:
                        continue
                elif kind in ('p','q'):
                    cfg = (1,8,16,1) if kind=='p' else (1,4,8,4)
                    pack = b2p_tt_v10_m32x_m32x_pack_format(weight,fmt,0,5) if kind=='p' else tt_v10_m32x_m32x_pack_format(weight,fmt,0,5)
                    if pack is None:
                        continue
                    pk = b2p_tt_v10_m32x_m32x_stream(pack,1,*cfg) if kind=='p' else tt_v10_m32x_m32x_stream(pack,1,*cfg)
                    idx = 0 if fmt==1 else 1
                    if pk is None:
                        continue
                    pk.update(cfg=cfg,n=weight.shape[0],k=weight.shape[1])
                else:
                    pk = dict(w=b2o_pack_olayer(weight),n=8192,k=1024)
                    idx=0
                plan = dict(pk,idx=idx,kind=kind,ext=ext)
                exact = _r93_onehot(plan,weight)
                error = _r93_random(plan,weight) if exact else None
                if error is None:
                    state['report'][layer] = dict(exact=exact,fp64=False,fmt=fmt)
                    continue
                state['plans'][layer] = plan
                state['report'][layer] = dict(exact=True,fp64=error,fmt=fmt,max_esc=pk.get('max_esc',0))
                break
        except Exception as exc:
            state['report'][layer] = dict(error=str(exc)[:100])
    if len(state['plans']) != len(layers):
        raise RuntimeError('R93 proof/plan failed: '+str(state['report']))
    if any(state['report'][layer]['fmt'] != 1 for layer,kind in layers if kind != 'o'):
        raise RuntimeError('R93 requires exact 12-bit plans: '+str(state['report']))
    print('R93_REPORT '+str(state['report']),flush=True)
    return state


def _r93_project(x, state, layer, gain=None, norm=None):
    if state is None or x.ndim!=2 or x.shape[0]!=32 or not x.is_cuda or x.dtype!=torch.bfloat16 or not x.is_contiguous() or x.data_ptr()%16:
        return None
    plan = state['plans'].get(layer)
    if plan is None or x.shape[1]!=plan['k']:
        return None
    out = torch.empty((32,plan['n']),device=x.device,dtype=torch.bfloat16)
    _r93_run(plan,x,out,gain,norm)
    return out



# ---- Council r245 O2: the recipe's olayer at T = 128 / 256 as a PDL secondary of the sliding attention ----
# Derived from NathenFernandes/muse-bf16-proj@86aff75 olayer (MIT; the notice is the r93 block's, same author):
# its T = 128 (128,128,4,3,1,1) and T = 256 (128,64,5,3,1,1,2) configurations, renamed, weight stages issued
# before griddepcontrol.wait, activations after it; prepare enables a T only if bit-identical to the control.
R245_OL_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
// Derived from NathenFernandes/muse-bf16-proj@86aff75 olayer (MIT; notice in the r93 block).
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

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int PDLW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void r245_ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  static_assert(PACK==1 && HINT && PDLW,"r245: the launched configuration only");
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load_w=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
  };
  auto load_x=[&](int i) {
    int s=i%ST;
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto load=[&](int i) { load_w(i); load_x(i); };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // r245: the weight stages (immutable) before the grid wait, the activations after it behind the async-proxy fence
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load_w(i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load_x(i);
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
        ol_mma128(a,aw,ax);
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
static int r245_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(rows),16},stride[]={2048,128};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int PDLW>
static int r245_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=r245_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW,PDLW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  CUtensorMap tw,tx;
  int rc=r245_ol_map(&tw,(void*)w,8192,64,BK);if(rc)return rc;
  rc=r245_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(8192/R,(m+T-1)/T);cfg.blockDim=dim3(128*TW+((PIPE&2)?128:0));
  cfg.dynamicSmemBytes=SMEM;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute pdl[1];pdl[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=pdl;cfg.numAttrs=1;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m));
}
int r245_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
  switch(id) {
    case 1: return r245_ol_launch_t<128,128,4,3,1,1,1,1>(x,w,out,m,stream);
    case 3: return r245_ol_launch_t<128,64,5,3,1,1,2,1>(x,w,out,m,stream);
  }
  return -99;
}
"""
R245_OL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r245_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t);\n'
R245_OL_IDS = {128: 1, 256: 3}  # T -> r245_ol_launch instance (each T still needs its proof)
_r245_ol_modules = {}


def _r245_ol_source():
    regs = ','.join(f'%{i}' for i in range(64))
    outs = ','.join(f'"+f"(a[{i}])' for i in range(64))
    mma = ('OD void ol_mma128(float* a,uint64_t w,uint64_t x) {\n'
           f'  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, %64, %65, 1, 1, 1, 0, 0;" '
           f': {outs} : "l"(w),"l"(x));\n}}')
    return R245_OL_SRC.replace('@@MMA@@', mma)


def _r245_ol_ext():
    if "ol" not in _r245_ol_modules:
        src = _r245_ol_source()
        _r245_ol_modules["ol"] = load_inline("r245_ol_" + hashlib.sha256(src.encode()).hexdigest()[:12], R245_OL_CPP,
            cuda_sources=src, functions=["r245_ol_launch"], no_implicit_headers=True, with_pytorch_error_handling=False,
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r245_ol_modules["ol"]


def _r245_ol_run(st, x, idx):
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st['ext'].r245_ol_launch(idx, x.data_ptr(), st['w'].data_ptr(), out.data_ptr(), x.shape[0],
                                  torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f'r245 olayer launch failed: {rc}')
    return out


def _r245_ol_prepare(state):
    """{ext, w, ids: {T: launch id}} for every T whose olayer output equals the control's o path bit for bit on
    random inputs (two seeds, one one-hot row each), else None. Never raises."""
    try:
        w = state["dense"]["o"]
        if torch.cuda.get_device_capability(w.device) != (9, 0):
            return None
        r93o = (state.get("r93") or {}).get("plans", {}).get("o")
        st = dict(ext=_r245_ol_ext(), w=r93o['w'] if r93o is not None else b2o_pack_olayer(w), ids={})
        report = {}
        for T, idx in R245_OL_IDS.items():
            same = True
            for seed in (24501, 24502):
                g = torch.Generator(device=w.device).manual_seed(seed + T)
                x = (torch.randn((T, 1024), device=w.device, generator=g) * 2).to(torch.bfloat16)
                x[-1].zero_()
                x[-1, (seed * 131 + T) % 1024] = 8.0
                ref = _r234_project(x, state.get("r234"), "o") if T == 256 else None
                if ref is None:
                    ref = _gemm(x, w)
                got = _r245_ol_run(st, x, idx)
                torch.cuda.synchronize()
                same = same and bool(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
            report[T] = same
            if same:
                st['ids'][T] = idx
        print(f"R245_OL {report}", flush=True)
        return st if st['ids'] else None
    except Exception as exc:  # noqa: BLE001 - any failure keeps the control's o path
        print(f"R245_OL off: {str(exc)[:120]}", flush=True)
        return None


def _r245_ol_project(x, st, layer):
    if st is None or layer != "o" or x.shape[0] not in st['ids']:
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == 1024 and x.is_contiguous()
            and x.data_ptr() % 16 == 0):
        return None
    return _r245_ol_run(st, x, st['ids'][x.shape[0]])


# ---- Council r99b: verify Lt pins; exact-token dispatch ----
import hashlib as _r99b_hashlib
R99B_LT_CPP = R86_LT_CPP_SRC + r"""
int64_t lt_restore(int64_t m,int64_t n,int64_t k,int64_t layout,std::vector<int64_t> values) {
  using namespace r86lt;
  if(values.size()!=9)return -1;
  Slot s;
  if(!describe(s,m,n,k,0,int(layout))){destroy(s);return -2;}
  auto h=at::cuda::getCurrentCUDABlasLtHandle();
  if(!ok(cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,int(values[0]),&s.algo))){destroy(s);return -3;}
  for(int i=1;i<9;i++) {
    int v=int(values[i]);uint16_t small=uint16_t(v);
    const void* ptr=i>=7?(const void*)&small:(const void*)&v;size_t bytes=i>=7?sizeof(small):sizeof(v);
    if(!ok(cublasLtMatmulAlgoConfigSetAttribute(&s.algo,kAttrs[i],ptr,bytes)) && v){destroy(s);return -4;}
    if(rd(&s.algo,kAttrs[i])!=values[i]){destroy(s);return -7;}
  }
  uint64_t flags=0;size_t written=0;
  if(!ok(cublasLtMatmulAlgoCapGetAttribute(&s.algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof(flags),&written))
      || (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F
      || (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)){destroy(s);return -5;}
  cublasLtMatmulHeuristicResult_t r={};
  if(!ok(cublasLtMatmulAlgoCheck(h,s.op,s.a,s.b,s.c,s.c,&s.algo,&r)) || r.state!=CUBLAS_STATUS_SUCCESS || r.workspaceSize>(1<<20)){destroy(s);return -6;}
  s.ws=r.workspaceSize;g_slots.push_back(s);return g_slots.size()-1;
}
"""
_R99B_LT_EXT = None
R99B_LT_CONFIGS = {
    (256,'qkv_gate'):(0,[66,124,1,0,0,0,35,0,2]),
    (256,'unpooler'):(3,[66,20,1,0,0,4,35,0,2]),
}
def _r99b_lt_build():
    global _R99B_LT_EXT
    if _R99B_LT_EXT is None:
        _R99B_LT_EXT=load_inline('r99b_lt_'+_r99b_hashlib.sha256(R99B_LT_CPP.encode()).hexdigest()[:12],cpp_sources=R99B_LT_CPP,functions=['lt_version','lt_restore','lt_run'],with_cuda=True,extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-l:libcublasLt.so.13'])
    return _R99B_LT_EXT

def _r99b_project(x,st,layer):
    if st is None or (x.shape[0],layer) not in st['pins']:
        return None
    slot,w=st['pins'][x.shape[0],layer]
    out=torch.empty((x.shape[0],st['weights'][layer].shape[0]),device=x.device,dtype=torch.bfloat16)
    st['ext'].lt_run(slot,x,w,out,st['ws'],0.0)
    return out

def _r99b_prepare(state):
    device=state['dense']['qkv_gate'].device
    if torch.cuda.get_device_capability(device)!=(9,0):
        return None
    ext=_r99b_lt_build()
    if ext.lt_version()!=130101:
        print('R99B_LT version mismatch; retaining control',flush=True)
        return None
    st=dict(ext=ext,weights=state['dense'],pins={},ws=torch.empty((1<<20,),device=device,dtype=torch.uint8))
    for (m,layer),(layout,config) in R99B_LT_CONFIGS.items():
        w=state['dense'][layer];n,k=w.shape
        slot=ext.lt_restore(m,n,k,layout,config)
        if slot<0:raise RuntimeError(f'r99b Lt restore failed: {m} {layer} {slot}')
        wl=w.t().contiguous() if layout in (1,3) else w
        st['pins'][m,layer]=(slot,wl)
        x=_r86_proof_input(m,k,9900+m)
        y=_r99b_project(x,st,layer)
        if not _r86_close(y,x,w,tol=0.004,probe_tol=0.001):
            raise RuntimeError(f'r99b FP64 pin proof failed: {m} {layer}')
    print('R99B_LT '+str(list(st['pins'])),flush=True)
    return st

# ---- Council r234: exact-m=256 re-picks for o and the unpooler (dormant: all off = control) ----
# R234_LT_CONFIGS: (m,layer) -> (layout, nine algo attrs [id,tile,splitK,red,swizzle,custom,stages,inner,cluster]).
# Restored via the R99B ext's lt_restore (same cuBLASLt 130101, same FP32 accum, no TF32, ws<=1MiB).
# A batched layout over n is added only if a batched pick wins t256a (alygg77 batch-2 NN port, attributed).
# Guarded as _r86_project: None unless exact (m,layer), BF16 CUDA contiguous 16B-aligned, dims match.
# Prepare never raises: a pin failing restore/AlgoCheck/_r86_close/bitwise vs control path is skipped,
# keeping the control's path. The shipped R99B loop above stays unchanged.
R234_LT_CONFIGS = {
    (256, 'o'): (2, [66, 17, 1, 0, 0, 0, 35, 0, 2]),
}


def _r234_project(x, st, layer):
    """x @ W^T through this layer's R234 pin at x's token count, else None (caller's control path)."""
    if st is None or (x.shape[0], layer) not in st.get('pins', {}):
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
            and x.data_ptr() % 16 == 0):
        return None
    slot, wl, n, k = st['pins'][x.shape[0], layer]
    if x.shape[1] != k:
        return None
    y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    st['ext'].lt_run(slot, x, wl, y, st['ws'], 0.0)
    return y


def _r234_prepare(state):
    """R234 pins proven in place, or None (the control's paths). Never raises. Prints one short line."""
    try:
        with torch.no_grad():
            if not R234_LT_CONFIGS:
                print('R234_LT []', flush=True)
                return None
            device = state['dense']['o'].device
            if torch.cuda.get_device_capability(device) != (9, 0):
                print('R234_LT off-arch; retaining control', flush=True)
                return None
            ext = _r99b_lt_build()
            if ext.lt_version() != 130101:
                print('R234_LT version mismatch; retaining control', flush=True)
                return None
            st = dict(ext=ext, weights=state['dense'], pins={},
                      ws=torch.empty((1 << 20,), device=device, dtype=torch.uint8))
            for (m, layer), (layout, config) in R234_LT_CONFIGS.items():
                if m != 256 or layer not in ('o', 'unpooler'):
                    continue
                w = state['dense'][layer]
                n, k = w.shape
                slot = ext.lt_restore(m, n, k, layout, config)
                if slot < 0:
                    continue
                wl = w.t().contiguous() if layout in (1, 3, 5) else w
                x = _r86_proof_input(m, k, 23400 + m + len(layer))
                y = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                st['pins'][m, layer] = (slot, wl, n, k)
                yp = _r234_project(x, st, layer)
                if yp is None or not _r86_close(yp, x, w, tol=0.004, probe_tol=0.001):
                    st['pins'].pop((m, layer), None)
                    continue
                if layer == 'o':
                    ref = _gemm(x, w)
                else:
                    ref = _r99b_project(x, state.get('r99b'), layer)
                    if ref is None:
                        ref = _gemm(x, w, state.get('r30'), layer)
                if ref is None or not torch.equal(yp.view(torch.int16), ref.view(torch.int16)):
                    st['pins'].pop((m, layer), None)
                    continue
            torch.cuda.synchronize()
            print('R234_LT ' + str(list(st['pins'])), flush=True)
            return st if st['pins'] else None
    except Exception as exc:  # noqa: BLE001 - any failure keeps every control path
        print('R234_LT err; retaining control', flush=True)
        return None

# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Derived from NathenFernandes/muse-bf16-proj@86aff75 (MIT): sources expanded from compression, duplicates merged, unreachable code removed; behavior unchanged. Team apullin.

import hashlib
import torch
from torch.utils.cpp_extension import load_inline

def tt_v14_qkv_qbig_mma(n):
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'

tt_v14_qkv_QKVBIG_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  asm volatile("griddepcontrol.launch_dependents;":::"memory");  // r155 t: dependents may launch now
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2){}
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*16);
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {} else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
          *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) {}
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3,CUtensorMapL2promotion promo=CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {  // r166 (C): promo
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,promo,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,promo,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048,CU_TENSOR_MAP_L2_PROMOTION_L2_128B);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
"""

def tt_v14_qkv_build_qkv(configs=((64, 36, 128, 3, 8, 539, 5),), profile=False):
    ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
    source = tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((tt_v14_qkv_qbig_mma(n) for n in ns)))
    source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
    source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
    source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs))))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    namespace = 'qb_' + digest
    begin = source.index('#define QD')
    args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
    source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
    cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
    return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])

def tt_v14_qkv_qbig_pack(w, groups, kt=1):
    rows = (2304 + groups - 1) // groups
    if kt == 2:
        return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
    if 2304 % groups == 0:
        return w.contiguous()
    out = torch.zeros((groups, rows, 8192), dtype=torch.bfloat16, device=w.device)
    for g in range(groups):
        lo, hi = (g * 2304 // groups, (g + 1) * 2304 // groups)
        out[g, :hi - lo].copy_(w[lo:hi])
    return out.reshape(-1, 8192)

def tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
    w = weights['qkv_gate']
    return {'ext': tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): tt_v14_qkv_qbig_pack(w, g, kt) for g, kt in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}

def tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    cfg = st['configs'][index]
    rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
    if query:
        return rc
    if rc:
        raise RuntimeError(f'qkv launch {cfg} failed: {rc}')
    return out

tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]

R150_CONFIG = 0

# Council r150: MIT qkvbig, BF16 weights and FP32 sums, exactly T=128.
def _r150_prepare(weights):
    w = weights['qkv_gate']
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return None
    cfg = tt_v14_qkv_EXPERIMENT_CONFIGS[R150_CONFIG]
    st = tt_v14_qkv_prepare_qbig_candidates(weights, [cfg])
    packed = st['packed'][cfg[1], 2 if cfg[5] & 32 else 1]
    if cfg[5] & 32:
        restored = packed.view(cfg[1], 128, 64, 64).permute(0,2,1,3).contiguous().view_as(w)
    else:
        restored = packed
    if not torch.equal(restored.view(torch.int16), w.view(torch.int16)):
        raise RuntimeError('r150 lossless packing proof failed')
    # Every k element through the actual serving kernel and packed stream.
    for start in range(0, 8192, 128):
        x = torch.zeros((128, 8192), device=w.device, dtype=torch.bfloat16)
        index = torch.arange(128, device=w.device)
        x[index, start + index] = 1
        out = tt_v14_qkv_run_qbig_candidate(x, st, 0)
        if not torch.equal(out.view(torch.int16), w[:,start:start+128].t().contiguous().view(torch.int16)):
            raise RuntimeError('r150 every-k one-hot proof failed')
    for seed in (15001, 15002):
        x = _r86_proof_input(128, 8192, seed)
        out = tt_v14_qkv_run_qbig_candidate(x, st, 0)
        if not _r86_close(out, x, w, tol=0.004, probe_tol=0.001):
            raise RuntimeError('r150 FP64 accumulation proof failed')
    torch.cuda.synchronize(w.device)
    return st

def _r150_project(x, st):
    if st is None:
        return None
    if x.shape != (128,8192) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    return tt_v14_qkv_run_qbig_candidate(x, st, 0)


# ---- r267_sk2 (Council claude seat r267; r252's r248_sk2): r224's exact 12-bit pooler at 32 tokens (vjeux's sk2, RG 5),
# placed like the skinny it replaces (no PDL attribute: a full edge from norm1; dependents released at entry) at ring
# depth 4.
# Kernels and packers derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026), muse_bf16_proj.py and
# muse_decode_layer.py at commit f35a41ee1c13e316dabbf772830d47b23b453393 (muse_bf16_proj.py sha256
# c1dd241c0c08b42fddfa7bc9656d0f596b59bb13005c50c0db4418d9f2f1dc7e). Copyright (c) 2026 vjeux. Licensed under the
# Apache License, Version 2.0; the full text is VJX_APACHE_LICENSE_2_0 in this file. SPDX-License-Identifier: Apache-2.0
# Modified by team apullin (modifications Copyright (c) 2026 team apullin, Apache-2.0): (1) the router / uncompressed /
# diagnostics paths removed; (2) raw-pointer launchers; (3) the PDL prologue of vjeux's decode_layer sk2 (weight stages
# before griddepcontrol.wait) with an option to release the dependents at kernel start; (4) w128: vjeux's wide kernel
# with a fixed-order cluster-DSMEM split-K reduce (no float atomics) and PDL; (5) per-shape plans proven exact in
# prepare (every k one-hot through the serving kernel, escapes included; FP64; rerun bit-identical), else the
# control's kernels. muse_decode_layer/candidates/r224/README.md has the measurements.
# r248 keeps only (5)'s pooler plan on sk2 RG 5 (muse_decode_layer/candidates/r252/README.md). r267 adds the ring's
# slot-release proxy fence (ring_release) and the dispatch switch (muse_decode_layer/candidates/r267/README.md).
R224_CUDA_SRC = r"""/* r267_sk2 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
namespace r224 {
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
  uint32_t d;   // c ? b : a, bitwise
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// 8 weights: low bytes 0..3 in lw0, 4..7 in lw1, codes (s<<3 | o) in nw's nibbles -> 4 bf16x2 registers
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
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
// escape correction: the original BF16 t minus its 12-bit decode (exponent clamped into [base, base + 7]), exact in FP32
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
// r267 (census v2 rule d; r140's R140_WFENCE): every ring slot is read through the generic proxy (the consumers' ldmatrix
// of x and ld.shared of the weights, the escape warps' x reads) and refilled through the async proxy (the producer's bulk
// copy + TMA, issued once the slot's empty barrier completes its phase). An mbarrier.arrive does not wait for the lane's
// own loads, so the last ldmatrix reads of a stage could still be in flight at the release (r252's census: 4 per
// consumer warp); each lane's fence.proxy.async.shared::cta orders its reads of the slot before the refill, and the warp
// barrier puts every lane's fence before lane 0's release.
__device__ __forceinline__ void ring_release(uint32_t bar, int lane) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// x [M, K] bf16 as 3-D {64 k, M tokens, K/64 units}, 128B swizzle
static int make_map_x3d(CUtensorMap* mp, const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  if (!enc) return 901;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  return (int)enc(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int ret_err(cudaError_t e) {   // never leaves a pending error behind
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

// sk2 (m = 32): A = x tiles (TMA, ldmatrix), B = weights decoded from the 12-bit stream; a CTA owns R rows over all K;
// warps split rows (NWR) and each stage's K (WSK); escape warps add exact corrections. RG 5: out = bf16(bf16(p) * g),
// nss[t] += sum of bf16(p)^2 over N by FP32 RED (nss is the MoE's normbuf: its last CTA zeroes it every call).
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, int CL, bool PK, int RG>
__global__ void __launch_bounds__((NWR * WSK + 1 + (NSTAGE >= 4 ? 4 : NSTAGE)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws, __nv_bfloat16* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int pdl,
           const float* __restrict__ gain, float* __restrict__ part, int* __restrict__ cnt, float* __restrict__ nss,
           const __nv_bfloat16* __restrict__ xg) {
  static_assert(RG == 5 && CL == 1 && !PK, "r267: the folded-norm pooler, one CTA per row block, M = TOKR");
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = 768;
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = NSTAGE >= 4 ? 4 : NSTAGE;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);
  constexpr uint32_t XU = TOKR * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // the ring, once consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int nst = K / (UPS * 64);
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  // prologue stages: 1, or under PDL up to pw (weights only before the wait); pdl & 256: dependents released at entry
  const int pw = pdl & 15;
  const int P = pw > 0 ? min(pw, min(NSTAGE, nst)) : 1;
  if ((pdl & 256) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    if (pw) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * UPS);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    mbar_init(empty0, NW + NESC);
    for (int i = 1; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + NESC);
    }
    mbar_init(cbar, 32 * NESC);
    mbar_init(qbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pw) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {
    // producer: lane 0 refills the ring
    if (lane == 0) {
      for (int st = P; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, st * UPS);
      }
    }
    __syncwarp();
    return;
  }
  if (warp >= NW + 1) {
    // escape warps take turns on the stages (the table is in k order); lane t owns token t; one corr copy per warp
    const int ew = warp - (NW + 1);
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    constexpr int KST = UPS * 64;
    const uint32_t bq = base4 & 0xFFu;
    int pe = 1;
    for (int st = 0; st < nst; ++st) {
      const int kbeg = st * KST, kend = kbeg + KST;
      const int slot = st % NSTAGE;
      mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
      if ((st % NESC) != ew) {
        while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
        ring_release(empty0 + 8 * slot, lane);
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
              xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * TOKR + lane) & 7)) << 4) + (kc & 7) * 2);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
        }
        ++pe;
      }
      ring_release(empty0 + 8 * slot, lane);
    }
    mbar_arrive(cbar);
    __syncwarp();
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
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      // the slot is in registers: hand it back before decode and mma
      if (UPW == 1 && uu == 0) {
        ring_release(empty0 + 8 * slot, lane);
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
    }
    if (UPW > 1) {
      ring_release(empty0 + 8 * slot, lane);
    }
  }
  if (pw && !(pdl & 256)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // epilogue: the K-warps reduce through shared memory
  mbar_wait(cbar, 0);   // escape warps done with the ring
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
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      v.x += corr[c * CSZ + tt * CP + row];
      v.y += corr[c * CSZ + tt * CP + row + 1];
      v.z += corr[c * CSZ + tt * CP + row + 2];
      v.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    __nv_bfloat16* o = out + (size_t)tt * N + cta * R + row;
    if (ptab_s[0].y != 0)   // escape-balanced row order (0 for the pooler)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    // K39's skinny epilogue: q = bf16(float(bf16(p)) * g), sum(float(bf16(p))^2)
    const float4 g4 = *reinterpret_cast<const float4*>(gain + cta * R + row);
    const float2 pl = __bfloat1622float2(lo), ph = __bfloat1622float2(hi);
    lo = __floats2bfloat162_rn(pl.x * g4.x, pl.y * g4.y);
    hi = __floats2bfloat162_rn(ph.x * g4.z, ph.y * g4.w);
    float sq = (pl.x * pl.x + pl.y * pl.y) + (ph.x * ph.x + ph.y * ph.y);
    static_assert(R4 == 8 && NC % 32 == 0, "NRM: 8 quads per token (R = 32), whole warps");
#pragma unroll
    for (int sh = 1; sh < 8; sh <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);   // fixed tree
    if ((tid & 7) == 0) atomicAdd(nss + tt, sq);   // FP32 RED into the MoE's normbuf, as the W12 / W12T poolers do
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(o) = pk;
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, int CL, int RG>
static int launch_sk2(const void* Ws, const void* x, void* out, const void* ptab, int pmax, uint32_t base4, int M, int N,
                      int K, cudaStream_t stream, int pdl, const float* gain, float* part, int* cnt, float* nss) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int SST = ((UPS * TOKR * 128 + NW * UPW * NT * 768) + 1023) & ~1023;
  constexpr int CP = R + 1;
  constexpr int NESC = NSTAGE >= 4 ? 4 : NSTAGE;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((16 * MT * CP + 3) & ~3) * 4 +
                      (size_t)pmax * 8 + 128;
  if (M != TOKR) return -2;
  auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, NACC, CL, false, RG>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) { cudaGetLastError(); return -3; }
    if (smem + fa.sharedSizeBytes > (size_t)optin) return 902;
    int rc = ret_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes));
    if (rc) return rc;
    attr_done = true;
  }
  CUtensorMap xm;
  int rc = make_map_x3d(&xm, x, (uint64_t)M, (uint64_t)K, (uint32_t)TOKR, UPS);
  if (rc) return 1000 + rc;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / R);
  lc.blockDim = dim3((NW + 1 + NESC) * 32);
  lc.dynamicSmemBytes = smem;
  lc.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at_;
  lc.numAttrs = (pdl & 15) > 0 ? 1 : 0;
  return ret_err(cudaLaunchKernelEx(&lc, kern, xm, reinterpret_cast<const uint8_t*>(Ws), reinterpret_cast<__nv_bfloat16*>(out),
                                    reinterpret_cast<const int2*>(ptab), pmax, base4, M, N, K, pdl, gain, part, cnt, nss,
                                    (const __nv_bfloat16*)x));
}
}  // namespace r224
int r224_sk2(int64_t w, int64_t x, int64_t out, int64_t ptab, int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K,
             int64_t stream, int64_t pdl, int64_t gain, int64_t part, int64_t cnt, int64_t nss) {
  return r224::launch_sk2<2, 32, 2, 2, 2, 2, 4, 1, 1, 5>((const void*)w, (const void*)x, (void*)out,
      (const void*)ptab, (int)pmax, (uint32_t)base4, (int)M, (int)N, (int)K, (cudaStream_t)stream, (int)pdl,
      (const float*)gain, (float*)part, (int*)cnt, (float*)nss);
}
"""
R224_PDL = 256  # weight stages issued before griddepcontrol.wait (0: no PDL attribute) | 256 x (release at kernel start)
R267_ON = 1  # 1: the pooler at 32 tokens runs sk2; 0 (the structural twin): built and proven, the trunk's paths run
_r224_box = {}


def _r224_ext():
    if "ext" not in _r224_box:
        _r224_box["ext"] = load_inline("r267_" + hashlib.sha256(R224_CUDA_SRC.encode()).hexdigest()[:12],
                                       "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r224_sk2(" + ", ".join(["int64_t"] * 15) + ");",
                                       cuda_sources=R224_CUDA_SRC, functions=["r224_sk2"], no_implicit_headers=True,
                                       with_pytorch_error_handling=False, verbose=False,
                                       extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r224_box["ext"]


def _r224_build():
    """prepare()'s build thread: never raises; a failed build keeps the skinny."""
    try:
        _r224_ext()
    except Exception as exc:  # noqa: BLE001
        _r224_box["err"] = repr(exc)[-200:]


def _r224_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, 7)


def _r224_sk2_compress(w):
    """vjeux's sk2_compress: lossless 12-bit B-fragment tile-units [N/8, K/64, 768] + exact escapes, or None."""
    n, k = w.shape
    tu = w.view(n // 8, 8, k // 64, 4, 2, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _r224_window(e71)
    code = (sign << 3) | o
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // 200:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    codes = torch.cat([c8[..., 0:4] | (c8[..., 4:8] << 4), c8[..., 8:12] | (c8[..., 12:16] << 4)], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    wdec = ((((sign << 7) | (base + o)) << 8) | low)[esc].to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    if not bool(((wdec + (wtrue - wdec)) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()
    return {"packed": packed, "base4": base * 0x01010101, "rows": rows, "cols": cols, "wbits": wbits}


def _r224_sk2_plan(w):
    """vjeux's sk2_prepare for the pooler (R 32, NT 2, NWR 2, WSK 2, UPW 2): stage-major stream, per-CTA escape table."""
    R, NT, NWR, WSK, UPW = 32, 2, 2, 2, 2
    dev = w.device
    n_rows = w.shape[0]
    comp = _r224_sk2_compress(w.contiguous())
    if comp is None:
        return None
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    ncta = n_rows // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    U, ups = w.shape[1] // 64, WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(ncta).view(1, -1, 1, 1, 1)
    wv = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    stream = comp["packed"][c * (R // 8) + (wv // WSK) * NT + nt, s * ups + (wv % WSK) * UPW + uu].contiguous()
    return {"stream": stream, "tab": tab.contiguous(), "pmax": pmax, "base4": comp["base4"], "n": n_rows, "k": w.shape[1],
            "part": torch.zeros((n_rows,), dtype=torch.float32, device=dev),   # unused (was the u64 fixed-point sums)
            "cnt": torch.zeros((1,), dtype=torch.int32, device=dev)}           # unused (was the ticket)


def _r224_launch(st, x, out, gain, nss):
    p = st["plan"]
    return st["ext"].r224_sk2(p["stream"].data_ptr(), x.data_ptr(), out.data_ptr(), p["tab"].data_ptr(), p["pmax"],
                              p["base4"], x.shape[0], p["n"], p["k"], torch.cuda.current_stream().cuda_stream, R224_PDL,
                              gain.data_ptr(), p["part"].data_ptr(), p["cnt"].data_ptr(), nss.data_ptr())


def _r224_prepare(state):
    """r224's proof: every k one-hot through the serving kernel against bf16(w * gain) bit for bit, the folded norm in
    FP64 against the skinny's semantics, a rerun's q bit-identical, its FP32-RED sums within 1e-5; else None (K39's
    skinny)."""
    report = "build " + _r224_box.get("err", "none")[:80]
    st = None
    try:
        ext = _r224_box.get("ext")
        if ext is not None:
            w = state["dense"]["pooler"]
            n, k = w.shape
            m = 32
            plan = _r224_sk2_plan(w)
            report = "pack"
            if plan is not None and plan["n"] == n:
                cand = {"ext": ext, "plan": plan}
                gain, nss = state["pre_expert_gain"], torch.zeros((32,), dtype=torch.float32, device=w.device)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
                eye = torch.eye(k, dtype=torch.bfloat16, device=w.device)
                got = torch.empty((k, n), dtype=torch.bfloat16, device=w.device)
                rc = 0
                for i in range(0, k, m):
                    rc |= _r224_launch(cand, eye[i:i + m].contiguous(), out, gain, nss)
                    got[i:i + m] = out
                want = (w.t().float() * gain[None, :]).to(torch.bfloat16)
                exact = rc == 0 and bool(torch.equal(got.view(torch.int16), want.view(torch.int16)))
                del eye, got, want
                x = _r86_proof_input(m, k, 22400 + m)
                o1, o2 = torch.empty_like(out), torch.empty_like(out)
                nss.zero_()  # the FP32 RED accumulates into nss (in serving: the MoE's normbuf, zeroed by its last CTA)
                rc |= _r224_launch(cand, x, o1, gain, nss)
                s1 = nss.clone()
                nss.zero_()
                rc |= _r224_launch(cand, x, o2, gain, nss)
                torch.cuda.synchronize()
                # K39's _skinny_tc_fused semantics (in torch): q = bf16(float(bf16(p)) * g), sums of bf16(p)^2
                pr = (x.double() @ w.double().t()).to(torch.bfloat16).float()
                qr = (pr * gain[None, :]).to(torch.bfloat16).double()
                sr = (pr.double() ** 2).sum(1)
                close = (float((o1.double() - qr).norm() / qr.norm()) < 4e-3
                         and float(((s1.double() - sr).abs() / sr).max()) < 1e-4
                         and float(((s1.double() - nss.double()).abs() / nss.double()).max()) < 1e-5)
                ok = exact and rc == 0 and close and bool(torch.equal(o1.view(torch.int16), o2.view(torch.int16)))
                report = "ok" if ok else ("rc%d" % rc if rc else ("onehot" if not exact else "fp64"))
                st = cand if ok else None
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - any failure keeps the skinny
        report, st = repr(exc)[:80], None
    print("R224 pooler32=" + report, flush=True)
    return st


def _r224_pooler(x, st, gain, normbuf):
    """The 32-token pooler with K39's folded pre-expert norm (out = bf16(bf16(p) * gain), normbuf[t] = sum of bf16(p)^2)
    through the proven plan, else None (the skinny)."""
    if (not R267_ON or st is None or x.shape[0] != 32 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.shape[1] != st["plan"]["k"] or x.data_ptr() % 16 or gain.dtype != torch.float32 or normbuf.numel() < 32):
        return None
    out = torch.empty((32, st["plan"]["n"]), dtype=torch.bfloat16, device=x.device)
    rc = _r224_launch(st, x, out, gain, normbuf)
    if rc:
        raise RuntimeError("r267 pooler32 launch failed: %d" % rc)
    return out
