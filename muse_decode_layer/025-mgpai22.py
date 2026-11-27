# okc: problem=muse_decode_layer
# t-1055 ol256: o at 240-256 tokens on ol_kernel (PDL), ahead of the L120 pin (tune/t1055/mk_ol256.py)
# c62+V3A4+nrg128 + fp16-s1w (t-1053: s1 held in FP16 between the two boundaries at T>=192, RULE-2230 1c(1); tune/t1053/mk_fp16s1_wide.py): c58d + vf32ex + ls3v + C15 + seghv32 (c60) + NEARBY D+F+F17 (c61) + P1 v1f + vfpes v16f/v32f (c62) + NEARBY V3 + A4 (t-1029's c61 hunks, re-targeted by t-1026) + nrg128 (t-1036: SGLang boundary launch_config (1024, True) at T=128 only; t-1070 071143Z STRICT v16s/v16f) + nrgband (t-1036: SGLang boundary per-m launch config 133-191:512:nopf; tune/t1036/mk_nrgband.py) + LT3f, SKXN-80 (t-1029, c68) + LSv33 (t-1029) + mid33 (t-1036: mid16 at T=33..36 on route_compact's 8-token items; tune/t1036/mk_mid33.py) + widew0 (t-1014 port of MoE 33dd0a2f via t-1070 ww0: wide_step wg_wait<0>, v32) + vf2f16g (t-1052: two stage loads in flight in the non-cluster attn_verify_vf, B 15/16) + w2rowwarp (t-1051: mega_t1 W2 row fill per warp, __syncwarp; T=1) + fe-nocl (t-1051: qkv_attn_t1 launched without the 16-CTA cluster; T=1) + orf (t-1026/t-1075: v1s o as one 512-thread CTA per SM beside attn_verify_vcl, W_o in registers before the wait) + qbpk-t128 (t-1055: v16 qkv_gate qb as the BF16 row's qb_kernel, tune/t1055/mk_qbpk.py) (t-0044 c72a stack).
# dport-c53 (rule-0723): c44r 13ec23b3 + swt8 d16s (c48 delta) + lsbitp v1f + qsingle (c50 fix) + idxca d1f PF + w2ca d32s/d32f.
"""One Muse Spark Open decoder layer on one H200 (TP8/EP8), SGLang's order with fused kernels.

  T=1                         qkv and attention as below (sliding windows: one launch, qkv_attn_t1,
                              whose attention CTAs, one 16-CTA cluster per KV head, gather their
                              K/V while the other CTAs project qkv, then take its rows through
                              flagged words), then everything from
                              the o projection to the ffn boundary in one persistent launch (mega_t1,
                              see _MEGA_CU): one CTA per SM streams its share of every weight
                              through a shared-memory ring in phase order while its consumer warps
                              compute, with flagged-word handoffs, claimed work and one grid barrier
                              between phases. The per-kernel T=1 paths below remain the fallback
                              when one such CTA per SM cannot be resident (mega_grid() == 0); on
                              H200 they do not run.

  qkv_gate projection         whole-row CUDA kernel over its lossless 12-bit form up to T=8 (no
                              split-K workspace), single-launch; at 9-32 tokens gv_kernel over a
                              12-bit A-fragment form (144 clusters of four K splits, DSMEM reduce;
                              at 17-32 one wave of 576 CTAs), the swap-AB qb_kernel (3-split clusters)
                              at 113-128 tokens, a pinned cuBLASLt algorithm at 256, cuBLAS elsewhere
  attention                   a programmatic dependent of qkv (whose Triton or whole-row kernel
                              triggers at entry): stages its first cache tiles (verify also loads
                              the scales and RoPE frequencies beside the length and builds the
                              RoPE table while the page indices load), then waits for qkv before
                              reading it.
                              One split-KV kernel: per-head QK RMSNorm, interleaved RoPE on
                              sliding layers, FP8 K/V store at cache_loc, paged causal attention
                              over every visible key (FP16 queries at decode, E4M3 at verify, as
                              FA3); DSMEM cluster or global-max merge applies RMSNorm x sigmoid(gate).
                              Sliding decode uses one 256-thread CTA per SM with 128-key stages and
                              (grids of at most 128 CTAs, e.g. B1..B9, B16, B32) one cluster per request that
                              pushes merge entries with st.async onto per-rank transaction
                              mbarriers, one warp per merged row. TP8 page-1 full-layer decode
                              runs instances with Hq 16, Hkv 2, page 1 and stride 2304 as
                              compile-time constants. Long full-layer decodes of at
                              most 28 16-split clusters (one wave; B1 at 80K: 20 clusters) push
                              rows the same way, store one cluster partial per row and count in on
                              a per-row counter; the last cluster merges the row (no combine
                              launch). One-request sliding L8/window-2048/RoPE verify runs a
                              16-CTA cluster per KV head (attn_verify_vcl), one 64-key stage per
                              warpgroup, merged by st.async pushes in the same launch; batched
                              sliding verify uses one KV head per 128-thread CTA, compact 64-byte
                              rows, a two-stage ring and 64-token minimum splits (6 splits from 32
                              requests); long full-verify splits issue P V(st - 1) after Q K^T(st)
                              retires (nothing in flight across the loop edge, triple-buffered V^T)
                              and store V^T late, beside the exponentials. Merges of >256 splits
                              serialize, other grids use PDL (the compact full verify triggers only
                              after its stage loop; verify counts in 257..320 drop to 256); grids of
                              at most 8 splits merge in one 8-wide round at 56 registers (four
                              combine CTAs an SM). A page-1 full verify of 9-32 units at >= 24
                              stages per CTA runs attn_verify_seg instead: 2 CTAs per SM over the
                              units laid end to end, ranges weighted by an SM-pair speed handshake,
                              partials at column c+u merged by attn_combine_seg (PDL).
                              Verify transposes exact FP8 byte pairs with ldmatrix and byte_perm
  o projection                bf16 GEMM (whole-row kernel at T=2-8, ost_kernel at 9-16 and on sliding
                              layers at 17-32: a programmatic dependent of attention holding its
                              12-bit weights in shared memory, bulk-copied while attention runs;
                              ol_kernel at 113-128 tokens, a pinned
                              cuBLASLt algorithm at 256); all-reduce is the identity. At
                              T=1 a programmatic dependent of attention (which triggers at entry)
                              streams its whole weight slice into shared memory before
                              griddepcontrol.wait (fragment-order copy); it triggers the next boundary
  attn boundary               T=2-32: CUDA programmatic dependent of o (an 8-CTA cluster a row):
                              loads s0 and gains before griddepcontrol.wait (pdl_wait_landed); stores
                              the ffn input and the post-norm rstd per row, not the FP32 stream;
                              triggers at entry so the pooler + router stages weights under it.
                              T>=192 (fp16-s1): bnd16_attn (wide_bnd) stores s1, the stream into the ffn
                              boundary, in FP16.
                              Other T: SGLang fused_norm_residual on plain tensors (T=128..128: 1024 threads
                              with weight prefetch; T=133..191: 512 threads without weight prefetch; measured
                              faster on H200; both boundaries)
  router || pooler            T=2-8: one programmatic dependent of the boundary (pool_router8): every
                              warp streams 8 steps of the router's BF16 hi|lo pair, then its pooler
                              rows from the pooler's 12-bit form; the CTAs count their router
                              partials in and one extra CTA routes and compacts the local routes
                              while the pooler streams.
                              T=9-32: one swap-AB wgmma launch (pr_kernel, see _PR_CU): 128 CTAs,
                              each streaming 8 of the router's BF16 hi/lo units, then its share of
                              the pooler's 12-bit units (two consumer warpgroups rebuild them to
                              BF16 A fragments in registers); one warp a CTA routes a token, the last
                              compacts the routes. T=1 or T>32: pooler first, router on the side stream;
                              T>32 also compacts local routes there. Router split-K plans fit the
                              SMs and shared memory the pooler leaves
  pre-expert norm             T=1: every w13 CTA (a PDL dependent of the pooler) applies it to the
                              pooler's row in shared memory, in the CUDA norm's order; T=2-8: CUDA PDL
                              dependent of pool_router8 that triggers p8_fused once it has completed;
                              T>=9: Triton norm triggering w13 (above 128 tokens it also stores the
                              wide items' permuted copy). The side stream joins first, so w13
                              stages weights before reading x
  experts                     T=1 uses direct top-k slots and device local_start mapping, avoiding
                              the route launch; T=2-8 runs p8_fused (below), which derives the
                              routing from the ids itself; T>=9 uses the compaction of the fused
                              pooler + router (T=9-32) or the side stream. NVFP4 w13/w2 use
                              exact in-register dequant, fused SwiGLU, then whole-row norm and sum.
                              prepare() permutes the bits of each lane's 128-bit code fragment
                              (LAYOUT) so 12 of its 16 BF16x2 operands take one shift and one mask;
                              p8_fused and the T>=33 hot path read a second copy (w13qh / w2qh,
                              HOT_LAYOUT: one mask after at most one shift per operand, two shared
                              select words, 32 integer ops per fragment instead of 36).
                              T=2-8 is one persistent p8_fused launch (one CTA per SM over (active
                              expert, 64-row tile) units: w13 tiles, then w2 K-half pieces; a
                              producer warp bulk-copies codes, scales and the expert's token rows
                              into a three-stage ring, 16 mma.sync consumer warps, an epilogue
                              warp publishing per-expert counters, norm warps of the last CTAs);
                              T9..32 uses
                              4-warp/32-row units of route items of up to 8 tokens of one expert
                              (w13 and w2 persistent grids, item-major, hottest first); larger
                              T uses hot-first 32-route items, 128-row
                              CTAs and a four-stage cp.async ring (K loop unrolled by four with its
                              last round peeled, so every loop refill is unconditional; 36 KiB,
                              five CTAs per SM; constant-stride cp.async addresses). Above 128
                              tokens an expert with more than 32 tokens instead takes near-equal
                              wide items of at most 64 tokens on a side stream forked after the
                              pre-expert norm (concurrent graph branch): register-A wgmma m64nNk16
                              decodes each fragment once for the item, its tokens a swizzled
                              shared-memory B in a permuted k order that the norm stores beside
                              its output (wide w13 stores the intermediate rows the same way for
                              wide w2). Gate/up rows
                              interleave by 16. prepare() stores each 32-bit word of block scales
                              rotated so every scale's bits sit on the BF16 bits they map to. When
                              every E4M3 block scale of a bank is a positive normal (prepare()
                              checks the weights once), every T>=2 expert kernel turns a scale
                              into its exact BF16 multiplier with one lop3; other banks keep the
                              general sign- and subnormal-safe decode. The T=2..8 kernels and the
                              T=9..32 w2 take each lane's codes, scales and activations at
                              constant strides from one base
                              (lanes past a CTA's tokens read its last token's row); the T=9..32
                              w13 addresses each k-group from the tile base (faster there).
                              When every bank's scale exponents span at most 8 binades (prepare()
                              censuses each expert and checks every rebuilt byte), the T=9..256
                              kernels (mid_w13 / mid_w2, hot_fused, hot_gemm, wide_gemm) read an
                              exact six-bit scale stream: code = byte - 8 * eb per bank, four
                              k-groups' scale words in three, 2^eb folded into the bank's FP32
                              global scale (T=1 and T=2..8 keep the eight-bit scales).
                              Hot w2 splits K across two CTAs, each storing its FP32-accumulated K
                              half as a BF16 bank (v77-bank16), and the norm sums both in FP32;
                              NC dispatch precedes each item's K loop.
                              At T=1, w2 (programmatic dependent of w13) stages four k-groups of
                              weights per warp before waiting, and the norm waits after its weights.
                              At T=9..32 w2 triggers at
                              entry and the norm is its programmatic dependent; above 32 tokens the
                              hot path's w13 -> w2 -> norm is a programmatic chain (each triggers at
                              entry and stages its first k-group of weights before waiting), except
                              that above 128 tokens the norm follows the wide branch's join.
  unpooler                    T<=8 computes 1024 columns (T=1 pads in the GEMM store; T=2-8 keeps
                              only the physical prefix). At T=2-8, 512-thread CTAs of 8 rows run as a
                              programmatic dependent of p8_fused whose weight loads land before it waits; at T=1 it
                              prefetches like o while the expert norm runs; at T=9-16 cps12 and at
                              T=17-32 mw (muse_bf16_proj's mma.sync and register-A wgmma kernels over
                              its 12-bit form), programmatic dependents of the expert norm that issue
                              their first weight loads, wait, then read activations; at exactly 128
                              lq_kernel (muse_bf16_proj's swap-AB wgmma over the 12-bit form with an
                              exact escape-correction wgmma group; see _LQ_CU), also a programmatic
                              dependent of the expert norm: its W ring fills and its escape lists load
                              before the x warp waits and loads x; pinned cuBLASLt at 256
  ffn boundary                T=2-32: CUDA programmatic dependent of the unpooler (which triggers at
                              entry): rebuilds the post-attention stream bit for bit from s0, o's
                              output and the rstd before griddepcontrol.wait, then applies the
                              unpooler row, substituting structural +0 before tail loads at T=2-8.
                              T>=192 (fp16-s1): bnd16_ffn reads the FP16 s1 (SGLang's map and op order,
                              512 threads without weight prefetch).
                              Other T: SGLang fused_norm_residual

Weights stay at their stored precision: NVFP4 codes, E4M3 block scales and FP32 global scales are
permuted losslessly in prepare(); BF16 weights are used as they come, in lossless step-major
(whole-row kernels) and tile-major swizzled (swap-AB) repacks, or in a lossless 12-bit form (qkv_gate
at T<=8, the pooler at T<=32 and in mega_t1, the unpooler at T=9-32 and 128: each weight's low byte plus a
4-bit sign / exponent-offset code from the matrix's 8-value exponent window, rebuilt to BF16 in
registers; the rare weights outside the window decode to a fixed in-window value and are corrected
exactly from escape lists; prepare() checks the round trip bit for bit, and cps12, mw and lq also by one-hot
rows through the kernels); o and the unpooler also keep a transposed copy for the pinned cuBLASLt
layouts; the router reads its FP32
weights with FP32 FMAs at one token and uses a BF16 hi + lo pair with FP32 accumulation above. Each
split-K projection has separate workspace so the router and pooler can overlap without sharing
counters or partial sums.

L2 policy (v71-evict): the weight streams of our own kernels (experts, pooler, router, qkv, o,
unpooler, mega_t1) and the attention kernels' K/V cache reads load with an L2::evict_first cache hint,
so a weight or cache line is the first victim and the layer's live intermediates (dirty FP32 stream,
attention partials, expert rows) are neither evicted nor written back while those streams run.
pool_router8 (pooler + router at T=2-8) keeps the default policy: with the hint it ran about 0.6 us
slower on verify-1 sliding. The x activations that every row-tile CTA re-reads within one call (the mw, ol, qb
and split12 TMA x loads) take an L2::evict_last policy, and tiny_l12's x loads an L1::evict_last hint. Every
hinted line is input or intermediate data of the current call; there is no persisting access-policy window.
Hinted cp.async copies take
a per-thread shared address (thread_saddr, kv_zero): from a CTA-uniform one, ptxas emits a hinted
LDGSTS with an odd uniform descriptor register that raises cudaErrorIllegalInstruction."""

from concurrent.futures import ThreadPoolExecutor
import functools
import math
from typing import Callable, NamedTuple, Optional, TypedDict

import torch
from torch import nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda

from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import cluster_size_for_num_tokens, fused_norm_residual
from sglang.kernels.ops.muse_spark_v12.routing import fused_muse_spark_routing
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
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position (seq_lens + block offset)
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # FA3's tile schedule; unused here
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
SLICED_UNPOOL_MAX_TOKENS = 8  # up to this many tokens the unpooler runs on this GPU's slice
UNPOOL_SLICE = HIDDEN // 8
DEC_VFOLD = 1

_L12_DEC = r"""
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* w) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  w[0] = __byte_perm(l0, ha, 0x5140);
  w[1] = __byte_perm(l0, ha, 0x7362);
  w[2] = __byte_perm(l1, hb, 0x5140);
  w[3] = __byte_perm(l1, hb, 0x7362);
}
"""


_ATTN_CUDA = ("#define OKC_VFOLD 1\n" if DEC_VFOLD else "") + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <numeric>

namespace cg = cooperative_groups;

namespace {

constexpr int TS = 64;                  // tokens per pipeline stage
constexpr int STAGE_BYTES = TS * 256;   // 128 B of K and 128 B of V per token (two KV heads)
constexpr int PD = 4;                   // page-index prefetch distance, in stages
constexpr float LOG2E = 1.4426950408889634f;
constexpr unsigned FULL = 0xffffffffu;

struct Params {
  const __nv_bfloat16* qkv;
  const long long* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  float* part_o;
  float* part_ml;
  __nv_bfloat16* out;
  int* counters;  // one arrival counter per (request, head group); zero between launches. [2048, 3040):
  int L, Hq, Hkv, max_pages, page_shift, window, nsplit, rope, qkv_stride;
  float qk_factor, sm_scale;
  int batch;  // requests (the length-balanced split reads every length)
  int bal;    // full TP8 decode: CTA budget of the length-balanced split (0 = nsplit per pair)
  int seg;    // full verify / TP8 decode: SM count of the segmented balanced split (0 = off; seg_plan)
  int seg_gap;  // ... virtual stages charged for a CTA starting another unit
  int dyn_perm;  // segmented decode: CTA id x dyn_perm mod G is the virtual id (attn_decode_dyn)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t kv_zero() {
  uint32_t t;
  asm("mov.u32 %0, %%tid.x;\n" : "=r"(t));
  return t >> 30;
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst) + kv_zero()),
               "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void bar_wg(int kh) { asm volatile("bar.sync %0, 128;\n" ::"r"(1 + kh) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t x) {
  uint32_t r;
  const unsigned short h = static_cast<unsigned short>(x & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_fp8x2(float lo, float hi) {
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  return pack_fp8x2(a, b) | (pack_fp8x2(c, d) << 16);
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ __nv_bfloat162 ld_bf162_before_wait(const __nv_bfloat16* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}
__device__ __forceinline__ uint4 ld_u4_before_wait(const __nv_bfloat16* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(d[i][e])::"memory");
}
__device__ __forceinline__ void keep_live(const uint32_t (&a)[4]) {
  asm volatile("" ::"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
}
__device__ __forceinline__ uint64_t smem_desc(const void* ptr, int layout, int sbo_bytes) {
  const uint32_t addr = smem_u32(ptr);
  uint64_t d = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(1u) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFF) << 32;
  d |= static_cast<uint64_t>(layout) << 62;
  return d;
}
__device__ __forceinline__ void wgmma_e4m3_64x64(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc,
                                                 int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}

__device__ __forceinline__ void wgmma_e4m3_ss_64x64(float (&d)[8][4], uint64_t a, uint64_t b, int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3])
      : "l"(a), "l"(b), "r"(accumulate));
}

__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
#pragma unroll
  for (int i = 0; i < 9; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(d[i][e])::"memory");
}
__device__ __forceinline__ void wgmma_e4m3_64x72(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

__device__ __forceinline__ void wgmma_e4m3_ss_64x64_h(uint32_t (&d)[8][2], uint64_t a, uint64_t b, int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]),
        "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]),
        "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
      : "l"(a), "l"(b), "r"(accumulate));
}
__device__ __forceinline__ void fence_regs(uint32_t (&d)[8][2]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(d[i][0]), "+r"(d[i][1])::"memory");
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t f16x2_splat(float x) {
  const uint32_t h = __half_as_ushort(__float2half_rn(x));
  return h | (h << 16);
}
__device__ __forceinline__ float f16_lo(uint32_t x) { return __half2float(__ushort_as_half(static_cast<uint16_t>(x & 0xffffu))); }
__device__ __forceinline__ float f16_hi(uint32_t x) { return __half2float(__ushort_as_half(static_cast<uint16_t>(x >> 16))); }
__device__ __forceinline__ uint32_t e4m3_ex2_h(uint32_t s, uint32_t a, uint32_t c) {
  uint32_t y;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\n" : "=r"(y) : "r"(s), "r"(a), "r"(c));
  asm("add.rn.f16x2 %0, %0, %1;\n" : "+r"(y) : "r"(0x64006400u));
  return y;
}
__device__ __forceinline__ uint32_t e4m3_pack4_h(uint32_t lo, uint32_t hi) { return __byte_perm(lo, hi, 0x6420); }
__device__ __forceinline__ uint32_t e4m3_ex2_f(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  asm("add.rn.f16x2 %0, %0, %1;\n" : "+r"(r) : "r"(0x64006400u));
  return r;
}

struct Range {
  int seq, r0, r1, n_st;
};
__device__ __forceinline__ Range split_range_at(const Params& p, int seq, int split) {
  Range R;
  R.seq = seq;
  const int hi = R.seq + p.L;
  const int lo = p.window ? max(0, R.seq - p.window + 1) : 0;
  int per = (hi - lo + p.nsplit - 1) / p.nsplit;
  per = (per + TS - 1) / TS * TS;
  R.r0 = lo + split * per;
  R.r1 = min(hi, R.r0 + per);
  R.n_st = (R.r1 - R.r0 + TS - 1) / TS;
  return R;
}
__device__ __forceinline__ Range split_range(const Params& p, int b, int split) {
  return split_range_at(p, __ldg(p.seq_lens + b), split);
}
__device__ __forceinline__ int active_splits(const Params& p, int seq) {
  const int hi = seq + p.L;
  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  int per = (hi - lo + p.nsplit - 1) / p.nsplit;
  per = (per + TS - 1) / TS * TS;
  return (hi - lo + per - 1) / per;
}
__device__ __forceinline__ int active_splits_vf(const Params& p, int seq) {
  return (seq - max(0, seq - p.window + 1)) / (p.window / p.nsplit) + 1;
}

//
__device__ __forceinline__ int bal_kest(float st, int W) {
  return __float2int_rd(__fmul_rn(st, __frcp_rn(static_cast<float>(W)))) + 1;
}
struct BalCta {
  int b, hp, split, cnt;
  Range R;
};
__device__ __forceinline__ BalCta bal_cta(const Params& p, int c) {
  const int lane = threadIdx.x & 31, hpairs = p.Hkv >> 1, units = p.batch * hpairs;
  const bool on = lane < p.batch;
  const int seq = on ? __ldg(p.seq_lens + lane) : 0;
  const int st = on ? (seq + p.L + TS - 1) / TS : 0;
  const float fst = static_cast<float>(st);
  const int tot = __reduce_add_sync(FULL, st) * hpairs, mx = __reduce_max_sync(FULL, st);
  int lo = max((tot + p.bal - 1) / p.bal, (mx + p.nsplit - 2) / (p.nsplit - 1));
  int hi = max(lo, (tot + p.bal - units - 1) / (p.bal - units));
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (__reduce_add_sync(FULL, on ? bal_kest(fst, mid) : 0) * hpairs <= p.bal)
      hi = mid;
    else
      lo = mid + 1;
  }
  const int per = on ? (st + bal_kest(fst, lo) - 1) / bal_kest(fst, lo) : 1;
  const int n = on ? (st + per - 1) / per * hpairs : 0;  // this request's CTAs
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += y;
  }
  const unsigned hit = __ballot_sync(FULL, on && c < incl);
  BalCta o = {-1, 0, 0, 0, {0, 0, 0, 0}};
  if (!hit) return o;
  const int src = __ffs(hit) - 1;
  const bool me = lane == src;
  const int first = __reduce_add_sync(FULL, me ? incl - n : 0);
  const int pt = __reduce_add_sync(FULL, me ? per : 0) * TS;
  o.b = src;
  o.cnt = __reduce_add_sync(FULL, me ? n : 0) / hpairs;
  o.hp = (c - first) / o.cnt;
  o.split = c - first - o.hp * o.cnt;
  o.R.seq = __reduce_add_sync(FULL, me ? seq : 0);
  o.R.r0 = o.split * pt;
  o.R.r1 = min(o.R.seq + p.L, o.R.r0 + pt);
  o.R.n_st = (o.R.r1 - o.R.r0 + TS - 1) / TS;
  return o;
}

template <int NT, bool FCL_INDEX = false>
struct Gather {
  static constexpr int TPW = TS / (NT / 32);  // tokens per warp per stage
  static constexpr int IT = TPW / 4;          // a warp instruction moves 4 rows (8 lanes x 16 B)
  const int* pt;
  const uint8_t* kc;
  const uint8_t* vc;
  size_t row_bytes, head_off;
  int r0, r1, seq, kv_lim, pshift, pmask, warp, lane;
  int idxq[PD];

  __device__ __forceinline__ int load_idx(int st) const {
    const int pos = r0 + st * TS + TPW * warp + lane;
    int v = 0;
    if (lane < TPW && pos < kv_lim) {
      if constexpr (FCL_INDEX) v = __ldca(pt + (pos >> pshift));
      else v = __ldg(pt + (pos >> pshift));
    }
    return v;
  }
  __device__ __forceinline__ void init() {
#pragma unroll
    for (int k = 0; k < PD; ++k) idxq[k] = load_idx(k);
  }
  __device__ __forceinline__ void issue(int st, uint8_t* sK, const uint8_t* sNew, bool new_ready) {
    uint8_t* sV = sK + TS * 128;
    const int idx = idxq[0];
#pragma unroll
    for (int k = 0; k < PD - 1; ++k) idxq[k] = idxq[k + 1];
    idxq[PD - 1] = load_idx(st + PD);
    const int base = r0 + st * TS;
    const int c = lane & 7;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
      const int tl = TPW * warp + 4 * it + (lane >> 3);
      const int pidx = __shfl_sync(FULL, idx, 4 * it + (lane >> 3));
      const int pos = base + tl;
      const int so = tl * 128 + ((c ^ (tl & 7)) << 4);
      if (pos < kv_lim) {
        const size_t row = (static_cast<size_t>(pidx) << pshift) + (pos & pmask);
        const size_t off = row * row_bytes + head_off + c * 16;
        cp_async16(sK + so, kc + off);
        cp_async16(sV + so, vc + off);
      } else if (pos < r1) {
        if (new_ready) {
          const int j = pos - seq;
          *reinterpret_cast<uint4*>(sK + so) = *reinterpret_cast<const uint4*>(sNew + j * 256 + c * 16);
          *reinterpret_cast<uint4*>(sV + so) = *reinterpret_cast<const uint4*>(sNew + j * 256 + 128 + c * 16);
        }
      } else {
        *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
};

template <int NT, bool FCL_INDEX = false>
__device__ __forceinline__ Gather<NT, FCL_INDEX> make_gather(const Params& p, const Range& R, int b, int hp, int warp,
                                                  int lane) {
  Gather<NT, FCL_INDEX> G;
  G.pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  G.kc = p.k_cache;
  G.vc = p.v_cache;
  G.row_bytes = static_cast<size_t>(p.Hkv) * 64;
  G.head_off = static_cast<size_t>(hp) * 128;
  G.r0 = R.r0;
  G.r1 = R.r1;
  G.seq = R.seq;
  G.kv_lim = min(R.r1, R.seq);
  G.pshift = p.page_shift;
  G.pmask = (1 << p.page_shift) - 1;
  G.warp = warp;
  G.lane = lane;
  return G;
}

constexpr int IR = 8;
template <int NH = 2>
struct GatherWG {
  const int* pt;
  const uint8_t* kc;
  const uint8_t* vc;
  int* sIdx;  // [IR][TS]
  size_t row_bytes, head_off;
  int r0, r1, seq, kv_lim, pshift, pmask, wtid, kh;

  __device__ __forceinline__ void load_idx(int st) const {
    const int pos = r0 + st * TS + wtid;
    if (wtid < TS && pos < kv_lim) cp_async4(sIdx + (st & (IR - 1)) * TS + wtid, pt + (pos >> pshift));
  }
  __device__ __forceinline__ void issue(int st, uint8_t* sK, const uint8_t* sNew, bool new_ready) const {
    uint8_t* sV = sK + TS * NH * 64;
    const int* idx = sIdx + (st & (IR - 1)) * TS;
    const int base = r0 + st * TS, lane = wtid & 31, warp = wtid >> 5;
    const int c = lane & 3, cg = 4 * kh + c;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int tl = 16 * warp + 8 * it + (lane >> 2);
      const int pos = base + tl;
      const int so = tl * NH * 64 + ((cg ^ ((tl * NH / 2) & (4 * NH - 1))) << 4);
      if (pos < kv_lim) {
        const size_t row = (static_cast<size_t>(idx[tl]) << pshift) + (pos & pmask);
        const size_t off = row * row_bytes + head_off + c * 16;
        cp_async16(sK + so, kc + off);
        cp_async16(sV + so, vc + off);
      } else if (pos < r1) {
        if (new_ready) {
          const int j = pos - seq;
          *reinterpret_cast<uint4*>(sK + so) = *reinterpret_cast<const uint4*>(sNew + j * NH * 128 + cg * 16);
          *reinterpret_cast<uint4*>(sV + so) = *reinterpret_cast<const uint4*>(sNew + j * NH * 128 + NH * 64 + cg * 16);
        }
      } else {
        *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __device__ __forceinline__ void issue_reg(int gidx, uint8_t* sK) const {
    uint8_t* sV = sK + TS * NH * 64;
    const int lane = wtid & 31, warp = wtid >> 5;
    const int c = lane & 3, cg = 4 * kh + c;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int tl = 16 * warp + 8 * it + (lane >> 2);
      const int pidx = __shfl_sync(FULL, gidx, 8 * it + (lane >> 2));
      const int pos = r0 + tl;
      const int so = tl * NH * 64 + ((cg ^ ((tl * NH / 2) & (4 * NH - 1))) << 4);
      if (pos < kv_lim) {
        const size_t row = (static_cast<size_t>(pidx) << pshift) + (pos & pmask);
        const size_t off = row * row_bytes + head_off + c * 16;
        cp_async16(sK + so, kc + off);
        cp_async16(sV + so, vc + off);
      } else if (pos >= r1) {
        *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
};

template <int NH = 2>
__device__ __forceinline__ GatherWG<NH> make_gather_wg(const Params& p, const Range& R, int b, int hp, int kh, int wtid,
                                                   int* sIdx) {
  GatherWG<NH> G;
  G.pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  G.kc = p.k_cache;
  G.vc = p.v_cache;
  G.sIdx = sIdx;
  G.row_bytes = static_cast<size_t>(p.Hkv) * 64;
  G.head_off = static_cast<size_t>(hp) * NH * 64 + kh * 64;
  G.r0 = R.r0;
  G.r1 = R.r1;
  G.seq = R.seq;
  G.kv_lim = min(R.r1, R.seq);
  G.pshift = p.page_shift;
  G.pmask = (1 << p.page_shift) - 1;
  G.wtid = wtid;
  G.kh = kh;
  return G;
}

template <int NT, int LMAX, int NH = 2>
struct Prep {
  static constexpr int QC = NH * 64 * LMAX / NT;
  static constexpr int KC = (NH * 16 * LMAX + NT - 1) / NT;
  uint4 qv[QC];
  uint4 kv[KC];
  long long crow[KC];
};

template <int NT, int LMAX, int NH = 2, bool CROW = true>
__device__ __forceinline__ void prep_load(const Params& p, bool load_kv, int b, int hp, Prep<NT, LMAX, NH>& P) {
  const int tid = threadIdx.x, L = p.L;
#pragma unroll
  for (int i = 0; i < Prep<NT, LMAX, NH>::QC; ++i) {
    const int ci = i * NT + tid, j = ci / (NH * 64), w = ci % (NH * 64);
    if (j < L)
      P.qv[i] = __ldcg(reinterpret_cast<const uint4*>(
          p.qkv + static_cast<size_t>(b * L + j) * p.qkv_stride + hp * NH * 8 * 64 + w * 8));
  }
  if (load_kv) {
#pragma unroll
    for (int i = 0; i < Prep<NT, LMAX, NH>::KC; ++i) {
      const int ci = i * NT + tid;
      if (ci < NH * 16 * L) {
        const int j = ci / (NH * 16), rem = ci % (NH * 16), isv = rem / (NH * 8), kv = (rem >> 3) % NH, pp = rem & 7;
        P.kv[i] = __ldcg(reinterpret_cast<const uint4*>(
            p.qkv + static_cast<size_t>(b * L + j) * p.qkv_stride + (p.Hq + isv * p.Hkv + NH * hp + kv) * 64 + pp * 8));
        if (CROW) P.crow[i] = __ldg(p.cache_loc + b * L + j);
      }
    }
  }
}

__device__ __forceinline__ void unpack8(const uint4& v, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    x[2 * k] = __low2float(h[k]);
    x[2 * k + 1] = __high2float(h[k]);
  }
}
__device__ __forceinline__ void rms_rope8(float (&x)[8], bool rope, const float2* cs) {
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(FULL, ss, 1);
  ss += __shfl_xor_sync(FULL, ss, 2);
  ss += __shfl_xor_sync(FULL, ss, 4);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] *= r;
  if (rope) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 c = cs[k];
      const float e = x[2 * k], o = x[2 * k + 1];
      x[2 * k] = e * c.x - o * c.y;
      x[2 * k + 1] = e * c.y + o * c.x;
    }
  }
}

template <int NT>
__device__ __forceinline__ void rope_table(const Params& p, int seq, float2* sCS, float invf) {
  if (p.rope) {
    for (int i = threadIdx.x; i < 32 * p.L; i += NT) {
      const float ang = static_cast<float>(seq + (i >> 5)) * invf;
      float sn, cs;
      sincosf(ang, &sn, &cs);
      sCS[i] = make_float2(cs, sn);
    }
  }
}
__device__ __forceinline__ float bf16f(float x) { return x; }  // fp32-1730: FP32 intermediate
__device__ __forceinline__ float bf16q(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // q/k round to BF16 before FP8 (cache output)


template <int NT, int LMAX, int RQ, bool QF16, int NH = 2, bool QSW = false>
__device__ __forceinline__ void prep_compute(const Params& p, const Range& R, int b, int hp, Prep<NT, LMAX, NH>& P,
                                             uint8_t* sQ, uint8_t* sNew, const float2* sCS, float kscale,
                                             float vscale) {
  const int tid = threadIdx.x, L = p.L;
  const bool rope = p.rope != 0;
#pragma unroll
  for (int i = 0; i < Prep<NT, LMAX, NH>::QC; ++i) {
    const int ci = i * NT + tid, j = ci / (NH * 64), w = ci % (NH * 64), hh = w >> 3, pp = w & 7;
    const int row = (hh >> 3) * RQ + j * 8 + (hh & 7);
    if (QF16) {
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (j < L) {
        float x[8];
        unpack8(P.qv[i], x);
        rms_rope8(x, rope, sCS + j * 32 + pp * 4);
        packed = make_uint4(pack_f16(bf16f(x[0]), bf16f(x[1])), pack_f16(bf16f(x[2]), bf16f(x[3])), pack_f16(bf16f(x[4]), bf16f(x[5])), pack_f16(bf16f(x[6]), bf16f(x[7])));  // bf16f: SGLang keeps q in BF16
      }
      *reinterpret_cast<uint4*>(sQ + row * 128 + pp * 16) = packed;
    } else {
      uint2 packed = make_uint2(0u, 0u);
      if (j < L) {
        float x[8];
        unpack8(P.qv[i], x);
        rms_rope8(x, rope, sCS + j * 32 + pp * 4);
        packed.x = pack_fp8x4(x[0], x[1], x[2], x[3]);
        packed.y = pack_fp8x4(x[4], x[5], x[6], x[7]);
      }
      const int col = QSW ? ((pp * 8) ^ (((row >> 1) & 3) * 16)) : pp * 8;
      *reinterpret_cast<uint2*>(sQ + row * 64 + col) = packed;
    }
  }
  if (R.r1 > R.seq) {
#pragma unroll
    for (int i = 0; i < Prep<NT, LMAX, NH>::KC; ++i) {
      const int ci = i * NT + tid;
      if (ci < NH * 16 * L) {
        const int j = ci / (NH * 16), rem = ci % (NH * 16), isv = rem / (NH * 8), kv = (rem >> 3) % NH, pp = rem & 7;
        float x[8];
        unpack8(P.kv[i], x);
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = x[k];
        rms_rope8(y, rope, sCS + j * 32 + pp * 4);
        const float rsc = __frcp_rn(isv ? vscale : kscale);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = (isv ? x[k] : y[k]) * rsc;
        uint2 packed;
        packed.x = pack_fp8x4(bf16q(x[0]), bf16q(x[1]), bf16q(x[2]), bf16q(x[3]));  // bf16f: SGLang rounds q/k to BF16 before FP8
        packed.y = pack_fp8x4(bf16q(x[4]), bf16q(x[5]), bf16q(x[6]), bf16q(x[7]));  // bf16f
        *reinterpret_cast<uint2*>(sNew + j * NH * 128 + isv * NH * 64 + kv * 64 + pp * 8) = packed;
        const int pos = R.seq + j;
        if (pos >= R.r0 && pos < R.r1) {
          const long long row = P.crow[i];
          uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (row * p.Hkv + NH * hp + kv) * 64 + pp * 8;
          *reinterpret_cast<uint2*>(dst) = packed;
        }
      }
    }
  }
}

template <int NT, int STAGES, int NH = 2>
__device__ __forceinline__ void fixup_new(const Params& p, const Range& R, uint8_t* sKV, const uint8_t* sNew) {
  for (int i = threadIdx.x; i < p.L * NH * 8; i += NT) {
    const int j = i / (NH * 8), isv = (i / (NH * 4)) & 1, c = i % (NH * 4);
    const int pos = R.seq + j;
    if (pos >= R.r0 && pos < R.r1) {
      const int st = (pos - R.r0) / TS;
      if (st < STAGES - 1) {
        const int tl = (pos - R.r0) % TS;
        uint8_t* dst = sKV + st * TS * NH * 128 + isv * TS * NH * 64 + tl * NH * 64 + ((c ^ ((tl * NH / 2) & (4 * NH - 1))) << 4);
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(sNew + j * NH * 128 + isv * NH * 64 + c * 16);
      }
    }
  }
}

__device__ __forceinline__ bool key_ok(int pos, int r1, int seq, int j, int window) {
  return pos < r1 && pos <= seq + j && (window == 0 || pos > seq + j - window);
}

__device__ __forceinline__ uint2 load_gate4(const Params& p, int b, int j, int h, int d0) {
  const size_t tok = static_cast<size_t>(b) * p.L + j;
  return __ldcg(reinterpret_cast<const uint2*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64 + d0));
}

__device__ __forceinline__ float sigmoidf(float g) {
  if (g < -2.f) return __fdividef(1.f, 1.f + __expf(-g));
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return 0.5f + 0.5f * t;
}
__device__ __forceinline__ float2 sigmoid2(__nv_bfloat162 g) {
  return make_float2(sigmoidf(__low2float(g)), sigmoidf(__high2float(g)));
}
__device__ __forceinline__ void pin(float2& v) { asm volatile("" : "+f"(v.x), "+f"(v.y)); }
__device__ __forceinline__ void pin(int& v) { asm volatile("" : "+r"(v)); }


__device__ __forceinline__ void finish16(const Params& p, const float (&x)[4], uint2 graw, int b, int j, int h,
                                         int d0, bool store) {
  const float bx[4] = {bf16f(x[0]), bf16f(x[1]), bf16f(x[2]), bf16f(x[3])};
  float ss = bx[0] * bx[0] + bx[1] * bx[1] + bx[2] * bx[2] + bx[3] * bx[3];
#pragma unroll
  for (int s2 = 1; s2 < 16; s2 <<= 1) ss += __shfl_xor_sync(FULL, ss, s2);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  if (store) {
    const size_t tok = static_cast<size_t>(b) * p.L + j;
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 s0 = sigmoid2(g2[0]), s1 = sigmoid2(g2[1]);
    __nv_bfloat162 r0, r1;
    r0.x = __float2bfloat16(bx[0] * rr * s0.x);
    r0.y = __float2bfloat16(bx[1] * rr * s0.y);
    r1.x = __float2bfloat16(bx[2] * rr * s1.x);
    r1.y = __float2bfloat16(bx[3] * rr * s1.y);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&r0);
    o.y = *reinterpret_cast<uint32_t*>(&r1);
    *reinterpret_cast<uint2*>(p.out + (tok * p.Hq + h) * 64 + d0) = o;
  }
}

constexpr int CLMAX = 16;
struct MergeRow {
  bool valid;
  int kv, j, g;
};
__device__ __forceinline__ MergeRow merge_row(const Params& p, int rank, int k) {
  MergeRow m;
  const int ri = rank + p.nsplit * k;
  m.valid = ri < 16 * p.L;
  const int r = m.valid ? ri : 0;
  m.kv = r / (8 * p.L);
  const int rem = r - m.kv * 8 * p.L;
  m.j = rem >> 3;
  m.g = rem & 7;
  return m;
}
template <int NT>
__device__ __forceinline__ uint2 cluster_gate0(const Params& p, int b, int hp, int rank) {
  const MergeRow m = merge_row(p, rank, static_cast<int>(threadIdx.x) >> 4);
  return m.valid ? load_gate4(p, b, m.j, (2 * hp + m.kv) * 8 + m.g, (threadIdx.x & 15) * 4) : make_uint2(0u, 0u);
}
template <int NT>
__device__ __forceinline__ void cluster_merge(const Params& p, int b, int hp, const float* sPo, const float* sPml,
                                              float vscale, uint2 gate0) {
  constexpr int RPP = NT / 16;  // rows per pass: 16 lanes per row, 4 dims each
  cg::cluster_group cl = cg::this_cluster();
  cl.sync();
  const int ns = p.nsplit, L = p.L, rank = static_cast<int>(cl.block_rank());
  const int tid = threadIdx.x, d0 = (tid & 15) * 4;
  const int count = (16 * L - rank + ns - 1) / ns;
  for (int k0 = 0; k0 < count; k0 += RPP) {
    const MergeRow mr = merge_row(p, rank, k0 + (tid >> 4));  // valid exactly when k < count
    const bool valid = mr.valid;
    const int kv = mr.kv, j = mr.j, g = mr.g;
    const int srow = kv * 64 + j * 8 + g;
    const uint2 graw = k0 == 0 ? gate0 : (valid ? load_gate4(p, b, j, (2 * hp + kv) * 8 + g, d0) : make_uint2(0u, 0u));
    float mv[CLMAX], lv[CLMAX];
    float4 ov[CLMAX];
#pragma unroll
    for (int s = 0; s < CLMAX; ++s) {
      mv[s] = -INFINITY;
      lv[s] = 0.f;
      ov[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (s < ns && valid) {
        const float* rml = cl.map_shared_rank(sPml, s);
        const float* ro = cl.map_shared_rank(sPo, s);
        const float2 ml = *reinterpret_cast<const float2*>(rml + 2 * srow);
        mv[s] = ml.x;
        lv[s] = ml.y;
        ov[s] = *reinterpret_cast<const float4*>(ro + srow * 64 + d0);
      }
    }
    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < CLMAX; ++s) M = fmaxf(M, mv[s]);
    float ll = 0.f;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < CLMAX; ++s) {
      const float w = (mv[s] == -INFINITY) ? 0.f : ex2(mv[s] - M);
      ll += w * lv[s];
      x[0] += w * ov[s].x;
      x[1] += w * ov[s].y;
      x[2] += w * ov[s].z;
      x[3] += w * ov[s].w;
    }
    const float inv = valid ? vscale / ll : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= inv;
    finish16(p, x, graw, b, j, (2 * hp + kv) * 8 + g, d0, valid);
  }
  cl.sync();
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

__device__ __forceinline__ void finish32(const Params& p, float x0, float x1, float2 sg, size_t tok, int h) {
  float ss = bf16f(x0) * bf16f(x0) + bf16f(x1) * bf16f(x1);  // bf16f: sum of squares over BF16 values
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r2;
  r2.x = __float2bfloat16(bf16f(x0) * rr * sg.x);  // bf16f: SGLang norms the BF16 attention output
  r2.y = __float2bfloat16(bf16f(x1) * rr * sg.y);  // bf16f
  reinterpret_cast<__nv_bfloat162*>(p.out + (tok * p.Hq + h) * 64)[threadIdx.x & 31] = r2;
}

constexpr int RECV_ROW = 68;
constexpr int RECV_BYTES = 32 * RECV_ROW * 4;  // entries (16 / nsplit rounded up) * nsplit <= 31
template <int RG = 16>
__device__ __forceinline__ int recv_rows(const Params& p, int rank) { return (RG - rank + p.nsplit - 1) / p.nsplit; }
__device__ __forceinline__ __nv_bfloat162 recv_gate(const Params& p, int b, int hp, int rank) {
  const int ri = rank + p.nsplit * static_cast<int>(threadIdx.x >> 5);
  if (ri >= 16) return __floats2bfloat162_rn(0.f, 0.f);
  return __ldcg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + static_cast<size_t>(b) * p.qkv_stride +
                                                        (p.Hq + 2 * p.Hkv + 16 * hp + ri) * 64) + (threadIdx.x & 31));
}
template <int RG = 16>
__device__ __forceinline__ void recv_merge(const Params& p, int b, int grp, int rank, const float* sRecv, float vscale,
                                           float2 sg) {
  const int ns = p.nsplit, lane = threadIdx.x & 31, k = threadIdx.x >> 5;
  const float* e = sRecv + k * ns * RECV_ROW;
  float2 ml[CLMAX], ov[CLMAX];
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) {
    ml[s] = make_float2(-INFINITY, 0.f);
    ov[s] = make_float2(0.f, 0.f);
    if (s < ns) {
      ml[s] = *reinterpret_cast<const float2*>(e + s * RECV_ROW + 64);
      ov[s] = *reinterpret_cast<const float2*>(e + s * RECV_ROW + 2 * lane);
    }
  }
  float M = -INFINITY;
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) M = fmaxf(M, ml[s].x);
  float la[4] = {0.f, 0.f, 0.f, 0.f}, xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) {
    const float w = (ml[s].x == -INFINITY) ? 0.f : ex2(ml[s].x - M);
    la[s & 3] += w * ml[s].y;
    xa0[s & 3] += w * ov[s].x;
    xa1[s & 3] += w * ov[s].y;
  }
  const float inv = __fdividef(vscale, (la[0] + la[1]) + (la[2] + la[3]));
  const float x0 = ((xa0[0] + xa0[1]) + (xa0[2] + xa0[3])) * inv;
  const float x1 = ((xa1[0] + xa1[1]) + (xa1[2] + xa1[3])) * inv;
  finish32(p, x0, x1, sg, b, RG * grp + rank + ns * k);
}
__device__ __forceinline__ bool arrive_last(int* ctr, int nact) {
  __syncthreads();
  int last = 0;
  if (threadIdx.x == 0) {
    int old;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
    last = old == nact - 1;
    if (last) *ctr = 0;
  }
  return __syncthreads_or(last) != 0;
}

__device__ __forceinline__ void merge_pair(const Params& p, int b, int hp, int nact) {
  constexpr int PP = 2, CH = 16;
  const int tid = threadIdx.x, d0 = (tid & 15) * 4, ns = p.nsplit;
  const float vscale = __ldg(p.v_scale);
  const float2* pml = reinterpret_cast<const float2*>(p.part_ml);
  const size_t tok = static_cast<size_t>(b);
  size_t base[PP];
  int hh[PP];
  uint2 graw[PP];
  float m[PP], l[PP], x[PP][4];
#pragma unroll
  for (int i = 0; i < PP; ++i) {
    hh[i] = 16 * hp + 8 * i + (tid >> 4);
    base[i] = (tok * p.Hq + hh[i]) * ns;
    graw[i] = __ldcg(reinterpret_cast<const uint2*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv + hh[i]) * 64 + d0));
    m[i] = -INFINITY;
    l[i] = 0.f;
    x[i][0] = x[i][1] = x[i][2] = x[i][3] = 0.f;
  }
  for (int s0 = 0; s0 < nact; s0 += CH) {
    float2 mlv[PP][CH];
    float4 ov[PP][CH];
#pragma unroll
    for (int i = 0; i < PP; ++i)
#pragma unroll
      for (int k = 0; k < CH; ++k) {
        const int s = s0 + k;
        if (s < nact) {
          mlv[i][k] = pml[base[i] + s];
          ov[i][k] = *reinterpret_cast<const float4*>(p.part_o + (base[i] + s) * 64 + d0);
        } else {
          mlv[i][k] = make_float2(-INFINITY, 0.f);
          ov[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
#pragma unroll
    for (int i = 0; i < PP; ++i) {
      float cm = m[i];
#pragma unroll
      for (int k = 0; k < CH; ++k) cm = fmaxf(cm, mlv[i][k].x);
      const float sc = (m[i] == -INFINITY) ? 0.f : ex2(m[i] - cm);
      l[i] *= sc;
      x[i][0] *= sc;
      x[i][1] *= sc;
      x[i][2] *= sc;
      x[i][3] *= sc;
#pragma unroll
      for (int k = 0; k < CH; ++k) {
        const float w = (mlv[i][k].x == -INFINITY) ? 0.f : ex2(mlv[i][k].x - cm);
        l[i] += w * mlv[i][k].y;
        x[i][0] += w * ov[i][k].x;
        x[i][1] += w * ov[i][k].y;
        x[i][2] += w * ov[i][k].z;
        x[i][3] += w * ov[i][k].w;
      }
      m[i] = cm;
    }
  }
#pragma unroll
  for (int i = 0; i < PP; ++i) {
    const float inv = __fdividef(vscale, l[i]);  // every row attends at least one key, so l[i] >= 1
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) y[e] = x[i][e] * inv;
    finish16(p, y, graw[i], b, 0, hh[i], d0, true);
  }
}

constexpr int SW_ENTRY_BYTES = 64 * 4 + 8;  // one RECV_ROW entry: 64 FP32 outputs, (max, sum)
__device__ __forceinline__ uint32_t mapa_rank(uint32_t addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t addr, float2 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(addr), "f"(v.x), "f"(v.y), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init_expect(uint64_t* bar, uint32_t bytes) {
  const uint32_t a = smem_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(a) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_wait_phase0(uint64_t* bar) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
      "@!P1 bra LAB_WAIT;\n}\n" ::"r"(smem_u32(bar))
      : "memory");
}

constexpr int FCL_NCL = 32;  // cluster partials per row, at most
constexpr int FCLW = 16;
__device__ __forceinline__ __nv_bfloat162 fcl_gate(const Params& p, int b, int hp, int split) {
  if (threadIdx.x >= 32) return __floats2bfloat162_rn(0.f, 0.f);
  const int h = 16 * hp + split % FCLW;
  return __ldcg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + static_cast<size_t>(b) * p.qkv_stride +
                                                        (p.Hq + 2 * p.Hkv + h) * 64) + threadIdx.x);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}

__device__ __forceinline__ void fcl_merge(const Params& p, int b, int hp, int split, const float* sRecv,
                                          float vscale, float2 sg) {
  const int lane = threadIdx.x & 31, rank = split % FCLW, ncl = p.nsplit / FCLW;
  const float2 ms = lane < FCLW ? *reinterpret_cast<const float2*>(sRecv + lane * RECV_ROW + 64)
                                : make_float2(-INFINITY, 0.f);
  float2 ov[FCLW];
#pragma unroll
  for (int s = 0; s < FCLW; ++s) ov[s] = *reinterpret_cast<const float2*>(sRecv + s * RECV_ROW + 2 * lane);
  const float M = warp_max(ms.x);
  const float ws = (ms.x == -INFINITY) ? 0.f : ex2(ms.x - M);
  const float l = warp_sum(ws * ms.y);
  float xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < FCLW; ++s) {
    const float w = __shfl_sync(FULL, ws, s);
    xa0[s & 3] += w * ov[s].x;
    xa1[s & 3] += w * ov[s].y;
  }
  const float x0 = (xa0[0] + xa0[1]) + (xa0[2] + xa0[3]), x1 = (xa1[0] + xa1[1]) + (xa1[2] + xa1[3]);
  const size_t row = static_cast<size_t>(b) * p.Hq + 16 * hp + rank;
  const size_t slot = row * ncl + split / FCLW;
  reinterpret_cast<float2*>(p.part_o + slot * 64)[lane] = make_float2(x0, x1);
  if (lane == 0) reinterpret_cast<float2*>(p.part_ml)[slot] = make_float2(M, l);
  __syncwarp();
  int last = 0;
  if (lane == 0) {
    int old;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.counters + row) : "memory");
    last = old == ncl - 1;
    if (last) p.counters[row] = 0;
  }
  if (!__shfl_sync(FULL, last, 0)) return;
  __syncwarp();
  const float2* pm = reinterpret_cast<const float2*>(p.part_ml) + row * ncl;
  const float2* po = reinterpret_cast<const float2*>(p.part_o + row * ncl * 64) + lane;
  const float2 mc = lane < ncl ? pm[lane] : make_float2(-INFINITY, 0.f);
  float2 ovv[FCL_NCL];
#pragma unroll
  for (int c = 0; c < FCL_NCL; ++c) ovv[c] = c < ncl ? po[c * 32] : make_float2(0.f, 0.f);
  const float m = warp_max(mc.x);
  const float wc = (mc.x == -INFINITY) ? 0.f : ex2(mc.x - m);
  const float lt = warp_sum(wc * mc.y);
  float ya0[4] = {0.f, 0.f, 0.f, 0.f}, ya1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < FCL_NCL; ++c) {
    const float w = __shfl_sync(FULL, wc, c);
    ya0[c & 3] += w * ovv[c].x;
    ya1[c & 3] += w * ovv[c].y;
  }
  const float inv = __fdividef(vscale, lt);  // the row's maximal entry contributes at least 1
  const float y0 = ((ya0[0] + ya0[1]) + (ya0[2] + ya0[3])) * inv;
  const float y1 = ((ya1[0] + ya1[1]) + (ya1[2] + ya1[3])) * inv;
  float ss = bf16f(y0) * bf16f(y0) + bf16f(y1) * bf16f(y1);  // bf16f: sum of squares over BF16 values
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r2;
  r2.x = __float2bfloat16(bf16f(y0) * rr * sg.x);  // bf16f: SGLang norms the BF16 attention output
  r2.y = __float2bfloat16(bf16f(y1) * rr * sg.y);  // bf16f
  reinterpret_cast<__nv_bfloat162*>(p.out + row * 64)[lane] = r2;
}

constexpr int FCL_RECV = FCLW;  // entries per rank: one row from each of the FCLW senders
template <int STAGES, bool ONE = false, bool FCL = false, bool TP8 = false, bool BAL = false, bool PF = false>
__global__ void __launch_bounds__(128) attn_decode(const Params input) {
  Params p = input;
  if constexpr (TP8) {
    p.L = 1;
    p.Hq = 16;
    p.Hkv = 2;
    p.page_shift = 0;
    p.window = 0;
    p.rope = 0;
    p.qkv_stride = 2304;
  }
  constexpr int NT = 128, RQ = 8, RW = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sKV = smem;
  uint8_t* sQ = smem + STAGES * STAGE_BYTES;   // 2 x 8 x 64 FP16
  uint8_t* sNew = sQ + 2 * RQ * 128;           // 256
  float2* sCS = reinterpret_cast<float2*>(sNew + 256);
  float* sRecv = reinterpret_cast<float*>(sCS + 32);                     // FCL only
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sRecv + FCL_RECV * RECV_ROW);  // FCL only
  if (FCL) {
    if (threadIdx.x == 0) mbar_init_expect(sBar, FCL_RECV * SW_ENTRY_BYTES);
    cluster_arrive_relaxed();
  }

  static_assert(!BAL || (ONE && TP8 && !FCL), "the balanced split merges in its own TP8 launch");
  BalCta bc;
  if constexpr (BAL) {
    bc = bal_cta(p, blockIdx.x);
  } else {
    bc.split = blockIdx.x;
    bc.hp = blockIdx.y;
    bc.b = blockIdx.z;
    bc.cnt = 0;
  }
  const int split = bc.split, hp = bc.hp, b = bc.b;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const Range R = BAL ? bc.R : split_range(p, b, split);
  if (!FCL && ((BAL && b < 0) || R.r0 >= R.r1)) {
    pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
    return;      // a cluster's empty split still pushes an empty partial
  }
  const int seq = R.seq, r1 = R.r1, n_st = R.n_st, L = 1;

  Gather<NT, FCL && PF> G = make_gather<NT, FCL && PF>(p, R, b, hp, warp, lane);  // .ca index loads on the d1f PF instance only
  G.init();
  auto issue_pre = [&]() {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < n_st) G.issue(st, sKV + st * STAGE_BYTES, sNew, false);
      cp_commit();
    }
  };
  if constexpr (!PF) issue_pre();
  pdl_wait();
  pdl_trigger();
  Prep<NT, 1> P;
  prep_load<NT, 1>(p, true, b, hp, P);
  const __nv_bfloat162 fgate = FCL ? fcl_gate(p, b, hp, split) : __floats2bfloat162_rn(0.f, 0.f);
  if constexpr (PF) issue_pre();
  if (p.rope) {
    rope_table<NT>(p, seq, sCS, invf);
    __syncthreads();
  }
  prep_compute<NT, 1, RQ, true>(p, R, b, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  fixup_new<NT, STAGES>(p, R, sKV, sNew);

  const int kh = warp & 1;
  uint32_t qa[4][4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint8_t* q0 = sQ + (kh * RQ + g) * 128 + (16 * m + 4 * t) * 2;
    qa[m][0] = *reinterpret_cast<const uint32_t*>(q0);
    qa[m][2] = *reinterpret_cast<const uint32_t*>(q0 + 4);
    qa[m][1] = 0u;
    qa[m][3] = 0u;
  }
  float2 fsg = make_float2(0.f, 0.f);
  if constexpr (FCL) {
    fsg = sigmoid2(fgate);
    pin(fsg);
  }

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  float m_run = -INFINITY, l_run = 0.f;
  float o[4][4];
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dm][e] = 0.f;

  const int tb = 32 * (warp >> 1);
  for (int st = 0; st < n_st; ++st) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (st + STAGES - 1 < n_st) G.issue(st + STAGES - 1, sKV + ((st + STAGES - 1) % STAGES) * STAGE_BYTES, sNew, true);
    cp_commit();

    const uint8_t* sK = sKV + (st % STAGES) * STAGE_BYTES;
    const uint8_t* sV = sK + TS * 128;
    const int base = R.r0 + st * TS;
    const bool full = (base + TS <= r1) && (base + TS - 1 <= seq) && (p.window == 0 || base >= seq + L - p.window);
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint32_t kb[4];
      const int tok = tb + 8 * nt + (lane & 7);
      const int ch = (kh * 4 + (lane >> 3)) ^ (tok & 7);
      ldsm_x4(kb, sK + tok * 128 + ch * 16);
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_f16(s[nt], qa[m], e4m3x2_f16x2(kb[m]), e4m3x2_f16x2(kb[m] >> 16));
    }
    if (!full) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (!key_ok(base + tb + 8 * nt + 2 * t + e, r1, seq, 0, p.window)) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
    const float mnew = fmaxf(m_run, mx * cl2);
    const float mref = (mnew == -INFINITY) ? 0.f : mnew;
    const float corr = ex2(m_run - mref);
    m_run = mnew;
    float ls = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, -mref));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, -mref));
      ls += s[nt][0] + s[nt][1];
    }
    l_run = l_run * corr + ls;
    if (__any_sync(FULL, corr != 1.f)) {
      const float c0 = __shfl_sync(FULL, corr, 8 * t);
      const float c1 = __shfl_sync(FULL, corr, 8 * t + 4);
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        o[dm][0] *= c0;
        o[dm][1] *= c1;
        o[dm][2] *= c0;
        o[dm][3] *= c1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t pb0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const uint32_t pb1 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        uint32_t r[4];
        const int tok = tb + 16 * kk + (lane & 7) + ((lane >> 4) << 3);
        const int ch = (kh * 4 + 2 * dh + ((lane >> 3) & 1)) ^ (tok & 7);
        ldsm_x4_t(r, sV + tok * 128 + ch * 16);
        uint32_t aE[4], aO[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t x = __byte_perm(r[i], 0u, 0x3120);
          aE[i] = e4m3x2_f16x2(x);
          aO[i] = e4m3x2_f16x2(x >> 16);
        }
        mma_f16(o[2 * dh], aE, pb0, pb1);
        mma_f16(o[2 * dh + 1], aO, pb0, pb1);
      }
    }
  }

  cp_wait<0>();
  __syncthreads();

  float* sO = reinterpret_cast<float*>(smem);  // [4 warps][8 rows][64]
  float* sM = sO + 4 * RW * 64;
  float* sL = sM + 4 * RW;
  l_run += __shfl_xor_sync(FULL, l_run, 1);
  l_run += __shfl_xor_sync(FULL, l_run, 2);
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = 32 * (dm >> 1) + 2 * g + (dm & 1) + 16 * (e >> 1);
      sO[(warp * RW + 2 * t + (e & 1)) * 64 + d] = o[dm][e];
    }
  if (t == 0) {
    sM[warp * RW + g] = m_run;
    sL[warp * RW + g] = l_run;
  }
  __syncthreads();
  if (FCL) cluster_wait();  // every rank's mbarrier is initialized before the first push

  const int d0 = (tid & 15) * 4;
  const int q = tid >> 4;          // 8 rows per KV head, 2 heads: 16 rows, 8 per pass
  for (int qq = q; qq < 16; qq += NT / 16) {
    const int kv = qq >> 3, r = qq & 7;
    const int w0 = kv, w1 = kv + 2;
    const float m0 = sM[w0 * RW + r], m1 = sM[w1 * RW + r];
    const float M = fmaxf(m0, m1);
    const float a0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M);
    const float a1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
    const float ll = sL[w0 * RW + r] * a0 + sL[w1 * RW + r] * a1;
    const float4 x0 = *reinterpret_cast<const float4*>(sO + (w0 * RW + r) * 64 + d0);
    const float4 x1 = *reinterpret_cast<const float4*>(sO + (w1 * RW + r) * 64 + d0);
    float x[4] = {x0.x * a0 + x1.x * a1, x0.y * a0 + x1.y * a1, x0.z * a0 + x1.z * a1, x0.w * a0 + x1.w * a1};
    const int h = (2 * hp + kv) * 8 + r;
    if (FCL) {
      const uint32_t entry = smem_u32(sRecv + (split % FCLW) * RECV_ROW);
      const uint32_t bar = mapa_rank(smem_u32(sBar), qq);
      st_async4(mapa_rank(entry + d0 * 4, qq), make_float4(x[0], x[1], x[2], x[3]), bar);
      if ((tid & 15) == 0) st_async2(mapa_rank(entry + 64 * 4, qq), make_float2(M, ll), bar);
    } else if (p.nsplit == 1) {
      const float inv = vscale / ll;
#pragma unroll
      for (int i = 0; i < 4; ++i) x[i] *= inv;
      finish16(p, x, load_gate4(p, b, 0, h, d0), b, 0, h, d0, true);
    } else {
      const size_t slot = (static_cast<size_t>(b) * p.Hq + h) * p.nsplit + split;
      *reinterpret_cast<float4*>(p.part_o + slot * 64 + d0) = make_float4(x[0], x[1], x[2], x[3]);
      if ((tid & 15) == 0) {
        p.part_ml[slot * 2] = M;
        p.part_ml[slot * 2 + 1] = ll;
      }
    }
  }
  if (ONE) {
    const int nact = BAL ? bc.cnt : active_splits(p, seq);
    if (arrive_last(p.counters + b * gridDim.y + hp, nact)) merge_pair(p, b, hp, nact);  // BAL: one pair (TP8)
  }
  if (FCL && warp == 0) {
    mbar_wait_phase0(sBar);
    fcl_merge(p, b, hp, split, sRecv, vscale, fsg);
  }
}

constexpr int SW_NT = 256;
constexpr int SW_TS = 128;
constexpr int SW_STAGE = SW_TS * 256;
constexpr int SW_MERGE_BYTES = 8 * 8 * 64 * 4 + 2 * 8 * 8 * 4;  // sO [8 warps][8 rows][64], sM, sL

struct SwGather {
  const int* pt;
  const uint8_t* kc;
  const uint8_t* vc;
  size_t row_bytes, head_off;
  int r0, r1, kv_lim, pshift, pmask, warp, lane;

  __device__ __forceinline__ int load_idx(int st) const {
    const int pos = r0 + st * SW_TS + 16 * warp + lane;
    int v = 0;
    if (lane < 16 && pos < kv_lim) v = __ldg(pt + (pos >> pshift));
    return v;
  }
  __device__ __forceinline__ void issue(int st, int idx, uint8_t* sK, const uint8_t* sNew, bool new_ready) const {
    uint8_t* sV = sK + SW_TS * 128;
    const int base = r0 + st * SW_TS, c = lane & 7;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int tl = 16 * warp + 4 * it + (lane >> 3);
      const int pidx = __shfl_sync(FULL, idx, 4 * it + (lane >> 3));
      const int pos = base + tl;
      const int so = tl * 128 + ((c ^ (tl & 7)) << 4);
      if (pos < kv_lim) {
        const size_t row = (static_cast<size_t>(pidx) << pshift) + (pos & pmask);
        const size_t off = row * row_bytes + head_off + c * 16;
        cp_async16(sK + so, kc + off);
        cp_async16(sV + so, vc + off);
      } else if (pos < r1) {
        if (new_ready) {
          *reinterpret_cast<uint4*>(sK + so) = *reinterpret_cast<const uint4*>(sNew + c * 16);
          *reinterpret_cast<uint4*>(sV + so) = *reinterpret_cast<const uint4*>(sNew + 128 + c * 16);
        }
      } else {
        *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
};

__device__ __forceinline__ SwGather make_sw_gather(const Params& p, const Range& R, int b, int hp, int warp,
                                                   int lane) {
  SwGather G;
  G.pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  G.kc = p.k_cache;
  G.vc = p.v_cache;
  G.row_bytes = static_cast<size_t>(p.Hkv) * 64;
  G.head_off = static_cast<size_t>(hp) * 128;
  G.r0 = R.r0;
  G.r1 = R.r1;
  G.kv_lim = min(R.r1, R.seq);
  G.pshift = p.page_shift;
  G.pmask = (1 << p.page_shift) - 1;
  G.warp = warp;
  G.lane = lane;
  return G;
}

struct SwPrep {
  uint4 x;
  long long crow;
};
__device__ __forceinline__ void sw_prep_load(const Params& p, int b, int hp, SwPrep& P) {
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = p.qkv + static_cast<size_t>(b) * p.qkv_stride;
  if (tid < 128) {
    P.x = __ldcg(reinterpret_cast<const uint4*>(row + hp * 16 * 64 + tid * 8));
  } else if (tid < 160) {
    const int ci = tid - 128, isv = ci >> 4, kv = (ci >> 3) & 1, pp = ci & 7;
    P.x = __ldcg(reinterpret_cast<const uint4*>(row + (p.Hq + isv * p.Hkv + 2 * hp + kv) * 64 + pp * 8));
    P.crow = __ldg(p.cache_loc + b);
  }
}

__device__ __forceinline__ void sw_rope_table(const Params& p, int seq, float2* sCS, float invf) {
  if (p.rope && threadIdx.x < 32) {
    float sn, cs;
    sincosf(static_cast<float>(seq) * invf, &sn, &cs);
    sCS[threadIdx.x] = make_float2(cs, sn);
  }
}

__device__ __forceinline__ void sw_prep_compute(const Params& p, const Range& R, int hp, const SwPrep& P, uint8_t* sQ,
                                                uint8_t* sNew, const float2* sCS, float kscale, float vscale) {
  const int tid = threadIdx.x;
  const bool rope = p.rope != 0;
  if (tid < 128) {
    float x[8];
    unpack8(P.x, x);
    rms_rope8(x, rope, sCS + (tid & 7) * 4);
    *reinterpret_cast<uint4*>(sQ + (tid >> 3) * 128 + (tid & 7) * 16) =
        make_uint4(pack_f16(bf16f(x[0]), bf16f(x[1])), pack_f16(bf16f(x[2]), bf16f(x[3])), pack_f16(bf16f(x[4]), bf16f(x[5])), pack_f16(bf16f(x[6]), bf16f(x[7])));  // bf16f: SGLang keeps q in BF16
  } else if (tid < 160) {
    const int ci = tid - 128, isv = ci >> 4, kv = (ci >> 3) & 1, pp = ci & 7;
    float x[8], y[8];
    unpack8(P.x, x);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = x[k];
    rms_rope8(y, rope, sCS + pp * 4);
    const float rsc = __frcp_rn(isv ? vscale : kscale);  // as prep_compute: exact for power-of-two scales
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = (isv ? x[k] : y[k]) * rsc;
    uint2 packed;
    packed.x = pack_fp8x4(bf16q(x[0]), bf16q(x[1]), bf16q(x[2]), bf16q(x[3]));  // bf16f: SGLang rounds q/k to BF16 before FP8
    packed.y = pack_fp8x4(bf16q(x[4]), bf16q(x[5]), bf16q(x[6]), bf16q(x[7]));  // bf16f
    *reinterpret_cast<uint2*>(sNew + isv * 128 + kv * 64 + pp * 8) = packed;
    if (R.seq >= R.r0 && R.seq < R.r1) {
      uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (P.crow * p.Hkv + 2 * hp + kv) * 64 + pp * 8;
      *reinterpret_cast<uint2*>(dst) = packed;
    }
  }
}

template <int STAGES>
__device__ __forceinline__ void sw_fixup_new(const Range& R, uint8_t* sKV, const uint8_t* sNew) {
  const int tid = threadIdx.x, off = R.seq - R.r0;
  if (tid < 16 && off >= 0 && R.seq < R.r1 && off < STAGES * SW_TS) {
    const int isv = tid >> 3, c = tid & 7, tl = off % SW_TS;
    uint8_t* dst = sKV + (off / SW_TS) * SW_STAGE + isv * SW_TS * 128 + tl * 128 + ((c ^ (tl & 7)) << 4);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(sNew + isv * 128 + c * 16);
  }
}

template <int STAGES>
__device__ __forceinline__ void sw_wait_stage() {
  cp_wait<STAGES - 1>();
  __syncthreads();
}

template <int STAGES, bool CL>
__global__ void __launch_bounds__(SW_NT, 2) attn_decode_sw(const Params p) {
  constexpr int NT = SW_NT, RQ = 8, RW = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sKV = smem;
  float* sO = reinterpret_cast<float*>(smem + STAGES * SW_STAGE);
  float* sM = sO + 8 * RW * 64;
  float* sL = sM + 8 * RW;
  uint8_t* sQ = reinterpret_cast<uint8_t*>(sL + 8 * RW);  // 2 x 8 x 64 FP16
  uint8_t* sNew = sQ + 2 * RQ * 128;                      // 256
  float2* sCS = reinterpret_cast<float2*>(sNew + 256);
  float* sRecv = reinterpret_cast<float*>(sCS + 32);  // CL only: merge inputs pushed by every rank
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sRecv + 32 * RECV_ROW);  // CL only: their arrival
  if (CL) {
    if (threadIdx.x == 0) mbar_init_expect(sBar, recv_rows(p, blockIdx.x) * p.nsplit * SW_ENTRY_BYTES);
    cluster_arrive_relaxed();
  }
  const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int seq_len = __ldg(p.seq_lens + b);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;

  const Range R = split_range_at(p, seq_len, split);
  if (!CL && R.r0 >= R.r1) {
    pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
    return;      // a cluster's empty split still publishes an empty partial
  }
  const int r1 = R.r1, n_st = (R.r1 - R.r0 + SW_TS - 1) / SW_TS;

  const SwGather G = make_sw_gather(p, R, b, hp, warp, lane);
  int idx[STAGES];
#pragma unroll
  for (int st = 0; st < STAGES; ++st) idx[st] = G.load_idx(st);
#pragma unroll
  for (int st = 0; st < STAGES; ++st) {
    if (st < n_st) G.issue(st, idx[st], sKV + st * SW_STAGE, sNew, false);
    cp_commit();
  }
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_decode)
  SwPrep P;
  sw_prep_load(p, b, hp, P);
  const __nv_bfloat162 gate0 = CL ? recv_gate(p, b, hp, split) : __floats2bfloat162_rn(0.f, 0.f);
  if (p.rope) {
    sw_rope_table(p, R.seq, sCS, invf);
    __syncthreads();
  }
  sw_prep_compute(p, R, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  sw_fixup_new<STAGES>(R, sKV, sNew);

  const int kh = warp & 1;
  uint32_t qa[4][4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint8_t* q0 = sQ + (kh * RQ + g) * 128 + (16 * m + 4 * t) * 2;
    qa[m][0] = *reinterpret_cast<const uint32_t*>(q0);
    qa[m][2] = *reinterpret_cast<const uint32_t*>(q0 + 4);
    qa[m][1] = 0u;
    qa[m][3] = 0u;
  }
  int owner = 0, rslot = 0, nrecv = 0;
  float2 sg = make_float2(0.f, 0.f);
  if constexpr (CL) {
    owner = (tid >> 4) % p.nsplit;
    rslot = (tid >> 4) / p.nsplit;
    nrecv = recv_rows(p, split);
    sg = sigmoid2(gate0);
    pin(owner);
    pin(rslot);
    pin(nrecv);
    pin(sg);
  }

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  float m_run = -INFINITY, l_run = 0.f;
  float o[4][4];
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dm][e] = 0.f;

  const int tb = 32 * (warp >> 1);
  for (int st = 0; st < n_st; ++st) {
    const bool refill = st + STAGES < n_st;
    const int nidx = refill ? G.load_idx(st + STAGES) : 0;
    sw_wait_stage<STAGES>();
    const uint8_t* sK = sKV + (st % STAGES) * SW_STAGE;
    const uint8_t* sV = sK + SW_TS * 128;
    const int base = R.r0 + st * SW_TS + tb;
    const bool full = base + 32 <= r1;
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint32_t kb[4];
      const int tok = tb + 8 * nt + (lane & 7);
      const int ch = (kh * 4 + (lane >> 3)) ^ (tok & 7);
      ldsm_x4(kb, sK + tok * 128 + ch * 16);
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_f16(s[nt], qa[m], e4m3x2_f16x2(kb[m]), e4m3x2_f16x2(kb[m] >> 16));
    }
    if (!full) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (!key_ok(base + 8 * nt + 2 * t + e, r1, R.seq, 0, p.window)) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
    const float mnew = fmaxf(m_run, mx * cl2);
    const float mref = (mnew == -INFINITY) ? 0.f : mnew;
    const float corr = ex2(m_run - mref);
    m_run = mnew;
    float ls = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, -mref));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, -mref));
      ls += s[nt][0] + s[nt][1];
    }
    l_run = l_run * corr + ls;
    if (st > 0 && __any_sync(FULL, corr != 1.f)) {
      const float c0 = __shfl_sync(FULL, corr, 8 * t);
      const float c1 = __shfl_sync(FULL, corr, 8 * t + 4);
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        o[dm][0] *= c0;
        o[dm][1] *= c1;
        o[dm][2] *= c0;
        o[dm][3] *= c1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t pb0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const uint32_t pb1 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        uint32_t r[4];
        const int tok = tb + 16 * kk + (lane & 7) + ((lane >> 4) << 3);
        const int ch = (kh * 4 + 2 * dh + ((lane >> 3) & 1)) ^ (tok & 7);
        ldsm_x4_t(r, sV + tok * 128 + ch * 16);
        uint32_t aE[4], aO[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t x = __byte_perm(r[i], 0u, 0x3120);
          aE[i] = e4m3x2_f16x2(x);
          aO[i] = e4m3x2_f16x2(x >> 16);
        }
        mma_f16(o[2 * dh], aE, pb0, pb1);
        mma_f16(o[2 * dh + 1], aO, pb0, pb1);
      }
    }
    if (refill) {
      __syncthreads();  // every warp is done with this buffer
      G.issue(st + STAGES, nidx, sKV + (st % STAGES) * SW_STAGE, sNew, true);
    }
    cp_commit();
  }

  l_run += __shfl_xor_sync(FULL, l_run, 1);
  l_run += __shfl_xor_sync(FULL, l_run, 2);
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = 32 * (dm >> 1) + 2 * g + (dm & 1) + 16 * (e >> 1);
      sO[(warp * RW + 2 * t + (e & 1)) * 64 + d] = o[dm][e];
    }
  if (t == 0) {
    sM[warp * RW + g] = m_run;
    sL[warp * RW + g] = l_run;
  }
  __syncthreads();

  const int d0 = (tid & 15) * 4, qq = tid >> 4, kv = qq >> 3, r = qq & 7;
  float mq[4], M = -INFINITY;
#pragma unroll
  for (int q4 = 0; q4 < 4; ++q4) {
    mq[q4] = sM[(kv + 2 * q4) * RW + r];
    M = fmaxf(M, mq[q4]);
  }
  float ll = 0.f, x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int q4 = 0; q4 < 4; ++q4) {
    const int w = kv + 2 * q4;
    const float a = (mq[q4] == -INFINITY) ? 0.f : ex2(mq[q4] - M);
    const float4 xo = *reinterpret_cast<const float4*>(sO + (w * RW + r) * 64 + d0);
    ll += sL[w * RW + r] * a;
    x[0] += xo.x * a;
    x[1] += xo.y * a;
    x[2] += xo.z * a;
    x[3] += xo.w * a;
  }
  const int h = (2 * hp + kv) * 8 + r;
  if (CL) {
    cluster_wait();
    const uint32_t entry = smem_u32(sRecv + (rslot * p.nsplit + split) * RECV_ROW);
    const uint32_t bar = mapa_rank(smem_u32(sBar), owner);
    st_async4(mapa_rank(entry + d0 * 4, owner), make_float4(x[0], x[1], x[2], x[3]), bar);
    if ((tid & 15) == 0) st_async2(mapa_rank(entry + 64 * 4, owner), make_float2(M, ll), bar);
  } else if (p.nsplit == 1) {
    const float inv = vscale / ll;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= inv;
    finish16(p, x, load_gate4(p, b, 0, h, d0), b, 0, h, d0, true);
  } else {
    const size_t slot = (static_cast<size_t>(b) * p.Hq + h) * p.nsplit + split;
    *reinterpret_cast<float4*>(p.part_o + slot * 64 + d0) = make_float4(x[0], x[1], x[2], x[3]);
    if ((tid & 15) == 0) {
      p.part_ml[slot * 2] = M;
      p.part_ml[slot * 2 + 1] = ll;
    }
  }
  if (CL && warp < nrecv) {
    mbar_wait_phase0(sBar);
    recv_merge(p, b, hp, split, sRecv, vscale, sg);
  }
}

constexpr int QA_N = 2304;                // qkv_gate rows: q, k, v, output gate
constexpr int QA_K = 8192;
constexpr int QA_CTAS = QA_N / 8;         // projection CTAs, 8 rows each
constexpr int QA_PAIRS = QA_K / (8 * 128);  // 128-k step pairs per warp
constexpr int QA_DX = 2;                  // 64-k x steps in flight
constexpr int QA_GATE_RB = (16 + 2 * 2) * 64 / 8;  // first gate row block: q 1024 + k 128 + v 128 rows
// Gate-row projection CTAs (rb >= QA_GATE_RB) wait QA_GATE_DELAY_NS of wall time before loading weights, so the
// q/k/v rows that attention waits on get DRAM first; the output gate is consumed only at the final merge (recv_merge's
// sigmoid gate). Removing the wait measured +0.56 us at d1s (q636937486); a 2/3/4 us sweep is flat near 2.9 us.
// The wait sits inside the timed call and shortens the call; %globaltimer only paces it and gates no result.
#define QA_GATE_DELAY_NS 3000ull
constexpr int QA_LL_WORDS = QA_N / 2;     // the projection's output, BF16 pairs
constexpr int QA_PART_WORDS = 16 * CLMAX * RECV_ROW / 2;  // then the split partials [head][split][RECV_ROW] FP32
constexpr int QA_SMEM = SW_STAGE + SW_MERGE_BYTES + 8 * 128 + 128 + 32 * 8;

struct QAParams {
  Params p;
  const __nv_bfloat16* x;  // attention input [1, QA_K]
  const uint4* wb;         // qkv_gate's 12-bit planes (tiny_l12): low bytes, code words, escapes
  const uint4* wn;
  const uint2* esc;
  int cap;
  uint32_t base4;
  uint64_t* ll;            // flagged words
  const int* epoch;        // mega_t1's call count
};

__device__ __forceinline__ void ll_put(uint64_t* p, uint32_t d, uint32_t epoch) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(p), "l"((static_cast<uint64_t>(epoch) << 32) | d)
               : "memory");
}
__device__ __forceinline__ bool ll_get1(const uint64_t* p, uint32_t epoch, uint32_t& d) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  d = static_cast<uint32_t>(v);
  return static_cast<uint32_t>(v >> 32) == epoch;
}
__device__ __forceinline__ bool ll_get2(const uint64_t* p, uint32_t epoch, uint32_t& d0, uint32_t& d1) {
  uint64_t v0, v1;
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];\n" : "=l"(v0), "=l"(v1) : "l"(p) : "memory");
  d0 = static_cast<uint32_t>(v0);
  d1 = static_cast<uint32_t>(v1);
  return (static_cast<uint32_t>(v0 >> 32) == epoch) & (static_cast<uint32_t>(v1 >> 32) == epoch);
}

__device__ __forceinline__ uint4 qa_ldw(const void* p) {
  uint4 v;
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 qa_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void qa_mma(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
""" + _L12_DEC + r"""
__device__ __forceinline__ void qa_project(const QAParams& a, int rb, const int* epoch_src) {
  constexpr int STEPS = 2 * QA_PAIRS;
#if QA_GATE_DELAY_NS > 0
  if (rb >= QA_GATE_RB) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < QA_GATE_DELAY_NS);
  }
#endif
  const int lane = threadIdx.x & 31, kq = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  const uint4* bp = a.wb + ((size_t)rb * (QA_K / 64) + kq * STEPS) * 32 + lane;
  const uint4* np = a.wn + ((size_t)rb * (QA_K / 128) + kq * QA_PAIRS) * 32 + lane;
  const int kb = kq * (STEPS * 64);
  const __nv_bfloat16* xp = a.x + kb + c * 16;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 lr[QA_PAIRS][2], nr[QA_PAIRS], xr[QA_DX][2];
#pragma unroll
  for (int p = 0; p < QA_PAIRS; ++p) {
    lr[p][0] = qa_ldw(bp + p * 64);
    lr[p][1] = qa_ldw(bp + p * 64 + 32);
    nr[p] = qa_ldw(np + p * 32);
  }
#pragma unroll
  for (int s = 0; s < QA_DX; ++s) {
    xr[s][0] = qa_ldx(xp + s * 64);
    xr[s][1] = qa_ldx(xp + s * 64 + 8);
  }
  const uint2 none = make_uint2(0xffffu, 0u);
  const uint2* ep = a.esc + (size_t)rb * a.cap;
  uint2 ent = lane < a.cap ? __ldg(ep + lane) : none;
  const uint32_t epoch = static_cast<uint32_t>(__ldcg(epoch_src)) + 1u;
#pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    const uint4 bv = lr[s >> 1][s & 1], nv = nr[s >> 1];
    const uint4 xa = xr[s % QA_DX][0], xc = xr[s % QA_DX][1];
    if (s + QA_DX < STEPS) {
      xr[s % QA_DX][0] = qa_ldx(xp + (s + QA_DX) * 64);
      xr[s % QA_DX][1] = qa_ldx(xp + (s + QA_DX) * 64 + 8);
    }
    uint32_t w[8];
    dec8(bv.x, bv.y, (s & 1) ? nv.z : nv.x, a.base4, w);
    dec8(bv.z, bv.w, (s & 1) ? nv.w : nv.y, a.base4, w + 4);
    qa_mma(d, xa.x, xa.y, w[0], w[1]);
    qa_mma(d, xa.z, xa.w, w[2], w[3]);
    qa_mma(d, xc.x, xc.y, w[4], w[5]);
    qa_mma(d, xc.z, xc.w, w[6], w[7]);
  }
  for (int e = 0; e < a.cap; e += 32) {
    if (e) ent = e + lane < a.cap ? __ldg(ep + e + lane) : none;
    const int ek = static_cast<int>(ent.x & 0xffffu);
    unsigned mine = __ballot_sync(0xffffffffu, ek >= kb && ek < kb + STEPS * 64);
    while (mine) {
      const int src = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
      const int er = static_cast<int>(ex >> 16);
      if (g == 0 && c == er >> 1) {
        const float xv = __bfloat162float(a.x[ex & 0xffffu]);
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        if (er & 1)
          d[1] = fmaf(xv, wv, fmaf(-xv, vv, d[1]));
        else
          d[0] = fmaf(xv, wv, fmaf(-xv, vv, d[0]));
      }
    }
  }
  __shared__ float2 red[8][32];
  red[kq][lane] = make_float2(d[0], d[1]);  // lanes 0-3: rows 2 lane, 2 lane + 1 of the CTA's 8
  __syncthreads();
  if (threadIdx.x < 4) {
    float2 s = red[0][threadIdx.x];
#pragma unroll
    for (int q = 1; q < 8; ++q) {
      s.x += red[q][threadIdx.x].x;
      s.y += red[q][threadIdx.x].y;
    }
    const __nv_bfloat162 v = __floats2bfloat162_rn(s.x, s.y);
    ll_put(a.ll + rb * 4 + threadIdx.x, *reinterpret_cast<const uint32_t*>(&v), epoch);
  }
}

struct QaGather {
  const int* pt;
  const uint8_t* kc;
  const uint8_t* vc;
  size_t row_bytes, head_off;
  int r0, r1, kv_lim, pshift, pmask, warp, lane;

  __device__ __forceinline__ int load_idx() const {
    const int pos = r0 + 16 * warp + lane;
    int v = 0;
    if (lane < 16 && pos < kv_lim) v = __ldg(pt + (pos >> pshift));
    return v;
  }
  __device__ __forceinline__ void issue(int idx, uint8_t* sK) const {
    uint8_t* sV = sK + SW_TS * 128;
    const int c = lane & 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int tl = 16 * warp + 8 * it + (lane >> 2);
      const int pidx = __shfl_sync(FULL, idx, 8 * it + (lane >> 2));
      const int pos = r0 + tl;
      const int so = tl * 128 + ((c ^ (tl & 7)) << 4);
      if (pos < kv_lim) {
        const size_t row = (static_cast<size_t>(pidx) << pshift) + (pos & pmask);
        const size_t off = row * row_bytes + head_off + c * 16;
        cp_async16(sK + so, kc + off);
        cp_async16(sV + so, vc + off);
      } else if (pos >= r1) {
        *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
};

__device__ __forceinline__ QaGather make_qa_gather(const Params& p, const Range& R, int b, int kvh, int warp, int lane) {
  QaGather G;
  G.pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  G.kc = p.k_cache;
  G.vc = p.v_cache;
  G.row_bytes = static_cast<size_t>(p.Hkv) * 64;
  G.head_off = static_cast<size_t>(kvh) * 64;
  G.r0 = R.r0;
  G.r1 = R.r1;
  G.kv_lim = min(R.r1, R.seq);
  G.pshift = p.page_shift;
  G.pmask = (1 << p.page_shift) - 1;
  G.warp = warp;
  G.lane = lane;
  return G;
}

__device__ __forceinline__ void qa_fixup_new(const Range& R, uint8_t* sK, const uint8_t* sNew) {
  const int tid = threadIdx.x, off = R.seq - R.r0;
  if (tid < 8 && off >= 0 && R.seq < R.r1) {
    const int isv = tid >> 2, c = tid & 3;
    *reinterpret_cast<uint4*>(sK + isv * SW_TS * 128 + off * 128 + ((c ^ (off & 7)) << 4)) =
        *reinterpret_cast<const uint4*>(sNew + isv * 64 + c * 16);
  }
}

__device__ __forceinline__ void qa_attend(const QAParams& a, uint8_t* smem, const int* epoch_src) {
  constexpr int RW = 8;
  const Params& p = a.p;
  uint8_t* sK = smem;
  uint8_t* sV = sK + SW_TS * 128;
  float* sO = reinterpret_cast<float*>(smem + SW_STAGE);
  float* sM = sO + 8 * RW * 64;
  float* sL = sM + 8 * RW;
  uint8_t* sQ = reinterpret_cast<uint8_t*>(sL + 8 * RW);  // 8 x 64 FP16
  uint8_t* sNew = sQ + RW * 128;                          // K 64 | V 64 (E4M3)
  float2* sCS = reinterpret_cast<float2*>(sNew + 128);
  const int split = static_cast<int>(blockIdx.x) % p.nsplit, kvh = static_cast<int>(blockIdx.x) / p.nsplit, b = 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int seq_len = __ldg(p.seq_lens + b);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  const long long crow = (tid >= 64 && tid < 96) ? __ldg(p.cache_loc + b) : 0;
  const uint32_t epoch = static_cast<uint32_t>(__ldcg(epoch_src)) + 1u;

  const Range R = split_range_at(p, seq_len, split);
  const QaGather G = make_qa_gather(p, R, b, kvh, warp, lane);
  {
    const int idx = G.load_idx();
    if (R.r0 < R.r1) G.issue(idx, sK);  // an empty split still pushes an empty partial
    cp_commit();
  }
  sw_rope_table(p, R.seq, sCS, invf);  // needs only the length
  __syncthreads();
  SwPrep P;
  {
    const int isv = (tid >> 4) & 1, pp = tid & 7;
    const int cta = tid < 64 ? kvh * 64 + tid : (p.Hq + isv * p.Hkv + kvh) * 8 + pp;
    const bool need_q = tid < 96;
    const uint64_t* src = a.ll + 4 * cta;
    uint32_t d[4] = {0u, 0u, 0u, 0u};
    bool ok;
    do {
      ok = true;
      if (need_q) ok = ll_get2(src, epoch, d[0], d[1]) & ll_get2(src + 2, epoch, d[2], d[3]);
    } while (!ok);
    P.x = make_uint4(d[0], d[1], d[2], d[3]);
    P.crow = crow;
  }
  if (tid < 64) {
    float x[8];
    unpack8(P.x, x);
    rms_rope8(x, p.rope != 0, sCS + (tid & 7) * 4);
    *reinterpret_cast<uint4*>(sQ + (tid >> 3) * 128 + (tid & 7) * 16) =
        make_uint4(pack_f16(bf16f(x[0]), bf16f(x[1])), pack_f16(bf16f(x[2]), bf16f(x[3])), pack_f16(bf16f(x[4]), bf16f(x[5])), pack_f16(bf16f(x[6]), bf16f(x[7])));  // bf16f: SGLang keeps q in BF16
  } else if (tid < 96) {
    const int isv = (tid >> 4) & 1, pp = tid & 7;
    float x[8], y[8];
    unpack8(P.x, x);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = x[k];
    rms_rope8(y, p.rope != 0, sCS + pp * 4);
    const float rsc = __frcp_rn(isv ? vscale : kscale);  // as prep_compute: exact for power-of-two scales
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = (isv ? x[k] : y[k]) * rsc;
    uint2 packed;
    packed.x = pack_fp8x4(bf16q(x[0]), bf16q(x[1]), bf16q(x[2]), bf16q(x[3]));  // bf16f: SGLang rounds q/k to BF16 before FP8
    packed.y = pack_fp8x4(bf16q(x[4]), bf16q(x[5]), bf16q(x[6]), bf16q(x[7]));  // bf16f
    if (!(tid & 8)) {
      *reinterpret_cast<uint2*>(sNew + isv * 64 + pp * 8) = packed;
      if (R.seq >= R.r0 && R.seq < R.r1) {
        uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (P.crow * p.Hkv + kvh) * 64 + pp * 8;
        *reinterpret_cast<uint2*>(dst) = packed;
      }
    }
  }
  __syncthreads();
  qa_fixup_new(R, sK, sNew);

  uint32_t qa[4][4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint8_t* q0 = sQ + g * 128 + (16 * m + 4 * t) * 2;
    qa[m][0] = *reinterpret_cast<const uint32_t*>(q0);
    qa[m][2] = *reinterpret_cast<const uint32_t*>(q0 + 4);
    qa[m][1] = 0u;
    qa[m][3] = 0u;
  }

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  float m_run = -INFINITY, l_run = 0.f;
  float o[4][4];
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dm][e] = 0.f;
  cp_wait<0>();
  __syncthreads();  // the stage and the new token's fix-up
  if (R.r0 < R.r1) {
    const int tb = 16 * warp, base = R.r0 + tb;
    float s[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t kb[4];
      const int tok = tb + 8 * nt + (lane & 7);
      ldsm_x4(kb, sK + tok * 128 + (((lane >> 3) ^ (tok & 7)) << 4));
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_f16(s[nt], qa[m], e4m3x2_f16x2(kb[m]), e4m3x2_f16x2(kb[m] >> 16));
    }
    if (base + 16 > R.r1) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (!key_ok(base + 8 * nt + 2 * t + e, R.r1, R.seq, 0, p.window)) s[nt][e] = -INFINITY;
    }
    float mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
    m_run = mx * cl2;
    const float mref = (m_run == -INFINITY) ? 0.f : m_run;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, -mref));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, -mref));
      l_run += s[nt][0] + s[nt][1];
    }
    const uint32_t pb0 = pack_f16(s[0][0], s[0][1]);
    const uint32_t pb1 = pack_f16(s[1][0], s[1][1]);
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      uint32_t r[4];
      const int tok = tb + (lane & 7) + ((lane >> 4) << 3);
      ldsm_x4_t(r, sV + tok * 128 + (((2 * dh + ((lane >> 3) & 1)) ^ (tok & 7)) << 4));
      uint32_t aE[4], aO[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t xw = __byte_perm(r[i], 0u, 0x3120);
        aE[i] = e4m3x2_f16x2(xw);
        aO[i] = e4m3x2_f16x2(xw >> 16);
      }
      mma_f16(o[2 * dh], aE, pb0, pb1);
      mma_f16(o[2 * dh + 1], aO, pb0, pb1);
    }
  }

  l_run += __shfl_xor_sync(FULL, l_run, 1);
  l_run += __shfl_xor_sync(FULL, l_run, 2);
  const int swz = (t & 1) | ((t & 2) << 3);
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = 32 * (dm >> 1) + 2 * g + (dm & 1) + 16 * (e >> 1);
      sO[(warp * RW + 2 * t + (e & 1)) * 64 + (d ^ swz)] = o[dm][e];
    }
  if (t == 0) {
    sM[warp * RW + g] = m_run;
    sL[warp * RW + g] = l_run;
  }
  __syncthreads();

  float mq[8], M = -INFINITY;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    mq[w] = sM[w * RW + warp];
    M = fmaxf(M, mq[w]);
  }
  const int rsw = ((warp >> 1) & 1) | ((warp & 4) << 2);
  const int rcol = (2 * lane) ^ (rsw & 16);
  const bool rswap = (rsw & 1) != 0;
  float ll = 0.f, x0 = 0.f, x1 = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float af = (mq[w] == -INFINITY) ? 0.f : ex2(mq[w] - M);
    const float2 xo = *reinterpret_cast<const float2*>(sO + (w * RW + warp) * 64 + rcol);
    ll += sL[w * RW + warp] * af;
    x0 += (rswap ? xo.y : xo.x) * af;
    x1 += (rswap ? xo.x : xo.y) * af;
  }
  // t-1051 front-epilogue: leave head row 8 kvh + warp's split partial and exit. mega_t1 merges the splits after
  // its griddepcontrol.wait in recv_merge<8>'s order, then norms and gates them (fe_merge).
  float* part = reinterpret_cast<float*>(a.ll + QA_LL_WORDS) + ((8 * kvh + warp) * p.nsplit + split) * RECV_ROW;
  reinterpret_cast<float2*>(part)[lane] = make_float2(x0, x1);
  if (lane == 0) reinterpret_cast<float2*>(part + 64)[0] = make_float2(M, ll);
}

__global__ void __launch_bounds__(SW_NT, 3) qkv_attn_t1_kernel(const __grid_constant__ QAParams a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int attn_ctas = a.p.Hkv * a.p.nsplit;
  pdl_trigger();  // t-0991 trig-entry: every CTA lets mega_t1 launch at entry
  if (static_cast<int>(blockIdx.x) >= attn_ctas) {
    qa_project(a, blockIdx.x - attn_ctas, a.epoch);
  } else {
    qa_attend(a, smem, a.epoch);
  }
}

template <int STAGES, bool CL, int UNR, int WINDOW = -1, int NH = 2>
__global__ void __launch_bounds__(NH * 128, 4 / NH) attn_verify(const Params input) {
  Params p = input;
  if constexpr (WINDOW >= 0) {
    p.L = 8;
    p.window = WINDOW;
    p.rope = WINDOW != 0;
  }
  constexpr int NT = NH * 128, RQ = 64, ROW = NH * 64, SB = TS * ROW * 2;
  constexpr bool QSW = UNR > 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sKV = smem;
  uint8_t* sVt = smem + STAGES * SB;
  uint8_t* sQ = sVt + NH * 4096;
  uint8_t* sNew = sQ + NH * RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNew + 8 * NH * 128);
  int* sIdxAll = reinterpret_cast<int*>(sCS + 8 * 32);

  const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const Range R = split_range(p, b, split);
  if (!CL && R.r0 >= R.r1) {
    pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
    return;      // a cluster's empty split still publishes an empty partial
  }
  const int seq = R.seq, r1 = R.r1, n_st = R.n_st, L = p.L;

  const int kh = warp >> 2, wq = warp & 3, wtid = tid & 127;
  GatherWG<NH> G = make_gather_wg<NH>(p, R, b, hp, kh, wtid, sIdxAll + kh * IR * TS);
  const int gpos = R.r0 + 16 * wq + lane;
  const int gidx = (lane < 16 && gpos < G.kv_lim) ? __ldg(G.pt + (gpos >> G.pshift)) : 0;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) G.load_idx(st);
  cp_commit();
  rope_table<NT>(p, seq, sCS, invf);
  if (n_st > 0) G.issue_reg(gidx, sKV);
  cp_commit();
  cp_wait<1>();  // the page indices (stage 0's gather may still fly)
  __syncthreads();  // page indices, and the RoPE table for both warpgroups
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st > 0 && st < n_st) G.issue(st, sKV + st * SB, sNew, false);
    G.load_idx(st + STAGES - 1);
    cp_commit();
  }
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_decode)
  Prep<NT, 8, NH> P;
  prep_load<NT, 8, NH>(p, R.r1 > R.seq, b, hp, P);
  prep_compute<NT, 8, RQ, false, NH, QSW>(p, R, b, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  fixup_new<NT, STAGES, NH>(p, R, sKV, sNew);
  fence_async_smem();
  __syncthreads();  // fix-up rows may land in the other warpgroup's halves

  const uint8_t* qrow = sQ + (kh * RQ + 16 * wq + g) * 64 + 4 * t;
  const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
  float o[8][4], s[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      o[dn][e] = 0.f;
      s[dn][e] = 0.f;
    }

#pragma unroll UNR
  for (int st = 0; st < n_st; ++st) {
    cp_wait<STAGES - 2>();
    fence_async_smem();
    bar_wg(kh);  // the warpgroups share no stage data, only the shared-memory carve-out

    const uint8_t* sK = sKV + (st % STAGES) * SB;
    const uint8_t* sV = sK + TS * ROW;
    const int base = R.r0 + st * TS;

    uint32_t qa[2][4];
    if constexpr (!QSW) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint8_t* q0 = qrow + 32 * ks;
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0);
        qa[ks][1] = *reinterpret_cast<const uint32_t*>(q0 + 8 * 64);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + 16);
        qa[ks][3] = *reinterpret_cast<const uint32_t*>(q0 + 8 * 64 + 16);
      }
    }
    fence_regs(s);
    wg_fence();
    if constexpr (QSW) {
      wgmma_e4m3_ss_64x64(s, smem_desc(sQ + kh * 4096, 2, 512),
                         smem_desc(sK + 64 * kh, 3 - NH, 8 * ROW), 0);
      wgmma_e4m3_ss_64x64(s, smem_desc(sQ + kh * 4096 + 32, 2, 512),
                         smem_desc(sK + 64 * kh + 32, 3 - NH, 8 * ROW), 1);
    } else {
      wgmma_e4m3_64x64(s, qa[0], smem_desc(sK + 64 * kh, 3 - NH, 8 * ROW), 0);
      wgmma_e4m3_64x64(s, qa[1], smem_desc(sK + 64 * kh + 32, 3 - NH, 8 * ROW), 1);
    }
    wg_commit();
    if (st + STAGES - 1 < n_st) G.issue(st + STAGES - 1, sKV + ((st + STAGES - 1) % STAGES) * SB, sNew, true);
    G.load_idx(st + 2 * (STAGES - 1));
    cp_commit();

#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int tok = kb * 32 + lane;
      const int chk = 4 * kh + wq;
      uint32_t r[4];
      ldsm_x4_t(r, sV + tok * ROW + ((chk ^ ((tok * NH / 2) & (4 * NH - 1))) << 4));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t even = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
        const uint32_t odd = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        const int dim = kh * 64 + wq * 16 + 2 * g;
        const int col = ((2 * kb + half) ^ ((dim >> 1) & 3)) * 16 + 4 * t;
        *reinterpret_cast<uint32_t*>(sVt + dim * 64 + col) = even;
        *reinterpret_cast<uint32_t*>(sVt + (dim + 1) * 64 + col) = odd;
      }
    }
    fence_async_smem();

    wg_wait<0>();
    fence_regs(s);
    if constexpr (!QSW) {
      keep_live(qa[0]);
      keep_live(qa[1]);
    }
    const bool full = (base + TS <= r1) && (base + TS - 1 <= seq) && (p.window == 0 || base >= seq + L - p.window);
    if (!full) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int pos = base + 8 * nt + 2 * t + (e & 1);
          if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, p.window)) s[nt][e] = -INFINITY;
        }
    }
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
      xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
    }
    xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
    xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
    xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
    const float nA = fmaxf(mA, xA * cl2), nB = fmaxf(mB, xB * cl2);
    const float refA = (nA == -INFINITY) ? 0.f : nA, refB = (nB == -INFINITY) ? 0.f : nB;
    const float cA = ex2(mA - refA), cB = ex2(mB - refB);
    mA = nA;
    mB = nB;
    float sA = 0.f, sB = 0.f;
    const float oA = 8.f - refA, oB = 8.f - refB;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
      s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
      s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
      sA += s[nt][0] + s[nt][1];
      sB += s[nt][2] + s[nt][3];
    }
    lA = lA * cA + sA;
    lB = lB * cB + sB;
    if (__any_sync(FULL, cA != 1.f || cB != 1.f)) {
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        o[dn][0] *= cA;
        o[dn][1] *= cA;
        o[dn][2] *= cB;
        o[dn][3] *= cB;
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      pa[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
      pa[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
      pa[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
      pa[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
    }
    bar_wg(kh);  // this head's sVt complete and fenced for the async proxy
    fence_regs(o);
    wg_fence();
    wgmma_e4m3_64x64(o, pa[0], smem_desc(sVt + kh * 64 * 64, 2, 512), 1);
    wgmma_e4m3_64x64(o, pa[1], smem_desc(sVt + kh * 64 * 64 + 32, 2, 512), 1);
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
    keep_live(pa[0]);
    keep_live(pa[1]);
  }
  cp_wait<0>();

  lA += __shfl_xor_sync(FULL, lA, 1);
  lA += __shfl_xor_sync(FULL, lA, 2);
  lB += __shfl_xor_sync(FULL, lB, 1);
  lB += __shfl_xor_sync(FULL, lB, 2);
  const int h = (NH * hp + kh) * 8 + g;
  float* sPo = reinterpret_cast<float*>(smem);  // cluster partials alias the drained ring
  float* sPml = sPo + 128 * 64;
  if (CL) __syncthreads();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int j = half ? jB : jA;
    if (j >= L) continue;
    const float mm = half ? mB : mA, ll = half ? lB : lA;
    if (CL) {
      const int srow = kh * 64 + j * 8 + g;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *reinterpret_cast<float2*>(sPo + srow * 64 + 8 * dn + 2 * t) = make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
      if (t == 0) {
        sPml[2 * srow] = mm;
        sPml[2 * srow + 1] = ll;
      }
    } else if (p.nsplit == 1) {
      const float inv = vscale / ll;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        x[2 * dn] = bf16f(o[dn][2 * half] * inv);  // bf16f: SGLang reshapes the attention output to BF16 before the norm
        x[2 * dn + 1] = bf16f(o[dn][2 * half + 1] * inv);  // bf16f
        ss += x[2 * dn] * x[2 * dn] + x[2 * dn + 1] * x[2 * dn + 1];
      }
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat16* gp = p.qkv + static_cast<size_t>(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64;
      __nv_bfloat16* op = p.out + (static_cast<size_t>(b * L + j) * p.Hq + h) * 64;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gp + 8 * dn + 2 * t);
        __nv_bfloat162 r2;
        r2.x = __float2bfloat16(x[2 * dn] * rr / (1.f + __expf(-__low2float(g2))));
        r2.y = __float2bfloat16(x[2 * dn + 1] * rr / (1.f + __expf(-__high2float(g2))));
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * dn + 2 * t) = r2;
      }
    } else {
      const size_t slot = ((static_cast<size_t>(b) * p.Hq + h) * L + j) * p.nsplit + split;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *reinterpret_cast<float2*>(p.part_o + slot * 64 + 8 * dn + 2 * t) =
            make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
      if (t == 0) {
        p.part_ml[slot * 2] = mm;
        p.part_ml[slot * 2 + 1] = ll;
      }
    }
  }
  if (CL) cluster_merge<NT>(p, b, hp, sPo, sPml, vscale, cluster_gate0<NT>(p, b, hp, split));
}

constexpr int VCL = 16;              // cluster width: ranks per KV head
constexpr int VCL_ROWS = 64 / VCL;   // merge rows per rank, one warp each
constexpr int VCL_SB = TS * 64 * 2;  // one warpgroup's stage: 64 keys, then their values, 64 B each
constexpr int VCL_X = 18;            // floats a thread hands the other warpgroup: 16 outputs, max, sum
constexpr int VCL_SMEM = 2 * VCL_SB + 2 * 4096 + 64 * 64 + 8 * 128 + 8 * 32 * 8 + 2 * TS * 4 +
                         2 * VCL_X * 128 * 4 + VCL_ROWS * VCL * RECV_ROW * 4 + 16;
constexpr int VCL_PUSH = VCL_ROWS * RECV_ROW * 4;  // one sender's entries for one owner
static_assert(VCL * VCL_PUSH <= 2 * VCL_SB + 2 * 4096, "staged rows fit in the K/V stages and V^T buffers");
constexpr int VCL_LAUNCH_SMEM = 116 * 1024;
static_assert(VCL_SMEM <= VCL_LAUNCH_SMEM, "the launch covers the kernel's shared memory");

__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}

__device__ __forceinline__ float2 e4m3x2_float2(uint32_t x) {
  const uint32_t h = e4m3x2_f16x2(x);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__global__ void __launch_bounds__(256, 2) attn_verify_vcl(const Params input) {
  Params p = input;
  p.L = 8;
  p.window = 2048;
  p.rope = 1;
  constexpr int NT = 256, RQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = warp >> 2, wq = warp & 3, wtid = tid & 127;
  const int g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;  // hp: the cluster's KV head
  uint8_t* sK = smem + wg * VCL_SB;
  uint8_t* sV = sK + TS * 64;
  uint8_t* sVt = smem + 2 * VCL_SB + wg * 4096;
  uint8_t* sQ = smem + 2 * VCL_SB + 2 * 4096;
  uint8_t* sNew = sQ + RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNew + 8 * 128);
  int* sIdx = reinterpret_cast<int*>(sCS + 8 * 32);
  float* sX = reinterpret_cast<float*>(sIdx + 2 * TS);
  float* sRecv = sX + 2 * VCL_X * 128;
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sRecv + VCL_ROWS * VCL * RECV_ROW);

  const int seq = __ldg(p.seq_lens + b);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = __ldg(p.inv_freq + (tid & 31));
  auto vcl_range = [&](int s) {
    Range r;
    r.seq = s;
    r.r0 = max(0, s - 2047) + (2 * rank + wg) * TS;
    r.r1 = max(r.r0, min(r.r0 + TS, s + 1));
    r.n_st = r.r1 > r.r0 ? 1 : 0;
    return r;
  };
  const bool spec = p.page_shift == 0;
  const int seq_g = p.max_pages - 8;
  int gidx = 0;
  if (spec && lane < 16) {
    const Range Rg = vcl_range(seq_g);
    const int pos = Rg.r0 + 16 * wq + lane;
    if (pos < min(Rg.r1, Rg.seq)) gidx = __ldg(p.page_table + static_cast<size_t>(b) * p.max_pages + pos);
  }
  Prep<NT, 8, 1> P;
  if (tid < 16 * 8) P.crow[0] = __ldg(p.cache_loc + b * 8 + (tid >> 4));
  const int mrow = rank + VCL * (warp & (VCL_ROWS - 1)), mj = mrow >> 3, mh = hp * 8 + (mrow & 7);
  const size_t mtok = static_cast<size_t>(b) * 8 + mj;
  if (tid == 0) mbar_init_expect(sBar, VCL * VCL_PUSH);
  cluster_arrive_relaxed();

  const Range R = vcl_range(seq);
  const GatherWG<1> G = make_gather_wg<1>(p, R, b, hp, 0, wtid, sIdx + wg * TS);
  const bool guess = spec && seq == seq_g;
  if (guess) {
    if (R.n_st) G.issue_reg(gidx, sK);
  } else {
    G.load_idx(0);
  }
  cp_commit();
  rope_table<NT>(p, seq, sCS, invf);
  if (!guess) cp_wait<0>();
  __syncthreads();  // page indices and the RoPE table
  if (!guess) {
    if (R.n_st) G.issue(0, sK, sNew, false);
    cp_commit();
  }
  cluster_wait();
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_decode)
  const __nv_bfloat162 graw =
      warp < VCL_ROWS ? __ldcg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + mtok * p.qkv_stride +
                                                                       (p.Hq + 2 * p.Hkv) * 64 + mh * 64) + lane)
                      : __floats2bfloat162_rn(0.f, 0.f);
  prep_load<NT, 8, 1, false>(p, true, b, hp, P);
  Range Rn;
  Rn.seq = seq;
  Rn.r0 = rank == VCL - 1 ? seq : seq + 8;
  Rn.r1 = seq + 8;
  Rn.n_st = 0;
  prep_compute<NT, 8, RQ, false, 1, false>(p, Rn, b, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  if (wtid < 8 && R.r0 <= seq && seq < R.r1) {
    const int tl = seq - R.r0, isv = wtid >> 2, c = wtid & 3;
    *reinterpret_cast<uint4*>(sK + isv * TS * 64 + tl * 64 + ((c ^ ((tl >> 1) & 3)) << 4)) =
        *reinterpret_cast<const uint4*>(sNew + isv * 64 + c * 16);
  }
  float2 sg = sigmoid2(graw);
  pin(sg);

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] = 0.f;
  if (R.n_st) {
    cp_wait<0>();
    fence_async_smem();
    bar_wg(wg);  // this warpgroup's K/V rows and the new-token fix-up
    const uint8_t* qrow = sQ + (16 * wq + g) * 64 + 4 * t;
    uint32_t qa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint8_t* q0 = qrow + 32 * ks;
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(q0 + 8 * 64);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + 16);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(q0 + 8 * 64 + 16);
    }
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[nt][e] = 0.f;
    fence_regs(s);
    wg_fence();
    wgmma_e4m3_64x64(s, qa[0], smem_desc(sK, 2, 512), 0);
    wgmma_e4m3_64x64(s, qa[1], smem_desc(sK + 32, 2, 512), 1);
    wg_commit();
#pragma unroll
    for (int kb = 0; kb < 1; ++kb) {
      const int tok = kb * 32 + lane;
      uint32_t r[4];
      ldsm_x4_t(r, sV + tok * 64 + ((wq ^ ((tok >> 1) & 3)) << 4));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t even = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
        const uint32_t odd = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        const int dim = wq * 16 + 2 * g;
        const int col = ((2 * kb + half) ^ ((dim >> 1) & 3)) * 16 + 4 * t;
        *reinterpret_cast<uint32_t*>(sVt + dim * 64 + col) = even;
        *reinterpret_cast<uint32_t*>(sVt + (dim + 1) * 64 + col) = odd;
      }
    }
    fence_async_smem();
    wg_wait<0>();
    fence_regs(s);
    keep_live(qa[0]);
    keep_live(qa[1]);
#pragma unroll
    for (int kb = 1; kb < 2; ++kb) {
      const int tok = kb * 32 + lane;
      uint32_t r[4];
      ldsm_x4_t(r, sV + tok * 64 + ((wq ^ ((tok >> 1) & 3)) << 4));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t even = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
        const uint32_t odd = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        const int dim = wq * 16 + 2 * g;
        const int col = ((2 * kb + half) ^ ((dim >> 1) & 3)) * 16 + 4 * t;
        *reinterpret_cast<uint32_t*>(sVt + dim * 64 + col) = even;
        *reinterpret_cast<uint32_t*>(sVt + (dim + 1) * 64 + col) = odd;
      }
    }
    fence_async_smem();
    const int base = R.r0;
    if (base + TS > R.r1 || base < seq + 8 - 2048) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int pos = base + 8 * nt + 2 * t + (e & 1);
          if (!key_ok(pos, R.r1, seq, (e >> 1) ? jB : jA, 2048)) s[nt][e] = -INFINITY;
        }
    }
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
      xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
    }
    xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
    xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
    xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
    mA = xA * cl2;
    mB = xB * cl2;
    const float oA = 8.f - ((mA == -INFINITY) ? 0.f : mA), oB = 8.f - ((mB == -INFINITY) ? 0.f : mB);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
      s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
      s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
      lA += s[nt][0] + s[nt][1];
      lB += s[nt][2] + s[nt][3];
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int ks = 0; ks < 1; ++ks) {
      pa[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
      pa[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
      pa[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
      pa[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
    }
    bar_wg(wg);  // this warpgroup's sVt complete and fenced for the async proxy
    fence_regs(o);
    wg_fence();
    wgmma_e4m3_64x64(o, pa[0], smem_desc(sVt, 2, 512), 1);
#pragma unroll
    for (int nt = 4; nt < 8; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
      s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
      s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
      lA += s[nt][0] + s[nt][1];
      lB += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int ks = 1; ks < 2; ++ks) {
      pa[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
      pa[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
      pa[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
      pa[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
    }
    bar_wg(wg);
    wg_fence();
    wgmma_e4m3_64x64(o, pa[1], smem_desc(sVt + 32, 2, 512), 1);
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
    keep_live(pa[0]);
    keep_live(pa[1]);
    lA += __shfl_xor_sync(FULL, lA, 1);
    lA += __shfl_xor_sync(FULL, lA, 2);
    lB += __shfl_xor_sync(FULL, lB, 1);
    lB += __shfl_xor_sync(FULL, lB, 2);
  }

  {
    float* xo = sX + wg * VCL_X * 128 + wtid;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      xo[(2 * dn) * 128] = wg ? o[dn][0] : o[dn][2];
      xo[(2 * dn + 1) * 128] = wg ? o[dn][1] : o[dn][3];
    }
    xo[16 * 128] = wg ? mA : mB;
    xo[17 * 128] = wg ? lA : lB;
  }
  __syncthreads();
  const float* xi = sX + (wg ^ 1) * VCL_X * 128 + wtid;
  const float mk = wg ? mB : mA, lk = wg ? lB : lA, mo = xi[16 * 128], lo2 = xi[17 * 128];
  const float M = fmaxf(mk, mo);
  const float wk = (mk == -INFINITY) ? 0.f : ex2(mk - M), wo = (mo == -INFINITY) ? 0.f : ex2(mo - M);
  float xr[16];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    xr[2 * dn] = (wg ? o[dn][2] : o[dn][0]) * wk + xi[(2 * dn) * 128] * wo;
    xr[2 * dn + 1] = (wg ? o[dn][3] : o[dn][1]) * wk + xi[(2 * dn + 1) * 128] * wo;
  }
  const float lr = lk * wk + lo2 * wo;

  {
    const int row = 16 * wq + g + 8 * wg, owner = row & (VCL - 1);
    float* stg = reinterpret_cast<float*>(smem) + (owner * VCL_ROWS + row / VCL) * RECV_ROW;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      const float px = __shfl_xor_sync(FULL, xr[2 * dn], 1), py = __shfl_xor_sync(FULL, xr[2 * dn + 1], 1);
      if ((dn & 1) == (t & 1))
        *reinterpret_cast<float4*>(stg + 8 * dn + 2 * (t & 2)) =
            (t & 1) ? make_float4(px, py, xr[2 * dn], xr[2 * dn + 1]) : make_float4(xr[2 * dn], xr[2 * dn + 1], px, py);
    }
    if (t == 0) *reinterpret_cast<float2*>(stg + 64) = make_float2(M, lr);
  }
  fence_async_smem();  // the staged rows are visible to the bulk copies
  __syncthreads();
  if (lane < VCL / 8) {
    const int owner = warp + 8 * lane;
    bulk_s2c(mapa_rank(smem_u32(sRecv + rank * VCL_ROWS * RECV_ROW), owner), smem_u32(smem + owner * VCL_PUSH),
             VCL_PUSH, mapa_rank(smem_u32(sBar), owner));
  }

  if (warp >= VCL_ROWS) {
    cluster_arrive_relaxed();
    cluster_wait();
    return;
  }
  const float2 qv = e4m3x2_float2(*reinterpret_cast<const uint16_t*>(sQ + mrow * 64 + 2 * lane));
  float sc[7];
#pragma unroll
  for (int n = 0; n < 7; ++n) {
    const float2 kv = e4m3x2_float2(*reinterpret_cast<const uint16_t*>(sNew + (n + 1) * 128 + 2 * lane));
    sc[n] = fmaf(qv.x, kv.x, qv.y * kv.y);
  }
#pragma unroll
  for (int sh = 16; sh; sh >>= 1)
#pragma unroll
    for (int n = 0; n < 7; ++n) sc[n] += __shfl_xor_sync(FULL, sc[n], sh);
  float mn = -INFINITY;
#pragma unroll
  for (int n = 0; n < 7; ++n)
    if (n < mj) mn = fmaxf(mn, sc[n] * cl2);
  float ln = 0.f, on0 = 0.f, on1 = 0.f;
#pragma unroll
  for (int n = 0; n < 7; ++n)
    if (n < mj) {
      const float pr = ex2(fmaf(sc[n], cl2, 8.f - mn));
      const float2 vv = e4m3x2_float2(*reinterpret_cast<const uint16_t*>(sNew + (n + 1) * 128 + 64 + 2 * lane));
      ln += pr;
      on0 = fmaf(pr, vv.x, on0);
      on1 = fmaf(pr, vv.y, on1);
    }
  mbar_wait_phase0(sBar);
  cluster_arrive_relaxed();  // every copy into this rank has landed (so its source was read)
  const float* er = sRecv + warp * RECV_ROW;  // sender s's entry: er + s * VCL_ROWS * RECV_ROW
  const float2 ml = lane < VCL ? *reinterpret_cast<const float2*>(er + lane * VCL_ROWS * RECV_ROW + 64)
                               : make_float2(-INFINITY, 0.f);
  float2 ov[VCL];
#pragma unroll
  for (int s = 0; s < VCL; ++s) ov[s] = *reinterpret_cast<const float2*>(er + s * VCL_ROWS * RECV_ROW + 2 * lane);
  const float Mr = fmaxf(warp_max(ml.x), mn);
  const float w = (ml.x == -INFINITY) ? 0.f : ex2(ml.x - Mr);
  const float wn = (mn == -INFINITY) ? 0.f : ex2(mn - Mr);
  const float l = warp_sum(w * ml.y) + wn * ln;
  float xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < VCL; ++s) {
    const float ws = __shfl_sync(FULL, w, s);
    xa0[s & 3] += ws * ov[s].x;
    xa1[s & 3] += ws * ov[s].y;
  }
  const float inv = __fdividef(vscale, l);
  const float x0 = (((xa0[0] + xa0[1]) + (xa0[2] + xa0[3])) + wn * on0) * inv;
  const float x1 = (((xa1[0] + xa1[1]) + (xa1[2] + xa1[3])) + wn * on1) * inv;
  finish32(p, x0, x1, sg, mtok, mh);
  cluster_wait();  // no rank exits (freeing staged rows) before every copy has landed
}

constexpr float TAU = 3.8f;
constexpr float POFF = 5.f;  // P is kept 2^POFF times larger so E4M3 keeps small probabilities normal
constexpr float MTAU = 1.75f;
constexpr float MPOFF = 7.f;
constexpr int VT_BYTES = 72 * 64;  // one warpgroup's V^T: 64 head dims + 8 rows of ones, 64 keys

__device__ __forceinline__ void cp_async16_s(uint32_t dst, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst + kv_zero()), "l"(src), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void cp_async4_s(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint64_t mad_wide(uint32_t a, uint32_t b, uint64_t c) {
  uint64_t d;
  asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(d) : "r"(a), "r"(b), "l"(c));
  return d;
}
__device__ __forceinline__ void ldsm_x4_t_s(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void sts128(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t desc_s(uint32_t addr, int layout, int sbo_bytes) {
  return (static_cast<uint64_t>((addr & 0x3FFFFu) >> 4)) | (static_cast<uint64_t>(1u) << 16) |
         (static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFF) << 32) | (static_cast<uint64_t>(layout) << 62);
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n.reg .b64 state;\nmbarrier.arrive.shared::cta.b64 state, [%0];\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred done;\nWAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}

// ---- t1069-swt16: attention board c33d5fda helpers (verbatim) ----
__device__ __forceinline__ void pin(uint32_t& v) { asm volatile("" : "+r"(v)); }
__device__ __forceinline__ void pin(uint64_t& v) { asm volatile("" : "+l"(v)); }
constexpr int RECV_X = CLMAX + 32;  // a merging warp's scratch floats: sender weights, then squares
__device__ __forceinline__ void ldsm_x4_s(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2_hi(uint32_t x) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(r) : "r"(x));
  return r;
}
template <int O, int N>
__device__ __forceinline__ void tree_max(float (&v)[N]) {
#pragma unroll
  for (int j = 0; j < O; ++j) v[j] = fmaxf(v[j], v[j + O]);
  if constexpr (O > 1) tree_max<O / 2>(v);
}
template <int O, int N>
__device__ __forceinline__ void tree_sum(float (&v)[N]) {
#pragma unroll
  for (int j = 0; j < O; ++j) v[j] = v[j] + v[j + O];
  if constexpr (O > 1) tree_sum<O / 2>(v);
}
template <int N>
__device__ __forceinline__ void ld_f32(const float* src, float (&v)[N]) {
#pragma unroll
  for (int j = 0; j < N; j += 4) {
    const float4 q = reinterpret_cast<const float4*>(src)[j / 4];
    v[j] = q.x;
    v[j + 1] = q.y;
    v[j + 2] = q.z;
    v[j + 3] = q.w;
  }
}
__device__ __forceinline__ float rcp_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rsqrt_ftz(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void sts_f1(uint32_t addr, float a) {
  asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(addr), "f"(a) : "memory");
}
__device__ __forceinline__ void sts_f2(uint32_t addr, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" ::"r"(addr), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ float4 lds_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr)
               : "memory");
  return v;
}
__device__ __forceinline__ uint64_t mad_wide_cc(uint32_t a, uint32_t b, uint64_t c) {
  uint32_t lo, hi;
  asm("{\n mad.lo.cc.u32 %0, %2, %3, %4;\n madc.hi.u32 %1, %2, %3, %5;\n}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(a), "r"(b), "r"(static_cast<uint32_t>(c)), "r"(static_cast<uint32_t>(c >> 32)));
  return (static_cast<uint64_t>(hi) << 32) | lo;
}
__device__ __forceinline__ void stg_f4(float* ptr, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void stg_f2(float* ptr, float a, float b) {
  asm volatile("st.global.v2.f32 [%0], {%1, %2};\n" ::"l"(ptr), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ float lds_f1(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
  return v;
}
// PF (the non-cluster d32s instance): the L2::128B prefetch size fetches each 128-byte cache row whole
// for its two KV-head warps' 64-byte halves (attention slideswt).
template <bool PF = false>
__device__ __forceinline__ void cp_async16_zf(uint32_t dst, uint64_t src, uint32_t n) {
  if constexpr (PF)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
constexpr int SWT_SMEM = 2 * SW_STAGE + 8 * 8 * 64 * 4 + 16 * 4 * 4 + 16 * 16 * 4 + 16 * 256 + 256 + 32 * 8;
constexpr int SWK_RECV = 24;  // entries per rank: (16 / NS rounded up) * NS <= 24 for NS in 3 .. 8
constexpr int SWK_SMEM = SWT_SMEM + 8 * RECV_X * 4 + SWK_RECV * RECV_ROW * 4 + 16;
struct SwtGather {
  uint64_t pq;        // address of the page table entry of position p0
  uint64_t kc, vc;    // this lane's 16-byte chunk of KV head kh's K and V in cache row 0
  uint32_t sk;        // shared address of this lane's first K chunk in ring slot 0 (V: + SW_TS * 128)
  int nkv, nr1, nsrc;  // offsets below nkv are cached keys, offsets from nr1 on lie past r1; nsrc: sNew chunk

  // Page indices of this lane's tokens (8 it + lane / 4 of the warp's quarter) of stage st; 0 (a
  // valid cache row) for the others.
  __device__ __forceinline__ void load_idx(int st, int (&idx)[4]) const {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int off = st * SW_TS + 8 * it;
      idx[it] = 0;
      if (off < nkv) idx[it] = __ldg(reinterpret_cast<const int*>(pq) + off);
    }
  }
  // Stage st's keys (issue_k) and values (issue_v) into its ring slot, as two separately
  // committed halves: cached keys are copied, keys at or past r1 are zero-filled by the same
  // copy reading no bytes, and the new token's slot gets sNew once it is ready (else
  // swt_fixup_new fills it). QK/softmax wait only for the K half; PV waits for the V half.
  template <bool PF = false>
  __device__ __forceinline__ void issue_k(int st, const int (&idx)[4], const uint8_t* sNew, bool new_ready) const {
    const uint32_t s0 = sk + (st & 1) * SW_STAGE;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int off = st * SW_TS + 8 * it;
      const uint32_t dk = s0 + it * 8 * 128;
      if (off < nkv || off >= nr1) {
        const uint32_t n = off < nkv ? 16u : 0u;
        cp_async16_zf<PF>(dk, mad_wide_cc(static_cast<uint32_t>(idx[it]), 128u, kc), n);
      } else if (new_ready) {
        sts128(dk, *reinterpret_cast<const uint4*>(sNew + nsrc));
      }
    }
  }
  template <bool PF = false>
  __device__ __forceinline__ void issue_v(int st, const int (&idx)[4], const uint8_t* sNew, bool new_ready) const {
    const uint32_t s0 = sk + (st & 1) * SW_STAGE;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int off = st * SW_TS + 8 * it;
      const uint32_t dk = s0 + it * 8 * 128;
      if (off < nkv || off >= nr1) {
        const uint32_t n = off < nkv ? 16u : 0u;
        cp_async16_zf<PF>(dk + SW_TS * 128, mad_wide_cc(static_cast<uint32_t>(idx[it]), 128u, vc), n);
      } else if (new_ready) {
        sts128(dk + SW_TS * 128, *reinterpret_cast<const uint4*>(sNew + 128 + nsrc));
      }
    }
  }
};
__device__ __forceinline__ SwtGather make_swt_gather(const Params& p, const Range& R, uint64_t prow, int kh, int tb,
                                                     int lane, const uint8_t* sKV) {
  SwtGather G;
  const int p0 = R.r0 + tb + (lane >> 2);
  G.pq = mad_wide_cc(static_cast<uint32_t>(p0), 4u, prow);
  pin(G.pq);
  G.kc = reinterpret_cast<uint64_t>(p.k_cache + kh * 64 + (lane & 3) * 16);
  G.vc = reinterpret_cast<uint64_t>(p.v_cache + kh * 64 + (lane & 3) * 16);
  // Token tb + 8 it + lane / 4 (its low three bits are lane / 4), chunk kh * 4 + lane % 4.
  G.sk = smem_u32(sKV + (tb + (lane >> 2)) * 128 + (((kh * 4 + (lane & 3)) ^ (lane >> 2)) << 4));
  G.nkv = min(R.r1, R.seq) - p0;
  G.nr1 = R.r1 - p0;
  G.nsrc = kh * 64 + (lane & 3) * 16;
  return G;
}
__device__ __forceinline__ void swt_fixup_new(const Range& R, uint8_t* sKV, const uint8_t* sNew, int kh, int tb) {
  const int lane = threadIdx.x & 31, off = R.seq - R.r0;
  if (lane < 8 && off >= 0 && R.seq < R.r1 && off < 2 * SW_TS && (off & (SW_TS - 32)) == tb) {
    const int isv = lane >> 2, c = kh * 4 + (lane & 3), tl = off & (SW_TS - 1);
    *reinterpret_cast<uint4*>(sKV + (off / SW_TS) * SW_STAGE + isv * SW_TS * 128 + tl * 128 + ((c ^ (tl & 7)) << 4)) =
        *reinterpret_cast<const uint4*>(sNew + isv * 128 + c * 16);
  }
}
__device__ __forceinline__ void swt_recv_merge(const Params& p, const float* sRecv, float* x, float vscale, float2 sg,
                                           __nv_bfloat162* out) {
  const int ns = p.nsplit, lane = threadIdx.x & 31, k = threadIdx.x >> 5;
  const float* e = sRecv + k * ns * RECV_ROW;
  // All loads first (unrolled to CLMAX, predicated on s < nsplit), then the arithmetic.
  float2 ml[CLMAX], ov[CLMAX];
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) {
    ml[s] = make_float2(-INFINITY, 0.f);
    ov[s] = make_float2(0.f, 0.f);
    if (s < ns) {
      ml[s] = *reinterpret_cast<const float2*>(e + s * RECV_ROW + 64);
      ov[s] = *reinterpret_cast<const float2*>(e + s * RECV_ROW + 2 * lane);
    }
  }
  const int sl = lane & (CLMAX - 1);
  const float msl = sl < ns ? e[sl * RECV_ROW + 64] : -INFINITY;
  float mt[CLMAX];
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) mt[s] = ml[s].x;
  tree_max<CLMAX / 2>(mt);
  x[sl] = (msl == -INFINITY) ? 0.f : ex2(msl - mt[0]);  // lanes sl and sl + 16 store the same value
  __syncwarp();
  float w[CLMAX];
  ld_f32(x, w);
  // Four interleaved chains (senders s = c mod 4), added in a fixed order.
  float la[4] = {0.f, 0.f, 0.f, 0.f}, xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < CLMAX; ++s) {
    la[s & 3] += w[s] * ml[s].y;
    xa0[s & 3] += w[s] * ov[s].x;
    xa1[s & 3] += w[s] * ov[s].y;
  }
  // The sum is at least 1 (the maximal entry contributes its own maximum), so the reciprocal sees
  // a normal input, where the flush-to-zero form equals __fdividef's; its 2 ulp stay far below
  // the BF16 output step.
  const float inv = rcp_ftz((la[0] + la[1]) + (la[2] + la[3])) * vscale;
  const float x0 = ((xa0[0] + xa0[1]) + (xa0[2] + xa0[3])) * inv;
  const float x1 = ((xa1[0] + xa1[1]) + (xa1[2] + xa1[3])) * inv;
  float* sq = x + CLMAX;
  sq[lane] = x0 * x0 + x1 * x1;
  __syncwarp();
  float v[32];
  ld_f32(sq, v);
  tree_sum<16>(v);
  // The argument is at least eps, a normal number, where the flush-to-zero form equals rsqrtf.
  const float rr = rsqrt_ftz(v[0] * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r2;
  r2.x = __float2bfloat16(x0 * rr * sg.x);
  r2.y = __float2bfloat16(x1 * rr * sg.y);
  out[lane] = r2;
}

// t1069-swt16: decode's sw_prep_compute arithmetic (q unrounded under fp32-1730, k/v rounded to BF16 before FP8 as
// the cache output requires) with the donor's QFRAG query layout: each head's QK A fragments, 256 bytes a head.
__device__ __forceinline__ void swt_prep_compute(const Params& p, const Range& R, int hp, const SwPrep& P, uint8_t* sQ,
                                                 uint8_t* sNew, const float2* sCS, float kscale, float vscale) {
  const int tid = threadIdx.x;
  const bool rope = p.rope != 0;
  if (rope) __syncthreads();  // sw_rope_table's entries
  if (tid < 128) {
    float x[8];
    unpack8(P.x, x);
    rms_rope8(x, rope, sCS + (tid & 7) * 4);
    uint4* dst = reinterpret_cast<uint4*>(sQ + tid * 32);  // head tid / 8, dims 8 (tid % 8) .. + 7
    dst[0] = make_uint4(pack_f16(bf16f(x[0]), bf16f(x[1])), 0u, pack_f16(bf16f(x[2]), bf16f(x[3])), 0u);
    dst[1] = make_uint4(pack_f16(bf16f(x[4]), bf16f(x[5])), 0u, pack_f16(bf16f(x[6]), bf16f(x[7])), 0u);
  } else if (tid < 160) {
    const int ci = tid - 128, isv = ci >> 4, kv = (ci >> 3) & 1, pp = ci & 7;
    float x[8], y[8];
    unpack8(P.x, x);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = x[k];
    rms_rope8(y, rope, sCS + pp * 4);
    const float rsc = __frcp_rn(isv ? vscale : kscale);  // as prep_compute: exact for power-of-two scales
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = (isv ? x[k] : y[k]) * rsc;
    uint2 packed;
    packed.x = pack_fp8x4(bf16q(x[0]), bf16q(x[1]), bf16q(x[2]), bf16q(x[3]));
    packed.y = pack_fp8x4(bf16q(x[4]), bf16q(x[5]), bf16q(x[6]), bf16q(x[7]));
    *reinterpret_cast<uint2*>(sNew + isv * 128 + kv * 64 + pp * 8) = packed;
    if (R.seq >= R.r0 && R.seq < R.r1) {
      uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (P.crow * p.Hkv + 2 * hp + kv) * 64 + pp * 8;
      *reinterpret_cast<uint2*>(dst) = packed;
    }
  }
}

// t1069-swt16: the donor's attn_decode_swt (c33d5fda) with decode's PDL contract. The page indices, RoPE table and
// first two K/V stages issue before griddepcontrol.wait (cache rows and lengths are layer inputs); the qkv rows (q,
// new k/v, output gate) load after it, and dependents launch right after it, as attn_decode_sw does. Split ranges
// come from split_range_at (the donor's swc_range formula); every floating-point operation after the prep is the
// donor's, merging and finishing through its recv_merge (FP32 norm input, fp32-1755).
template <int NS, bool CL>
__global__ void __launch_bounds__(SW_NT, 2) attn_decode_swt(const Params input) {
  Params p = input;
  p.L = 1;
  p.Hq = 16;
  p.Hkv = 2;
  p.page_shift = 0;
  p.window = 2048;
  p.nsplit = NS;
  p.rope = 1;
  p.qkv_stride = 2304;
  constexpr int RW = 8, hp = 0;  // Hkv 2: one head pair
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sKV = smem;
  float* sO = reinterpret_cast<float*>(smem + 2 * SW_STAGE);  // [warp][head][64], swizzled
  float* sM = sO + 8 * RW * 64;                               // [kv][head][quarter]
  float* sL = sM + 16 * 4;                                    // [kv][head][quarter][lane t]
  uint8_t* sQ = reinterpret_cast<uint8_t*>(sL + 16 * 16);     // [kv][head] QK A fragments, 256 B each
  uint8_t* sNew = sQ + 16 * 256;                              // 256
  float2* sCS = reinterpret_cast<float2*>(sNew + 256);
  float* sXm = reinterpret_cast<float*>(sCS + 32);               // merge scratch
  float* sRecv = sXm + 8 * RECV_X;                                // entries pushed by every rank
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sRecv + SWK_RECV * RECV_ROW);  // their arrival
  const int split = blockIdx.x, b = blockIdx.z;
  static_assert(!CL || (NS >= 3 && NS <= 8), "16 rows over NS ranks: at most 6 merging warps and SWK_RECV entries a rank");
  const int nrecv = (16 - split + NS - 1) / NS;  // CL: this rank's merge rows
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3, kh = warp & 1, tb = 32 * (warp >> 1);
  const int seq_len = __ldg(p.seq_lens + b);
  uint64_t prow = reinterpret_cast<uint64_t>(p.page_table + static_cast<size_t>(b) * p.max_pages);
  pin(prow);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = __ldg(p.inv_freq + lane);
  const int mrow = (split + NS * warp) & 15;
  if constexpr (CL) {
    if (tid == 0) mbar_init_expect(sBar, nrecv * NS * SW_ENTRY_BYTES);
    cluster_arrive_relaxed();
  }
  const Range R = split_range_at(p, seq_len, split);
  if constexpr (!CL) {
    if (R.r0 >= R.r1) {
      pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
      return;
    }
  }
  const int n_st = (R.r1 - R.r0 + SW_TS - 1) / SW_TS;

  SwtGather G = make_swt_gather(p, R, prow, kh, tb, lane, sKV);
  pin(G.kc);
  pin(G.vc);
  pin(G.sk);
  int idx[2][4];
  G.load_idx(0, idx[0]);
  G.load_idx(1, idx[1]);
  sw_rope_table(p, R.seq, sCS, invf);
  if (!CL || n_st > 0) G.issue_k<!CL>(0, idx[0], sNew, false);  // an empty cluster split zero-fills nothing
  cp_commit();
  if (!CL || n_st > 0) G.issue_v<!CL>(0, idx[0], sNew, false);
  cp_commit();
  if (n_st > 1) G.issue_k<!CL>(1, idx[1], sNew, false);
  cp_commit();
  if (n_st > 1) G.issue_v<!CL>(1, idx[1], sNew, false);
  cp_commit();
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_decode_sw)
  SwPrep P;
  sw_prep_load(p, b, hp, P);
  __nv_bfloat162 gate0 = __floats2bfloat162_rn(0.f, 0.f);
  if constexpr (CL)
    gate0 = __ldcg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + static_cast<size_t>(b) * 2304 + (20 + mrow) * 64) +
                   lane);
  swt_prep_compute(p, R, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  swt_fixup_new(R, sKV, sNew, kh, tb);

  uint32_t qa[4][4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint4 q = *reinterpret_cast<const uint4*>(sQ + (kh * 8 + g) * 256 + m * 64 + t * 16);
    qa[m][0] = q.x;
    qa[m][1] = q.y;
    qa[m][2] = q.z;
    qa[m][3] = q.w;
  }
  uint32_t ka = smem_u32(sKV + (tb + (lane & 7)) * 128 + (((kh * 4 + (lane >> 3)) ^ (lane & 7)) << 4));
  uint32_t va[2], oa[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tv = tb + (lane & 7) + ((lane >> 4) << 3);
    va[i] = smem_u32(sKV + SW_TS * 128 + tv * 128 + (((kh * 4 + 2 * i + ((lane >> 3) & 1)) ^ (lane & 7)) << 4));
    oa[i] = smem_u32(sO + (warp * RW + 2 * t) * 64 + ((2 * g + 16 * i) ^ (t << 3)));
    pin(va[i]);
    pin(oa[i]);
  }
  uint32_t ma = smem_u32(sM + (kh * 8 + g) * 4 + (warp >> 1));
  uint32_t la = smem_u32(sL + ((kh * 8 + g) * 4 + (warp >> 1)) * 4 + t);
  const int r = 2 * (warp >> 1) + (lane >> 4), row = kh * 8 + r, d0 = (lane & 15) * 4;
  uint32_t mra = smem_u32(sM + row * 4), lra = smem_u32(sL + row * 16);
  uint32_t xra = smem_u32(sO + (kh * RW + r) * 64 + (d0 ^ ((warp >> 1) << 3)));
  uint32_t push_o = 0, push_ml = 0, bar = 0;
  uint64_t po = 0, pml = 0;
  float2 sg = make_float2(0.f, 0.f);
  pin(ka);
  pin(ma);
  pin(la);
  pin(mra);
  pin(lra);
  pin(xra);
  if constexpr (CL) {
    const int owner = row % NS;
    const uint32_t entry = smem_u32(sRecv + ((row / NS) * NS + split) * RECV_ROW);
    bar = mapa_rank(smem_u32(sBar), owner);
    push_o = mapa_rank(entry + d0 * 4, owner);
    push_ml = mapa_rank(entry + 64 * 4, owner);
    sg = sigmoid2(gate0);
    pin(push_o);
    pin(push_ml);
    pin(sg);
  } else {
    const size_t slot = (static_cast<size_t>(b) * 16 + row) * NS + split;
    po = reinterpret_cast<uint64_t>(p.part_o + slot * 64 + d0);
    pml = reinterpret_cast<uint64_t>(p.part_ml + slot * 2);
    pin(po);
    pin(pml);
  }

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  float m_run = -INFINITY, l_run = 0.f;
  float o[4][4];
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dm][e] = 0.f;
  if constexpr (CL) cluster_wait();

#pragma unroll (CL ? 1 : 2)
  for (int st = 0; st < n_st; ++st) {
    const bool refill = st + 2 < n_st;
    int nidx[4] = {0, 0, 0, 0};
    if (refill) G.load_idx(st + 2, nidx);
    cp_wait<3>();  // stage st's K half: all but the 3 newer groups (V st, K/V st + 1)
    __syncwarp();  // the warp's own K block: its lanes gathered, zero-filled and fixed it up
    const uint32_t so = (st & 1) * SW_STAGE;
    uint32_t kb[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) ldsm_x4_s(kb[nt], ka + so + nt * 8 * 128);
    const int base = R.r0 + st * SW_TS + tb;
    const bool full = base + 32 <= R.r1;
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_f16(s[nt], qa[m], e4m3x2_f16x2(kb[nt][m]), e4m3x2_f16x2_hi(kb[nt][m]));
    }
    if (!full) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (!key_ok(base + 8 * nt + 2 * t + e, R.r1, R.seq, 0, p.window)) s[nt][e] = -INFINITY;
    }
    float mx = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                     fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
    const float mnew = fmaxf(m_run, mx * cl2);
    const float mref = (mnew == -INFINITY) ? 0.f : mnew;
    const float corr = ex2(m_run - mref);
    m_run = mnew;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = ex2(fmaf(s[nt][0], cl2, -mref));
      s[nt][1] = ex2(fmaf(s[nt][1], cl2, -mref));
    }
    float ls = s[0][0] + s[0][1];
#pragma unroll
    for (int nt = 1; nt < 4; ++nt) ls += s[nt][0] + s[nt][1];
    l_run = l_run * corr + ls;
    if (st > 0) {
      const float c0 = __shfl_sync(FULL, corr, 8 * t);
      const float c1 = __shfl_sync(FULL, corr, 8 * t + 4);
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        o[dm][0] *= c0;
        o[dm][1] *= c1;
        o[dm][2] *= c0;
        o[dm][3] *= c1;
      }
    }
    cp_wait<2>();  // stage st's V half: all but the 2 newer groups (K/V st + 1)
    __syncwarp();  // publish the warp's own V block to the warp-collective ldmatrix below
    uint32_t vr[2][2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) ldsm_x4_t_s(vr[kk][dh], va[dh] + so + kk * 16 * 128);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t pb0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const uint32_t pb1 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        uint32_t aE[4], aO[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t x = __byte_perm(vr[kk][dh][i], 0u, 0x3120);
          aE[i] = e4m3x2_f16x2(x);
          aO[i] = e4m3x2_f16x2_hi(x);
        }
        mma_f16(o[2 * dh], aE, pb0, pb1);
        mma_f16(o[2 * dh + 1], aO, pb0, pb1);
      }
    }
    if (refill) {
      __syncwarp();  // every lane of the warp is done reading its block of this slot
      G.issue_k<!CL>(st + 2, nidx, sNew, true);
      cp_commit();
      G.issue_v<!CL>(st + 2, nidx, sNew, true);
      cp_commit();
    } else {
      cp_commit();
      cp_commit();  // empty groups: every iteration commits exactly 2, so K/V st sit at last - 3/- 2
    }
  }

#pragma unroll
  for (int dm = 0; dm < 4; dm += 2)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      sts_f2(oa[e >> 1] + ((e & 1) * 64 + 16 * dm) * 4, o[dm][e], o[dm + 1][e]);
  if (t == 0) sts_f1(ma, m_run);
  sts_f1(la, l_run);
  bar_wg(kh);  // the KV head's four warps

  float mq[4], lq[4];
  float4 xo[4];
  {
    const float4 m4 = lds_f4(mra);
    mq[0] = m4.x;
    mq[1] = m4.y;
    mq[2] = m4.z;
    mq[3] = m4.w;
  }
  const float mw = lds_f1(mra + (lane & 3) * 4);
#pragma unroll
  for (int q4 = 0; q4 < 4; ++q4) {
    xo[q4] = lds_f4(xra + q4 * 2 * RW * 64 * 4);
    const float4 l4 = lds_f4(lra + q4 * 16);  // quarter q4's sums of lanes t = 0 .. 3
    lq[q4] = (l4.x + l4.y) + (l4.z + l4.w);
  }
  const float M = fmaxf(fmaxf(mq[0], mq[1]), fmaxf(mq[2], mq[3]));
  const float aw = ex2(mw - (CL ? fmaxf(M, -3.402823466e38f) : M));
  float ll = 0.f, x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int q4 = 0; q4 < 4; ++q4) {
    const float a = __shfl_sync(FULL, aw, (lane & 16) | q4);
    ll += lq[q4] * a;
    x[0] += xo[q4].x * a;
    x[1] += xo[q4].y * a;
    x[2] += xo[q4].z * a;
    x[3] += xo[q4].w * a;
  }
  if constexpr (CL) {
    st_async4(push_o, make_float4(x[0], x[1], x[2], x[3]), bar);
    if ((lane & 15) == 0) st_async2(push_ml, make_float2(M, ll), bar);
    if (warp < nrecv) {
      mbar_wait_phase0(sBar);
      swt_recv_merge(p, sRecv, sXm + warp * RECV_X, vscale, sg,
                     reinterpret_cast<__nv_bfloat162*>(p.out + (static_cast<size_t>(b) * 16 + mrow) * 64));
    }
  } else {
    stg_f4(reinterpret_cast<float*>(po), x[0], x[1], x[2], x[3]);
    if ((lane & 15) == 0) stg_f2(reinterpret_cast<float*>(pml), M, ll);
  }
}

template <int STAGES, bool P1, bool PF = false, bool B1 = false>
__global__ void __launch_bounds__(256, 2) attn_verify_lean_short(const Params p) {
  constexpr float LS_POFF = B1 ? 6.f : POFF;
  constexpr float LS_TAU = B1 ? 2.75f : TAU;
  constexpr int NT = 256, NH = 2, RQ = 64, ROW = 128, SB = TS * ROW * 2;
  static_assert(IR == 2 * STAGES, "the page-index ring holds two rounds of stages");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQp = smem + STAGES * SB + NH * 2 * VT_BYTES;
  uint8_t* sNewp = sQp + NH * RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNewp + 8 * NH * 128);
  const uint32_t sKV = smem_u32(smem), sVt = sKV + STAGES * SB, sQ = sVt + NH * 2 * VT_BYTES;
  const uint32_t sNew = sQ + NH * RQ * 64, sRing = sNew + 8 * NH * 128 + 8 * 32 * 8, sBar = sRing + IR * TS * 4;

  const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, wtid = tid & 127;
  const int kh = __shfl_sync(FULL, tid >> 7, 0), wq = __shfl_sync(FULL, (tid >> 5) & 3, 0);  // warp-uniform
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < STAGES; ++i) mbar_init(sBar + 8 * i, NT);
  }
  const int g = lane >> 2, t = lane & 3;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);  // beside the length
  const float invf = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const Range R = split_range(p, b, split);
  if (R.r0 >= R.r1) {
    pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
    return;
  }
  const int seq = R.seq, r1 = R.r1, n_st = R.n_st, L = p.L, kv_lim = min(r1, seq);
  const bool idx_warp = kh == 0 && wq < 2;  // these 64 threads load the page indices

  const int cf = lane & 7, t0 = 32 * (wq >> 1) + 4 * (wq & 1) + (lane >> 3);
  const uint8_t* gsrc = (kh ? p.v_cache : p.k_cache) + hp * NH * 64 + cf * 16;
  const uint32_t row_bytes = static_cast<uint32_t>(p.Hkv) * 64;
  const uint32_t gdst = sKV + kh * TS * ROW + t0 * ROW + ((cf ^ (t0 & 7)) << 4);
  const uint32_t ring_rd = sRing + ((t0 & 7) * 8 + (t0 >> 3)) * 4, ring_wr = sRing + ((wtid & 7) * 8 + (wtid >> 3)) * 4;
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  const int pshift = p.page_shift, pmask = (1 << pshift) - 1;
  auto load_idx = [&](int st) {
    const int pos = R.r0 + st * TS + wtid;
    if (pos < kv_lim) cp_async4_s(ring_wr + (st & (IR - 1)) * TS * 4, pt + (pos >> pshift));
  };
  auto issue = [&](int st, int slot, bool new_ready) {
    const int base = R.r0 + st * TS;
    const uint4 iv = lds128(ring_rd + (st & (IR - 1)) * TS * 4);
    const uint32_t idx[4] = {iv.x, iv.y, iv.z, iv.w};
    const uint32_t d0 = gdst + slot * SB;
    if (base + TS <= kv_lim) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t row = P1 ? idx[i] : (idx[i] << pshift) + ((base + t0 + 8 * i) & pmask);
        cp_async16_s(d0 + 1024 * i, gsrc + static_cast<size_t>(row) * row_bytes);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int pos = base + t0 + 8 * i;
        if (pos < kv_lim) {
          const uint32_t row = (idx[i] << pshift) + (pos & pmask);
          cp_async16_s(d0 + 1024 * i, gsrc + static_cast<size_t>(row) * row_bytes);
        } else if (pos < r1) {
          if (new_ready) sts128(d0 + 1024 * i, lds128(sNew + (pos - seq) * NH * 128 + kh * NH * 64 + cf * 16));
        } else {
          sts128(d0 + 1024 * i, make_uint4(0u, 0u, 0u, 0u));
        }
      }
    }
  };

  if (idx_warp) {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) load_idx(st);
  }
  cp_commit();
  sts32(sVt + kh * 2 * VT_BYTES + 64 * 64 + 4 * wtid, 0x38383838u);  // E4M3 1.0, V^T rows 64..71,
  sts32(sVt + kh * 2 * VT_BYTES + VT_BYTES + 64 * 64 + 4 * wtid, 0x38383838u);  // both buffers
  rope_table<NT>(p, seq, sCS, invf);  // while the page indices load
  Prep<NT, 8, NH> P;
  if constexpr (PF) {  // the q/k/v loads (registers only) fly while the page indices land
    pdl_wait();
    prep_load<NT, 8, NH>(p, R.r1 > R.seq, b, hp, P);
  }
  cp_wait<0>();
  __syncthreads();  // warpgroup 0's page indices and the RoPE table reach both warpgroups
  auto issue_pre = [&]() {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < n_st) issue(st, st, false);
      if (idx_warp) load_idx(st + STAGES - 1);
      cp_commit();
    }
  };
  if constexpr (!PF) {
    issue_pre();
    pdl_wait();
    prep_load<NT, 8, NH>(p, R.r1 > R.seq, b, hp, P);
  } else {
    issue_pre();
  }
  prep_compute<NT, 8, RQ, false, NH, true>(p, R, b, hp, P, sQp, sNewp, sCS, kscale, vscale);
  __syncthreads();
  fixup_new<NT, STAGES, NH>(p, R, smem, sNewp);
  fence_async_smem();
  // No CTA barrier here: every reader of sQ and of the fixed-up stage slots waits on a stage mbarrier that each
  // thread arrives on after its own writes and proxy fence (release / acquire), as for the V^T rows below.
  cp_wait<STAGES - 2>();
  fence_async_smem();
  mbar_arrive(sBar);  // stage 0: this thread's rows (and its sQ / fix-up writes) landed

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  const uint64_t dq = desc_s(sQ + kh * RQ * 64, 2, 512), dk = desc_s(sKV + 64 * kh, 1, 8 * ROW);
  const uint64_t dv = desc_s(sVt + kh * 2 * VT_BYTES, 2, 512);  // buffer 1 adds VT_BYTES >> 4
  const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8
  const uint32_t vsrc = sKV + TS * ROW + lane * ROW + (((4 * kh + wq) ^ (lane & 7)) << 4);
  const uint32_t vdst = sVt + kh * 2 * VT_BYTES + (16 * wq + 2 * g) * 64 + 4 * t + ((g & 3) << 4);
  uint32_t pa[2][4] = {};  // P of the stage whose P V is in flight
  float mA = -INFINITY, mB = -INFINITY;
  float o[9][4], s[8][4];
#pragma unroll
  for (int dn = 0; dn < 9; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] = 0.f;
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[dn][e] = 0.f;

  for (int sb = 0; sb < n_st; sb += STAGES) {
#pragma unroll
    for (int k = 0; k < STAGES; ++k) {
      const int st = sb + k;
      if (st >= n_st) break;
      mbar_wait(sBar + 8 * k, (st / STAGES) & 1);  // stage st landed everywhere; slot st - 1 is free
      if (B1 && st == 0) pdl_trigger();  // after this grid's qkv wait (above), as the board's part16 path
      const int base = R.r0 + st * TS;

      fence_regs(s);
      wg_fence();
      wgmma_e4m3_ss_64x64(s, dq, dk + k * (SB >> 4), 0);
      wgmma_e4m3_ss_64x64(s, dq + 2, dk + k * (SB >> 4) + 2, 1);
      wg_commit();
      if (st + STAGES - 1 < n_st) issue(st + STAGES - 1, (k + STAGES - 1) % STAGES, true);
      if (idx_warp) load_idx(st + 2 * (STAGES - 1));
      cp_commit();

      uint32_t vt[2][4];  // this thread's V^T words: dims 16 wq + 2 g (even) and + 1 (odd)
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        uint32_t r[4];
        ldsm_x4_t_s(r, vsrc + k * SB + kb * 32 * ROW);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          vt[kb][2 * half] = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
          vt[kb][2 * half + 1] = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        }
      }
      auto store_vt = [&]() {
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const uint32_t a = (vdst + (k & 1) * VT_BYTES) ^ ((2 * kb + half) << 4);
            sts32(a, vt[kb][2 * half]);
            sts32(a + 64, vt[kb][2 * half + 1]);
          }
      };
      store_vt();

      wg_wait<0>();  // this stage's Q K^T and the previous stage's P V
      fence_regs(s);
      fence_regs(o);
      keep_live(pa[0]);
      keep_live(pa[1]);
      if (!((base + TS <= r1) && (base + TS - 1 <= seq))) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = base + 8 * nt + 2 * t + (e & 1);
            if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, 0)) s[nt][e] = -INFINITY;
          }
      }
      float ra[8], rb[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ra[nt] = fmaxf(s[nt][0], s[nt][1]);
        rb[nt] = fmaxf(s[nt][2], s[nt][3]);
      }
#pragma unroll
      for (int w = 4; w; w >>= 1)
#pragma unroll
        for (int nt = 0; nt < w; ++nt) {
          ra[nt] = fmaxf(ra[nt], ra[nt + w]);
          rb[nt] = fmaxf(rb[nt], rb[nt + w]);
        }
      float xA = ra[0], xB = rb[0];
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
      const float tA = xA * cl2, tB = xB * cl2;
      const bool upA = tA > mA + LS_TAU, upB = tB > mB + LS_TAU;
      if (__any_sync(FULL, upA || upB)) {
        const float cA = upA ? ex2(mA - tA) : 1.f, cB = upB ? ex2(mB - tB) : 1.f;
        mA = upA ? tA : mA;
        mB = upB ? tB : mB;
#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
          o[dn][0] *= cA;
          o[dn][1] *= cA;
          o[dn][2] *= cB;
          o[dn][3] *= cB;
        }
      }
      const float c8 = 8.f * cl2;
      const float oA = 8.f * (LS_POFF - (mA == -INFINITY ? 0.f : mA)) + 56.f;
      const float oB = 8.f * (LS_POFF - (mB == -INFINITY ? 0.f : mB)) + 56.f;
      uint32_t eA[8], eB[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        eA[nt] = e4m3_ex2_f(fmaf(s[nt][0], c8, oA), fmaf(s[nt][1], c8, oA));
        eB[nt] = e4m3_ex2_f(fmaf(s[nt][2], c8, oB), fmaf(s[nt][3], c8, oB));
      }
      static_assert(STAGES % 2 == 0, "V^T buffers alternate with the unrolled stage slot");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        pa[ks][0] = e4m3_pack4_h(eA[4 * ks], eA[4 * ks + 1]);
        pa[ks][1] = e4m3_pack4_h(eB[4 * ks], eB[4 * ks + 1]);
        pa[ks][2] = e4m3_pack4_h(eA[4 * ks + 2], eA[4 * ks + 3]);
        pa[ks][3] = e4m3_pack4_h(eB[4 * ks + 2], eB[4 * ks + 3]);
      }
      {
        const bool arr = st + 1 < n_st;  // done with slot k; this thread's share of stage st + 1 landed
        if (arr) cp_wait<STAGES - 2>();
        fence_async_smem();  // this thread's V^T stores (and landed rows) for the async proxy
        if (arr) mbar_arrive(sBar + 8 * ((k + 1) % STAGES));
      }
      bar_wg(kh);  // this head's V^T complete and fenced for the async proxy
      fence_regs(o);
      wg_fence();
      wgmma_e4m3_64x72(o, pa[0], dv + (k & 1) * (VT_BYTES >> 4));
      wgmma_e4m3_64x72(o, pa[1], dv + (k & 1) * (VT_BYTES >> 4) + 2);
      wg_commit();
    }
  }
  wg_wait<0>();
  fence_regs(o);
  keep_live(pa[0]);
  keep_live(pa[1]);
  cp_wait<0>();
  if constexpr (!B1) pdl_trigger();  // the combine (or the o projection) launches once every CTA has left its stage loop

  const int h = (NH * hp + kh) * 8 + g;
  if constexpr (B1) {
    const uint32_t stg = sVt + kh * 2 * VT_BYTES;
    bar_wg(kh);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int j = half ? jB : jA;
      if (j >= L) continue;
      const float mm = half ? mB : mA, ll = half ? o[8][2] : o[8][0];
      const bool any = ll > 0.f;
      const float inv = any ? __fdividef(1.f, ll) : 0.f;
      const uint32_t rowa = stg + (g * L + j) * 128 + 4 * t;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        sts32(rowa + ((dn ^ g) << 4), pack_f16(o[dn][2 * half] * inv, o[dn][2 * half + 1] * inv));
      if (t == 0)
        p.part_ml[((static_cast<size_t>(b) * p.Hq + h) * L + j) * p.nsplit + split] = any ? mm + __log2f(ll) : -INFINITY;
    }
    bar_wg(kh);
    uint4* dst = reinterpret_cast<uint4*>(p.part_o) +
                 ((static_cast<size_t>(b) * p.nsplit + split) * p.Hq + (NH * hp + kh) * 8) * L * 8;
    for (int c = wtid; c < 64 * L; c += 128) {
      const int r = c >> 3;
      dst[c] = lds128(stg + r * 128 + (((c & 7) ^ (r / L)) << 4));
    }
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int j = half ? jB : jA;
    if (j >= L) continue;
    const float mm = half ? mB : mA, ll = half ? o[8][2] : o[8][0];
    if (p.nsplit == 1) {
      const float inv = vscale / ll;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        x[2 * dn] = bf16f(o[dn][2 * half] * inv);  // bf16f: SGLang reshapes the attention output to BF16 before the norm
        x[2 * dn + 1] = bf16f(o[dn][2 * half + 1] * inv);  // bf16f
        ss += x[2 * dn] * x[2 * dn] + x[2 * dn + 1] * x[2 * dn + 1];
      }
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat16* gp = p.qkv + static_cast<size_t>(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64;
      __nv_bfloat16* op = p.out + (static_cast<size_t>(b * L + j) * p.Hq + h) * 64;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        const __nv_bfloat162 g2 = __ldcg(reinterpret_cast<const __nv_bfloat162*>(gp + 8 * dn + 2 * t));
        __nv_bfloat162 r2;
        r2.x = __float2bfloat16(x[2 * dn] * rr / (1.f + __expf(-__low2float(g2))));
        r2.y = __float2bfloat16(x[2 * dn + 1] * rr / (1.f + __expf(-__high2float(g2))));
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * dn + 2 * t) = r2;
      }
    } else {
      const size_t slot = ((static_cast<size_t>(b) * p.Hq + h) * L + j) * p.nsplit + split;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *reinterpret_cast<float2*>(p.part_o + slot * 64 + 8 * dn + 2 * t) =
            make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
      if (t == 0) {
        p.part_ml[slot * 2] = mm;
        p.part_ml[slot * 2 + 1] = ll;
      }
    }
  }
}

constexpr int NVT = 3;  // V^T buffers per warpgroup

template <int STAGES, bool P1>
__global__ void __launch_bounds__(256, 2) attn_verify_lean(const Params p) {
  constexpr int NT = 256, NH = 2, RQ = 64, ROW = 128, SB = TS * ROW * 2;
  static_assert(IR == 2 * STAGES, "the page-index ring holds two rounds of stages");
  static_assert(STAGES % 2 == 0, "P register sets alternate with the unrolled stage slot");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQp = smem + STAGES * SB + NH * NVT * VT_BYTES;
  uint8_t* sNewp = sQp + NH * RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNewp + 8 * NH * 128);
  const uint32_t sKV = smem_u32(smem), sVt = sKV + STAGES * SB, sQ = sVt + NH * NVT * VT_BYTES;
  const uint32_t sNew = sQ + NH * RQ * 64, sRing = sNew + 8 * NH * 128 + 8 * 32 * 8, sBar = sRing + IR * TS * 4;

  const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, wtid = tid & 127;
  const int kh = __shfl_sync(FULL, tid >> 7, 0), wq = __shfl_sync(FULL, (tid >> 5) & 3, 0);  // warp-uniform
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < STAGES; ++i) mbar_init(sBar + 8 * i, NT);
  }
  const int g = lane >> 2, t = lane & 3;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);  // beside the length
  const float invf = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const Range R = split_range(p, b, split);
  if (R.r0 >= R.r1) {
    pdl_wait();  // the grid (which the merge and o projection wait on) completes after qkv
    return;
  }
  const int seq = R.seq, r1 = R.r1, n_st = R.n_st, L = p.L, kv_lim = min(r1, seq);
  const bool idx_warp = kh == 0 && wq < 2;  // these 64 threads load the page indices

  const int cf = lane & 7, t0 = 32 * (wq >> 1) + 4 * (wq & 1) + (lane >> 3);
  uint64_t gsrc = reinterpret_cast<uint64_t>(kh ? p.v_cache : p.k_cache) + hp * NH * 64 + cf * 16;
  asm("" : "+l"(gsrc));
  const uint32_t row_bytes = static_cast<uint32_t>(p.Hkv) * 64;
  const uint32_t gdst = sKV + kh * TS * ROW + t0 * ROW + ((cf ^ (t0 & 7)) << 4);
  const uint32_t ring_rd = sRing + ((t0 & 7) * 8 + (t0 >> 3)) * 4, ring_wr = sRing + ((wtid & 7) * 8 + (wtid >> 3)) * 4;
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  const int pshift = p.page_shift, pmask = (1 << pshift) - 1;
  const int* ptw = pt + (R.r0 + wtid);
  const int lim_w = kv_lim - R.r0 - wtid;
  auto load_idx = [&](int st) {
    if (st * TS < lim_w)
      cp_async4_s(ring_wr + (st & (IR - 1)) * TS * 4, P1 ? ptw + st * TS : pt + ((R.r0 + st * TS + wtid) >> pshift));
  };
  const int n_full = max(kv_lim - R.r0, 0) / TS;
  auto issue = [&](int st, int slot, bool new_ready) {
    const int base = R.r0 + st * TS;
    const uint32_t d0 = gdst + slot * SB;
    if (st < n_full) {
      const uint4 iv = lds128(ring_rd + (st & (IR - 1)) * TS * 4);
      const uint32_t idx[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t row = P1 ? idx[i] : (idx[i] << pshift) + ((base + t0 + 8 * i) & pmask);
        cp_async16_s(d0 + 1024 * i, reinterpret_cast<const void*>(mad_wide(row, row_bytes, gsrc)));
      }
    } else if (st < n_st) {
      const uint4 iv = lds128(ring_rd + (st & (IR - 1)) * TS * 4);
      const uint32_t idx[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int pos = base + t0 + 8 * i;
        if (pos < kv_lim) {
          const uint32_t row = (idx[i] << pshift) + (pos & pmask);
          cp_async16_s(d0 + 1024 * i, reinterpret_cast<const void*>(mad_wide(row, row_bytes, gsrc)));
        } else if (pos < r1) {
          if (new_ready) sts128(d0 + 1024 * i, lds128(sNew + (pos - seq) * NH * 128 + kh * NH * 64 + cf * 16));
        } else {
          sts128(d0 + 1024 * i, make_uint4(0u, 0u, 0u, 0u));
        }
      }
    }
  };

  if (idx_warp) {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) load_idx(st);
  }
  cp_commit();
  const uint32_t vt0 = sVt + kh * NVT * VT_BYTES;
#pragma unroll
  for (int i = 0; i < NVT; ++i) sts32(vt0 + i * VT_BYTES + 64 * 64 + 4 * wtid, 0x38383838u);  // E4M3 1.0, rows 64..71
  sts128(vt0 + 2 * VT_BYTES + 32 * wtid, make_uint4(0u, 0u, 0u, 0u));
  sts128(vt0 + 2 * VT_BYTES + 32 * wtid + 16, make_uint4(0u, 0u, 0u, 0u));
  rope_table<NT>(p, seq, sCS, invf);  // while the page indices load
  cp_wait<0>();
  __syncthreads();  // warpgroup 0's page indices and the RoPE table reach both warpgroups
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    issue(st, st, false);
    if (idx_warp) load_idx(st + STAGES - 1);
    cp_commit();
  }
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_decode)
  Prep<NT, 8, NH> P;
  prep_load<NT, 8, NH>(p, R.r1 > R.seq, b, hp, P);
  prep_compute<NT, 8, RQ, false, NH, true>(p, R, b, hp, P, sQp, sNewp, sCS, kscale, vscale);
  __syncthreads();
  fixup_new<NT, STAGES, NH>(p, R, smem, sNewp);
  fence_async_smem();
  __syncthreads();
  cp_wait<STAGES - 2>();
  fence_async_smem();
  mbar_arrive(sBar);  // stage 0: this thread's rows landed

  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  const uint64_t dq = desc_s(sQ + kh * RQ * 64, 2, 512), dk = desc_s(sKV + 64 * kh, 1, 8 * ROW);
  const uint64_t dv = desc_s(vt0, 2, 512);  // buffer i adds i * VT_BYTES >> 4
  const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8
  const uint32_t vsrc = sKV + TS * ROW + lane * ROW + (((4 * kh + wq) ^ (lane & 7)) << 4);
  const uint32_t vdst = vt0 + (16 * wq + 2 * g) * 64 + 4 * t + ((g & 3) << 4);
  uint32_t pa[2][2][4] = {};  // P by stage parity, then k-step
  uint32_t vb = 0, vbp = 2 * VT_BYTES;  // V^T buffer offsets of stages st and st - 1
  float hA = -INFINITY, hB = -INFINITY, oA = POFF, oB = POFF;
  float o[9][4];
#pragma unroll
  for (int dn = 0; dn < 9; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] = 0.f;
  const int n_nomask = max(min(r1, seq + 1) - R.r0, 0) / TS;

  uint32_t par = 0;  // mbarrier phase parity of the current round of STAGES stages
  for (int sb = 0; sb < n_st; sb += STAGES, par ^= 1) {
#pragma unroll
    for (int k = 0; k < STAGES; ++k) {
      const int st = sb + k;
      if (st >= n_st) break;
      mbar_wait(sBar + 8 * k, par);
      const int base = R.r0 + st * TS;
      const int pp = (k + 1) & 1;  // parity of stage st - 1

      float s[8][4];
      wg_fence();
      wgmma_e4m3_ss_64x64(s, dq, dk + k * (SB >> 4), 0);
      wgmma_e4m3_ss_64x64(s, dq + 2, dk + k * (SB >> 4) + 2, 1);
      wg_commit();
      issue(st + STAGES - 1, (k + STAGES - 1) % STAGES, true);
      if (idx_warp) load_idx(st + 2 * (STAGES - 1));
      cp_commit();
      uint32_t vt[2][4];  // this thread's V^T words: dims 16 wq + 2 g (even) and + 1 (odd)
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        uint32_t r[4];
        ldsm_x4_t_s(r, vsrc + k * SB + kb * 32 * ROW);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          vt[kb][2 * half] = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
          vt[kb][2 * half + 1] = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        }
      }
      wg_wait<0>();  // Q K^T(st): this thread is done with slot k
      fence_regs(s);
      wg_fence();
      wgmma_e4m3_64x72(o, pa[pp][0], dv + (vbp >> 4));
      wgmma_e4m3_64x72(o, pa[pp][1], dv + (vbp >> 4) + 2);
      wg_commit();
      if (st >= n_nomask) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = base + 8 * nt + 2 * t + (e & 1);
            if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, 0)) s[nt][e] = -INFINITY;
          }
      }
      float ra[8], rb[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ra[nt] = fmaxf(s[nt][0], s[nt][1]);
        rb[nt] = fmaxf(s[nt][2], s[nt][3]);
      }
#pragma unroll
      for (int w = 4; w; w >>= 1)
#pragma unroll
        for (int nt = 0; nt < w; ++nt) {
          ra[nt] = fmaxf(ra[nt], ra[nt + w]);
          rb[nt] = fmaxf(rb[nt], rb[nt + w]);
        }
      float xA = ra[0], xB = rb[0];
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
      const float tA = xA * cl2, tB = xB * cl2;
      const bool upA = tA > hA, upB = tB > hB;
      const bool up = __any_sync(FULL, upA || upB);
      float cA, cB;  // set and read only when up
      if (up) {
        cA = upA ? ex2((hA - TAU) - tA) : 1.f;
        cB = upB ? ex2((hB - TAU) - tB) : 1.f;
        hA = upA ? tA + TAU : hA;
        hB = upB ? tB + TAU : hB;
        oA = upA ? POFF - tA : oA;
        oB = upB ? POFF - tB : oB;
      }
#pragma unroll
      for (int kb = 0; kb < 2; ++kb)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const uint32_t a = (vdst + vb) ^ ((2 * kb + half) << 4);
          sts32(a, vt[kb][2 * half]);
          sts32(a + 64, vt[kb][2 * half + 1]);
        }
      if (st + 1 < n_st) cp_wait<STAGES - 2>();  // this thread's share of stage st + 1 landed
      fence_async_smem();
      if (st + 1 < n_st) mbar_arrive(sBar + 8 * ((k + 1) % STAGES));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
        s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
        s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
        s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
      }
      uint32_t (&pc)[2][4] = pa[k & 1];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        pc[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
        pc[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
        pc[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
        pc[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
      }
      keep_live(pc[0]);  // the exponentials and packing stay ahead of the wait
      keep_live(pc[1]);
      wg_wait<0>();  // P V(st - 1): O and its P are free
      fence_regs(o);
      keep_live(pa[pp][0]);
      keep_live(pa[pp][1]);
      if (up) {
#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
          o[dn][0] *= cA;
          o[dn][1] *= cA;
          o[dn][2] *= cB;
          o[dn][3] *= cB;
        }
      }
      vbp = vb;
      vb = vb == (NVT - 1) * VT_BYTES ? 0 : vb + VT_BYTES;
    }
  }
  bar_wg(kh);
  wg_fence();
  if ((n_st - 1) & 1) {
    wgmma_e4m3_64x72(o, pa[1][0], dv + (vbp >> 4));
    wgmma_e4m3_64x72(o, pa[1][1], dv + (vbp >> 4) + 2);
  } else {
    wgmma_e4m3_64x72(o, pa[0][0], dv + (vbp >> 4));
    wgmma_e4m3_64x72(o, pa[0][1], dv + (vbp >> 4) + 2);
  }
  wg_commit();
  wg_wait<0>();
  fence_regs(o);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    keep_live(pa[i][0]);
    keep_live(pa[i][1]);
  }
  cp_wait<0>();

  const int h = (NH * hp + kh) * 8 + g;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int j = half ? jB : jA;
    if (j >= L) continue;
    const float mm = (half ? hB : hA) - TAU, ll = half ? o[8][2] : o[8][0];
    if (p.nsplit == 1) {
      const float inv = vscale / ll;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        x[2 * dn] = bf16f(o[dn][2 * half] * inv);  // bf16f: SGLang reshapes the attention output to BF16 before the norm
        x[2 * dn + 1] = bf16f(o[dn][2 * half + 1] * inv);  // bf16f
        ss += x[2 * dn] * x[2 * dn] + x[2 * dn + 1] * x[2 * dn + 1];
      }
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat16* gp = p.qkv + static_cast<size_t>(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64;
      __nv_bfloat16* op = p.out + (static_cast<size_t>(b * L + j) * p.Hq + h) * 64;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        const __nv_bfloat162 g2 = __ldcg(reinterpret_cast<const __nv_bfloat162*>(gp + 8 * dn + 2 * t));
        __nv_bfloat162 r2;
        r2.x = __float2bfloat16(x[2 * dn] * rr / (1.f + __expf(-__low2float(g2))));
        r2.y = __float2bfloat16(x[2 * dn + 1] * rr / (1.f + __expf(-__high2float(g2))));
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * dn + 2 * t) = r2;
      }
    } else {
      const size_t slot = ((static_cast<size_t>(b) * p.Hq + h) * L + j) * p.nsplit + split;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *reinterpret_cast<float2*>(p.part_o + slot * 64 + 8 * dn + 2 * t) =
            make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
      if (t == 0) {
        p.part_ml[slot * 2] = mm;
        p.part_ml[slot * 2 + 1] = ll;
      }
    }
  }
}

constexpr int SEG_PLAN_BYTES = 16 + 32 * 32;
constexpr int SEG_WF = 33, SEG_WS = 32;  // segwf33 (t-1026): 1.03, the co-resident fast:slow rate ratio the c74 segmarks census measured (1.31 before segh)
constexpr int SEG_CTR = 3840, SEG_SMS = 160, SEG_NONE = 0x7fffffff;
constexpr int SEGH_MAX_UNITS = 32;  // = seg_ok's unit cap: every seg launch runs attn_verify_seg<., true> (segh)
constexpr long long SEG_SPIN = 8000;  // clock cycles (~4 us) a CTA waits for its SM partner
__device__ __forceinline__ int ld_relaxed(const int* ptr) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
__device__ __forceinline__ bool seg_fast(const Params& p) {
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (sm >= SEG_SMS) return true;
  int* reg = p.counters + SEG_CTR + sm;
  const int me = static_cast<int>(blockIdx.x) + 1;
  int other = atomicExch(reg, me);
  if (other == 0) {
    const long long t0 = clock64();
    do {
      other = ld_relaxed(reg);
    } while (other == me && clock64() - t0 < SEG_SPIN);
    if (other == me) {
      const int o = atomicCAS(reg, me, SEG_NONE);
      other = o == me ? SEG_NONE : o;
    }
  }
  return other == SEG_NONE || me < other;
}
__device__ __forceinline__ int lds32v(uint32_t addr) {
  int v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ int lds32u(uint32_t addr) { return __shfl_sync(FULL, lds32v(addr), 0); }
__device__ __forceinline__ float ldg_f32v(const float* ptr) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void mbar_inval(uint32_t bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ int seg_len(const Params& p) {
  const int lane = threadIdx.x & 31, hpairs = p.Hkv / 2;
  return lane < p.batch * hpairs ? __ldg(p.seq_lens + lane / hpairs) : 0;
}
struct SegUnits {
  int S, O;
  long long V;
};
__device__ __forceinline__ SegUnits seg_units(const Params& p, int seq) {
  const int lane = threadIdx.x & 31;
  const bool on = lane < p.batch * (p.Hkv / 2);
  SegUnits s;
  s.S = on ? (seq + p.L + TS - 1) / TS : 0;
  const int len = on ? s.S + p.seg_gap : 0;
  int incl = len;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, incl, o);
    if (lane >= o) incl += y;
  }
  s.O = incl - len;
  s.V = __shfl_sync(FULL, incl, 31) - p.seg_gap;
  return s;
}
template <int WF, int WS>
__device__ __forceinline__ int seg_cta_at(long long t, long long V, int F, int G) {
  const long long W = static_cast<long long>(WF) * F + WS * (G - F);
  const long long K = ((t + 1) * W - 1) / V;
  const long long c = K < static_cast<long long>(WF) * F ? K / WF : F + (K - static_cast<long long>(WF) * F) / WS;
  return static_cast<int>(min(c, static_cast<long long>(G - 1)));
}
template <int WF, int WS>
__device__ __forceinline__ void seg_plan(const Params& p, uint32_t sSeg, int vid = 0) {
  const int lane = threadIdx.x & 31, hpairs = p.Hkv / 2, U = p.batch * hpairs;
  const int G = gridDim.x, F = min(p.seg, G);
  const bool on = lane < U;
  const int seq = seg_len(p);  // in flight while the CTA registers
  int c = 0;
  if constexpr (WF == WS) {
    c = vid;
  } else {
    if (lane == 0) {
      int* ctr = p.counters + SEG_CTR;
      c = seg_fast(p) ? atomicAdd(ctr + SEG_SMS, 1) : G - 1 - atomicAdd(ctr + SEG_SMS + 1, 1);
    }
    c = __shfl_sync(FULL, c, 0);
  }
  const SegUnits su = seg_units(p, seq);
  const int S = su.S, O = su.O;
  const long long V = su.V;
  const long long W = static_cast<long long>(WF) * F + WS * (G - F);
  const long long w0 = static_cast<long long>(WF) * min(c, F) + WS * max(c - F, 0);
  const long long w1 = w0 + (c < F ? WF : WS);
  const int A0 = static_cast<int>(V * w0 / W), A1 = static_cast<int>(V * w1 / W);
  const int lo = max(A0, O), hi = min(A1, O + S);
  const bool part = on && lo < hi;
  const bool empty = on && A0 == A1 && O < A0 && A0 < O + S;
  const unsigned m = __ballot_sync(FULL, part || empty);
  if (part || empty) {
    const uint32_t e = sSeg + 16 + 32 * __popc(m & ((1u << lane) - 1u));
    sts32(e, lane / hpairs);
    sts32(e + 4, lane % hpairs);
    sts32(e + 8, seq);
    sts32(e + 12, part ? (lo - O) * TS : 0);
    sts32(e + 16, part ? min(seq + p.L, (hi - O) * TS) : 0);
    sts32(e + 20, c + lane);
  }
  if (lane == 0) {
    sts32(sSeg, __popc(m));
    sts32(sSeg + 4, 0);
    sts32(sSeg + 8, c);
  }
}

template <int STAGES, bool H = false>  // H: t-1069 segh, the scores stay packed FP16 and P is built MUFU-free
__global__ void __launch_bounds__(256, 2) attn_verify_seg(const Params p) {
  constexpr int NT = 256, NH = 2, RQ = 64, ROW = 128, SB = TS * ROW * 2;
  static_assert(IR == 2 * STAGES, "the page-index ring holds two rounds of stages");
  static_assert(STAGES % 2 == 0, "P register sets alternate with the unrolled stage slot");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQp = smem + STAGES * SB + NH * NVT * VT_BYTES;
  uint8_t* sNewp = sQp + NH * RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNewp + 8 * NH * 128);
  const uint32_t sKV = smem_u32(smem), sVt = sKV + STAGES * SB, sQ = sVt + NH * NVT * VT_BYTES;
  const uint32_t sNew = sQ + NH * RQ * 64, sRing = sNew + 8 * NH * 128 + 8 * 32 * 8, sBar = sRing + IR * TS * 4;
  const uint32_t sSeg = sBar + STAGES * 8;

  if (threadIdx.x < 32) seg_plan<SEG_WF, SEG_WS>(p, sSeg);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < STAGES; ++i) mbar_init(sBar + 8 * i, NT);
  }
  __syncthreads();  // the plan and the barriers
  for (;;) {
    const int si = lds32u(sSeg + 4);
    if (si >= lds32u(sSeg)) break;
    const int tid = threadIdx.x, lane = tid & 31, wtid = tid & 127;
    const int kh = __shfl_sync(FULL, tid >> 7, 0), wq = __shfl_sync(FULL, (tid >> 5) & 3, 0);  // warp-uniform
    const int g = lane >> 2, t = lane & 3;
    const uint32_t ent = sSeg + 16 + 32 * si;
    const int b = lds32u(ent), hp = lds32u(ent + 4);
    Range R;
    R.seq = lds32u(ent + 8);
    R.r0 = lds32u(ent + 12);
    R.r1 = lds32u(ent + 16);
    R.n_st = max(R.r1 - R.r0, 0) / TS + ((R.r1 - R.r0) % TS > 0);
    if (R.r0 >= R.r1) {
      pdl_wait();  // the partials may reuse memory a predecessor still reads
      const int col = lds32u(ent + 20);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * wq + half;
        if (j >= p.L) continue;
        const size_t slot = static_cast<size_t>((8 * kh + g) * p.L + j) * p.nsplit + col;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn)
          *reinterpret_cast<float2*>(p.part_o + slot * 64 + 8 * dn + 2 * t) = make_float2(0.f, 0.f);
        if (t == 0) {
          p.part_ml[slot * 2] = -INFINITY;
          p.part_ml[slot * 2 + 1] = 0.f;
        }
      }
    } else {
      const float kscale = __shfl_sync(FULL, ldg_f32v(p.k_scale), 0), vscale = __shfl_sync(FULL, ldg_f32v(p.v_scale), 0);
      const float invf = p.rope ? ldg_f32v(p.inv_freq + (tid & 31)) : 0.f;
      const int seq = R.seq, r1 = R.r1, n_st = R.n_st, L = p.L, kv_lim = min(r1, seq);
      const bool idx_warp = kh == 0 && wq < 2;  // these 64 threads load the page indices

      const int cf = lane & 7, t0 = 32 * (wq >> 1) + 4 * (wq & 1) + (lane >> 3);
      uint64_t gsrc = reinterpret_cast<uint64_t>(kh ? p.v_cache : p.k_cache) + hp * NH * 64 + cf * 16;
      asm("" : "+l"(gsrc));
      const uint32_t row_bytes = static_cast<uint32_t>(p.Hkv) * 64;
      const uint32_t gdst = sKV + kh * TS * ROW + t0 * ROW + ((cf ^ (t0 & 7)) << 4);
      const uint32_t ring_rd = sRing + ((t0 & 7) * 8 + (t0 >> 3)) * 4, ring_wr = sRing + ((wtid & 7) * 8 + (wtid >> 3)) * 4;
      const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
      const int* ptw = pt + (R.r0 + wtid);
      const int lim_w = kv_lim - R.r0 - wtid;
      auto load_idx = [&](int st) {
        if (st * TS < lim_w) cp_async4_s(ring_wr + (st & (IR - 1)) * TS * 4, ptw + st * TS);
      };
      const int n_full = max(kv_lim - R.r0, 0) / TS;
      auto issue = [&](int st, int slot, bool new_ready) {
        const int base = R.r0 + st * TS;
        const uint32_t d0 = gdst + slot * SB;
        if (st < n_full) {
          const uint4 iv = lds128(ring_rd + (st & (IR - 1)) * TS * 4);
          const uint32_t idx[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
          for (int i = 0; i < 4; ++i)
            cp_async16_s(d0 + 1024 * i, reinterpret_cast<const void*>(mad_wide(idx[i], row_bytes, gsrc)));
        } else if (st < n_st) {
          const uint4 iv = lds128(ring_rd + (st & (IR - 1)) * TS * 4);
          const uint32_t idx[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int pos = base + t0 + 8 * i;
            if (pos < kv_lim) {
              cp_async16_s(d0 + 1024 * i, reinterpret_cast<const void*>(mad_wide(idx[i], row_bytes, gsrc)));
            } else if (pos < r1) {
              if (new_ready) sts128(d0 + 1024 * i, lds128(sNew + (pos - seq) * NH * 128 + kh * NH * 64 + cf * 16));
            } else {
              sts128(d0 + 1024 * i, make_uint4(0u, 0u, 0u, 0u));
            }
          }
        }
      };

      if (idx_warp) {
#pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) load_idx(st);
      }
      cp_commit();
      // vfpe (t-1026): vfprepearly's move, strict at v16s in attn_verify_vf: wait, trigger and prep loads
      // come right after the page-index hop; the stage gathers below still precede prep_compute.
      pdl_wait();
      pdl_trigger();  // dependents launch once qkv has completed (attn_decode)
      Prep<NT, 8, NH> P{};  // zero-initialized: left indeterminate, the segment loop kept P in local memory
      prep_load<NT, 8, NH>(p, R.r1 > R.seq, b, hp, P);
      const uint32_t vt0 = sVt + kh * NVT * VT_BYTES;
#pragma unroll
      for (int i = 0; i < NVT; ++i) sts32(vt0 + i * VT_BYTES + 64 * 64 + 4 * wtid, 0x38383838u);  // E4M3 1.0, rows 64..71
      sts128(vt0 + 2 * VT_BYTES + 32 * wtid, make_uint4(0u, 0u, 0u, 0u));
      sts128(vt0 + 2 * VT_BYTES + 32 * wtid + 16, make_uint4(0u, 0u, 0u, 0u));
      rope_table<NT>(p, seq, sCS, invf);  // while the page indices load
      cp_wait<0>();
      __syncthreads();  // warpgroup 0's page indices and the RoPE table reach both warpgroups
#pragma unroll
      for (int st = 0; st < STAGES - 1; ++st) {
        issue(st, st, false);
        if (idx_warp) load_idx(st + STAGES - 1);
        cp_commit();
      }
      prep_compute<NT, 8, RQ, false, NH, true>(p, R, b, hp, P, sQp, sNewp, sCS, kscale, vscale);
      __syncthreads();
      fixup_new<NT, STAGES, NH>(p, R, smem, sNewp);
      fence_async_smem();
      __syncthreads();
      cp_wait<STAGES - 2>();
      fence_async_smem();
      mbar_arrive(sBar);  // stage 0: this thread's rows landed

      const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
      // H: P = 2^(t - r + MPOFF), t = s * cl2e, r = h - MTAU (a multiple of 1/8). e4m3_ex2_h forms the E4M3 code
      // relu(8 * (t - r + MPOFF) + 56) in FP16 (56 = 8 x exponent bias 7; t <= r + MTAU keeps it <= 126, never
      // NaN 127) while cw is exact. a2 = 8 * cl2 and cw = 8 * (MPOFF - r) + 56 are FP16 words; cw is guaranteed
      // exact for every 1/8-grid r in [-242, 270] (log2 units); outside it cw may round, allowing code 127 = NaN.
      const uint32_t a2 = f16x2_splat(8.f * cl2);
      const float cl2e = f16_lo(a2) * 0.125f;
      const uint64_t dq = desc_s(sQ + kh * RQ * 64, 2, 512), dk = desc_s(sKV + 64 * kh, 1, 8 * ROW);
      const uint64_t dv = desc_s(vt0, 2, 512);  // buffer i adds i * VT_BYTES >> 4
      const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8
      const uint32_t vsrc = sKV + TS * ROW + lane * ROW + (((4 * kh + wq) ^ (lane & 7)) << 4);
      const uint32_t vdst = vt0 + (16 * wq + 2 * g) * 64 + 4 * t + ((g & 3) << 4);
      uint32_t pa[2][2][4] = {};  // P by stage parity, then k-step
      uint32_t vb = 0, vbp = 2 * VT_BYTES;  // V^T buffer offsets of stages st and st - 1
      float hA = -INFINITY, hB = -INFINITY, oA = POFF, oB = POFF;
      uint32_t cwA = f16x2_splat(8.f * MPOFF + 56.f), cwB = cwA;
      float o[9][4];
#pragma unroll
      for (int dn = 0; dn < 9; ++dn)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[dn][e] = 0.f;
      const int n_nomask = max(min(r1, seq + 1) - R.r0, 0) / TS;

      uint32_t par = 0;  // mbarrier phase parity of the current round of STAGES stages
      for (int sb = 0; sb < n_st; sb += STAGES, par ^= 1) {
#pragma unroll
        for (int k = 0; k < STAGES; ++k) {
          const int st = sb + k;
          if (st >= n_st) break;
          mbar_wait(sBar + 8 * k, par);
          const int base = R.r0 + st * TS;
          const int pp = (k + 1) & 1;  // parity of stage st - 1

          std::conditional_t<H, uint32_t[8][2], float[8][4]> s;  // H: packed FP16, [nt][0] row g, [nt][1] row g + 8
          wg_fence();
          if constexpr (H) {
            wgmma_e4m3_ss_64x64_h(s, dq, dk + k * (SB >> 4), 0);
            wgmma_e4m3_ss_64x64_h(s, dq + 2, dk + k * (SB >> 4) + 2, 1);
          } else {
            wgmma_e4m3_ss_64x64(s, dq, dk + k * (SB >> 4), 0);
            wgmma_e4m3_ss_64x64(s, dq + 2, dk + k * (SB >> 4) + 2, 1);
          }
          wg_commit();
          issue(st + STAGES - 1, (k + STAGES - 1) % STAGES, true);
          if (idx_warp) load_idx(st + 2 * (STAGES - 1));
          cp_commit();
          uint32_t vt[2][4];
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            uint32_t r[4];
            ldsm_x4_t_s(r, vsrc + k * SB + kb * 32 * ROW);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              vt[kb][2 * half] = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
              vt[kb][2 * half + 1] = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
            }
          }
          wg_wait<0>();
          fence_regs(s);
          wg_fence();
          wgmma_e4m3_64x72(o, pa[pp][0], dv + (vbp >> 4));
          wgmma_e4m3_64x72(o, pa[pp][1], dv + (vbp >> 4) + 2);
          wg_commit();
          if (st >= n_nomask) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const int pos = base + 8 * nt + 2 * t + (e & 1);
                if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, 0)) {
                  if constexpr (H)
                    s[nt][e >> 1] = (e & 1) ? (s[nt][e >> 1] & 0xffffu) | 0xfc000000u : (s[nt][e >> 1] & 0xffff0000u) | 0xfc00u;
                  else
                    s[nt][e] = -INFINITY;
                }
              }
          }
          float tA, tB;
          if constexpr (H) {
            uint32_t ha[4], hb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              ha[nt] = hmax2(s[nt][0], s[nt + 4][0]);
              hb[nt] = hmax2(s[nt][1], s[nt + 4][1]);
            }
            ha[0] = hmax2(hmax2(ha[0], ha[2]), hmax2(ha[1], ha[3]));
            hb[0] = hmax2(hmax2(hb[0], hb[2]), hmax2(hb[1], hb[3]));
            uint32_t m2 = hmax2(__byte_perm(ha[0], hb[0], 0x5410), __byte_perm(ha[0], hb[0], 0x7632));
            m2 = hmax2(m2, __shfl_xor_sync(FULL, m2, 1));
            m2 = hmax2(m2, __shfl_xor_sync(FULL, m2, 2));
            tA = f16_lo(m2) * cl2e;
            tB = f16_hi(m2) * cl2e;
          } else {
            float ra[8], rb[8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              ra[nt] = fmaxf(s[nt][0], s[nt][1]);
              rb[nt] = fmaxf(s[nt][2], s[nt][3]);
            }
#pragma unroll
            for (int w = 4; w; w >>= 1)
#pragma unroll
              for (int nt = 0; nt < w; ++nt) {
                ra[nt] = fmaxf(ra[nt], ra[nt + w]);
                rb[nt] = fmaxf(rb[nt], rb[nt + w]);
              }
            float xA = ra[0], xB = rb[0];
            xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
            xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
            xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
            xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
            tA = xA * cl2;
            tB = xB * cl2;
          }
          const bool upA = tA > hA, upB = tB > hB;
          const bool up = __any_sync(FULL, upA || upB);
          float cA, cB;  // set and read only when up
          if (up) {
            if constexpr (H) {
              const float rA = ceilf(tA * 8.f) * 0.125f, rB = ceilf(tB * 8.f) * 0.125f;
              cA = upA ? ex2((hA - MTAU) - rA) : 1.f;
              cB = upB ? ex2((hB - MTAU) - rB) : 1.f;
              if (upA) {
                hA = rA + MTAU;
                cwA = f16x2_splat(8.f * (MPOFF - rA) + 56.f);
              }
              if (upB) {
                hB = rB + MTAU;
                cwB = f16x2_splat(8.f * (MPOFF - rB) + 56.f);
              }
            } else {
              cA = upA ? ex2((hA - TAU) - tA) : 1.f;
              cB = upB ? ex2((hB - TAU) - tB) : 1.f;
              hA = upA ? tA + TAU : hA;
              hB = upB ? tB + TAU : hB;
              oA = upA ? POFF - tA : oA;
              oB = upB ? POFF - tB : oB;
            }
          }
#pragma unroll
          for (int kb = 0; kb < 2; ++kb)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const uint32_t a = (vdst + vb) ^ ((2 * kb + half) << 4);
              sts32(a, vt[kb][2 * half]);
              sts32(a + 64, vt[kb][2 * half + 1]);
            }
          if (st + 1 < n_st) cp_wait<STAGES - 2>();  // this thread's share of stage st + 1 landed
          fence_async_smem();
          if (st + 1 < n_st) mbar_arrive(sBar + 8 * ((k + 1) % STAGES));
          uint32_t (&pc)[2][4] = pa[k & 1];
          if constexpr (H) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              s[nt][0] = e4m3_ex2_h(s[nt][0], a2, cwA);
              s[nt][1] = e4m3_ex2_h(s[nt][1], a2, cwB);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              pc[ks][0] = e4m3_pack4_h(s[4 * ks][0], s[4 * ks + 1][0]);
              pc[ks][1] = e4m3_pack4_h(s[4 * ks][1], s[4 * ks + 1][1]);
              pc[ks][2] = e4m3_pack4_h(s[4 * ks + 2][0], s[4 * ks + 3][0]);
              pc[ks][3] = e4m3_pack4_h(s[4 * ks + 2][1], s[4 * ks + 3][1]);
            }
          } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
              s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
              s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
              s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              pc[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
              pc[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
              pc[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
              pc[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
            }
          }
          keep_live(pc[0]);
          keep_live(pc[1]);
          wg_wait<0>();  // P V(st - 1): O and its P are free
          fence_regs(o);
          keep_live(pa[pp][0]);
          keep_live(pa[pp][1]);
          if (up) {
#pragma unroll
            for (int dn = 0; dn < 9; ++dn) {
              o[dn][0] *= cA;
              o[dn][1] *= cA;
              o[dn][2] *= cB;
              o[dn][3] *= cB;
            }
          }
          vbp = vb;
          vb = vb == (NVT - 1) * VT_BYTES ? 0 : vb + VT_BYTES;
        }
      }
      bar_wg(kh);
      wg_fence();
      if ((n_st - 1) & 1) {
        wgmma_e4m3_64x72(o, pa[1][0], dv + (vbp >> 4));
        wgmma_e4m3_64x72(o, pa[1][1], dv + (vbp >> 4) + 2);
      } else {
        wgmma_e4m3_64x72(o, pa[0][0], dv + (vbp >> 4));
        wgmma_e4m3_64x72(o, pa[0][1], dv + (vbp >> 4) + 2);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        keep_live(pa[i][0]);
        keep_live(pa[i][1]);
      }
      cp_wait<0>();

      const int col = lds32u(sSeg + 16 + 32 * lds32u(sSeg + 4) + 20);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int j = half ? jB : jA;
        if (j >= L) continue;
        const float mm = (half ? hB : hA) - (H ? MTAU : TAU), ll = half ? o[8][2] : o[8][0];
        const size_t slot = static_cast<size_t>((8 * kh + g) * L + j) * p.nsplit + col;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn)
          *reinterpret_cast<float2*>(p.part_o + slot * 64 + 8 * dn + 2 * t) =
              make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
        if (t == 0) {
          p.part_ml[slot * 2] = mm;
          p.part_ml[slot * 2 + 1] = ll;
        }
      }
    }
    __syncthreads();  // every thread is done with this segment's barriers, buffers and plan entry
    if (threadIdx.x == 0) {
#pragma unroll
      for (int i = 0; i < STAGES; ++i) {
        mbar_inval(sBar + 8 * i);
        mbar_init(sBar + 8 * i, NT);
      }
      sts32(sSeg + 4, lds32v(sSeg + 4) + 1);
    }
    __syncthreads();
  }
}

constexpr int DYN_CTR = 2048, DYN_UNITS = 32, DYN_PAD = 32;
constexpr int DYN_AHEAD = 6;  // stages a CTA has claimed (stored) past the one it computes, plus one

template <int STAGES>
__global__ void __launch_bounds__(128, 4) attn_decode_dyn(const Params input) {
  static_assert(STAGES == 3, "elements i + 2 (issued) and i + 4 (page indices) of the claim ring");
  Params p = input;
  p.L = 1;
  p.Hq = 16;
  p.Hkv = 2;
  p.page_shift = 0;
  p.window = 0;
  p.rope = 0;
  p.qkv_stride = 2304;
  constexpr int NT = 128, RQ = 8, RW = 8, TPW = TS / (NT / 32), IT = TPW / 4;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sKV = smem;
  uint8_t* sQ = smem + STAGES * STAGE_BYTES;  // 2 x 8 x 64 FP16
  uint8_t* sNew = sQ + 2 * RQ * 128;          // 256
  float2* sCS = reinterpret_cast<float2*>(sNew + 256);
  const uint32_t sSeg = smem_u32(sCS + 32);
  int* sTk = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(sCS + 32) + SEG_PLAN_BYTES);  // element e at e & 7
  const int G = gridDim.x;
  if (threadIdx.x < 32)
    seg_plan<1, 1>(p, sSeg, static_cast<int>(static_cast<long long>(blockIdx.x) * p.dyn_perm % G));
  __syncthreads();  // the plan
  const int nseg = lds32u(sSeg);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int kh = warp & 1, tb = 32 * (warp >> 1);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  for (int si = 0; si < nseg; ++si) {
    const uint32_t ent = sSeg + 16 + 32 * si;
    const int b = lds32u(ent), hp = lds32u(ent + 4), seq = lds32u(ent + 8);
    const int r0 = lds32u(ent + 12), r1 = lds32u(ent + 16);
    const bool writer = r0 == 0 && r1 > 0;  // its range holds the unit's first stage
    const int S = (seq + 1 + TS - 1) / TS;  // the unit's stages: keys 0 .. seq (the new token)
    const int budget = si + 1 < nseg ? (max(r1 - r0, 0) + TS - 1) / TS : 0x7fffffff;
    int* cur = p.counters + DYN_CTR + (b * (p.Hkv / 2) + hp) * DYN_PAD;
    const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
    const uint8_t* kc = p.k_cache + hp * 128;
    const uint8_t* vc = p.v_cache + hp * 128;
    auto load_idx = [&](int s) {
      const int pos = s * TS + TPW * warp + lane;
      return (lane < TPW && s < S && pos < seq) ? __ldg(pt + pos) : 0;
    };
    auto issue = [&](int s, int slot, int idx, bool new_ready) {
      uint8_t* sK = sKV + slot * STAGE_BYTES;
      uint8_t* sV = sK + TS * 128;
      const int c = lane & 7;
#pragma unroll
      for (int it = 0; it < IT; ++it) {
        const int tl = TPW * warp + 4 * it + (lane >> 3);
        const int pidx = __shfl_sync(FULL, idx, 4 * it + (lane >> 3));
        const int pos = s * TS + tl;
        const int so = tl * 128 + ((c ^ (tl & 7)) << 4);
        if (pos < seq) {
          const size_t off = static_cast<size_t>(pidx) * 128 + c * 16;
          cp_async16(sK + so, kc + off);
          cp_async16(sV + so, vc + off);
        } else if (pos == seq) {
          if (new_ready) {
            *reinterpret_cast<uint4*>(sK + so) = *reinterpret_cast<const uint4*>(sNew + c * 16);
            *reinterpret_cast<uint4*>(sV + so) = *reinterpret_cast<const uint4*>(sNew + 128 + c * 16);
          }
        } else {
          *reinterpret_cast<uint4*>(sK + so) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(sV + so) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    int made = 0, pa = 0, pb = 0;  // thread 0: claims made; the claims for elements i + 4 and i + 5
    if (tid == 0) {
      made = min(DYN_AHEAD, budget);
      const int c0 = made > 0 ? atomicAdd(cur, made) : S;
#pragma unroll
      for (int k = 0; k < DYN_AHEAD; ++k) sTk[k] = k < made ? c0 + k : S;
    }
    __syncthreads();  // the first claims
    {
      const int s0 = sTk[0], s1 = sTk[1];
      const int i0 = load_idx(s0), i1 = load_idx(s1);
      if (s0 < S) issue(s0, 0, i0, false);
      cp_commit();
      if (s1 < S) issue(s1, 1, i1, false);
      cp_commit();
    }
    int ia = load_idx(sTk[2]), ib = load_idx(sTk[3]);  // page indices of elements i + 2 and i + 3
    pdl_wait();
    pdl_trigger();
    {
      Prep<NT, 1> P;
      prep_load<NT, 1>(p, true, b, hp, P);
      const Range Rp = {seq, writer ? 0 : seq + 1, seq + 1, 0};
      prep_compute<NT, 1, RQ, true>(p, Rp, b, hp, P, sQ, sNew, sCS, kscale, vscale);
    }
    __syncthreads();
    if (tid < 16) {  // the new row into the first two stages, issued before sNew existed
      const int isv = tid >> 3, c = tid & 7, tl = seq % TS;
#pragma unroll
      for (int e = 0; e < STAGES - 1; ++e)
        if (sTk[e] == S - 1)
          *reinterpret_cast<uint4*>(sKV + e * STAGE_BYTES + isv * TS * 128 + tl * 128 + ((c ^ (tl & 7)) << 4)) =
              *reinterpret_cast<const uint4*>(sNew + isv * 128 + c * 16);
    }

    uint32_t qa[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint8_t* q0 = sQ + (kh * RQ + g) * 128 + (16 * m + 4 * t) * 2;
      qa[m][0] = *reinterpret_cast<const uint32_t*>(q0);
      qa[m][2] = *reinterpret_cast<const uint32_t*>(q0 + 4);
      qa[m][1] = 0u;
      qa[m][3] = 0u;
    }

    const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
    float m_run = -INFINITY, l_run = 0.f;
    float o[4][4];
#pragma unroll
    for (int dm = 0; dm < 4; ++dm)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[dm][e] = 0.f;

    for (int i = 0;; ++i) {
      const int st = sTk[i & 7];
      if (st >= S) break;
      cp_wait<STAGES - 2>();
      if (tid == 0 && i >= 2) sTk[(i + 4) & 7] = pa;
      __syncthreads();
      if (tid == 0) {
        pa = pb;
        pb = S;
        if (made < budget) {
          pb = atomicAdd(cur, 1);
          ++made;
        }
      }
      const int s2 = sTk[(i + 2) & 7];
      if (s2 < S) issue(s2, (i + 2) % STAGES, ia, true);
      cp_commit();
      ia = ib;
      ib = load_idx(sTk[(i + 4) & 7]);

      const uint8_t* sK = sKV + (i % STAGES) * STAGE_BYTES;
      const uint8_t* sV = sK + TS * 128;
      const int base = st * TS;
      const bool full = base + TS - 1 <= seq;
      float s[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[4];
        const int tok = tb + 8 * nt + (lane & 7);
        const int ch = (kh * 4 + (lane >> 3)) ^ (tok & 7);
        ldsm_x4(kb, sK + tok * 128 + ch * 16);
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m) mma_f16(s[nt], qa[m], e4m3x2_f16x2(kb[m]), e4m3x2_f16x2(kb[m] >> 16));
      }
      if (!full) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (!key_ok(base + tb + 8 * nt + 2 * t + e, seq + 1, seq, 0, 0)) s[nt][e] = -INFINITY;
      }
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
      mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
      const float mnew = fmaxf(m_run, mx * cl2);
      const float mref = (mnew == -INFINITY) ? 0.f : mnew;
      const float corr = ex2(m_run - mref);
      m_run = mnew;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s[nt][0] = ex2(fmaf(s[nt][0], cl2, -mref));
        s[nt][1] = ex2(fmaf(s[nt][1], cl2, -mref));
        ls += s[nt][0] + s[nt][1];
      }
      l_run = l_run * corr + ls;
      if (__any_sync(FULL, corr != 1.f)) {
        const float c0 = __shfl_sync(FULL, corr, 8 * t);
        const float c1 = __shfl_sync(FULL, corr, 8 * t + 4);
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
          o[dm][0] *= c0;
          o[dm][1] *= c1;
          o[dm][2] *= c0;
          o[dm][3] *= c1;
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t pb0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
        const uint32_t pb1 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
          uint32_t r[4];
          const int tok = tb + 16 * kk + (lane & 7) + ((lane >> 4) << 3);
          const int ch = (kh * 4 + 2 * dh + ((lane >> 3) & 1)) ^ (tok & 7);
          ldsm_x4_t(r, sV + tok * 128 + ch * 16);
          uint32_t aE[4], aO[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t x = __byte_perm(r[i], 0u, 0x3120);
            aE[i] = e4m3x2_f16x2(x);
            aO[i] = e4m3x2_f16x2(x >> 16);
          }
          mma_f16(o[2 * dh], aE, pb0, pb1);
          mma_f16(o[2 * dh + 1], aO, pb0, pb1);
        }
      }
    }

    cp_wait<0>();
    __syncthreads();

    float* sO = reinterpret_cast<float*>(smem);  // [4 warps][8 rows][64]
    float* sM = sO + 4 * RW * 64;
    float* sL = sM + 4 * RW;
    l_run += __shfl_xor_sync(FULL, l_run, 1);
    l_run += __shfl_xor_sync(FULL, l_run, 2);
#pragma unroll
    for (int dm = 0; dm < 4; ++dm)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int d = 32 * (dm >> 1) + 2 * g + (dm & 1) + 16 * (e >> 1);
        sO[(warp * RW + 2 * t + (e & 1)) * 64 + d] = o[dm][e];
      }
    if (t == 0) {
      sM[warp * RW + g] = m_run;
      sL[warp * RW + g] = l_run;
    }
    __syncthreads();

    const int col = lds32u(ent + 20);
    const int d0 = (tid & 15) * 4;
    for (int qq = tid >> 4; qq < 16; qq += NT / 16) {
      const int r = qq & 7, w0 = qq >> 3, w1 = w0 + 2;
      const float m0 = sM[w0 * RW + r], m1 = sM[w1 * RW + r];
      const float M = fmaxf(m0, m1);
      const float a0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M);
      const float a1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
      const float ll = sL[w0 * RW + r] * a0 + sL[w1 * RW + r] * a1;
      const float4 x0 = *reinterpret_cast<const float4*>(sO + (w0 * RW + r) * 64 + d0);
      const float4 x1 = *reinterpret_cast<const float4*>(sO + (w1 * RW + r) * 64 + d0);
      const size_t slot = static_cast<size_t>(qq) * p.nsplit + col;
      *reinterpret_cast<float4*>(p.part_o + slot * 64 + d0) =
          make_float4(x0.x * a0 + x1.x * a1, x0.y * a0 + x1.y * a1, x0.z * a0 + x1.z * a1, x0.w * a0 + x1.w * a1);
      if ((tid & 15) == 0) *reinterpret_cast<float2*>(p.part_ml + slot * 2) = make_float2(M, ll);
    }
    __syncthreads();  // sO, sM and sL are read before the next segment's prologue refills the ring
  }
}

#ifdef OKC_VFOLD
constexpr int VF_WG = 4;                // warpgroups per CTA
constexpr int VF_SB = TS * 64 * 2;      // one warpgroup's stage: 64 keys, then their values, 64 B each
constexpr int VF_RING = 2 * VF_SB;      // a warpgroup's two-slot ring, its FP32 partial [64][64] afterwards
constexpr int VF_SMEM = VF_WG * (VF_RING + VT_BYTES + IR * TS * 4) + 64 * 64 + 8 * 128 + 8 * 32 * 8 +
                        (VF_WG + 1) * 64 * 8 + 64 * 64 * 4;
constexpr int VF_SMEM_C = VF_SMEM + 64 * 64 * 4 + 64 * 8;  // + the CTA's merged rows for its cluster

__device__ __forceinline__ float vf_rescale_ex2_h(float x) {
  const uint16_t hx = static_cast<uint16_t>(f16x2_splat(x));
  uint16_t hy;
  asm("ex2.approx.f16 %0, %1;\n" : "=h"(hy) : "h"(hx));
  return f16_lo(static_cast<uint32_t>(hy));
}

#define VF2F_MASK 1  // t1052 vf2f: bit 0 the non-cluster vf (v16s), bit 1 the cluster fold (v32s)
#define VF2F_V16_PREP 0  // 1: the non-cluster vf issues stage 1 after prep_compute
// EX (t1069 vf32ex): attn_verify's front in the fold: FP32 Q K^T, exact running maxima, P = E4M3(ex2) at
// 2^8 and FP32 row sums. Launched only for the B32 cluster-of-2 fold; v16s keeps the packed-FP16 front.
template <int NWS, bool CLU, bool EX = false>
__global__ void __launch_bounds__(VF_WG * 128, 1) attn_verify_vf(const Params input) {
  Params p = input;
  p.L = 8;
  p.window = 2048;
  p.rope = 1;
  p.Hq = 16;
  p.Hkv = 2;
  p.page_shift = 0;
  p.qkv_stride = 2304;
  constexpr int NT = VF_WG * 128, RQ = 64, PER = NWS * TS;
  constexpr bool TWO = (VF2F_MASK >> (CLU ? 1 : 0)) & 1;  // t1052 vf2f: two stage loads in flight
  constexpr bool E1B = TWO && (CLU || !VF2F_V16_PREP);  // stage 1 at the page-index barrier
  constexpr bool E1P = TWO && !E1B;                      // stage 1 after prep_compute
  static_assert(NWS <= IR, "every stage's page indices load in the prologue");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = warp >> 2, wq = warp & 3, wtid = tid & 127;
  const int g = lane >> 2, t = lane & 3;
  uint8_t* sKV = smem + wg * VF_RING;
  uint8_t* sVt = smem + VF_WG * VF_RING + wg * VT_BYTES;
  uint8_t* sQ = smem + VF_WG * (VF_RING + VT_BYTES);
  uint8_t* sNew = sQ + RQ * 64;
  float2* sCS = reinterpret_cast<float2*>(sNew + 8 * 128);
  int* sIdx = reinterpret_cast<int*>(sCS + 8 * 32);
  float2* sML = reinterpret_cast<float2*>(sIdx + VF_WG * IR * TS);  // [5][64] rows' (max, sum) per partial
  float* sNO = reinterpret_cast<float*>(sML + (VF_WG + 1) * 64);     // [64][64] the new tokens' partial

  const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  constexpr int F = 2048 / (VF_WG * PER);  // CTAs per (request, KV head)
  constexpr int RPC = 64 / F;              // CLU: output rows this CTA finishes
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = __ldg(p.inv_freq + (tid & 31));
  const int seq = __ldg(p.seq_lens + b);
  const int lo = max(0, seq - 2047);
  const int tail = (seq - lo) / (VF_WG * PER);
  if (!CLU && split > tail) {
    pdl_wait();  // the grid (which the combine and o projection wait on) completes after qkv
    return;
  }
  const bool has_new = split == tail;
  Range R;
  R.seq = seq;
  R.r0 = lo + (split * VF_WG + wg) * PER;
  R.r1 = max(R.r0, min(R.r0 + PER, seq + 1));
  R.n_st = (R.r1 - R.r0 + TS - 1) / TS;
  const int r1 = R.r1, n_st = R.n_st;
  GatherWG<1> G = make_gather_wg<1>(p, R, b, hp, 0, wtid, sIdx + wg * IR * TS);
  const int gpos = R.r0 + 16 * wq + lane;
  const int gidx = (lane < 16 && gpos < G.kv_lim) ? __ldg(G.pt + gpos) : 0;
#pragma unroll
  for (int st = 0; st < NWS; ++st) G.load_idx(st);
  cp_commit();
  // t1027-vfprepearly: the prep loads leave here, beside the page-index hop (still after the wait).
  pdl_wait();
  pdl_trigger();  // dependents launch once qkv has completed (attn_verify)
  Prep<NT, 8, 1> P;
  prep_load<NT, 8, 1>(p, has_new, b, hp, P);
  *reinterpret_cast<uint32_t*>(sVt + 64 * 64 + 4 * wtid) = 0x38383838u;
  rope_table<NT>(p, seq, sCS, invf);
  if (n_st > 0) G.issue_reg(gidx, sKV);
  cp_commit();
  cp_wait<1>();
  __syncthreads();  // page indices and the RoPE table
  if constexpr (E1B) {  // stage 1 into the second slot now; its new-token row is written with stage 0's below
    if (n_st > 1) G.issue(1, sKV + VF_SB, sNew, false);
    cp_commit();
  }
  Range Rn;  // the block's new keys and values: built and stored to the cache by the tail CTA
  Rn.seq = seq;
  Rn.r0 = seq;
  Rn.r1 = has_new ? seq + 8 : seq;
  Rn.n_st = 0;
  prep_compute<NT, 8, RQ, false, 1, true>(p, Rn, b, hp, P, sQ, sNew, sCS, kscale, vscale);
  __syncthreads();
  if constexpr (E1P) {  // stage 1 into the second slot, with its new-token row (sNew is ready)
    if (n_st > 1) G.issue(1, sKV + VF_SB, sNew, true);
    cp_commit();
  }
  const float cl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;
  if (has_new && tid < 8 && (seq - lo) % PER < (E1B ? 2 * TS : TS)) {  // vf2f: an early stage 1's row too
    const int off = seq - lo, tl = off % TS, isv = tid >> 2, c = tid & 3;
    *reinterpret_cast<uint4*>(smem + (off / PER) % VF_WG * VF_RING + (E1B ? (off % PER) / TS * VF_SB : 0) +
                              isv * TS * 64 + tl * 64 +
                              ((c ^ ((tl >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(sNew + isv * 64 + c * 16);
  }
  fence_async_smem();
  __syncthreads();  // the queries and the fix-up row
  const int jA = 2 * wq, jB = 2 * wq + 1;  // block tokens of rows g and g + 8
  if (has_new && wg == 0) {
    const int rA = 16 * wq + g, rB = rA + 8;
    const int swA = ((rA >> 1) & 3) << 4, swB = ((rB >> 1) & 3) << 4;  // sQ's 64-byte swizzle
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      const int c0 = k0 + 2 * t, c1 = c0 + 8;
      const uint32_t a[4] = {
          e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sQ + rA * 64 + (((c0 & ~7) ^ swA) | (c0 & 7)))),
          e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sQ + rB * 64 + (((c0 & ~7) ^ swB) | (c0 & 7)))),
          e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sQ + rA * 64 + (((c1 & ~7) ^ swA) | (c1 & 7)))),
          e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sQ + rB * 64 + (((c1 & ~7) ^ swB) | (c1 & 7))))};
      mma_f16(sc, a, e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sNew + g * 128 + c0)),
              e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(sNew + g * 128 + c1)));
    }
    const float xa0 = (t > 0 && 2 * t <= jA) ? sc[0] * cl2 : -INFINITY;
    const float xa1 = (2 * t + 1 <= jA) ? sc[1] * cl2 : -INFINITY;
    const float xb0 = (t > 0 && 2 * t <= jB) ? sc[2] * cl2 : -INFINITY;
    const float xb1 = (2 * t + 1 <= jB) ? sc[3] * cl2 : -INFINITY;
    float nA = fmaxf(xa0, xa1), nB = fmaxf(xb0, xb1);
    nA = fmaxf(nA, __shfl_xor_sync(FULL, nA, 1));
    nB = fmaxf(nB, __shfl_xor_sync(FULL, nB, 1));
    nA = fmaxf(nA, __shfl_xor_sync(FULL, nA, 2));
    nB = fmaxf(nB, __shfl_xor_sync(FULL, nB, 2));
    const float oA = POFF - (nA == -INFINITY ? 0.f : nA), oB = POFF - (nB == -INFINITY ? 0.f : nB);
    const uint32_t pa[4] = {pack_f16(ex2(xa0 + oA), ex2(xa1 + oA)), pack_f16(ex2(xb0 + oB), ex2(xb1 + oB)), 0u, 0u};
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&pa[0]));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&pa[1]));
    float lA = fa.x + fa.y, lB = fb.x + fb.y;
    lA += __shfl_xor_sync(FULL, lA, 1);
    lB += __shfl_xor_sync(FULL, lB, 1);
    lA += __shfl_xor_sync(FULL, lA, 2);
    lB += __shfl_xor_sync(FULL, lB, 2);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int d = 64 + 8 * nt + g;
      const uint32_t v = static_cast<uint32_t>(sNew[2 * t * 128 + d]) | (static_cast<uint32_t>(sNew[(2 * t + 1) * 128 + d]) << 8);
      float on[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(on, pa, e4m3x2_f16x2(v), 0u);
      *reinterpret_cast<float2*>(sNO + rA * 64 + ((nt ^ g) << 3) + 2 * t) = make_float2(on[0], on[1]);
      *reinterpret_cast<float2*>(sNO + rB * 64 + ((nt ^ g) << 3) + 2 * t) = make_float2(on[2], on[3]);
    }
    if (t == 0) {
      sML[VF_WG * 64 + rA] = make_float2(nA, lA);
      sML[VF_WG * 64 + rB] = make_float2(nB, lB);
    }
  }

  const uint32_t a2 = f16x2_splat(8.f * cl2);
  const float cl2e = f16_lo(a2) * 0.125f;
  const int first_full = max(0, (seq + 8 - 2048 - R.r0 + TS - 1) / TS);
  const int full_end = max(0, (r1 - R.r0) / TS);
  float mA = -INFINITY, mB = -INFINITY;
  uint32_t cwA = f16x2_splat(8.f * MPOFF + 56.f), cwB = cwA;
  float lA = 0.f, lB = 0.f;                 // EX: FP32 row sums (else the ones column o[8] holds them)
  constexpr float XOFF = EX ? 8.f : MPOFF;  // P carries 2^XOFF at its row reference
  float o[9][4];
  // EX: FP32 scores [nt][e], e < 2 row g, else row g + 8; else packed F16: [nt][0] row g, [nt][1] row g + 8
  std::conditional_t<EX, float[8][4], uint32_t[8][2]> s;
#pragma unroll
  for (int dn = 0; dn < 9; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] = 0.f;
  if constexpr (EX) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[dn][e] = 0.f;
  } else {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) s[dn][0] = s[dn][1] = 0u;
  }

#pragma unroll 1
  for (int st = 0; st < n_st; ++st) {
    if constexpr (TWO) {  // stage st + 1 lands while stage st is consumed (stage 1 was issued above)
      if constexpr (NWS > 2) {  // two-stage warpgroups have every stage issued before the loop
        if (st >= 1 && st + 1 < n_st) {
          G.issue(st + 1, sKV + ((st + 1) & 1) * VF_SB, sNew, true);
          cp_commit();
        }
      }
      if (st + 1 < n_st)
        cp_wait<1>();
      else
        cp_wait<0>();
    } else {
      cp_wait<0>();
    }
    fence_async_smem();
    bar_wg(wg);  // the warpgroups share only the queries and the new keys and values

    const uint8_t* sK = sKV + (st & 1) * VF_SB;
    const uint8_t* sV = sK + TS * 64;
    const int base = R.r0 + st * TS;
    fence_regs(s);
    wg_fence();
    if constexpr (EX) {
      wgmma_e4m3_ss_64x64(s, smem_desc(sQ, 2, 512), smem_desc(sK, 2, 512), 0);
      wgmma_e4m3_ss_64x64(s, smem_desc(sQ + 32, 2, 512), smem_desc(sK + 32, 2, 512), 1);
    } else {
      wgmma_e4m3_ss_64x64_h(s, smem_desc(sQ, 2, 512), smem_desc(sK, 2, 512), 0);
      wgmma_e4m3_ss_64x64_h(s, smem_desc(sQ + 32, 2, 512), smem_desc(sK + 32, 2, 512), 1);
    }
    wg_commit();
    if constexpr (!TWO) {
      if (st + 1 < n_st) G.issue(st + 1, sKV + ((st + 1) & 1) * VF_SB, sNew, true);
      cp_commit();
    }

#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int tok = kb * 32 + lane;
      uint32_t r[4];
      ldsm_x4_t(r, sV + tok * 64 + ((wq ^ ((tok >> 1) & 3)) << 4));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t even = __byte_perm(r[2 * half], r[2 * half + 1], 0x6420);
        const uint32_t odd = __byte_perm(r[2 * half], r[2 * half + 1], 0x7531);
        const int dim = wq * 16 + 2 * g;
        const int col = ((2 * kb + half) ^ ((dim >> 1) & 3)) * 16 + 4 * t;
        *reinterpret_cast<uint32_t*>(sVt + dim * 64 + col) = even;
        *reinterpret_cast<uint32_t*>(sVt + (dim + 1) * 64 + col) = odd;
      }
    }

    wg_wait<0>();
    fence_regs(s);
    uint32_t pa[2][4];
    if constexpr (EX) {  // attn_verify's front: FP32 masks and maxima, P = E4M3(ex2) at 2^XOFF, FP32 row sums
      if (!(st >= first_full && st < full_end)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = base + 8 * nt + 2 * t + (e & 1);
            if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, 2048)) s[nt][e] = -INFINITY;
          }
      }
      float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 1));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 1));
      xA = fmaxf(xA, __shfl_xor_sync(FULL, xA, 2));
      xB = fmaxf(xB, __shfl_xor_sync(FULL, xB, 2));
      const float nA = fmaxf(mA, xA * cl2), nB = fmaxf(mB, xB * cl2);
      const float refA = (nA == -INFINITY) ? 0.f : nA, refB = (nB == -INFINITY) ? 0.f : nB;
      const float cA = ex2(mA - refA), cB = ex2(mB - refB);
      mA = nA;
      mB = nB;
      float sA = 0.f, sB = 0.f;
      const float oA = XOFF - refA, oB = XOFF - refB;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = ex2(fmaf(s[nt][0], cl2, oA));
        s[nt][1] = ex2(fmaf(s[nt][1], cl2, oA));
        s[nt][2] = ex2(fmaf(s[nt][2], cl2, oB));
        s[nt][3] = ex2(fmaf(s[nt][3], cl2, oB));
        sA += s[nt][0] + s[nt][1];
        sB += s[nt][2] + s[nt][3];
      }
      lA = lA * cA + sA;
      lB = lB * cB + sB;
      if (__any_sync(FULL, cA != 1.f || cB != 1.f)) {
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {  // o[8], the ones column, is unused under EX
          o[dn][0] *= cA;
          o[dn][1] *= cA;
          o[dn][2] *= cB;
          o[dn][3] *= cB;
        }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        pa[ks][0] = pack_fp8x4(s[4 * ks][0], s[4 * ks][1], s[4 * ks + 1][0], s[4 * ks + 1][1]);
        pa[ks][1] = pack_fp8x4(s[4 * ks][2], s[4 * ks][3], s[4 * ks + 1][2], s[4 * ks + 1][3]);
        pa[ks][2] = pack_fp8x4(s[4 * ks + 2][0], s[4 * ks + 2][1], s[4 * ks + 3][0], s[4 * ks + 3][1]);
        pa[ks][3] = pack_fp8x4(s[4 * ks + 2][2], s[4 * ks + 2][3], s[4 * ks + 3][2], s[4 * ks + 3][3]);
      }
    } else {
      if (!(st >= first_full && st < full_end)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = base + 8 * nt + 2 * t + (e & 1);
            if (!key_ok(pos, r1, seq, (e >> 1) ? jB : jA, 2048))
              s[nt][e >> 1] = (e & 1) ? (s[nt][e >> 1] & 0xffffu) | 0xfc000000u : (s[nt][e >> 1] & 0xffff0000u) | 0xfc00u;
          }
      }
      uint32_t ha[4], hb[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        ha[nt] = hmax2(s[nt][0], s[nt + 4][0]);
        hb[nt] = hmax2(s[nt][1], s[nt + 4][1]);
      }
      ha[0] = hmax2(hmax2(ha[0], ha[2]), hmax2(ha[1], ha[3]));
      hb[0] = hmax2(hmax2(hb[0], hb[2]), hmax2(hb[1], hb[3]));
      const __half2 h2a = *reinterpret_cast<const __half2*>(&ha[0]);
      const __half2 h2b = *reinterpret_cast<const __half2*>(&hb[0]);
      const __half ma = __hmax(__low2half(h2a), __high2half(h2a));
      const __half mb = __hmax(__low2half(h2b), __high2half(h2b));
      const __half2 m2_h2 = __halves2half2(ma, mb);
      uint32_t m2 = *reinterpret_cast<const uint32_t*>(&m2_h2);
      m2 = hmax2(m2, __shfl_xor_sync(FULL, m2, 1));
      m2 = hmax2(m2, __shfl_xor_sync(FULL, m2, 2));
      const float tA = f16_lo(m2) * cl2e, tB = f16_hi(m2) * cl2e;
      const bool upA = tA > mA + MTAU, upB = tB > mB + MTAU;
      if (__any_sync(FULL, upA || upB)) {
        const float rA = ceilf(tA * 8.f) * 0.125f, rB = ceilf(tB * 8.f) * 0.125f;
        const float cA = upA ? vf_rescale_ex2_h(mA - rA) : 1.f, cB = upB ? vf_rescale_ex2_h(mB - rB) : 1.f;
        if (upA) {
          mA = rA;
          cwA = f16x2_splat(8.f * (MPOFF - rA) + 56.f);
        }
        if (upB) {
          mB = rB;
          cwB = f16x2_splat(8.f * (MPOFF - rB) + 56.f);
        }
#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
          o[dn][0] *= cA;
          o[dn][1] *= cA;
          o[dn][2] *= cB;
          o[dn][3] *= cB;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = e4m3_ex2_h(s[nt][0], a2, cwA);
        s[nt][1] = e4m3_ex2_h(s[nt][1], a2, cwB);
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        pa[ks][0] = e4m3_pack4_h(s[4 * ks][0], s[4 * ks + 1][0]);
        pa[ks][1] = e4m3_pack4_h(s[4 * ks][1], s[4 * ks + 1][1]);
        pa[ks][2] = e4m3_pack4_h(s[4 * ks + 2][0], s[4 * ks + 3][0]);
        pa[ks][3] = e4m3_pack4_h(s[4 * ks + 2][1], s[4 * ks + 3][1]);
      }
    }
    fence_async_smem();  // this thread's V^T stores, drained under the softmax
    bar_wg(wg);  // this warpgroup's sVt complete and fenced for the async proxy
    fence_regs(o);
    wg_fence();
    wgmma_e4m3_64x72(o, pa[0], smem_desc(sVt, 2, 512));
    wgmma_e4m3_64x72(o, pa[1], smem_desc(sVt + 32, 2, 512));
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
    keep_live(pa[0]);
    keep_live(pa[1]);
  }
  cp_wait<0>();
  if constexpr (EX) {  // the FP32 row sums over the row's 4 lanes, as attn_verify
    lA += __shfl_xor_sync(FULL, lA, 1);
    lA += __shfl_xor_sync(FULL, lA, 2);
    lB += __shfl_xor_sync(FULL, lB, 1);
    lB += __shfl_xor_sync(FULL, lB, 2);
  }

  {
    float* sPo = reinterpret_cast<float*>(sKV);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = 16 * wq + g + 8 * half;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *reinterpret_cast<float2*>(sPo + row * 64 + ((dn ^ g) << 3) + 2 * t) =
            make_float2(o[dn][2 * half], o[dn][2 * half + 1]);
      if (t == 0)
        sML[wg * 64 + row] = make_float2((half ? mB : mA) - (XOFF - POFF), EX ? (half ? lB : lA) : o[8][2 * half]);
    }
  }
  __syncthreads();
  const int row = tid >> 3, c = tid & 7, k = c ^ (row & 7), h0 = (k >> 2) & 1;
  float2 ml[VF_WG + 1];
#pragma unroll
  for (int w = 0; w < VF_WG; ++w) ml[w] = sML[w * 64 + row];
  ml[VF_WG] = has_new ? sML[VF_WG * 64 + row] : make_float2(-INFINITY, 0.f);
  float M = ml[0].x;
#pragma unroll
  for (int w = 1; w <= VF_WG; ++w) M = fmaxf(M, ml[w].x);
  float l = 0.f, x[8] = {};
#pragma unroll
  for (int w = 0; w <= VF_WG; ++w) {
    if (ml[w].x == -INFINITY) continue;  // no keys (or no new token) for this row
    const float wt = ex2(ml[w].x - M);
    l = fmaf(wt, ml[w].y, l);
    const float* src = (w < VF_WG ? reinterpret_cast<const float*>(smem + w * VF_RING) : sNO) + row * 64 + 8 * k;
    const float4 u = *reinterpret_cast<const float4*>(src + 4 * h0);
    const float4 v = *reinterpret_cast<const float4*>(src + 4 * (h0 ^ 1));
    const float4 a = h0 ? v : u, bb = h0 ? u : v;
    x[0] = fmaf(wt, a.x, x[0]);
    x[1] = fmaf(wt, a.y, x[1]);
    x[2] = fmaf(wt, a.z, x[2]);
    x[3] = fmaf(wt, a.w, x[3]);
    x[4] = fmaf(wt, bb.x, x[4]);
    x[5] = fmaf(wt, bb.y, x[5]);
    x[6] = fmaf(wt, bb.z, x[6]);
    x[7] = fmaf(wt, bb.w, x[7]);
  }
  if constexpr (CLU) {
    float* sF = sNO + 64 * 64;
    float2* sFml = reinterpret_cast<float2*>(sF + 64 * 64);
    {
      float* dst = sF + row * 64 + 8 * k;
      const float4 lo4 = make_float4(x[0], x[1], x[2], x[3]), hi4 = make_float4(x[4], x[5], x[6], x[7]);
      *reinterpret_cast<float4*>(dst + 4 * h0) = h0 ? hi4 : lo4;
      *reinterpret_cast<float4*>(dst + 4 * (h0 ^ 1)) = h0 ? lo4 : hi4;
      if (c == 0) sFml[row] = make_float2(M, l);
    }
    constexpr int LPR = NT / RPC, DPL = 64 / LPR;
    static_assert(DPL == 4, "a half warp per output row");
    const int frow = split * RPC + tid / LPR, d0 = DPL * (tid % LPR);
    const int fj = frow >> 3, fh = hp * 8 + (frow & 7);
    const uint2 graw = load_gate4(p, b, fj, fh, d0);  // qkv's output, after the wait
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();  // every rank's rows published
    const int foff = frow * 64 + 8 * ((d0 >> 3) ^ (frow & 7)) + (d0 & 7);
    float2 fml[F];
    float xv[F][DPL];
#pragma unroll
    for (int s = 0; s < F; ++s) {
      fml[s] = cl.map_shared_rank(sFml, s)[frow];
      const float4 v = *reinterpret_cast<const float4*>(cl.map_shared_rank(sF, s) + foff);
      xv[s][0] = v.x;
      xv[s][1] = v.y;
      xv[s][2] = v.z;
      xv[s][3] = v.w;
    }
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");  // done reading the other ranks
    float FM = fml[0].x;
#pragma unroll
    for (int s = 1; s < F; ++s) FM = fmaxf(FM, fml[s].x);
    float fsum = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < F; ++s) {
      const float w = (fml[s].x == -INFINITY) ? 0.f : ex2(fml[s].x - FM);
      fsum = fmaf(w, fml[s].y, fsum);
#pragma unroll
      for (int e = 0; e < DPL; ++e) y[e] = fmaf(w, xv[s][e], y[e]);
    }
    const float inv = __fdividef(vscale, fsum);
#pragma unroll
    for (int e = 0; e < DPL; ++e) y[e] *= inv;
    finish16(p, y, graw, b, fj, fh, d0, true);
    cluster_wait();  // no rank leaves while another still reads its shared memory
  } else {
    const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
    const size_t slot = ((static_cast<size_t>(b) * 16 + hp * 8 + (row & 7)) * 8 + (row >> 3)) * p.nsplit + split;
    reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.part_o) + slot * 64)[c] =
        make_uint4(pack_f16(x[0] * inv, x[1] * inv), pack_f16(x[2] * inv, x[3] * inv),
                   pack_f16(x[4] * inv, x[5] * inv), pack_f16(x[6] * inv, x[7] * inv));
    if (c == 0) *reinterpret_cast<float2*>(p.part_ml + slot * 2) = make_float2(M, l);
  }
}
#endif

constexpr int CT = 256;

template <int CH>
__global__ void __launch_bounds__(CT) attn_combine(const Params p) {
  __shared__ float sm_m[CT / 32][8], sm_l[CT / 32][8];
  __shared__ float4 sm_a[CT / 32][8][2];
  pdl_trigger();  // the o projection may start staging its weights
  const int L = p.L;
  const int idx = blockIdx.x;
  const int j = idx % L;
  const int h = (idx / L) % p.Hq;
  const int b = idx / (L * p.Hq);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int sl = tid >> 3, dg = tid & 7;
  const int nact = active_splits(p, __ldg(p.seq_lens + b));
  const float vscale = __ldg(p.v_scale);
  const size_t tok = static_cast<size_t>(b) * L + j;
  uint4 graw = make_uint4(0u, 0u, 0u, 0u);
  if (warp == 0) graw = ld_u4_before_wait(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64 + dg * 8);
  pdl_wait();
  const float* ml = p.part_ml + static_cast<size_t>(idx) * p.nsplit * 2;
  const float* po = p.part_o + static_cast<size_t>(idx) * p.nsplit * 64 + dg * 8;

  float2 mlv[CH];
  float4 v[CH][2];
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int s = sl + 32 * k;
    if (s < nact) {
      mlv[k] = *reinterpret_cast<const float2*>(ml + 2 * s);
      v[k][0] = *reinterpret_cast<const float4*>(po + s * 64);
      v[k][1] = *reinterpret_cast<const float4*>(po + s * 64 + 4);
    } else {
      mlv[k] = make_float2(-INFINITY, 0.f);
      v[k][0] = v[k][1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    m = fmaxf(m, mlv[k].x);
  }
  m = fmaxf(m, __shfl_xor_sync(FULL, m, 8));
  m = fmaxf(m, __shfl_xor_sync(FULL, m, 16));
  if (lane < 8) sm_m[warp][dg] = m;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < CT / 32; ++w) m = fmaxf(m, sm_m[w][dg]);
  float l = 0.f;
  float a[8] = {};
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const float weight = mlv[k].x == -INFINITY ? 0.f : ex2(mlv[k].x - m);
    l += weight * mlv[k].y;
    a[0] += weight * v[k][0].x;
    a[1] += weight * v[k][0].y;
    a[2] += weight * v[k][0].z;
    a[3] += weight * v[k][0].w;
    a[4] += weight * v[k][1].x;
    a[5] += weight * v[k][1].y;
    a[6] += weight * v[k][1].z;
    a[7] += weight * v[k][1].w;
  }
#pragma unroll
  for (int offset = 8; offset <= 16; offset <<= 1) {
    l += __shfl_xor_sync(FULL, l, offset);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] += __shfl_xor_sync(FULL, a[i], offset);
  }
  if (lane < 8) {
    sm_l[warp][dg] = l;
    sm_a[warp][dg][0] = make_float4(a[0], a[1], a[2], a[3]);
    sm_a[warp][dg][1] = make_float4(a[4], a[5], a[6], a[7]);
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < CT / 32; ++w) {
      const float4 x0 = sm_a[w][dg][0], x1 = sm_a[w][dg][1];
      l += sm_l[w][dg];
      a[0] += x0.x; a[1] += x0.y; a[2] += x0.z; a[3] += x0.w;
      a[4] += x1.x; a[5] += x1.y; a[6] += x1.z; a[7] += x1.w;
    }
    const float inv = __fdividef(vscale, l);  // the row's maximal split contributes at least 1
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = bf16f(a[i] * inv);  // bf16f: SGLang reshapes the attention output to BF16 before the norm
      ss += a[i] * a[i];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(FULL, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 res;
    uint32_t* rw = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 sg = sigmoid2(g2[k]);
      __nv_bfloat162 r2;
      r2.x = __float2bfloat16(a[2 * k] * rr * sg.x);
      r2.y = __float2bfloat16(a[2 * k + 1] * rr * sg.y);
      rw[k] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (lane < 8) reinterpret_cast<uint4*>(p.out + (tok * p.Hq + h) * 64)[dg] = res;
  }
}

template <int CH>
__global__ void __launch_bounds__(CT) attn_combine_h(const Params p) {
  __shared__ float sm_m[CT / 32][8], sm_l[CT / 32][8];
  __shared__ float4 sm_a[CT / 32][8][2];
  pdl_trigger();  // the o projection may start staging its weights
  const int L = p.L;
  const int idx = blockIdx.x;
  const int j = idx % L;
  const int h = (idx / L) % p.Hq;
  const int b = idx / (L * p.Hq);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int sl = tid >> 3, dg = tid & 7;
  const int nact = active_splits(p, __ldg(p.seq_lens + b));
  const float vscale = __ldg(p.v_scale);
  const size_t tok = static_cast<size_t>(b) * L + j;
  uint4 graw = make_uint4(0u, 0u, 0u, 0u);
  float2 sgv[4] = {};
  if (warp == 0) {
    graw = ld_u4_before_wait(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64 + dg * 8);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
    for (int k = 0; k < 4; ++k) sgv[k] = sigmoid2(g2[k]);
  }
  pdl_wait();
  const float* lw = p.part_ml + static_cast<size_t>(idx) * p.nsplit;
  const int sstride = p.Hq * L * 8;
  const uint4* po = reinterpret_cast<const uint4*>(p.part_o) +
                    (static_cast<size_t>(b) * p.nsplit * p.Hq * L + (idx - b * p.Hq * L)) * 8 + dg;
  float wv[CH];
  uint4 v[CH];
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int s = sl + 32 * k;
    if (s < nact) {
      wv[k] = lw[s];
      v[k] = po[static_cast<size_t>(s) * sstride];
    } else {
      wv[k] = -INFINITY;
      v[k] = make_uint4(0u, 0u, 0u, 0u);
    }
    m = fmaxf(m, wv[k]);
  }
  m = fmaxf(m, __shfl_xor_sync(FULL, m, 8));
  m = fmaxf(m, __shfl_xor_sync(FULL, m, 16));
  if (lane < 8) sm_m[warp][dg] = m;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < CT / 32; ++w) m = fmaxf(m, sm_m[w][dg]);
  float l = 0.f;
  float a[8] = {};
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const float weight = wv[k] == -INFINITY ? 0.f : ex2(wv[k] - m);
    l += weight;
    const __half2* x2 = reinterpret_cast<const __half2*>(&v[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x = __half22float2(x2[i]);
      a[2 * i] += weight * x.x;
      a[2 * i + 1] += weight * x.y;
    }
  }
#pragma unroll
  for (int offset = 8; offset <= 16; offset <<= 1) {
    l += __shfl_xor_sync(FULL, l, offset);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] += __shfl_xor_sync(FULL, a[i], offset);
  }
  if (lane < 8) {
    sm_l[warp][dg] = l;
    sm_a[warp][dg][0] = make_float4(a[0], a[1], a[2], a[3]);
    sm_a[warp][dg][1] = make_float4(a[4], a[5], a[6], a[7]);
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < CT / 32; ++w) {
      const float4 x0 = sm_a[w][dg][0], x1 = sm_a[w][dg][1];
      l += sm_l[w][dg];
      a[0] += x0.x; a[1] += x0.y; a[2] += x0.z; a[3] += x0.w;
      a[4] += x1.x; a[5] += x1.y; a[6] += x1.z; a[7] += x1.w;
    }
    const float ratio = __fdividef(l, vscale);
    float inv_l;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_l) : "f"(l));
    const float eps = 1e-5f;  // bf16f: ss now sums squared BF16(a*vscale/l), so eps needs no ratio rescale
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float ba = bf16f(a[i] * vscale * inv_l); ss += ba * ba; }  // bf16f: ss over BF16 values
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(FULL, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
    uint4 res;
    uint32_t* rw = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 sg = sgv[k];
      __nv_bfloat162 r2;
      r2.x = __float2bfloat16(bf16f(a[2 * k] * vscale * inv_l) * rr * sg.x);  // bf16f: SGLang norms BF16(a*vscale/l)
      r2.y = __float2bfloat16(bf16f(a[2 * k + 1] * vscale * inv_l) * rr * sg.y);  // bf16f
      rw[k] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (lane < 8) reinterpret_cast<uint4*>(p.out + (tok * p.Hq + h) * 64)[dg] = res;
  }
}

constexpr int CS_MAX = 32;
template <int NB, bool SEG = false, bool H16 = false>
__device__ __forceinline__ void combine_small_row(const Params& p) {
  pdl_trigger();  // the o projection may start staging its weights
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int L = p.L;
  const int j = idx % L;
  const int h = (idx / L) % p.Hq;
  const int b = idx / (L * p.Hq);
  int nact = SEG ? 0 : H16 ? active_splits_vf(p, __ldg(p.seq_lens + b)) : active_splits(p, __ldg(p.seq_lens + b));
  const float vscale = __ldg(p.v_scale);
  const size_t tok = static_cast<size_t>(b) * L + j;
  const float2 sg = sigmoid2(
      ld_bf162_before_wait(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64 + 2 * lane));
  size_t row = static_cast<size_t>(idx) * p.nsplit;  // first partial of this row
  if constexpr (SEG) {  // seg_plan: unit u's pieces are columns first_u + u .. last_u + u of row (head in pair, j)
    const int hpairs = p.Hkv / 2, U = p.batch * hpairs, G = p.nsplit - U, F = min(p.seg, G);
    const int u = b * hpairs + h / 16;
    const SegUnits su = seg_units(p, seg_len(p));
    const int Ou = __shfl_sync(FULL, su.O, u), Su = __shfl_sync(FULL, su.S, u);
    const int first = seg_cta_at<SEG_WF, SEG_WS>(Ou, su.V, F, G);
    nact = seg_cta_at<SEG_WF, SEG_WS>(Ou + Su - 1, su.V, F, G) - first + 1;
    row = static_cast<size_t>((h % 16) * L + j) * p.nsplit + first + u;
  }
  pdl_wait();  // attention has completed
  if constexpr (SEG) {  // attn_verify_seg's per-SM words and tickets, for the next launch
    if (blockIdx.x == 0 && threadIdx.x < SEG_SMS + 2) p.counters[SEG_CTR + threadIdx.x] = 0;
  }
  const float* ml = p.part_ml + row * 2;
  const float* po = p.part_o + row * 64 + 2 * lane;
  float m = -INFINITY, l = 0.f, x0 = 0.f, x1 = 0.f;
  for (int s0 = 0; s0 < nact; s0 += NB) {
    float2 mlv[NB], ov[NB];
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      const int s = s0 + k;
      if (s < nact) {
        mlv[k] = *reinterpret_cast<const float2*>(ml + 2 * s);
        if constexpr (H16)
          ov[k] = __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(p.part_o) +
                                                                    row * 64 + 2 * lane + s * 64));
        else
          ov[k] = *reinterpret_cast<const float2*>(po + s * 64);
      } else {
        mlv[k] = make_float2(-INFINITY, 0.f);
        ov[k] = make_float2(0.f, 0.f);
      }
    }
    float cm = m;
#pragma unroll
    for (int k = 0; k < NB; ++k) cm = fmaxf(cm, mlv[k].x);
    const float sc = (m == -INFINITY) ? 0.f : ex2(m - cm);
    float la[4] = {0.f, 0.f, 0.f, 0.f}, xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      const float w = (mlv[k].x == -INFINITY) ? 0.f : ex2(mlv[k].x - cm);
      la[k & 3] += w * mlv[k].y;
      const float wo = H16 ? w * mlv[k].y : w;  // the weight of split k's outputs
      xa0[k & 3] += wo * ov[k].x;
      xa1[k & 3] += wo * ov[k].y;
    }
    l = l * sc + ((la[0] + la[1]) + (la[2] + la[3]));
    x0 = x0 * sc + ((xa0[0] + xa0[1]) + (xa0[2] + xa0[3]));
    x1 = x1 * sc + ((xa1[0] + xa1[1]) + (xa1[2] + xa1[3]));
    m = cm;
  }
  const float inv = __fdividef(vscale, l);  // the row's maximal split contributes at least 1
  finish32(p, x0 * inv, x1 * inv, sg, tok, h);
}
__global__ void __launch_bounds__(256) attn_combine_small(const Params p) { combine_small_row<16>(p); }
__global__ void __launch_bounds__(256, 4) attn_combine_small8(const Params p) { combine_small_row<8>(p); }
// t1069 cs8: attention row c33d5fda's half-warp-per-row combine for <= 8 splits.
template <int N>
__device__ __forceinline__ float tree_sum_up(float (&v)[N]) {
#pragma unroll
  for (int o = 1; o < N; o <<= 1)
#pragma unroll
    for (int j = 0; j < N; j += 2 * o) v[j] = v[j] + v[j + o];
  return v[0];
}
__device__ __forceinline__ void sts_f4(uint32_t addr, float a, float b, float c, float d) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ uint2 ld_u2_before_wait_cg(const __nv_bfloat16* ptr) {
  uint2 v;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
  return v;
}
template <bool H16 = false>
__global__ void __launch_bounds__(256, 2) attn_combine_small8t(const Params p) {
  pdl_trigger();  // decode: the o projection may start staging its weights
  __shared__ __align__(16) float sX[16][8 + 16];  // per row: split weights, then squares
  __shared__ __align__(16) float4 sG[256];         // per thread: its four sigmoid(gate) values
  const int lane = threadIdx.x & 31, d0 = 4 * (lane & 15), k8 = lane & 7;
  const int rl = 2 * (threadIdx.x >> 5) + (lane >> 4);
  const int idx = blockIdx.x * 16 + rl;
  const int L = p.L;
  const int j = idx % L;
  const int h = (idx / L) % p.Hq;
  const int b = idx / (L * p.Hq);
  const int nact = H16 ? active_splits_vf(p, __ldg(p.seq_lens + b)) : active_splits(p, __ldg(p.seq_lens + b));
  const float vscale = __ldg(p.v_scale);
  const uint2 graw = ld_u2_before_wait_cg(p.qkv + (static_cast<size_t>(b) * L + j) * p.qkv_stride +
                                       (p.Hq + 2 * p.Hkv) * 64 + h * 64 + d0);
  const uint32_t ga = smem_u32(&sG[threadIdx.x]);
  {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 s0 = sigmoid2(g2[0]), s1 = sigmoid2(g2[1]);
    sts_f4(ga, s0.x, s0.y, s1.x, s1.y);
  }
  pdl_wait();
  const float4 sg = lds_f4(ga);
  const float* ml = p.part_ml + static_cast<size_t>(idx) * p.nsplit * 2;
  const float* po = p.part_o + static_cast<size_t>(idx) * p.nsplit * 64 + d0;
  const __half* ph = reinterpret_cast<const __half*>(p.part_o) + static_cast<size_t>(idx) * p.nsplit * 64 + d0;
  float2 mlv[8];
  float4 ov[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < nact) {
      mlv[k] = *reinterpret_cast<const float2*>(ml + 2 * k);
      if constexpr (H16) {
        const uint2 hv = *reinterpret_cast<const uint2*>(ph + k * 64);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        ov[k] = make_float4(a.x, a.y, c.x, c.y);
      } else {
        ov[k] = *reinterpret_cast<const float4*>(po + k * 64);
      }
    } else {
      mlv[k] = make_float2(-INFINITY, 0.f);
      ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  const float mk = k8 < nact ? ml[2 * k8] : -INFINITY;
  float mt[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) mt[k] = mlv[k].x;
  tree_max<4>(mt);
  float* xr = sX[rl];
  xr[k8] = ex2(mk - mt[0]);  // lanes k and k + 8 store the same value
  __syncwarp();
  float w[8];
  ld_f32(xr, w);
  float la[4] = {}, xa[4][4] = {};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float wl = w[k] * mlv[k].y;
    const float wo = H16 ? wl : w[k];  // the weight of split k's outputs
    la[k & 3] += wl;
    xa[k & 3][0] += wo * ov[k].x;
    xa[k & 3][1] += wo * ov[k].y;
    xa[k & 3][2] += wo * ov[k].z;
    xa[k & 3][3] += wo * ov[k].w;
  }
  const float ratio = __fdividef((la[0] + la[1]) + (la[2] + la[3]), vscale);
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = (xa[0][i] + xa[1][i]) + (xa[2][i] + xa[3][i]);
  // finish16: x[0]^2 + x[1]^2 + x[2]^2 + x[3]^2 as its SASS forms it (x[1]^2, then x[0], x[2] and
  // x[3] fused in), the row sum, then rsqrt(sum / 64 + (1e-5 ratio) ratio) with the eps product
  // fused into the add.
  xr[8 + (lane & 15)] = __fmaf_rn(x[3], x[3], __fmaf_rn(x[2], x[2], __fmaf_rn(x[0], x[0], __fmul_rn(x[1], x[1]))));
  __syncwarp();
  float v[16];
  ld_f32(xr + 8, v);
  const float ss = tree_sum_up(v);
  const float rr = rsqrt_ftz(__fmaf_rn(ratio, __fmul_rn(1e-5f, ratio), __fmul_rn(ss, 1.f / 64.f)));
  __nv_bfloat162 r0, r1;
  r0.x = __float2bfloat16(x[0] * rr * sg.x);
  r0.y = __float2bfloat16(x[1] * rr * sg.y);
  r1.x = __float2bfloat16(x[2] * rr * sg.z);
  r1.y = __float2bfloat16(x[3] * rr * sg.w);
  uint2 o;
  o.x = *reinterpret_cast<uint32_t*>(&r0);
  o.y = *reinterpret_cast<uint32_t*>(&r1);
  *reinterpret_cast<uint2*>(p.out + ((static_cast<size_t>(b) * L + j) * p.Hq + h) * 64 + d0) = o;
}
__global__ void __launch_bounds__(256) attn_combine_seg(const Params p) { combine_small_row<16, true>(p); }
__global__ void __launch_bounds__(256) attn_combine_seg8(const Params p) { combine_small_row<8, true>(p); }
#ifdef OKC_VFOLD
__global__ void __launch_bounds__(256, 4) attn_combine_small8_h16(const Params p) { combine_small_row<8, false, true>(p); }
#endif

__global__ void __launch_bounds__(CT) attn_combine_dseg(const Params p) {
  __shared__ float sm_m[CT / 32][8], sm_l[CT / 32][8];
  __shared__ float4 sm_a[CT / 32][8][2];
  pdl_trigger();  // the o projection may start staging its weights
  const int h = blockIdx.x % p.Hq, b = blockIdx.x / p.Hq;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int sl = tid >> 3, dg = tid & 7;
  const float vscale = __ldg(p.v_scale);
  uint4 graw = make_uint4(0u, 0u, 0u, 0u);
  if (warp == 0)
    graw = ld_u4_before_wait(p.qkv + static_cast<size_t>(b) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + h * 64 + dg * 8);
  const int hpairs = p.Hkv / 2, U = p.batch * hpairs, G = p.nsplit - U;
  const int u = b * hpairs + h / 16;
  const SegUnits su = seg_units(p, seg_len(p));
  const int Ou = __shfl_sync(FULL, su.O, u), Su = __shfl_sync(FULL, su.S, u);
  const int first = seg_cta_at<1, 1>(Ou, su.V, G, G);
  const int nact = seg_cta_at<1, 1>(Ou + Su - 1, su.V, G, G) - first + 1;
  const size_t row = static_cast<size_t>(h % 16) * p.nsplit + first + u;
  pdl_wait();  // attention has completed
  if (blockIdx.x == 0 && tid < DYN_UNITS) p.counters[DYN_CTR + tid * DYN_PAD] = 0;  // the unit cursors
  const float* ml = p.part_ml + row * 2;
  const float* po = p.part_o + row * 64 + dg * 8;
  float M = -INFINITY, l = 0.f;
  float a[8] = {};
  for (int s0 = 0; s0 < nact; s0 += 64) {
    float2 mlv[2];
    float4 v[2][2];
    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int s = s0 + sl + 32 * k;
      if (s < nact) {
        mlv[k] = *reinterpret_cast<const float2*>(ml + 2 * s);
        v[k][0] = *reinterpret_cast<const float4*>(po + s * 64);
        v[k][1] = *reinterpret_cast<const float4*>(po + s * 64 + 4);
      } else {
        mlv[k] = make_float2(-INFINITY, 0.f);
        v[k][0] = v[k][1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      m = fmaxf(m, mlv[k].x);
    }
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 8));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 16));
    if (lane < 8) sm_m[warp][dg] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < CT / 32; ++w) m = fmaxf(m, sm_m[w][dg]);
    __syncthreads();  // sm_m is rewritten by the next round
    const float Mn = fmaxf(M, m);
    const float sc = (M == -INFINITY) ? 0.f : ex2(M - Mn);
    l *= sc;
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] *= sc;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float w = mlv[k].x == -INFINITY ? 0.f : ex2(mlv[k].x - Mn);
      l += w * mlv[k].y;
      a[0] += w * v[k][0].x;
      a[1] += w * v[k][0].y;
      a[2] += w * v[k][0].z;
      a[3] += w * v[k][0].w;
      a[4] += w * v[k][1].x;
      a[5] += w * v[k][1].y;
      a[6] += w * v[k][1].z;
      a[7] += w * v[k][1].w;
    }
    M = Mn;
  }
#pragma unroll
  for (int offset = 8; offset <= 16; offset <<= 1) {
    l += __shfl_xor_sync(FULL, l, offset);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] += __shfl_xor_sync(FULL, a[i], offset);
  }
  if (lane < 8) {
    sm_l[warp][dg] = l;
    sm_a[warp][dg][0] = make_float4(a[0], a[1], a[2], a[3]);
    sm_a[warp][dg][1] = make_float4(a[4], a[5], a[6], a[7]);
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < CT / 32; ++w) {
      const float4 x0 = sm_a[w][dg][0], x1 = sm_a[w][dg][1];
      l += sm_l[w][dg];
      a[0] += x0.x; a[1] += x0.y; a[2] += x0.z; a[3] += x0.w;
      a[4] += x1.x; a[5] += x1.y; a[6] += x1.z; a[7] += x1.w;
    }
    const float inv = __fdividef(vscale, l);  // the row's maximal piece contributes at least 1
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = bf16f(a[i] * inv);  // bf16f: SGLang reshapes the attention output to BF16 before the norm
      ss += a[i] * a[i];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(FULL, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 res;
    uint32_t* rw = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 sg = sigmoid2(g2[k]);
      __nv_bfloat162 r2;
      r2.x = __float2bfloat16(a[2 * k] * rr * sg.x);
      r2.y = __float2bfloat16(a[2 * k + 1] * rr * sg.y);
      rw[k] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (lane < 8) reinterpret_cast<uint4*>(p.out + (static_cast<size_t>(b) * p.Hq + h) * 64)[dg] = res;
  }
}

template <typename K>
void prepare_kernel(K kernel, int smem_bytes, bool big_cluster) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  if (big_cluster) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}

template <typename K>
void launch(K kernel, dim3 grid, int threads, int smem_bytes, cudaStream_t stream, int cluster, bool pdl,
            const Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (cluster > 1) {
    attr[n].id = cudaLaunchAttributeClusterDimension;
    attr[n].val.clusterDim.x = cluster;
    attr[n].val.clusterDim.y = 1;
    attr[n].val.clusterDim.z = 1;
    ++n;
  }
  if (pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  cfg.attrs = attr;
  cfg.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

}  // namespace

constexpr int kDecStages = 3;
constexpr int kFclStages = 4;
constexpr int kVerStages = 4;

template <typename K>
void run_kernel(K kernel, bool& configured, dim3 grid, int threads, int smem_bytes, cudaStream_t stream, int cluster,
                const Params& p) {
  if (!configured) {
    prepare_kernel(kernel, smem_bytes, cluster > 1);
    configured = true;
  }
  launch(kernel, grid, threads, smem_bytes, stream, cluster, true, p);
}

constexpr int kCombineSoloSmem = 132 << 10;
constexpr int kCombineSoloMaxCtas = 132;
template <int CH>
void launch_combine_h(dim3 grid, cudaStream_t stream, bool pdl, const Params& p) {
  static bool configured = false;
  if (!configured) {
    prepare_kernel(attn_combine_h<CH>, kCombineSoloSmem, false);
    configured = true;
  }
  launch(attn_combine_h<CH>, grid, CT, kCombineSoloSmem, stream, 1, pdl, p);
}

static void check_tensor(const torch::Tensor& x, at::ScalarType dt, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dt, name,
              " must be a contiguous CUDA tensor of dtype ", dt);
}

void attn_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
              torch::Tensor counters, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window,
              int64_t nsplit, int64_t cluster, int64_t unroll, int64_t rope, double qk_factor, double sm_scale,
              int64_t one_max, int64_t vcl, int64_t bal, int64_t seg, int64_t seg_ctas,
              int64_t seg_gap, int64_t dyn_perm, int64_t pf, int64_t vfold) {
  check_tensor(qkv, at::kBFloat16, "qkv");
  check_tensor(cache_loc, at::kLong, "cache_loc");
  check_tensor(seq_lens, at::kInt, "seq_lens");
  check_tensor(page_table, at::kInt, "page_table");
  check_tensor(k_cache, at::kFloat8_e4m3fn, "k_cache");
  check_tensor(v_cache, at::kFloat8_e4m3fn, "v_cache");
  check_tensor(k_scale, at::kFloat, "k_scale");
  check_tensor(v_scale, at::kFloat, "v_scale");
  check_tensor(inv_freq, at::kFloat, "inv_freq");
  check_tensor(part_o, at::kFloat, "part_o");
  check_tensor(part_ml, at::kFloat, "part_ml");
  check_tensor(out, at::kBFloat16, "out");
  check_tensor(counters, at::kInt, "counters");
  const bool fcl = L == 1 && window == 0 && cluster > 1;
  TORCH_CHECK(fcl ? (cluster == FCLW && nsplit % cluster == 0 && nsplit / cluster <= FCL_NCL)
                  : (cluster == 1 || (cluster == nsplit && cluster <= CLMAX)),
              "cluster must be 1, nsplit <= ", CLMAX, ", or ", FCLW, " for a full decode whose split count it divides");
  TORCH_CHECK(nsplit <= 512 || seg, "attn_combine<16> merges at most 512 splits");
  TORCH_CHECK(counters.numel() >= seq_lens.size(0) * (fcl ? Hq : Hkv / 2),
              "counters must hold one per request and head pair (per query head for full-decode clusters)");
  TORCH_CHECK(bal == 0 || (L == 1 && window == 0 && cluster == 1 && page_shift == 0 && nsplit > 1 &&
                           nsplit <= 64 && nsplit * 16 * 256 <= one_max && seq_lens.size(0) <= 32 &&
                           seq_lens.size(0) * (Hkv / 2) < bal &&
                           part_ml.numel() >= seq_lens.size(0) * Hq * nsplit * 2),
              "the balanced split serves long page-1 full decode of at most 32 requests, merged in its launch");
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = reinterpret_cast<const long long*>(cache_loc.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = part_ml.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.counters = counters.data_ptr<int>();
  p.L = static_cast<int>(L);
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.max_pages = static_cast<int>(page_table.size(1));
  p.page_shift = static_cast<int>(page_shift);
  p.window = static_cast<int>(window);
  p.nsplit = static_cast<int>(nsplit);
  p.rope = static_cast<int>(rope);
  p.qkv_stride = static_cast<int>(qkv.size(-1));
  p.qk_factor = static_cast<float>(qk_factor);
  p.sm_scale = static_cast<float>(sm_scale);
  p.batch = static_cast<int>(seq_lens.size(0));
  p.bal = static_cast<int>(bal);
  p.seg = static_cast<int>(seg);
  p.seg_gap = static_cast<int>(seg_gap);
  p.dyn_perm = static_cast<int>(dyn_perm);
  const int64_t units = seq_lens.size(0) * (Hkv / 2);
  const bool seg_ok = window == 0 && page_shift == 0 && cluster == 1 && Hq == 8 * Hkv && units <= 32 &&
                      seg_ctas > 0 && seg_gap >= 0 && nsplit == seg_ctas + units &&
                      part_o.numel() >= 16 * L * nsplit * 64 && part_ml.numel() >= 32 * L * nsplit &&
                      ((L > 1 && L <= 8 && unroll > 1 && counters.numel() >= SEG_CTR + SEG_SMS + 2) ||
                       (L == 1 && Hq == 16 && rope == 0 && qkv.size(-1) == 2304 && units <= DYN_UNITS &&
                        counters.numel() > DYN_CTR + (DYN_UNITS - 1) * DYN_PAD && dyn_perm > 0 && dyn_perm < seg_ctas &&
                        std::gcd(dyn_perm, seg_ctas) == 1));
  TORCH_CHECK(seg == 0 || seg_ok,
              "the segmented split serves the pipelined page-1 full verify and the TP8 full decode of at most 32 units");
  const int B = static_cast<int>(seq_lens.size(0));
  const int cl = static_cast<int>(cluster);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid = bal ? dim3(p.bal) : dim3(p.nsplit, p.Hkv / 2, B);
  const bool b1 = B == 1 && L == 8 && window == 0 && cl == 1 && !seg && unroll <= 1 && page_shift == 0 &&
                  !(pf & 2) && nsplit > 64 && nsplit <= 256 && B * Hq * L <= kCombineSoloMaxCtas;
  TORCH_CHECK(!b1 || (part_o.numel() >= B * nsplit * Hq * L * 32 && part_ml.numel() >= B * Hq * L * nsplit),
              "the B1 FP16-partial verify stores B nsplit Hq L rows of 64 FP16 and one FP32 weight per row and split");
  const bool one = L == 1 && window == 0 && nsplit > 1 && cl == 1 && nsplit * 16 * 256 <= one_max && !seg;
  if (L == 1 && window > 0) {
    const int span = std::min(p.window, p.max_pages << p.page_shift);
    const int per = ((span + p.nsplit - 1) / p.nsplit + TS - 1) / TS * TS;
    const int base = SW_MERGE_BYTES + 2 * 8 * 128 + 256 + 32 * 8;
    const int recv = RECV_BYTES + 16;  // pushed entries and their transaction mbarrier
    static bool configured[4] = {};
    static bool swt_configured = false;  // t1069-swt16: attention board c33d5fda's B16 sliding kernel
    static bool swt32_configured = false;  // t212-swt32sl: attention's B32 sliding kernel at 8 splits
    if (cl == 8 && p.nsplit == 8 && Hq == 16 && Hkv == 2 && page_shift == 0 && window == 2048 && rope &&
        p.qkv_stride == 2304) {
      run_kernel(attn_decode_swt<8, true>, swt_configured, grid, SW_NT, SWK_SMEM, stream, cl, p);
    } else if (cl == 1 && p.nsplit == 8 && Hq == 16 && Hkv == 2 && page_shift == 0 && window == 2048 && rope &&
               p.qkv_stride == 2304) {
      run_kernel(attn_decode_swt<8, false>, swt32_configured, grid, SW_NT, SWT_SMEM, stream, 1, p);
    } else if (per <= SW_TS) {
      if (cl > 1)
        run_kernel(attn_decode_sw<1, true>, configured[0], grid, SW_NT, SW_STAGE + base + recv, stream, cl, p);
      else
        run_kernel(attn_decode_sw<1, false>, configured[1], grid, SW_NT, SW_STAGE + base, stream, 1, p);
    } else {
      if (cl > 1)
        run_kernel(attn_decode_sw<2, true>, configured[2], grid, SW_NT, 2 * SW_STAGE + base + recv, stream, cl, p);
      else
        run_kernel(attn_decode_sw<2, false>, configured[3], grid, SW_NT, 2 * SW_STAGE + base, stream, 1, p);
    }
  } else if (L == 1) {
    const int smem = kDecStages * STAGE_BYTES + 2 * 8 * 128 + 256 + 32 * 8;
    const bool tp8 = Hq == 16 && Hkv == 2 && page_shift == 0 && !rope && p.qkv_stride == 2304;
    static bool configured[8] = {};
    TORCH_CHECK(!bal || tp8, "the balanced decode split serves the TP8 parameters");
    static bool seg_configured = false;
    if (seg)
      run_kernel(attn_decode_dyn<kDecStages>, seg_configured, dim3(static_cast<unsigned>(seg_ctas)), 128,
                 smem + SEG_PLAN_BYTES + 8 * 4, stream, 1, p);
    else if (bal)
      run_kernel(attn_decode<kDecStages, true, false, true, true>, configured[6], grid, 128, smem, stream, 1, p);
    else if (fcl && tp8 && (pf & 1))
      run_kernel(attn_decode<kFclStages, false, true, true, false, true>, configured[7], grid, 128,
                 smem + (kFclStages - kDecStages) * STAGE_BYTES + FCL_RECV * RECV_ROW * 4 + 16, stream, cl, p);
    else if (fcl && tp8)
      run_kernel(attn_decode<kDecStages, false, true, true>, configured[5], grid, 128,
                 smem + FCL_RECV * RECV_ROW * 4 + 16, stream, cl, p);
    else if (fcl)
      run_kernel(attn_decode<kDecStages, false, true>, configured[2], grid, 128,
                 smem + FCL_RECV * RECV_ROW * 4 + 16, stream, cl, p);
    else if (one && tp8)
      run_kernel(attn_decode<kDecStages, true, false, true>, configured[4], grid, 128, smem, stream, 1, p);
    else if (one)
      run_kernel(attn_decode<kDecStages, true>, configured[1], grid, 128, smem, stream, 1, p);
    else if (tp8)
      run_kernel(attn_decode<kDecStages, false, false, true>, configured[3], grid, 128, smem, stream, 1, p);
    else
      run_kernel(attn_decode<kDecStages, false>, configured[0], grid, 128, smem, stream, 1, p);
  } else {
    const int smem = kVerStages * STAGE_BYTES + 8192 + 2 * 64 * 64 + 8 * 256 + 8 * 32 * 8 + 2 * IR * TS * 4;
    static bool configured[10] = {};
    static bool vcl_configured = false;
#ifdef OKC_VFOLD
    if (vfold) {
      TORCH_CHECK(L == 8 && window == 2048 && rope && Hq == 16 && Hkv == 2 && page_shift == 0 &&
                      p.qkv_stride == 2304 && !seg && !bal &&
                      ((nsplit == 4 && cl == 1 && part_o.numel() >= B * Hq * L * nsplit * 32 &&
                        part_ml.numel() >= B * Hq * L * nsplit * 2) ||
                       (nsplit == 2 && cl == 2)),
                  "the folded sliding verify serves TP8 page-1 L = 8 windows of 2048 in 4 splits or a cluster of 2");
      static bool vf_configured[2] = {};
      if (nsplit == 4)
        run_kernel(attn_verify_vf<2, false>, vf_configured[0], dim3(4, p.Hkv, B), VF_WG * 128, VF_SMEM, stream, 1, p);
      else  // t1069 vf32ex: the B32 cluster-of-2 fold runs attn_verify's FP32 front (EX)
        run_kernel(attn_verify_vf<4, true, true>, vf_configured[1], dim3(2, p.Hkv, B), VF_WG * 128, VF_SMEM_C, stream, 2,
                   p);
    } else
#else
    TORCH_CHECK(!vfold, "this attention module was built without VFOLD (DEC_VFOLD = 0)");
#endif
    if (vcl) {
      TORCH_CHECK(L == 8 && window == 2048 && rope && nsplit == VCL && cl == VCL,
                  "the in-launch sliding verify merge serves L = 8 with RoPE and window 2048 in clusters of ", VCL);
      run_kernel(attn_verify_vcl, vcl_configured, dim3(VCL, p.Hkv, B), 256, VCL_LAUNCH_SMEM, stream, VCL, p);
    } else if (cl > 1)
      run_kernel(attn_verify<kVerStages, true, 1>, configured[0], grid, 256, smem, stream, cl, p);
    else if (window == 0) {
      const int vt_bufs = unroll > 1 ? NVT : 2;  // V^T buffers per warpgroup
      const int lean_smem = kVerStages * STAGE_BYTES + 2 * vt_bufs * VT_BYTES + 2 * 64 * 64 + 8 * 256 +
                            8 * 32 * 8 + IR * TS * 4 + kVerStages * 8;
      static bool seg_configured = false, segh_configured = false;
      if (seg && units <= SEGH_MAX_UNITS)  // segh: strict on v16f (t-1070 ABBA100 1.003808), lean on v32f (1.001873)
        run_kernel(attn_verify_seg<kVerStages, true>, segh_configured, dim3(static_cast<unsigned>(seg_ctas)), 256,
                   lean_smem + SEG_PLAN_BYTES, stream, 1, p);
      else if (seg)
        run_kernel(attn_verify_seg<kVerStages>, seg_configured, dim3(static_cast<unsigned>(seg_ctas)), 256,
                   lean_smem + SEG_PLAN_BYTES, stream, 1, p);
      else if (unroll > 1 && page_shift == 0)
        run_kernel(attn_verify_lean<kVerStages, true>, configured[4], grid, 256, lean_smem, stream, 1, p);
      else if (unroll > 1)
        run_kernel(attn_verify_lean<kVerStages, false>, configured[5], grid, 256, lean_smem, stream, 1, p);
      else if (page_shift == 0 && (pf & 2))
        run_kernel(attn_verify_lean_short<kVerStages, true, true>, configured[8], grid, 256, lean_smem, stream, 1, p);
      else if (b1)
        run_kernel(attn_verify_lean_short<kVerStages, true, true, true>, configured[9], grid, 256, lean_smem, stream, 1, p);
      else if (page_shift == 0)
        run_kernel(attn_verify_lean_short<kVerStages, true>, configured[6], grid, 256, lean_smem, stream, 1, p);
      else
        run_kernel(attn_verify_lean_short<kVerStages, false>, configured[7], grid, 256, lean_smem, stream, 1, p);
    } else if (unroll > 1)
      run_kernel(attn_verify<kVerStages, false, 4>, configured[1], grid, 256, smem, stream, 1, p);
    else if (L == 8 && window == 2048 && rope) {
      const int single_smem = 2 * TS * 128 + 4096 + 64 * 64 + 8 * 128 + 8 * 32 * 8 + IR * TS * 4;
      run_kernel(attn_verify<2, false, 1, 2048, 1>, configured[3], dim3(p.nsplit, p.Hkv, B), 128, single_smem, stream, 1, p);
    }
    else
      run_kernel(attn_verify<kVerStages, false, 1>, configured[2], grid, 256, smem, stream, 1, p);
  }
  if (nsplit > 1 && cl == 1 && !one) {
    const bool pdl = nsplit <= 256;
    if (seg && L == 1)  // one CTA per row (attn_combine_seg's warp per row is too few CTAs for the decode)
      launch(attn_combine_dseg, dim3(B * Hq), CT, 0, stream, 1, true, p);
#ifdef OKC_VFOLD
    else if (vfold)  // attn_verify_vf's 4 H16 partials (FP16 O / l, FP32 (max, sum))
      launch(attn_combine_small8_h16, dim3(B * Hq * L / 8), 256, 0, stream, 1, pdl, p);
#endif
    else if (seg) {  // 16-wide rounds: attn_combine_small's registers (32-wide ones take 155, one CTA an SM)
      if (B * Hq * L / 8 > 264)  // past one wave of NB = 16 (2 CTAs an SM over 132): NB = 8 at 3-4 an SM
        launch(attn_combine_seg8, dim3(B * Hq * L / 8), 256, 0, stream, 1, true, p);
      else
        launch(attn_combine_seg, dim3(B * Hq * L / 8), 256, 0, stream, 1, true, p);
    }
    else if (b1) {  // attn_verify_lean_short's B1 FP16 normalized partials: one solo-SM CTA per row
      if (nsplit <= 128)
        launch_combine_h<4>(dim3(B * Hq * L), stream, pdl, p);
      else
        launch_combine_h<8>(dim3(B * Hq * L), stream, pdl, p);
    }
    else if (nsplit <= 8)
      launch(attn_combine_small8t<false>, dim3(B * Hq * L / 16), 256, 0, stream, 1, pdl, p);
    else if (nsplit <= CS_MAX)
      launch(attn_combine_small, dim3(B * Hq * L / 8), 256, 0, stream, 1, pdl, p);
    else if (nsplit <= 64)
      launch(attn_combine<2>, dim3(B * Hq * L), CT, 0, stream, 1, pdl, p);
    else if (nsplit <= 128)
      launch(attn_combine<4>, dim3(B * Hq * L), CT, 0, stream, 1, pdl, p);
    else if (nsplit <= 256)
      launch(attn_combine<8>, dim3(B * Hq * L), CT, 0, stream, 1, pdl, p);
    else
      launch(attn_combine<16>, dim3(B * Hq * L), CT, 0, stream, 1, pdl, p);
  }
}

void qkv_attn_t1(torch::Tensor x, torch::Tensor wb, torch::Tensor wn, torch::Tensor esc, int64_t base4,
                 torch::Tensor ll, torch::Tensor ctr, int64_t epoch_index,
                 torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                 torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
                 int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t nsplit,
                 int64_t rope, double qk_factor, double sm_scale) {
  check_tensor(x, at::kBFloat16, "x");
  check_tensor(wb, at::kByte, "wb");
  check_tensor(wn, at::kByte, "wn");
  check_tensor(esc, at::kInt, "esc");
  check_tensor(ll, at::kLong, "ll");
  check_tensor(ctr, at::kInt, "ctr");
  check_tensor(cache_loc, at::kLong, "cache_loc");
  check_tensor(seq_lens, at::kInt, "seq_lens");
  check_tensor(page_table, at::kInt, "page_table");
  check_tensor(k_cache, at::kFloat8_e4m3fn, "k_cache");
  check_tensor(v_cache, at::kFloat8_e4m3fn, "v_cache");
  check_tensor(k_scale, at::kFloat, "k_scale");
  check_tensor(v_scale, at::kFloat, "v_scale");
  check_tensor(inv_freq, at::kFloat, "inv_freq");
  TORCH_CHECK(x.numel() == QA_K && wb.numel() == (int64_t)QA_N * QA_K && wn.numel() == (int64_t)QA_N * QA_K / 2 &&
                  esc.dim() == 3 && esc.size(0) == QA_N / 8 && esc.size(2) == 2 &&
                  ll.numel() >= QA_LL_WORDS + QA_PART_WORDS && epoch_index >= 0 && epoch_index < ctr.numel() &&
                  seq_lens.size(0) == 1,
              "qkv_attn_t1: bad shapes");
  TORCH_CHECK(Hq == 16 && Hkv == 2 && window > 0 && nsplit >= 2 && nsplit <= CLMAX && QA_CTAS % nsplit == 0,
              "qkv_attn_t1: one head pair, a sliding window, 2..CLMAX splits dividing the projection grid");
  QAParams a = {};
  Params& p = a.p;
  p.cache_loc = reinterpret_cast<const long long*>(cache_loc.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.L = 1;
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.max_pages = static_cast<int>(page_table.size(1));
  p.page_shift = static_cast<int>(page_shift);
  p.window = static_cast<int>(window);
  p.nsplit = static_cast<int>(nsplit);
  p.rope = static_cast<int>(rope);
  p.qkv_stride = QA_N;
  p.qk_factor = static_cast<float>(qk_factor);
  p.sm_scale = static_cast<float>(sm_scale);
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.wb = reinterpret_cast<const uint4*>(wb.data_ptr());
  a.wn = reinterpret_cast<const uint4*>(wn.data_ptr());
  a.esc = reinterpret_cast<const uint2*>(esc.data_ptr());
  a.cap = static_cast<int>(esc.size(1));
  a.base4 = static_cast<uint32_t>(base4);
  a.ll = reinterpret_cast<uint64_t*>(ll.data_ptr());
  a.epoch = ctr.data_ptr<int>() + epoch_index;
  static bool configured = false;
  if (!configured) {
    prepare_kernel(qkv_attn_t1_kernel, QA_SMEM, false);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(Hkv * nsplit + QA_CTAS));
  cfg.blockDim = dim3(SW_NT);
  cfg.dynamicSmemBytes = QA_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  // t-1051 fe-nocl: no cluster launch; the front-epilogue removed every cluster operation from qkv_attn_t1
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_attn_t1_kernel, a));
}
"""

_ATTN_CPP = r"""
void attn_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
              torch::Tensor counters, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window,
              int64_t nsplit, int64_t cluster, int64_t unroll, int64_t rope, double qk_factor, double sm_scale,
              int64_t one_max, int64_t vcl, int64_t bal, int64_t seg, int64_t seg_ctas,
              int64_t seg_gap, int64_t dyn_perm, int64_t pf, int64_t vfold);
void qkv_attn_t1(torch::Tensor x, torch::Tensor wb, torch::Tensor wn, torch::Tensor esc, int64_t base4,
                 torch::Tensor ll, torch::Tensor ctr, int64_t epoch_index,
                 torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                 torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
                 int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t nsplit,
                 int64_t rope, double qk_factor, double sm_scale);
"""

_SMS = 132
_DEC_SLIDING_CTAS_PER_SM = 1
_DEC_FULL_CTAS_PER_SM = 4
_DEC_ONE_CTAS_PER_SM = 3
_VER_CTAS_PER_SM = 2
_DEC_MIN_SPLIT = 160  # c23: d1f FCL 432 -> 320 splits (VS dmin160, q577157867)
_DEC_FCL_FALLBACK_SPLIT = 256  # FCL split length retried where 192 overflows the one-wave cluster cap (_nsplit)
_VER_MIN_SPLIT = 128
_CLUSTER_MAX = 16
_CLUSTER_CTAS = 32  # sliding verify (B16's 128-CTA cluster grid measured 5 us slower than the combine)
_DEC_CLUSTER_CTAS = 128  # sliding decode B16/B32: the cluster merge ends 1.0-1.6 us before the combine did
_DEC_SLIDING_MIN_SPLIT = 128
_UNROLL_MIN_STAGES = 16
_VER_SEG = 1
_SEG_CTAS = 2 * _SMS
_SEG_GAP = 7
_SEG_MIN_UNITS = 9
_SEG_MIN_STAGES = 24
_DEC_SEG = 1
_DEC_SEG_CTAS = 4 * _SMS
_DEC_SEG_GAP = 1
_DEC_SEG_MIN_UNITS = 9
_DEC_SEG_MIN_STAGES = 24
_DEC_SEG_STRIDE = 83
_VER_SLIDING_WIDE_UNITS = 32
_VER_SLIDING_WIDE_SLOTS = 198
_ONE_MAX = 128 << 10
# NEARBY-0315 (t-1029 piece C15): nearby batch 15 takes the folded sliding verify too (B = 17 would need a
# second wave of attn_verify_vf<2, false> CTAs)
# NEARBY-0315 (t-1029 pieces V2/V3): nearby batches 17..31 and 33 take vf32ex's 2-CTA fold (4 B <= 132
# CTAs, one wave)
_VFOLD_SPLITS = {15: 4, 16: 4, **dict.fromkeys(range(17, 32), 2), 32: 2, 33: 2}  # t1069 vf32ex: B32 sliding verify on the 2-CTA fold with the FP32 front
_VFOLD_CLUSTER = 2
_FCL = 16
_FCL_MIN_SPLIT = 128
_FCL_MAX_CLUSTERS = 28
ATTN_COUNTERS = 4096
_COMBINE_PDL_SPLITS = 256
_PDL_ROUND_DOWN_MAX = 320
_VCL = 16
_DEC_BAL = 1
_PF_DEC = True
_PF_VER = False  # t44a-pfd: PF on B=1 decode only (paired v1f 0.9931 with PF on verify)
_BAL_MIN_STAGES = 24


def _inv_freq(theta, device):
    """RoPE frequencies, computed as the reference does (a config constant, not input data)."""
    if theta:
        return (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return torch.zeros(32, dtype=torch.float32, device=device)


_VS_NSPLIT = {(1, True, 32): 8, (1, True, 16): 8, (1, True, 33): 8, (1, True, 17): 8}  # t1025-swt8c44r: d16s 8 splits in one 8-CTA cluster on attn_decode_swt<8, true>; NEARBY-0315 F + F17: d33s (natural 4) and d17s (natural 7) take 8 splits


def _nsplit(batch, hkv, q_len, window, max_tokens):
    n = _nsplit_base(batch, hkv, q_len, window, max_tokens)
    o = _VS_NSPLIT.get((q_len, bool(window), batch * (hkv // 2)))
    if o is None:
        return n
    span = min(window + q_len - 1, max_tokens) if window else max_tokens
    return max(1, min(o, span, 512))


def _nsplit_base(batch, hkv, q_len, window, max_tokens):
    units = batch * (hkv // 2)
    span = min(window + q_len - 1, max_tokens) if window else max_tokens
    if q_len == 1:
        min_split = _DEC_SLIDING_MIN_SPLIT if window else _DEC_MIN_SPLIT
        per_sm = _DEC_SLIDING_CTAS_PER_SM if window else _DEC_FULL_CTAS_PER_SM
    else:
        min_split = 64 if window and q_len == 8 else _VER_MIN_SPLIT
        per_sm = 1 if window else _VER_CTAS_PER_SM
    by_len = max(1, -(-span // min_split))
    slots = _SMS * per_sm
    if window and q_len > 1 and units >= _VER_SLIDING_WIDE_UNITS:
        slots = _VER_SLIDING_WIDE_SLOTS
    n = min(by_len, max(1, slots // units), 512)  # attn_combine<16> covers 512 split slots
    if q_len == 1 and not window and n > 1 and n * 16 * 256 <= _ONE_MAX:
        n = min(by_len, max(1, (_SMS * _DEC_ONE_CTAS_PER_SM) // units))
    if q_len == 1 and not window and n >= _FCL_MIN_SPLIT:
        for ms in (min_split, _DEC_FCL_FALLBACK_SPLIT) if min_split < _DEC_FCL_FALLBACK_SPLIT else (min_split,):
            nn = min(max(1, -(-span // ms)), max(1, slots // units), 512)
            if nn < _FCL_MIN_SPLIT:
                break
            up = -(-nn // _FCL) * _FCL
            m = up if up * units <= slots else nn // _FCL * _FCL
            if units * m <= _FCL * _FCL_MAX_CLUSTERS:
                return m
    if q_len > 1 and not window and _COMBINE_PDL_SPLITS < n <= _PDL_ROUND_DOWN_MAX:
        n = _COMBINE_PDL_SPLITS
    return n


_MOE_CPP = r"""
void moe_init();
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                 torch::Tensor w13q, torch::Tensor w13s, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw,
                 torch::Tensor meta, torch::Tensor items, torch::Tensor sorted_route, torch::Tensor route_pos,
                 torch::Tensor xperm, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor lo,
                 int64_t cnt, int64_t nslots, int64_t hot, double eps, int64_t pdl, int64_t routed,
                 torch::Tensor prew, double pre_eps, bool pos13, bool pos2, torch::Tensor p8_ready,
                 torch::Tensor route_flag, bool flagged, bool routes_wait,
                 torch::Tensor w13s6, torch::Tensor gs13_6, bool six13, torch::Tensor w2s6, torch::Tensor gs2_6,
                 bool six2, torch::Tensor w13qh, torch::Tensor w2qh, torch::Tensor panel);
void moe_route(torch::Tensor ids, torch::Tensor lo, int64_t cnt, torch::Tensor meta, torch::Tensor items,
               torch::Tensor sorted_route, torch::Tensor route_pos, bool wide);
void proj_forward(torch::Tensor x, torch::Tensor wf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                  int64_t n, int64_t plan);
"""

_MOE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float bf16f(float x) { return x; }  // fp32-1730: FP32 intermediate
__device__ __forceinline__ float bf16q(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // q/k round to BF16 before FP8 (cache output)

#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ float okc_tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float okc_silu_mul(float g, float u) { const float h = 0.5f * g; return fmaf(h, okc_tanh_approx(h), h) * u; }

namespace {

constexpr int H = 4096;          // d_hidden == d_expert
constexpr int KG = H / 64;       // k-groups of 64 along K
constexpr int MAXE = 32;         // local experts per rank
constexpr int TOPK = 8;          // routes per token
constexpr int NITEMS = 1 + 3 * MAXE;  // meta slot holding the work item count
constexpr int NWIDE = NITEMS + 1;     // meta slot holding the wide hot-path item count
constexpr int QCTR = NWIDE + 1;       // meta slot: hot_fused's unit counter (route_kernel zeroes it)
constexpr int DONE13 = QCTR + 1;      // meta slots 2i, 2i + 1: hot item i's finished w13 units per w2 K half
constexpr int HT = 32;           // tokens per hot-path item; above 128 tokens an expert with more takes wide items
constexpr int WT = 64;           // most tokens per wide hot-path item (wgmma N <= 64)
constexpr int WCAP = 16;         // most CTA rows of a wide_gemm grid (it loops over further items)
constexpr int MT = 8;            // tokens per T=9..32 split-path item (one n8 B operand)
constexpr int MID_READY = DONE13;  // meta slots s * MID_PASSES + p: T=9..32 mid_w13 units done with slot s's item p
constexpr int MID_PASSES = 4;      // 8-token items per slot at T <= 32
constexpr int MID_ITEMS = 64;      // most route items at T <= 32 (32 + T)
constexpr int MID_TAB = MID_READY + MAXE * MID_PASSES;
static_assert(MID_TAB % 4 == 0, "int4 table entries");
constexpr int HNS = 4;           // hot-path ring stages (divides both K loops: no tail guard)
constexpr int XROW = 144;        // bytes per token row of a staged k-group: 128 + 16 (conflict-free reads)

__device__ __forceinline__ uint64_t l2_ef() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ uint4 ld_stream4(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(l2_ef()));
  return v;
}

__device__ __forceinline__ uint2 ld_stream2(const uint2* p) {
  uint2 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_ef()));
  return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// L1-allocating 16 B activation copy (hotw13ca pattern): x staged in smem is re-read
// by the mma loop, so .ca beats .cg's L2-only path. Data-identical, hint only.
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_w(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(l2_ef()) : "memory");
}

__device__ __forceinline__ void cp_async4_w(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "l"(l2_ef()) : "memory");
}

__device__ __forceinline__ void cp_async8_w(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;" :: "r"(dst), "l"(src), "l"(l2_ef()) : "memory");
}
__device__ __forceinline__ uint32_t thread_saddr(uint32_t a) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return a + (t >> 30);
}

__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_w(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_ef()) : "memory");
}

@WGMMA_RS@

__device__ __forceinline__ uint32_t tile_word(uint32_t sw, bool odd) {
  return odd ? __funnelshift_r(sw, sw, 8) : sw;
}

template <bool BROADCAST = true>
__device__ __forceinline__ void tile_scales(uint32_t sw, bool odd, uint32_t& slo, uint32_t& shi) {
  const uint32_t C119 = 0x7B007B00u;  // BF16 2^119 in both halves
  const uint32_t v = tile_word(sw, odd);
  const uint32_t bits = (v & 0x07F007F0u) | ((v << 4) & 0x80008000u);
  const uint32_t S = bmul2(bmul2(bits, C119), C119);
  if constexpr (BROADCAST) {
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }"
        : "=r"(slo), "=r"(shi) : "r"(S));
  } else {
    slo = __byte_perm(S, 0u, 0x1010);
    shi = __byte_perm(S, 0u, 0x3232);
  }
}

__device__ __forceinline__ void pos_scales(uint32_t sw, bool odd, uint32_t& slo, uint32_t& shi) {
  uint32_t bias, s;
  asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
  asm("lop3.b32 %0, %1, 0x07F007F0, %2, 0xEA;" : "=r"(s) : "r"(tile_word(sw, odd)), "r"(bias));
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }"
      : "=r"(slo), "=r"(shi) : "r"(s));
}

__device__ __forceinline__ void pos_scales6(uint32_t sw, bool odd, uint32_t& slo, uint32_t& shi) {
  uint32_t bias, s;
  asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
  const uint32_t v = odd ? __funnelshift_r(sw, sw, 6) : sw;
  asm("lop3.b32 %0, %1, 0x03F003F0, %2, 0xEA;" : "=r"(s) : "r"(v), "r"(bias));
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }"
      : "=r"(slo), "=r"(shi) : "r"(s));
}

__device__ __forceinline__ uint32_t six_part(uint32_t w, int j) {
  return (w << (4 * j + 4)) & (0x000F000Fu << (4 * j + 4));
}

__device__ __forceinline__ uint32_t ring_word6(const unsigned char* st, uint32_t sdst, int s, uint32_t& w3) {
  if (s == 3) return w3;
  const uint32_t sw = *reinterpret_cast<const uint32_t*>(st + sdst);
  w3 = (s == 0 ? 0u : w3) | six_part(sw, s);
  return sw;
}

template <bool POS>
__host__ __device__ constexpr float hot_unscale() { return POS ? 4194304.0f : 256.0f; }  // 2^22, 2^8

@DECODE_STEP@

template <int NT>
struct Frag {
  uint4 w[NT];  // NT adjacent m16 tiles of a packed 64-row tile
  uint2 s;
  uint4 x[2];  // 16 BF16 activations of token g
};

enum XLoad { XLDG, XCA, XCG, XSH };

template <XLoad XL>
__device__ __forceinline__ void load_x(uint4 (&x)[2], const __nv_bfloat16* xk) {
  const uint4* xp = reinterpret_cast<const uint4*>(xk);
  if constexpr (XL == XLDG) {
    x[0] = __ldg(xp);
    x[1] = __ldg(xp + 1);
  } else if constexpr (XL == XCA) {
    x[0] = __ldca(xp);
    x[1] = __ldca(xp + 1);
  } else if constexpr (XL == XCG) {
    x[0] = __ldcg(xp);
    x[1] = __ldcg(xp + 1);
  } else {
    x[0] = xp[0];
    x[1] = xp[1];
  }
}

template <int NT>
__device__ __forceinline__ void load_w(Frag<NT>& f, const uint4* w, const uint32_t* s) {
#pragma unroll
  for (int t = 0; t < NT; ++t) f.w[t] = ld_stream4(w + t * 32);
  if constexpr (NT == 2) {
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(f.s.x) : "l"(s));
  } else {
    f.s = ld_stream2(reinterpret_cast<const uint2*>(s));
  }
}

template <int NT, XLoad XL>
__device__ __forceinline__ void load_frag(Frag<NT>& f, const uint4* w, const uint32_t* s, const __nv_bfloat16* x) {
  load_w(f, w, s);
  load_x<XL>(f.x, x);
}

template <int NT, bool POS = false, bool SIX = false, bool HOT = false>
__device__ __forceinline__ void compute_frag(const Frag<NT>& f, float (&acc)[NT][4]) {
  static_assert(!SIX || POS, "six-bit scale words: positive normal banks");
  uint32_t slo[NT], shi[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const uint32_t sw = (t < 2) ? f.s.x : f.s.y;
    if constexpr (SIX) {
      pos_scales6(sw, t & 1, slo[t], shi[t]);
    } else if constexpr (POS) {
      pos_scales(sw, t & 1, slo[t], shi[t]);
    } else {
      tile_scales<false>(sw, t & 1, slo[t], shi[t]);
    }
  }
  const uint32_t xs[8] = {f.x[0].x, f.x[0].y, f.x[0].z, f.x[0].w, f.x[1].x, f.x[1].y, f.x[1].z, f.x[1].w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      uint32_t a[4];
      if constexpr (HOT)
        decode_step_hot(f.w[t], j, slo[t], shi[t], a);
      else
        decode_step(f.w[t], j, slo[t], shi[t], a);
      mma16816(acc[t], a[0], a[1], a[2], a[3], xs[2 * j], xs[2 * j + 1]);
    }
  }
}

__device__ __forceinline__ int wide_kperm(int k) {
  return (k & ~63) | (((k >> 1) & 7) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}

__global__ void route_kernel(const int* __restrict__ ids, int n_routes, const int* __restrict__ lo_ptr, int cnt,
                             int* __restrict__ meta, int* __restrict__ items, int* __restrict__ sorted_route,
                             int* __restrict__ route_pos, int ch, bool wide) {
  const int lo = __ldg(lo_ptr);
  __shared__ int s_cnt[MAXE], s_base[MAXE], s_cur[MAXE];
  const int tid = threadIdx.x;
  const int nzero = 1 + max(2 * (MAXE + (n_routes + ch - 1) / ch), MAXE * MID_PASSES);
  for (int i = tid; i < nzero; i += blockDim.x) meta[QCTR + i] = 0;
  if (tid < MAXE) { s_cnt[tid] = 0; s_cur[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < n_routes; r += blockDim.x) {
    const int e = (ids[r] - lo) & 255;
    if (e < cnt) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = s_cnt[tid];
    const bool split = wide && c > ch;
    const int ni = split ? (c + WT - 1) / WT : (c + ch - 1) / ch;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    const int excl = incl - c;
    s_base[tid] = excl;
    int slot = 0, istart = 0, nitems = 0, estart = 0, nent = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      const int nj = __shfl_sync(0xffffffffu, ni, j);
      const bool before = cj > c || (cj == c && j < tid);
      slot += before;
      istart += before ? nj : 0;
      nitems += nj;
      estart += before ? (nj + 1) >> 1 : 0;
      nent += (nj + 1) >> 1;
    }
    const int n = __popc(__ballot_sync(0xffffffffu, c > 0));
    if (c > 0) {
      meta[1 + slot] = tid;
      meta[1 + MAXE + slot] = excl;
      meta[1 + 2 * MAXE + slot] = c;
    }
    for (int k = 0; k < ni; ++k)
      items[istart + k] = split ? ((k * c / ni) << 12) | (((k + 1) * c / ni - k * c / ni) << 5) | slot
                                : ((k * ch) << 5) | slot;
    if (ch == MT) {  // vs-prodtable: the paired entries (even passes) mid16 reads
      for (int k = 0; 2 * k < ni; ++k)
        reinterpret_cast<int4*>(meta + MID_TAB + 4)[estart + k] =
            make_int4(tid, excl + 2 * MT * k, min(2 * MT, c - 2 * MT * k), slot * MID_PASSES + 2 * k);
    }
    int nwide = split ? ni : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nwide += __shfl_xor_sync(0xffffffffu, nwide, o);
    if (tid == 0) {
      meta[0] = n;
      meta[NITEMS] = nitems;
      meta[NWIDE] = nwide;
      if (ch == MT) meta[MID_TAB] = nent;
    }
  }
  __syncthreads();
  for (int r = tid; r < n_routes; r += blockDim.x) {
    const int e = (ids[r] - lo) & 255;
    int p = -1;
    if (e < cnt) {
      p = s_base[e] + atomicAdd(&s_cur[e], 1);
      sorted_route[p] = r;
    }
    route_pos[r] = p;
  }
}

__device__ __forceinline__ void prenorm_row(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                            float eps, __nv_bfloat16* xs, float* red) {
  constexpr int D = H;
  float gain[2][8];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (threadIdx.x + p * 256) * 8));
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) gain[p][j] = __bfloat162float(__float2bfloat16_rn(1.0f + __bfloat162float(wb[j])));
  }
  pdl_wait();
  float v[2][8];
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4 xv;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(x + (threadIdx.x + p * 256) * 8) : "memory");
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[p][j] = __bfloat162float(xb[j]);
      ss = fmaf(v[p][j], v[p][j], ss);
    }
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  float total = red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) total += red[i];
  const float inv = rsqrtf(total / D + eps);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4 packed;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16_rn((v[p][j] * inv) * gain[p][j]);
    *reinterpret_cast<uint4*>(xs + (threadIdx.x + p * 256) * 8) = packed;
  }
  __syncthreads();
}

template <bool GLU, int NW, int NT, bool DIRECT = false, bool PRENORM = false, bool POS = false>
__global__ void __launch_bounds__(NW * 32, 3) expert_gemm(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ sorted_route,
    void* __restrict__ outp, int rtiles, const int* __restrict__ lo_ptr = nullptr,
    int* __restrict__ direct_pos = nullptr, const __nv_bfloat16* __restrict__ nrm_w = nullptr,
    float nrm_eps = 0.0f) {
  constexpr bool FUSED = DIRECT && PRENORM;
  static_assert(!FUSED || GLU, "the fused norm maps 256 threads like pre_expert_kernel");
  static_assert(NW == 8, "the M=9..32 experts are mid_w13 and mid_w2");
  constexpr XLoad XL = FUSED ? XSH : (PRENORM ? XCA : XLDG);
  constexpr int KGW = KG / NW;
  if constexpr (GLU) pdl_trigger();  // at M=1, w2_direct may start staging its weights
  constexpr int PART = NT * 128;
  const int s = blockIdx.y;
  int e, off, T;
  if constexpr (DIRECT) {
    e = (meta[s] - __ldg(lo_ptr)) & 255;
    const bool local = e < MAXE;
    if constexpr (GLU) {
      if (!local && blockIdx.x == 0 && threadIdx.x == 0) {
        if constexpr (PRENORM) pdl_wait();
        direct_pos[s] = -1;
      }
    }
    if (!local) {
      if constexpr (PRENORM) {
        if (blockIdx.x == 0 && s == 0) pdl_wait();
      }
      return;
    }
    off = s;
    T = 1;
  } else {
    if (s >= meta[0]) {
      if constexpr (PRENORM) {
        if (s == 0 && blockIdx.x == 0) pdl_wait();
      }
      return;
    }
    e = meta[1 + s];
    off = meta[1 + MAXE + s];
    T = meta[1 + 2 * MAXE + s];
  }
  const int rt = blockIdx.x / (4 / NT), half = blockIdx.x % (4 / NT);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  __shared__ float red[NW * PART];
  __shared__ __align__(16) __nv_bfloat16 xs[FUSED ? H : 8];  // FUSED: the normed row
  const size_t tile = (size_t)e * rtiles + rt;
  const int kg0 = warp * KGW;
  const int n = min(g, T - 1);
  const __nv_bfloat16* xk =
      (FUSED ? xs : act + (size_t)(GLU ? (DIRECT ? 0 : (sorted_route[off + n] >> 3)) : (off + n)) * H) +
      kg0 * 64 + c * 16;
  const uint4* wk = wq + (tile * KG + kg0) * 128 + half * NT * 32 + lane;
  const uint32_t* sk = reinterpret_cast<const uint32_t*>(wsf) + (tile * KG + kg0) * 64 + lane * 2 + half;
  const float gsc = gs[e] * hot_unscale<POS>();
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;

  Frag<NT> f[2];
  if constexpr (PRENORM) {
    load_w(f[0], wk, sk);
    if constexpr (FUSED) {
      prenorm_row(act, nrm_w, nrm_eps, xs, red);
    } else {
      pdl_wait();
    }
    load_x<XL>(f[0].x, xk);
  } else {
    load_frag<NT, XL>(f[0], wk, sk, xk);
  }
  if constexpr (DIRECT && GLU) {
    if (blockIdx.x == 0 && threadIdx.x == 0) direct_pos[s] = s;  // after the wait above (PRENORM)
  }
#pragma unroll
  for (int i = 0; i < KGW; ++i) {
    if (i + 1 < KGW) load_frag<NT, XL>(f[(i + 1) & 1], wk + (i + 1) * 128, sk + (i + 1) * 64, xk + (i + 1) * 64);
    compute_frag<NT, POS>(f[i & 1], acc);
  }

  float* rw = red + warp * PART;
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int r = 0; r < 4; ++r) rw[(t * 4 + r) * 32 + lane] = acc[t][r];
  __syncthreads();

  const int tid = threadIdx.x;
  if (GLU) {
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
    const int tpair = tid >> 7, r = (tid >> 5) & 3, ln = tid & 31;
    const int gpos = (2 * tpair * 4 + r) * 32 + ln;
    const int upos = gpos + 4 * 32;
    float gv = 0.0f, uv = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      gv += red[w * PART + gpos];
      uv += red[w * PART + upos];
    }
    const int n2 = 2 * (ln & 3) + (r & 1);
    if (n2 < T) {
      gv *= gsc;
      uv *= gsc;
      const float h = okc_silu_mul(bf16f(gv), bf16f(uv));
      const int col = NT * 8 * blockIdx.x + 16 * tpair + (ln >> 2) + 8 * (r >> 1);
      out[(size_t)(off + n2) * H + col] = __float2bfloat16_rn(h);
    }
  } else {
    float* out = reinterpret_cast<float*>(outp);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pos = tid + NW * 32 * q;
      const int ln = pos & 31, r = (pos >> 5) & 3, t = pos >> 7;
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * PART + pos];
      const int n2 = 2 * (ln & 3) + (r & 1);
      if (n2 < T) {
        const int col = NT * 16 * blockIdx.x + 16 * t + (ln >> 2) + 8 * (r >> 1);
        out[(size_t)(off + n2) * H + col] = v * gsc;
      }
    }
  }
}

__device__ __forceinline__ void load_slot_frag(Frag<2>& f, const uint4* wp, const uint32_t* sp,
                                               const __nv_bfloat16* xrow, int kg, int lane, int c) {
  load_w(f, wp + (size_t)kg * 128 + lane, sp + kg * 64 + lane * 2);
  if (xrow != nullptr) {
    load_x<XCA>(f.x, xrow + kg * 64 + c * 16);
  } else {
    f.x[0] = make_uint4(0u, 0u, 0u, 0u);
    f.x[1] = make_uint4(0u, 0u, 0u, 0u);
  }
}

template <int J>
__device__ __forceinline__ void load_w6(Frag<2>& f, const uint4* w, const uint32_t* s) {
  f.w[0] = ld_stream4(w);
  f.w[1] = ld_stream4(w + 32);
  if constexpr (J < 3) asm("ld.global.cs.u32 %0, [%1];" : "=r"(f.s.x) : "l"(s));
}

template <int J>
__device__ __forceinline__ void load_slot_frag6(Frag<2>& f, const uint4* wp, const uint32_t* sp,
                                                const __nv_bfloat16* xrow, int kg, int lane, int c) {
  load_w6<J>(f, wp + (size_t)kg * 128 + lane, sp + (kg >> 2) * 192 + J * 64 + lane * 2);
  if (xrow != nullptr) {
    load_x<XCA>(f.x, xrow + kg * 64 + c * 16);
  } else {
    f.x[0] = make_uint4(0u, 0u, 0u, 0u);
    f.x[1] = make_uint4(0u, 0u, 0u, 0u);
  }
}

template <bool POS, bool SIX>
__device__ __forceinline__ void mid_w13_run(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, __nv_bfloat16* __restrict__ out, int* __restrict__ ready) {
  constexpr int NW = 4, NT = 2, KGW = KG / NW, PART = NT * 128;
  constexpr int XT = 2 * H / (NT * 16);  // columns per item
  pdl_trigger();
  __shared__ float red[NW * PART];
  __shared__ int s_n, s_e[MID_ITEMS], s_off[MID_ITEMS], s_T[MID_ITEMS], s_r[MID_ITEMS];
  const int tid = threadIdx.x;
  if (tid < MID_ITEMS) {
    const int n = __ldcg(meta + NITEMS);
    if (tid == 0) s_n = n;
    if (tid < n) {
      const int item = __ldcg(items + tid);
      const int slot = item & 31, first = item >> 5;
      s_e[tid] = __ldcg(meta + 1 + slot);
      s_off[tid] = __ldcg(meta + 1 + MAXE + slot) + first;
      s_T[tid] = min(MT, __ldcg(meta + 1 + 2 * MAXE + slot) - first);
      s_r[tid] = slot * MID_PASSES + first / MT;
    }
  }
  __syncthreads();
  const int units = s_n * XT;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int kg0 = warp * KGW;
  bool waited = false;
  for (int u = blockIdx.x; u < units; u += gridDim.x) {
    const int s = u / XT, bx = u - s * XT;
    const int e = s_e[s], off = s_off[s], T = s_T[s];
    const size_t tile = (size_t)e * (2 * H / 64) + bx / 2;
    const uint4* wp = wq + tile * (KG * 128) + (bx % 2) * NT * 32;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(wsf) + tile * (SIX ? KG / 4 * 192 : KG * 64) + bx % 2;
    const float gsc = gs[e] * hot_unscale<POS>();
    const __nv_bfloat16* xrow = g < T ? act + (size_t)(__ldcg(sorted_route + off + g) >> 3) * H : nullptr;
    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;

    Frag<NT> f[2];
    if constexpr (SIX) {
      load_slot_frag6<0>(f[0], wp, sp, nullptr, kg0, lane, c);
    } else {
      load_slot_frag(f[0], wp, sp, nullptr, kg0, lane, c);
    }
    if (!waited) {
      pdl_wait();
      waited = true;
    }
    if (xrow != nullptr) load_x<XCA>(f[0].x, xrow + kg0 * 64 + c * 16);
    if constexpr (SIX) {
#pragma unroll 1
      for (int i = 0; i < KGW; i += 4) {
        const int kg = kg0 + i;
        load_slot_frag6<1>(f[1], wp, sp, xrow, kg + 1, lane, c);
        uint32_t w3 = six_part(f[0].s.x, 0);
        compute_frag<NT, POS, true>(f[0], acc);
        load_slot_frag6<2>(f[0], wp, sp, xrow, kg + 2, lane, c);
        w3 |= six_part(f[1].s.x, 1);
        compute_frag<NT, POS, true>(f[1], acc);
        load_slot_frag6<3>(f[1], wp, sp, xrow, kg + 3, lane, c);
        w3 |= six_part(f[0].s.x, 2);
        compute_frag<NT, POS, true>(f[0], acc);
        if (i + 4 < KGW) load_slot_frag6<0>(f[0], wp, sp, xrow, kg + 4, lane, c);
        f[1].s.x = w3;
        compute_frag<NT, POS, true>(f[1], acc);
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < KGW; i += 2) {
        load_slot_frag(f[1], wp, sp, xrow, kg0 + i + 1, lane, c);
        compute_frag<NT, POS>(f[0], acc);
        if (i + 2 < KGW) load_slot_frag(f[0], wp, sp, xrow, kg0 + i + 2, lane, c);
        compute_frag<NT, POS>(f[1], acc);
      }
    }

    float* rw = red + warp * PART;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) rw[(t * 4 + r) * 32 + lane] = acc[t][r];
    __syncthreads();

    const int r = (tid >> 5) & 3, ln = tid & 31;
    const int gpos = r * 32 + ln;
    const int upos = gpos + 4 * 32;
    float gv = 0.0f, uv = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      gv += red[w * PART + gpos];
      uv += red[w * PART + upos];
    }
    const int n2 = 2 * (ln & 3) + (r & 1);
    if (n2 < T) {
      gv *= gsc;
      uv *= gsc;
      const float h = okc_silu_mul(bf16f(gv), bf16f(uv));
      const int col = NT * 8 * bx + (ln >> 2) + 8 * (r >> 1);
      out[(size_t)(off + n2) * H + col] = __float2bfloat16_rn(h);
    }
    __syncthreads();  // every thread's stores of this unit precede the release; red is read
    if (tid == 0) red_release_add(ready + s_r[s], 1);
  }
  if (!waited && blockIdx.x == 0) pdl_wait();  // the grid completes after the norm
}

template <bool POS>
__global__ void __launch_bounds__(128) mid_w13(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, __nv_bfloat16* __restrict__ out, int* __restrict__ ready) {
  mid_w13_run<POS, false>(act, wq, wsf, gs, meta, items, sorted_route, out, ready);
}

__global__ void __launch_bounds__(128, 8) mid_w13_six(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, __nv_bfloat16* __restrict__ out, int* __restrict__ ready) {
  mid_w13_run<true, true>(act, wq, wsf, gs, meta, items, sorted_route, out, ready);
}

template <bool POS, bool SIX>
__device__ __forceinline__ void mid_w2_run(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    __nv_bfloat16* __restrict__ out) {
  constexpr int NW = 4, NT = 2, KGW = KG / NW, PART = NT * 128;
  constexpr int XT = H / (NT * 16);             // columns per item
  constexpr int RT = H / 64;                    // 64-row tiles per expert
  constexpr int W13_UNITS = 2 * H / (NT * 16);  // mid_w13 column units per item
  pdl_trigger();
  __shared__ float red[NW * PART];
  __shared__ int s_n, s_e[MID_ITEMS], s_off[MID_ITEMS], s_T[MID_ITEMS], s_r[MID_ITEMS];
  const int tid = threadIdx.x;
  if (tid < MID_ITEMS) {
    const int n = __ldcg(meta + NITEMS);
    if (tid == 0) s_n = n;
    if (tid < n) {
      const int item = __ldcg(items + tid);
      const int slot = item & 31, first = item >> 5;
      s_e[tid] = __ldcg(meta + 1 + slot);
      s_off[tid] = __ldcg(meta + 1 + MAXE + slot) + first;
      s_T[tid] = min(MT, __ldcg(meta + 1 + 2 * MAXE + slot) - first);
      s_r[tid] = MID_READY + slot * MID_PASSES + first / MT;
    }
  }
  __syncthreads();
  const int units = s_n * XT;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int kg0 = warp * KGW;
  for (int u = blockIdx.x; u < units; u += gridDim.x) {
    const int s = u / XT, bx = u - s * XT;
    const int e = s_e[s], off = s_off[s], T = s_T[s], n = min(g, T - 1);
    const size_t tile = (size_t)e * RT + (bx >> 1);
    const __nv_bfloat16* xk = act + (size_t)(off + n) * H + kg0 * 64 + c * 16;
    const uint4* wk = wq + (tile * KG + kg0) * 128 + (bx & 1) * NT * 32 + lane;
    const uint32_t* sk = SIX ? reinterpret_cast<const uint32_t*>(wsf) + (tile * (KG / 4) + kg0 / 4) * 192 + lane * 2 + (bx & 1)
                             : reinterpret_cast<const uint32_t*>(wsf) + (tile * KG + kg0) * 64 + lane * 2 + (bx & 1);
    const float gsc = gs[e] * hot_unscale<POS>();
    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;
    Frag<NT> f[2];
    if constexpr (SIX) {
      load_w6<0>(f[0], wk, sk);  // the weights do not depend on w13: in flight while thread 0 waits
    } else {
      load_w(f[0], wk, sk);
    }
    if (tid == 0) {
      while (ld_acquire(meta + s_r[s]) < W13_UNITS) __nanosleep(64);
    }
    __syncthreads();  // the item's intermediates are stored; the previous unit's epilogue has read red
    load_x<XCG>(f[0].x, xk);
    if constexpr (SIX) {
#pragma unroll 1
      for (int i = 0; i < KGW; i += 4) {
        load_w6<1>(f[1], wk + 128, sk + 64);
        load_x<XCG>(f[1].x, xk + 64);
        uint32_t w3 = six_part(f[0].s.x, 0);
        compute_frag<NT, POS, true>(f[0], acc);
        load_w6<2>(f[0], wk + 256, sk + 128);
        load_x<XCG>(f[0].x, xk + 128);
        w3 |= six_part(f[1].s.x, 1);
        compute_frag<NT, POS, true>(f[1], acc);
        load_w6<3>(f[1], wk + 384, sk);
        load_x<XCG>(f[1].x, xk + 192);
        w3 |= six_part(f[0].s.x, 2);
        compute_frag<NT, POS, true>(f[0], acc);
        wk += 512;
        sk += 192;
        xk += 256;
        if (i + 4 < KGW) {
          load_w6<0>(f[0], wk, sk);
          load_x<XCG>(f[0].x, xk);
        }
        f[1].s.x = w3;
        compute_frag<NT, POS, true>(f[1], acc);
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < KGW; i += 2) {
        load_frag<NT, XCG>(f[1], wk + 128, sk + 64, xk + 64);
        compute_frag<NT, POS>(f[0], acc);
        wk += 256;
        sk += 128;
        xk += 128;
        if (i + 2 < KGW) load_frag<NT, XCG>(f[0], wk, sk, xk);
        compute_frag<NT, POS>(f[1], acc);
      }
    }
    float* rw = red + warp * PART;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) rw[(t * 4 + r) * 32 + lane] = acc[t][r];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pos = tid + NW * 32 * q;
      const int ln = pos & 31, r = (pos >> 5) & 3, t = pos >> 7;
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * PART + pos];
      const int n2 = 2 * (ln & 3) + (r & 1);
      if (n2 < T) {
        const int col = NT * 16 * bx + 16 * t + (ln >> 2) + 8 * (r >> 1);
        out[(size_t)(off + n2) * H + col] = __float2bfloat16_rn(v * gsc);
      }
    }
  }
  if (blockIdx.x == 0) pdl_wait();
}

template <bool POS>
__global__ void __launch_bounds__(128) mid_w2(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    __nv_bfloat16* __restrict__ out) {
  mid_w2_run<POS, false>(act, wq, wsf, gs, meta, items, out);
}

__global__ void __launch_bounds__(128, 8) mid_w2_six(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    __nv_bfloat16* __restrict__ out) {
  mid_w2_run<true, true>(act, wq, wsf, gs, meta, items, out);
}

constexpr int MID_PIPE_T = 8;  // launch_mid sees M > 8 only (M <= 8 runs p8 or split); both-six banks at M > 8 take mid16

__device__ __forceinline__ void mid_ld_w(uint4& a, uint4& b, uint32_t& s, bool sw, const uint4* w,
                                         const uint32_t* sp, bool p) {
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %9, 0;\n"
      "@q ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%8], %10;\n"
      "@q ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%4,%5,%6,%7}, [%8+512], %10;\n}\n"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(w), "r"((int)p), "l"(l2_ef()));
  if (sw) {
    asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.cs.u32 %0, [%1];\n}\n"
                 : "=r"(s) : "l"(sp), "r"((int)p));
  }
}


#ifndef MID16_DC_V
#define MID16_DC_V 3
#endif
#ifndef MID16_DC2_V
#define MID16_DC2_V 2
#endif
constexpr int MID16_MINB = 5;           // CTAs per SM (the register bound: 96 registers)
constexpr int MID16_DC = MID16_DC_V;    // k-groups of codes in flight per warp, one-operand units
constexpr int MID16_DC2 = MID16_DC2_V;  // two-operand units (Python MID16_DC / MID16_DC2)
static_assert(MID16_DC2 >= 1 && MID16_DC2 <= MID16_DC && MID16_DC <= 3, "four register buffers");

template <bool CA>
__device__ __forceinline__ void mid16_ld_xh(uint4& x, const __nv_bfloat16* xp, bool p) {
  if constexpr (CA) {
    asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n}\n"
                 : "+r"(x.x), "+r"(x.y), "+r"(x.z), "+r"(x.w) : "l"(xp), "r"((int)p) : "memory");
  } else {
    asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n}\n"
                 : "+r"(x.x), "+r"(x.y), "+r"(x.z), "+r"(x.w) : "l"(xp), "r"((int)p) : "memory");
  }
}

template <int NC, int HF>
__device__ __forceinline__ void mid16_half(const uint4 (&w)[2], const uint32_t (&slo)[2], const uint32_t (&shi)[2],
                                           const uint4 (&xh)[NC], float (&acc)[NC][2][4]) {
#pragma unroll
  for (int j = 2 * HF; j < 2 * HF + 2; ++j) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t a[4];
      decode_step_hot(w[t], j, slo[t], shi[t], a);  // t966-mid16hl: HOT_LAYOUT banks w13qh / w2qh
#pragma unroll
      for (int ch = 0; ch < NC; ++ch) {
        const uint32_t b0 = (j & 1) ? xh[ch].z : xh[ch].x, b1 = (j & 1) ? xh[ch].w : xh[ch].y;
        mma16816(acc[ch][t], a[0], a[1], a[2], a[3], b0, b1);
      }
    }
  }
}

template <int NC>
struct Mid16 {
  static constexpr int D = NC == 2 ? MID16_DC2 : MID16_DC;
  static constexpr int XP = NC == 2 ? 2 : 1;  // s39-xp1: min-reg dose (beside xp42's XP=2): one half
  // k-group buffer per token row, load-then-use with no prefetch distance; fewest live activation regs
  static_assert(8 % XP == 0, "a 4q-group's eight half-steps cycle the ring");
};

template <int NC, bool CA, bool FIRST, bool LAST>
__device__ __forceinline__ void mid16_group(uint4 (&cw)[4][2], uint32_t (&cs)[4], uint4 (&xb)[Mid16<NC>::XP][NC],
                                            const uint4* wa, const uint32_t* sa, const uint4* wb,
                                            const uint32_t* sb, bool pb, const __nv_bfloat16* xa0,
                                            const __nv_bfloat16* xa1, float (&acc)[NC][2][4]) {
  constexpr int D = Mid16<NC>::D, XP = Mid16<NC>::XP;
  if constexpr (FIRST) {
#pragma unroll
    for (int t = MID16_DC2; t < D; ++t) mid_ld_w(cw[t][0], cw[t][1], cs[t], t < 3, wa + t * 128, sa + t * 64, true);
  }
  uint32_t w3 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tc = j + D, bc = tc & 3;
    if (tc < 4) {
      mid_ld_w(cw[bc][0], cw[bc][1], cs[bc], bc < 3, wa + tc * 128, sa + tc * 64, true);
    } else if (!LAST) {
      mid_ld_w(cw[bc][0], cw[bc][1], cs[bc], bc < 3, wb + (tc - 4) * 128, sb + (tc - 4) * 64, true);
    } else if (tc - 4 < MID16_DC2) {
      mid_ld_w(cw[bc][0], cw[bc][1], cs[bc], bc < 3, wb + (tc - 4) * 128, sb + (tc - 4) * 64, pb);
    }
    uint32_t sw = w3;
    if (j < 3) {
      sw = cs[j];
      w3 |= six_part(cs[j], j);
    }
    uint32_t slo[2], shi[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) pos_scales6(sw, t & 1, slo[t], shi[t]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int hs = 2 * j + h, ls = hs + XP - 1, lk = ls >> 1, lh = ls & 1;  // ls: the half-step loading
      const bool p = !LAST || lk < 4;
      mid16_ld_xh<CA>(xb[ls % XP][0], xa0 + lk * 64 + lh * 8, p);
      if constexpr (NC == 2) mid16_ld_xh<CA>(xb[ls % XP][1], xa1 + lk * 64 + lh * 8, p);
      if (h == 0) {
        mid16_half<NC, 0>(cw[j], slo, shi, xb[hs % XP], acc);
      } else {
        mid16_half<NC, 1>(cw[j], slo, shi, xb[hs % XP], acc);
      }
    }
  }
}

template <int NC, bool W13, int XT, class Locate>
__device__ __forceinline__ void mid16_unit(const __nv_bfloat16* __restrict__ act, const float* __restrict__ gs,
                                           const int* __restrict__ meta, void* __restrict__ outp,
                                           int* __restrict__ ready, float* red,
                                           const int* s_e, const int* s_off, const int* s_T, const int* s_r,
                                           uint4 (&cw)[4][2], uint32_t (&cs)[4], const uint4*& wp,
                                           const uint32_t*& sp, int u, const int& s_n, const Locate& locate) {
  constexpr int NW = 4, NT = 2, KGW = KG / NW, PART = NT * 128;
  constexpr int W13_UNITS = 2 * H / (NT * 16);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int kg0 = warp * KGW;
  float acc[NC][2][4];
#pragma unroll
  for (int ch = 0; ch < NC; ++ch)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[ch][t][r] = 0.0f;
  uint32_t xo0, xo1;
  {
    const int s = u / XT, off = s_off[s], T = s_T[s];
    const int n0 = min(g, T - 1), n1 = min(g + 8, T - 1);
    const uint32_t col = kg0 * 64 + c * 16;
    xo0 = (uint32_t)(off + n0) * H + col;
    xo1 = (uint32_t)(off + n1) * H + col;
    if constexpr (!W13) {
      if (tid == 0) {
        const int rc = s_r[s];
        while (ld_acquire(meta + rc) < W13_UNITS) __nanosleep(64);
      }
      __syncthreads();  // the entry's intermediates are stored; the previous unit's epilogue has read red
    }
  }
  // w2ca: W2 reads mid_w13's rows with ld.global.ca too; every such load follows tid 0's acquire of the entry's
  // ready count and the CTA barrier above (the MoE board's rowmtca form).
  const __nv_bfloat16* x0 = act + xo0;
  const __nv_bfloat16* x1 = act + xo1;
  constexpr int XP = Mid16<NC>::XP;
  uint4 xb[XP][NC] = {};  // the activation ring: half-step hs in xb[hs % XP] (zeroed: its loads read it)
#pragma unroll
  for (int ls = 0; ls < XP - 1; ++ls) {
    mid16_ld_xh<true>(xb[ls][0], x0 + (ls >> 1) * 64 + (ls & 1) * 8, true);
    if constexpr (NC == 2) mid16_ld_xh<true>(xb[ls][1], x1 + (ls >> 1) * 64 + (ls & 1) * 8, true);
  }
  const uint4* wa = wp;
  const uint32_t* sa = sp;
  const __nv_bfloat16* xa0 = x0;
  const __nv_bfloat16* xa1 = x1;
  auto step = [&]() {
    wa += 512;
    sa += 192;
    xa0 += 256;
    xa1 += 256;
  };
  int i = 0, iend = KGW - 4;
  asm("" : "+r"(iend));
  if constexpr (Mid16<NC>::D > MID16_DC2) {
    mid16_group<NC, true, true, false>(cw, cs, xb, wa, sa, wa + 512, sa + 192, true, xa0, xa1, acc);
    step();
    i = 4;
  }
#pragma unroll 1
  for (; i < iend; i += 4) {
    mid16_group<NC, true, false, false>(cw, cs, xb, wa, sa, wa + 512, sa + 192, true, xa0, xa1, acc);
    step();
  }
  {
    const int un = u + (int)gridDim.x;
    const bool more = un < s_n * XT;
    locate(more ? un : u, wp, sp);
    mid16_group<NC, true, false, true>(cw, cs, xb, wa, sa, wp, sp, more, xa0, xa1, acc);
  }
#pragma unroll
  for (int ch = 0; ch < NC; ++ch)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) red[(ch * NW + warp) * PART + (t * 4 + r) * 32 + lane] = acc[ch][t][r];
  __syncthreads();
  int s = u / XT;
  asm("" : "+r"(s));  // a fresh index: the table addresses are recomputed, not kept across the K loop
  const int bx = u - (u / XT) * XT, off = s_off[s], T = s_T[s];
  const float gsc = gs[s_e[s]] * hot_unscale<true>();
  if constexpr (W13) {
    const int gpos = warp * 32 + lane, upos = gpos + 4 * 32;
#pragma unroll
    for (int ch = 0; ch < NC; ++ch) {
      float gv = 0.0f, uv = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        gv += red[(ch * NW + w) * PART + gpos];
        uv += red[(ch * NW + w) * PART + upos];
      }
      const int n2 = ch * 8 + 2 * (lane & 3) + (warp & 1);
      if (n2 < T) {
        gv *= gsc;
        uv *= gsc;
        const float gate = bf16f(gv), up = bf16f(uv);
        float exp_neg_gate, inv_denom;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_neg_gate) : "f"(-gate * 1.4426950408889634f));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_denom) : "f"(1.0f + exp_neg_gate));
        const float h = gate * inv_denom * up;
        const int col = NT * 8 * bx + (lane >> 2) + 8 * (warp >> 1);
        reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + n2) * H + col] = __float2bfloat16_rn(h);
      }
    }
    __syncthreads();  // every thread's stores of this unit precede the release; red is read
    if (tid == 0) red_release_add(ready + s_r[s], 1);
  } else {
#pragma unroll
    for (int ch = 0; ch < NC; ++ch) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int pos = tid + NW * 32 * q;
        const int ln = pos & 31, r = (pos >> 5) & 3, t = pos >> 7;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[(ch * NW + w) * PART + pos];
        const int n2 = ch * 8 + 2 * (ln & 3) + (r & 1);
        if (n2 < T) {
          const int col = NT * 16 * bx + 16 * t + (ln >> 2) + 8 * (r >> 1);
          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + n2) * H + col] = __float2bfloat16_rn(v * gsc);
        }
      }
    }
  }
}

template <bool W13>
__device__ __forceinline__ void mid16(const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq,
                                      const uint2* __restrict__ wsf2, const float* __restrict__ gs,
                                      const int* __restrict__ meta, const int* __restrict__ items,
                                      void* __restrict__ outp, int* __restrict__ ready) {
  constexpr int NW = 4, NT = 2, PART = NT * 128, KGW = KG / NW;
  constexpr int RT = (W13 ? 2 * H : H) / 64;         // 64-row tiles per expert
  constexpr int XT = (W13 ? 2 * H : H) / (NT * 16);  // column units per entry
  static_assert(MID_ITEMS <= 64, "the table is built by warps 0 and 1");
  static_assert(KGW % 4 == 0, "a warp's K slice starts at a 4q-group");
  const uint32_t* wsf = reinterpret_cast<const uint32_t*>(wsf2);
  pdl_trigger();
  __shared__ float red[2 * NW * PART];
  __shared__ int s_n, s_e[MID_ITEMS], s_off[MID_ITEMS], s_T[MID_ITEMS], s_r[MID_ITEMS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < MID_ITEMS) {
    const int n = __ldcg(meta + MID_TAB);
    const int4 t = __ldcg(reinterpret_cast<const int4*>(meta + MID_TAB + 4) + tid);
    if (tid < n) {
      s_e[tid] = t.x;
      s_off[tid] = t.y;
      s_T[tid] = t.z;
      s_r[tid] = (W13 ? 0 : MID_READY) + t.w;  // w13: from ready
    }
    if (tid == 0) s_n = n;
  }
  __syncthreads();
  const int units = s_n * XT;
  const int kg0 = warp * KGW;
  auto locate = [&](int v, const uint4*& w, const uint32_t*& sc) {
    const int it = v / XT, bx = v - it * XT;
    const size_t tile = (size_t)s_e[it] * RT + (bx >> 1);
    w = wq + (tile * KG + kg0) * 128 + (bx & 1) * NT * 32 + lane;
    sc = wsf + (tile * (KG / 4) + kg0 / 4) * 192 + (bx & 1) + lane * 2;
  };
  uint4 cw[4][2];
  uint32_t cs[4];
  int u = blockIdx.x;
  const uint4* wp = wq;
  const uint32_t* sp = wsf;
  if (u < units) {
    locate(u, wp, sp);
#pragma unroll
    for (int t = 0; t < MID16_DC2; ++t) mid_ld_w(cw[t][0], cw[t][1], cs[t], t < 3, wp + t * 128, sp + t * 64, true);
    if constexpr (W13) pdl_wait();
  } else if (W13 && blockIdx.x == 0) {
    pdl_wait();  // the grid completes after the norm
  }
  for (; u < s_n * XT; u += gridDim.x) {
    if (s_T[u / XT] > MT) {
      mid16_unit<2, W13, XT>(act, gs, meta, outp, ready, red, s_e, s_off, s_T, s_r, cw, cs, wp, sp, u, s_n, locate);
    } else {
      mid16_unit<1, W13, XT>(act, gs, meta, outp, ready, red, s_e, s_off, s_T, s_r, cw, cs, wp, sp, u, s_n, locate);
    }
  }
  if constexpr (!W13) {
    if (blockIdx.x == 0) pdl_wait();  // the grid completes after the whole w13 grid
  }
}

__global__ void __launch_bounds__(128, MID16_MINB) mid_w13_16(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    __nv_bfloat16* __restrict__ out, int* __restrict__ ready) {
  mid16<true>(act, wq, wsf, gs, meta, items, out, ready);
}

__global__ void __launch_bounds__(128, MID16_MINB) mid_w2_16(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    __nv_bfloat16* __restrict__ out) {
  mid16<false>(act, wq, wsf, gs, meta, items, out, nullptr);
}

template <int HW>
struct Hot {
  static constexpr int WWARP = 2 * 32 * 16 + 32 * 4;  // one warp's codes (2 m16 tiles) and scales per k-group
  static constexpr int WB = HW * WWARP;
  static constexpr int STAGE = WB + HT * XROW;
  static constexpr int SMEM = HNS * STAGE;
  static constexpr int XPT = HT * 8 / (HW * 32);      // 16-byte activation pieces per thread per stage
};

template <bool POS, bool SIX = false>
__device__ __forceinline__ void hot_scales(uint32_t sw, uint32_t& slo0, uint32_t& shi0, uint32_t& slo1,
                                           uint32_t& shi1) {
  static_assert(!SIX || POS, "six-bit scale words: positive normal banks");
  if constexpr (SIX) {
    pos_scales6(sw, false, slo0, shi0);
    pos_scales6(sw, true, slo1, shi1);
  } else if constexpr (POS) {
    pos_scales(sw, false, slo0, shi0);
    pos_scales(sw, true, slo1, shi1);
  } else {
    tile_scales(sw, false, slo0, shi0);
    tile_scales(sw, true, slo1, shi1);
  }
}

template <int NC, bool POS, bool SIX = false, bool XSW = false>
__device__ __forceinline__ void hot_step(const unsigned char* st, uint32_t wdst, uint32_t sdst, uint32_t xoff,
                                         float (&acc)[4][2][4], int s = 0, uint32_t* w3 = nullptr) {
  const uint4 w0 = *reinterpret_cast<const uint4*>(st + wdst);
  const uint4 w1 = *reinterpret_cast<const uint4*>(st + wdst + 512);
  uint32_t sw;
  if constexpr (SIX) {
    sw = ring_word6(st, sdst, s, *w3);
  } else {
    sw = *reinterpret_cast<const uint32_t*>(st + sdst);
  }
  uint32_t slo0, shi0, slo1, shi1;
  hot_scales<POS, SIX>(sw, slo0, shi0, slo1, shi1);
  uint32_t xb[NC][8];
#pragma unroll
  for (int ch = 0; ch < NC; ++ch) {
    const uint4* xp = reinterpret_cast<const uint4*>(st + xoff + ch * 8 * (XSW ? 128 : XROW));
    const uint4 x0 = xp[0];
    const uint4 x1 = XSW ? *reinterpret_cast<const uint4*>(st + (xoff ^ 16u) + ch * 8 * 128) : xp[1];
    xb[ch][0] = x0.x; xb[ch][1] = x0.y; xb[ch][2] = x0.z; xb[ch][3] = x0.w;
    xb[ch][4] = x1.x; xb[ch][5] = x1.y; xb[ch][6] = x1.z; xb[ch][7] = x1.w;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a0[4], a1[4];
    decode_step_hot(w0, j, slo0, shi0, a0);
    decode_step_hot(w1, j, slo1, shi1, a1);
#pragma unroll
    for (int ch = 0; ch < NC; ++ch) {
      mma16816(acc[ch][0], a0[0], a0[1], a0[2], a0[3], xb[ch][2 * j], xb[ch][2 * j + 1]);
      mma16816(acc[ch][1], a1[0], a1[1], a1[2], a1[3], xb[ch][2 * j], xb[ch][2 * j + 1]);
    }
  }
}

__device__ __forceinline__ int hot_order(int r, int n) { return (r & 1) ? n - 1 - (r >> 1) : r >> 1; }

template <int HW, bool GLU, int SK, bool POS, bool SIX = false>
__global__ void __launch_bounds__(HW * 32, 5) hot_gemm(  // c44r: w16hglb4 reverted (PDL-regime loss q638448265)
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint32_t* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, void* __restrict__ outp, int* done, int rtiles, int n_routes,
    bool routes_wait) {
  using C = Hot<HW>;
  static_assert(!SIX || (POS && HNS == 4 && (KG / SK) % 4 == 0), "six-bit stream: stage s is k-group 4q + s");
  constexpr int HALF = 2 * H / 64 / (HW / 2) / 2;  // w13 units (64 columns each) of one w2 K half
  extern __shared__ __align__(16) unsigned char hsm[];
  if (routes_wait) pdl_wait();
  const int nitems = ld_cg_s32(meta + NITEMS), nwide = ld_cg_s32(meta + NWIDE);
  const int nhot = nitems - nwide;
  pdl_trigger();
  if (GLU && nhot == 0 && blockIdx.x == 0 && blockIdx.y == 0) pdl_wait();
  const uint32_t sb = smem_u32(hsm), sbt = thread_saddr(sb);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int q = warp & 1;
  const int rt = (blockIdx.x / SK) * (HW / 2) + (warp >> 1);
  const int kbase = (blockIdx.x % SK) * (KG / SK);  // first k-group of this CTA's K partition
  const uint32_t wdst = warp * C::WWARP + lane * 16;
  const uint32_t sdst = warp * C::WWARP + 1024 + lane * 4;
  const uint32_t xoff = C::WB + g * 128 + c * 32 + ((g & 1) << 4);  // x0: chunk 2c ^ (g & 1) of row g
  for (int rk = blockIdx.y; rk < nhot; rk += gridDim.y) {
    const int hi = hot_order(rk, nhot);  // the hot item, and the index of its w13 -> w2 counts
    const int item = ld_cg_s32(items + nwide + hi);
    const int slot = item & 31;
    const int base = item >> 5;
    const int e = meta[1 + slot];
    const int off = meta[1 + MAXE + slot] + base;
    const int Ti = min(HT, meta[1 + 2 * MAXE + slot] - base);
    const int nch = (Ti + 7) >> 3;
    const size_t tile = (size_t)e * rtiles + rt;
    const uint4* wsrc = wq + (tile * KG + kbase) * 128 + q * 64 + lane;
    const uint32_t* ssrc = SIX ? wsf + (tile * (KG / 4) + kbase / 4) * 192 + lane * 2 + q
                               : wsf + (tile * KG + kbase) * 64 + lane * 2 + q;
    const __nv_bfloat16* xsrc[C::XPT];
    bool xv[C::XPT];
    uint32_t xd[C::XPT];
#pragma unroll
    for (int i = 0; i < C::XPT; ++i) {
      const int p = tid + i * HW * 32;
      const int n = p >> 3, pc = p & 7;
      xd[i] = C::WB + n * 128 + ((pc ^ (n & 1)) << 4);  // whole 32-byte sectors per destination
      xv[i] = n < Ti;  // token rows past the item stay unfilled; their B columns are never stored
      const int row = xv[i] ? (GLU ? (ld_cg_s32(sorted_route + off + n) >> 3) : (off + n)) : 0;
      xsrc[i] = act + (size_t)row * H + kbase * 64 + pc * 8;
    }
    auto issue = [&]<int NX>(int stage, bool first) {
      const uint32_t s0 = sbt + stage * C::STAGE;
      cp_async16_w(s0 + wdst, wsrc);
      cp_async16_w(s0 + wdst + 512, wsrc + 32);
      if (!SIX || stage < 3) cp_async4_w(s0 + sdst, SIX ? ssrc + stage * 64 : ssrc);
      if (GLU && first && rk == (int)blockIdx.y) pdl_wait();
#pragma unroll
      for (int i = 0; i < NX; ++i)
        if (xv[i]) cp_async16_ca(s0 + xd[i], xsrc[i]);  // hgw13ca + hgw2ca: .ca on both hot_gemm activation sides
      wsrc += 128;
      ssrc += SIX ? (stage == 3 ? 192 : 0) : 64;
#pragma unroll
      for (int i = 0; i < NX; ++i) xsrc[i] += 64;
    };

    float acc[4][2][4];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch)
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[ch][t][r] = 0.0f;

    if constexpr (!GLU) {
      if (tid == 0) {
        const int* ready = done + 2 * hi + blockIdx.x % SK;  // the K half this unit reads
        while (ld_acquire(ready) < HALF) __nanosleep(64);
      }
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < HNS - 1; ++s) {
      issue.template operator()<C::XPT>(s, s == 0);
      cp_async_commit();
    }
    auto mainloop = [&]<int NC>() {
      constexpr int KGS = KG / SK;
      constexpr int NX = (NC * 8 * 8 + HW * 32 - 1) / (HW * 32);
      static_assert(KGS % HNS == 0 && KGS > HNS, "whole ring rounds, the last one peeled");
      uint32_t w3 = 0;  // SIX: the 4q-group's word 3 (ring_word6)
#pragma unroll 1
      for (int kb = 0; kb < KGS - HNS; kb += HNS) {
#pragma unroll
        for (int s = 0; s < HNS; ++s) {
          cp_async_wait<HNS - 2>();
          __syncthreads();
          issue.template operator()<NX>((s + HNS - 1) % HNS, false);
          cp_async_commit();
          hot_step<NC, POS, SIX, true>(hsm + s * C::STAGE, wdst, sdst, xoff, acc, s, &w3);
        }
      }
#pragma unroll
      for (int s = 0; s < HNS; ++s) {
        cp_async_wait<HNS - 2>();
        __syncthreads();
        if (s == 0) issue.template operator()<NX>(HNS - 1, false);
        cp_async_commit();
        hot_step<NC, POS, SIX, true>(hsm + s * C::STAGE, wdst, sdst, xoff, acc, s, &w3);
      }
    };
    switch (nch) {
      case 1: mainloop.template operator()<1>(); break;
      case 2: mainloop.template operator()<2>(); break;
      case 3: mainloop.template operator()<3>(); break;
      default: mainloop.template operator()<4>(); break;
    }
    cp_async_wait<0>();

    const float gsc = gs[e] * hot_unscale<POS>();
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      if (ch < nch) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int tok = ch * 8 + 2 * c + (r & 1);
          if (tok < Ti) {
            const int row = g + 8 * (r >> 1);
            if (GLU) {
              const float gv = acc[ch][0][r] * gsc, uv = acc[ch][1][r] * gsc;
              const float h = okc_silu_mul(bf16f(gv), bf16f(uv));
              reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + tok) * H + 32 * rt + 16 * q + row] =
                  __float2bfloat16_rn(h);
            } else {
              __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(outp) +
                  ((size_t)(blockIdx.x % SK) * n_routes + off + tok) * H + 64 * rt + 32 * q + row;
              o[0] = __float2bfloat16_rn(acc[ch][0][r] * gsc);
              o[16] = __float2bfloat16_rn(acc[ch][1][r] * gsc);
            }
          }
        }
      }
    }
    if constexpr (GLU) {
      __syncthreads();  // every thread's intermediate stores precede the release
      if (tid == 0) red_release_add(done + 2 * hi + blockIdx.x / HALF, 1);
    }
  }
  if constexpr (!GLU) {
    if (blockIdx.x == 0 && blockIdx.y == 0) pdl_wait();
  }
}

constexpr int WNS = 4;
struct Wide {
  static constexpr int XB = WT * 128;
  static constexpr int WOFF = WNS * XB;
  static constexpr int SMEM = WOFF + WNS * Hot<4>::WB + 1024;
};

template <int NC, bool POS, bool SIX = false>
__device__ __forceinline__ void wide_step(const unsigned char* ws, uint32_t xb, uint32_t wdst, uint32_t sdst,
                                          float (&acc)[2][4 * NC], uint32_t (&ab)[2][2][4], int s = 0,
                                          uint32_t* w3 = nullptr) {
  const uint4 w0 = *reinterpret_cast<const uint4*>(ws + wdst);
  const uint4 w1 = *reinterpret_cast<const uint4*>(ws + wdst + 512);
  uint32_t sw;
  if constexpr (SIX) {
    sw = ring_word6(ws, sdst, s, *w3);
  } else {
    sw = *reinterpret_cast<const uint32_t*>(ws + sdst);
  }
  uint32_t slo0, shi0, slo1, shi1;
  hot_scales<POS, SIX>(sw, slo0, shi0, slo1, shi1);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    decode_step_hot(w0, j, slo0, shi0, ab[j & 1][0]);
    decode_step_hot(w1, j, slo1, shi1, ab[j & 1][1]);
    const uint64_t desc = wg_desc(xb + 32 * j);
    wg_fence();
    wgmma_rs<NC>(acc[0], ab[j & 1][0], desc);
    wgmma_rs<NC>(acc[1], ab[j & 1][1], desc);
    wg_commit();
    wg_wait<0>();  // widew0 (t-1014 port of MoE 33dd0a2f): retire both wgmmas each k-step (bit-identical, frees registers)
  }
}

template <bool GLU, int SK, bool POS, bool SIX = false>
__global__ void __launch_bounds__(128, 3) wide_gemm(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint32_t* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, void* __restrict__ outp, int rtiles, int n_routes = 0) {
  using C = Hot<4>;
  static_assert(!SIX || (POS && WNS == 4 && (KG / SK) % 4 == 0), "six-bit stream: stage s is k-group 4q + s");
  if constexpr (!GLU) pdl_trigger();
  extern __shared__ __align__(16) unsigned char hsm[];
  const int nwide = meta[NWIDE];
  const uint32_t sb = smem_u32(hsm);
  const uint32_t xs0 = (sb + 1023u) & ~1023u;  // the B tiles
  const uint32_t ws0 = xs0 + Wide::WOFF;        // the weight slices
  const uint32_t ws0t = thread_saddr(ws0);
  const unsigned char* wsm = hsm + (ws0 - sb);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int q = warp & 1;
  const int rt = (blockIdx.x / SK) * 2 + (warp >> 1);
  const int kbase = (blockIdx.x % SK) * (KG / SK);  // first k-group of this CTA's K partition
  const uint32_t wdst = warp * C::WWARP + lane * 16;
  const uint32_t sdst = warp * C::WWARP + 1024 + lane * 4;
  const int m = tid & 7;
  const uint32_t xdst = (tid >> 3) * 128 + ((m ^ ((tid >> 3) & 7)) << 4);
  for (int it = blockIdx.y; it < nwide; it += gridDim.y) {
    const int item = items[it];
    const int slot = item & 31;
    const int e = meta[1 + slot];
    const int off = meta[1 + MAXE + slot] + (item >> 12);
    const int Ti = (item >> 5) & 127;
    const size_t tile = (size_t)e * rtiles + rt;
    const uint4* wsrc = wq + (tile * KG + kbase) * 128 + q * 64 + lane;
    const uint32_t* ssrc = SIX ? wsf + (tile * (KG / 4) + kbase / 4) * 192 + lane * 2 + q
                               : wsf + (tile * KG + kbase) * 64 + lane * 2 + q;
    const __nv_bfloat16* xsrc[4];
    bool xv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int n = (tid >> 3) + 16 * i;
      xv[i] = i < 2 || n < Ti;  // both route writers produce wide pieces of at least 32 tokens
      const int row = xv[i] ? (GLU ? (sorted_route[off + n] >> 3) : (off + n)) : 0;
      xsrc[i] = act + (size_t)row * H + kbase * 64 + m * 8;
    }
    auto issue = [&](int stage) {  // the next k-group into ring stage `stage`
      const uint32_t w0 = ws0t + stage * C::WB, x0 = xs0 + stage * Wide::XB + xdst;
      cp_async16_w(w0 + wdst, wsrc);
      cp_async16_w(w0 + wdst + 512, wsrc + 32);
      if (!SIX || stage < 3) cp_async4_w(w0 + sdst, SIX ? ssrc + stage * 64 : ssrc);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (xv[i]) cp_async16(x0 + i * 16 * 128, xsrc[i]);
      wsrc += 128;
      ssrc += SIX ? (stage == 3 ? 192 : 0) : 64;
#pragma unroll
      for (int i = 0; i < 4; ++i) xsrc[i] += 64;
    };
    const float gsc = gs[e] * hot_unscale<POS>();
    auto run = [&]<int NC>() {
      float acc[2][4 * NC];
#pragma unroll
      for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int i = 0; i < 4 * NC; ++i) {
          acc[b][i] = 0.0f;
          reg_fence(acc[b][i]);
        }
      uint32_t ab[2][2][4];
      uint32_t w3 = 0;  // SIX: the 4q-group's word 3 (ring_word6)
      __syncthreads();  // the previous item's last stages have been read
      constexpr int WPD = WNS - 2;
#pragma unroll
      for (int s = 0; s < WPD; ++s) {
        issue(s);
        cp_async_commit();
      }
      constexpr int KGS = KG / SK;
      static_assert(KGS % WNS == 0, "no tail k-groups");
#pragma unroll 1
      for (int kb = 0; kb < KGS; kb += WNS) {
#pragma unroll
        for (int s = 0; s < WNS; ++s) {
          const int kg = kb + s;
          cp_async_wait<WPD - 1>();
          fence_async_smem();
          __syncthreads();
          if (kg + WPD < KGS) issue((s + WPD) % WNS);
          cp_async_commit();
          wide_step<NC, POS, SIX>(wsm + s * C::WB, xs0 + s * Wide::XB, wdst, sdst, acc, ab, s, &w3);
        }
      }
      wg_wait<0>();
#pragma unroll
      for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int i = 0; i < 4 * NC; ++i) reg_fence(acc[b][i]);
#pragma unroll
      for (int i = 0; i < 4 * NC; ++i) {
        const int tok = 8 * (i >> 2) + 2 * c + (i & 1);
        if (tok < Ti) {
          const int row = g + 8 * ((i >> 1) & 1);
          if constexpr (GLU) {
            const float gv = acc[0][i] * gsc, uv = acc[1][i] * gsc;
            const float h = okc_silu_mul(bf16f(gv), bf16f(uv));
            reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + tok) * H + wide_kperm(32 * rt + 16 * q + row)] =
                __float2bfloat16_rn(h);
          } else {
            __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(outp) +
                ((size_t)(blockIdx.x % SK) * n_routes + off + tok) * H + 64 * rt + 32 * q + row;
            o[0] = __float2bfloat16_rn(acc[0][i] * gsc);
            o[16] = __float2bfloat16_rn(acc[1][i] * gsc);
          }
        }
      }
    };
    switch ((Ti + 7) >> 3) {
      case 4: run.template operator()<4>(); break;
      case 5: run.template operator()<5>(); break;
      case 6: run.template operator()<6>(); break;
      case 7: run.template operator()<7>(); break;
      default: run.template operator()<8>(); break;
    }
  }
}

constexpr int NORM_VROWS = 6;                  // route rows a !MID norm CTA keeps in shared memory
constexpr int NORM_SMEM = NORM_VROWS * H * 4;  // its dynamic shared memory
template <bool ROUTED, bool MID, bool Y16 = false>
__global__ void __launch_bounds__(512, MID ? 1 : 2)
    norm_kernel(const void* __restrict__ yv, const int* __restrict__ route_pos, const float* __restrict__ tw,
                const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps, int split_stride) {
  static_assert(!Y16 || MID, "Y16 is one completed BF16 bank, not K-half banks");
  constexpr unsigned FULL = 0xffffffffu;
  __shared__ float s_red[16][8];
  if constexpr (MID) pdl_trigger();  // !MID: after its wait (below)
  const int t = blockIdx.x, tid = threadIdx.x, col = tid * 8;
  const int warp = tid >> 5, lane = tid & 31;
  const float twl = lane < 8 ? __ldcg(tw + t * 8 + lane) : 0.0f;
  float w1[8];
  {
    // vs-normgainpre: an asm volatile load stays where it is written; the plain .nc gain load sat below
    // griddepcontrol.wait in SASS (after the y rows), costing a round trip after the wait
    uint4 raw;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(nw + col));
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) w1[i] = bf16f(1.0f + __bfloat162float(b[i]));  // bf16f: SGLang freezes (1+w) in BF16
  }
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.0f;
  if constexpr (MID) {
    int p[8];
    if constexpr (ROUTED) {
#pragma unroll
      for (int k = 0; k < 8; ++k) p[k] = __ldcg(route_pos + t * 8 + k);
    }
    {
      // vs-normlanded: ptxas hoists griddepcontrol.wait above independent loads in its block; a sleep
      // predicated on a value formed from the pre-wait loads (route positions, scales, gains) lands them first
      uint32_t dep = __float_as_uint(twl) ^ __float_as_uint(w1[0]);
      if constexpr (ROUTED) {
#pragma unroll
        for (int k = 0; k < 8; ++k) dep ^= (uint32_t)p[k];
      }
      asm volatile("{\n.reg .pred q;\nsetp.eq.u32 q, %0, 0x7fbadbad;\n@q nanosleep.u32 1;\ngriddepcontrol.wait;\n}\n"
                   :: "r"(dep) : "memory");  // w2 (and through it w13) has completed
    }
    if constexpr (!ROUTED) {
#pragma unroll
      for (int k = 0; k < 8; ++k) p[k] = ld_cg_s32(route_pos + t * 8 + k);
    }
    auto warp_ss = [&](int k, const float (&v)[8]) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(FULL, ss, sh);
      if (lane == 0) s_red[warp][k] = ss;
    };
    unsigned present = 0u;  // bit k: route k is local (CTA-uniform)
#pragma unroll
    for (int k = 0; k < 8; ++k) present |= (p[k] >= 0 ? 1u : 0u) << k;
    float v[8][8];
    if constexpr (Y16) {
      uint4 yr[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (p[k] >= 0) {
          const __nv_bfloat16* yp = static_cast<const __nv_bfloat16*>(yv) + (size_t)p[k] * H + col;
          yr[k] = ld_cg_u4(yp);
        }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (p[k] >= 0) {
          const uint32_t a[4] = {yr[k].x, yr[k].y, yr[k].z, yr[k].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[k][2 * i] = __uint_as_float(a[i] << 16) * w1[2 * i];
            v[k][2 * i + 1] = __uint_as_float(a[i] & 0xffff0000u) * w1[2 * i + 1];
          }
          warp_ss(k, v[k]);
        }
      }
    } else {
      float4 ya[8], yb[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (p[k] >= 0) {
          const float4* yp = reinterpret_cast<const float4*>(static_cast<const float*>(yv) + (size_t)p[k] * H + col);
          ya[k] = ld_cg_f4(yp);
          yb[k] = ld_cg_f4(yp + 1);
        }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (p[k] >= 0) {
          v[k][0] = bf16f(ya[k].x) * w1[0]; v[k][1] = bf16f(ya[k].y) * w1[1]; v[k][2] = bf16f(ya[k].z) * w1[2]; v[k][3] = bf16f(ya[k].w) * w1[3];  // bf16f: SGLang reads BF16 y
          v[k][4] = bf16f(yb[k].x) * w1[4]; v[k][5] = bf16f(yb[k].y) * w1[5]; v[k][6] = bf16f(yb[k].z) * w1[6]; v[k][7] = bf16f(yb[k].w) * w1[7];  // bf16f
          warp_ss(k, v[k]);
        }
      }
    }
    __syncthreads();
    float scl = 0.0f;
    if (lane < 8 && ((present >> lane) & 1u)) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += s_red[w][lane];
      scl = twl * rsqrtf(tot * (1.0f / H) + eps);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (p[k] >= 0) {
        const float sc = __shfl_sync(FULL, scl, k);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] += v[k][i] * sc;
      }
    }
  } else {
    int pl = -1;  // lane l < 8: route l's row in y, negative for another GPU's expert
    if constexpr (ROUTED) {
      if (lane < 8) pl = __ldcg(route_pos + t * 8 + lane);
    }
    pdl_wait();  // w2 (and through it w13) has completed
    pdl_trigger();
    if constexpr (!ROUTED) {
      if (lane < 8) pl = ld_cg_s32(route_pos + t * 8 + lane);
    }
    const unsigned present = __ballot_sync(FULL, pl >= 0);  // bit k: route k is local (k < 8)
    extern __shared__ float4 s_v[];  // [NORM_VROWS][2][512]: thread tid's columns of the j-th present route
    auto load = [&](int k, uint4 (&r)[2]) {
      const __nv_bfloat16* yp = static_cast<const __nv_bfloat16*>(yv) + (size_t)__shfl_sync(FULL, pl, k) * H + col;
      r[0] = ld_cg_u4(yp);
      r[1] = ld_cg_u4(yp + split_stride);
    };
    auto scaled = [&](const uint4 (&r)[2], float (&v)[8]) {
      const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&r[0]);
      const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&r[1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(ba[i]);
        const float2 fb = __bfloat1622float2(bb[i]);
        v[2 * i] = bf16f(fa.x + fb.x) * w1[2 * i];  // bf16f: SGLang rounds the summed y to BF16
        v[2 * i + 1] = bf16f(fa.y + fb.y) * w1[2 * i + 1];  // bf16f
      }
    };
    auto keep = [&](int j, const float (&v)[8]) {
      if (j < NORM_VROWS) {
        s_v[(2 * j) * 512 + tid] = make_float4(v[0], v[1], v[2], v[3]);
        s_v[(2 * j + 1) * 512 + tid] = make_float4(v[4], v[5], v[6], v[7]);
      }
    };
    int j = 0;
    for (unsigned rest = present; rest != 0u; j += 2) {
      const int k0 = __ffs(rest) - 1;
      rest &= rest - 1u;
      const bool two = rest != 0u;
      const int k1 = two ? __ffs(rest) - 1 : k0;
      if (two) rest &= rest - 1u;
      uint4 r0[2], r1[2];
      load(k0, r0);
      if (two) load(k1, r1);
      float v0[8], v1[8], s0 = 0.0f, s1 = 0.0f;
      scaled(r0, v0);
#pragma unroll
      for (int i = 0; i < 8; ++i) s0 += v0[i] * v0[i];
      if (two) {
        scaled(r1, v1);
#pragma unroll
        for (int i = 0; i < 8; ++i) s1 += v1[i] * v1[i];
      }
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) {
        s0 += __shfl_xor_sync(FULL, s0, sh);
        s1 += __shfl_xor_sync(FULL, s1, sh);
      }
      if (lane == 0) {
        s_red[warp][k0] = s0;
        if (two) s_red[warp][k1] = s1;
      }
      keep(j, v0);
      if (two) keep(j + 1, v1);
    }
    __syncthreads();
    float scl = 0.0f;
    if (lane < 8 && ((present >> lane) & 1u)) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += s_red[w][lane];
      scl = twl * rsqrtf(tot * (1.0f / H) + eps);
    }
    j = 0;
    for (unsigned rest = present; rest != 0u; ++j) {
      const int k = __ffs(rest) - 1;
      rest &= rest - 1u;
      const float sc = __shfl_sync(FULL, scl, k);
      float v[8];
      if (j < NORM_VROWS) {
        const float4 a = s_v[(2 * j) * 512 + tid], b = s_v[(2 * j + 1) * 512 + tid];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
      } else {
        uint4 r[2];
        load(k, r);
        scaled(r, v);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] += v[i] * sc;
    }
  }
  uint4 packed;
  __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) pb[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + col) = packed;
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, int smem, cudaStream_t stream, Args... args);

template <int NW, int NT, bool DIRECT = false>
void launch_split(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13s,
                  const torch::Tensor& gs13, const torch::Tensor& w2q, const torch::Tensor& w2s,
                  const torch::Tensor& gs2, const torch::Tensor& meta, const torch::Tensor& sorted_route,
                  torch::Tensor& inter, torch::Tensor& y, int nslots, cudaStream_t stream,
                  const int* lo_ptr = nullptr, int* direct_pos = nullptr) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(expert_gemm<false, NW, NT, DIRECT>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    configured = true;
  }
  const int w2_smem = x.size(0) == 1 ? 65536 : 0;
  expert_gemm<true, NW, NT, DIRECT><<<dim3(2 * H / (NT * 16), nslots), NW * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w13q.data_ptr()),
      reinterpret_cast<const uint2*>(w13s.data_ptr()), gs13.data_ptr<float>(), meta.data_ptr<int>(),
      sorted_route.data_ptr<int>(), inter.data_ptr(), 2 * H / 64, lo_ptr, direct_pos);
  expert_gemm<false, NW, NT, DIRECT><<<dim3(H / (NT * 16), nslots), NW * 32, w2_smem, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<const uint4*>(w2q.data_ptr()),
      reinterpret_cast<const uint2*>(w2s.data_ptr()), gs2.data_ptr<float>(), meta.data_ptr<int>(),
      sorted_route.data_ptr<int>(), y.data_ptr(), H / 64, lo_ptr);
}

template <bool W13, bool POS, bool SIX = false>
int mid_ctas(int device) {
  static int ctas = 0;
  if (ctas == 0) {
    int sms = 0, per_sm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    if constexpr (W13 && SIX) {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w13_six, 128, 0));
    } else if constexpr (W13) {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w13<POS>, 128, 0));
    } else if constexpr (SIX) {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w2_six, 128, 0));
    } else {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w2<POS>, 128, 0));
    }
    ctas = sms * per_sm;
  }
  return ctas;
}

template <bool W13>
int mid16_ctas(int device) {
  static int ctas = 0;
  if (ctas == 0) {
    int sms = 0, per_sm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    if constexpr (W13) {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w13_16, 128, 0));
    } else {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mid_w2_16, 128, 0));
    }
    ctas = sms * per_sm;
  }
  return ctas;
}

void launch_mid(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13s,
                const torch::Tensor& gs13, const torch::Tensor& w2q, const torch::Tensor& w2s,
                const torch::Tensor& gs2, const torch::Tensor& meta, const torch::Tensor& items,
                const torch::Tensor& sorted_route, torch::Tensor& inter, torch::Tensor& y, bool pos13, bool pos2,
                bool six13, bool six2, cudaStream_t stream, const torch::Tensor& w13qh,
                const torch::Tensor& w2qh, const torch::Tensor& panel) {
  TORCH_CHECK(items.size(0) <= MID_ITEMS && meta.numel() >= MID_READY + MAXE * MID_PASSES,
              "M=9..32: at most MID_ITEMS route items; meta holds the ready counts");
  TORCH_CHECK((!six13 || pos13) && (!six2 || pos2), "six-bit scales need a positive normal bank");
  const int* mp = static_cast<const int*>(meta.data_ptr<int>());
  const int dev = x.get_device();
  if (six13 && six2 && x.size(0) > MID_PIPE_T) {
    TORCH_CHECK(panel.scalar_type() == at::kBFloat16 && panel.is_contiguous() && panel.dim() == 2 &&
                    panel.size(1) == H && panel.size(0) >= x.size(0) * TOPK,
                "mid_w13_16: panel must be the pre-expert norm's [>= M * 8, 4096] BF16 route panel");
    TORCH_CHECK(meta.numel() >= MID_TAB + 4 + 4 * MID_ITEMS && reinterpret_cast<uintptr_t>(mp) % 16 == 0,
                "M=9..32: meta holds the paired-entry table (vs-prodtable)");
    const int g13 = std::min(mid16_ctas<true>(dev), (int)items.size(0) * (2 * H / 32));
    launch_pdl(mid_w13_16, dim3(g13), 128, 0, stream, reinterpret_cast<const __nv_bfloat16*>(panel.data_ptr()),
               reinterpret_cast<const uint4*>(w13qh.data_ptr()), reinterpret_cast<const uint2*>(w13s.data_ptr()),
               static_cast<const float*>(gs13.data_ptr<float>()), mp, static_cast<const int*>(items.data_ptr<int>()),
               reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), meta.data_ptr<int>() + MID_READY);
    const int g2 = std::min(mid16_ctas<false>(dev), (int)items.size(0) * (H / 32));
    launch_pdl(mid_w2_16, dim3(g2), 128, 0, stream, reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()),
               reinterpret_cast<const uint4*>(w2qh.data_ptr()), reinterpret_cast<const uint2*>(w2s.data_ptr()),
               static_cast<const float*>(gs2.data_ptr<float>()), mp, static_cast<const int*>(items.data_ptr<int>()),
               reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
    return;
  }
  const int ctas13 = six13 ? mid_ctas<true, true, true>(dev) : pos13 ? mid_ctas<true, true>(dev) : mid_ctas<true, false>(dev);
  const int g13 = std::min(ctas13, (int)items.size(0) * (2 * H / 32));
  launch_pdl(six13 ? mid_w13_six : pos13 ? mid_w13<true> : mid_w13<false>, dim3(g13), 128, 0, stream,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w13q.data_ptr()),
             reinterpret_cast<const uint2*>(w13s.data_ptr()), static_cast<const float*>(gs13.data_ptr<float>()), mp,
             static_cast<const int*>(items.data_ptr<int>()), static_cast<const int*>(sorted_route.data_ptr<int>()),
             reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), meta.data_ptr<int>() + MID_READY);
  const int ctas2 = six2 ? mid_ctas<false, true, true>(dev) : pos2 ? mid_ctas<false, true>(dev) : mid_ctas<false, false>(dev);
  const int g2 = std::min(ctas2, (int)items.size(0) * (H / 32));
  launch_pdl(six2 ? mid_w2_six : pos2 ? mid_w2<true> : mid_w2<false>, dim3(g2), 128, 0, stream,
             reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<const uint4*>(w2q.data_ptr()),
             reinterpret_cast<const uint2*>(w2s.data_ptr()), static_cast<const float*>(gs2.data_ptr<float>()), mp,
             static_cast<const int*>(items.data_ptr<int>()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
}

constexpr int W2D_STAGES = 4;
constexpr int W2D_KGW = KG / 8;                    // k-groups per warp
constexpr int W2D_STAGE = 4 * 32 * 16 + 32 * 8;   // one k-group: four m16 tiles of codes, then scales
constexpr int W2D_SMEM = 8 * W2D_STAGES * W2D_STAGE;
static_assert(W2D_STAGES >= 2 && W2D_STAGES - 2 <= 2 && W2D_STAGES <= W2D_KGW, "wait counts cover 0..2");

__device__ __forceinline__ void cp_async_wait_upto(int n) {
  switch (n) {
    case 0: cp_async_wait<0>(); break;
    case 1: cp_async_wait<1>(); break;
    default: cp_async_wait<2>(); break;
  }
}

__global__ void __launch_bounds__(256, 2) w2_direct(
    const __nv_bfloat16* __restrict__ inter, const uint4* __restrict__ wq, const uint2* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ ids, const int* __restrict__ lo_ptr, float* __restrict__ y) {
  extern __shared__ __align__(16) unsigned char dsm[];
  __shared__ float red[8][64];
  pdl_trigger();  // the expert norm may start and load its weights
  const int s = blockIdx.y;
  const int e = (ids[s] - __ldg(lo_ptr)) & 255;  // local ownership as in expert_gemm's DIRECT path
  if (e >= MAXE) {
    if (blockIdx.x == 0 && s == 0) pdl_wait();
    return;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int kg0 = warp * W2D_KGW;
  const size_t tile = (size_t)e * (H / 64) + blockIdx.x;
  const uint4* wp = wq + (tile * KG + kg0) * 128 + lane;
  const uint2* sp = wsf + (tile * KG + kg0) * 32 + lane;
  const unsigned char* ring = dsm + warp * (W2D_STAGES * W2D_STAGE);
  const uint32_t rb = smem_u32(ring);
  auto issue = [&](int i) {  // k-group kg0 + i into ring stage i % W2D_STAGES
    const uint32_t st = rb + (i % W2D_STAGES) * W2D_STAGE;
#pragma unroll
    for (int t = 0; t < 4; ++t) cp_async16_w(st + t * 512 + lane * 16, wp + i * 128 + t * 32);
    cp_async8_w(st + 2048 + lane * 8, sp + i * 32);
    cp_async_commit();
  };
#pragma unroll
  for (int i = 0; i < W2D_STAGES; ++i) issue(i);

  pdl_wait();  // w13 has completed: the intermediate row is written and visible
  uint4 xr[W2D_KGW][2];
  {
    const uint4* xp = reinterpret_cast<const uint4*>(inter + (size_t)s * H + kg0 * 64 + c * 16);
#pragma unroll
    for (int i = 0; i < W2D_KGW; ++i) {
      xr[i][0] = make_uint4(0u, 0u, 0u, 0u);
      xr[i][1] = make_uint4(0u, 0u, 0u, 0u);
      if (g == 0) {
        xr[i][0] = __ldcg(xp + i * 8);
        xr[i][1] = __ldcg(xp + i * 8 + 1);
      }
    }
  }
  cp_async_wait<0>();

  float acc[4][4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;
#pragma unroll
  for (int i = 0; i < W2D_KGW; ++i) {
    if (i >= W2D_STAGES) cp_async_wait_upto(min(i + W2D_STAGES - 2, W2D_KGW - 1) - i);
    const unsigned char* st = ring + (i % W2D_STAGES) * W2D_STAGE;
    Frag<4> f;
#pragma unroll
    for (int t = 0; t < 4; ++t) f.w[t] = *reinterpret_cast<const uint4*>(st + t * 512 + lane * 16);
    f.s = *reinterpret_cast<const uint2*>(st + 2048 + lane * 8);
    f.x[0] = xr[i][0];
    f.x[1] = xr[i][1];
    if (i >= 1 && i + W2D_STAGES - 1 < W2D_KGW) issue(i + W2D_STAGES - 1);  // the stage read last iteration
    compute_frag<4>(f, acc);
  }

  if (c == 0) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      red[warp][16 * t + g] = acc[t][0];
      red[warp][16 * t + 8 + g] = acc[t][2];
    }
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w][threadIdx.x];
    y[(size_t)s * H + 64 * blockIdx.x + threadIdx.x] = v * (gs[e] * 256.0f);
  }
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

void launch_direct(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13s,
                   const torch::Tensor& gs13, const torch::Tensor& w2q, const torch::Tensor& w2s,
                   const torch::Tensor& gs2, const torch::Tensor& ids, const torch::Tensor& sorted_route,
                   torch::Tensor& inter, torch::Tensor& y, cudaStream_t stream, const int* lo_ptr, int* direct_pos,
                   const torch::Tensor& prew, float pre_eps) {
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(w2_direct, cudaFuncAttributeMaxDynamicSharedMemorySize, W2D_SMEM));
    configured = true;
  }
  TORCH_CHECK(prew.numel() == H && prew.is_contiguous(), "pre-expert norm gains: [4096] contiguous BF16");
  launch_pdl(expert_gemm<true, 8, 4, true, true>, dim3(2 * H / 64, TOPK), 256, 0, stream,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w13q.data_ptr()),
             reinterpret_cast<const uint2*>(w13s.data_ptr()), static_cast<const float*>(gs13.data_ptr<float>()),
             static_cast<const int*>(ids.data_ptr<int>()), static_cast<const int*>(sorted_route.data_ptr<int>()),
             inter.data_ptr(), 2 * H / 64, lo_ptr, direct_pos,
             reinterpret_cast<const __nv_bfloat16*>(prew.data_ptr()), pre_eps);
  launch_pdl(w2_direct, dim3(H / 64, TOPK), 256, W2D_SMEM, stream,
             reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<const uint4*>(w2q.data_ptr()),
             reinterpret_cast<const uint2*>(w2s.data_ptr()), static_cast<const float*>(gs2.data_ptr<float>()),
             static_cast<const int*>(ids.data_ptr<int>()), lo_ptr, y.data_ptr<float>());
}

__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void nbar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void nbar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void wbar_sync(int id, int n) {
  __syncwarp();
  nbar_sync(id, n);
}
__device__ __forceinline__ void wbar_arrive(int id, int n) {
  __syncwarp();
  nbar_arrive(id, n);
}
__device__ __forceinline__ int nth_slot(uint32_t mask, int i) {
#pragma unroll 1
  for (int k = 0; k < i; ++k) mask &= mask - 1;
  return __ffs(mask) - 1;
}

constexpr int P8_CW = 16;                           // consumer warps: one k-group of each stage each
constexpr int P8_NW = 8;                            // norm warps (CTA G-1-t, t < M: token t)
constexpr int P8_THREADS = 32 * (P8_CW + 2 + P8_NW);
constexpr int P8_MAXM = 8;
constexpr int P8_KGS = P8_CW;                       // k-groups per ring stage
constexpr int P8_CODES = P8_KGS * 2048;             // codes of a 64-row tile's P8_KGS k-groups
constexpr int P8_WSTAGE = P8_CODES + P8_KGS * 256;  // and their scales
constexpr int P8_T13 = 2 * H / 64;                  // w13 tiles per expert
constexpr int P8_P2 = 2 * H / 64;                   // w2 pieces per expert (64 rows, one K half)
constexpr int P8_NST13 = KG / P8_KGS;               // stages per w13 unit
constexpr int P8_NST2 = KG / 2 / P8_KGS;            // stages per w2 unit
constexpr int P8_DEPTH = 3;                         // ring stages
constexpr int P8_AROW = 2 * P8_KGS * 64 + 16;       // bytes per activation row slice of a stage (16-byte pad)
constexpr int P8_ACT = P8_WSTAGE;                   // stage offset of the activation rows (after codes, scales)
constexpr int P8_STAGE = P8_ACT + P8_MAXM * P8_AROW;
constexpr int P8_RCOL = 68;                         // floats per B column of a warp's partial sums (64 rows + pad)
constexpr int P8_RWARP = 8 * P8_RCOL;               // floats per consumer warp's partial sums
constexpr int P8_RED = P8_DEPTH * P8_STAGE;         // one bank of P8_CW warps' partial sums
constexpr int P8_YBUF = P8_RED + P8_CW * P8_RWARP * 4;  // the norm's route: two K-half y rows, FP32
constexpr int P8_NRED = P8_YBUF + 2 * H * 4;        // the norm warps' sums of squares, two buffers
constexpr int P8_TAB = P8_NRED + 2 * 4 * P8_NW;     // routing tables (ints, offsets below)
constexpr int P8_BAR = P8_TAB + 4 * 256;            // full[P8_DEPTH], empty[P8_DEPTH], then the norm's
constexpr int P8_SMEM = P8_BAR + 16 * P8_DEPTH + 8;
constexpr int P8_NQ = H / (4 * 32 * P8_NW);         // float4 column groups per norm thread
constexpr int P8_TEAM = 32 * (P8_CW + 1);           // consumers and the epilogue warp
constexpr int TAB_OFF = 0;                          // [32] first route position of local expert e
constexpr int TAB_CNT = 32;                         // [32] routes (tokens) of local expert e
constexpr int TAB_RPOS = 64;                        // [64] position of route r (-1: not local)
constexpr int TAB_REXP = 128;                       // [64] local expert of route r (-1: not local)
constexpr int TAB_N = 192;                          // [64] scratch: routes per expert among r < 32, r >= 32
constexpr int TAB_EXP = TAB_N + 32;                 // [32] expert id by active ordinal (D8P8Consumer s148:
constexpr int P8_READY = 2 * MAXE + 1;
constexpr int P8_ENTRY = P8_READY;
static_assert(P8_SMEM <= 227 * 1024, "one CTA per SM");
static_assert(P8_BAR % 8 == 0 && P8_STAGE % 16 == 0 && P8_AROW % 16 == 0, "barrier and copy alignment");
static_assert(P8_NST2 * P8_KGS * 2 == KG, "a w2 K half is whole stages");

__device__ __forceinline__ void p8_norm(float* __restrict__ y, const int* tab, int t, int m,
                                        const float* __restrict__ tw, const __nv_bfloat16* __restrict__ nw,
                                        __nv_bfloat16* __restrict__ out, int* __restrict__ ready, float eps, int tid,
                                        float* s_red, const float* ybuf, uint32_t ybuf_s, uint32_t ybar) {
  constexpr int QS = 32 * P8_NW;  // float4 groups between a thread's groups
  const int warp = tid >> 5, lane = tid & 31;
  const int nr = m * TOPK;
  uint2 nraw[P8_NQ];
#pragma unroll
  for (int i = 0; i < P8_NQ; ++i) nraw[i] = __ldg(reinterpret_cast<const uint2*>(nw) + tid + QS * i);
  float scales[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) scales[k] = 0.0f;
  int ph = 0, par = 0, previous = -1;
  for (int order = 0; order < TOPK; ++order) {
    int e = MAXE, slot = -1;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int r = t * TOPK + k;
      const int candidate = tab[TAB_REXP + r];
      if (tab[TAB_RPOS + r] >= 0 && candidate > previous && candidate < e) {
        e = candidate;
        slot = k;
      }
    }
    if (slot < 0) break;
    previous = e;
    const int r = t * TOPK + slot, p = tab[TAB_RPOS + r];
    if (tid == 0) {
      while (ld_acquire(ready + MAXE + tab[TAB_REXP + r]) < P8_P2) __nanosleep(64);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_expect_tx(ybar, 2 * H * 4);
      bulk_g2s(ybuf_s, y + (size_t)p * H, H * 4, ybar);
      bulk_g2s(ybuf_s + H * 4, y + (size_t)(nr + p) * H, H * 4, ybar);
    }
    mbar_wait(ybar, ph);
    ph ^= 1;
    float v[4 * P8_NQ], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < P8_NQ; ++i) {
      const float4 a = reinterpret_cast<const float4*>(ybuf)[tid + QS * i];
      const float4 b = reinterpret_cast<const float4*>(ybuf + H)[tid + QS * i];
      const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&nraw[i]);
      v[4 * i] = bf16f(a.x + b.x) * bf16f(1.0f + __bfloat162float(wb[0]));  // bf16f: SGLang rounds y and (1+w) to BF16
      v[4 * i + 1] = bf16f(a.y + b.y) * bf16f(1.0f + __bfloat162float(wb[1]));  // bf16f
      v[4 * i + 2] = bf16f(a.z + b.z) * bf16f(1.0f + __bfloat162float(wb[2]));  // bf16f
      v[4 * i + 3] = bf16f(a.w + b.w) * bf16f(1.0f + __bfloat162float(wb[3]));  // bf16f
      ss += v[4 * i] * v[4 * i] + v[4 * i + 1] * v[4 * i + 1] + v[4 * i + 2] * v[4 * i + 2] +
            v[4 * i + 3] * v[4 * i + 3];
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_red[par * P8_NW + warp] = ss;
    wbar_sync(6, 32 * P8_NW);
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < P8_NW; ++w) tot += s_red[par * P8_NW + w];
    const float sc = __ldcg(tw + r) * rsqrtf(tot * (1.0f / H) + eps);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (k == slot) scales[k] = sc;
    }
#pragma unroll
    for (int i = 0; i < P8_NQ; ++i) {
      reinterpret_cast<float4*>(y + (size_t)p * H)[tid + QS * i] =
          make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    }
    par ^= 1;
  }
  float o[4 * P8_NQ];
#pragma unroll
  for (int i = 0; i < 4 * P8_NQ; ++i) o[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int p = tab[TAB_RPOS + t * TOPK + k];
    if (p >= 0) {
#pragma unroll
      for (int i = 0; i < P8_NQ; ++i) {
        const float4 v = ld_cg_f4(reinterpret_cast<const float4*>(y + (size_t)p * H) + tid + QS * i);
        o[4 * i] += v.x * scales[k];
        o[4 * i + 1] += v.y * scales[k];
        o[4 * i + 2] += v.z * scales[k];
        o[4 * i + 3] += v.w * scales[k];
      }
    }
  }
  pdl_wait();
#pragma unroll
  for (int i = 0; i < P8_NQ; ++i) {
    uint2 packed;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
    pb[0] = __floats2bfloat162_rn(o[4 * i], o[4 * i + 1]);
    pb[1] = __floats2bfloat162_rn(o[4 * i + 2], o[4 * i + 3]);
    reinterpret_cast<uint2*>(out + (size_t)t * H)[tid + QS * i] = packed;
  }
}

template <bool POS>
__global__ void __launch_bounds__(P8_THREADS, 1) p8_fused(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw,
    const unsigned char* __restrict__ w13q, const unsigned char* __restrict__ w13s, const float* __restrict__ gs13,
    const unsigned char* __restrict__ w2q, const unsigned char* __restrict__ w2s, const float* __restrict__ gs2,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ inter, float* __restrict__ y,
    __nv_bfloat16* __restrict__ out, int* __restrict__ ready, int* __restrict__ route_flag, int m,
    const int* __restrict__ lo_ptr, int cnt, float eps) {
  pdl_trigger();
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nr = m * TOPK;
  const int lo = __ldg(lo_ptr);
  const uint32_t base = smem_u32(sm);
  const uint32_t full = base + P8_BAR, empty = full + 8 * P8_DEPTH, ybar = empty + 8 * P8_DEPTH;
  int* const tab = reinterpret_cast<int*>(sm + P8_TAB);
  float* const red = reinterpret_cast<float*>(sm + P8_RED);
  if (threadIdx.x == 0) {
    for (int i = 0; i < P8_DEPTH; ++i) {
      mbar_init(full + 8 * i, 1);
      mbar_init(empty + 8 * i, P8_CW * 32);  // D9P8Addr s165: every consumer lane arrives (was lane 0
    }
    mbar_init(ybar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (route_flag != nullptr) {
      while (ld_acquire(route_flag) == 0) __nanosleep(32);
      if (atom_add_acq_rel(ready + P8_ENTRY, 1) == (int)gridDim.x - 1) {
        ready[P8_ENTRY] = 0;
        *route_flag = 0;
      }
    }
  }
  __syncthreads();
  int ea = -1, eb = -1;
  if (lane < nr) {
    const int e = (__ldcg(ids + lane) - lo) & 255;
    if (e < cnt) ea = e;
  }
  if (lane + 32 < nr) {
    const int e = (__ldcg(ids + lane + 32) - lo) & 255;
    if (e < cnt) eb = e;
  }
  const uint32_t active =
      __reduce_or_sync(0xffffffffu, (ea >= 0 ? 1u << ea : 0u) | (eb >= 0 ? 1u << eb : 0u));
  const int n13 = P8_T13 * __popc(active);
  const int nunits = 2 * n13;

  if (warp == P8_CW) {  // producer warp: lane 0 copies codes and scales, lane n < T activation row n
    auto unit = [&](int u, int& T, const unsigned char*& arow, const unsigned char*& q, const unsigned char*& sc,
                    int& nst) {
      const bool w13 = u < n13;
      const int v = w13 ? u : u - n13;
      const int e = nth_slot(active, v >> 7);  // D8P8Consumer s148: producer keeps the loop (it is
      const uint32_t ma = __ballot_sync(0xffffffffu, ea == e), mb = __ballot_sync(0xffffffffu, eb == e);
      const int ta = __popc(ma);
      T = ta + __popc(mb);
      const int off = __popc(__ballot_sync(0xffffffffu, ea >= 0 && ea < e)) +
                      __popc(__ballot_sync(0xffffffffu, eb >= 0 && eb < e));
      arow = nullptr;
      if (lane < T) {
        if (w13) {
          const int r = lane < ta ? nth_slot(ma, lane) : 32 + nth_slot(mb, lane - ta);
          arow = reinterpret_cast<const unsigned char*>(x + (size_t)(r / TOPK) * H);
        } else {
          arow = reinterpret_cast<const unsigned char*>(inter + (size_t)(off + lane) * H + (v & 1) * (H / 2));
        }
      }
      const size_t kg0 = w13 ? ((size_t)e * P8_T13 + (v & 127)) * KG
                             : ((size_t)e * (H / 64) + ((v & 127) >> 1)) * KG + (v & 1) * (KG / 2);
      q = (w13 ? w13q : w2q) + kg0 * 2048;
      sc = (w13 ? w13s : w2s) + kg0 * 256;
      nst = w13 ? P8_NST13 : P8_NST2;
      return e;
    };
    int pre = 0;
    if ((int)blockIdx.x < n13) {
      const int v = (int)blockIdx.x;
      const int e = nth_slot(active, v >> 7);
      const uint32_t ma = __ballot_sync(0xffffffffu, ea == e), mb = __ballot_sync(0xffffffffu, eb == e);
      const int T = __popc(ma) + __popc(mb);
      const size_t kg0 = ((size_t)e * P8_T13 + (v & 127)) * KG;
      const unsigned char* const q = w13q + kg0 * 2048;
      const unsigned char* const sc = w13s + kg0 * 256;
      pre = min(P8_DEPTH, P8_NST13);
      if (lane == 0) {
        for (int j = 0; j < pre; ++j) {
          mbar_expect_tx(full + 8 * j, P8_WSTAGE + T * (2 * P8_KGS * 64));
          bulk_g2s_w(base + j * P8_STAGE, q + j * P8_CODES, P8_CODES, full + 8 * j);
          bulk_g2s_w(base + j * P8_STAGE + P8_CODES, sc + j * (P8_KGS * 256), P8_KGS * 256, full + 8 * j);
        }
      }
    }
    pdl_wait();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    int st = 0, ph = 0;
    for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
      const bool w13 = u < n13;
      int T, nst;
      const unsigned char *arow, *q, *sc;
      const int e = unit(u, T, arow, q, sc, nst);
      for (int j = 0; j < nst; ++j) {
        mbar_wait(empty + 8 * st, ph ^ 1);  // every lane: the consumers have released the slot
        if (lane == 0 && !(u == (int)blockIdx.x && j < pre)) {
          mbar_expect_tx(full + 8 * st, P8_WSTAGE + T * (2 * P8_KGS * 64));
          bulk_g2s_w(base + st * P8_STAGE, q + j * P8_CODES, P8_CODES, full + 8 * st);
          bulk_g2s_w(base + st * P8_STAGE + P8_CODES, sc + j * (P8_KGS * 256), P8_KGS * 256, full + 8 * st);
        }
        if (!w13 && j == 0 && lane < T) {
          while (ld_acquire(ready + e) < P8_T13) __nanosleep(32);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        __syncwarp();  // lane 0's expect_tx precedes the row copies' completions
        if (lane < T)
          bulk_g2s(base + st * P8_STAGE + P8_ACT + lane * P8_AROW, arow + j * (2 * P8_KGS * 64), 2 * P8_KGS * 64,
                   full + 8 * st);
        if (++st == P8_DEPTH) {
          st = 0;
          ph ^= 1;
        }
      }
    }
    return;
  }

  if (warp == 0) {  // routing tables
    int* const s_n = tab + TAB_N;  // [0, 32): routes r < 32 per expert; [32, 64): routes r >= 32
    s_n[lane] = 0;
    s_n[32 + lane] = 0;
    __syncwarp();
    const uint32_t lt = (1u << lane) - 1u;
    const uint32_t ma = __match_any_sync(0xffffffffu, ea), mb = __match_any_sync(0xffffffffu, eb);
    if (ea >= 0 && (ma & lt) == 0) s_n[ea] = __popc(ma);
    if (eb >= 0 && (mb & lt) == 0) s_n[32 + eb] = __popc(mb);
    __syncwarp();
    const int c = s_n[lane] + s_n[32 + lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int w = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += w;
    }
    tab[TAB_OFF + lane] = incl - c;
    tab[TAB_CNT + lane] = c;
    __syncwarp();
    int pa = -1, pb = -1;
    if (ea >= 0) pa = tab[TAB_OFF + ea] + __popc(ma & lt);
    if (eb >= 0) pb = tab[TAB_OFF + eb] + s_n[eb] + __popc(mb & lt);
    tab[TAB_RPOS + lane] = pa;
    tab[TAB_RPOS + 32 + lane] = pb;
    tab[TAB_REXP + lane] = ea;
    tab[TAB_REXP + 32 + lane] = eb;
    if (lane == 0) {
      uint32_t rest = active;
      int i = 0;
      while (rest) {
        tab[TAB_EXP + i] = __ffs(rest) - 1;
        rest &= rest - 1;
        ++i;
      }
    }
  }
  wbar_sync(1, 32 * (P8_CW + 1 + P8_NW));  // every thread but the producer's

  if (warp >= P8_CW + 2) {  // norm warps
    const int t = (int)gridDim.x - 1 - (int)blockIdx.x;
    if (t < m)
      p8_norm(y, tab, t, m, tw, nw, out, ready, eps, threadIdx.x - 32 * (P8_CW + 2),
              reinterpret_cast<float*>(sm + P8_NRED), reinterpret_cast<const float*>(sm + P8_YBUF),
              base + P8_YBUF, ybar);
    return;
  }

  if (warp == P8_CW + 1) {  // epilogue
    for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
      const bool w13 = u < n13;
      const int v = w13 ? u : u - n13;
      const int e = tab[TAB_EXP + (v >> 7)];  // D8P8Consumer s148: ordinal table, was nth_slot loop
      const int off = tab[TAB_OFF + e], T = tab[TAB_CNT + e];
      const float gsc = __ldg((w13 ? gs13 : gs2) + e) * hot_unscale<POS>();
      const bool reuse = u + (int)gridDim.x < nunits;  // the consumers write the bank again
      wbar_sync(2, P8_TEAM);  // the consumers have stored this unit's partial sums
      float a[P8_MAXM], b[P8_MAXM];
#pragma unroll
      for (int n = 0; n < P8_MAXM; ++n) {
        if (n >= T) break;  // D9P8Epilogue s164: T-trip early exit (T uniform: converged, same FP order)
        a[n] = 0.0f;
        b[n] = 0.0f;
#pragma unroll
        for (int w = 0; w < P8_CW; ++w) {
          a[n] += red[w * P8_RWARP + n * P8_RCOL + lane];
          b[n] += red[w * P8_RWARP + n * P8_RCOL + 32 + lane];
        }
      }
      if (reuse) wbar_arrive(4, P8_TEAM);
      if (w13) {
#pragma unroll
        for (int n = 0; n < P8_MAXM; ++n) {
          if (n >= T) break;  // D9P8Epilogue s164: T-trip early exit; shfls inside (dead n unread)
          const float ahi = __shfl_sync(0xffffffffu, a[n], (lane + 16) & 31);
          const float blo = __shfl_sync(0xffffffffu, b[n], (lane + 16) & 31);
          const float gv = (lane < 16 ? a[n] : blo) * gsc, uv = (lane < 16 ? ahi : b[n]) * gsc;
          inter[(size_t)(off + n) * H + 32 * (v & 127) + lane] = __float2bfloat16_rn(okc_silu_mul(bf16f(gv), bf16f(uv)));
        }
        __syncwarp();  // the warp's intermediate stores precede lane 0's release
        if (lane == 0) red_release_add(ready + e, 1);
      } else {
#pragma unroll
        for (int n = 0; n < P8_MAXM; ++n) {
          if (n >= T) break;  // D9P8Epilogue s164: T-trip early exit (was predicated stores)
          float* yr = y + ((size_t)(v & 1) * nr + off + n) * H + 64 * ((v & 127) >> 1);
          yr[lane] = a[n] * gsc;
          yr[32 + lane] = b[n] * gsc;
        }
        __syncwarp();  // the warp's y stores precede lane 0's release
        if (lane == 0) red_release_add(ready + MAXE + e, 1);
      }
    }
    return;
  }

  const int g = lane >> 2, c = lane & 3;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  float* const rw = red + warp * P8_RWARP;
  int st = 0, ph = 0;
  for (int u = blockIdx.x, i = 0; u < nunits; u += gridDim.x, ++i) {
    const int e = tab[TAB_EXP + ((u < n13 ? u : u - n13) >> 7)];  // D8P8Consumer s148: ordinal table
    const int T = tab[TAB_CNT + e];
    const bool has = g < T;  // B column g is token g of the expert; zero past its T tokens
    float acc[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;
    const int nst = u < n13 ? P8_NST13 : P8_NST2;
#pragma unroll 1
    for (int j = 0; j < nst; ++j) {  // one stage: this warp's k-group of the unit's next 16
      mbar_wait(full + 8 * st, ph);
      const unsigned char* sp = sm + st * P8_STAGE;
      Frag<4> f;
#pragma unroll
      for (int t = 0; t < 4; ++t) f.w[t] = *reinterpret_cast<const uint4*>(sp + warp * 2048 + t * 512 + lane * 16);
      f.s = *reinterpret_cast<const uint2*>(sp + P8_CODES + warp * 256 + lane * 8);
      const uint4* xp = reinterpret_cast<const uint4*>(sp + P8_ACT + g * P8_AROW + warp * 128 + c * 32);
      f.x[0] = has ? xp[0] : zero;
      f.x[1] = has ? xp[1] : zero;
      compute_frag<4, POS, false, true>(f, acc);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      mbar_arrive(empty + 8 * st);  // D9P8Addr s165: unconditional (empty count is P8_CW * 32 now);
      if (++st == P8_DEPTH) {
        st = 0;
        ph ^= 1;
      }
    }
    if (i >= 1) wbar_sync(4, P8_TEAM);  // the epilogue has read the previous unit from the bank
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int n = 2 * c + (r & 1);
        if (n < T) rw[n * P8_RCOL + 16 * t + g + 8 * (r >> 1)] = acc[t][r];
      }
    wbar_arrive(2, P8_TEAM);
  }
}

void launch_p8(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
               const torch::Tensor& w13q, const torch::Tensor& w13s, const torch::Tensor& gs13,
               const torch::Tensor& w2q, const torch::Tensor& w2s, const torch::Tensor& gs2,
               const torch::Tensor& nw, torch::Tensor& inter, torch::Tensor& y, torch::Tensor& out,
               torch::Tensor& ready, torch::Tensor& route_flag, bool flagged, const int* lo_ptr, int cnt, bool pos,
               float eps,
               cudaStream_t stream) {
  static int ctas = 0;
  if (ctas == 0) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&ctas, cudaDevAttrMultiProcessorCount, x.get_device()));
    C10_CUDA_CHECK(cudaFuncSetAttribute(p8_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, P8_SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(p8_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, P8_SMEM));
  }
  TORCH_CHECK(ready.numel() > P8_ENTRY && ready.scalar_type() == at::kInt, "ready: P8's int32 counters");
  TORCH_CHECK(!flagged || (route_flag.numel() >= 2 && route_flag.scalar_type() == at::kInt),
              "route_flag: pool_router8's counters");
  TORCH_CHECK(y.numel() >= 2 * ids.numel() * H, "y: two K-half banks of route rows");
  if (!flagged) C10_CUDA_CHECK(cudaMemsetAsync(ready.data_ptr<int>(), 0, P8_READY * sizeof(int), stream));
  launch_pdl(pos ? p8_fused<true> : p8_fused<false>, dim3(ctas), P8_THREADS, P8_SMEM, stream,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(),
             reinterpret_cast<const unsigned char*>(w13q.data_ptr()),
             reinterpret_cast<const unsigned char*>(w13s.data_ptr()), gs13.data_ptr<float>(),
             reinterpret_cast<const unsigned char*>(w2q.data_ptr()),
             reinterpret_cast<const unsigned char*>(w2s.data_ptr()), gs2.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
             y.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ready.data_ptr<int>(),
             flagged ? route_flag.data_ptr<int>() + 1 : nullptr, (int)x.size(0), lo_ptr, cnt, eps);
}

struct HotPanel {
  static constexpr int GROUPS = 8;
  static constexpr int BUFFERS = 2;
  static constexpr int ROW = GROUPS * 128 + 16;
  static constexpr int BYTES = 8 * ROW;
  __host__ __device__ static constexpr int offset(int token, int kg, int chunk) {
    return token * ROW + kg * 128 + chunk * 16;
  }
};

template <int HW, int SK, bool POS, bool WAIT, bool SIX>
__device__ __forceinline__ void hot_panel_acc(
    const uint4* wsrc, const uint32_t* ssrc, const __nv_bfloat16* (&xsrc)[Hot<HW>::XPT],
    const bool (&xv)[Hot<HW>::XPT], uint32_t wdst, uint32_t sdst,
    float (&acc)[4][2][4], unsigned char* hsm) {
  using C = Hot<HW>;
  using P = HotPanel;
  constexpr int KGS = KG / SK, XB = HNS * C::WB;
  constexpr int XPP = (8 * 8 + HW * 32 - 1) / (HW * 32);
  static_assert(XPP <= C::XPT, "copy slots cover the eight-token panel");
  static_assert(HW == 4 && HNS == 4 && KGS % P::GROUPS == 0, "whole activation panels");
  static_assert(P::GROUPS % HNS == 0 && P::GROUPS > HNS, "future panel copies retire before its readers");
  static_assert(KGS >= P::BUFFERS * P::GROUPS, "the prologue stages two panels");
  static_assert(XB + P::BUFFERS * P::BYTES <= C::SMEM, "panels fit the existing hot_fused allocation");
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbt = thread_saddr(smem_u32(hsm));
  auto issue_w = [&](int stage) {
    const uint32_t dst = sbt + stage * C::WB;
    cp_async16_w(dst + wdst, wsrc);
    cp_async16_w(dst + wdst + 512, wsrc + 32);
    if (!SIX || stage < 3) cp_async4_w(dst + sdst, SIX ? ssrc + stage * 64 : ssrc);
    wsrc += 128;
    ssrc += SIX ? (stage == 3 ? 192 : 0) : 64;
  };
#pragma unroll
  for (int s = 0; s < HNS - 1; ++s) {
    issue_w(s);
    cp_async_commit();
  }
  if constexpr (WAIT) pdl_wait();
  auto issue_x = [&](int buffer) {
#pragma unroll
    for (int k = 0; k < P::GROUPS; ++k) {
#pragma unroll
      for (int i = 0; i < XPP; ++i) {
        const int p = tid + i * HW * 32;
        const uint32_t dst = sbt + XB + buffer * P::BYTES + P::offset(p >> 3, k, p & 7);
        if (xv[i]) {
          if constexpr (SK == 1)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(xsrc[i] + k * 64) : "memory");
          else
            cp_async16(dst, xsrc[i] + k * 64);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < XPP; ++i) xsrc[i] += P::GROUPS * 64;
  };
  issue_x(0);
  cp_async_commit();
  issue_x(1);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t w3 = 0;
#pragma unroll 1
  for (int panel = 0; panel < KGS; panel += P::GROUPS) {
    if (panel != 0) __syncthreads();
    if (panel != 0 && panel + P::GROUPS < KGS) issue_x((panel / P::GROUPS + 1) % P::BUFFERS);
    const uint32_t xp = XB + (panel / P::GROUPS % P::BUFFERS) * P::BYTES;
#pragma unroll 1
    for (int pk = 0; pk < P::GROUPS; pk += HNS) {
#pragma unroll
      for (int s = 0; s < HNS; ++s) {
        if (panel + pk + s + HNS - 1 < KGS) issue_w((s + HNS - 1) % HNS);
        cp_async_commit();
        cp_async_wait<HNS - 1>();
        const uint32_t xo = xp - s * C::WB + P::offset(g, pk + s, 2 * c);
        hot_step<1, POS, SIX>(hsm + s * C::WB, wdst, sdst, xo, acc, s, &w3);
      }
    }
  }
}

template <int HW, bool GLU, int SK, bool POS, bool WAIT, bool SIX, typename BX>
__device__ __forceinline__ void hot_unit(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ wq, const uint32_t* __restrict__ wsf,
    const float* __restrict__ gs, const int* __restrict__ meta, const int* __restrict__ items,
    const int* __restrict__ sorted_route, void* __restrict__ outp, int rtiles, int n_routes, int it, BX bx_of,
    unsigned char* hsm) {
  using C = Hot<HW>;
  static_assert(!SIX || (POS && HNS == 4 && (KG / SK) % 4 == 0), "six-bit stream: stage s is k-group 4q + s");
  const uint32_t sb = smem_u32(hsm), sbt = thread_saddr(sb);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int q = warp & 1;
  const int bx = bx_of();
  const int rt = (bx / SK) * (HW / 2) + (warp >> 1);
  const int kp = bx % SK;            // K partition
  const int kbase = kp * (KG / SK);  // its first k-group
  const uint32_t wdst = warp * C::WWARP + lane * 16;
  const uint32_t sdst = warp * C::WWARP + 1024 + lane * 4;
  const uint32_t xoff = C::WB + g * XROW + c * 32;
  const int item = ld_cg_s32(items + it);
  const int slot = item & 31;
  const int base = item >> 5;
  const int e = meta[1 + slot];
  const int off = meta[1 + MAXE + slot] + base;
  const int Ti = min(HT, meta[1 + 2 * MAXE + slot] - base);
  const int nch = (Ti + 7) >> 3;
  const int orow = (GLU ? 0 : kp * n_routes) + off;  // first output row (w2: of its K partition's bank)
  const size_t tile = (size_t)e * rtiles + rt;
  const uint4* wsrc = wq + (tile * KG + kbase) * 128 + q * 64 + lane;
  const uint32_t* ssrc = SIX ? wsf + (tile * (KG / 4) + kbase / 4) * 192 + lane * 2 + q
                             : wsf + (tile * KG + kbase) * 64 + lane * 2 + q;
  const __nv_bfloat16* xsrc[C::XPT];
  bool xv[C::XPT];
  uint32_t xd[C::XPT];
#pragma unroll
  for (int i = 0; i < C::XPT; ++i) {
    const int p = tid + i * HW * 32;
    const int n = p >> 3, pc = p & 7;
    xd[i] = C::WB + n * XROW + pc * 16;
    xv[i] = n < Ti;  // token rows past the item stay unfilled; their B columns are never stored
    const int row = xv[i] ? (GLU ? (ld_cg_s32(sorted_route + off + n) >> 3) : (off + n)) : 0;
    xsrc[i] = act + (size_t)row * H + kbase * 64 + pc * 8;
  }
  auto issue = [&]<int NX>(int stage, bool first) {
    const uint32_t s0 = sbt + stage * C::STAGE;
    cp_async16_w(s0 + wdst, wsrc);
    cp_async16_w(s0 + wdst + 512, wsrc + 32);
    if (!SIX || stage < 3) cp_async4_w(s0 + sdst, SIX ? ssrc + stage * 64 : ssrc);
    if (WAIT && first) pdl_wait();
#pragma unroll
    for (int i = 0; i < NX; ++i)
      if (xv[i]) {
        if constexpr (GLU)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(s0 + xd[i]), "l"(xsrc[i]) : "memory");
        else
          cp_async16(s0 + xd[i], xsrc[i]);
      }
    wsrc += 128;
    ssrc += SIX ? (stage == 3 ? 192 : 0) : 64;
#pragma unroll
    for (int i = 0; i < NX; ++i) xsrc[i] += 64;
  };

  float acc[4][2][4];
#pragma unroll
  for (int ch = 0; ch < 4; ++ch)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[ch][t][r] = 0.0f;

  if (nch != 1) {
#pragma unroll
    for (int s = 0; s < HNS - 1; ++s) {
      issue.template operator()<C::XPT>(s, s == 0);  // before NC is known: every copy
      cp_async_commit();
    }
  }
  auto mainloop = [&]<int NC>() {
    if constexpr (NC == 1) {
      hot_panel_acc<HW, SK, POS, WAIT, SIX>(wsrc, ssrc, xsrc, xv, wdst, sdst, acc, hsm);
    } else {
      constexpr int KGS = KG / SK;
      constexpr int NX = (NC * 8 * 8 + HW * 32 - 1) / (HW * 32);
      static_assert(KGS % HNS == 0 && KGS > HNS, "whole ring rounds, the last one peeled");
      uint32_t w3 = 0;  // SIX: the 4q-group's word 3 (ring_word6)
#pragma unroll 1
      for (int kb = 0; kb < KGS - HNS; kb += HNS) {
#pragma unroll
        for (int s = 0; s < HNS; ++s) {
          cp_async_wait<HNS - 2>();
          __syncthreads();
          issue.template operator()<NX>((s + HNS - 1) % HNS, false);
          cp_async_commit();
          hot_step<NC, POS, SIX>(hsm + s * C::STAGE, wdst, sdst, xoff, acc, s, &w3);
        }
      }
#pragma unroll
      for (int s = 0; s < HNS; ++s) {
        cp_async_wait<HNS - 2>();
        __syncthreads();
        if (s == 0) issue.template operator()<NX>(HNS - 1, false);
        cp_async_commit();
        hot_step<NC, POS, SIX>(hsm + s * C::STAGE, wdst, sdst, xoff, acc, s, &w3);
      }
    }
  };
  switch (nch) {
    case 1: mainloop.template operator()<1>(); break;
    case 2: mainloop.template operator()<2>(); break;
    case 3: mainloop.template operator()<3>(); break;
    default: mainloop.template operator()<4>(); break;
  }
  cp_async_wait<0>();

  const float gsc = gs[e] * hot_unscale<POS>();
  const int rte = (bx_of() / SK) * (HW / 2) + (warp >> 1);  // rt
#pragma unroll
  for (int ch = 0; ch < 4; ++ch) {
    if (ch < nch) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int tok = ch * 8 + 2 * c + (r & 1);
        if (tok < Ti) {
          const int row = g + 8 * (r >> 1);
          if (GLU) {
            const float gv = acc[ch][0][r] * gsc, uv = acc[ch][1][r] * gsc;
            const float h = okc_silu_mul(bf16f(gv), bf16f(uv));
            reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(orow + tok) * H + 32 * rte + 16 * q + row] =
                __float2bfloat16_rn(h);
          } else {
            __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(outp) + (size_t)(orow + tok) * H + 64 * rte + 32 * q + row;
            o[0] = __float2bfloat16_rn(acc[ch][0][r] * gsc);
            o[16] = __float2bfloat16_rn(acc[ch][1][r] * gsc);
          }
        }
      }
    }
  }
}

template <int HW, bool SIX = false>
__global__ void __launch_bounds__(HW * 32, 5) hot_fused(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w13q, const uint32_t* __restrict__ w13s,
    const float* __restrict__ gs13, const uint4* __restrict__ w2q, const uint32_t* __restrict__ w2s,
    const float* __restrict__ gs2, int* meta, const int* __restrict__ items, const int* __restrict__ sorted_route,
    __nv_bfloat16* inter, __nv_bfloat16* __restrict__ y, int n_routes, bool routes_wait) {
  constexpr int U13 = 2 * H / 64 / (HW / 2);  // w13 units per item (one K partition)
  constexpr int U2 = H / 64 * 2 / (HW / 2);   // w2 units per item (two K partitions)
  constexpr int HALF = U13 / 2;               // w13 units whose columns one w2 K half reads
  static_assert(U13 == U2, "a unit's bx is u % U13 in both banks (n13 is a multiple of U2)");
  extern __shared__ __align__(16) unsigned char hsm[];
  __shared__ int s_unit;
  if (routes_wait) pdl_wait();
  pdl_trigger();
  const int first = meta[NWIDE];
  const int nhot = meta[NITEMS] - first;
  const int n13 = nhot * U13, nall = n13 + nhot * U2;
  int* const qctr = meta + QCTR;
  int* const done = meta + DONE13;
  if (threadIdx.x == 0) s_unit = *reinterpret_cast<volatile int*>(qctr) < nall ? atomicAdd(qctr, 1) : nall;
  __syncthreads();
  const int u = s_unit;
  if (u >= nall) {
    if (nall == 0 && blockIdx.x == 0) pdl_wait();
    return;
  }
  const auto bx_of = [&] { return *reinterpret_cast<volatile int*>(&s_unit) % U13; };
  if (u < n13) {
    hot_unit<HW, true, 1, true, true, SIX>(x, w13q, w13s, gs13, meta, items, sorted_route, inter, 2 * H / 64, 0,
                                      first + hot_order(u / U13, nhot), bx_of, hsm);
    __syncthreads();  // every thread's intermediate stores precede the release
    if (threadIdx.x == 0) {
      const int v = *reinterpret_cast<volatile int*>(&s_unit);  // u
      red_release_add(done + 2 * (v / U13) + v % U13 / HALF, 1);
    }
  } else {
    const int it = (u - n13) / U2;
    if (threadIdx.x == 0) {
      const int* ready = done + 2 * it + u % 2;  // u % 2 = bx % 2: the unit's K half
      while (ld_acquire(ready) < HALF) __nanosleep(64);
    }
    __syncthreads();  // every thread's intermediate reads follow the acquire
    hot_unit<HW, false, 2, true, false, SIX>(inter, w2q, w2s, gs2, meta, items, sorted_route, y, H / 64, n_routes,
                                        first + hot_order(it, nhot), bx_of, hsm);
  }
}

constexpr int HW = 4;  // warps per hot-path CTA: 128 rows, five CTAs per SM (36 KiB ring each)

cudaStream_t g_side = nullptr;
cudaEvent_t g_fork = nullptr, g_join = nullptr;

template <bool GLU, int SK, bool POS, bool SIX>
void launch_hot_as(const torch::Tensor& act, const torch::Tensor& wact, const torch::Tensor& wq,
                   const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& meta,
                   const torch::Tensor& items, const torch::Tensor& sorted_route, void* out, int rtiles, int n_routes,
                   int wrows, int hot_rows, bool routes_wait, cudaStream_t stream) {
  using C = Hot<HW>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(hot_gemm<HW, GLU, SK, POS, SIX>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        C::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(wide_gemm<GLU, SK, POS, SIX>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        Wide::SMEM));
    configured = true;
  }
  const dim3 grid(rtiles * SK / (HW / 2), hot_rows);
  int* const done = meta.data_ptr<int>() + DONE13;  // w13 -> w2 per-item counts, zeroed by the route compaction
  const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(act.data_ptr());
  const uint4* w = reinterpret_cast<const uint4*>(wq.data_ptr());
  const uint32_t* s = reinterpret_cast<const uint32_t*>(ws.data_ptr());
  const float* g = static_cast<const float*>(gs.data_ptr<float>());
  const int* mp = static_cast<const int*>(meta.data_ptr<int>());
  const int* ip = static_cast<const int*>(items.data_ptr<int>());
  const int* rp = static_cast<const int*>(sorted_route.data_ptr<int>());
  if (wrows > 0) {
    wide_gemm<GLU, SK, POS, SIX><<<dim3(rtiles * SK / 2, wrows), 128, Wide::SMEM, g_side>>>(
        reinterpret_cast<const __nv_bfloat16*>(wact.data_ptr()), w, s, g, mp, ip, rp, out, rtiles, n_routes);
  }
  launch_pdl(hot_gemm<HW, GLU, SK, POS, SIX>, grid, HW * 32, C::SMEM, stream, a, w, s, g, mp, ip, rp, out, done, rtiles,
             n_routes, routes_wait);
}

template <bool GLU, int SK>
void launch_hot_gemm(bool pos, bool six, const torch::Tensor& act, const torch::Tensor& wact, const torch::Tensor& wq,
                     const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& meta,
                     const torch::Tensor& items, const torch::Tensor& sorted_route, void* out, int rtiles,
                     int n_routes, int wrows, int hot_rows, bool routes_wait, cudaStream_t stream) {
  if (six) {
    launch_hot_as<GLU, SK, true, true>(act, wact, wq, ws, gs, meta, items, sorted_route, out, rtiles, n_routes, wrows,
                                       hot_rows, routes_wait, stream);
  } else if (pos) {
    launch_hot_as<GLU, SK, true, false>(act, wact, wq, ws, gs, meta, items, sorted_route, out, rtiles, n_routes, wrows,
                                        hot_rows, routes_wait, stream);
  } else {
    launch_hot_as<GLU, SK, false, false>(act, wact, wq, ws, gs, meta, items, sorted_route, out, rtiles, n_routes,
                                         wrows, hot_rows, routes_wait, stream);
  }
}

template <bool SIX>
void launch_hot_fused(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13s,
                      const torch::Tensor& gs13, const torch::Tensor& w2q, const torch::Tensor& w2s,
                      const torch::Tensor& gs2, const torch::Tensor& meta, const torch::Tensor& items,
                      const torch::Tensor& sorted_route, torch::Tensor& inter, torch::Tensor& y, int n_routes,
                      bool routes_wait, cudaStream_t stream) {
  using C = Hot<HW>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(hot_fused<HW, SIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    configured = true;
  }
  TORCH_CHECK(meta.numel() >= DONE13 + 2 * items.numel(), "meta holds hot_fused's counters");
  const int units = (2 * H / 64 + 2 * (H / 64)) / (HW / 2) * (int)items.size(0);
  launch_pdl(hot_fused<HW, SIX>, dim3(units), HW * 32, C::SMEM, stream,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w13q.data_ptr()),
             reinterpret_cast<const uint32_t*>(w13s.data_ptr()), static_cast<const float*>(gs13.data_ptr<float>()),
             reinterpret_cast<const uint4*>(w2q.data_ptr()), reinterpret_cast<const uint32_t*>(w2s.data_ptr()),
             static_cast<const float*>(gs2.data_ptr<float>()), meta.data_ptr<int>(),
             static_cast<const int*>(items.data_ptr<int>()), static_cast<const int*>(sorted_route.data_ptr<int>()),
             reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
             n_routes, routes_wait);
}

void launch_hot(const torch::Tensor& x, const torch::Tensor& xperm, const torch::Tensor& w13q,
                const torch::Tensor& w13s, const torch::Tensor& gs13, const torch::Tensor& w2q,
                const torch::Tensor& w2s, const torch::Tensor& gs2, const torch::Tensor& w13s6,
                const torch::Tensor& gs13_6, const torch::Tensor& w2s6, const torch::Tensor& gs2_6,
                const torch::Tensor& meta, const torch::Tensor& items, const torch::Tensor& sorted_route,
                torch::Tensor& inter, torch::Tensor& y, bool pos13, bool pos2, bool six13, bool six2, bool wide,
                bool routes_wait, cudaStream_t stream) {
  const int n_routes = (int)x.size(0) * TOPK;
  TORCH_CHECK(meta.numel() >= DONE13 + 2 * items.numel(), "meta holds the hot path's w13 -> w2 counts");
  TORCH_CHECK((!six13 || pos13) && (!six2 || pos2), "six-bit scales need a positive normal bank");
  const int hot_rows = wide ? std::min((int)items.size(0), MAXE) : (int)items.size(0);
  if (!wide && pos13 && pos2) {
    if (six13 && six2)
      launch_hot_fused<true>(x, w13q, w13s6, gs13_6, w2q, w2s6, gs2_6, meta, items, sorted_route, inter, y, n_routes,
                             routes_wait, stream);
    else
      launch_hot_fused<false>(x, w13q, w13s, gs13, w2q, w2s, gs2, meta, items, sorted_route, inter, y, n_routes,
                              routes_wait, stream);
    return;
  }
  const int wrows = wide ? std::min(WCAP, n_routes / HT) : 0;
  if (wide) {
    TORCH_CHECK(g_side != nullptr, "moe_init() must run before the hot path");
    C10_CUDA_CHECK(cudaEventRecord(g_fork, stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(g_side, g_fork, 0));
  }
  launch_hot_gemm<true, 1>(pos13, six13, x, xperm, w13q, six13 ? w13s6 : w13s, six13 ? gs13_6 : gs13, meta, items,
                           sorted_route, inter.data_ptr(), 2 * H / 64, 0, wrows, hot_rows, routes_wait, stream);
  launch_hot_gemm<false, 2>(pos2, six2, inter, inter, w2q, six2 ? w2s6 : w2s, six2 ? gs2_6 : gs2, meta, items,
                            sorted_route, y.data_ptr(), H / 64, n_routes, wrows, hot_rows, false, stream);
  if (wide) {
    C10_CUDA_CHECK(cudaEventRecord(g_join, g_side));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, g_join, 0));
  }
}

template <int RT, int KT, int SPLIT>
struct Proj {
  static constexpr int KW = KT / 4;      // k tiles per warp
  static constexpr int KS = KT * 16;     // k per CTA
  static constexpr int XROW = KS + 8;    // staged activation row (BF16): 16 bytes of padding
  static constexpr int WBYTES = RT * KT * 512;
  static constexpr int SMEM = WBYTES + 8 * XROW * 2;
};

template <int RT, int KT, int SPLIT>
__global__ void __launch_bounds__(128) proj_kernel(
    const __nv_bfloat16* __restrict__ x, int M, int K, const uint4* __restrict__ wf,
    __nv_bfloat16* __restrict__ out, int ldo, int N, float* __restrict__ ws, int* __restrict__ cnt) {
  using P = Proj<RT, KT, SPLIT>;
  constexpr int KW = P::KW;
  extern __shared__ __align__(16) unsigned char psm[];
  __shared__ float red[4][RT * 16][8];
  __shared__ int s_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  pdl_trigger();
  const int ktiles = K / 16;
  const int kt0 = blockIdx.y * KT + warp * KW;
  const int rt0 = blockIdx.x * RT;
  const unsigned char* wsm = psm + (size_t)(warp * RT * KW * 32 + lane) * 16;
  const uint32_t wsb = smem_u32(wsm);
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int kk = 0; kk < KW; ++kk)
      cp_async16_w(wsb + (r * KW + kk) * 512, wf + ((size_t)(rt0 + r) * ktiles + kt0 + kk) * 32 + lane);
  cp_async_commit();
  pdl_wait();  // the producer of x has completed and its writes are visible
  const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(psm + P::WBYTES);
  {
    const uint32_t xsb = smem_u32(xs);
    const __nv_bfloat16* src = x + (size_t)blockIdx.y * P::KS;
    for (int i = threadIdx.x; i < M * (P::KS / 8); i += 128) {
      const int m = i / (P::KS / 8), q = i % (P::KS / 8);
      cp_async16(xsb + (m * P::XROW + q * 8) * 2, src + (size_t)m * K + q * 8);
    }
    cp_async_commit();
  }
  cp_async_wait<0>();
  __syncthreads();  // activations were staged by the whole CTA
  float acc[2][RT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[h][r][i] = 0.0f;
  const uint32_t* xrow = reinterpret_cast<const uint32_t*>(xs + g * P::XROW + warp * KW * 16 + 2 * c);
#pragma unroll
  for (int kk = 0; kk < KW; ++kk) {
    const uint32_t b0 = g < M ? xrow[kk * 8] : 0u;
    const uint32_t b1 = g < M ? xrow[kk * 8 + 4] : 0u;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const uint4 a = *reinterpret_cast<const uint4*>(wsm + (r * KW + kk) * 512);
      mma16816(acc[kk & 1][r], a.x, a.y, a.z, a.w, b0, b1);
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    red[warp][r * 16 + g][2 * c] = acc[0][r][0] + acc[1][r][0];
    red[warp][r * 16 + g][2 * c + 1] = acc[0][r][1] + acc[1][r][1];
    red[warp][r * 16 + g + 8][2 * c] = acc[0][r][2] + acc[1][r][2];
    red[warp][r * 16 + g + 8][2 * c + 1] = acc[0][r][3] + acc[1][r][3];
  }
  if (ldo > N) {  // zero the columns past this GPU's slice
    const int pw = (ldo - N) / 8;
    const int nthreads = gridDim.x * gridDim.y * 128;
    for (int i = (blockIdx.y * gridDim.x + blockIdx.x) * 128 + threadIdx.x; i < M * pw; i += nthreads)
      *reinterpret_cast<uint4*>(out + (size_t)(i / pw) * ldo + N + (i % pw) * 8) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const int n0 = rt0 * 16;
  if constexpr (SPLIT == 1) {
    for (int o = threadIdx.x; o < RT * 16 * M; o += 128) {
      const int row = o % (RT * 16), m = o / (RT * 16);
      const float v = red[0][row][m] + red[1][row][m] + red[2][row][m] + red[3][row][m];
      out[(size_t)m * ldo + n0 + row] = __float2bfloat16_rn(v);
    }
  } else {
    for (int o = threadIdx.x; o < RT * 16 * M; o += 128) {
      const int row = o % (RT * 16), m = o / (RT * 16);
      const float v = red[0][row][m] + red[1][row][m] + red[2][row][m] + red[3][row][m];
      __stcg(ws + ((size_t)blockIdx.y * M + m) * N + n0 + row, v);
    }
    __threadfence();  // this thread's partials are visible before the CTA arrives
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == SPLIT - 1;
    __syncthreads();
    if (s_last) {
      __threadfence();
      for (int o = threadIdx.x; o < RT * 16 * M; o += 128) {
        const int row = o % (RT * 16), m = o / (RT * 16);
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < SPLIT; ++s) v += __ldcg(ws + ((size_t)s * M + m) * N + n0 + row);
        out[(size_t)m * ldo + n0 + row] = __float2bfloat16_rn(v);
      }
      if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
    }
  }
}

template <int RT, int KT, int SPLIT>
void launch_proj(const torch::Tensor& x, const torch::Tensor& wf, torch::Tensor& out, int n, torch::Tensor& ws,
                 torch::Tensor& cnt, cudaStream_t stream) {
  using P = Proj<RT, KT, SPLIT>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(proj_kernel<RT, KT, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1);
  TORCH_CHECK(k == P::KS * SPLIT && n % (RT * 16) == 0 && m <= 8, "projection plan does not fit the shape");
  TORCH_CHECK(n / (RT * 16) <= cnt.numel() && (int64_t)SPLIT * m * n <= ws.numel(), "projection scratch too small");
  launch_pdl(proj_kernel<RT, KT, SPLIT>, dim3(n / (RT * 16), SPLIT), 128, P::SMEM, stream,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), m, k, reinterpret_cast<const uint4*>(wf.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)out.size(1), n, ws.data_ptr<float>(),
             cnt.data_ptr<int>());
}

}  // namespace

void moe_init() {
  if (g_side == nullptr) {
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&g_fork, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&g_join, cudaEventDisableTiming));
  }
  C10_CUDA_CHECK(cudaFuncSetAttribute(norm_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, NORM_SMEM));
  C10_CUDA_CHECK(cudaFuncSetAttribute(norm_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, NORM_SMEM));
}

void moe_route(torch::Tensor ids, torch::Tensor lo, int64_t cnt, torch::Tensor meta, torch::Tensor items,
               torch::Tensor sorted_route, torch::Tensor route_pos, bool wide) {
  TORCH_CHECK(cnt <= MAXE, "at most 32 local experts");
  TORCH_CHECK(ids.is_contiguous() && ids.scalar_type() == at::kInt, "ids must be contiguous int32");
  TORCH_CHECK(meta.numel() > NWIDE, "meta holds the wide item count");
  const int m = (int)ids.numel() / TOPK;
  TORCH_CHECK(!wide || m > 32, "wide items are hot-path items");
  TORCH_CHECK(m <= 8 || m > 32 ||
                  (meta.numel() >= MID_TAB + 4 + 4 * MID_ITEMS && reinterpret_cast<uintptr_t>(meta.data_ptr()) % 16 == 0),
              "M=9..32: meta holds the paired-entry table (vs-prodtable)");
  route_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), (int)ids.numel(), lo.data_ptr<int>(), (int)cnt, meta.data_ptr<int>(),
      items.data_ptr<int>(), sorted_route.data_ptr<int>(), route_pos.data_ptr<int>(),
      (m > 8 && m <= 32) ? MT : HT, wide);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                 torch::Tensor w13q, torch::Tensor w13s, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw,
                 torch::Tensor meta, torch::Tensor items, torch::Tensor sorted_route, torch::Tensor route_pos,
                 torch::Tensor xperm, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor lo,
                 int64_t cnt, int64_t nslots, int64_t hot, double eps, int64_t pdl, int64_t routed,
                 torch::Tensor prew, double pre_eps, bool pos13, bool pos2, torch::Tensor p8_ready,
                 torch::Tensor route_flag, bool flagged, bool routes_wait,
                 torch::Tensor w13s6, torch::Tensor gs13_6, bool six13, torch::Tensor w2s6, torch::Tensor gs2_6,
                 bool six2, torch::Tensor w13qh, torch::Tensor w2qh, torch::Tensor panel) {
  TORCH_CHECK(cnt <= MAXE, "at most 32 local experts");
  TORCH_CHECK(x.size(1) == H, "hidden size must be 4096");
  TORCH_CHECK(!routes_wait || hot, "routes_wait: hot path only");
  const int m = (int)x.size(0);
  const bool y16 = !hot && m > 8 && m <= 36;  // mid33 (t-1036): mid16 also runs at M 33..36
  TORCH_CHECK(y.scalar_type() == ((hot || y16) ? at::kBFloat16 : at::kFloat),
              "y: BF16 for hot K-half banks or completed M=9..32 rows, else FP32");
  TORCH_CHECK(!y16 || (y.is_contiguous() && y.dim() == 2 && y.size(0) == ids.numel() && y.size(1) == H),
              "y: M=9..32 needs one contiguous [routes,4096] BF16 bank");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool wide = hot == 2;
  TORCH_CHECK(!wide || (xperm.sizes() == x.sizes() && xperm.is_contiguous()), "xperm: [M, 4096] contiguous BF16");
  const bool chain = pdl && m == 1;
  const bool chain8 = pdl && !hot && m > 1 && m <= 8;
  const bool mid_pdl = pdl && m > 8;
  if (m != 1 && !routed && !chain8) moe_route(ids, lo, cnt, meta, items, sorted_route, route_pos, wide);
  if (chain8) {
    launch_p8(x, ids, tw, w13qh, w13s, gs13, w2qh, w2s, gs2, nw, inter, y, out, p8_ready, route_flag, flagged,
              lo.data_ptr<int>(),
              (int)cnt, pos13 && pos2, (float)eps, stream);
    return;
  }
  if (chain) {
    launch_direct(x, w13q, w13s, gs13, w2q, w2s, gs2, ids, sorted_route, inter, y, stream, lo.data_ptr<int>(),
                  route_pos.data_ptr<int>(), prew, (float)pre_eps);
  } else if (m == 1) {
    launch_split<8, 4, true>(x, w13q, w13s, gs13, w2q, w2s, gs2, ids, sorted_route, inter, y, 8, stream,
                              lo.data_ptr<int>(), route_pos.data_ptr<int>());
  } else if (hot) {
    launch_hot(x, xperm, w13qh, w13s, gs13, w2qh, w2s, gs2, w13s6, gs13_6, w2s6, gs2_6, meta, items, sorted_route,
               inter, y, pos13, pos2, six13, six2, wide, routes_wait, stream);
  } else if (m <= 8) {
    launch_split<8, 4>(x, w13q, w13s, gs13, w2q, w2s, gs2, meta, sorted_route, inter, y, (int)nslots, stream);
  } else {
    launch_mid(x, w13q, six13 ? w13s6 : w13s, six13 ? gs13_6 : gs13, w2q, six2 ? w2s6 : w2s, six2 ? gs2_6 : gs2,
               meta, items, sorted_route, inter, y, pos13, pos2, six13, six2, stream, w13qh, w2qh, panel);
  }
  const void* yp = y.data_ptr();
  const int* rp = route_pos.data_ptr<int>();
  const float* twp = tw.data_ptr<float>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int split = hot ? m * 8 * H : 0;
  if (chain)
    launch_pdl(norm_kernel<false, true>, dim3(m), 512, 0, stream, yp, rp, twp, nwp, op, (float)eps, 0);
  else if (mid_pdl && hot)
    launch_pdl(norm_kernel<true, false>, dim3(m), 512, NORM_SMEM, stream, yp, rp, twp, nwp, op, (float)eps, split);
  else if (mid_pdl)
    launch_pdl(norm_kernel<true, true, true>, dim3(m), 512, 0, stream, yp, rp, twp, nwp, op, (float)eps, 0);
  else if (hot)
    norm_kernel<false, false><<<m, 512, NORM_SMEM, stream>>>(yp, rp, twp, nwp, op, (float)eps, split);
  else if (y16)
    norm_kernel<false, true, true><<<m, 512, 0, stream>>>(yp, rp, twp, nwp, op, (float)eps, 0);
  else
    norm_kernel<false, true><<<m, 512, 0, stream>>>(yp, rp, twp, nwp, op, (float)eps, 0);
}

void proj_forward(torch::Tensor x, torch::Tensor wf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                  int64_t n, int64_t plan) {
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && wf.is_contiguous(), "contiguous projection operands");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (plan == 0)
    launch_proj<4, 64, 1>(x, wf, out, (int)n, ws, cnt, stream);
  else
    launch_proj<2, 64, 4>(x, wf, out, (int)n, ws, cnt, stream);
}
"""

_MEGA_DECL = r"""
void mega_t1(torch::Tensor attn, torch::Tensor stream, torch::Tensor lo, std::vector<torch::Tensor> w,
             torch::Tensor out_next, torch::Tensor out_stream, torch::Tensor out_ids, torch::Tensor ws,
             torch::Tensor ctr, int64_t grid, int64_t cw_a, int64_t cw_f, int64_t inflight, int64_t hold_inflight,
             int64_t pool_inflight, int64_t p_base4, int64_t p_cap, int64_t pos, torch::Tensor v_scale,
             int64_t fe_ns);
int64_t mega_grid();
"""
_TOP8_CU = r"""
__device__ __forceinline__ float top8_ex2(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float top8_div(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float top8_logit(float x) { return x; }
__device__ __forceinline__ float top8_logit(uint32_t x) { return __uint_as_float(x); }
__device__ __forceinline__ float4 top8_bias(const float* bias, int v, int lane) {
  return __ldg(reinterpret_cast<const float4*>(bias + v * 128 + lane * 4));
}
__device__ __forceinline__ float4 top8_bias(const float4* bias, int v, int lane) { return bias[v]; }

// Max modes: 0 = integer reduce, 1 = NaN-aware reduce, 2 = float shuffle, 3 = packed key/id.
// Mode 0 (mega) keeps its original statement order (ids and keys per float4) so every path's SASS stays unchanged.
template <int MaxMode, typename Logit, typename Bias>
__device__ __forceinline__ void top8_route(const Logit (&logit)[8], Bias bias, int lane,
                                         float mult, float eps, int& out_id, float& out_w) {
  float score[8], key[8];
  int expert[8];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const float4 b4 = top8_bias(bias, v, lane);
    const float b[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = v * 4 + j;
      if constexpr (MaxMode != 0) expert[s] = v * 128 + lane * 4 + j;
      score[s] = top8_div(1.0f, top8_ex2((0.0f - top8_logit(logit[s]) * mult) * 1.4426950408889634f) + 1.0f);
      if constexpr (MaxMode == 0) expert[s] = v * 128 + lane * 4 + j;
      else key[s] = b[j] + score[s];
    }
    if constexpr (MaxMode == 0) {
      key[v * 4 + 0] = b4.x + score[v * 4 + 0];
      key[v * 4 + 1] = b4.y + score[v * 4 + 1];
      key[v * 4 + 2] = b4.z + score[v * 4 + 2];
      key[v * 4 + 3] = b4.w + score[v * 4 + 3];
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < 8; i += 2) {
      const bool swap = key[i + 1] > key[i];
      const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
      const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
      const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
      key[i] = k0;
      key[i + 1] = k1;
      expert[i] = e0;
      expert[i + 1] = e1;
      score[i] = s0;
      score[i + 1] = s1;
    }
  }
  bool has_nan = false;
  if constexpr (MaxMode == 1) {
#pragma unroll
    for (int s = 0; s < 8; ++s) has_nan |= key[s] != key[s];
    has_nan = __any_sync(0xffffffffu, has_nan);
  }
  // nvcc's post-inline selection PHIs depend on this declaration order.
#ifdef TOP8_MEGA_DECLS
  int id = 0;
  float sum = 0.f, picked = 0.f;
#else
  float sum = 0.f, picked = 0.f;
  int id = 0;
#endif
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int winner, owner;
    if constexpr (MaxMode == 3) {
      const uint32_t kb = __float_as_uint(key[0]);
      const uint32_t ord = (kb & 0x80000000u) ? ~kb : (kb | 0x80000000u);
      unsigned long long best = (static_cast<unsigned long long>(ord) << 32) | static_cast<uint32_t>(255 - expert[0]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, o);
        best = other > best ? other : best;
      }
      winner = 255 - static_cast<int>(best & 0xffu);
      owner = (winner & 127) >> 2;
    } else {
      float best = key[0];
      if (MaxMode == 2 || has_nan) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
      } else {
        const uint32_t ku = __float_as_uint(best);
        const uint32_t mx = __reduce_max_sync(0xffffffffu, (ku & 0x80000000u) ? ~ku : (ku | 0x80000000u));
        best = __uint_as_float((mx & 0x80000000u) ? (mx & 0x7fffffffu) : ~mx);
      }
      const bool head = key[0] == best;
      unsigned owners = 0;
#pragma unroll
      for (int grp = 1; grp >= 0; --grp) {
        const unsigned msk = __ballot_sync(0xffffffffu, head && expert[0] / 128 == grp);
        owners = msk != 0u ? msk : owners;
      }
      owner = __ffs(owners) - 1;
      winner = __shfl_sync(0xffffffffu, expert[0], owner);
    }
    const float selected = __shfl_sync(0xffffffffu, score[0], owner);
    const bool pop = expert[0] == winner;
#pragma unroll
    for (int s = 0; s + 1 < 8; ++s)
      if (s + k <= 6) {
        key[s] = pop ? key[s + 1] : key[s];
        expert[s] = pop ? expert[s + 1] : expert[s];
        score[s] = pop ? score[s + 1] : score[s];
      }
    sum += selected;
    if (lane == k) {
      id = winner;
      picked = selected;
    }
  }
  sum += eps;
  out_id = id;
  out_w = picked * top8_div(1.0f, sum);
}
"""

_MEGA_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
__device__ __forceinline__ float bf16f(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float okc_tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float okc_silu_mul(float g, float u) { const float h = 0.5f * g; return fmaf(h, okc_tanh_approx(h), h) * u; }

namespace {
typedef __nv_bfloat16 bf16;
""" + _L12_DEC + r"""
constexpr int NCW = 16;                 // consumer warps
constexpr int NCT = NCW * 32;           // consumer threads
constexpr int NTH = NCT + 64;           // plus the routing warp (warp 0) and the producer warp (warp 1)
constexpr int STAGES = 5;
constexpr int SB = 36864;               // stage bytes: 32 KB of weights + 4 KB of NVFP4 block scales
constexpr int SBW = 32768;
constexpr int PBW = 24576;              // pooler chunk: 16 rows x 1024 k in the 12-bit form
constexpr int HID = 8192, DE = 4096, TOPK = 8, MAXE = 32;
constexpr int O_UNITS = 128;            // row owners: 64 rows each (h, the stream and outputs)
constexpr int O_CHUNKS = 512;           // o: 16-row x 1024-k chunks, claimed at entry (see producer)
constexpr int O_CLAIM = 4;  // c23: VS oc4 (q577518380, q578123347, stack lanes q578373612)              // chunks one CTA claims: early CTAs take all of o
constexpr int R_UNITS = 128;            // router: two FP32 rows each
constexpr int P_UNITS = 256;            // pooler: 16 rows x 8192 k each (eight 24 KB chunks)
constexpr int X_UNITS = 128;            // per local route: w13 64-row tiles / w2 32-row tiles
constexpr int U_UNITS = 64;             // unpooler slice: 16 rows x 4096 k each (four chunks)
constexpr int PQ_MAX = 6;               // pooler units one CTA may claim
enum { C_B5 = 0, C_OQ, C_PQ, C_EXIT, C_MOM, C_POOL, C_FMOM, C_LOGIT, N_CTR };
constexpr int C_SET = 16;              // second counter set [16, 16 + N_CTR), by epoch parity
constexpr int C_EPOCH = 15;             // call count: never reset; flags this call's LL words

constexpr int LL_O = 0;                           // [8192 / 2] o output, BF16 pairs
constexpr int LL_MOM = LL_O + HID / 2;            // [512][4] attn boundary moments per o chunk
constexpr int LL_H = LL_MOM + O_CHUNKS * 4;       // [8192 / 2] h, BF16 pairs
constexpr int LL_LOGIT = LL_H + HID / 2;          // [256] router logits
constexpr int LL_POOL = LL_LOGIT + 256;           // [4096 / 2] pooler output, BF16 pairs
constexpr int LL_INTER = LL_POOL + DE / 2;        // [8 slots][4096 / 2] w13 output, BF16 pairs
constexpr int LL_FV = LL_INTER + TOPK * DE / 2;   // [1024 / 2] ffn boundary branch values, BF16 pairs
constexpr int LL_FMOM = LL_FV + 512;              // [64][4] ffn boundary moments per unpooler unit
constexpr int LL_WORDS = LL_FMOM + U_UNITS * 4;

constexpr int RED = 128;                          // per-warp partial-sum slots (two halves of 64)
constexpr int OFF_XS = STAGES * SB;               // 16 KB activation vector(s)
constexpr int OFF_RED = OFF_XS + 16384;           // NCW x RED FP32 partial sums
constexpr int OFF_PW = OFF_RED + NCW * RED * 4;   // post-expert norm weight, 4096 BF16
constexpr int OFF_MISC = OFF_PW + DE * 2;
constexpr int OFF_BAR = OFF_MISC + 1024;
constexpr int N_BAR = 2 * STAGES + 2;             // full, empty, route ready, o claims ready
#define MEGA_PARK @PARK@
constexpr int OFF_PARK = OFF_BAR + 8 * N_BAR;
constexpr int PARK_BYTES = (NCT + 64 + 16) * 16;  // gains [512][8 BF16], owner [64][4], unpooler [16][4]
static_assert(OFF_PARK % 16 == 0, "parked words are 16-byte vectors");
constexpr int SMEM = OFF_PARK + (MEGA_PARK ? PARK_BYTES : 0);

constexpr int WS_RES2 = 0;                         // [128] ffn boundary sum (alpha2 * s1)^2 partials
constexpr int WS_S1 = WS_RES2 + O_UNITS;           // [8192] stream after the attn boundary
constexpr int WS_V = WS_S1 + HID;                  // [8][4096] w2 output bf16f(y) as BF16 (first half)
constexpr int WS_SS = WS_V + TOPK * DE;            // [8][128] per-tile sum of squares
constexpr int WS_FLOATS = WS_SS + TOPK * X_UNITS;

struct MP {
  const bf16* attn; const float* stream; const int* lo;
  const uint64_t* qa; const float* v_scale; int fe_ns;  // fe_ns > 0: no attn; qkv_attn_t1's split partials in qa
  const uint8_t* o_frag; const float* router; const float* rbias; const uint8_t* p_l12; const uint2* p_esc;
  const uint8_t* w13q; const uint8_t* w13s; const float* gs13;
  const uint8_t* w2q; const uint8_t* w2s; const float* gs2;
  const uint8_t* u_frag;
  const float* a_alpha; const float* a_beta; const bf16* a_pre;
  const bf16* pe_w; const bf16* post_w;
  const float* f_alpha; const float* f_beta; const bf16* f_post; const bf16* f_pre;
  bf16* out_next; float* out_stream; int* out_ids;
  float* ws; int* ctr; uint64_t* ll;
  int G; int cw_a; int cw_f; int inflight; int hold_inflight; int pool_inflight;
  int p_cap; uint32_t p_base4;
};

struct Misc {
  int n;
  int o_base, o_n;
  int pq[PQ_MAX + 1];  // pooler units the producer claimed, in order; -1 ends, -2 not yet known
  int el[TOPK];
  float tw[TOPK];
  float g13[TOPK], g2[TOPK];
  float sc[TOPK];
  float part[4][4];
  float tot[8];
  int hold;  // consumers wait on another CTA's data (see the producer's in-flight cap)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_arrive_after(uint32_t a, float dep) {
  asm volatile(
      "{\n"
      ".reg .f32 z;\n"
      ".reg .s32 zi;\n"
      ".reg .u32 ad;\n"
      "mul.rn.f32 z, %1, 0f00000000;\n"
      "cvt.rzi.s32.f32 zi, z;\n"
      "add.u32 ad, %0, zi;\n"
      "mbarrier.arrive.shared::cta.b64 _, [ad];\n"
      "}\n" :: "r"(a), "f"(dep) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "MEGA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MEGA_WAIT_%=;\n"
      "}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n" : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory"); }
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ void ll_store(uint64_t* p, uint32_t data, uint32_t epoch) {
  const uint64_t v = (static_cast<uint64_t>(epoch) << 32) | data;
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
template <int N>
__device__ __forceinline__ bool ll_try(const uint64_t* p, uint32_t epoch, uint32_t (&d)[2 * N]) {
  uint64_t v[2 * N];
#pragma unroll
  for (int j = 0; j < N; ++j)
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(v[2 * j]), "=l"(v[2 * j + 1]) : "l"(p + 2 * j)
                 : "memory");
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 2 * N; ++i) {
    ok &= static_cast<uint32_t>(v[i] >> 32) == epoch;
    d[i] = static_cast<uint32_t>(v[i]);
  }
  return ok;
}
template <int N>
__device__ __forceinline__ void ll_wait(const uint64_t* p, uint32_t epoch, uint32_t (&d)[2 * N]) {
  while (!ll_try<N>(p, epoch, d)) {
  }
}
template <int N, int S>
__device__ __forceinline__ bool ll_try_s(const uint64_t* p, uint32_t epoch, uint32_t (&d)[2 * N]) {
  uint64_t v[2 * N];
#pragma unroll
  for (int j = 0; j < N; ++j)
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(v[2 * j]), "=l"(v[2 * j + 1])
                 : "l"(p + S * j) : "memory");
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 2 * N; ++i) {
    ok &= static_cast<uint32_t>(v[i] >> 32) == epoch;
    d[i] = static_cast<uint32_t>(v[i]);
  }
  return ok;
}
__device__ __forceinline__ const uint64_t* ll_wl_ptr(const uint64_t* base, int tid) {
  return base + 4 * (tid & ~16) + 2 * ((tid >> 4) & 1);
}
__device__ __forceinline__ void ll_wl_restore(const uint32_t (&d)[4], int tid, uint32_t (&x)[4]) {
  const bool hl = tid & 16;
  const uint32_t r0 = __shfl_xor_sync(0xffffffffu, hl ? d[0] : d[2], 16);
  const uint32_t r1 = __shfl_xor_sync(0xffffffffu, hl ? d[1] : d[3], 16);
  x[0] = hl ? r0 : d[0];
  x[1] = hl ? r1 : d[1];
  x[2] = hl ? d[2] : r0;
  x[3] = hl ? d[3] : r1;
}
__device__ __forceinline__ uint32_t bf16_bits(float x) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x)));
}
#define MEGA_PREDEC13 @PREDEC13@
#define MEGA_PREDEC2 @PREDEC2@

__device__ __forceinline__ void grid_arrive(int* ctr, int tid) {
  bar_cons();
  if (tid == 0) {
    __threadfence();
    atomicAdd(ctr, 1);
  }
}
__device__ __forceinline__ void grid_sync(int* ctr, int target, int tid) {
  grid_arrive(ctr, tid);
  if (tid == 0) {
    while (ld_acquire(ctr) < target) {
    }
  }
  bar_cons();
}
__device__ __forceinline__ void ll_count(int* ctr, int n, int tid) {
  bar_cons();
  if (tid == 0) atomicAdd(ctr, n);
}
__device__ __forceinline__ void ll_gate(const int* ctr, int target, int tid) {
  if (tid == 0) {
    while (ld_acquire(ctr) < target) {
    }
  }
  bar_cons();
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tile_scales(uint32_t sw, bool odd, uint32_t& slo, uint32_t& shi) {
  const uint32_t C119 = 0x7B007B00u;
  const uint32_t v = odd ? __funnelshift_r(sw, sw, 8) : sw;
  const uint32_t bits = (v & 0x07F007F0u) | ((v << 4) & 0x80008000u);
  const uint32_t S = bmul2(bmul2(bits, C119), C119);
  slo = __byte_perm(S, 0u, 0x1010);
  shi = __byte_perm(S, 0u, 0x3232);
}

__device__ __forceinline__ void pos_scales(uint32_t sw, bool odd, uint32_t& slo, uint32_t& shi) {
  uint32_t bias, s;
  asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
  const uint32_t v = odd ? __funnelshift_r(sw, sw, 8) : sw;
  asm("lop3.b32 %0, %1, 0x07F007F0, %2, 0xEA;" : "=r"(s) : "r"(v), "r"(bias));
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }"
      : "=r"(slo), "=r"(shi) : "r"(s));
}
template <bool POS>
__device__ __forceinline__ constexpr float pos_unscale() { return POS ? 16384.0f : 1.0f; }  // 2^22 / 2^8

@DECODE_STEP@

template <int NT>
struct Frag {
  uint4 w[NT];
  uint2 s;
  uint4 x[2];
};

template <int NT, bool POS>
__device__ __forceinline__ void compute_frag(const Frag<NT>& f, float (&acc)[NT][4]) {
  uint32_t slo[NT], shi[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if constexpr (POS)
      pos_scales((t < 2) ? f.s.x : f.s.y, t & 1, slo[t], shi[t]);
    else
      tile_scales((t < 2) ? f.s.x : f.s.y, t & 1, slo[t], shi[t]);
  }
  const uint32_t xs[8] = {f.x[0].x, f.x[0].y, f.x[0].z, f.x[0].w, f.x[1].x, f.x[1].y, f.x[1].z, f.x[1].w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      uint32_t a[4];
      decode_step_hot(f.w[t], j, slo[t], shi[t], a);  // t44f: HOT_LAYOUT copies (w13qh / w2qh)
      mma16816(acc[t], a[0], a[1], a[2], a[3], xs[2 * j], xs[2 * j + 1]);
    }
  }
}

__device__ __forceinline__ void ahead_step(uint4 q, int j, uint32_t slo, uint32_t shi, uint32_t (&a)[4]) {
  decode_step_hot(q, j, slo, shi, a);
}

__device__ __forceinline__ void bf16_chunk(const uint8_t* st, const bf16* x, int kbase, int w, int lane,
                                           float (&acc)[2][4]) {
  const int g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int kt = 4 * w + kk;
    const uint4 a = *reinterpret_cast<const uint4*>(st + (kt * 32 + lane) * 16);
    uint32_t b0 = 0u, b1 = 0u;
    if (g == 0) {
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + kbase + 16 * kt + 2 * c);
      b0 = xp[0];
      b1 = xp[4];
    }
    mma16816(acc[kk & 1], a.x, a.y, a.z, a.w, b0, b1);
  }
}

__device__ __forceinline__ void l12_chunk(const uint8_t* st, const bf16* x, int kbase, int w, int lane,
                                          uint32_t base4, float (&acc)[2][4]) {
  const int g = lane >> 2, c = lane & 3;
  const uint4* sp = reinterpret_cast<const uint4*>(st) + 96 * w + lane;
  const uint4 l01 = sp[0], l23 = sp[32], nv = sp[64];
  const uint32_t lb[8] = {l01.x, l01.y, l01.z, l01.w, l23.x, l23.y, l23.z, l23.w};
  const uint32_t nw[4] = {nv.x, nv.y, nv.z, nv.w};
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int kt = 4 * w + kk;
    uint32_t a[4];
    dec8(lb[2 * kk], lb[2 * kk + 1], nw[kk], base4, a);
    uint32_t b0 = 0u, b1 = 0u;
    if (g == 0) {
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + kbase + 16 * kt + 2 * c);
      b0 = xp[0];
      b1 = xp[4];
    }
    mma16816(acc[kk & 1], a[0], a[1], a[2], a[3], b0, b1);
  }
}

__device__ __forceinline__ void l12_escapes(const uint2* ep, int cap, uint2 ent, const bf16* x, int w, int lane,
                                            float (&acc)[2][4]) {
  const uint2 none = make_uint2(0xffffu, 0u);
  for (int e = 0; e < cap; e += 32) {
    if (e) ent = e + lane < cap ? __ldg(ep + e + lane) : none;
    const int ek = static_cast<int>(ent.x & 0xffffu);
    unsigned mine = __ballot_sync(0xffffffffu, ek < HID && ((ek >> 6) & (NCW - 1)) == w);
    while (mine) {
      const int src = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
      const int er = static_cast<int>(ex >> 16);
      if (lane == 4 * (er & 7)) {
        const float xv = __bfloat162float(x[ex & 0xffffu]);
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        if (er & 8)
          acc[0][2] = fmaf(xv, wv, fmaf(-xv, vv, acc[0][2]));
        else
          acc[0][0] = fmaf(xv, wv, fmaf(-xv, vv, acc[0][0]));
      }
    }
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

#define TOP8_MEGA_DECLS
""" + _TOP8_CU + r"""
#undef TOP8_MEGA_DECLS
struct RouteIn {
  float4 b[2];
  int lo;
  float g13, g2;
};

__device__ void route_token(const MP& p, Misc* misc, int lane, uint32_t route_bar, const RouteIn& in,
                            const uint32_t (&lg)[8], bool publish) {
  int out_id;
  float weight;
  top8_route<0>(lg, in.b, lane, 0.1767766952966369f, 1e-15f, out_id, weight);
  const int e = (out_id - in.lo) & 255;
  const bool local = lane < TOPK && e < MAXE;
  const unsigned lm = __ballot_sync(0xffffffffu, local);
  const float g13 = __shfl_sync(0xffffffffu, in.g13, e & 31), g2 = __shfl_sync(0xffffffffu, in.g2, e & 31);
  if (local && publish) {
    const int slot = __popc(lm & ((1u << lane) - 1u));
    misc->el[slot] = e;
    misc->tw[slot] = weight;
    misc->g13[slot] = g13 * 256.0f;
    misc->g2[slot] = g2 * 256.0f;
  }
  if (lane == 0 && publish) misc->n = __popc(lm);
  if (blockIdx.x == 0 && lane < TOPK && publish) p.out_ids[lane] = out_id;
  __syncwarp();
  if (lane == 0 && publish) {
    mbar_arrive(route_bar);
  }
}

// router_warp runs route_token twice. Pass 0 starts at once on zero logits with publish = false: no store, no
// counter write and no mbarrier arrival, so it changes no output. It runs while the router logits are still being
// reduced, so pass 1 routes the real logits with route_token's code already in the instruction cache; opaque(pass)
// keeps the compiler from deleting or specializing pass 0. Removing pass 0 measured +3.55 us d1s / +3.52 us d1f
// (2026-11-04). It is work inside the timed call that shortens the call.
__device__ __forceinline__ int opaque(int v) {
  asm volatile("mov.b32 %0, %0;" : "+r"(v));
  return v;
}

__device__ void router_warp(const MP& p, uint8_t* smem, Misc* misc, int lane) {
  const uint32_t route = smem_u32(smem) + OFF_BAR + 16 * STAGES;
  RouteIn rin;
  rin.b[0] = __ldg(reinterpret_cast<const float4*>(p.rbias) + lane);
  rin.b[1] = __ldg(reinterpret_cast<const float4*>(p.rbias) + 32 + lane);
  rin.lo = __ldg(p.lo);
  rin.g13 = __ldg(p.gs13 + lane);
  rin.g2 = __ldg(p.gs2 + lane);
  const uint32_t epoch = static_cast<uint32_t>(__ldcg(p.ctr + C_EPOCH)) + 1u;
  const int cb = (epoch & 1u) ? C_SET : 0;  // this call's counter set
  if (blockIdx.x == 0 && lane < N_CTR) p.ctr[(cb ^ C_SET) + lane] = 0;
  uint32_t lg[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool real = opaque(pass) != 0;
    if (real) {
      if (lane == 0)
        while (ld_acquire(p.ctr + cb + C_LOGIT) < R_UNITS) __nanosleep(256);
      __syncwarp();
      uint32_t lo4[4], hi4[4];
      while (!__all_sync(0xffffffffu, ll_try<2>(p.ll + LL_LOGIT + 4 * lane, epoch, lo4) &
                                         ll_try<2>(p.ll + LL_LOGIT + 128 + 4 * lane, epoch, hi4))) {
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lg[i] = lo4[i];
        lg[4 + i] = hi4[i];
      }
    }
    route_token(p, misc, lane, route, rin, lg, real);
  }
}

__device__ void producer(const MP& p, uint8_t* smem, Misc* misc, int lane) {
  const int cta = blockIdx.x, G = p.G;
  const uint32_t ring = smem_u32(smem);
  const uint32_t full = ring + OFF_BAR, empty = full + 8 * STAGES, route = empty + 8 * STAGES;
  const uint32_t claim = route + 8;
  const int cb = (static_cast<uint32_t>(__ldcg(p.ctr + C_EPOCH)) & 1u) ? 0 : C_SET;  // set of epoch C_EPOCH + 1
  int base = 0, pu = 0;
  if (lane == 0) {
    base = atomicAdd(p.ctr + cb + C_OQ, O_CLAIM);
    pu = atomicAdd(p.ctr + cb + C_PQ, 1);
    misc->o_base = base;
    misc->o_n = max(0, min(O_CLAIM, O_CHUNKS - base));
    mbar_arrive(claim);
  }
  base = __shfl_sync(0xffffffffu, base, 0);
  const int no = max(0, min(O_CLAIM, O_CHUNKS - base));
  const volatile int* hold = &misc->hold;
  int k = 0;
  auto issue = [&](const uint8_t* w, const uint8_t* sc, uint32_t bytes, int infl) {
    const int s = k % STAGES;
    const uint32_t ea = empty + 8 * s, epar = ((k / STAGES) & 1) ^ 1;
    for (;;) {
      int ok = 0;
      if (lane == 0) {
        const int kf = k - (*hold ? p.hold_inflight : infl);
        ok = (k < STAGES || mbar_test(ea, epar)) &&
             (kf < 0 || mbar_test(full + 8 * (kf % STAGES), (kf / STAGES) & 1));
      }
      if (__shfl_sync(0xffffffffu, ok, 0)) break;
    }
    if (lane == 0) {
      mbar_expect_tx(full + 8 * s, sc ? bytes + (SB - SBW) : bytes);
      bulk_g2s(ring + s * SB, w, bytes, full + 8 * s);
      if (sc) bulk_g2s(ring + s * SB + SBW, sc, SB - SBW, full + 8 * s);
    }
    ++k;
  };
  for (int i = 0; i < no; ++i) issue(p.o_frag + (size_t)(base + i) * SBW, nullptr, SBW, p.inflight);
  if (cta < R_UNITS)
    for (int r = 0; r < 2; ++r)
      issue(reinterpret_cast<const uint8_t*>(p.router + (size_t)(2 * cta + r) * HID), nullptr, SBW, p.inflight);
  volatile int* pq = misc->pq;
  pu = __shfl_sync(0xffffffffu, pu, 0);
  for (int i = 0;; ++i) {
    if (pu >= P_UNITS || i == PQ_MAX) {
      if (lane == 0) pq[i] = -1;
      break;
    }
    if (lane == 0) pq[i] = pu;
    int next = P_UNITS;
    for (int s = 0; s < 8; ++s) {
      if (s == 6 && lane == 0 && i + 1 < PQ_MAX) next = atomicAdd(p.ctr + cb + C_PQ, 1);
      issue(p.p_l12 + ((size_t)s * P_UNITS + pu) * PBW, nullptr, PBW, p.pool_inflight);
    }
    pu = __shfl_sync(0xffffffffu, next, 0);
  }
  mbar_wait(route, 0);  // the routing warp's result, before the expert chunks
  const int n = misc->n;
  auto w13 = [&](int j) {
    const size_t t = ((size_t)misc->el[j >> 7] * X_UNITS + (j & 127)) * 64;
    for (int s = 0; s < 4; ++s)
      issue(p.w13q + (t + 16 * s) * 2048, p.w13s + (t + 16 * s) * 256, SBW, p.inflight);
  };
  auto w2 = [&](int j) {
    const size_t t = ((size_t)misc->el[j >> 7] * X_UNITS + (j & 127)) * 64;
    for (int s = 0; s < 2; ++s)
      issue(p.w2q + (t + 32 * s) * 1024, p.w2s + (t + 32 * s) * 128, SBW, p.inflight);
  };
#pragma unroll 1
  for (int j = cta;; j += G) {
    const bool h13 = j < X_UNITS * n, h2 = j >= cta + G && j - G < X_UNITS * n;
    if (!h13 && !h2) break;
    if (h13) w13(j);
    if (h2) w2(j - G);
    if (!h13) break;
  }
  for (int j = cta; j < U_UNITS; j += G)
    for (int s = 0; s < 4; ++s) issue(p.u_frag + ((size_t)j * 4 + s) * SBW, nullptr, SBW, p.inflight);
}

constexpr int FE_GATE = (16 + 2 * 2) * 32;  // qkv_attn_t1's LL words: head h's output gate at FE_GATE + 32 h
constexpr int FE_PART = 2304 / 2;           // = QA_LL_WORDS; the split partials [16 heads][fe_ns][FE_ROW] FP32 follow
constexpr int FE_ROW = 68, FE_MAXS = 16;    // the attention module's RECV_ROW and CLMAX
constexpr int FE_WORDS = FE_PART + 16 * FE_MAXS * FE_ROW / 2;
static_assert(NCW == 16, "fe_merge: one consumer warp per attention head");
__device__ __forceinline__ float fe_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fe_sigmoid(float g) {
  if (g < -2.f) return __fdividef(1.f, 1.f + __expf(-g));
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return 0.5f + 0.5f * t;
}
// t-1051 front-epilogue: warp h merges head h's fe_ns split partials, then norms and gates the row, with the
// attention module's recv_merge<8> + finish32 operations in their order (its bf16f is the identity), into xs.
// Lane s holds split s's (m, l) and its weight; the per-split sums take them by shuffle in split order.
__device__ __forceinline__ void fe_merge(const MP& p, bf16* xs, int h, int lane) {
  const int ns = p.fe_ns;
  const float2* e = reinterpret_cast<const float2*>(p.qa + FE_PART) + h * ns * (FE_ROW / 2);
  const uint32_t gw = __ldcg(reinterpret_cast<const unsigned int*>(p.qa + FE_GATE + 32 * h + lane));  // low half
  const float2 ml = lane < ns ? __ldcg(e + lane * (FE_ROW / 2) + 32) : make_float2(-INFINITY, 0.f);
  float2 ov[FE_MAXS];
#pragma unroll
  for (int s = 0; s < FE_MAXS; ++s) ov[s] = s < ns ? __ldcg(e + s * (FE_ROW / 2) + lane) : make_float2(0.f, 0.f);
  float M = ml.x;  // the splits' max: exact, so the butterfly gives recv_merge's sequential M
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float wl = (ml.x == -INFINITY) ? 0.f : fe_ex2(ml.x - M);
  float la[4] = {0.f, 0.f, 0.f, 0.f}, xa0[4] = {0.f, 0.f, 0.f, 0.f}, xa1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < FE_MAXS; ++s) {
    const float w = __shfl_sync(0xffffffffu, wl, s), l = __shfl_sync(0xffffffffu, ml.y, s);
    la[s & 3] += w * l;
    xa0[s & 3] += w * ov[s].x;
    xa1[s & 3] += w * ov[s].y;
  }
  const float inv = __fdividef(__ldg(p.v_scale), (la[0] + la[1]) + (la[2] + la[3]));
  const float x0 = ((xa0[0] + xa0[1]) + (xa0[2] + xa0[3])) * inv;
  const float x1 = ((xa1[0] + xa1[1]) + (xa1[2] + xa1[3])) * inv;
  float ss = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&gw);
  const float sx = fe_sigmoid(__low2float(g2)), sy = fe_sigmoid(__high2float(g2));
  __nv_bfloat162 r2;
  r2.x = __float2bfloat16(x0 * rr * sx);
  r2.y = __float2bfloat16(x1 * rr * sy);
  reinterpret_cast<__nv_bfloat162*>(xs + 64 * h)[lane] = r2;
}

template <bool POS>
__device__ void consumer(const MP& p, uint8_t* smem, Misc* misc, int tid) {
  const int cta = blockIdx.x, G = p.G;
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t ring = smem_u32(smem);
  const uint32_t full = ring + OFF_BAR, empty = full + 8 * STAGES, route = empty + 8 * STAGES;
  const uint32_t claim = route + 8;
  bf16* xs = reinterpret_cast<bf16*>(smem + OFF_XS);
  float* red = reinterpret_cast<float*>(smem + OFF_RED);
  const bf16* spw = reinterpret_cast<const bf16*>(smem + OFF_PW);
  float* ws = p.ws;
  const uint32_t epoch = static_cast<uint32_t>(__ldcg(p.ctr + C_EPOCH)) + 1u;
#define cb static_cast<int>((epoch << 4) & 16u)  // this call's counter set, from the live epoch (no extra register)
  int k = 0;
  auto acquire = [&]() -> const uint8_t* {
    const int s = k % STAGES;
    mbar_wait(full + 8 * s, (k / STAGES) & 1);
    return smem + s * SB;
  };
  auto release = [&](float dep) {
    __syncwarp();
    if (lane == 0) mbar_arrive_after(empty + 8 * (k % STAGES), dep);
    ++k;
  };

  const bool owner = cta < O_UNITS;
  const int row = 64 * cta + (tid & 63);
  float sv = 0.f, aal = 0.f, abe = 0.f, apre = 0.f, fal = 0.f, fbe = 0.f, fpre = 0.f;
  if (owner && tid < 64) {
    sv = p.stream[row];
    aal = p.a_alpha[p.cw_a ? row : 0];
    abe = p.a_beta[p.cw_a ? row : 0];
    apre = __bfloat162float(p.a_pre[row]);
    fal = p.f_alpha[p.cw_f ? row : 0];
    fbe = p.f_beta[p.cw_f ? row : 0];
    fpre = __bfloat162float(p.f_pre[row]);
  }
  const int urow = 16 * cta + (tid & 15);
  float upost = 0.f, ual = 0.f, ube = 0.f, us1 = 0.f;
  if (cta < U_UNITS && tid < 16) {
    upost = __bfloat162float(p.f_post[urow]);
    ual = p.f_alpha[p.cw_f ? urow : 0];
    ube = p.f_beta[p.cw_f ? urow : 0];
  }
#if MEGA_PARK
  float4* park_own = reinterpret_cast<float4*>(smem + OFF_PARK + NCT * 16);  // [64]: fal, fbe, fpre, s1
  float4* park_unp = park_own + 64;                                            // [16]: upost, ual, ube
  if (cta < U_UNITS && tid < 16) park_unp[tid] = make_float4(upost, ual, ube, 0.f);
  {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p.pe_w) + tid);
    const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t gb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)  // the same BF16 values as round_bf16(1 + w) below
      gb[i] = bf16_bits(1.0f + bf16_lo(wv[i])) | (bf16_bits(1.0f + bf16_hi(wv[i])) << 16);
    reinterpret_cast<uint4*>(smem + OFF_PARK)[tid] = make_uint4(gb[0], gb[1], gb[2], gb[3]);
    reinterpret_cast<uint4*>(smem + OFF_PW)[tid] = __ldg(reinterpret_cast<const uint4*>(p.post_w) + tid);
  }
#else
  float gain[8];
  {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p.pe_w) + tid);
    const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      gain[2 * i] = round_bf16(1.0f + bf16_lo(wv[i]));
      gain[2 * i + 1] = round_bf16(1.0f + bf16_hi(wv[i]));
    }
    reinterpret_cast<uint4*>(smem + OFF_PW)[tid] = __ldg(reinterpret_cast<const uint4*>(p.post_w) + tid);
  }
#endif
  mbar_wait(claim, 0);
  const int obase = misc->o_base, on = misc->o_n;
  const int orow = 16 * obase + tid;
  float osv = 0.f, oal = 0.f, obe = 0.f;
  if (tid < 16 * on) {
    osv = p.stream[orow];
    oal = p.a_alpha[p.cw_a ? orow : 0];
    obe = p.a_beta[p.cw_a ? orow : 0];
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.fe_ns)
    fe_merge(p, xs, w, lane);
  else if (tid < 128)
    reinterpret_cast<uint4*>(xs)[tid] = __ldcg(reinterpret_cast<const uint4*>(p.attn) + tid);
  bar_cons();

#pragma unroll 1
  for (int t = 0; t < on; ++t) {
    const uint8_t* st = acquire();
    float acc[2][4] = {};
    bf16_chunk(st, xs, 0, w, lane, acc);
    release(acc[0][0] + acc[1][0]);
    if (c == 0) {
      red[w * RED + 16 * t + g] = acc[0][0] + acc[1][0];
      red[w * RED + 16 * t + g + 8] = acc[0][2] + acc[1][2];
    }
  }
  bar_cons();
  if (tid < 16 * on) {
    float o = 0.f;
#pragma unroll
    for (int q = 0; q < NCW; ++q) o += red[q * RED + tid];
    const float ov = round_bf16(o);  // the o projection's BF16 output
    const unsigned half = 0xffffu << (lane & 16);
    const uint32_t odd = __shfl_xor_sync(half, bf16_bits(ov), 1);
    if (!(tid & 1)) ll_store(p.ll + LL_O + orow / 2, bf16_bits(ov) | (odd << 16), epoch);
    const float res = oal * osv, scl = obe * ov;
    float m[4] = {ov * ov, res * res, res * scl, scl * scl};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int o2 = 8; o2 > 0; o2 >>= 1) m[i] += __shfl_xor_sync(half, m[i], o2);
    if ((tid & 15) == 0)
#pragma unroll
      for (int i = 0; i < 4; ++i) ll_store(p.ll + LL_MOM + 4 * (obase + (tid >> 4)) + i, __float_as_uint(m[i]), epoch);
  }
  if (on > 0) ll_count(p.ctr + cb + C_MOM, on, tid);
  if (tid == 0) {
    *reinterpret_cast<volatile int*>(&misc->hold) = 1;  // until h is in
  }

  float s1v = 0.f;
  if (owner) {
    uint32_t ow[2] = {0u, 0u};
    bool o_ok = false;
    {  // thread t takes o chunk t's moments; the sums run in a fixed order in every CTA
      ll_gate(p.ctr + cb + C_MOM, O_CHUNKS, tid);
      uint32_t mw[4], md[4];
      const uint64_t* mp = ll_wl_ptr(p.ll + LL_MOM, tid);
      const bool m_ok = ll_try_s<2, 64>(mp, epoch, md);
      if (tid < 64) o_ok = ll_try<1>(p.ll + LL_O + 32 * cta + 2 * (tid >> 2), epoch, ow);
      if (!__all_sync(0xffffffffu, m_ok))  // every word of the warp's block carries this epoch
        while (!__all_sync(0xffffffffu, ll_try_s<2, 64>(mp, epoch, md))) {
        }
      ll_wl_restore(md, tid, mw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float t = warp_sum(__uint_as_float(mw[i]));
        if (lane == 0) red[w * RED + 100 + i] = t;  // above the o partials still being read
      }
    }
    bar_cons();
    if (tid < 4) {
      float t = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; ++q) t += red[q * RED + 100 + tid];
      misc->tot[tid] = t;
    }
    bar_cons();
    if (tid < 64) {
      if (!o_ok) ll_wait<1>(p.ll + LL_O + 32 * cta + 2 * (tid >> 2), epoch, ow);
      const uint32_t word = ow[(tid >> 1) & 1];
      const float ov = (tid & 1) ? bf16_hi(word) : bf16_lo(word);
      const float post_rstd = rsqrtf(misc->tot[0] * (1.0f / HID) + 1e-8f);
      const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, misc->tot[3], 2.0f * misc->tot[2]), misc->tot[1]);
      const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / HID) + 1e-5f);
      const float normed = round_bf16(ov * post_rstd);
      s1v = fmaf(abe, normed, aal * sv);
      const uint32_t hb = bf16_bits((s1v * pre_rstd) * apre);
      const uint32_t hodd = __shfl_xor_sync(0xffffffffu, hb, 1);
      if (!(tid & 1)) ll_store(p.ll + LL_H + row / 2, hb | (hodd << 16), epoch);
      ws[WS_S1 + row] = s1v;
      const float r2 = fal * s1v;
#if MEGA_PARK
      park_own[tid] = make_float4(fal, fbe, fpre, s1v);
#endif
      const float q = warp_sum(r2 * r2);
      if (lane == 0) misc->part[2 + w][0] = q;
    }
    bar_cons();
    if (tid == 0) ws[WS_RES2 + cta] = misc->part[2][0] + misc->part[3][0];
  }

  {  // every thread polls (a counted gate here gained nothing: the owners publish h together)
    uint32_t hw[8];
    {  // t-1004 dense + thin: thread t holds words 2t + 1024 j (h[4t + 2048 j .. +3]), so a warp load reads
      const uint64_t* hp = p.ll + LL_H + 2 * tid;
      {
        uint32_t d2[2];
        while (!ll_try_s<1, 1024>(hp + 3072, epoch, d2)) {
        }
      }
      if (!ll_try_s<4, 1024>(hp, epoch, hw))
        while (!ll_try_s<4, 1024>(hp, epoch, hw)) {
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint2*>(xs)[tid + 512 * j] = make_uint2(hw[2 * j], hw[2 * j + 1]);
  }
  bar_cons();
  if (tid == 0) {
    *reinterpret_cast<volatile int*>(&misc->hold) = 0;
  }
  if (cta < R_UNITS) {
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const float4* wr = reinterpret_cast<const float4*>(acquire());
      float a = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = tid + NCT * u;
        const float4 wv = wr[idx];
        const uint2 xv = reinterpret_cast<const uint2*>(xs)[idx];
        a = fmaf(wv.x, bf16_lo(xv.x), a);
        a = fmaf(wv.y, bf16_hi(xv.x), a);
        a = fmaf(wv.z, bf16_lo(xv.y), a);
        a = fmaf(wv.w, bf16_hi(xv.y), a);
      }
      a = warp_sum(a);
      release(a);
      if (lane == 0) red[w * RED + 104 + r] = a;  // clear of the pooler partials [0, 96)
    }
    bar_cons();
    if (tid < 2) {
      float l = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; ++q) l += red[q * RED + 104 + tid];
      ll_store(p.ll + LL_LOGIT + 2 * cta + tid, __float_as_uint(l), epoch);
    }
    if (w == 0) {  // the routing warp waits for every router CTA's count
      __syncwarp();
      if (lane == 0) atomicAdd(p.ctr + cb + C_LOGIT, 1);
    }
  }
  const volatile int* pq = misc->pq;
  int npu = 0;
#pragma unroll 1
  for (;; ++npu) {
    int u;
    while ((u = pq[npu]) == -2) {
    }
    if (u < 0) break;
    const uint2* ep = p.p_esc + (size_t)u * p.p_cap;
    const uint2 ent = lane < p.p_cap ? __ldg(ep + lane) : make_uint2(0xffffu, 0u);
    float acc[2][4] = {};
#pragma unroll 1
    for (int s = 0; s < 8; ++s) {
      const uint8_t* st = acquire();
      l12_chunk(st, xs, 1024 * s, w, lane, p.p_base4, acc);
      release(acc[0][0] + acc[1][0]);
    }
    l12_escapes(ep, p.p_cap, ent, xs, w, lane, acc);
    if (c == 0) {
      red[w * RED + 16 * npu + g] = acc[0][0] + acc[1][0];
      red[w * RED + 16 * npu + g + 8] = acc[0][2] + acc[1][2];
    }
  }
  bar_cons();
  if (tid < 16 * npu) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NCW; ++q) v += red[q * RED + tid];
    const uint32_t odd = __shfl_xor_sync(0xffffu << (lane & 16), bf16_bits(v), 1);
    if (!(tid & 1)) ll_store(p.ll + LL_POOL + 8 * pq[tid >> 4] + (tid & 15) / 2, bf16_bits(v) | (odd << 16), epoch);
  }
  if (npu > 0) ll_count(p.ctr + cb + C_POOL, npu, tid);
  if (tid == 0) {
    *reinterpret_cast<volatile int*>(&misc->hold) = 1;  // until the pooler output is in
  }

  auto pre_norm = [&]() {
    ll_gate(p.ctr + cb + C_POOL, P_UNITS, tid);
    uint32_t xv[4], xd[4];
    {  // every word of the warp's block carries this epoch, then each lane takes its own four
      const uint64_t* xp = ll_wl_ptr(p.ll + LL_POOL, tid);
      while (!__all_sync(0xffffffffu, ll_try_s<2, 64>(xp, epoch, xd))) {
      }
      ll_wl_restore(xd, tid, xv);
    }
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = bf16_lo(xv[i]);
      v[2 * i + 1] = bf16_hi(xv[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) red[w * RED + 120] = ss;  // above the pooler partials still being read
    bar_cons();
    if (tid == 0) *reinterpret_cast<volatile int*>(&misc->hold) = 0;
    float total = red[120];
#pragma unroll
    for (int q = 1; q < NCW; ++q) total += red[q * RED + 120];
    const float inv = rsqrtf(total / DE + 1e-5f);
#if MEGA_PARK
    float gain[8];
    {
      const uint4 gp = reinterpret_cast<const uint4*>(smem + OFF_PARK)[tid];
      const uint32_t gw[4] = {gp.x, gp.y, gp.z, gp.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gain[2 * i] = bf16_lo(gw[i]);
        gain[2 * i + 1] = bf16_hi(gw[i]);
      }
    }
#endif
    uint4 packed;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      pb[i] = __floats2bfloat162_rn((v[2 * i] * inv) * gain[2 * i], (v[2 * i + 1] * inv) * gain[2 * i + 1]);
    reinterpret_cast<uint4*>(xs)[tid] = packed;
  };
#if MEGA_PREDEC13
  mbar_wait(route, 0);
  const int n = misc->n;
  bool first13 = cta < X_UNITS * n;
  if (first13) {
    constexpr int P = MEGA_PREDEC13;
    const uint8_t* st = acquire();
    uint4 fw[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) fw[t] = *reinterpret_cast<const uint4*>(st + w * 2048 + t * 512 + lane * 16);
    const uint2 fs = *reinterpret_cast<const uint2*>(st + SBW + w * 256 + lane * 8);
    uint32_t slo[4], shi[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if constexpr (POS)
        pos_scales((t < 2) ? fs.x : fs.y, t & 1, slo[t], shi[t]);
      else
        tile_scales((t < 2) ? fs.x : fs.y, t & 1, slo[t], shi[t]);
    }
    uint32_t pa[4][P][4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int t = 0; t < P; ++t) ahead_step(fw[t], jj, slo[t], shi[t], pa[jj][t]);
    uint32_t dep = slo[0] ^ shi[3];  // fed by both scale words
#pragma unroll
    for (int t = 0; t < 4; ++t) dep ^= (t < P) ? pa[3][t][3] : fw[t].x;  // and by every code load
    release(__uint_as_float(__reduce_xor_sync(0xffffffffu, dep)));
    pre_norm();
    bar_cons();  // x_e in xs; every thread is past the norm's reads of red
    uint4 x[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (g == 0) {
      const uint4* xp = reinterpret_cast<const uint4*>(xs + w * 64 + c * 16);  // k group 16 * 0 + w
      x[0] = xp[0];
      x[1] = xp[1];
    }
    const uint32_t xw[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
    float acc[4][4] = {};
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < P) {
          mma16816(acc[t], pa[jj][t][0], pa[jj][t][1], pa[jj][t][2], pa[jj][t][3], xw[2 * jj], xw[2 * jj + 1]);
        } else {
          uint32_t a[4];
          decode_step_hot(fw[t], jj, slo[t], shi[t], a);
          mma16816(acc[t], a[0], a[1], a[2], a[3], xw[2 * jj], xw[2 * jj + 1]);
        }
      }
    if (c == 0)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        red[w * RED + 64 + 16 * t + g] = acc[t][0];
        red[w * RED + 64 + 16 * t + g + 8] = acc[t][2];
      }
  } else {
    pre_norm();
    bar_cons();
  }
#else
  pre_norm();
  mbar_wait(route, 0);
  bar_cons();
  const int n = misc->n;
#endif
  int half = 0;
  int ep13 = 0;  // bcons13: w13 epilogue handoff barrier parity
  auto w13_unit = [&](int j) {
    const int slot = j >> 7, rt = j & 127;
    float acc[4][4] = {};
    int s0 = 0;
#if MEGA_PREDEC13
    if (first13) {  // its first chunk ran after the norm (above): restore column 0, continue at chunk 1
      first13 = false;
      s0 = 1;
      if (c == 0)
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          acc[t][0] = red[w * RED + 64 + 16 * t + g];
          acc[t][2] = red[w * RED + 64 + 16 * t + g + 8];
        }
    }
#endif
#pragma unroll 1
    for (int s = s0; s < 4; ++s) {
      const uint8_t* st = acquire();
      const int kg = 16 * s + w;
      Frag<4> f;
#pragma unroll
      for (int t = 0; t < 4; ++t) f.w[t] = *reinterpret_cast<const uint4*>(st + w * 2048 + t * 512 + lane * 16);
      f.s = *reinterpret_cast<const uint2*>(st + SBW + w * 256 + lane * 8);
      f.x[0] = make_uint4(0u, 0u, 0u, 0u);
      f.x[1] = make_uint4(0u, 0u, 0u, 0u);
      if (g == 0) {
        const uint4* xp = reinterpret_cast<const uint4*>(xs + kg * 64 + c * 16);
        f.x[0] = xp[0];
        f.x[1] = xp[1];
      }
      compute_frag<4, POS>(f, acc);
      release(acc[0][0] + acc[1][0] + acc[2][0] + acc[3][0]);
    }
    if (c == 0)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        red[w * RED + half + 16 * t + g] = acc[t][0];
        red[w * RED + half + 16 * t + g + 8] = acc[t][2];
      }
    if (w == 0)
      asm volatile("bar.sync %0, %1;" :: "r"(2 + (ep13 & 1)), "n"(NCT) : "memory");
    else
      asm volatile("bar.arrive %0, %1;" :: "r"(2 + (ep13 & 1)), "n"(NCT) : "memory");
    ++ep13;
    if (tid < 32) {
      const int tp = tid >> 4, i = tid & 15;
      float gv = 0.f, uv = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; ++q) {
        gv += red[q * RED + half + 32 * tp + i];
        uv += red[q * RED + half + 32 * tp + 16 + i];
      }
      const float gsc = misc->g13[slot] * pos_unscale<POS>();
      gv *= gsc;
      uv *= gsc;
      const uint32_t hb = bf16_bits(okc_silu_mul(bf16f(gv), bf16f(uv)));  // bf16f: SGLang rounds gate/up to BF16
      const uint32_t odd = __shfl_xor_sync(0xffffffffu, hb, 1);
      if (!(tid & 1)) ll_store(p.ll + LL_INTER + slot * (DE / 2) + 16 * rt + tid / 2, hb | (odd << 16), epoch);
    }
    half ^= 64;
  };
  uint64_t rowv[4];
  auto row_issue = [&](int j) {
    const uint64_t* src = p.ll + LL_INTER + (j >> 7) * (DE / 2) + 4 * (((tid >> 1) & ~15) + (tid & 15) + ((tid & 16) << 4));  // this warp's w2 columns
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(rowv[0]), "=l"(rowv[1]) : "l"(src) : "memory");
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(rowv[2]), "=l"(rowv[3]) : "l"(src + 2) : "memory");
  };
  auto row_fill = [&](int j) {
    {  // this thread's 8 columns of the slot's row, then the whole row is in xs[4096, 8192)
      uint32_t d[4];
      bool ok = true;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ok &= static_cast<uint32_t>(rowv[i] >> 32) == epoch;
        d[i] = static_cast<uint32_t>(rowv[i]);
      }
      if (!ok) ll_wait<2>(p.ll + LL_INTER + (j >> 7) * (DE / 2) + 4 * (((tid >> 1) & ~15) + (tid & 15) + ((tid & 16) << 4)), epoch, d);
      reinterpret_cast<uint4*>(xs + DE)[(((tid >> 1) & ~15) + (tid & 15) + ((tid & 16) << 4))] = make_uint4(d[0], d[1], d[2], d[3]);
    }
    __syncwarp();  // warp w stored row columns [128 w, 128 w + 128) and [2048 + 128 w, +128): the only ones it reads
  };
  auto w2_unit = [&](int j) {
#if !MEGA_PREDEC2
    row_fill(j);
#endif
    const bf16* xb = xs + DE;
    const int slot = j >> 7, hu = j & 127;
    float acc[2][4] = {};
#pragma unroll 1
    for (int s = 0; s < 2; ++s) {
      const uint8_t* st = acquire();
#if MEGA_PREDEC2
      constexpr int P2 = MEGA_PREDEC2;
      Frag<2> f[2];
      uint32_t slo[2][2], shi[2][2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int kgl = 2 * w + q;
        f[q].w[0] = *reinterpret_cast<const uint4*>(st + kgl * 1024 + lane * 16);
        f[q].w[1] = *reinterpret_cast<const uint4*>(st + kgl * 1024 + 512 + lane * 16);
        f[q].s.x = *reinterpret_cast<const uint32_t*>(st + SBW + kgl * 128 + lane * 4);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if constexpr (POS)
            pos_scales(f[q].s.x, t & 1, slo[q][t], shi[q][t]);
          else
            tile_scales(f[q].s.x, t & 1, slo[q][t], shi[q][t]);
        }
      }
      uint32_t pa[4][P2][4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int u = 0; u < P2; ++u)
          ahead_step(f[u >> 1].w[u & 1], jj, slo[u >> 1][u & 1], shi[u >> 1][u & 1], pa[jj][u]);
      uint32_t dep = shi[0][1] ^ shi[1][1];  // fed by both k groups' scale words
#pragma unroll
      for (int u = 0; u < 4; ++u) dep ^= (u < P2) ? pa[3][u][3] : f[u >> 1].w[u & 1].x;  // and every code load
      release(__uint_as_float(__reduce_xor_sync(0xffffffffu, dep)));
      if (s == 0) row_fill(j);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int kg = 32 * s + 2 * w + q;
        uint4 x[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        if (g == 0) {
          const uint4* xp = reinterpret_cast<const uint4*>(xb + kg * 64 + c * 16);
          x[0] = xp[0];
          x[1] = xp[1];
        }
        const uint32_t xw[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            const int u = 2 * q + t;
            if (u < P2) {
              mma16816(acc[t], pa[jj][u][0], pa[jj][u][1], pa[jj][u][2], pa[jj][u][3], xw[2 * jj], xw[2 * jj + 1]);
            } else {
              uint32_t a[4];
              decode_step_hot(f[q].w[t], jj, slo[q][t], shi[q][t], a);
              mma16816(acc[t], a[0], a[1], a[2], a[3], xw[2 * jj], xw[2 * jj + 1]);
            }
          }
      }
#else
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int kgl = 2 * w + q, kg = 32 * s + kgl;
        Frag<2> f;
        f.w[0] = *reinterpret_cast<const uint4*>(st + kgl * 1024 + lane * 16);
        f.w[1] = *reinterpret_cast<const uint4*>(st + kgl * 1024 + 512 + lane * 16);
        f.s.x = *reinterpret_cast<const uint32_t*>(st + SBW + kgl * 128 + lane * 4);
        f.s.y = 0u;
        f.x[0] = make_uint4(0u, 0u, 0u, 0u);
        f.x[1] = make_uint4(0u, 0u, 0u, 0u);
        if (g == 0) {
          const uint4* xp = reinterpret_cast<const uint4*>(xb + kg * 64 + c * 16);
          f.x[0] = xp[0];
          f.x[1] = xp[1];
        }
        compute_frag<2, POS>(f, acc);
      }
      release(acc[0][0] + acc[1][0]);
#endif
    }
    if (c == 0)
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        red[w * RED + half + 16 * t + g] = acc[t][0];
        red[w * RED + half + 16 * t + g + 8] = acc[t][2];
      }
    bar_cons();  // also: every warp is done reading the row in xs[4096, 8192)
    if (tid < 32) {
      float y = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; ++q) y += red[q * RED + half + tid];
      y *= misc->g2[slot] * pos_unscale<POS>();
      const int r = 64 * (hu >> 1) + 32 * (hu & 1) + tid;
      const float v = bf16f(y) * bf16f(1.0f + __bfloat162float(spw[r]));  // bf16f: SGLang rounds y and (1+w) to BF16
      reinterpret_cast<bf16*>(ws + WS_V)[slot * DE + r] = __float2bfloat16_rn(y);  // the unpooler rebuilds v
      const float q = warp_sum(v * v);
      if (lane == 0) ws[WS_SS + slot * X_UNITS + hu] = q;
    }
    half ^= 64;
  };
#pragma unroll 1
  for (int j = cta;; j += G) {
    const bool h13 = j < X_UNITS * n, h2 = j >= cta + G && j - G < X_UNITS * n;
    if (!h13 && !h2) {
      break;
    }
    if (h2) row_issue(j - G);
    if (h13)
      w13_unit(j);
    if (h2) w2_unit(j - G);
    if (!h13) break;
  }
  float sp[8];
  {
    const uint4 pw = reinterpret_cast<const uint4*>(spw)[tid];
    const uint32_t pv[4] = {pw.x, pw.y, pw.z, pw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sp[2 * i] = bf16f(1.0f + bf16_lo(pv[i]));
      sp[2 * i + 1] = bf16f(1.0f + bf16_hi(pv[i]));
    }
  }
  grid_sync(p.ctr + cb + C_B5, G, tid);
  if (cta == 0 && tid == 0) p.ctr[C_EPOCH] = static_cast<int>(epoch);
  if (cta < U_UNITS && tid < 16) us1 = __ldcg(ws + WS_S1 + urow);
  if (w == 1) {
    float rs = 0.f;
#pragma unroll
    for (int u = 0; u < O_UNITS / 32; ++u) rs += __ldcg(ws + WS_RES2 + lane + 32 * u);
    rs = warp_sum(rs);
    if (lane == 0) misc->tot[7] = rs;
  }

#pragma unroll 1
  for (int j = cta; j < U_UNITS; j += G) {
    uint4 va[4];
#pragma unroll
    for (int sl = 0; sl < 4; ++sl)
      if (sl < n) va[sl] = __ldcg(reinterpret_cast<const uint4*>(ws + WS_V) + sl * (DE / 8) + tid);
    if (w < n) {
      float t = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u) t += __ldcg(ws + WS_SS + w * X_UNITS + lane + 32 * u);
      t = warp_sum(t);
      if (lane == 0) misc->sc[w] = misc->tw[w] * rsqrtf(t * (1.0f / DE) + 1e-8f);
    }
    bar_cons();
    {
      float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int sl = 0; sl < n; ++sl) {
        const float sc = misc->sc[sl];
        uint4 a;
        if (sl < 4)
          a = va[sl];
        else
          a = __ldcg(reinterpret_cast<const uint4*>(ws + WS_V) + sl * (DE / 8) + tid);
        const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // v = bf16f(y) * bf16f(1 + w), the same FP32 product w2_unit formed
          o[2 * i] += (bf16_lo(aw[i]) * sp[2 * i]) * sc;
          o[2 * i + 1] += (bf16_hi(aw[i]) * sp[2 * i + 1]) * sc;
        }
      }
      uint4 packed;
      __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) pb[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
      reinterpret_cast<uint4*>(xs)[tid] = packed;
    }
    bar_cons();
    float acc[2][4] = {};
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const uint8_t* st = acquire();
      bf16_chunk(st, xs, 1024 * s, w, lane, acc);
      release(acc[0][0] + acc[1][0]);
    }
    if (c == 0) {
      red[w * RED + g] = acc[0][0] + acc[1][0];
      red[w * RED + g + 8] = acc[0][2] + acc[1][2];
    }
    bar_cons();
    if (tid < 16) {
      float f = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; ++q) f += red[q * RED + tid];
#if MEGA_PARK
      const float4 pu = park_unp[tid];
      const float upost = pu.x, ual = pu.y, ube = pu.z;
#endif
      const float value = round_bf16(round_bf16(f) * upost);
      const float rres = ual * us1;
      const float scl = ube * value;
      const uint32_t odd = __shfl_xor_sync(0x0000ffffu, bf16_bits(value), 1);
      if (!(tid & 1)) ll_store(p.ll + LL_FV + 8 * j + tid / 2, bf16_bits(value) | (odd << 16), epoch);
      float m0 = value * value, m1 = rres * scl, m2 = scl * scl;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        m0 += __shfl_xor_sync(0x0000ffffu, m0, o);
        m1 += __shfl_xor_sync(0x0000ffffu, m1, o);
        m2 += __shfl_xor_sync(0x0000ffffu, m2, o);
      }
      if (tid == 0) {
        ll_store(p.ll + LL_FMOM + 4 * j, __float_as_uint(m0), epoch);
        ll_store(p.ll + LL_FMOM + 4 * j + 1, __float_as_uint(m1), epoch);
        ll_store(p.ll + LL_FMOM + 4 * j + 2, __float_as_uint(m2), epoch);
        ll_store(p.ll + LL_FMOM + 4 * j + 3, 0u, epoch);
      }
    }
  }
  if (cta < U_UNITS) ll_count(p.ctr + cb + C_FMOM, 1, tid);

  if (owner) {
    uint32_t fv[2] = {0u, 0u};
    const bool has_fv = tid < 64 && row < 1024;
    bool fv_ok = !has_fv || ll_try<1>(p.ll + LL_FV + 2 * (row >> 2), epoch, fv);
    if (w == 0) {  // its lane 0 waits for every unpooler unit's count, then the warp reads the moments
      if (lane == 0)
        while (ld_acquire(p.ctr + cb + C_FMOM) < U_UNITS) {
        }
      __syncwarp();
      uint32_t a[4], b[4];
      while (!(ll_try<2>(p.ll + LL_FMOM + 4 * lane, epoch, a) & ll_try<2>(p.ll + LL_FMOM + 4 * (lane + 32), epoch, b))) {
      }
      const float bs = warp_sum(__uint_as_float(a[0]) + __uint_as_float(b[0]));
      const float cr = warp_sum(__uint_as_float(a[1]) + __uint_as_float(b[1]));
      const float sb = warp_sum(__uint_as_float(a[2]) + __uint_as_float(b[2]));
      if (lane == 0) {
        misc->tot[4] = bs;
        misc->tot[5] = cr;
        misc->tot[6] = sb;
      }
    }
    if (!fv_ok) ll_wait<1>(p.ll + LL_FV + 2 * (row >> 2), epoch, fv);
    bar_cons();
    if (tid < 64) {
      const float post_rstd = rsqrtf(misc->tot[4] * (1.0f / HID) + 1e-8f);
      const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, misc->tot[6], 2.0f * misc->tot[5]), misc->tot[7]);
      const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / HID) + 1e-5f);
      const uint32_t word = fv[(row >> 1) & 1];
      const float value = has_fv ? ((row & 1) ? bf16_hi(word) : bf16_lo(word)) : 0.0f;
      const float normed = round_bf16(value * post_rstd);
#if MEGA_PARK
      const float4 po = park_own[tid];
      const float fal = po.x, fbe = po.y, fpre = po.z, s1v = po.w;
#endif
      const float upd = fmaf(fbe, normed, fal * s1v);
      p.out_stream[row] = upd;
      p.out_next[row] = __float2bfloat16_rn((upd * pre_rstd) * fpre);
    }
  }
#undef cb
}

template <bool POS>
__global__ void __launch_bounds__(NTH, 1) mega_t1_kernel(const __grid_constant__ MP p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Misc* misc = reinterpret_cast<Misc*>(smem + OFF_MISC);
  if (threadIdx.x == 0) {
    const uint32_t full = smem_u32(smem) + OFF_BAR;
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(full + 8 * (STAGES + s), NCW);
    }
    mbar_init(full + 16 * STAGES, 1);      // route ready
    mbar_init(full + 16 * STAGES + 8, 1);  // o claims ready
    for (int i = 0; i <= PQ_MAX; ++i) misc->pq[i] = -2;
    misc->hold = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int wid = threadIdx.x >> 5;
  if (wid == 0)
    router_warp(p, smem, misc, threadIdx.x & 31);
  else if (wid == 1)
    producer(p, smem, misc, threadIdx.x & 31);
  else
    consumer<POS>(p, smem, misc, threadIdx.x - 64);
}

template <typename T>
const T* cptr(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
}  // namespace

int64_t mega_grid() {
  int dev = 0, sms = 0, per_sm = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  int per_pos = 0;
  C10_CUDA_CHECK(cudaFuncSetAttribute(mega_t1_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  C10_CUDA_CHECK(cudaFuncSetAttribute(mega_t1_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mega_t1_kernel<false>, NTH, SMEM));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_pos, mega_t1_kernel<true>, NTH, SMEM));
  per_sm = per_sm < per_pos ? per_sm : per_pos;
  return (per_sm >= 1 && sms >= O_UNITS) ? sms : 0;
}

void mega_t1(torch::Tensor attn, torch::Tensor stream, torch::Tensor lo, std::vector<torch::Tensor> w,
             torch::Tensor out_next, torch::Tensor out_stream, torch::Tensor out_ids, torch::Tensor ws,
             torch::Tensor ctr, int64_t grid, int64_t cw_a, int64_t cw_f, int64_t inflight, int64_t hold_inflight,
             int64_t pool_inflight, int64_t p_base4, int64_t p_cap, int64_t pos, torch::Tensor v_scale,
             int64_t fe_ns) {
  TORCH_CHECK(w.size() == 22, "mega_t1: 20 weight tensors, the pooler's escapes and the LL words");
  TORCH_CHECK(w[21].scalar_type() == at::kLong && w[21].numel() >= LL_WORDS && ctr.numel() > C_EPOCH,
              "mega_t1: LL words / counters");
  TORCH_CHECK(w[3].numel() == (int64_t)P_UNITS * 8 * PBW && w[20].scalar_type() == at::kInt &&
                  w[20].numel() == (int64_t)P_UNITS * p_cap * 2 && p_cap >= 0 && p_cap < 65536,
              "mega_t1: the pooler's 12-bit chunks / escape table");
  TORCH_CHECK(fe_ns >= 0 && fe_ns <= FE_MAXS && v_scale.is_cuda() && v_scale.scalar_type() == at::kFloat,
              "mega_t1: fe_ns in 0..FE_MAXS, a CUDA FP32 v_scale");
  TORCH_CHECK(fe_ns ? attn.scalar_type() == at::kLong && attn.numel() >= FE_WORDS : attn.numel() == 1024,
              "mega_t1: attn is the [1024] attention output, or (fe_ns > 0) qkv_attn_t1's LL words");
  TORCH_CHECK(stream.numel() == HID && ws.numel() >= WS_FLOATS && ctr.numel() >= C_SET + N_CTR,
              "mega_t1: bad shapes");
  for (const auto& t : w) TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "mega_t1: weights must be contiguous");
  MP p;
  p.attn = fe_ns ? nullptr : cptr<bf16>(attn); p.stream = cptr<float>(stream); p.lo = cptr<int>(lo);
  p.qa = fe_ns ? cptr<uint64_t>(attn) : nullptr; p.v_scale = cptr<float>(v_scale); p.fe_ns = (int)fe_ns;
  p.o_frag = cptr<uint8_t>(w[0]); p.router = cptr<float>(w[1]); p.rbias = cptr<float>(w[2]);
  p.p_l12 = cptr<uint8_t>(w[3]); p.p_esc = cptr<uint2>(w[20]);
  p.w13q = cptr<uint8_t>(w[4]); p.w13s = cptr<uint8_t>(w[5]); p.gs13 = cptr<float>(w[6]);
  p.w2q = cptr<uint8_t>(w[7]); p.w2s = cptr<uint8_t>(w[8]); p.gs2 = cptr<float>(w[9]);
  p.u_frag = cptr<uint8_t>(w[10]);
  p.a_alpha = cptr<float>(w[11]); p.a_beta = cptr<float>(w[12]); p.a_pre = cptr<bf16>(w[13]);
  p.pe_w = cptr<bf16>(w[14]); p.post_w = cptr<bf16>(w[15]);
  p.f_alpha = cptr<float>(w[16]); p.f_beta = cptr<float>(w[17]); p.f_post = cptr<bf16>(w[18]);
  p.f_pre = cptr<bf16>(w[19]);
  p.out_next = reinterpret_cast<bf16*>(out_next.data_ptr()); p.out_stream = out_stream.data_ptr<float>();
  p.out_ids = out_ids.data_ptr<int>();
  p.ws = ws.data_ptr<float>(); p.ctr = ctr.data_ptr<int>();
  p.ll = reinterpret_cast<uint64_t*>(w[21].data_ptr());
  TORCH_CHECK(inflight >= 1 && inflight <= STAGES, "mega_t1: inflight in 1..STAGES");
  TORCH_CHECK(hold_inflight >= 1 && hold_inflight <= STAGES, "mega_t1: hold_inflight in 1..STAGES");
  TORCH_CHECK(pool_inflight >= 1 && pool_inflight <= STAGES, "mega_t1: pool_inflight in 1..STAGES");
  p.G = (int)grid; p.cw_a = (int)cw_a; p.cw_f = (int)cw_f; p.inflight = (int)inflight;
  p.hold_inflight = (int)hold_inflight; p.pool_inflight = (int)pool_inflight;
  p.p_cap = (int)p_cap; p.p_base4 = (uint32_t)p_base4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (pos)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mega_t1_kernel<true>, p));
  else
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mega_t1_kernel<false>, p));
}

"""
MEGA_WS_FLOATS = 128 + 8192 + 8 * 4096 + 8 * 128
MEGA_COUNTERS = 24  # [0, 8) / [16, 24) barrier, claims and LL handoff counts by epoch parity; [15] the call epoch
MEGA_LL_WORDS = 4096 + 512 * 4 + 4096 + 256 + 2048 + 8 * 2048 + 512 + 64 * 4
MEGA_INFLIGHT = 2  # chunks in flight per CTA (see the producer)
MEGA_HOLD_INFLIGHT = 1  # the same while the consumers wait on another CTA's data
MEGA_POOL_INFLIGHT = 3  # pooler chunks (24 KB of 12-bit weights) in flight per CTA
MEGA_POS = True
MEGA_PREDEC13 = 4  # w13 tiles (0..4, 16 rows x 64 k each per warp) of the first chunk decoded before the pre-expert norm
MEGA_PREDEC2 = 2  # w2 (k group, tile) units (0..4) decoded before each w2 unit's w13-row wait
MEGA_PARK = 1  # 1: long-lived per-thread constants wait in shared memory (+9,472 B, SMEM 227,680) to free registers
_MEGA_CU = (_MEGA_CU.replace("@PREDEC13@", str(MEGA_PREDEC13)).replace("@PREDEC2@", str(MEGA_PREDEC2))
            .replace("@PARK@", str(MEGA_PARK)))


_LT_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#define LT_CHECK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt status ", (int)(x))

namespace {
cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = [] {
    cublasLtHandle_t v;
    LT_CHECK(cublasLtCreate(&v));
    return v;
  }();
  return h;
}
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
  bool given;  // the requested algorithm, not the heuristic fallback
};
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>>, LtPlan> lt_plans;

const cublasLtMatmulAlgoConfigAttributes_t lt_fields[9] = {
    CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

bool lt_field(const cublasLtMatmulAlgo_t& algo, int i, int64_t& value) {
  size_t written = 0;
  if (i >= 7) {
    uint16_t v = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, lt_fields[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    value = v;
  } else {
    uint32_t v = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, lt_fields[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    value = v;
  }
  return true;
}

bool lt_config(const std::vector<int64_t>& cfg, cublasLtMatmulAlgo_t& algo) {
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             CUDA_R_16BF, (int)cfg[0], &algo) != CUBLAS_STATUS_SUCCESS)
    return false;
  for (int i = 1; i < 9; ++i) {
    const uint32_t v32 = (uint32_t)cfg[i];
    const uint16_t v16 = (uint16_t)cfg[i];
    const void* v = i >= 7 ? (const void*)&v16 : (const void*)&v32;
    cublasLtMatmulAlgoConfigSetAttribute(&algo, lt_fields[i], v, i >= 7 ? sizeof(v16) : sizeof(v32));
  }
  for (int i = 0; i < 9; ++i) {
    int64_t value = 0;
    if (!lt_field(algo, i, value) || value != cfg[i]) return false;
  }
  uint64_t flags = 0;
  size_t written = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags),
                                        &written) != CUBLAS_STATUS_SUCCESS)
    return false;
  return (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) == CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F &&
         !(flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32);
}

LtPlan& lt_plan(const at::Tensor& x, const at::Tensor& w, const std::vector<int64_t>& spec, int64_t layout,
                int64_t ws_bytes) {
  TORCH_CHECK(layout == 0 || layout == 2 || layout == 3, "cuBLASLt layout must be 0, 2 or 3");
  TORCH_CHECK(spec.size() == 9 || spec.size() * sizeof(int64_t) == sizeof(cublasLtMatmulAlgo_t),
              "algo needs 8 words or 9 config fields");
  const int64_t M = x.size(0), K = x.size(1), N = layout ? w.size(1) : w.size(0);
  const auto key = std::make_tuple(M, N, K, layout, ws_bytes, spec);
  auto it = lt_plans.find(key);
  if (it != lt_plans.end()) return it->second;
  LtPlan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = layout ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (layout == 3) {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, M, K, x.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, N, w.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, M, N, N));
    const cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    for (auto d : {p.a, p.b, p.c})
      LT_CHECK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
  } else {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, layout ? N : K, layout ? K : N, w.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, x.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  }
  cublasLtMatmulHeuristicResult_t chk = {};
  if (spec.size() == 9) {
    p.given = lt_config(spec, p.algo);
  } else {
    std::memcpy(&p.algo, spec.data(), sizeof(p.algo));
    p.given = true;
  }
  p.given = p.given &&
            cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t)ws_bytes;
  if (!p.given) {
    cublasLtMatmulPreference_t pref;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t ws = ws_bytes;
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    int found = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_handle(), p.op, p.a, p.b, p.c, p.c, pref, 1, &chk, &found));
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(found == 1, "cuBLASLt found no algorithm");
    p.algo = chk.algo;
  }
  return lt_plans.emplace(key, p).first->second;
}
}  // namespace

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

bool lt_accepts(at::Tensor x, at::Tensor w, std::vector<int64_t> spec, int64_t layout, at::Tensor ws) {
  return lt_plan(x, w, spec, layout, ws.numel()).given;
}

void lt_matmul(at::Tensor x, at::Tensor w, at::Tensor out, std::vector<int64_t> spec, int64_t layout, at::Tensor ws) {
  LtPlan& p = lt_plan(x, w, spec, layout, ws.numel());
  const float alpha = 1.f, beta = 0.f;
  const void* a = layout == 3 ? x.data_ptr() : w.data_ptr();
  const void* b = layout == 3 ? w.data_ptr() : x.data_ptr();
  LT_CHECK(cublasLtMatmul(lt_handle(), p.op, &alpha, a, p.a, b, p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,
                          &p.algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""
LT_WORKSPACE_BYTES = 32 << 20

_TINY_DECL = r"""
void tiny_bf16(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
void tiny_f32(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
void tiny_l12(at::Tensor x, at::Tensor wb, at::Tensor wn, at::Tensor esc, int64_t base4, at::Tensor out);
void orf(at::Tensor x, at::Tensor w, at::Tensor out, int64_t grid);
void pre_expert(at::Tensor x, at::Tensor w, at::Tensor out, double eps, int64_t trigger);
void pool_router8(at::Tensor x, at::Tensor pb, at::Tensor pn, at::Tensor pesc, int64_t base4, at::Tensor wr,
                  at::Tensor pool, at::Tensor ws, at::Tensor cnt, at::Tensor p8_ready,
                  at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo, int64_t nloc,
                  at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos, double mult,
                  double eps);
"""
_TINY_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint64_t l2_ef() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <int LP, bool EF = true>
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v;
  if constexpr (!EF) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else if constexpr (LP == 3) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(l2_ef()));
  } else {
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(l2_ef()));
  }
  return v;
}

__device__ __forceinline__ void pdl_wait_landed(uint32_t dep) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.eq.u32 p, %0, 0x7fbadbad;\n"
      "@p nanosleep.u32 1;\n"
      "griddepcontrol.wait;\n"
      "}\n" :: "r"(dep) : "memory");
}

template <int LP, bool X2 = false, bool XCA = false>
__device__ __forceinline__ uint4 ld_x(const void* p) {
  uint4 v;
  if constexpr (X2 && XCA) {
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  } else if constexpr (X2) {
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  } else if constexpr (LP == 3) {
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else {
    v = __ldg(reinterpret_cast<const uint4*>(p));
  }
  return v;
}

template <int LP>
__device__ __forceinline__ void mma_x8(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  if constexpr (LP == 3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
  }
}

template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int TRIG, int M = 0>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
tiny_bf16_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out, int m, int ldx,
                 int ldo, int n, int width) {
  if constexpr (TRIG & 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr bool X2 = (TRIG & 4) != 0;
  static_assert(!X2 || (TRIG & 2), "waiting needs a programmatic launch");
  constexpr int STEPS = K / (WK * 32);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % WR, kq = warp / WR;
  const int g = lane >> 2, c = lane & 3;
  const int rb = blockIdx.x * WR + r;
  const int row0 = rb * 8;
  const int k0 = kq * (STEPS * 32) + c * 8;
  const uint4* wp = reinterpret_cast<const uint4*>(w) + ((size_t)rb * (K / 32) + kq * STEPS) * 32 + lane;
  const int rows = M ? M : m;
  const bool xon = g < rows;
  const bf16* xp = x + (size_t)(xon ? g : 0) * ldx + k0;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 wr[D];
  uint4 xr[DX];
#pragma unroll
  for (int s = 0; s < D; ++s)  // with X2 these land before the wait (pdl_wait_landed)
    if (s < STEPS) wr[s] = ldw<X2 ? 3 : LP>(wp + s * 32);
  if constexpr ((TRIG & 8) != 0) {
    static_assert(X2, "the L2 prefetch serves a waiting programmatic dependent");
    const unsigned pb = blockIdx.x + (gridDim.x + 1) / 2;
    if (threadIdx.x == 0 && pb < gridDim.x) {
      constexpr unsigned SLICE = WR * K * 16;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(reinterpret_cast<const char*>(w) +
                                                                      (size_t)pb * SLICE),
                   "n"(SLICE) : "memory");
    }
  }
  if constexpr (X2) {
    uint32_t dep = 0u;
#pragma unroll
    for (int s = 0; s < D; ++s)
      if (s < STEPS) dep ^= wr[s].x;
    pdl_wait_landed(dep);
  }
#pragma unroll
  for (int s = 0; s < DX; ++s)
    if (s < STEPS) xr[s] = xon ? ld_x<LP, X2, (TRIG & 8) != 0>(xp + s * 32) : zero;
#pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    const uint4 wv = wr[s % D];
    const uint4 xv = xr[s % DX];
    if (s + D < STEPS) wr[s % D] = ldw<LP>(wp + (s + D) * 32);
    if (s + DX < STEPS) xr[s % DX] = xon ? ld_x<LP, X2, (TRIG & 8) != 0>(xp + (s + DX) * 32) : zero;
    mma_x8<LP>(d, xv.x, xv.y, wv.x, wv.y);
    mma_x8<LP>(d, xv.z, xv.w, wv.z, wv.w);
  }
  if constexpr (!(K == 4096 && TRIG == 7)) {
    if (width > n) {
      const int pw = (width - n) / 8;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * pw; i += gridDim.x * blockDim.x)
        *reinterpret_cast<uint4*>(out + (size_t)(i / pw) * ldo + n + (i % pw) * 8) = zero;
    }
  }
  if constexpr (WK == 1) {
    if (xon)
      *reinterpret_cast<__nv_bfloat162*>(out + (size_t)g * ldo + row0 + 2 * c) = __floats2bfloat162_rn(d[0], d[1]);
  } else {
    __shared__ float2 red[WK][WR * 32];
    red[kq][r * 32 + lane] = make_float2(d[0], d[1]);
    __syncthreads();
    for (int i = threadIdx.x; i < WR * 32; i += WR * WK * 32) {
      float2 s = red[0][i];
#pragma unroll
      for (int q = 1; q < WK; ++q) {
        s.x += red[q][i].x;
        s.y += red[q][i].y;
      }
      const int t = (i & 31) >> 2;
      if (t < rows)
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * ldo + (blockIdx.x * WR + (i >> 5)) * 8 + 2 * (i & 3)) =
            __floats2bfloat162_rn(s.x, s.y);
    }
  }
}
// t1026 orf (HEADROOM #5; design t-1075 20261104T110700Z): the o projection at one 8-token sliding verify as one
// 512-thread CTA per SM that attn_verify_vcl does not hold. Before griddepcontrol.wait each CTA loads its row blocks'
// whole K of W_o (tiny_bf16's step-major packing) into registers; after it, x (the attention output, 8 x 1024) is
// staged once per CTA in shared memory. Each (row block, K quarter) chain is tiny_bf16<1024, 1, 4, 4, 1, 1, 9, 15, 8>'s
// exactly (8 steps of two m16n8k16 from zero, the same operand registers) and the quarters are summed 0 + 1 + 2 + 3
// as there, so the output is bit-identical to tiny_bf16's.
constexpr int ORF_K = 1024;
constexpr int ORF_RB = 8192 / 8;              // output row blocks of 8
constexpr int ORF_THREADS = 512;              // 16 warps: K quarter kq = warp & 3, row group rg = warp >> 2
constexpr int ORF_UNITS = 3;                  // a warp's row blocks: rg, rg + 4, rg + 8
constexpr int ORF_RBMAX = 4 * ORF_UNITS - 1;  // 11 row blocks per CTA at most, so at least 94 CTAs
constexpr int ORF_XROW = 2 * ORF_K + 64;      // staged x row bytes; the pad keeps the 16-byte reads conflict-free
static_assert(94 * ORF_RBMAX >= ORF_RB, "94 CTAs cover every row block");

__global__ void __launch_bounds__(ORF_THREADS, 1)
orf_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, bf16* __restrict__ out, int ldx, int ldo) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ __align__(16) unsigned char xs[8 * ORF_XROW];
  __shared__ float2 red[ORF_RBMAX][4][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int kq = warp & 3, rg = warp >> 2;
  const int per = ORF_RB / (int)gridDim.x, extra = ORF_RB % (int)gridDim.x;
  const int nrb = per + ((int)blockIdx.x < extra ? 1 : 0);
  const int rb0 = (int)blockIdx.x * per + min((int)blockIdx.x, extra);
  uint4 wr[ORF_UNITS][8];
#pragma unroll
  for (int u = 0; u < ORF_UNITS; ++u) {
    if (rg + 4 * u < nrb) {
      const uint4* wp = w + ((size_t)(rb0 + rg + 4 * u) * (ORF_K / 32) + kq * 8) * 32 + lane;
#pragma unroll
      for (int s = 0; s < 8; ++s) wr[u][s] = ldw<3>(wp + s * 32);
    }
  }
  pdl_wait_landed(0u);  // no load dependence: x staging overlaps the weights still in flight
  {
    const int r = threadIdx.x >> 6, q = threadIdx.x & 63;  // 8 rows x 128 16-byte chunks, two per thread
    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)r * ldx);
    const uint4 v0 = __ldcg(xp + q), v1 = __ldcg(xp + q + 64);
    *reinterpret_cast<uint4*>(xs + r * ORF_XROW + q * 16) = v0;
    *reinterpret_cast<uint4*>(xs + r * ORF_XROW + (q + 64) * 16) = v1;
  }
  __syncthreads();
  const int g = lane >> 2, c = lane & 3;
  const unsigned char* xr = xs + g * ORF_XROW + (kq * 256 + c * 8) * 2;
  float d[ORF_UNITS][4];
#pragma unroll
  for (int u = 0; u < ORF_UNITS; ++u) d[u][0] = d[u][1] = d[u][2] = d[u][3] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const uint4 xv = *reinterpret_cast<const uint4*>(xr + s * 64);
#pragma unroll
    for (int u = 0; u < ORF_UNITS; ++u) {
      if (rg + 4 * u < nrb) {
        mma_x8<1>(d[u], xv.x, xv.y, wr[u][s].x, wr[u][s].y);
        mma_x8<1>(d[u], xv.z, xv.w, wr[u][s].z, wr[u][s].w);
      }
    }
  }
#pragma unroll
  for (int u = 0; u < ORF_UNITS; ++u)
    if (rg + 4 * u < nrb) red[rg + 4 * u][kq][lane] = make_float2(d[u][0], d[u][1]);
  __syncthreads();
  if ((int)threadIdx.x < nrb * 32) {
    const int j = threadIdx.x >> 5, l = threadIdx.x & 31;
    float2 s = red[j][0][l];
#pragma unroll
    for (int q = 1; q < 4; ++q) {
      s.x += red[j][q][l].x;
      s.y += red[j][q][l].y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(l >> 2) * ldo + (rb0 + j) * 8 + 2 * (l & 3)) =
        __floats2bfloat162_rn(s.x, s.y);
  }
}
""" + _L12_DEC + r"""
__device__ __forceinline__ uint4 tiny_l12_xlast(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <int K, int WR, int WK, int D, int DX, int MINB>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
tiny_l12_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wb, const uint4* __restrict__ wn,
                const uint2* __restrict__ esc, int cap, uint32_t base4, bf16* __restrict__ out, int m, int ldx,
                int ldo) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int STEPS = K / (WK * 64), PAIRS = STEPS / 2;
  static_assert(STEPS % 2 == 0, "the code words load in step pairs");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % WR, kq = warp / WR;
  const int g = lane >> 2, c = lane & 3;
  const int rb = blockIdx.x * WR + r;
  const uint4* bp = wb + ((size_t)rb * (K / 64) + kq * STEPS) * 32 + lane;
  const uint4* np = wn + ((size_t)rb * (K / 128) + kq * PAIRS) * 32 + lane;
  const int kb = kq * (STEPS * 64);
  const bool xon = g < m;
  const bf16* xp = x + (size_t)(xon ? g : m - 1) * ldx + kb + c * 16;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 lr[D][2], nr[D];
  uint4 xr[DX][2];
#pragma unroll
  for (int p = 0; p < D; ++p)
    if (p < PAIRS) {
      lr[p][0] = ldw<3>(bp + p * 64);
      lr[p][1] = ldw<3>(bp + p * 64 + 32);
      nr[p] = ldw<3>(np + p * 32);
    }
#pragma unroll
  for (int s = 0; s < DX; ++s)
    if (s < STEPS) {
      xr[s][0] = tiny_l12_xlast(xp + s * 64);
      xr[s][1] = tiny_l12_xlast(xp + s * 64 + 8);
    }
  const uint2 none = make_uint2(0xffffu, 0u);  // k 0xffff is in no warp's K range
  const uint2* ep = esc + (size_t)rb * cap;
  uint2 ent = lane < cap ? __ldg(ep + lane) : none;
  constexpr int XE = 4;
  uint64_t xq = 0;  // escape j's x bits (bf16) at bits 16 j .. 16 j + 15
#pragma unroll
  for (int p = 0; p < PAIRS; ++p) {
    const uint4 l0 = lr[p % D][0], l1 = lr[p % D][1], nv = nr[p % D];
    if (p + D < PAIRS) {
      lr[p % D][0] = ldw<3>(bp + (p + D) * 64);
      lr[p % D][1] = ldw<3>(bp + (p + D) * 64 + 32);
      nr[p % D] = ldw<3>(np + (p + D) * 32);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int s = 2 * p + h;
      const uint4 bv = h ? l1 : l0;
      const uint4 xa = xr[s % DX][0], xc = xr[s % DX][1];
      if (s + DX < STEPS) {
        xr[s % DX][0] = tiny_l12_xlast(xp + (s + DX) * 64);
        xr[s % DX][1] = tiny_l12_xlast(xp + (s + DX) * 64 + 8);
      }
      uint32_t w[8];
      dec8(bv.x, bv.y, h ? nv.z : nv.x, base4, w);
      dec8(bv.z, bv.w, h ? nv.w : nv.y, base4, w + 4);
      mma_x8<3>(d, xa.x, xa.y, w[0], w[1]);
      mma_x8<3>(d, xa.z, xa.w, w[2], w[3]);
      mma_x8<3>(d, xc.x, xc.y, w[4], w[5]);
      mma_x8<3>(d, xc.z, xc.w, w[6], w[7]);
    }
    if (p == 0) {
      const int ek = (int)(ent.x & 0xffffu);
      unsigned mine = __ballot_sync(0xffffffffu, ek >= kb && ek < kb + STEPS * 64);
#pragma unroll
      for (int j = 0; j < XE; ++j) {
        const bool has = mine != 0u;
        const int src = (__ffs(mine) - 1) & 31;  // no escape left: lane 31, unused
        mine &= mine - 1u;
        const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src);
        uint32_t v = 0u;
        if (has && xon && c == (int)(ex >> 17))
          v = __ldg(reinterpret_cast<const unsigned short*>(x + (size_t)g * ldx + (ex & 0xffffu)));
        xq |= (uint64_t)v << (16 * j);
      }
    }
  }
  for (int e = 0; e < cap; e += 32) {
    if (e) ent = e + lane < cap ? __ldg(ep + e + lane) : none;
    const int ek = (int)(ent.x & 0xffffu);
    unsigned mine = __ballot_sync(0xffffffffu, ek >= kb && ek < kb + STEPS * 64);
    int pre = e ? 0 : XE;  // escapes of this chunk whose x is already in xq
    while (mine) {
      const int src = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
      const int er = (int)(ex >> 16);
      const bool held = pre > 0;
      const uint32_t xh = (uint32_t)xq & 0xffffu;
      if (held) {
        xq >>= 16;
        --pre;
      }
      if (xon && c == er >> 1) {
        const float xv =
            held ? __uint_as_float(xh << 16) : __bfloat162float(x[(size_t)g * ldx + (ex & 0xffffu)]);
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        if (er & 1)
          d[1] = fmaf(xv, wv, fmaf(-xv, vv, d[1]));
        else
          d[0] = fmaf(xv, wv, fmaf(-xv, vv, d[0]));
      }
    }
  }
  __shared__ float2 red[WK][WR * 32];
  red[kq][r * 32 + lane] = make_float2(d[0], d[1]);
  __syncthreads();
  for (int i = threadIdx.x; i < WR * 32; i += WR * WK * 32) {
    float2 s = red[0][i];
#pragma unroll
    for (int q = 1; q < WK; ++q) {
      s.x += red[q][i].x;
      s.y += red[q][i].y;
    }
    const int t = (i & 31) >> 2;
    if (t < m)
      *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * ldo + (blockIdx.x * WR + (i >> 5)) * 8 + 2 * (i & 3)) =
          __floats2bfloat162_rn(s.x, s.y);
  }
}

template <int K, int R, int WK, int MAXM, int LP, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
tiny_f32_kernel(const bf16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m, int ldx,
                int ldo) {
  constexpr int STEPS = K / (WK * 128);
  const int lane = threadIdx.x & 31, kq = threadIdx.x >> 5;
  const int row0 = blockIdx.x * R;
  const int k0 = kq * (STEPS * 128) + lane * 4;
  uint4 wr[R][STEPS];
#pragma unroll
  for (int s = 0; s < STEPS; ++s)
#pragma unroll
    for (int rr = 0; rr < R; ++rr) wr[rr][s] = ldw<LP>(w + (size_t)(row0 + rr) * K + k0 + s * 128);
  uint2 xr[MAXM][STEPS];
#pragma unroll
  for (int t = 0; t < MAXM; ++t)
#pragma unroll
    for (int s = 0; s < STEPS; ++s)
      xr[t][s] = t < m ? __ldg(reinterpret_cast<const uint2*>(x + (size_t)t * ldx + k0 + s * 128)) : make_uint2(0u, 0u);
  float acc[R][MAXM];
#pragma unroll
  for (int rr = 0; rr < R; ++rr)
#pragma unroll
    for (int t = 0; t < MAXM; ++t) acc[rr][t] = 0.f;
#pragma unroll
  for (int s = 0; s < STEPS; ++s)
#pragma unroll
    for (int t = 0; t < MAXM; ++t) {
      const float x0 = __uint_as_float(xr[t][s].x << 16), x1 = __uint_as_float(xr[t][s].x & 0xffff0000u);
      const float x2 = __uint_as_float(xr[t][s].y << 16), x3 = __uint_as_float(xr[t][s].y & 0xffff0000u);
#pragma unroll
      for (int rr = 0; rr < R; ++rr) {
        float a = acc[rr][t];
        a = fmaf(__uint_as_float(wr[rr][s].x), x0, a);
        a = fmaf(__uint_as_float(wr[rr][s].y), x1, a);
        a = fmaf(__uint_as_float(wr[rr][s].z), x2, a);
        a = fmaf(__uint_as_float(wr[rr][s].w), x3, a);
        acc[rr][t] = a;
      }
    }
#pragma unroll
  for (int rr = 0; rr < R; ++rr)
#pragma unroll
    for (int t = 0; t < MAXM; ++t)
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[rr][t] += __shfl_xor_sync(0xffffffffu, acc[rr][t], off);
  __shared__ float red[WK][R * MAXM];
  if (lane == 0) {
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
      for (int t = 0; t < MAXM; ++t) red[kq][rr * MAXM + t] = acc[rr][t];
  }
  __syncthreads();
  if (threadIdx.x < R * MAXM) {
    const int rr = threadIdx.x / MAXM, t = threadIdx.x % MAXM;
    if (t < m) {
      float s = red[0][threadIdx.x];
#pragma unroll
      for (int q = 1; q < WK; ++q) s += red[q][threadIdx.x];
      out[(size_t)t * ldo + row0 + rr] = s;
    }
  }
}

void check_io(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out, int K) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == K && x.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "tiny: bad x");
  TORCH_CHECK(w.size(1) == K && w.is_contiguous() && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "tiny: bad w");
  TORCH_CHECK(out.size(0) == x.size(0) && out.size(1) >= w.size(0) && out.stride(1) == 1, "tiny: bad out");
}

template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int TRIG>
void launch_bf16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  static_assert(K % (WK * 32) == 0, "K must split into whole 32-k steps per warp");
  check_io(x, w, out, K);
  const int n = w.size(0), width = out.size(1);
  TORCH_CHECK(n % (8 * WR) == 0, "tiny_bf16: N must be a multiple of 8*WR");
  TORCH_CHECK(width == n || (out.stride(0) % 8 == 0 && (width - n) % 8 == 0 &&
                             reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0), "tiny_bf16: bad padding");
  if constexpr (K == 4096 && TRIG == 7)
    TORCH_CHECK(width == n && n == 1024 && x.size(0) >= 2, "tiny_bf16: sliced unpooler needs its physical prefix");
  const dim3 grid(n / (8 * WR)), block(WR * WK * 32);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  const bf16* wp = reinterpret_cast<const bf16*>(w.data_ptr());
  bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
  const int m = x.size(0), ldx = x.stride(0), ldo = out.stride(0);
  if constexpr (TRIG & 2) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto kern = tiny_bf16_kernel<K, WR, WK, D, DX, LP, MINB, TRIG>;
    if constexpr (K == 1024 && WR == 1 && WK == 4 && D == 4 && DX == 1 && LP == 1 && MINB == 9 && TRIG == 15) {
      if (m == 8 && n == 8192) kern = tiny_bf16_kernel<K, WR, WK, D, DX, LP, MINB, TRIG, 8>;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xp, wp, op, m, ldx,
                                      ldo, n, width));
  } else {
    tiny_bf16_kernel<K, WR, WK, D, DX, LP, MINB, TRIG><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        xp, wp, op, m, ldx, ldo, n, width);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K, int R, int WK, int MAXM, int LP, int MINB>
void launch_f32(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  static_assert(K % (WK * 128) == 0, "K must split into whole 128-k steps per warp");
  check_io(x, w, out, K);
  const int n = out.size(1);
  TORCH_CHECK(n == w.size(0) && n % R == 0 && x.size(0) <= MAXM, "tiny_f32: N must be a multiple of R and m <= MAXM");
  tiny_f32_kernel<K, R, WK, MAXM, LP, MINB><<<n / R, WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), w.data_ptr<float>(), out.data_ptr<float>(), (int)x.size(0),
      (int)x.stride(0), (int)out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256) pre_expert_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                                         bf16* __restrict__ out, float eps, int trigger) {
  if (trigger == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int D = 4096;
  __shared__ float red[8];
  float gain[2][8];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (threadIdx.x + p * 256) * 8));
    const bf16* wb = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) gain[p][j] = __bfloat162float(__float2bfloat16_rn(1.0f + __bfloat162float(wb[j])));
  }
  pdl_wait_landed(__float_as_uint(gain[0][0]) ^ __float_as_uint(gain[1][0]));
  if (trigger == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bf16* xr = x + (size_t)blockIdx.x * D;
  float v[2][8];
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4 xv;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(xr + (threadIdx.x + p * 256) * 8) : "memory");
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[p][j] = __bfloat162float(xb[j]);
      ss = fmaf(v[p][j], v[p][j], ss);
    }
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  float total = red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) total += red[i];
  float inv;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(inv) : "f"(total / D + eps));
  bf16* orow = out + (size_t)blockIdx.x * D;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4 packed;
    bf16* ob = reinterpret_cast<bf16*>(&packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16_rn((v[p][j] * inv) * gain[p][j]);
    *reinterpret_cast<uint4*>(orow + (threadIdx.x + p * 256) * 8) = packed;
  }
}

constexpr int PR8_K = 8192;
constexpr int PR8_N = 4096;                   // pooler rows
constexpr int PR8_CTAS = PR8_N / 16;          // producer CTAs (2 pooler row blocks each); one more routes
constexpr int PR8_DP = 2;
constexpr int PR8_RSTEPS = 8;                 // router steps per warp
constexpr int PR8_RBSTEPS = 2 * PR8_K / 32;   // steps of one hi|lo router row block
constexpr int PR8_E = 256;
constexpr int PR8_PARTS = PR8_RBSTEPS / (8 * PR8_RSTEPS);
constexpr int PR8_TOPK = 8;
constexpr int PR8_MAXE = 32;
constexpr int PR8_HT = 32;                    // moe_route's item length below 9 tokens
constexpr int PR8_NITEMS = 1 + 3 * PR8_MAXE;
constexpr int PR8_NWIDE = PR8_NITEMS + 1;     // no wide items below 9 tokens
constexpr int PR8_P8_READY = 2 * PR8_MAXE + 1;  // p8_fused's P8_READY (MoE source)
static_assert((PR8_E / 8) * PR8_PARTS == PR8_CTAS, "router parts must tile the producer CTAs");

struct Pr8Args {
  const bf16* x;        // ffn input [m, K], the boundary's output
  const uint4* pb;      // pooler 12-bit planes (_l12_tiny_pack): low bytes [N/8][K/64][32] uint4,
  const uint4* pn;      //   code words [N/8][K/128][32] uint4,
  const uint2* pesc;    //   escapes [N/8][pcap]
  const uint4* wr;      // router hi|lo [256, 2K], step-major [32][2K/32][32][8]
  bf16* pool;           // [m, N]
  float* ws;            // [PARTS][8 tokens][256] router partials, one slot per producer CTA
  int* cnt;             // [0] producer arrivals; [1] set once the ids and weights are stored (p8_fused
  int* p8_ready;        // p8_fused's w13 / w2 / norm counters [0, PR8_P8_READY), zeroed by the routing CTA
  const float* bias;
  float* topk_w;        // [m, 8]
  int* topk_ids;        // [m, 8]
  const int* lo;        // this GPU's first expert
  int* meta;
  int* items;
  int* sorted_route;
  int* route_pos;
  int m, ldx, nloc, pcap;
  uint32_t base4;
  float mult, eps;
};

__device__ __forceinline__ int pr8_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void pr8_st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

""" + _TOP8_CU + r"""
__device__ __forceinline__ void pr8_route_token(const float (&logit)[8], const float* __restrict__ bias, int lane,
                                                float mult, float eps, int& out_id, float& out_w) {
  top8_route<1>(logit, bias, lane, mult, eps, out_id, out_w);
}

__device__ __forceinline__ void pr8_route(const Pr8Args& a) {
  __shared__ int s_ids[8 * PR8_TOPK];
  __shared__ int s_cnt[PR8_MAXE], s_base[PR8_MAXE], s_cur[PR8_MAXE];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid < PR8_P8_READY) a.p8_ready[tid] = 0;
  if (tid < PR8_MAXE) {
    s_cnt[tid] = 0;
    s_cur[tid] = 0;
  }
  if (tid == 0)
    while (pr8_ld_acquire(a.cnt) < PR8_CTAS) __nanosleep(64);
  __syncthreads();
  if (warp < a.m) {
    float logit[8];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int p = 0; p < PR8_PARTS; ++p) {
        const float4 q = __ldcg(reinterpret_cast<const float4*>(a.ws + (p * 8 + warp) * PR8_E + v * 128 + lane * 4));
        s.x += q.x;
        s.y += q.y;
        s.z += q.z;
        s.w += q.w;
      }
      logit[4 * v] = s.x;
      logit[4 * v + 1] = s.y;
      logit[4 * v + 2] = s.z;
      logit[4 * v + 3] = s.w;
    }
    int id;
    float w;
    pr8_route_token(logit, a.bias, lane, a.mult, a.eps, id, w);
    if (lane < PR8_TOPK) {
      a.topk_ids[warp * PR8_TOPK + lane] = id;
      a.topk_w[warp * PR8_TOPK + lane] = w;
      s_ids[warp * PR8_TOPK + lane] = id;
    }
  }
  __syncthreads();
  if (tid == 0) pr8_st_release(a.cnt + 1, 1);
  const int lo = __ldg(a.lo);
  const int n_routes = a.m * PR8_TOPK;
  for (int r = tid; r < n_routes; r += blockDim.x) {
    const int e = (s_ids[r] - lo) & 255;
    if (e < a.nloc) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = s_cnt[tid];
    const int ni = (c + PR8_HT - 1) / PR8_HT;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    const int excl = incl - c;
    s_base[tid] = excl;
    int slot = 0, istart = 0, nitems = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      const int nj = __shfl_sync(0xffffffffu, ni, j);
      const bool before = cj > c || (cj == c && j < tid);
      slot += before;
      istart += before ? nj : 0;
      nitems += nj;
    }
    const int n = __popc(__ballot_sync(0xffffffffu, c > 0));
    if (c > 0) {
      a.meta[1 + slot] = tid;
      a.meta[1 + PR8_MAXE + slot] = excl;
      a.meta[1 + 2 * PR8_MAXE + slot] = c;
    }
    for (int k = 0; k < ni; ++k) a.items[istart + k] = ((k * PR8_HT) << 5) | slot;
    if (tid == 0) {
      a.meta[0] = n;
      a.meta[PR8_NITEMS] = nitems;
      a.meta[PR8_NWIDE] = 0;
    }
  }
  __syncthreads();
  for (int r = tid; r < n_routes; r += blockDim.x) {
    const int e = (s_ids[r] - lo) & 255;
    int p = -1;
    if (e < a.nloc) {
      p = s_base[e] + atomicAdd(&s_cur[e], 1);
      a.sorted_route[p] = r;
    }
    a.route_pos[r] = p;
  }
  if (tid == 0) a.cnt[0] = 0;  // every producer has counted in
}

__device__ __forceinline__ uint4 pr8_ldx(const bf16* p) {
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <int DP, int DX>
__global__ void __launch_bounds__(256, 2) pool_router8_kernel(const __grid_constant__ Pr8Args a) {
  if (blockIdx.x == PR8_CTAS) {
    pr8_route(a);
    return;
  }
  constexpr int RS = PR8_RSTEPS, PSTEPS = PR8_K / (4 * 64), PAIRS = PSTEPS / 2;
  __shared__ float2 rred[8][32];
  __shared__ float2 pred[4][64];
  __shared__ uint4 rsm[8][PR8_RSTEPS][32];  // each lane's own router steps
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  const int r = warp & 1, kq = warp >> 1;
  const int rb = blockIdx.x * 2 + r;
  const int rrb = blockIdx.x % (PR8_E / 8), part = blockIdx.x / (PR8_E / 8);
  const int rstep = part * (8 * RS) + warp * RS;
  const uint4* wrp = a.wr + ((size_t)rrb * PR8_RBSTEPS + rstep) * 32 + lane;
  const uint4* bp = a.pb + ((size_t)rb * (PR8_K / 64) + 2 * kq) * 32 + lane;
  const uint4* np = a.pn + ((size_t)rb * (PR8_K / 128) + kq) * 32 + lane;
  const bool xon = g < a.m;
  const bf16* xrow = a.x + (size_t)(xon ? g : 0) * a.ldx;
  const bf16* xrr = xrow + c * 8 + (rstep % (PR8_K / 32)) * 32;  // hi and lo steps read the same x
  const bf16* xpp = xrow + 128 * kq + c * 16;
  auto xoff = [](int s) { return (s >> 1) * 512 + (s & 1) * 64; };
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 lr[DP][2], nr[DP], xv[DX][2];
#pragma unroll
  for (int s = 0; s < RS; ++s)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&rsm[warp][s][lane]))), "l"(wrp + s * 32)
                 : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
  for (int p = 0; p < DP; ++p) {
    lr[p][0] = ldw<3, false>(bp + p * 256);
    lr[p][1] = ldw<3, false>(bp + p * 256 + 32);
    nr[p] = ldw<3, false>(np + p * 128);
  }
  const uint2 none = make_uint2(0xffffu, 0u);  // k 0xffff is in no warp's pairs (k >= PR8_K)
  const uint2* ep = a.pesc + (size_t)rb * a.pcap;
  uint2 ent = lane < a.pcap ? __ldg(ep + lane) : none;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  static_assert(DP <= PAIRS, "the router runs after the first DP pooler pairs");
#pragma unroll
  for (int s = 0; s < DX; ++s) {
    xv[s][0] = xon ? pr8_ldx(xpp + xoff(s)) : zero;
    xv[s][1] = xon ? pr8_ldx(xpp + xoff(s) + 8) : zero;
  }
  float dp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < PAIRS; ++p) {
    const uint4 l0 = lr[p % DP][0], l1 = lr[p % DP][1], nv = nr[p % DP];
    if (p + DP < PAIRS) {
      lr[p % DP][0] = ldw<3, false>(bp + (p + DP) * 256);
      lr[p % DP][1] = ldw<3, false>(bp + (p + DP) * 256 + 32);
      nr[p % DP] = ldw<3, false>(np + (p + DP) * 128);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int s = 2 * p + h;
      const uint4 bv = h ? l1 : l0;
      const uint4 xa = xv[s % DX][0], xc = xv[s % DX][1];
      if (s + DX < PSTEPS) {
        xv[s % DX][0] = xon ? pr8_ldx(xpp + xoff(s + DX)) : zero;
        xv[s % DX][1] = xon ? pr8_ldx(xpp + xoff(s + DX) + 8) : zero;
      }
      uint32_t w[8];
      dec8(bv.x, bv.y, h ? nv.z : nv.x, a.base4, w);
      dec8(bv.z, bv.w, h ? nv.w : nv.y, a.base4, w + 4);
      mma_x8<3>(dp, xa.x, xa.y, w[0], w[1]);
      mma_x8<3>(dp, xa.z, xa.w, w[2], w[3]);
      mma_x8<3>(dp, xc.x, xc.y, w[4], w[5]);
      mma_x8<3>(dp, xc.z, xc.w, w[6], w[7]);
    }
    if (p == DP - 1) {
      {
        uint4 xr[RS];
#pragma unroll
        for (int s = 0; s < RS; ++s) xr[s] = xon ? pr8_ldx(xrr + s * 32) : zero;
        float dr[4] = {0.f, 0.f, 0.f, 0.f};
        asm volatile("cp.async.wait_all;" ::: "memory");  // this lane's own copies
#pragma unroll
        for (int s = 0; s < RS; ++s) {
          const uint4 rw = rsm[warp][s][lane];
          mma_x8<3>(dr, xr[s].x, xr[s].y, rw.x, rw.y);
          mma_x8<3>(dr, xr[s].z, xr[s].w, rw.z, rw.w);
        }
        rred[warp][lane] = make_float2(dr[0], dr[1]);
      }
      __syncthreads();
      if (warp == 0) {
        float2 t = rred[0][lane];
#pragma unroll
        for (int q = 1; q < 8; ++q) {
          t.x += rred[q][lane].x;
          t.y += rred[q][lane].y;
        }
        if (xon) *reinterpret_cast<float2*>(a.ws + ((size_t)part * 8 + g) * PR8_E + rrb * 8 + 2 * c) = t;
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(a.cnt, 1);
      }
    }
  }
  for (int e = 0; e < a.pcap; e += 32) {
    if (e) ent = e + lane < a.pcap ? __ldg(ep + e + lane) : none;
    const int ek = (int)(ent.x & 0xffffu);
    unsigned mine = __ballot_sync(0xffffffffu, ek < PR8_K && ((ek >> 7) & 3) == kq);
    while (mine) {
      const int src = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
      const int er = (int)(ex >> 16);
      if (xon && c == er >> 1) {
        const float xf = __bfloat162float(xrow[ex & 0xffffu]);
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        if (er & 1)
          dp[1] = fmaf(xf, wv, fmaf(-xf, vv, dp[1]));
        else
          dp[0] = fmaf(xf, wv, fmaf(-xf, vv, dp[0]));
      }
    }
  }
  pred[kq][r * 32 + lane] = make_float2(dp[0], dp[1]);
  __syncthreads();
  if (threadIdx.x < 64) {
    const int i = threadIdx.x;
    float2 s = pred[0][i];
#pragma unroll
    for (int q = 1; q < 4; ++q) {
      s.x += pred[q][i].x;
      s.y += pred[q][i].y;
    }
    const int t = (i & 31) >> 2;
    if (t < a.m)
      *reinterpret_cast<__nv_bfloat162*>(a.pool + (size_t)t * PR8_N + (blockIdx.x * 2 + (i >> 5)) * 8 + 2 * (i & 3)) =
          __floats2bfloat162_rn(s.x, s.y);
  }
}
}  // namespace

void pool_router8(at::Tensor x, at::Tensor pb, at::Tensor pn, at::Tensor pesc, int64_t base4, at::Tensor wr,
                  at::Tensor pool, at::Tensor ws, at::Tensor cnt, at::Tensor p8_ready,
                  at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo, int64_t nloc,
                  at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos, double mult,
                  double eps) {
  const int m = (int)x.size(0);
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 && x.size(1) == PR8_K &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "pool_router8: bad x");
  TORCH_CHECK(pb.is_contiguous() && pb.numel() == (int64_t)PR8_N * PR8_K && pn.is_contiguous() &&
                  pn.numel() == (int64_t)PR8_N * PR8_K / 2 && pesc.is_contiguous() &&
                  pesc.scalar_type() == at::kInt && pesc.dim() == 3 && pesc.size(0) == PR8_N / 8 &&
                  pesc.size(2) == 2 && wr.is_contiguous() && wr.numel() == (int64_t)PR8_E * 2 * PR8_K,
              "pool_router8: bad weights");
  TORCH_CHECK(pool.is_contiguous() && pool.size(0) == m && pool.size(1) == PR8_N, "pool_router8: bad pooler output");
  TORCH_CHECK(ws.numel() >= PR8_PARTS * 8 * PR8_E && cnt.numel() >= 2 && bias.numel() == PR8_E &&
                  bias.scalar_type() == at::kFloat, "pool_router8: bad workspace or bias");
  TORCH_CHECK(p8_ready.scalar_type() == at::kInt && p8_ready.numel() > PR8_P8_READY, "pool_router8: bad p8 counters");
  TORCH_CHECK(topk_w.is_contiguous() && topk_ids.is_contiguous() && topk_w.numel() == m * PR8_TOPK &&
                  topk_ids.numel() == m * PR8_TOPK, "pool_router8: bad top-k outputs");
  TORCH_CHECK(nloc >= 1 && nloc <= PR8_MAXE && meta.numel() > PR8_NWIDE && sorted_route.numel() >= m * PR8_TOPK &&
                  route_pos.numel() >= m * PR8_TOPK, "pool_router8: bad route buffers");
  Pr8Args a;
  a.x = reinterpret_cast<const bf16*>(x.data_ptr());
  a.pb = reinterpret_cast<const uint4*>(pb.data_ptr());
  a.pn = reinterpret_cast<const uint4*>(pn.data_ptr());
  a.pesc = reinterpret_cast<const uint2*>(pesc.data_ptr());
  a.pcap = (int)pesc.size(1);
  a.base4 = (uint32_t)base4;
  a.wr = reinterpret_cast<const uint4*>(wr.data_ptr());
  a.pool = reinterpret_cast<bf16*>(pool.data_ptr());
  a.ws = ws.data_ptr<float>();
  a.cnt = cnt.data_ptr<int>();
  a.p8_ready = p8_ready.data_ptr<int>();
  a.bias = bias.data_ptr<float>();
  a.topk_w = topk_w.data_ptr<float>();
  a.topk_ids = topk_ids.data_ptr<int>();
  a.lo = lo.data_ptr<int>();
  a.meta = meta.data_ptr<int>();
  a.items = items.data_ptr<int>();
  a.sorted_route = sorted_route.data_ptr<int>();
  a.route_pos = route_pos.data_ptr<int>();
  a.m = m;
  a.ldx = (int)x.stride(0);
  a.nloc = (int)nloc;
  a.mult = (float)mult;
  a.eps = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(PR8_CTAS + 1);
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pool_router8_kernel<PR8_DP, 2>, a));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pre_expert(at::Tensor x, at::Tensor w, at::Tensor out, double eps, int64_t trigger) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == 4096 && x.is_contiguous() &&
              w.numel() == 4096 && w.is_contiguous() && out.is_contiguous() && out.sizes() == x.sizes(),
              "pre_expert: [T <= 8, 4096] contiguous BF16");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(x.size(0));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pre_expert_kernel, reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const bf16*>(w.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
                                    (float)eps, (int)trigger));
}

// t1026 orf: see orf_kernel. A programmatic dependent of the attention launch (or of tiny_l12_vcf under vcf).
void orf(at::Tensor x, at::Tensor w, at::Tensor out, int64_t grid) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(0) == 8 &&
                  x.size(1) == ORF_K && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "orf: x is one 8-token verify's attention output");
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.size(0) == 8 * ORF_RB && w.size(1) == ORF_K &&
                  w.is_contiguous() && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "orf: w is tiny_bf16's packed o");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) == 8 && out.size(1) == 8 * ORF_RB &&
                  out.stride(1) == 1 && out.stride(0) % 2 == 0,
              "orf: bad out");
  TORCH_CHECK(grid * ORF_RBMAX >= ORF_RB && grid <= ORF_RB, "orf: grid must cover the row blocks at <= 11 per CTA");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(ORF_THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, orf_kernel, reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const uint4*>(w.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), (int)x.stride(0), (int)out.stride(0)));
}

void tiny_l12(at::Tensor x, at::Tensor wb, at::Tensor wn, at::Tensor esc, int64_t base4, at::Tensor out) {
  constexpr int K = 8192, WR = 1, WK = 8;
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == K && x.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "tiny_l12: bad x");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == x.size(0) && out.stride(1) == 1 && out.stride(0) % 2 == 0,
              "tiny_l12: bad out");
  const int n = out.size(1);
  TORCH_CHECK(n % (8 * WR) == 0 && wb.is_contiguous() && wb.numel() == (int64_t)n * K && wn.is_contiguous() &&
                  wn.numel() == (int64_t)n * K / 2 && reinterpret_cast<uintptr_t>(wb.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(wn.data_ptr()) % 16 == 0,
              "tiny_l12: bad planes");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.dim() == 3 && esc.size(0) == n / 8 &&
                  esc.size(2) == 2,
              "tiny_l12: bad escapes");
  tiny_l12_kernel<K, WR, WK, 8, 2, 3><<<n / (8 * WR), WR * WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const uint4*>(wb.data_ptr()),
      reinterpret_cast<const uint4*>(wn.data_ptr()), reinterpret_cast<const uint2*>(esc.data_ptr()),
      (int)esc.size(1), (uint32_t)base4, reinterpret_cast<bf16*>(out.data_ptr()), (int)x.size(0),
      (int)x.stride(0), (int)out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _tiny_dispatch(bf16_keys, f32_keys):
    """The plan-index switch for each kernel family; a key is its launch template's arguments."""
    def switch(fn, launcher, keys):
        cases = "".join(f"    case {i}: {launcher}<{', '.join(map(str, k))}>(x, w, out); return;\n"
                        for i, k in enumerate(keys))
        return (f"void {fn}(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan) {{\n"
                f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"{fn}: unknown plan\");\n}}\n")
    return switch("tiny_bf16", "launch_bf16", bf16_keys) + switch("tiny_f32", "launch_f32", f32_keys)


TINY_MAX_M = 8
# t1026 orf: the v1s o projection on the SMs attn_verify_vcl leaves (2 KV heads x 16-CTA clusters, one CTA per SM);
# 0 restores tiny_bf16 there. orf_kernel takes at most 11 of the 1024 row blocks per CTA, so it needs 94 SMs.
ORF = 1
ORF_VCL_SMS = 32
ORF_MIN_GRID = 94
_TINY_PLANS = {
    ("pooler", 4096, 1): (2, 4, 16, 4, 3, 1),
    ("unpooler", UNPOOL_SLICE, 8): (1, 16, 8, 8, 3, 1),
    ("o", 8192, 8): (1, 4, 4, 1, 1, 9),  # c23: D 8 -> 4 (VS tod4, q577761449)  # 128-thread CTAs at <= 56 registers: all 1024 wait in one wave
    ("router", N_EXPERTS, 1): (2, 8, 1, 1),
}

PDL_TINY = {("unpooler", 8): 7, ("o", 8): 15}


def _tiny_key(layer, k, bucket, plan):
    """(extension function, launch template arguments) for one whole-row plan."""
    if layer == "router":
        r, wk, lp, minb = plan
        return "tiny_f32", (k, r, wk, bucket, lp, minb)
    return "tiny_bf16", (k,) + tuple(plan) + (PDL_TINY.get((layer, bucket), 1),)


def _tiny_pack(w, n):
    """Lossless step-major repack of W[:n] for tiny_bf16: [n/8][K/32][lane = 4*row + k/8 % 4][8],
    viewed as [n, K]. Element (row, k) moves; no value changes."""
    k = w.shape[1]
    return w[:n].reshape(n // 8, 8, k // 32, 4, 8).permute(0, 2, 1, 3, 4).contiguous().view(n, k)


def _tiny_lookup(state, layer, n, m):
    return state["tiny"].get((layer, n, 1 if m == 1 else TINY_MAX_M)) if m <= TINY_MAX_M else None


_SAB_DECL = r"""
void sab12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void mw12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void cps12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void gv12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void gv13(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void ost12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out);
"""
_SAB_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void pdl_wait_landed(uint32_t dep) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.eq.u32 p, %0, 0x7fbadbad;\n"
      "@p nanosleep.u32 1;\n"
      "griddepcontrol.wait;\n"
      "}\n" :: "r"(dep) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int MT>
__device__ __forceinline__ void wgmma_rs(float (&d)[MT / 2], const uint32_t* a, uint64_t b) {
  if constexpr (MT == 16) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, "
                 "p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  }
}
""" + _L12_DEC + r"""
template <int MT, int STAGES>
struct Sab {
  static constexpr int KU = 2, WB = 6144, XB = MT * 128, SB = KU * (WB + XB);
  static constexpr int FR = MT / 2;          // FP32 accumulators per thread
  static constexpr int SLOT = FR * 128 * 4;  // one warpgroup's FP32 set, bytes
  static constexpr int XCH = 3 * SLOT;       // warpgroup 1's sums, -x v' and x w sets
  static constexpr int SMEM = STAGES * SB + 1024 + XCH;
  static constexpr int THREADS = 9 * 32;
  static_assert(SB % 1024 == 0 && WB % 1024 == 0 && (MT == 16 || MT == 32), "sab: bad tile");
};

template <int MT, int STAGES>
__global__ void __launch_bounds__(Sab<MT, STAGES>::THREADS, 1)
sab_kernel(const __grid_constant__ CUtensorMap xm, const unsigned char* __restrict__ wp, int M, int KS,
           bf16* __restrict__ out, int ldo, const uint2* __restrict__ esc, int cap, uint32_t base4) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  using P = Sab<MT, STAGES>;
  constexpr int KU = P::KU, WB = P::WB, XB = P::XB, SB = P::SB, FR = P::FR;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * STAGES];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[STAGES]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, ns = KS / KU;
  const unsigned char* src = wp + (size_t)rb * KS * WB;
  if (tid == 256) asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8);  // every consumer warp frees the stage
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 256)
    for (int s = 0; s < STAGES && s < ns; ++s) {
      mbar_expect_tx(full0 + 8 * s, SB);
      bulk_load(sb + s * SB, src + (size_t)s * KU * WB, KU * WB, full0 + 8 * s);
    }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (warp == 8) {
    if (lane == 0)
      for (int i = 0; i < ns; ++i) {
        const int s = i % STAGES;
        if (i >= STAGES) {
          mbar_wait(empty0 + 8 * s, ((i / STAGES) - 1) & 1);
          mbar_expect_tx(full0 + 8 * s, SB);
          bulk_load(sb + s * SB, src + (size_t)i * KU * WB, KU * WB, full0 + 8 * s);
        }
#pragma unroll
        for (int u = 0; u < KU; ++u)
          tma_load_2d(sb + s * SB + KU * WB + u * XB, &xm, full0 + 8 * s, (KU * i + u) * 64, 0);
      }
    return;
  }
  const int wg = warp >> 2, wq = warp & 3, tw = tid & 127;
  const int g = lane >> 2, c = lane & 3;
  const uint2 none = make_uint2(0xffffu, 0u);
  const uint2* ep = esc + (size_t)(rb * 4 + wq) * cap;
  const uint2 ent = lane < cap ? __ldg(ep + lane) : none;
  float cv[FR], cw[FR];  // per accumulator: the sum of -x v' and of x w over its escapes
#pragma unroll
  for (int e = 0; e < FR; ++e) cv[e] = cw[e] = 0.f;
  float part[4][FR];  // one accumulator set per k16 step, so a stage's wgmmas do not wait on each other
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int e = 0; e < FR; ++e) part[a][e] = 0.f;
  auto escapes = [&](uint2 en, int kst, const unsigned char* xbx) {
    const int ek = (int)(en.x & 0xffffu);
    unsigned hit = __ballot_sync(0xffffffffu, ek >= kst && ek < kst + 64);
    while (hit) {
      const int srcl = __ffs(hit) - 1;
      hit &= hit - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, en.x, srcl), ey = __shfl_sync(0xffffffffu, en.y, srcl);
      const int er = (int)(ex >> 16), kc = (int)(ex & 0xffffu) - kst;
      if (g == (er & 7)) {
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        const int hh = (er & 8) ? 2 : 0;  // row g + 8: accumulators 4j + 2 + e, row g: 4j + e
#pragma unroll
        for (int j = 0; j < MT / 8; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tok = 8 * j + 2 * c + e;
            const float xv = __bfloat162float(
                *reinterpret_cast<const bf16*>(xbx + tok * 128 + ((((kc >> 3) ^ tok) & 7) << 4) + (kc & 7) * 2));
            if (hh) {
              cv[4 * j + 2 + e] = fmaf(-xv, vv, cv[4 * j + 2 + e]);
              cw[4 * j + 2 + e] = fmaf(xv, wv, cw[4 * j + 2 + e]);
            } else {
              cv[4 * j + e] = fmaf(-xv, vv, cv[4 * j + e]);
              cw[4 * j + e] = fmaf(xv, wv, cw[4 * j + e]);
            }
          }
      }
    }
  };
  uint32_t ab0[4][4], ab1[4][4];  // A fragments, stages alternate (wait_group 1 frees the older)
  auto stage = [&](int i, uint32_t (&ab)[4][4]) {
    const int s = i % STAGES;
    mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
    const unsigned char* st = sm_raw + (sb + s * SB - smem_u32(sm_raw));
    const unsigned char* un = st + wg * WB;
    const uint4 la = *reinterpret_cast<const uint4*>(un + 16 * tw);
    const uint4 lb = *reinterpret_cast<const uint4*>(un + 2048 + 16 * tw);
    const uint4 cq = *reinterpret_cast<const uint4*>(un + 4096 + 16 * tw);
    dec8(la.x, la.y, cq.x, base4, ab[0]);
    dec8(la.z, la.w, cq.y, base4, ab[1]);
    dec8(lb.x, lb.y, cq.z, base4, ab[2]);
    dec8(lb.z, lb.w, cq.w, base4, ab[3]);
#pragma unroll
    for (int a = 0; a < 4; ++a) reg_fence(part[a]);
    wg_fence();
    const uint32_t xb = sb + s * SB + KU * WB + wg * XB;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(part[kk], ab[kk], gmma_desc(xb + kk * 32));
    wg_commit();
    const int kst = (KU * i + wg) * 64;
    const unsigned char* xbx = st + KU * WB + wg * XB;
    escapes(ent, kst, xbx);
    for (int e0 = 32; e0 < cap; e0 += 32) escapes(e0 + lane < cap ? __ldg(ep + e0 + lane) : none, kst, xbx);
    wg_wait<1>();
    if (i > 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
    }
  };
  int i = 0;
  for (; i + 1 < ns; i += 2) {
    stage(i, ab0);
    stage(i + 1, ab1);
  }
  if (i < ns) stage(i, ab0);
  wg_wait<0>();
#pragma unroll
  for (int a = 0; a < 4; ++a) reg_fence(part[a]);
  float sum[FR];
#pragma unroll
  for (int e = 0; e < FR; ++e) sum[e] = (part[0][e] + part[1][e]) + (part[2][e] + part[3][e]);
  float4* xch = reinterpret_cast<float4*>(sm_raw + (sb + STAGES * SB - smem_u32(sm_raw)));
  if (wg == 1) {
#pragma unroll
    for (int q = 0; q < FR / 4; ++q) {
      xch[q * 128 + tw] = make_float4(sum[4 * q], sum[4 * q + 1], sum[4 * q + 2], sum[4 * q + 3]);
      xch[(FR / 4 + q) * 128 + tw] = make_float4(cv[4 * q], cv[4 * q + 1], cv[4 * q + 2], cv[4 * q + 3]);
      xch[(FR / 2 + q) * 128 + tw] = make_float4(cw[4 * q], cw[4 * q + 1], cw[4 * q + 2], cw[4 * q + 3]);
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (wg == 1) return;
#pragma unroll
  for (int q = 0; q < FR / 4; ++q) {
    const float4 s1 = xch[q * 128 + tw], v1 = xch[(FR / 4 + q) * 128 + tw], w1 = xch[(FR / 2 + q) * 128 + tw];
    const float s1a[4] = {s1.x, s1.y, s1.z, s1.w}, v1a[4] = {v1.x, v1.y, v1.z, v1.w}, w1a[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int e = 4 * q + r;
      sum[e] = ((sum[e] + s1a[r]) + (cv[e] + v1a[r])) + (cw[e] + w1a[r]);
    }
  }
#pragma unroll
  for (int j = 0; j < MT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = 8 * j + 2 * c + e;
        if (tok < M) out[(size_t)tok * ldo + rb * 64 + warp * 16 + g + 8 * h] = __float2bfloat16_rn(sum[4 * j + 2 * h + e]);
      }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

template <int MT, int STAGES>
void launch_sab(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Sab<MT, STAGES>;
  constexpr int smem = P::SMEM;
  static_assert(smem <= 227 * 1024 - 2 * STAGES * 8 - 64, "sab: smem");
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(sab_kernel<MT, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= MT && k % (64 * P::KU) == 0 && x.stride(1) == 1 &&
                  x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "sab: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * P::WB &&
                  out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n,
              "sab: bad w/out");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.dim() == 3 && esc.size(0) == n / 16 &&
                  esc.size(2) == 2 && esc.size(1) < 65536,
              "sab: bad escapes");
  CUtensorMap xm;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)MT};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "sab: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sab_kernel<MT, STAGES>, xm, reinterpret_cast<const unsigned char*>(wp.data_ptr()),
                                    m, k / 64, reinterpret_cast<bf16*>(out.data_ptr()), n,
                                    reinterpret_cast<const uint2*>(esc.data_ptr()), (int)esc.size(1), (uint32_t)base4));
}
}  // namespace
"""

def _mw_mma_src(n):
    """Four wgmma.m64n{n}k16 over one 64-k step (A: 16 registers, k16 fragment kk in a[4 kk..4 kk + 3]; B:
    the x box at descriptor b, 32 bytes on per kk), then wait for them, as one asm statement."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
                  f'{{{", ".join(f"%{nd + 4 * kk + i}" for i in range(4))}}}, %{nd + 16 + kk}, p, 1, 1, 0;\\n"\n'
                  for kk in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    ins = ", ".join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b + {2 * kk})' for kk in range(4)] + ['"r"(1)'])
    return (f"template <> __device__ __forceinline__ void mw_mma<{n}>(float (&d)[{nd}], const uint32_t* a, uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 20}, 0;\\nwgmma.fence.sync.aligned;\\n"\n'
            + ops +
            '               "wgmma.commit_group.sync.aligned;\\nwgmma.wait_group.sync.aligned 0;\\n}\\n"\n'
            f"               : {outs}\n"
            f"               : {ins}\n"
            '               : "memory");\n'
            "}\n")


_MID_CU = r"""
namespace {
template <int N>
__device__ __forceinline__ void mw_mma(float (&d)[N / 2], const uint32_t* a, uint64_t b);
""" + _mw_mma_src(16) + _mw_mma_src(32) + r"""
__device__ __forceinline__ uint4 ld_stream_hint(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void tma_load_2d_hint(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                                 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void mw_patch(uint32_t (&a)[16], uint32_t e) {
  const uint32_t reg = (e >> 17) & 15u, xr = (e & 0xffffu) << (16u * ((e >> 16) & 1u));
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) a[r] ^= xr;
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}

template <int BN, int WK, int Q>
struct Mw {
  static constexpr int NT = 128 * WK;                              // threads
  static constexpr int SB = BN * 128;                              // one x box [BN tokens][64 k], bytes
  static constexpr int WS = (Q * SB + 8 * Q + 1023) / 1024 * 1024;  // a warpgroup's x ring and its Q mbarriers
  static constexpr int RP = 68;                                    // partial tile row stride, floats
  static constexpr int RED = WK * BN * RP * 4;                     // the CTA's partial tiles [WK][BN][RP]
  static constexpr int SMEM = (WK * WS > RED ? WK * WS : RED) + 1024;
  static_assert((BN == 16 || BN == 32) && WK >= 1 && WK <= 4 && Q >= 1, "mw: bad plan");
};

template <int BN, int WK, int PF, int Q>
__global__ void __launch_bounds__(128 * WK, 1)
mw_kernel(const __grid_constant__ CUtensorMap xm, const uint4* __restrict__ w, const uint32_t* __restrict__ esc,
          bf16* __restrict__ out, int m, int n, int k, int S, uint32_t base4) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  using P = Mw<BN, WK, Q>;
  constexpr int SB = P::SB, RP = P::RP;
  extern __shared__ unsigned char sm_raw[];
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const uint32_t base0 = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const uint32_t xs = base0 + wg * P::WS, full = xs + Q * SB;
  const int rank = blockIdx.x % S, rb = blockIdx.x / S, mt = blockIdx.y;
  const int ks = k / 64, parts = S * WK, part = rank * WK + wg;
  const int kb0 = ks * part / parts, nkb = ks * (part + 1) / parts - kb0;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
  if ((tid & 127) == 0) {
    for (int s = 0; s < Q; ++s) mbar_init(full + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto loadx = [&](int i) {
    if ((tid & 127) == 0 && i < nkb) {
      const int s = i % Q;
      mbar_expect_tx(full + 8 * s, SB);
      tma_load_2d_hint(xs + s * SB, &xm, full + 8 * s, (kb0 + i) * 64, mt * BN, px);
    }
  };
  const uint32_t* el = esc + ((size_t)(rb * parts + part) * 4 + warp) * 64;
  const uint32_t e0 = __ldg(el + lane), e1 = __ldg(el + 32 + lane);
  uint32_t nxt = __shfl_sync(0xffffffffu, e0, 0);
  int ep = 0;
  const uint4* wsrc = w + ((size_t)rb * ks + kb0) * 384 + warp * 32 + lane;
  uint4 raw[PF][3];
  auto load = [&](uint4 (&r)[3], int i) {
    if (i < nkb) {
#pragma unroll
      for (int l = 0; l < 3; ++l) r[l] = ld_stream_hint(wsrc + (size_t)i * 384 + 128 * l, pw);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) load(raw[p], p);
  {
    uint32_t dep = e0 ^ e1;
#pragma unroll
    for (int p = 0; p < PF; ++p)
      if (p < nkb) dep ^= raw[p][0].x ^ raw[p][1].x ^ raw[p][2].x;
    pdl_wait_landed(dep);
  }
#pragma unroll
  for (int s = 0; s < Q; ++s) loadx(s);
  float acc[BN / 2];
#pragma unroll
  for (int e = 0; e < BN / 2; ++e) acc[e] = 0.f;
#pragma unroll 1
  for (int ib = 0; ib < nkb; ib += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int i = ib + p;
      if (i >= nkb) break;
      uint32_t a[16];
      dec8(raw[p][0].x, raw[p][0].y, raw[p][2].x, base4, a);
      dec8(raw[p][0].z, raw[p][0].w, raw[p][2].y, base4, a + 4);
      dec8(raw[p][1].x, raw[p][1].y, raw[p][2].z, base4, a + 8);
      dec8(raw[p][1].z, raw[p][1].w, raw[p][2].w, base4, a + 12);
      load(raw[p], i + PF);
      while ((nxt >> 26) == (uint32_t)i) {  // warp-uniform: nxt is one lane's slot
        if (lane == (int)((nxt >> 21) & 31u)) mw_patch(a, nxt);
        ++ep;
        nxt = __shfl_sync(0xffffffffu, ep < 32 ? e0 : e1, ep & 31);
        if (ep >= 64) nxt = 0xffffffffu;
      }
      const int s = i % Q;
      mbar_wait(full + 8 * s, (i / Q) & 1);
      reg_fence(acc);
      mw_mma<BN>(acc, a, gmma_desc(xs + s * SB));
      reg_fence(acc);
      loadx(i + Q);
    }
  }
  __syncthreads();
  if ((tid & 127) == 0)
    for (int s = 0; s < Q; ++s) asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(full + 8 * s) : "memory");
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm_raw + (base0 - smem_u32(sm_raw)));
  const int row = warp * 16 + (lane >> 2), tc = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < BN / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) red[(wg * BN + 8 * j + tc + e) * RP + row + 8 * h] = acc[4 * j + 2 * h + e];
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  for (int q = tid + rank * P::NT; q < BN * 16; q += P::NT * S) {
    const int tok = q >> 4, r4 = (q & 15) * 4;
    if (mt * BN + tok >= m) continue;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int pp = 0; pp < S * WK; ++pp) {
      uint32_t src = base0 + (((pp % WK) * BN + tok) * RP + r4) * 4;
      if (S > 1) src = mapa(src, pp / WK);
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(src) : "memory");
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);
    *reinterpret_cast<uint2*>(out + (size_t)(mt * BN + tok) * n + rb * 64 + r4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
  if (S > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

template <int BN, int WK, int PF, int Q>
void launch_mw(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out,
               int splits) {
  using P = Mw<BN, WK, Q>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(mw_kernel<BN, WK, PF, Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1), parts = splits * WK;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % 64 == 0 && x.stride(1) == 1 && x.stride(0) == k &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "mw: bad x");
  TORCH_CHECK(splits >= 1 && splits <= 8 && k / 64 >= parts && (k / 64 + parts - 1) / parts <= 63, "mw: bad splits");
  TORCH_CHECK(n % 64 == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * 6144 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / 16 * parts * 64,
              "mw: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "mw: bad out");
  CUtensorMap xm;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)BN};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "mw: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * splits, (m + BN - 1) / BN);
  cfg.blockDim = dim3(P::NT);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = splits;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = splits > 1 ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mw_kernel<BN, WK, PF, Q>, xm, reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, n, k, splits, (uint32_t)base4));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cps_patch(uint32_t (&a)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 15u, xr = (e & 0x7fu) << (8u + 16u * ((e >> 7) & 1u));
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) a[r] ^= xr;
}

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
struct Cps {
  static constexpr int NW = WR * WK, NT = NW * 32, K = WK * KU * 64;
  static constexpr int RING = CP * NW * 1536;            // the weight ring [CP][NW][3 pieces][32 lanes] x 16 B
  static constexpr int SMEM = RING + (WK > 1 ? NW * MT * 512 : 0);  // + the partials [NW][MT][32 lanes] float4
  static_assert(MT >= 1 && MT <= 4 && CP >= 1 && ST >= 1 && KU % ST == 0 && KU >= CP, "cps12: bad plan");
};

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
__global__ void __launch_bounds__(Cps<MT, WR, WK, KU, ST, CP, XIN>::NT, 2)
cps12_kernel(const int4* __restrict__ wp, const bf16* x, bf16* __restrict__ out, const uint32_t* __restrict__ esc, int m,
             int n, uint32_t base4) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  using P = Cps<MT, WR, WK, KU, ST, CP, XIN>;
  constexpr int NW = P::NW, K = P::K;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const uint32_t ring = smem_u32(sm_raw);
  float4* part = reinterpret_cast<float4*>(sm_raw + P::RING);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;                   // this warp's slot in every step of the stream
  const int4* wq = wp + (size_t)gw * 96 + lane;
  const size_t sstride = (size_t)gridDim.x * NW * 96;      // int4 per step of the stream
  const bf16* x0 = x + (size_t)wk * KU * 64 + (lane & 3) * 16;
  const uint32_t my_e = __ldg(esc + (size_t)gw * 32 + lane);
  auto stage = [&](int slot, int si) {
    if (si < KU) {
#pragma unroll
      for (int l = 0; l < 3; ++l)
        cp_async16(ring + (((slot * NW + warp) * 3 + l) * 32 + lane) * 16, wq + (size_t)si * sstride + l * 32);
    }
    cp_async_commit();
  };
  auto loadx = [&](uint4 (&v)[MT][2], int s) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const bf16* xp = x0 + (size_t)min(t * 8 + (lane >> 2), m - 1) * K + s * 64;
      v[t][0] = ld_x(xp);
      v[t][1] = ld_x(xp + 8);
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage(q, q);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  uint4 xv[ST][MT][2];
  if constexpr (!XIN) {
#pragma unroll
    for (int s = 0; s < ST; ++s) loadx(xv[s], s);
  }
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[t][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint4 xs[MT][2];
      if constexpr (XIN) loadx(xs, si);
      cp_async_wait<CP - 1>();
      uint4 w[3];
#pragma unroll
      for (int l = 0; l < 3; ++l) w[l] = ld_shared_v4(ring + ((((si % CP) * NW + warp) * 3 + l) * 32 + lane) * 16);
      uint32_t a[16];
      dec8(w[0].x, w[0].y, w[2].x, base4, a);
      dec8(w[0].z, w[0].w, w[2].y, base4, a + 4);
      dec8(w[1].x, w[1].y, w[2].z, base4, a + 8);
      dec8(w[1].z, w[1].w, w[2].w, base4, a + 12);
      stage(si % CP, si + CP);
      if constexpr (!XIN) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          xs[t][0] = xv[s][t][0];
          xs[t][1] = xv[s][t][1];
        }
      }
      while ((nxt >> 18) == (uint32_t)si) {  // warp-uniform: nxt is one lane's slot
        if (lane == (int)((nxt >> 13) & 31u)) cps_patch(a, nxt);
        ++ep;
        nxt = __shfl_sync(0xffffffffu, my_e, ep & 31);
        if (ep >= 32) nxt = 0xffffffffu;
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        mma16816(acc[t], a[0], a[1], a[2], a[3], xs[t][0].x, xs[t][0].y);
        mma16816(acc[t], a[4], a[5], a[6], a[7], xs[t][0].z, xs[t][0].w);
        mma16816(acc[t], a[8], a[9], a[10], a[11], xs[t][1].x, xs[t][1].y);
        mma16816(acc[t], a[12], a[13], a[14], a[15], xs[t][1].z, xs[t][1].w);
      }
      if constexpr (!XIN) {
        if (si + ST < KU) loadx(xv[s], si + ST);  // s111: deferred past the MMAs; results needed ST steps later
      }
    }
  }
  cp_async_wait<0>();
  const int row0 = blockIdx.x * WR * 16;
  if constexpr (WK == 1) {
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 8 * t + 2 * (lane & 3) + (c & 1);
        if (tok < m) out[(size_t)tok * n + row0 + (warp % WR) * 16 + (lane >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(acc[t][c]);
      }
  } else {
#pragma unroll
    for (int t = 0; t < MT; ++t) part[(warp * MT + t) * 32 + lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    __syncthreads();
    constexpr int NI = WR * MT * 32;  // float4 slots of one K range: (wr MT + t) 32 + lane
    for (int idx = tid; idx < NI; idx += P::NT) {
      float4 v = part[idx];
      for (int p = 1; p < WK; ++p) {
        const float4 u = part[p * NI + idx];
        v.x += u.x;
        v.y += u.y;
        v.z += u.z;
        v.w += u.w;
      }
      const float vv[4] = {v.x, v.y, v.z, v.w};
      const int ln = idx & 31, t = (idx >> 5) % MT, tile = (idx >> 5) / MT;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 8 * t + 2 * (ln & 3) + (c & 1);
        if (tok < m) out[(size_t)tok * n + row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(vv[c]);
      }
    }
  }
}

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
void launch_cps(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Cps<MT, WR, WK, KU, ST, CP, XIN>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(cps12_kernel<MT, WR, WK, KU, ST, CP, XIN>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * MT && x.size(1) == P::K && x.stride(1) == 1 &&
                  x.stride(0) == P::K && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "cps12: bad x");
  TORCH_CHECK(n % (16 * WR) == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * P::K / 1024 * 1536 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / 16 * WK * 32,
              "cps12: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n,
              "cps12: bad out");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / (16 * WR));
  cfg.blockDim = dim3(P::NT);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cps12_kernel<MT, WR, WK, KU, ST, CP, XIN>,
                                    reinterpret_cast<const int4*>(wp.data_ptr()),
                                    reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()), m, n, (uint32_t)base4));
}
}  // namespace
"""


def _mid_dispatch(mw_keys, cps_keys):
    """The plan-index switches over mw keys (BN, WK, PF, Q, S) and cps12_kernel keys (MT, WR, WK, KU, ST, CP, XIN)."""
    mcases = "".join(f"    case {i}: launch_mw<{', '.join(map(str, k[:4]))}>(x, wp, esc, base4, out, {k[4]}); return;\n"
                     for i, k in enumerate(mw_keys))
    ccases = "".join(f"    case {i}: launch_cps<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                     for i, k in enumerate(cps_keys))
    return ("void mw12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{mcases}  }}\n  TORCH_CHECK(false, \"mw12: unknown plan\");\n}}\n"
            "void cps12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{ccases}  }}\n  TORCH_CHECK(false, \"cps12: unknown plan\");\n}}\n")


_GV_CU = r"""
namespace {
__device__ __forceinline__ uint4 gv_ld_w(const uint4* p) {
  uint4 v;
  uint64_t pol;  // the weights stream through once per call: L2 evict-first (v71-evict)
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 gv_ld_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t gv_ld_esc(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void gv_st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c,
                                               float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void gv_mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}

template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
gv_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wp, const uint32_t* __restrict__ esc, uint32_t base4,
          bf16* __restrict__ out, int m, int ldx, int ldo) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NW = WR * WK, NT = NW * 32;
  constexpr int NI = WR * MT * 32;  // the CTA's float4 output slots (row tile wr, token tile j, lane)
  constexpr int OWN = NI / S;       // the slots each cluster rank reduces and stores
  static_assert(K == S * WK * KU * 64 && KU % ST == 0 && NI % S == 0 && MT >= 1 && MT <= 4 && S <= 8,
                "gv: bad plan");
  __shared__ __align__(16) float4 red[WK * NI];  // S == 1: [wk][slot]; S > 1: [rank * WK + wk][owned slot]
  __shared__ __align__(8) uint64_t red_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? (int)blockIdx.y : 0;
  const uint32_t bar = smem_u32(&red_bar);
  if constexpr (S > 1) {
    if (tid == 0) {
      mbar_init(bar, 1);
      mbar_expect_tx(bar, (S - 1) * WK * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
  const int gw = ((int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x) * NW + warp;
  const size_t sstr = (size_t)gridDim.x * S * NW * 96;  // uint4s between consecutive k steps
  const uint4* wq = wp + (size_t)gw * 96 + lane;
  const int k0 = ((int)blockIdx.y * WK + wk) * KU * 64 + (lane & 3) * 16;
  const bf16* xr[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) xr[j] = x + (size_t)min(8 * j + (lane >> 2), m - 1) * ldx + k0;
  uint4 w[ST][3];
#pragma unroll
  for (int s = 0; s < ST; ++s)
#pragma unroll
    for (int l = 0; l < 3; ++l) w[s][l] = gv_ld_w(wq + s * sstr + l * 32);
  const uint32_t my_e = gv_ld_esc(esc + (size_t)gw * 32 + lane);
  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);  // the warp's next escape (k step 0x3fff: none)
  int ep = 0;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      const uint4 u0 = w[s][0], u1 = w[s][1], u2 = w[s][2];
      uint4 xa[MT], xb[MT];  // step si's B registers
      auto load_x = [&]() {
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          xa[j] = gv_ld_x(xr[j] + si * 64);
          xb[j] = gv_ld_x(xr[j] + si * 64 + 8);
        }
      };
      if constexpr (XB) load_x();
      if (si + ST < KU) {
#pragma unroll
        for (int l = 0; l < 3; ++l) w[s][l] = gv_ld_w(wq + (si + ST) * sstr + l * 32);
      }
      if constexpr (!XB) load_x();
      uint32_t a[16];
      dec8(u0.x, u0.y, u2.x, base4, a);
      dec8(u0.z, u0.w, u2.y, base4, a + 4);
      dec8(u1.x, u1.y, u2.z, base4, a + 8);
      dec8(u1.z, u1.w, u2.w, base4, a + 12);
      while ((nxt >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
        if (lane == (int)((nxt >> 13) & 31u)) {
          const uint32_t reg = (nxt >> 8) & 31u, flip = (nxt & 0x7fu) << (8 + 16 * ((nxt >> 7) & 1u));
#pragma unroll
          for (int r = 0; r < 16; ++r)
            if (reg == (uint32_t)r) a[r] ^= flip;
        }
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xffffffffu;
      }
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        mma16816(acc[j], a[0], a[1], a[2], a[3], xa[j].x, xa[j].y);
        mma16816(acc[j], a[4], a[5], a[6], a[7], xa[j].z, xa[j].w);
        mma16816(acc[j], a[8], a[9], a[10], a[11], xb[j].x, xb[j].y);
        mma16816(acc[j], a[12], a[13], a[14], a[15], xb[j].z, xb[j].w);
      }
    }
  }
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
      red[wk * NI + (wr * MT + j) * 32 + lane] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    __syncthreads();
  } else {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has armed its red_bar
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int slot = (wr * MT + j) * 32 + lane, dst = slot / OWN;
      float4* at = &red[(rank * WK + wk) * OWN + slot % OWN];
      if (dst == rank)
        *at = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
      else
        gv_st_async_v4(mapa(smem_u32(at), dst), mapa(bar, dst), acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
    __syncthreads();
    gv_mbar_wait_cluster(bar, 0);
  }
  for (int idx = tid; idx < OWN; idx += NT) {
    float4 v = red[idx];
#pragma unroll
    for (int p = 1; p < S * WK; ++p) {
      const float4 u = red[p * OWN + idx];
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    const int q = rank * OWN + idx, ln = q & 31, j = (q >> 5) % MT, tile = q / (32 * MT);
    const int tok = 8 * j + 2 * (ln & 3), row = ((int)blockIdx.x * WR + tile) * 16 + (ln >> 2);
    if (tok < m) {
      out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB>
void launch_gv(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  const int m = (int)x.size(0), n = (int)out.size(1), gx = n / (16 * WR);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * MT && x.size(1) == K && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "gv: bad x");
  TORCH_CHECK(n % (16 * WR) == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * K * 3 / 2 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0, "gv: bad w");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.numel() == (int64_t)gx * S * WR * WK * 32,
              "gv: bad esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1, "gv: bad out");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gx, S);
  cfg.blockDim = dim3(WR * WK * 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gv_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB>,
                                    reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()), (uint32_t)base4,
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, (int)x.stride(0), (int)out.stride(0)));
}

constexpr int OST_NT = 256;
constexpr int OST_UNIT = 1536;              // bytes of one (16-row tile, 64-k step) unit
constexpr int OST_SMEM = 8 * 8 * OST_UNIT;  // 8 warps x 8 units
constexpr int OST_ESC = 32;                 // escape entries per warp: q << 18 | lane << 13 | reg << 8 | half << 7 | xor
constexpr int OST_K = 1024;

__device__ __forceinline__ uint4 ost_ld_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ost_ld_x_ca(const void* p) {
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <int MT>
__global__ void __launch_bounds__(OST_NT, 1)
ost_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wp, const uint32_t* __restrict__ esc, uint32_t base4,
           bf16* __restrict__ out, int m, int ldo) {
  extern __shared__ __align__(128) uint4 ost_w[];
  __shared__ __align__(8) uint64_t ost_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t bar = smem_u32(&ost_bar), sw = smem_u32(ost_w);
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    mbar_expect_tx(bar, OST_SMEM);
    const char* src = reinterpret_cast<const char*>(wp) + (size_t)blockIdx.x * OST_SMEM;
#pragma unroll
    for (int i = 0; i < 8; ++i) bulk_load(sw + i * (OST_SMEM / 8), src + i * (OST_SMEM / 8), OST_SMEM / 8, bar);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint32_t my_e = gv_ld_esc(esc + ((size_t)blockIdx.x * 8 + warp) * OST_ESC + lane);
  pdl_wait_landed(my_e);
  const bf16* xk = x + (size_t)warp * 128 + (lane & 3) * 16;
  uint4 xv[2][MT][2];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const bf16* xr = xk + (size_t)min(8 * j + (lane >> 2), m - 1) * OST_K;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      if constexpr (MT == 4) {
        xv[ks][j][0] = ost_ld_x_ca(xr + ks * 64);
        xv[ks][j][1] = ost_ld_x_ca(xr + ks * 64 + 8);
      } else {
        xv[ks][j][0] = ost_ld_x(xr + ks * 64);
        xv[ks][j][1] = ost_ld_x(xr + ks * 64 + 8);
      }
    }
  }
  __syncthreads();  // the mbarrier's init is visible to every waiting thread
  mbar_wait(bar, 0);
  float acc[4][MT][4];
#pragma unroll
  for (int rt = 0; rt < 4; ++rt)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[rt][j][e] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);  // the warp's next escape (unit 0x3fff: none)
  int ep = 0;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
      const int q = ks * 4 + rt;
      const uint4* u = ost_w + (warp * 8 + q) * (OST_UNIT / 16) + lane;
      const uint4 u0 = u[0], u1 = u[32], u2 = u[64];
      uint32_t a[16];
      dec8(u0.x, u0.y, u2.x, base4, a);
      dec8(u0.z, u0.w, u2.y, base4, a + 4);
      dec8(u1.x, u1.y, u2.z, base4, a + 8);
      dec8(u1.z, u1.w, u2.w, base4, a + 12);
      while (ep < OST_ESC && (nxt >> 18) == (uint32_t)q) {  // t-1025 oesc; warp-uniform: nxt from one lane
        if (lane == (int)((nxt >> 13) & 31u)) {
          const uint32_t reg = (nxt >> 8) & 31u, flip = (nxt & 0x7fu) << (8 + 16 * ((nxt >> 7) & 1u));
#pragma unroll
          for (int r = 0; r < 16; ++r)
            if (reg == (uint32_t)r) a[r] ^= flip;
        }
        ++ep;
        nxt = ep < OST_ESC ? __shfl_sync(0xffffffffu, my_e, ep) : 0xffffffffu;
      }
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        mma16816(acc[rt][j], a[0], a[1], a[2], a[3], xv[ks][j][0].x, xv[ks][j][0].y);
        mma16816(acc[rt][j], a[4], a[5], a[6], a[7], xv[ks][j][0].z, xv[ks][j][0].w);
        mma16816(acc[rt][j], a[8], a[9], a[10], a[11], xv[ks][j][1].x, xv[ks][j][1].y);
        mma16816(acc[rt][j], a[12], a[13], a[14], a[15], xv[ks][j][1].z, xv[ks][j][1].w);
      }
    }
  }
  __syncthreads();  // every warp has read its weights: the partials reuse their shared memory
  float4* red = reinterpret_cast<float4*>(ost_w);
#pragma unroll
  for (int rt = 0; rt < 4; ++rt)
#pragma unroll
    for (int j = 0; j < MT; ++j)
      red[warp * 128 * MT + (rt * MT + j) * 32 + lane] =
          make_float4(acc[rt][j][0], acc[rt][j][1], acc[rt][j][2], acc[rt][j][3]);
  __syncthreads();
#pragma unroll
  for (int s = tid; s < 128 * MT; s += OST_NT) {
    float4 v = red[s];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float4 o = red[w * 128 * MT + s];
      v.x += o.x;
      v.y += o.y;
      v.z += o.z;
      v.w += o.w;
    }
    const int rt = s / (32 * MT), j = (s >> 5) % MT;
    const int tok = 8 * j + 2 * (lane & 3), row = (int)blockIdx.x * 64 + rt * 16 + (lane >> 2);
    if (tok < m) {
      out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}
}  // namespace

void ost12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out) {
  const int m = (int)x.size(0), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == OST_K && m >= 1 && m <= 32 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "ost: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * OST_K * 3 / 2 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0, "ost: bad w");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.numel() == (int64_t)(n / 64) * 8 * OST_ESC,
              "ost: bad esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1, "ost: bad out");
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(ost_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, OST_SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(ost_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, OST_SMEM));
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);
  cfg.blockDim = dim3(OST_NT);
  cfg.dynamicSmemBytes = OST_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  void (*kern)(const bf16*, const uint4*, const uint32_t*, uint32_t, bf16*, int, int) =
      m <= 16 ? ost_kernel<2> : ost_kernel<4>;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()), (uint32_t)base4,
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, (int)out.stride(0)));
}
"""

_GV13_CU = r"""
namespace {
template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB, int RT, int CP, int DEF, int FX>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
gv13_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wp, const uint32_t* __restrict__ esc, uint32_t base4,
            bf16* __restrict__ out, int m, int ldx, int ldo) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NW = WR * WK, NT = NW * 32;
  constexpr int WP = WR * RT, NP = WP * WK;  // the CTA's row tiles and warp slots
  constexpr int NI = WP * MT * 32;           // its float4 output slots (row tile, token tile j, lane)
  constexpr int OWN = NI / S;                // the slots each cluster rank reduces and stores
  constexpr int XBE = XB >= 3 ? (FX ? 3 : XB - 3) : XB;
  static_assert(K == S * WK * KU * 64 && KU % ST == 0 && NI % S == 0 && MT >= 1 && MT <= 4 && S <= 8 && RT >= 1 &&
                    RT <= 2 && CP == 0 && (!DEF || KU < 32) && (XB < 3 || (RT == 1 && !DEF)) && (!FX || XBE != 2),
                "gv13: bad plan");
  __shared__ __align__(16) float4 red[WK * NI];  // S == 1: [wk][slot]; S > 1: [rank * WK + wk][owned slot]
  __shared__ __align__(8) uint64_t red_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? (int)blockIdx.y : 0;
  const uint32_t bar = smem_u32(&red_bar);
  if constexpr (S > 1) {
    if (tid == 0) {
      mbar_init(bar, 1);
      mbar_expect_tx(bar, (S - 1) * WK * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
  const int gw = ((int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x) * NP + WP * wk + RT * wr;  // slot of r = 0
  const size_t sstr = (size_t)gridDim.x * S * NP * 96;  // uint4s between consecutive k steps
  const uint4* wq = wp + (size_t)gw * 96 + lane;        // slot r's unit at + 96 r
  const int k0 = ((int)blockIdx.y * WK + wk) * KU * 64 + (lane & 3) * 16;
  const bf16* xr[MT];
  const bf16* const xf = x + (size_t)(lane >> 2) * K + k0;  // FX: token g's row, token 8 j + g at + 8 j K
  if constexpr (!FX) {
#pragma unroll
    for (int j = 0; j < MT; ++j) xr[j] = x + (size_t)min(8 * j + (lane >> 2), m - 1) * ldx + k0;
  }
  uint4 w[ST][RT][3];
#pragma unroll
  for (int s = 0; s < ST; ++s)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int l = 0; l < 3; ++l) w[s][r][l] = gv_ld_w(wq + s * sstr + r * 96 + l * 32);
  uint4 xna[MT], xnb[MT];  // XB 2: the next k step's B registers
  if constexpr (XBE == 2) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      xna[j] = gv_ld_x(xr[j]);
      xnb[j] = gv_ld_x(xr[j] + 8);
    }
  }
  auto x_at = [&](int si, int j) -> const bf16* {
    if constexpr (FX)
      return xf + si * 64 + j * 8 * K;
    else
      return xr[j] + si * 64;
  };
  uint4 xra[MT], xrb[MT];  // XB 3: the next k step's B registers, each token tile's pair refilled after its MMAs
  if constexpr (XBE == 3) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      xra[j] = gv_ld_x(x_at(0, j));
      xrb[j] = gv_ld_x(x_at(0, j) + 8);
    }
  }
  uint32_t my_e[RT], nxt[RT];  // nxt: slot r's next escape (k step 0x3fff, DEF 0x3f: none)
  int ep[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) my_e[r] = gv_ld_esc(esc + (size_t)(gw + r) * 32 + lane);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][j][e] = 0.f;
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    nxt[r] = DEF ? 0u : __shfl_sync(0xffffffffu, my_e[r], 0);  // DEF: read after step 0's MMAs
    ep[r] = 0;
  }
#pragma unroll (DEF ? KU : 1)
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint4 u[RT][3];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int l = 0; l < 3; ++l) u[r][l] = w[s][r][l];
      uint4 xa[MT], xb[MT];  // step si's B registers
      auto load_x = [&]() {
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          xa[j] = gv_ld_x(x_at(si, j));
          xb[j] = gv_ld_x(x_at(si, j) + 8);
        }
      };
      if constexpr (XBE == 1) load_x();
      if (si + ST < KU) {
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int l = 0; l < 3; ++l) w[s][r][l] = gv_ld_w(wq + (si + ST) * sstr + r * 96 + l * 32);
      }
      if constexpr (XBE == 0) load_x();
      if constexpr (XBE == 2) {
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          xa[j] = xna[j];
          xb[j] = xnb[j];
        }
        if (si + 1 < KU) {
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            xna[j] = gv_ld_x(xr[j] + (si + 1) * 64);
            xnb[j] = gv_ld_x(xr[j] + (si + 1) * 64 + 8);
          }
        }
      }
      if constexpr (XBE == 3) {
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          xa[j] = xra[j];
          xb[j] = xrb[j];
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t a[16];
        dec8(u[r][0].x, u[r][0].y, u[r][2].x, base4, a);
        dec8(u[r][0].z, u[r][0].w, u[r][2].y, base4, a + 4);
        dec8(u[r][1].x, u[r][1].y, u[r][2].z, base4, a + 8);
        dec8(u[r][1].z, u[r][1].w, u[r][2].w, base4, a + 12);
        if constexpr (!DEF) {
          while ((nxt[r] >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
            if (lane == (int)((nxt[r] >> 13) & 31u)) {
              const uint32_t reg = (nxt[r] >> 8) & 31u, flip = (nxt[r] & 0x7fu) << (8 + 16 * ((nxt[r] >> 7) & 1u));
#pragma unroll
              for (int q = 0; q < 16; ++q)
                if (reg == (uint32_t)q) a[q] ^= flip;
            }
            ++ep[r];
            nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
          }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma16816(acc[r][j], a[0], a[1], a[2], a[3], xa[j].x, xa[j].y);
          mma16816(acc[r][j], a[4], a[5], a[6], a[7], xa[j].z, xa[j].w);
          mma16816(acc[r][j], a[8], a[9], a[10], a[11], xb[j].x, xb[j].y);
          mma16816(acc[r][j], a[12], a[13], a[14], a[15], xb[j].z, xb[j].w);
          if constexpr (XBE == 3) {
            if (si + 1 < KU) {
              xra[j] = gv_ld_x(x_at(si + 1, j));
              xrb[j] = gv_ld_x(x_at(si + 1, j) + 8);
            }
          }
        }
        if constexpr (DEF) {
          if (si == 0) nxt[r] = __shfl_sync(0xffffffffu, my_e[r], 0);
          while ((nxt[r] >> 26) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
            const uint32_t e = nxt[r], v = (e >> 16) & 31u, el = (e >> 21) & 31u;
            const uint32_t wb = e & 0xffffu, vb = (wb & 0x80ffu) | ((base4 & 0xffu) << 8);
            const float d = (lane >> 2) == (int)(el >> 2) ? __uint_as_float(wb << 16) - __uint_as_float(vb << 16) : 0.f;
            const float d0 = (v & 2u) ? 0.f : d, d1 = (v & 2u) ? d : 0.f;  // row g or g + 8 of the tile
            const uint32_t kk = (v >> 3) * 4 + ((v >> 2) & 1u) * 2 + (v & 1u);  // k - 16 (lane % 4) of the B lane
            const int src = 8 * (lane & 3) + (int)(el & 3u);                     // B lane of token 8 j + 2 (lane % 4)
#pragma unroll
            for (int j = 0; j < MT; ++j) {
              const uint4 h = kk < 8 ? xa[j] : xb[j];
              const uint32_t q = (kk >> 1) & 3u, pair = q == 0 ? h.x : q == 1 ? h.y : q == 2 ? h.z : h.w;
              const uint32_t p0 = __shfl_sync(0xffffffffu, pair, src), p1 = __shfl_sync(0xffffffffu, pair, src + 4);
              const float x0 = __uint_as_float((kk & 1u) ? p0 & 0xffff0000u : p0 << 16);
              const float x1 = __uint_as_float((kk & 1u) ? p1 & 0xffff0000u : p1 << 16);
              acc[r][j][0] = fmaf(x0, d0, acc[r][j][0]);
              acc[r][j][1] = fmaf(x1, d0, acc[r][j][1]);
              acc[r][j][2] = fmaf(x0, d1, acc[r][j][2]);
              acc[r][j][3] = fmaf(x1, d1, acc[r][j][3]);
            }
            ++ep[r];
            nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
          }
        }
      }
    }
  }
  if constexpr (S == 1) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < MT; ++j)
        red[wk * NI + ((RT * wr + r) * MT + j) * 32 + lane] =
            make_float4(acc[r][j][0], acc[r][j][1], acc[r][j][2], acc[r][j][3]);
    __syncthreads();
  } else {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has armed its red_bar
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const int slot = ((RT * wr + r) * MT + j) * 32 + lane, dst = slot / OWN;
        float4* at = &red[(rank * WK + wk) * OWN + slot % OWN];
        if (dst == rank)
          *at = make_float4(acc[r][j][0], acc[r][j][1], acc[r][j][2], acc[r][j][3]);
        else
          gv_st_async_v4(mapa(smem_u32(at), dst), mapa(bar, dst), acc[r][j][0], acc[r][j][1], acc[r][j][2],
                         acc[r][j][3]);
      }
    __syncthreads();
    gv_mbar_wait_cluster(bar, 0);
  }
  for (int idx = tid; idx < OWN; idx += NT) {
    float4 v = red[idx];
#pragma unroll
    for (int p = 1; p < S * WK; ++p) {
      const float4 t = red[p * OWN + idx];
      v.x += t.x;
      v.y += t.y;
      v.z += t.z;
      v.w += t.w;
    }
    const int q = rank * OWN + idx, ln = q & 31, j = (q >> 5) % MT, tile = q / (32 * MT);
    const int tok = 8 * j + 2 * (ln & 3), row = ((int)blockIdx.x * WP + tile) * 16 + (ln >> 2);
    if (tok < m) {
      out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB, int RT, int CP, int DEF>
void launch_gv13(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4,
                 const at::Tensor& out) {
  constexpr int WP = WR * RT, NP = WP * WK;
  const int m = (int)x.size(0), n = (int)out.size(1), gx = n / (16 * WP);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * MT && x.size(1) == K && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "gv13: bad x");
  TORCH_CHECK(n % (16 * WP) == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * K * 3 / 2 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0, "gv13: bad w");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.numel() == (int64_t)gx * S * NP * 32,
              "gv13: bad esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1, "gv13: bad out");
  constexpr bool kFx = XB == 1 || XB >= 3;
  auto kern = gv13_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, 0>;
  if constexpr (kFx) {
    if (m == 8 * MT && x.stride(0) == K) kern = gv13_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, 1>;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gx, S);
  cfg.blockDim = dim3(WR * WK * 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern,
                                    reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()), (uint32_t)base4,
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, (int)x.stride(0), (int)out.stride(0)));
}
}  // namespace
"""

GV_MIN_M, GV_MAX_M = 9, 32
_GV_PLANS = {
    ("qkv_gate", 2304, 16): (2, 1, 1, 4, 8, 4, 0, 6),
    ("qkv_gate", 2304, 32): (4, 1, 1, 4, 8, 4, 1, 5),
}
GV_ESC_CAP = 32
_GV_K = {"qkv_gate": 8192}
_GV13_PLANS = {
    ("qkv_gate", 2304, 16): (2, 1, 2, 4, 8, 4, 2, 3, 1, 0, 1),  # t-0282 gv13wr2: WR 1->2 (row-tile pair shares x via L1), MINB 6->3
    ("qkv_gate", 2304, 32): (4, 1, 1, 4, 8, 4, 4, 5, 1, 0, 0),
}


def _gv_keys(table=_GV_PLANS):
    """Template keys (K,) + plan of a plan table (gv_kernel's for _GV_PLANS, gv13_kernel's for _GV13_PLANS), in
    order."""
    keys = []
    for (layer, _, _), plan in table.items():
        key = (_GV_K[layer],) + tuple(plan)
        if key not in keys:
            keys.append(key)
    return keys


def _gv_dispatch(keys, fn="gv12", launch="launch_gv"):
    cases = "".join(f"    case {i}: {launch}<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                    for i, k in enumerate(keys))
    return (f"void {fn}(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {{\n"
            f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"{fn}: unknown plan\");\n}}\n")


def _gv_units(w):
    """The BF16 bits of W [n, K] (int32) as mma.m16n8k16 A fragments [n/16][K/64][lane][32 values]: lane 4g + t,
    value 8q + 4p + 2h + e holds W[16 u + 8h + g][64 c + 16t + 4q + 2p + e]."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _gv_order(r, c, wr, wk, ku, splits, device):
    """[KU][G] unit index (row tile * c + 64-k step) of k step si of warp gw = (by GX + bx) WR WK + wk WR + wr
    (GX = r / WR): row tile bx WR + wr, step (by WK + wk) KU + si."""
    nw, gx = wr * wk, r // wr
    gw = torch.arange(gx * splits * nw, device=device)
    cta, w = gw // nw, gw % nw
    tile = (cta % gx) * wr + w % wr
    step = ((cta // gx) * wk + w // wr) * ku
    return tile * c + step + torch.arange(ku, device=device)[:, None]


def _gv_pack(w, wr, wk, ku, splits, deferred=False):
    """The 12-bit form of W [n, K] for gv_kernel / gv13_kernel at one launch geometry: (units uint8 [KU][G][3 planes]
    [32 lanes][16], escapes int32 [G][GV_ESC_CAP], base4), or None when some warp's K range holds more than GV_ESC_CAP
    out-of-window weights. Window b7 and code words as in _l12_pack; an escape keeps its sign and low byte, d = 0,
    and its entry carries the exponent bits XOR b7 (deferred: the weight's BF16 bits, for gv13_kernel's DEF mode;
    the stream is the same). Raises unless the kernel's decode and escape steps rebuild W bit for bit."""
    n, k = w.shape
    r, c = n // 16, k // 64
    assert n % (16 * wr) == 0 and k == splits * wk * ku * 64 and ku < (32 if deferred else 1 << 13), "gv: bad geometry"
    u = _gv_units(w)
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    d = torch.where(inw, d, torch.zeros_like(d)).view(r, c, 32, 4, 2, 4)  # [..., code word q, half h, byte j]
    s = (u >> 15).view(r, c, 32, 4, 2, 4)                                  # holds value 8q + 4h + j
    code = s[..., 0, :] << 7 | d[..., 1, :] << 4 | s[..., 1, :].roll(1, -1) << 3 | d[..., 0, :]
    lo = (u & 0xFF).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.to(torch.uint8).view(r, c, 32, 16)], 2)
    order = _gv_order(r, c, wr, wk, ku, splits, w.device)
    g = order.shape[1]
    wp = units.view(r * c, 1536)[order.flatten()].contiguous().view(-1)
    pos = torch.empty(r * c, dtype=torch.long, device=w.device)
    pos[order.flatten()] = torch.arange(r * c, device=w.device)  # unit -> si G + gw
    esc_at = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    el, ev = esc_at // 32 % 32, esc_at % 32
    at = pos[esc_at // 1024]
    gw, si = at % g, at // g
    if gw.numel() and int(torch.bincount(gw, minlength=g).max()) > GV_ESC_CAP:
        return None
    srt = torch.argsort(gw * ku + si, stable=True)
    gs = gw[srt]
    slot = torch.arange(gs.numel(), device=w.device) - torch.searchsorted(gs, gs)
    if deferred:
        entry = si[srt] << 26 | el[srt] << 21 | ev[srt] << 16 | u.flatten()[esc_at][srt]
    else:
        entry = (si[srt] << 18 | el[srt] << 13 | (ev[srt] // 2) << 8 | (ev[srt] % 2) << 7 |
                 (hi7.flatten()[esc_at][srt] ^ b7))
    esc = torch.full((g, GV_ESC_CAP), -1, dtype=torch.int32, device=w.device)
    esc[gs, slot] = entry.to(torch.int32)
    base4 = b7 * 0x01010101
    if not torch.equal(_gv_unpack(wp, esc, base4, order, r, c, deferred), u):
        raise RuntimeError("gv: the packed weights do not rebuild W bit for bit")
    return wp, esc, base4


def _gv_unpack(wp, esc, base4, order, r, c, deferred=False):
    """The BF16 bits of W (int32 [n/16][K/64][lane][value]) rebuilt from _gv_pack's stream by dec8's integer
    steps, then the escape entries' XORs (deferred: their bits, once the decoded placeholder is checked to be the
    sign | b7 | low byte that gv13_kernel's DEF correction subtracts)."""
    units = torch.empty((r * c, 1536), dtype=torch.uint8, device=wp.device)
    units[order.flatten()] = wp.view(-1, 1536)
    p = units.view(r, c, 3, 32, 16).to(torch.int64)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], -1)
    cw = p[:, :, 2].reshape(r, c, 32, 4, 4)
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wp.device)
    hi = torch.stack([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -2)  # value 8q + 4h + j
    u = hi.reshape(r, c, 32, 32) << 8 | lo
    e = esc.view(-1).to(torch.int64) & 0xFFFFFFFF
    gw = torch.arange(e.numel(), device=wp.device) // esc.shape[1]
    used = e != 0xFFFFFFFF
    e, gw = e[used], gw[used]
    if deferred:
        unit = order[e >> 26, gw]
        at = (unit // c, unit % c, (e >> 21) & 31, (e >> 16) & 31)
        bits = e & 0xFFFF
        if not torch.equal(u[at], (bits & 0x80FF) | (base4 & 0xFF) << 8):
            raise RuntimeError("gv: an escape does not decode to its placeholder sign | b7 | low byte")
        u[at] = bits
    else:
        unit = order[e >> 18, gw]
        u[unit // c, unit % c, (e >> 13) & 31, 2 * ((e >> 8) & 31) + ((e >> 7) & 1)] ^= (e & 0x7F) << 8
    return u.to(torch.int32)


def _gv_plans(weights, sab_ext):
    """(layer, n, bucket) -> (extension function, plan index, weight stream, escapes, base4) at 9-32 tokens: the
    shape's gv13 plan, else its gv plan (gv12), each kept only where the pack holds W and the one-hot check rebuilds
    every weight exactly (gv13 at the bucket's token count and one fewer, so both launches of an FX plan are checked);
    a shape with neither keeps its other path. Plans of one pack geometry (row tiles x WK K ranges per CTA, KU, S)
    share its stream, whatever their escape form (DEF 1 lists carry the weight's bits, the others an exponent XOR)."""
    plans, packed = {}, {}

    def pack(layer, n, wr, wk, ku, splits, deferred):
        geom = (layer, n, wr, wk, ku, splits)
        if (geom, deferred) not in packed:
            got = _gv_pack(weights[layer][:n].contiguous(), wr, wk, ku, splits, deferred)
            other = packed.get((geom, not deferred))
            if got is not None and other is not None and torch.equal(got[0], other[0]):
                got = (other[0],) + got[1:]  # one copy of the stream
            packed[(geom, deferred)] = got
        return packed[(geom, deferred)]

    routes = (("gv13", _GV13_PLANS, _gv_keys(_GV13_PLANS)), ("gv12", _GV_PLANS, _gv_keys()))
    for shape in dict.fromkeys([*_GV13_PLANS, *_GV_PLANS]):
        layer, n, bucket = shape
        for fn, table, keys in routes:
            plan = table.get(shape)
            if plan is None:
                continue
            new = fn == "gv13"
            wr = plan[2] * plan[8] if new else plan[2]  # the pack's row tiles per CTA: WR warps x RT tiles each
            got = pack(layer, n, wr, *plan[3:6], new and bool(plan[10]))
            if got is None:
                continue
            entry = (fn, keys.index((_GV_K[layer],) + tuple(plan))) + got
            run = getattr(sab_ext, fn)
            counts = (bucket, bucket - 1) if new else (bucket,)
            if all(_onehot_ok(lambda xs, o, e=entry, run=run: run(xs, *e[2:], o, e[1]), weights[layer][:n], rows,
                              f"{fn} {layer} m<={bucket} rows {rows}") for rows in counts):
                plans[shape] = entry
                break
    print("9-32 tokens gv:", ", ".join(f"{layer} n={n} m<={bucket} {plans[(layer, n, bucket)][0]}"
                                       for layer, n, bucket in sorted(plans)))
    return plans


OST_MIN_M, OST_MAX_M, OST_FULL_MAX_M = 9, 32, 32  # c22b: d32f o projection via ost12 (VS ostf32, q576245004)
OST_ESC = 32


def _ost_pack(w):
    """(stream uint8, escapes int32 [n / 64 * 8][OST_ESC], base4) of W [n, 1024], or None when some warp's units
    hold more than OST_ESC out-of-window weights."""
    n, k = w.shape
    if k != 1024 or n % 64:
        return None
    r, c = n // 16, k // 64
    u = _gv_units(w)
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    d = torch.where(inw, d, torch.zeros_like(d)).view(r, c, 32, 4, 2, 4)
    s = (u >> 15).view(r, c, 32, 4, 2, 4)
    code = s[..., 0, :] << 7 | d[..., 1, :] << 4 | s[..., 1, :].roll(1, -1) << 3 | d[..., 0, :]
    lo = (u & 0xFF).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.to(torch.uint8).view(r, c, 32, 16)], 2)
    dev = w.device
    cta = torch.arange(n // 64, device=dev)[:, None, None]
    warp = torch.arange(8, device=dev)[None, :, None]
    q = torch.arange(8, device=dev)[None, None, :]
    order = ((cta * 4 + q % 4) * c + 2 * warp + q // 4).flatten()  # stream position -> unit
    wp = units.view(r * c, 1536)[order].contiguous().view(-1)
    pos = torch.empty(r * c, dtype=torch.long, device=dev)
    pos[order] = torch.arange(r * c, device=dev)
    esc_at = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    el, ev = esc_at // 32 % 32, esc_at % 32
    at = pos[esc_at // 1024]
    g, qq = at // 8, at % 8
    groups = (n // 64) * 8
    if g.numel() and int(torch.bincount(g, minlength=groups).max()) > OST_ESC:
        return None
    srt = torch.argsort(g * 8 + qq, stable=True)
    gs = g[srt]
    slot = torch.arange(gs.numel(), device=dev) - torch.searchsorted(gs, gs)
    entry = (qq[srt] << 18 | el[srt] << 13 | (ev[srt] // 2) << 8 | (ev[srt] % 2) << 7 |
             (hi7.flatten()[esc_at][srt] ^ b7))
    esc = torch.full((groups, OST_ESC), -1, dtype=torch.int32, device=dev)
    esc[gs, slot] = entry.to(torch.int32)
    return wp, esc, b7 * 0x01010101


def _ost_plan(weights, sab_ext):
    """ost12's (stream, escapes, base4) for o, kept only where the one-hot check rebuilds every weight exactly
    in both kernels (16 and 32 tokens a call); else None (o at 9-32 tokens then takes _gemm's other paths)."""
    w = weights["o"].contiguous()
    packed = _ost_pack(w)
    ok = packed is not None and all(_onehot_ok(lambda xs, o: sab_ext.ost12(xs, *packed, o), w, rows, f"ost o m={rows}")
                                    for rows in (16, OST_MAX_M))
    print(f"9-{OST_MAX_M} tokens o: {'ost12' if ok else 'declined'}")
    return packed if ok else None


_BND_DECL = r"""
void bnd_attn(at::Tensor a, at::Tensor s0, at::Tensor h, at::Tensor ra, at::Tensor alpha1, at::Tensor beta1,
              at::Tensor w_pre, double post_eps, double pre_eps);
void bnd_ffn(at::Tensor f, at::Tensor a, at::Tensor s0, at::Tensor ra, at::Tensor x, at::Tensor s2,
             at::Tensor alpha1, at::Tensor beta1, at::Tensor alpha2, at::Tensor beta2, at::Tensor w_post,
             at::Tensor w_next, double post_eps, double pre_eps);
void bnd16_attn(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor s1, at::Tensor alpha,
                at::Tensor beta, at::Tensor w_pre, double post_eps, double pre_eps);
void bnd16_ffn(at::Tensor branch, at::Tensor s1, at::Tensor out, at::Tensor new_stream, at::Tensor alpha,
               at::Tensor beta, at::Tensor w_post, at::Tensor w_pre, double post_eps, double pre_eps);
"""
_BND_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace bnd {
typedef __nv_bfloat16 bf16;
constexpr int kH = 8192;
constexpr float kInvH = 1.0f / kH;

__device__ __forceinline__ uint4 ld_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_gain(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ uint4 ld_cg(const void* p) { return __ldcg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void unpack_bf16(const uint4& u, float* f) {
  f[0] = bf_lo(u.x); f[1] = bf_hi(u.x); f[2] = bf_lo(u.y); f[3] = bf_hi(u.y);
  f[4] = bf_lo(u.z); f[5] = bf_hi(u.z); f[6] = bf_lo(u.w); f[7] = bf_hi(u.w);
}
__device__ __forceinline__ void unpack_f32(const uint4& u, float* f) {
  f[0] = __uint_as_float(u.x); f[1] = __uint_as_float(u.y); f[2] = __uint_as_float(u.z); f[3] = __uint_as_float(u.w);
}
__device__ __forceinline__ void load_f32x8(const float* p, float* f) {
  unpack_f32(ld_nc(p), f);
  unpack_f32(ld_nc(p + 4), f + 4);
}
__device__ __forceinline__ void gain_f32x8(const float* p, float* f) {
  unpack_f32(ld_gain(p), f);
  unpack_f32(ld_gain(p + 4), f + 4);
}
__device__ __forceinline__ uint4 pack_f32(const float* f) {
  return make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), __float_as_uint(f[3]));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ float round_bf16(float x) { return x; }  // fp32-1730: FP32 intermediate
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float stream1(float s0, float a, float ra, float alpha, float beta) {
  return __fmaf_rn(beta, round_bf16(__fmul_rn(a, ra)), __fmul_rn(alpha, s0));
}

template <int C, int NW>
struct Red {
  float warp[4][NW];
  alignas(16) float part[C][4];
  alignas(8) uint64_t bar;
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <int C, int NW>
__device__ __forceinline__ void cluster_setup(Red<C, NW>& r) {
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_addr(&r.bar)) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(&r.bar)), "r"((C - 1) * 16) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

template <int C, int NW>
__device__ __forceinline__ void row_sum4(float (&v)[4], Red<C, NW>& r, int rank) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) r.warp[k][warp] = v[k];
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) t += r.warp[k][w];
    v[k] = t;
  }
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every rank's barrier is initialized
    const uint32_t bar = smem_addr(&r.bar);
    if (threadIdx.x < C && threadIdx.x != rank) {
      uint32_t dst, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_addr(&r.part[rank][0])), "r"((int)threadIdx.x));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(bar), "r"((int)threadIdx.x));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rbar) : "memory");
    }
    uint32_t ready = 0;
    while (!ready) {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   "selp.b32 %0, 1, 0, p;\n}" : "=r"(ready) : "r"(bar) : "memory");
    }
    float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < C; ++j) {
      const float4 q = j == rank ? make_float4(v[0], v[1], v[2], v[3]) : *reinterpret_cast<const float4*>(r.part[j]);
      t[0] += q.x; t[1] += q.y; t[2] += q.z; t[3] += q.w;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = t[k];
  }
}

__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}

__device__ __forceinline__ float pre_rstd(const float (&m)[4], float post, float eps) {
  return rsqrtf(fmaxf(fmaf(post, fmaf(post, m[3], 2.0f * m[2]), m[1]), 0.0f) * kInvH + eps);
}

template <int C, int NT>
__global__ void __launch_bounds__(NT) attn_bnd_kernel(
    const bf16* __restrict__ a, const float* __restrict__ s0, bf16* __restrict__ h, float* __restrict__ ra_out,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const bf16* __restrict__ w_pre,
    float post_eps, float pre_eps) {
  constexpr int P = kH / (C * NT * 8);
  static_assert(P >= 1 && kH % (C * NT * 8) == 0, "bnd: bad split");
  __shared__ Red<C, NT / 32> red;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int rank = C > 1 ? cluster_rank() : 0;
  const int row = blockIdx.x / C;
  if constexpr (C > 1) cluster_setup(red);
  const int64_t base = static_cast<int64_t>(row) * kH;
  float res[P][8], be[P][8];
  uint4 wv[P];
  float m[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    float sv[8], al[8];
    load_f32x8(s0 + base + c, sv);
    gain_f32x8(alpha1 + c, al);
    gain_f32x8(beta1 + c, be[p]);
    wv[p] = ld_gain(w_pre + c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      res[p][i] = __fmul_rn(al[i], sv[i]);
      m[1] = fmaf(res[p][i], res[p][i], m[1]);
    }
  }
  {
    uint32_t dep = __float_as_uint(m[1]);
#pragma unroll
    for (int p = 0; p < P; ++p) dep ^= wv[p].x ^ __float_as_uint(be[p][0]) ^ __float_as_uint(be[p][4]);
    pdl_wait_landed(dep);
  }
  float av[P][8];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    unpack_bf16(ld_cg(a + base + c), av[p]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float b = be[p][i] * av[p][i];
      m[0] = fmaf(av[p][i], av[p][i], m[0]);
      m[2] = fmaf(res[p][i], b, m[2]);
      m[3] = fmaf(b, b, m[3]);
    }
  }
  row_sum4(m, red, rank);
  const float ra = rsqrtf(m[0] * kInvH + post_eps);
  const float rs = pre_rstd(m, ra, pre_eps);
  if (rank == 0 && threadIdx.x == 0) ra_out[row] = ra;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    float w[8], o[8];
    unpack_bf16(wv[p], w);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o[i] = __fmaf_rn(be[p][i], round_bf16(__fmul_rn(av[p][i], ra)), res[p][i]) * rs * w[i];
    *reinterpret_cast<uint4*>(h + base + c) =
        make_uint4(pack_bf16(o[0], o[1]), pack_bf16(o[2], o[3]), pack_bf16(o[4], o[5]), pack_bf16(o[6], o[7]));
  }
}

template <int C, int NT, int F = kH>
__global__ void __launch_bounds__(NT) ffn_bnd_kernel(
    const bf16* __restrict__ f, const bf16* __restrict__ a, const float* __restrict__ s0,
    const float* __restrict__ ra_in, bf16* __restrict__ x, float* __restrict__ s2,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const float* __restrict__ alpha2,
    const float* __restrict__ beta2, const bf16* __restrict__ w_post, const bf16* __restrict__ w_next,
    float post_eps, float pre_eps) {
  constexpr int P = kH / (C * NT * 8);
  static_assert(P >= 1 && kH % (C * NT * 8) == 0, "bnd: bad split");
  __shared__ Red<C, NT / 32> red;
  const int rank = C > 1 ? cluster_rank() : 0;
  const int row = blockIdx.x / C;
  if constexpr (C > 1) cluster_setup(red);
  const int64_t base = static_cast<int64_t>(row) * kH;
  const float ra = __ldg(ra_in + row);
  float res[P][8], be[P][8];
  uint4 wp[P], wn[P];
  float m[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    float sv[8], av[8], a1[8], b1[8], a2[8];
    load_f32x8(s0 + base + c, sv);
    unpack_bf16(ld_nc(a + base + c), av);
    gain_f32x8(alpha1 + c, a1);
    gain_f32x8(beta1 + c, b1);
    gain_f32x8(alpha2 + c, a2);
    gain_f32x8(beta2 + c, be[p]);
    wp[p] = ld_gain(w_post + c);
    wn[p] = ld_gain(w_next + c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      res[p][i] = __fmul_rn(a2[i], stream1(sv[i], av[i], ra, a1[i], b1[i]));
      m[1] = fmaf(res[p][i], res[p][i], m[1]);
    }
  }
  {
    uint32_t dep = __float_as_uint(m[1]);
#pragma unroll
    for (int p = 0; p < P; ++p)
      dep ^= wp[p].x ^ wn[p].x ^ __float_as_uint(be[p][0]) ^ __float_as_uint(be[p][4]);
    pdl_wait_landed(dep);
  }
  float pv[P][8];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    float fv[8], w[8];
    const uint4 bits = F == kH || c < F ? ld_cg(f + static_cast<int64_t>(row) * F + c) : make_uint4(0u, 0u, 0u, 0u);
    unpack_bf16(bits, fv);
    unpack_bf16(wp[p], w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pv[p][i] = round_bf16(fv[i] * w[i]);
      const float b = be[p][i] * pv[p][i];
      m[0] = fmaf(pv[p][i], pv[p][i], m[0]);
      m[2] = fmaf(res[p][i], b, m[2]);
      m[3] = fmaf(b, b, m[3]);
    }
  }
  row_sum4(m, red, rank);
  const float rf = rsqrtf(m[0] * kInvH + post_eps);
  const float rs = pre_rstd(m, rf, pre_eps);
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (rank * NT + threadIdx.x + p * C * NT) * 8;
    float sv[8], w[8];
    unpack_bf16(wn[p], w);
#pragma unroll
    for (int i = 0; i < 8; ++i) sv[i] = __fmaf_rn(be[p][i], round_bf16(__fmul_rn(pv[p][i], rf)), res[p][i]);
    *reinterpret_cast<uint4*>(s2 + base + c) = pack_f32(sv);
    *reinterpret_cast<uint4*>(s2 + base + c + 4) = pack_f32(sv + 4);
    *reinterpret_cast<uint4*>(x + base + c) =
        make_uint4(pack_bf16(sv[0] * rs * w[0], sv[1] * rs * w[1]), pack_bf16(sv[2] * rs * w[2], sv[3] * rs * w[3]),
                   pack_bf16(sv[4] * rs * w[4], sv[5] * rs * w[5]), pack_bf16(sv[6] * rs * w[6], sv[7] * rs * w[7]));
  }
}

template <int NW>
__device__ __forceinline__ float wide_sum(float v, float* red) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = lane < NW ? red[lane] : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  return t;
}

constexpr int kWideNT = 512;

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint4 pack_f16x8(const float* f) {
  return make_uint4(pack_f16(f[0], f[1]), pack_f16(f[2], f[3]), pack_f16(f[4], f[5]), pack_f16(f[6], f[7]));
}

// fp16-s1: the attention boundary from WIDE_BND_MIN_M rows stores s1 in FP16 (RULE-2230 1c(1)); out is still
// formed from the FP32 s1 in registers.
__global__ void __launch_bounds__(kWideNT) wide_bnd_kernel(
    const bf16* __restrict__ branch, const float* __restrict__ stream, bf16* __restrict__ out,
    __half* __restrict__ s1, const float* __restrict__ alpha, const float* __restrict__ beta,
    const bf16* __restrict__ w_pre, float post_eps, float pre_eps) {
  constexpr int NT = kWideNT, P = kH / (NT * 8), NW = NT / 32;
  static_assert(kH % (NT * 8) == 0 && NW <= 32, "wide bnd: bad width");
  __shared__ float red[2 * NW];
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kH;
  float ga[P][8], gb[P][8];
  uint4 pre_r[P];
  float sv[P][8];
  uint4 bv[P];
  pdl_wait();
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (tid + p * NT) * 8;
    bv[p] = ld_cg(branch + base + c);
    load_f32x8(stream + base + c, sv[p]);
    gain_f32x8(alpha + c, ga[p]);
    gain_f32x8(beta + c, gb[p]);
    pre_r[p] = ld_gain(w_pre + c);
  }
  float v[P][8];
  float sum = 0.f;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    unpack_bf16(bv[p], v[p]);
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = fmaf(v[p][i], v[p][i], sum);
  }
  sum = wide_sum<NW>(sum, red);
  const float post_rstd = rsqrtf(sum / static_cast<float>(kH) + post_eps);
  float pre_sum = 0.f;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (tid + p * NT) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float nb = round_bf16(__fmul_rn(v[p][i], post_rstd));
      const float ns = __fmaf_rn(ga[p][i], sv[p][i], __fmul_rn(gb[p][i], nb));
      sv[p][i] = ns;
      pre_sum = fmaf(ns, ns, pre_sum);
    }
    *reinterpret_cast<uint4*>(s1 + base + c) = pack_f16x8(sv[p]);
  }
  pre_sum = wide_sum<NW>(pre_sum, red + NW);
  const float pre_rstd = rsqrtf(pre_sum / static_cast<float>(kH) + pre_eps);
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (tid + p * NT) * 8;
    float w[8];
    unpack_bf16(pre_r[p], w);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(sv[p][i], pre_rstd), w[i]);
    *reinterpret_cast<uint4*>(out + base + c) =
        make_uint4(pack_bf16(o[0], o[1]), pack_bf16(o[2], o[3]), pack_bf16(o[4], o[5]), pack_bf16(o[6], o[7]));
  }
}

// fp16-s1 (t-1053; RULE-2230 1c(1)): the FFN boundary from WIDE_BND_MIN_M rows, reading s1 (the stream between
// the two boundaries) in FP16. SGLang's one-CTA-a-row norm_residual run_scale kernel (norm_residual.cuh) at its
// map there (no weight prefetch): thread map, op order, paired BF16 round trips, two-level sums, griddepcontrol.wait
// at entry and launch_dependents after the last store. Its FP32 stream and BF16 output are what SGLang computes
// from that s1.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint4 ld_v4(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float2 bf2(uint32_t w) { return make_float2(bf_lo(w), bf_hi(w)); }
__device__ __forceinline__ float2 h2(uint32_t w) { return __half22float2(*reinterpret_cast<const __half2*>(&w)); }
__device__ __forceinline__ float2 rt_bf16x2(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }

template <int NT>
__global__ void __launch_bounds__(NT) nr16_ffn_kernel(
    const bf16* __restrict__ branch, const __half* __restrict__ s1, bf16* __restrict__ out,
    float* __restrict__ new_stream, const float* __restrict__ alpha, const float* __restrict__ beta,
    const bf16* __restrict__ w_post, const bf16* __restrict__ w_pre, float post_eps, float pre_eps) {
  constexpr int P = kH / (NT * 8), NW = NT / 32;
  static_assert(kH % (NT * 8) == 0 && NW > 1 && NW <= 32, "nr16_ffn: bad width");
  __shared__ float red[2 * NW];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kH;
  float2 vals[P][4], sv[P][4], post_w[P][4];
  pdl_wait();
  float sum_sq = 0.f;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (threadIdx.x + p * NT) * 8;
    const uint4 bv = ld_v4(branch + base + c);
    const uint4 s = ld_v4(s1 + base + c);
    sv[p][0] = h2(s.x);
    sv[p][1] = h2(s.y);
    sv[p][2] = h2(s.z);
    sv[p][3] = h2(s.w);
    const uint4 w = ld_v4(w_post + c);
    post_w[p][0] = bf2(w.x);
    post_w[p][1] = bf2(w.y);
    post_w[p][2] = bf2(w.z);
    post_w[p][3] = bf2(w.w);
    const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 v = bf2(bw[q]);
      v.x *= post_w[p][q].x;
      v.y *= post_w[p][q].y;
      v = rt_bf16x2(v);
      vals[p][q] = v;
      sum_sq = fmaf(v.x, v.x, sum_sq);
      sum_sq = fmaf(v.y, v.y, sum_sq);
    }
  }
  sum_sq = wide_sum<NW>(sum_sq, red);
  const float post_rstd = rsqrtf(sum_sq / kH + post_eps);
  float pre_sum = 0.f;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (threadIdx.x + p * NT) * 8;
    float ga[8], gb[8];
    unpack_f32(ld_v4(alpha + c), ga);
    unpack_f32(ld_v4(alpha + c + 4), ga + 4);
    unpack_f32(ld_v4(beta + c), gb);
    unpack_f32(ld_v4(beta + c + 4), gb + 4);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 nb = vals[p][q];
      nb.x *= post_rstd;
      nb.y *= post_rstd;
      nb = rt_bf16x2(nb);
      const float2 s = sv[p][q];
      float2 ns;
      ns.x = ga[2 * q] * s.x + gb[2 * q] * nb.x;
      ns.y = ga[2 * q + 1] * s.y + gb[2 * q + 1] * nb.y;
      vals[p][q] = ns;
      pre_sum = fmaf(ns.x, ns.x, pre_sum);
      pre_sum = fmaf(ns.y, ns.y, pre_sum);
    }
    *reinterpret_cast<uint4*>(new_stream + base + c) =
        make_uint4(__float_as_uint(vals[p][0].x), __float_as_uint(vals[p][0].y), __float_as_uint(vals[p][1].x),
                   __float_as_uint(vals[p][1].y));
    *reinterpret_cast<uint4*>(new_stream + base + c + 4) =
        make_uint4(__float_as_uint(vals[p][2].x), __float_as_uint(vals[p][2].y), __float_as_uint(vals[p][3].x),
                   __float_as_uint(vals[p][3].y));
  }
  pre_sum = wide_sum<NW>(pre_sum, red + NW);
  const float pre_rstd = rsqrtf(pre_sum / kH + pre_eps);
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int c = (threadIdx.x + p * NT) * 8;
    const uint4 wv = ld_v4(w_pre + c);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 v = vals[p][q];
      v.x *= pre_rstd;
      v.y *= pre_rstd;
      const float2 wf = bf2(ww[q]);
      v.x *= wf.x;
      v.y *= wf.y;
      o[q] = pack_bf16(v.x, v.y);
    }
    *reinterpret_cast<uint4*>(out + base + c) = make_uint4(o[0], o[1], o[2], o[3]);
  }
  pdl_trigger();
}

// One CTA a row, launched as a programmatic dependent of its predecessor (SGLang's use_pdl launch).
template <typename... KArgs, typename... Args>
void launch_row(void (*kernel)(KArgs...), int rows, int threads, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(rows);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

constexpr int kC = 8, kNT = 128;

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), int rows, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(rows * kC);
  cfg.blockDim = dim3(kNT);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = kC;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

void check(const at::Tensor& t, at::ScalarType dtype, int64_t rows) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype &&
                  (rows < 0 ? t.dim() == 1 && t.size(0) == kH : t.dim() == 2 && t.size(0) == rows && t.size(1) == kH),
              "bnd: bad tensor");
}
template <typename T>
const T* cp(const at::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <typename T>
T* mp(const at::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
}  // namespace bnd

void bnd_attn(at::Tensor a, at::Tensor s0, at::Tensor h, at::Tensor ra, at::Tensor alpha1, at::Tensor beta1,
              at::Tensor w_pre, double post_eps, double pre_eps) {
  namespace b = bnd;
  const int64_t rows = a.size(0);
  b::check(a, at::kBFloat16, rows);
  b::check(s0, at::kFloat, rows);
  b::check(h, at::kBFloat16, rows);
  b::check(alpha1, at::kFloat, -1);
  b::check(beta1, at::kFloat, -1);
  b::check(w_pre, at::kBFloat16, -1);
  TORCH_CHECK(ra.is_cuda() && ra.is_contiguous() && ra.scalar_type() == at::kFloat && ra.numel() == rows, "bnd: bad ra");
  b::launch(b::attn_bnd_kernel<b::kC, b::kNT>, (int)rows, b::cp<b::bf16>(a), b::cp<float>(s0), b::mp<b::bf16>(h),
            b::mp<float>(ra), b::cp<float>(alpha1), b::cp<float>(beta1), b::cp<b::bf16>(w_pre), (float)post_eps,
            (float)pre_eps);
}

void bnd_ffn(at::Tensor f, at::Tensor a, at::Tensor s0, at::Tensor ra, at::Tensor x, at::Tensor s2,
             at::Tensor alpha1, at::Tensor beta1, at::Tensor alpha2, at::Tensor beta2, at::Tensor w_post,
             at::Tensor w_next, double post_eps, double pre_eps) {
  namespace b = bnd;
  const int64_t rows = f.size(0);
  const int width = f.dim() == 2 ? f.size(1) : 0;
  TORCH_CHECK(f.is_cuda() && f.is_contiguous() && f.scalar_type() == at::kBFloat16 &&
                  (width == b::kH || (rows >= 2 && rows <= 8 && width == 1024)), "bnd: bad physical f");
  b::check(a, at::kBFloat16, rows);
  b::check(s0, at::kFloat, rows);
  b::check(x, at::kBFloat16, rows);
  b::check(s2, at::kFloat, rows);
  for (const at::Tensor* g : {&alpha1, &beta1, &alpha2, &beta2}) b::check(*g, at::kFloat, -1);
  b::check(w_post, at::kBFloat16, -1);
  b::check(w_next, at::kBFloat16, -1);
  TORCH_CHECK(ra.is_cuda() && ra.is_contiguous() && ra.scalar_type() == at::kFloat && ra.numel() == rows, "bnd: bad ra");
  auto kernel = width == 1024 ? b::ffn_bnd_kernel<b::kC, b::kNT, 1024> : b::ffn_bnd_kernel<b::kC, b::kNT>;
  b::launch(kernel, (int)rows, b::cp<b::bf16>(f), b::cp<b::bf16>(a), b::cp<float>(s0),
            b::cp<float>(ra), b::mp<b::bf16>(x), b::mp<float>(s2), b::cp<float>(alpha1), b::cp<float>(beta1),
            b::cp<float>(alpha2), b::cp<float>(beta2), b::cp<b::bf16>(w_post), b::cp<b::bf16>(w_next), (float)post_eps,
            (float)pre_eps);
}

// fp16-s1 attention boundary from WIDE_BND_MIN_M rows: wide_bnd, storing s1 in FP16.
void bnd16_attn(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor s1, at::Tensor alpha,
                at::Tensor beta, at::Tensor w_pre, double post_eps, double pre_eps) {
  namespace b = bnd;
  const int64_t rows = branch.size(0);
  b::check(branch, at::kBFloat16, rows);
  b::check(stream, at::kFloat, rows);
  b::check(out, at::kBFloat16, rows);
  b::check(s1, at::kHalf, rows);
  b::check(alpha, at::kFloat, -1);
  b::check(beta, at::kFloat, -1);
  b::check(w_pre, at::kBFloat16, -1);
  b::launch_row(b::wide_bnd_kernel, (int)rows, b::kWideNT, b::cp<b::bf16>(branch), b::cp<float>(stream),
                b::mp<b::bf16>(out), b::mp<__half>(s1), b::cp<float>(alpha), b::cp<float>(beta),
                b::cp<b::bf16>(w_pre), (float)post_eps, (float)pre_eps);
}

// fp16-s1 FFN boundary from WIDE_BND_MIN_M rows: SGLang's map there (512 threads, no weight prefetch).
void bnd16_ffn(at::Tensor branch, at::Tensor s1, at::Tensor out, at::Tensor new_stream, at::Tensor alpha,
               at::Tensor beta, at::Tensor w_post, at::Tensor w_pre, double post_eps, double pre_eps) {
  namespace b = bnd;
  const int64_t rows = branch.size(0);
  b::check(branch, at::kBFloat16, rows);
  b::check(s1, at::kHalf, rows);
  b::check(out, at::kBFloat16, rows);
  b::check(new_stream, at::kFloat, rows);
  b::check(alpha, at::kFloat, -1);
  b::check(beta, at::kFloat, -1);
  b::check(w_post, at::kBFloat16, -1);
  b::check(w_pre, at::kBFloat16, -1);
  b::launch_row(b::nr16_ffn_kernel<512>, (int)rows, 512, b::cp<b::bf16>(branch), b::cp<__half>(s1),
                b::mp<b::bf16>(out), b::mp<float>(new_stream), b::cp<float>(alpha), b::cp<float>(beta),
                b::cp<b::bf16>(w_post), b::cp<b::bf16>(w_pre), (float)post_eps, (float)pre_eps);
}
"""


def _sab_dispatch(keys):
    """The plan-index switch over sab_kernel template keys (MT, STAGES)."""
    cases = "".join(f"    case {i}: launch_sab<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                    for i, k in enumerate(keys))
    return ("void sab12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"sab12: unknown plan\");\n}}\n")


def _sab12_pack(w):
    """The 12-bit form of W [N, K] for sab_kernel: (units uint8 [N/64][K/64][6144], escape table int32
    [N/16][cap][2] by 16-row group, base4). Unit (row block rb, 64-k step ks): thread t = 32 w + 4 g + c
    holds, for k16 step kk, weights i = 4 hi + 2 h + e at row 64 rb + 16 w + g + 8 h, k 64 ks + 16 kk +
    8 hi + 2 c + e, i.e. its wgmma A fragment {a0, a1, a2, a3} = dec8's {w0 w1, w2 w3, w4 w5, w6 w7};
    plane 0 holds its low bytes of steps 0-1 at 16 t, plane 1 those of steps 2-3, plane 2 its four code
    words."""
    n, k = w.shape
    u, b7, inw = _l12_bits(w)
    f = u.reshape(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8)
    lo, code = _l12_encode(f.reshape(n // 64, k // 64, 128, 4, 8), b7)
    lo = lo.reshape(n // 64, k // 64, 128, 2, 16).permute(0, 1, 3, 2, 4).reshape(n // 64, k // 64, 4096)
    wp = torch.cat([lo, code.reshape(n // 64, k // 64, 2048)], -1).contiguous().view(-1)
    esc, _ = _l12_escapes(u, inw, b7, 16)
    unit = wp.view(n // 64, k // 64, 6144)
    lo = unit[..., :4096].reshape(n // 64, k // 64, 2, 128, 16).permute(0, 1, 3, 2, 4).reshape(n // 64, k // 64, 128, 4, 8)
    dec = _l12_decode(lo, unit[..., 4096:].reshape(n // 64, k // 64, 128, 4, 4), b7)
    dec = dec.reshape(n // 64, k // 64, 4, 8, 4, 4, 2, 2, 2).permute(0, 2, 7, 3, 1, 5, 6, 4, 8).reshape(n, k)
    _l12_check(dec, u, esc, 16, "sab units")
    return wp, esc, b7 * 0x01010101


SAB_MIN_M, SAB_MAX_M = 9, 32
_SAB_PLANS = {
    ("unpooler", 8192, 16): (7, 1),
    ("unpooler", 8192, 32): (8, 1),
}


def _sab_key(plan, mt):
    return (mt, plan[0])


_MW_PLANS = {
    ("unpooler", 8192, 32): (4, 2, 2, 1),
}

_CPS_PLANS = {
    ("unpooler", 8192, 16): (2, 2, 4, 16, 2, 2, 0),
}


def _mid_keys():
    """(mw keys (BN, WK, PF, Q, S), cps12 keys) of the plans, in dispatch order."""
    mw_keys, cps_keys = [], []
    for (_, _, bn), plan in _MW_PLANS.items():
        if (bn, *plan) not in mw_keys:
            mw_keys.append((bn, *plan))
    for plan in _CPS_PLANS.values():
        if plan not in cps_keys:
            cps_keys.append(plan)
    return mw_keys, cps_keys


def _mw_esc(u, inw, b7, parts):
    """mw's escape lists (see _MID_CU) for W's bits u [n, k] (in-window mask inw, window base b7; the sab12
    units' escapes decode to v' = b7 << 8) split into `parts` K ranges: int32 [n/16 parts, 64], or None
    when a range spans over 63 k steps or a warp has over 64 escapes in one range. An escape at row r, k
    sits in lane 4 (r % 8) + (k % 8) / 2, A register 4 (k % 64 / 16) + 2 (k % 16 / 8) + r % 16 / 8, bf16
    half k % 2 of its warp's fragments (_sab12_pack's order)."""
    n, k = u.shape
    ks = k // 64
    bounds = torch.tensor([ks * p // parts for p in range(parts + 1)], device=u.device)
    if int((bounds[1:] - bounds[:-1]).max()) > 63:
        return None
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    rows, cols = flat // k, flat % k
    part = torch.searchsorted(bounds[1:], cols // 64, right=True)
    step = cols // 64 - bounds[part]
    r16, kc = rows % 16, cols % 64
    lst = ((rows // 64) * parts + part) * 4 + (rows % 64) // 16
    counts = torch.bincount(lst, minlength=n // 16 * parts)
    if rows.numel() and int(counts.max()) > 64:
        return None
    entry = (step << 26 | (4 * (r16 % 8) + (kc % 8) // 2) << 21 | (4 * (kc // 16) + 2 * (kc % 16 // 8) + r16 // 8) << 17
             | (kc % 2) << 16 | ((b7 << 8) ^ u[rows, cols].long()))
    order = torch.argsort(lst * 64 + step, stable=True)
    lst, entry = lst[order], entry[order]
    slot = torch.arange(lst.numel(), device=u.device) - (counts.cumsum(0) - counts)[lst]
    esc = torch.full((n // 16 * parts, 64), -1, dtype=torch.int32, device=u.device)
    esc[lst, slot] = torch.where(entry >= 1 << 31, entry - (1 << 32), entry).to(torch.int32)
    return esc


def _onehot_ok(run, w, rows, tag):
    """run(x, out) against W: the one-hot rows of x (the identity, `rows` rows per call) must return W's columns
    exactly (as values). Prints the first mismatches."""
    n, k = w.shape
    eye = torch.eye(k, dtype=torch.bfloat16, device=w.device)
    out = torch.empty((k, n), dtype=torch.bfloat16, device=w.device)
    for s in range(0, k, rows):
        run(eye[s:s + rows], out[s:s + rows])
    bad = (out != w.t()).flatten()
    nbad = int(bad.sum())
    if nbad:
        first = torch.argsort(bad.to(torch.int8), descending=True, stable=True)[:6].tolist()
        print(f"{tag}: {nbad} of {n * k} weights differ, first (k, row) {[divmod(f, n) for f in first]}")
    return nbad == 0


def _cps12_pack(w, wr, wk, ku):
    """cps12's 12-bit form of W [n, 64 wk ku]: (stream, escape lists, base4), or None when a warp has more
    than 32 escapes.

    Unit (16-row tile r, 64-k step kb): lane 4 g + c holds weights v = 8 q + 4 C + 2 h + e at row 16 r + g + 8 h,
    k 64 kb + 16 c + 4 q + 2 C + e, i.e. MMA q's A fragment {a0..a3} = dec8's {v0 v1, ..., v6 v7} of group q with
    mma's k index 2 c + 8 C + e read as k 16 c + 4 q + 2 C + e; x is read the same way (lane c takes k 16 c ..
    16 c + 15 of the step), so the sum is unchanged. Bytes as in _l12_units' units (low bytes of groups 0-1, of
    groups 2-3, code words, 16 B per lane each, 1536 B a unit), but an escape keeps its sign and low byte and
    decodes to exponent bits 1-7 = b7. Stream: warp gw (CTA gw / (wr wk), warp i = wr' + wr wk' in it) takes row
    tile wr CTA + wr' and steps wk' ku + s; its unit of step s sits at s G + gw (G = n / 16 wk warps), so each
    step of the grid reads one contiguous run. Escape list of warp gw (32 int32, sorted by s, unused -1):
    s << 18 | lane << 13 | A register 4 q + 2 C + h << 8 | e << 7 | (exponent bits 1-7 ^ b7)."""
    n, k = w.shape
    assert k == 64 * wk * ku and n % (16 * wr) == 0 and ku < (1 << 14) - 1, "cps12: bad plan"
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = u.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    inw = (hi7 >= b7) & (hi7 <= b7 + 7)
    d = torch.where(inw, hi7 - b7, torch.zeros_like(hi7)).view(n // 16, k // 64, 32, 4, 8)
    s = (v >> 15).view(n // 16, k // 64, 32, 4, 8)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    lo = v & 0xFF
    data = torch.stack([lo[..., :16], lo[..., 16:], code.reshape(n // 16, k // 64, 32, 16)], 2).to(torch.uint8)
    nw, steps = wr * wk, k // 64
    big_g = n // 16 * wk
    gw = torch.arange(big_g, device=w.device)
    warp = gw % nw
    unit = (gw // nw * wr + warp % wr) * steps + warp // wr * ku  # step 0 of each warp
    idx = unit[None, :] + torch.arange(ku, device=w.device)[:, None]
    wp = data.view(-1, 1536)[idx.flatten()].contiguous().view(-1)
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    er, ec, el, ev = flat // (steps * 1024), flat // 1024 % steps, flat // 32 % 32, flat % 32
    egw = er // wr * nw + ec // ku * wr + er % wr
    es = ec % ku
    counts = torch.bincount(egw, minlength=big_g)
    if flat.numel() and int(counts.max()) > 32:
        return None
    entry = es << 18 | el << 13 | ev // 2 << 8 | ev % 2 << 7 | (hi7.flatten()[flat] ^ b7).long()
    order = torch.argsort(egw * (1 << 14) + es, stable=True)
    egw, entry = egw[order], entry[order]
    slot = torch.arange(egw.numel(), device=w.device) - (counts.cumsum(0) - counts)[egw]
    esc = torch.full((big_g, 32), -1, dtype=torch.int32, device=w.device)
    esc[egw, slot] = torch.where(entry >= 1 << 31, entry - (1 << 32), entry).to(torch.int32)
    return wp, esc, b7 * 0x01010101


def _mid_plans(weights, sab_ext, sab_keys):
    """(layer, n, token bucket) -> (sab_ext function, plan index, weight stream, escapes, base4) at 9-32 tokens:
    cps12 where _CPS_PLANS has the shape, else mw where _MW_PLANS has it, else sab12. cps12 and mw keep a shape
    only when their escape lists hold W and the one-hot check rebuilds every weight exactly."""
    mw_keys, cps_keys = _mid_keys()
    units = {layer: _sab12_pack(weights[layer]) for layer in {key[0] for key in (*_SAB_PLANS, *_MW_PLANS)}}
    plans = {(layer, n, mt): ("sab12", sab_keys.index(_sab_key(plan, mt)), *units[layer])
             for (layer, n, mt), plan in _SAB_PLANS.items()}
    for (layer, n, bn), (wk, pf, q, splits) in _MW_PLANS.items():
        u, b7, inw = _l12_bits(weights[layer][:n])
        esc = _mw_esc(u, inw, b7, splits * wk)
        if esc is None:
            continue
        entry = ("mw12", mw_keys.index((bn, wk, pf, q, splits)), units[layer][0], esc, b7 * 0x01010101)
        if _onehot_ok(lambda xs, o, e=entry: sab_ext.mw12(xs, *e[2:], o, e[1]), weights[layer][:n], bn,
                      f"mw {layer} m<={bn}"):
            plans[(layer, n, bn)] = entry
    for (layer, n, bucket), plan in _CPS_PLANS.items():
        packed = _cps12_pack(weights[layer][:n], *plan[1:4])
        if packed is None:
            continue
        entry = ("cps12", cps_keys.index(plan), *packed)
        if _onehot_ok(lambda xs, o, e=entry: sab_ext.cps12(xs, *e[2:], o, e[1]), weights[layer][:n], bucket,
                      f"cps12 {layer} m<={bucket}"):
            plans[(layer, n, bucket)] = entry
    print("9-32 tokens:", ", ".join(f"{layer} m<={mt} {plans[(layer, n, mt)][0]}" for layer, n, mt in sorted(plans)))
    return plans


SLOTS = {
    "FULL": (6, 7, 8, 15, 22, 23, 24, 31),  # both codes' sign and magnitude
    "E1E0": (7, 8, 23, 24),                 # both codes' two exponent bits
    "MSIGN": (6, 15, 22, 31),               # both codes' mantissa and sign bits
}
_SLOT_BIT = {6: 0, 7: 1, 8: 2, 15: 3}  # slot (mod 16) -> E2M1 code bit (m, e0, e1, s)
LAYOUT = (  # (j, r, ((view, slots), ...)); found by problems/muse_moe_w4a16/tune/decode_milp.py
    (0, 0, ((("raw", 0), "FULL"),)),
    (0, 1, ((("shl", 0, 6), "FULL"),)),
    (0, 2, ((("fsr", 0, 3, 20), "FULL"),)),
    (0, 3, ((("shl", 1, 3), "E1E0"), (("shl", 0, 1), "MSIGN"))),
    (1, 0, ((("raw", 1), "FULL"),)),
    (1, 1, ((("shl", 1, 6), "FULL"),)),
    (1, 2, ((("fsr", 1, 0, 20), "FULL"),)),
    (1, 3, ((("shr", 1, 6), "E1E0"), (("shl", 0, 2), "MSIGN"))),
    (2, 0, ((("raw", 2), "FULL"),)),
    (2, 1, ((("shl", 2, 6), "FULL"),)),
    (2, 2, ((("fsr", 2, 2, 20), "FULL"),)),
    (2, 3, ((("shl", 2, 3), "E1E0"), (("shl", 3, 1), "MSIGN"))),
    (3, 0, ((("raw", 3), "FULL"),)),
    (3, 1, ((("shl", 3, 6), "FULL"),)),
    (3, 2, ((("fsr", 3, 1, 20), "FULL"),)),
    (3, 3, ((("shr", 2, 6), "E1E0"), (("shl", 3, 2), "MSIGN"))),
)
_SEL_MASK = 0x80C180C1  # residues {0, 6, 7, 15} of both halves: from the even word
SEL01, SEL23 = ("sel", 0, 1, _SEL_MASK), ("sel", 2, 3, _SEL_MASK)
HOT_LAYOUT = (
    (0, 0, ((("raw", SEL01), "FULL"),)),
    (0, 1, ((("shl", 0, 4), "FULL"),)),
    (0, 2, ((("fsr", 0, 0, 6), "FULL"),)),
    (0, 3, ((("fsr", 0, 0, 2), "FULL"),)),
    (1, 0, ((("shl", SEL01, 6), "FULL"),)),
    (1, 1, ((("shl", 1, 2), "FULL"),)),
    (1, 2, ((("fsr", 1, 1, 8), "FULL"),)),
    (1, 3, ((("fsr", 1, 1, 4), "FULL"),)),
    (2, 0, ((("raw", SEL23), "FULL"),)),
    (2, 1, ((("shl", 2, 4), "FULL"),)),
    (2, 2, ((("fsr", 2, 2, 6), "FULL"),)),
    (2, 3, ((("fsr", 2, 2, 2), "FULL"),)),
    (3, 0, ((("shl", SEL23, 6), "FULL"),)),
    (3, 1, ((("shl", 3, 2), "FULL"),)),
    (3, 2, ((("fsr", 3, 3, 8), "FULL"),)),
    (3, 3, ((("fsr", 3, 3, 4), "FULL"),)),
)


def _word_bit(u, s):
    """Fragment bit (32 * code word + bit) that bit s of word u (a code word or a select) holds."""
    assert 0 <= s < 32, (u, s)
    if isinstance(u, int):
        return 32 * u + s
    _, a, b, m = u
    return 32 * (a if m >> s & 1 else b) + s


def _word_expr(u):
    if isinstance(u, int):
        return f"w[{u}]"
    _, a, b, m = u
    return f"sel_word<0x{m:08X}u>(w[{a}], w[{b}])"


def _view_source(view, t):
    """Fragment bit (32 * word + bit) that slot t of a view reads."""
    kind, u = view[0], view[1]
    if kind == "raw":
        return _word_bit(u, t)
    if kind == "shl":
        return _word_bit(u, t - view[2])
    if kind == "shr":
        return _word_bit(u, t + view[2])
    s = t + view[3]
    return _word_bit(u, s) if s < 32 else _word_bit(view[2], s - 32)


def _view_expr(view):
    kind, u = view[0], view[1]
    if kind == "raw":
        return _word_expr(u)
    if kind == "shl":
        return f"({_word_expr(u)} << {view[2]})"
    if kind == "shr":
        return f"({_word_expr(u)} >> {view[2]})"
    return f"__funnelshift_r({_word_expr(u)}, {_word_expr(view[2])}, {view[3]})"


def _decode_step_source(layout=LAYOUT, name="decode_step"):
    """CUDA decode_step(q, j, ...): the four operands of k16 step j (j folds to a constant once
    the caller's loop unrolls)."""
    lines = [f"__device__ __forceinline__ void {name}(uint4 q, int j, uint32_t slo, uint32_t shi, uint32_t (&a)[4]) {{",
             "  const uint32_t w[4] = {q.x, q.y, q.z, q.w};"]
    for step in range(4):
        lines.append(f"  {'if' if step == 0 else '} else if'} (j == {step}) {{")
        for j, r, pieces in layout:
            if j != step:
                continue
            mask = [sum(1 << t for t in SLOTS[s]) for _, s in pieces]
            expr = " | ".join(f"({_view_expr(v)} & 0x{m:08X}u)" for (v, _), m in zip(pieces, mask))
            lines.append(f"    a[{r}] = bmul2({expr}, {'shi' if r & 1 else 'slo'});")
    lines += ["  }", "}"]
    return "\n".join(lines)


def _moe_decode_source():
    """The MoE module's decode functions: decode_step (LAYOUT, as v83) and decode_step_hot
    (HOT_LAYOUT). A select word is one opaque lop3 (sel_word), so the compiler keeps it as one value
    for both operands that read it instead of distributing their shifts and masks over its halves."""
    return "\n".join([
        _decode_step_source(),
        "template <uint32_t M>",
        "__device__ __forceinline__ uint32_t sel_word(uint32_t a, uint32_t b) {",
        "  uint32_t d;  // (a & M) | (b & ~M)",
        '  asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "n"(M));',
        "  return d;",
        "}",
        _decode_step_source(HOT_LAYOUT, "decode_step_hot"),
    ])


WIDE_TOKENS = 64  # most tokens per wide (wgmma) hot-path item (WT in the MoE CUDA source)
WIDE_ABOVE_TOKENS = 128  # above this many tokens the hot path also runs wide items (hot = 2)
MID16_DC = 2
MID16_DC2 = 2


def _wgmma_source():
    """CUDA wgmma_rs<NC>: one wgmma m64nNk16 (N = 8 * NC, NC = 1..WIDE_TOKENS / 8) with BF16 A from
    registers and B from a shared-memory descriptor, FP32 accumulators in place."""
    lines = ["template <int NC>",
             "__device__ __forceinline__ void wgmma_rs(float (&d)[4 * NC], const uint32_t (&a)[4], uint64_t desc) {"]
    for nc in range(1, WIDE_TOKENS // 8 + 1):
        nd = 4 * nc
        dregs = ",".join(f"%{i}" for i in range(nd))
        douts = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        lines += [
            f"  {'if' if nc == 1 else '} else if'} constexpr (NC == {nc}) {{",
            f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"',
            f'                 "wgmma.mma_async.sync.aligned.m64n{8 * nc}k16.f32.bf16.bf16 {{{dregs}}}, '
            f'{{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"',
            f"                 : {douts}",
            '                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));',
        ]
    lines += ["  }", "}"]
    return "\n".join(lines)


def _frag_sources(layout=LAYOUT):
    """For fragment bit p, the index ((j * 2 + h) * 4 + kk) * 4 + b of the code bit b of code
    (j, h, kk) it holds: row g + 8h, k = 16c + 4j + kk. Asserts the layout is a bijection."""
    src = [None] * 128
    for j, r, pieces in layout:
        h, kk0 = r & 1, 2 * (r >> 1)
        for view, slots in pieces:
            for t in SLOTS[slots]:
                p = _view_source(view, t)
                assert src[p] is None, (j, r, view, t)
                src[p] = ((j * 2 + h) * 4 + kk0 + (t >> 4)) * 4 + _SLOT_BIT[t & 15]
    assert sorted(src) == list(range(128))
    return src


_PR_DECL = r"""
void pr_forward(at::Tensor x, at::Tensor wr, at::Tensor pl, at::Tensor pesc, int64_t base4, at::Tensor pool,
                at::Tensor ws, at::Tensor cnt, at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo,
                at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos, int64_t plan,
                int64_t splits, double mult, double eps);
void route_compact(at::Tensor logits, at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo,
                   at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos,
                   int64_t n_local, bool wide, bool mid, double mult, double eps, at::Tensor dbg);
"""
_PR_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

constexpr int NE = 256, TOPK = 8, MAXE = 32, MT_ITEM = 8, NITEMS = 1 + 3 * MAXE;
constexpr int ROUTER_BLOCKS = NE / 32, PR_MAX_M = 32;
constexpr int PR_BLOCK_CNT = 72;
static_assert(PR_BLOCK_CNT >= 2 + 2 * PR_MAX_M && PR_BLOCK_CNT % 8 == 0, "pr: block counts overlap the route words");
constexpr int QCTR = NITEMS + 2, MID_READY = NITEMS + 3, MID_PASSES = 4;
constexpr int MID_TAB = MID_READY + MAXE * MID_PASSES;
static_assert(MID_TAB % 4 == 0, "int4 table entries");

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int MT>
__device__ __forceinline__ void wgmma(float (&d)[MT / 2], uint64_t a, uint64_t b) {
  if constexpr (MT == 16) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(a), "l"(b), "r"(1));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "l"(a), "l"(b), "r"(1));
  }
}
template <int MT>
__device__ __forceinline__ void wgmma_rs(float (&d)[MT / 2], const uint32_t* a, uint64_t b) {
  if constexpr (MT == 16) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, "
                 "p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  }
}
""" + _L12_DEC + r"""
__device__ __forceinline__ uint32_t mapa(uint32_t local, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t v;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(v) : "f"(hi), "f"(lo));
  return v;
}
__device__ __forceinline__ void st_async_bf16_v4(uint32_t remote, uint32_t remote_bar, uint4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" :: "l"(p), "l"(v) : "memory");
}

""" + _TOP8_CU + r"""
__device__ __forceinline__ void route_token(const float (&logit)[8], const float* __restrict__ bias, int lane,
                                            float mult, float eps, int& out_id, float& out_w) {
  top8_route<2>(logit, bias, lane, mult, eps, out_id, out_w);
}

__device__ __forceinline__ void route_bias4(const float* __restrict__ bias, int lane, float4 (&bias4)[2]) {
#pragma unroll
  for (int v = 0; v < 2; ++v) bias4[v] = __ldg(reinterpret_cast<const float4*>(bias + v * 128 + lane * 4));
}

__device__ __forceinline__ void route_token_packed(const float (&logit)[8], const float4 (&bias4)[2], int lane,
                                                   float mult, float eps, int& out_id, float& out_w) {
  top8_route<3>(logit, bias4, lane, mult, eps, out_id, out_w);
}

struct PrArgs {
  const unsigned char* wr;  // the router's hi/lo units [8 blocks][KS][8 KB]
  const unsigned char* pl;  // the pooler's 12-bit units [NP][KS][6 KB]
  const uint2* pesc;        // the pooler's escapes [NP * 4 16-row groups][S][pcap]
  int pcap;
  uint32_t base4;
  bf16* pool;               // [M, 64 NP]
  float* ws;                // [16][PR_MAX_M][256] router partial sums, one per k chunk
  int* cnt;                 // arrival counter, a 64-bit route word per token from int 2, block counts from int 72; zero between launches
  const float* bias;
  float* topk_w;            // [M, 8]
  int* topk_ids;            // [M, 8]
  const int* lo;            // this GPU's first expert
  int* meta;
  int* items;
  int* sorted_route;
  int* route_pos;
  int M, KS, NP;
  float mult, eps;
};

__device__ __forceinline__ void compact_routes(const PrArgs& a, int lane, unsigned long long* words) {
  static_assert(MAXE == 32, "compact_routes: one lane per local expert");
  __shared__ int s_ids[PR_MAX_M * TOPK];
  __shared__ int s_base[MAXE], s_cur[MAXE], s_cnt[MAXE];
  const int n_routes = a.M * TOPK;
  for (int i = lane; i < MAXE * MID_PASSES; i += 32) a.meta[MID_READY + i] = 0;
  s_cnt[lane] = 0;
  s_cur[lane] = 0;
  if (lane < a.M) {
    unsigned long long v;
    do v = ld_acquire_u64(words + lane);
    while (!(v >> 63));
    words[lane] = 0ull;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s_ids[lane * TOPK + k] = (int)(v >> (6 * k)) & 63;
  }
  __syncwarp();
  for (int r = lane; r < n_routes; r += 32) {
    const int e = s_ids[r];
    if (e < MAXE) atomicAdd(&s_cnt[e], 1);
  }
  __syncwarp();
  const int c = s_cnt[lane];
  const int ni = (c + MT_ITEM - 1) / MT_ITEM;
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const int excl = incl - c;
  s_base[lane] = excl;
  // At M <= 32, total slots/items/paired entries are <= 32/63/47: byte sums cannot carry.
  const unsigned record = (unsigned(c) << 24) | (unsigned((ni + 1) >> 1) << 16) | (unsigned(ni) << 8) | 1u;
  unsigned prefix = 0u, totals = 0u;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const unsigned peer = __shfl_sync(0xffffffffu, record, j);
    const int cj = int(peer >> 24);
    const unsigned fields = peer & 0x00ffffffu;
    const bool before = cj > c || (cj == c && j < lane);
    prefix += before ? fields : 0u;
    totals += fields;
  }
  const int slot = int(prefix & 255u), istart = int((prefix >> 8) & 255u);
  const int estart = int(prefix >> 16), nitems = int((totals >> 8) & 255u), nent = int(totals >> 16);
  const int n = __popc(__ballot_sync(0xffffffffu, c > 0));
  if (c > 0) {
    a.meta[1 + slot] = lane;
    a.meta[1 + MAXE + slot] = excl;
    a.meta[1 + 2 * MAXE + slot] = c;
  }
  for (int k = 0; k < ni; ++k) a.items[istart + k] = ((k * MT_ITEM) << 5) | slot;
  const bool tab = a.M > 8;  // _route_buffers sizes the table at T=9..32
  if (tab) {
    for (int k = 0; 2 * k < ni; ++k)
      reinterpret_cast<int4*>(a.meta + MID_TAB + 4)[estart + k] =
          make_int4(lane, excl + 2 * MT_ITEM * k, min(2 * MT_ITEM, c - 2 * MT_ITEM * k), slot * MID_PASSES + 2 * k);
  }
  if (lane == 0) {
    a.meta[0] = n;
    a.meta[NITEMS] = nitems;
    if (tab) a.meta[MID_TAB] = nent;
  }
  __syncwarp();
  for (int r = lane; r < n_routes; r += 32) {
    const int e = s_ids[r];
    int p = -1;
    if (e < MAXE) {
      p = s_base[e] + atomicAdd(&s_cur[e], 1);
      a.sorted_route[p] = r;
    }
    a.route_pos[r] = p;
  }
}

constexpr int RT_WARPS = 2, RP_THREADS = 1024, RC_MAX_M = 1024, RC_HT = 32, RC_WT = 64, NWIDE = NITEMS + 1;
constexpr int MID33_MAX_M = 36;  // mid33 (t-1036): route_compact's mid16 routes up to here (items <= M + 28)

struct RcArgs {
  const float* logits;  // [M, 256]: the router's output
  const float* bias;
  float* topk_w;        // [M, 8]
  int* topk_ids;        // [M, 8]
  const int* lo;        // this GPU's first expert
  int* meta;
  int* items;
  int* sorted_route;
  int* route_pos;
  int M, E;
  float mult, eps;
  bool wide;
  long long* dbg;
};
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

template <int W>
__global__ void __launch_bounds__(W * 32) route_topk_kernel(const RcArgs a) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int lane = threadIdx.x & 31;
  float4 bias4[2];
  route_bias4(a.bias, lane, bias4);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // the router's logits
  if (a.dbg && threadIdx.x == 0 && blockIdx.x == 0) a.dbg[0] = gtime();
  for (int tok = blockIdx.x * W + (threadIdx.x >> 5); tok < a.M; tok += gridDim.x * W) {
    float logit[8];
    const float* row = a.logits + static_cast<size_t>(tok) * NE;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const float4 l4 = __ldcg(reinterpret_cast<const float4*>(row + v * 128 + lane * 4));
      logit[4 * v] = l4.x;
      logit[4 * v + 1] = l4.y;
      logit[4 * v + 2] = l4.z;
      logit[4 * v + 3] = l4.w;
    }
    int id;
    float w;
    route_token_packed(logit, bias4, lane, a.mult, a.eps, id, w);
    if (lane < TOPK) {
      a.topk_ids[tok * TOPK + lane] = id;
      a.topk_w[tok * TOPK + lane] = w;
    }
  }
  if (a.dbg && threadIdx.x == 0 && blockIdx.x == 0) a.dbg[1] = gtime();
}

// MID (mid33, t-1036): T=33..36 routes for mid16: 8-token items, only mid16's ready counts zeroed, and
// route_kernel's vs-prodtable entries with .w = the entry's own index (one ready count per entry, < 128).
template <bool MID>
__global__ void __launch_bounds__(RP_THREADS) route_pack_kernel(const RcArgs a) {
  constexpr int NT = RP_THREADS, CH = MID ? MT_ITEM : RC_HT;
  __shared__ int s_ids[RC_MAX_M * TOPK];
  __shared__ int s_cnt[MAXE], s_ni[MAXE], s_base[MAXE], s_cur[MAXE];
  const int tid = threadIdx.x;
  if (tid < MAXE) {
    s_cnt[tid] = 0;
    s_cur[tid] = 0;
  }
  const int lo = __ldg(a.lo);
  const int n_routes = a.M * TOPK;
  const int nzero = MID ? 1 + MAXE * MID_PASSES : 1 + max(2 * (MAXE + (n_routes + RC_HT - 1) / RC_HT), MAXE * MID_PASSES);
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // route_topk_kernel's picks
  // t-1025 rptrigB: the hot grid (programmatic dependent, waits at its entry) may launch now.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = tid; i < nzero; i += NT) a.meta[QCTR + i] = 0;
  if (a.dbg && tid == 0) a.dbg[2] = gtime();
#pragma unroll 4
  for (int r = tid; r < n_routes; r += NT) {
    const int e = (__ldcg(a.topk_ids + r) - lo) & 255;
    s_ids[r] = e;
    if (e < a.E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (a.dbg && tid == 0) a.dbg[3] = gtime();
  int c = 0, ni = 0, excl = 0;
  bool split = false;
  if (tid < 32) {
    c = s_cnt[tid];
    split = !MID && a.wide && c > RC_HT;
    ni = split ? (c + RC_WT - 1) / RC_WT : (c + CH - 1) / CH;
    s_ni[tid] = ni;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    excl = incl - c;
    s_base[tid] = excl;
  }
  __syncthreads();
  if (tid < 32) {
    int slot = 0, istart = 0, nitems = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = s_cnt[j], nj = s_ni[j];
      const bool before = cj > c || (cj == c && j < tid);
      slot += before;
      istart += before ? nj : 0;
      nitems += nj;
    }
    const int n = __popc(__ballot_sync(0xffffffffu, c > 0));
    if (c > 0) {
      a.meta[1 + slot] = tid;
      a.meta[1 + MAXE + slot] = excl;
      a.meta[1 + 2 * MAXE + slot] = c;
    }
    for (int k = 0; k < ni; ++k)
      a.items[istart + k] = split ? ((k * c / ni) << 12) | (((k + 1) * c / ni - k * c / ni) << 5) | slot
                                  : ((k * CH) << 5) | slot;
    if constexpr (MID) {  // route_kernel's ch == MT entries (16 tokens each); .w: this entry's own ready count
      int estart = 0, nent = 0;
#pragma unroll 1
      for (int j = 0; j < 32; ++j) {  // rolled, beside the unrolled slot scan: no extra live registers there
        const int cj = s_cnt[j], ej = (s_ni[j] + 1) >> 1;
        estart += (cj > c || (cj == c && j < tid)) ? ej : 0;
        nent += ej;
      }
      for (int k = 0; 2 * k < ni; ++k)
        reinterpret_cast<int4*>(a.meta + MID_TAB + 4)[estart + k] =
            make_int4(tid, excl + 2 * MT_ITEM * k, min(2 * MT_ITEM, c - 2 * MT_ITEM * k), estart + k);
      if (tid == 0) a.meta[MID_TAB] = nent;
    }
    int nwide = split ? ni : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nwide += __shfl_xor_sync(0xffffffffu, nwide, o);
    if (tid == 0) {
      a.meta[0] = n;
      a.meta[NITEMS] = nitems;
      a.meta[NWIDE] = nwide;
    }
  }
  if (a.dbg && tid == 0) a.dbg[4] = gtime();
  for (int r = tid; r < n_routes; r += NT) {
    const int e = s_ids[r];
    int p = -1;
    if (e < a.E) {
      p = s_base[e] + atomicAdd(&s_cur[e], 1);
      a.sorted_route[p] = r;
    }
    a.route_pos[r] = p;
  }
  if (a.dbg) {
    __syncthreads();
    if (tid == 0) a.dbg[5] = gtime();
  }
}

template <int MT, int STAGES>
struct Pr {
  static constexpr int WL = 6144, WR = 64 * 128, XB = MT * 128;
  static constexpr int WS = 2 * WL, SB = WS + 2 * XB;  // a slot's weight bytes, a slot's bytes
  static constexpr int FR = MT / 2;                    // FP32 accumulators per thread
  static constexpr int SLOT = FR * 128 * 4;            // one warpgroup's FP32 set, bytes
  static constexpr int RED = STAGES * SB, XCH = RED + SLOT, RX = XCH + 3 * SLOT;
  static constexpr int SMEM = RX + 2 * SLOT + 1024;
  static constexpr int THREADS = 10 * 32;
  static_assert(SB % 1024 == 0 && WS % 1024 == 0 && WR <= WS && (MT == 16 || MT == 32), "pr: bad tile");
};

template <int MT, int STAGES>
__global__ void __launch_bounds__(Pr<MT, STAGES>::THREADS, 1)
pr_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ PrArgs a) {
  using P = Pr<MT, STAGES>;
  constexpr int WL = P::WL, WR = P::WR, XB = P::XB, WS = P::WS, SB = P::SB, FR = P::FR;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * STAGES];
  __shared__ __align__(8) uint64_t red_bar, rx_bar;
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u;
  unsigned char* const sp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[STAGES]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, split = blockIdx.y, S = gridDim.y, M = a.M, KS = a.KS;
  const int cta = rb * S + split, ncta = gridDim.x * S;
  const int rc = ncta / ROUTER_BLOCKS, rk = KS / rc, rj = cta / rc, rq = cta % rc;
  const int k0 = split * (KS / S), np = KS / S / 2, ns = rk + np;
  if (tid == 256) asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8);  // every consumer warp frees the stage
    }
    mbar_init(smem_u32(&rx_bar), 256);  // every consumer thread leaves its router sums
    if (S > 1 && split == 0) {
      mbar_init(smem_u32(&red_bar), 1);
      mbar_expect_tx(smem_u32(&red_bar), (S - 1) * ((MT == 16 || MT == 32) ? P::SLOT / 2 : P::SLOT));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (warp == 8) {
    constexpr bool SPLITX = MT == 32;
    if (lane == 0 || (SPLITX && lane == 1)) {
      const unsigned char* rsrc = a.wr + ((size_t)rj * KS + (size_t)rq * rk) * WR;
      const unsigned char* psrc = a.pl + ((size_t)rb * KS + k0) * WL;
      auto weights = [&](int i, uint32_t dst, uint32_t bar) {
        if (i < rk) {
          mbar_expect_tx(bar, WR + XB);
          bulk_load(dst, rsrc + (size_t)i * WR, WR, bar);
        } else {
          mbar_expect_tx(bar, WS + 2 * XB);
          bulk_load(dst, psrc + (size_t)(i - rk) * WS, WS, bar);
        }
      };
      auto xbox = [&](int i, uint32_t dst, uint32_t bar) {
        if (i < rk) {
          tma_load_2d(dst + WS, &xm, bar, (rq * rk + i) * 64, 0);
        } else {
#pragma unroll
          for (int u = 0; u < 2; ++u) tma_load_2d(dst + WS + u * XB, &xm, bar, (k0 + 2 * (i - rk) + u) * 64, 0);
        }
      };
      const int pre = ns < STAGES ? ns : STAGES;
      if (lane == 0) {
        for (int i = 0; i < pre; ++i) weights(i, sb + i * SB, full0 + 8 * i);
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        for (int i = SPLITX ? pre : 0; i < ns; ++i) {
          const int s = i % STAGES;
          const uint32_t dst = sb + s * SB, bar = full0 + 8 * s;
          if (i >= STAGES) {
            mbar_wait(empty0 + 8 * s, ((i / STAGES) - 1) & 1);
            weights(i, dst, bar);
          }
          xbox(i, dst, bar);
        }
      } else {  // SPLITX lane 1: complete_tx only; lane 0's arrive.expect_tx holds each phase
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        for (int i = 0; i < pre; ++i) xbox(i, sb + i * SB, full0 + 8 * i);
      }
    }
    return;
  }
  if (warp < 8) {
    const int wg = warp >> 2, wq = warp & 3, tw = tid & 127;
    {
      float racc[FR];
#pragma unroll
      for (int e = 0; e < FR; ++e) racc[e] = 0.f;
      for (int i = 0; i < rk; ++i) {
        const int s = i % STAGES;
        mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
        const uint32_t wb = sb + s * SB + 64 * wg, xb = sb + s * SB + WS + 64 * wg;
        reg_fence(racc);
        wg_fence();
        wgmma<MT>(racc, gmma_desc(wb), gmma_desc(xb));
        wgmma<MT>(racc, gmma_desc(wb + 32), gmma_desc(xb + 32));
        wg_commit();
        wg_wait<1>();
        if (i > 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
        }
      }
      wg_wait<0>();
      reg_fence(racc);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * ((rk - 1) % STAGES));
      float4* rx = reinterpret_cast<float4*>(sp + P::RX);
#pragma unroll
      for (int q = 0; q < FR / 4; ++q)
        rx[(wg * (FR / 4) + q) * 128 + tw] = make_float4(racc[4 * q], racc[4 * q + 1], racc[4 * q + 2], racc[4 * q + 3]);
      mbar_arrive(smem_u32(&rx_bar));
    }
    const int g = lane >> 2, c = lane & 3;
    const uint2 none = make_uint2(0xffffu, 0u);
    const uint2* ep = a.pesc + ((size_t)(rb * 4 + wq) * S + split) * a.pcap;
    const uint2 ent = lane < a.pcap ? __ldg(ep + lane) : none;
    float cv[FR], cw[FR];  // per accumulator: the sum of -x v' and of x w over its escapes
#pragma unroll
    for (int e = 0; e < FR; ++e) cv[e] = cw[e] = 0.f;
    float part[4][FR];  // one accumulator set per k16 step, so a stage's wgmmas do not wait on each other
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int e = 0; e < FR; ++e) part[q][e] = 0.f;
    auto escapes = [&](uint2 en, int kst, const unsigned char* xbx) {
      const int ek = (int)(en.x & 0xffffu);
      unsigned hit = __ballot_sync(0xffffffffu, ek >= kst && ek < kst + 64);
      while (hit) {
        const int srcl = __ffs(hit) - 1;
        hit &= hit - 1;
        const uint32_t ex = __shfl_sync(0xffffffffu, en.x, srcl), ey = __shfl_sync(0xffffffffu, en.y, srcl);
        const int er = (int)(ex >> 16), kc = (int)(ex & 0xffffu) - kst;
        if (g == (er & 7)) {
          const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
          const int hh = (er & 8) ? 2 : 0;  // row g + 8: accumulators 4j + 2 + e, row g: 4j + e
#pragma unroll
          for (int j = 0; j < MT / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tok = 8 * j + 2 * c + e;
              const float xv = __bfloat162float(
                  *reinterpret_cast<const bf16*>(xbx + tok * 128 + ((((kc >> 3) ^ tok) & 7) << 4) + (kc & 7) * 2));
              if (hh) {
                cv[4 * j + 2 + e] = fmaf(-xv, vv, cv[4 * j + 2 + e]);
                cw[4 * j + 2 + e] = fmaf(xv, wv, cw[4 * j + 2 + e]);
              } else {
                cv[4 * j + e] = fmaf(-xv, vv, cv[4 * j + e]);
                cw[4 * j + e] = fmaf(xv, wv, cw[4 * j + e]);
              }
            }
        }
      }
    };
    uint32_t ab0[4][4], ab1[4][4];  // A fragments, stages alternate (wait_group 1 frees the older)
    auto stage = [&](int p, uint32_t (&ab)[4][4]) {
      const int i = rk + p, s = i % STAGES;
      mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
      const unsigned char* st = sp + s * SB;
      const unsigned char* un = st + wg * WL;
      const uint4 la = *reinterpret_cast<const uint4*>(un + 16 * tw);
      const uint4 lb = *reinterpret_cast<const uint4*>(un + 2048 + 16 * tw);
      const uint4 cq = *reinterpret_cast<const uint4*>(un + 4096 + 16 * tw);
      dec8(la.x, la.y, cq.x, a.base4, ab[0]);
      dec8(la.z, la.w, cq.y, a.base4, ab[1]);
      dec8(lb.x, lb.y, cq.z, a.base4, ab[2]);
      dec8(lb.z, lb.w, cq.w, a.base4, ab[3]);
#pragma unroll
      for (int q = 0; q < 4; ++q) reg_fence(part[q]);
      wg_fence();
      const uint32_t xb = sb + s * SB + WS + wg * XB;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(part[kk], ab[kk], gmma_desc(xb + kk * 32));
      wg_commit();
      // The escape walk below reads only this stage's x box, so the previous slot frees before it.
      wg_wait<1>();
      if (p > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      }
      const int kst = (k0 + 2 * p + wg) * 64;
      const unsigned char* xbx = st + WS + wg * XB;
      escapes(ent, kst, xbx);
      for (int e0 = 32; e0 < a.pcap; e0 += 32) escapes(e0 + lane < a.pcap ? __ldg(ep + e0 + lane) : none, kst, xbx);
    };
    int p = 0;
    for (; p + 1 < np; p += 2) {
      stage(p, ab0);
      stage(p + 1, ab1);
    }
    if (p < np) stage(p, ab0);
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < 4; ++q) reg_fence(part[q]);
    float sum[FR];
#pragma unroll
    for (int e = 0; e < FR; ++e) sum[e] = (part[0][e] + part[1][e]) + (part[2][e] + part[3][e]);
    float4* xch = reinterpret_cast<float4*>(sp + P::XCH);
    if (wg == 1) {
#pragma unroll
      for (int q = 0; q < FR / 4; ++q) {
        xch[q * 128 + tw] = make_float4(sum[4 * q], sum[4 * q + 1], sum[4 * q + 2], sum[4 * q + 3]);
        xch[(FR / 4 + q) * 128 + tw] = make_float4(cv[4 * q], cv[4 * q + 1], cv[4 * q + 2], cv[4 * q + 3]);
        xch[(FR / 2 + q) * 128 + tw] = make_float4(cw[4 * q], cw[4 * q + 1], cw[4 * q + 2], cw[4 * q + 3]);
      }
    }
    consumers_sync();
    if (wg == 1) return;
#pragma unroll
    for (int q = 0; q < FR / 4; ++q) {
      const float4 s1 = xch[q * 128 + tw], v1 = xch[(FR / 4 + q) * 128 + tw], w1 = xch[(FR / 2 + q) * 128 + tw];
      const float s1a[4] = {s1.x, s1.y, s1.z, s1.w}, v1a[4] = {v1.x, v1.y, v1.z, v1.w}, w1a[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int e = 4 * q + r;
        sum[e] = ((sum[e] + s1a[r]) + (cv[e] + v1a[r])) + (cw[e] + w1a[r]);
      }
    }
    if (S > 1) {
      if (split != 0) {
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // rank 0 has started and armed red_bar
        const uint32_t rbar = mapa(smem_u32(&red_bar), 0);
        if constexpr ((MT == 16 || MT == 32)) {
#pragma unroll
          for (int q = 0; q < FR / 8; ++q) {
            const uint4 v = make_uint4(pack_bf16x2(sum[8 * q], sum[8 * q + 1]),
                                      pack_bf16x2(sum[8 * q + 2], sum[8 * q + 3]),
                                      pack_bf16x2(sum[8 * q + 4], sum[8 * q + 5]),
                                      pack_bf16x2(sum[8 * q + 6], sum[8 * q + 7]));
            st_async_bf16_v4(mapa(sb + P::RED + (q * 128 + tid) * 16, 0), rbar, v);
          }
        } else {
#pragma unroll
          for (int q = 0; q < FR / 4; ++q)
            st_async_v4(mapa(sb + P::RED + (q * 128 + tid) * 16, 0), rbar, sum[4 * q], sum[4 * q + 1], sum[4 * q + 2],
                        sum[4 * q + 3]);
        }
        return;
      }
      mbar_wait(smem_u32(&red_bar), 0);
      if constexpr ((MT == 16 || MT == 32)) {
        const uint4* red = reinterpret_cast<const uint4*>(sp + P::RED);
#pragma unroll
        for (int q = 0; q < FR / 8; ++q) {
          const uint4 v = red[q * 128 + tid];
          const uint32_t pair[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            sum[8 * q + 2 * r] += __uint_as_float(pair[r] << 16);
            sum[8 * q + 2 * r + 1] += __uint_as_float(pair[r] & 0xffff0000u);
          }
        }
      } else {
        const float4* red = reinterpret_cast<const float4*>(sp + P::RED);
#pragma unroll
        for (int q = 0; q < FR / 4; ++q) {
          const float4 v = red[q * 128 + tid];
          sum[4 * q] += v.x;
          sum[4 * q + 1] += v.y;
          sum[4 * q + 2] += v.z;
          sum[4 * q + 3] += v.w;
        }
      }
    }
    bf16* dst = a.pool + rb * 64 + warp * 16 + g;
    const int ldo = 64 * a.NP;
#pragma unroll
    for (int j = 0; j < MT / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * c + e;
          if (tok < M) dst[(size_t)tok * ldo + 8 * h] = __float2bfloat16_rn(sum[4 * j + 2 * h + e]);
        }
    return;
  }
  mbar_wait(smem_u32(&rx_bar), 0);
  {
    const float4* rx = reinterpret_cast<const float4*>(sp + P::RX);
    const int t = lane & 3;
    float* part = a.ws + (size_t)rq * PR_MAX_M * NE + 32 * rj + (lane >> 2);
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int j = 0; j < MT / 8; ++j) {
        const float4 u0 = rx[j * 128 + 32 * w + lane], u1 = rx[(FR / 4 + j) * 128 + 32 * w + lane];
        const int tok = 8 * j + 2 * t;
        if (tok < M) part[(size_t)tok * NE + 8 * w] = (u0.x + u1.x) + (u0.z + u1.z);
        if (tok + 1 < M) part[(size_t)(tok + 1) * NE + 8 * w] = (u0.y + u1.y) + (u0.w + u1.w);
      }
  }
  __syncwarp();
  constexpr bool BLOCKS = MT == 16;
  // vs-prredrel: one release reduction publishes the warp's partial stores (ordered before it by the warp sync,
  // release is cumulative) in place of __threadfence + a returning atomicAdd; readers keep their ld.acquire
  if (lane == 0)
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(a.cnt + (BLOCKS ? PR_BLOCK_CNT + rj : 0)) : "memory");
  if (cta >= M) return;
  const int tok = cta;
  float logit[8];
  if constexpr (BLOCKS) {
    const int* const ready = a.cnt + PR_BLOCK_CNT + (lane >> 3);  // half v's block count: ready[4 v]
    const float* const src = a.ws + (size_t)tok * NE + lane * 4;
    auto half = [&](int v) {
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q = 0; q < rc; ++q) {
        const float4 p = __ldcg(reinterpret_cast<const float4*>(src + (size_t)q * PR_MAX_M * NE + v * 128));
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      return sum;
    };
    int first;
    for (;;) {
      if (__all_sync(0xffffffffu, ld_acquire(ready) >= rc)) {
        first = 0;
        break;
      }
      if (__all_sync(0xffffffffu, ld_acquire(ready + 4) >= rc)) {
        first = 1;
        break;
      }
      __nanosleep(64);
    }
    const float4 s0 = half(first);
    while (!__all_sync(0xffffffffu, ld_acquire(ready + 4 * (first ^ 1)) >= rc)) __nanosleep(64);
    const float4 s1 = half(first ^ 1);
    const float4 lo = first ? s1 : s0, hi = first ? s0 : s1;
    logit[0] = lo.x;
    logit[1] = lo.y;
    logit[2] = lo.z;
    logit[3] = lo.w;
    logit[4] = hi.x;
    logit[5] = hi.y;
    logit[6] = hi.z;
    logit[7] = hi.w;
  } else {
    // vs-prcntl0: lane 0 alone polls the all-CTA count; the warp barrier passes its acquire to the other lanes
    if (lane == 0)
      while (ld_acquire(a.cnt) < ncta) __nanosleep(64);
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q = 0; q < rc; ++q) {
        const float4 p = __ldcg(reinterpret_cast<const float4*>(a.ws + ((size_t)q * PR_MAX_M + tok) * NE + v * 128 + lane * 4));
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      logit[4 * v] = sum.x;
      logit[4 * v + 1] = sum.y;
      logit[4 * v + 2] = sum.z;
      logit[4 * v + 3] = sum.w;
    }
  }
  int id;
  float w;
  route_token(logit, a.bias, lane, a.mult, a.eps, id, w);
  if (lane < TOPK) {
    a.topk_ids[tok * TOPK + lane] = id;
    a.topk_w[tok * TOPK + lane] = w;
  }
  unsigned long long* const words = reinterpret_cast<unsigned long long*>(a.cnt + 2);
  const unsigned le = min((unsigned)(id - __ldg(a.lo)) & 255u, (unsigned)MAXE);
  unsigned long long pk = lane < TOPK ? (unsigned long long)le << (6 * lane) : 0ull;
#pragma unroll
  for (int o = 1; o < TOPK; o <<= 1) pk |= __shfl_xor_sync(0xffffffffu, pk, o);
  if (lane == 0) st_relaxed_u64(words + tok, pk | (1ull << 63));
  if (tok != 0) return;
  compact_routes(a, lane, words);
  if constexpr (BLOCKS) {
    if ((lane & 7) == 0) {
      a.cnt[PR_BLOCK_CNT + (lane >> 3)] = 0;
      a.cnt[PR_BLOCK_CNT + 4 + (lane >> 3)] = 0;
    }
  } else if (lane == 0) {
    a.cnt[0] = 0;
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr) ==
                    cudaSuccess && qr == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

template <int MT, int STAGES>
void launch_pr(const at::Tensor& x, const PrArgs& a, int splits) {
  using P = Pr<MT, STAGES>;
  constexpr int smem = P::SMEM;
  static_assert(smem + 2048 <= 227 * 1024, "pr: smem");  // + the barriers and compact_routes' arrays
  const int rc = a.NP * splits / ROUTER_BLOCKS;
  TORCH_CHECK((splits == 1 || splits == 2) && a.KS % (2 * splits) == 0 && a.NP * splits % ROUTER_BLOCKS == 0 &&
                  rc >= 1 && rc <= 16 && a.KS % rc == 0 && a.M <= a.NP * splits, "pr: bad split");
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pr_kernel<MT, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1);
  TORCH_CHECK(m >= 1 && m <= MT, "pr: token count past the tile");
  CUtensorMap xm;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)MT};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "pr: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.NP, splits);
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[na].val.programmaticStreamSerializationAllowed = 1;
  ++na;
  if (splits > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = splits;
    attr[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pr_kernel<MT, STAGES>, xm, a));
}
}  // namespace

void pr_forward(at::Tensor x, at::Tensor wr, at::Tensor pl, at::Tensor pesc, int64_t base4, at::Tensor pool,
                at::Tensor ws, at::Tensor cnt, at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo,
                at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos, int64_t plan,
                int64_t splits, double mult, double eps) {
  const int m = (int)x.size(0), k = (int)x.size(1), np = (int)pool.size(1) / 64;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && k % 64 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && m <= PR_MAX_M, "pr: bad x");
  TORCH_CHECK(wr.is_contiguous() && wr.numel() * wr.element_size() == (int64_t)ROUTER_BLOCKS * 64 * k * 2,
              "pr: bad router units");
  TORCH_CHECK(pl.is_contiguous() && pl.numel() * pl.element_size() == (int64_t)np * (k / 64) * 6144 &&
                  pool.is_contiguous() && pool.size(0) == m && pool.size(1) == 64 * np, "pr: bad pooler units/output");
  TORCH_CHECK(pesc.scalar_type() == at::kInt && pesc.is_contiguous() && pesc.dim() == 4 && pesc.size(0) == 4 * np &&
                  pesc.size(1) == splits && pesc.size(2) >= 1 && pesc.size(3) == 2, "pr: bad pooler escapes");
  TORCH_CHECK(ws.numel() >= 16 * PR_MAX_M * NE && cnt.numel() >= PR_BLOCK_CNT + ROUTER_BLOCKS &&
                  reinterpret_cast<uintptr_t>(cnt.data_ptr()) % 8 == 0, "pr: bad router workspace");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_w.is_contiguous() && topk_ids.numel() == m * TOPK &&
                  topk_w.numel() == m * TOPK, "pr: bad top-k outputs");
  TORCH_CHECK(m <= 8 || (meta.numel() >= MID_TAB + 4 + 4 * 64 && reinterpret_cast<uintptr_t>(meta.data_ptr()) % 16 == 0),
              "pr: meta holds the paired-entry table (vs-prodtable)");
  PrArgs a;
  a.wr = reinterpret_cast<const unsigned char*>(wr.data_ptr());
  a.pl = reinterpret_cast<const unsigned char*>(pl.data_ptr());
  a.pesc = reinterpret_cast<const uint2*>(pesc.data_ptr());
  a.pcap = (int)pesc.size(2);
  a.base4 = (uint32_t)base4;
  a.pool = reinterpret_cast<bf16*>(pool.data_ptr());
  a.ws = ws.data_ptr<float>();
  a.cnt = cnt.data_ptr<int>();
  a.bias = bias.data_ptr<float>();
  a.topk_w = topk_w.data_ptr<float>();
  a.topk_ids = topk_ids.data_ptr<int>();
  a.lo = lo.data_ptr<int>();
  a.meta = meta.data_ptr<int>();
  a.items = items.data_ptr<int>();
  a.sorted_route = sorted_route.data_ptr<int>();
  a.route_pos = route_pos.data_ptr<int>();
  a.M = m;
  a.KS = k / 64;
  a.NP = np;
  a.mult = (float)mult;
  a.eps = (float)eps;
  switch (plan) {
@PR_CASES@
  }
  TORCH_CHECK(false, "pr_forward: unknown plan");
}

void route_compact(at::Tensor logits, at::Tensor bias, at::Tensor topk_w, at::Tensor topk_ids, at::Tensor lo,
                   at::Tensor meta, at::Tensor items, at::Tensor sorted_route, at::Tensor route_pos,
                   int64_t n_local, bool wide, bool mid, double mult, double eps, at::Tensor dbg) {
  const int m = (int)logits.size(0);
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.is_contiguous() && logits.dim() == 2 &&
                  logits.size(1) == NE && m > 32 && m <= RC_MAX_M, "route_compact: logits [33..1024, 256] FP32");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == NE, "route_compact: bias");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_w.is_contiguous() && topk_ids.numel() == m * TOPK &&
                  topk_w.numel() == m * TOPK && route_pos.numel() == m * TOPK && sorted_route.numel() >= m * TOPK,
              "route_compact: bad top-k or route buffers");
  TORCH_CHECK(n_local >= 1 && n_local <= MAXE &&
                  meta.numel() >= QCTR + 1 + std::max(2 * (MAXE + (m * TOPK + RC_HT - 1) / RC_HT), MAXE * MID_PASSES),
              "route_compact: bad local experts or meta");
  TORCH_CHECK(!mid || (m <= MID33_MAX_M && !wide && items.numel() >= 64 && meta.numel() >= MID_TAB + 4 + 4 * 64 &&
                       reinterpret_cast<uintptr_t>(meta.data_ptr()) % 16 == 0),
              "route_compact: mid33 routes need M <= 36, no wide items, 64 items and the paired-entry table");
  RcArgs a;
  a.logits = logits.data_ptr<float>();
  a.bias = bias.data_ptr<float>();
  a.topk_w = topk_w.data_ptr<float>();
  a.topk_ids = topk_ids.data_ptr<int>();
  a.lo = lo.data_ptr<int>();
  a.meta = meta.data_ptr<int>();
  a.items = items.data_ptr<int>();
  a.sorted_route = sorted_route.data_ptr<int>();
  a.route_pos = route_pos.data_ptr<int>();
  a.M = m;
  a.E = (int)n_local;
  a.mult = (float)mult;
  a.eps = (float)eps;
  a.wide = wide;
  a.dbg = dbg.numel() >= 8 ? reinterpret_cast<long long*>(dbg.data_ptr()) : nullptr;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cfg.gridDim = dim3((m + RT_WARPS - 1) / RT_WARPS);
  cfg.blockDim = dim3(RT_WARPS * 32);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, route_topk_kernel<RT_WARPS>, a));
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(RP_THREADS);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mid ? route_pack_kernel<true> : route_pack_kernel<false>, a));
}
"""


def _pr_router_pack(router):
    """The router's hi/lo blocks, unit-major: [8][K/64][64 rows][8 groups of 8 k], the groups of row r
    permuted so physical group p holds logical group p ^ (r % 8). Block j row 16w + 8h + g is expert
    32j + 8w + g's hi (h = 0) or lo (h = 1) row. Values do not change."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    k = router.shape[1]
    w = torch.stack((hi, lo)).view(2, N_EXPERTS // 32, 4, 8, k).permute(1, 2, 0, 3, 4).reshape(-1, k)
    n = w.shape[0]
    t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    src = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] & 7)
    return t[:, :, r[:, None], src, :].contiguous().view(n, k)


def _pr_pool_pack(pooler, splits):
    """The pooler's 12-bit units (_sab12_pack, which checks the round trip) with the escape table regrouped
    by K split: int32 [N/16][splits][cap][2], split s holding its 16-row group's escapes whose k step is in
    [s KS / splits, (s + 1) KS / splits), in row-major order; unused slots {0xffff, 0}. Raises unless the
    regrouped table holds exactly _sab12_pack's escapes, each in its own split."""
    wp, esc, base4 = _sab12_pack(pooler)
    n, k = pooler.shape
    dev = pooler.device
    e = esc.view(-1, 2)
    grp = torch.arange(n // 16, device=dev).repeat_interleave(esc.shape[1])
    used = e[:, 0] != 0xFFFF
    e, grp = e[used], grp[used]

    def entries(g, ent):
        ent = ent.to(torch.int64)
        return torch.sort((g.to(torch.int64) << 52) | ((ent[:, 0] & 0xFFFFF) << 32) | (ent[:, 1] & 0xFFFFFFFF)).values

    ref = entries(grp, e)
    key = grp * splits + ((e[:, 0] & 0xFFFF) // 64) // (k // 64 // splits)
    order = torch.argsort(key, stable=True)
    e, key = e[order], key[order]
    counts = torch.bincount(key, minlength=n // 16 * splits)
    cap = max(1, int(counts.max()) if key.numel() else 0)
    table = torch.tensor([0xFFFF, 0], dtype=torch.int32, device=dev).repeat(n // 16 * splits, cap, 1)
    slot = torch.arange(key.numel(), device=dev) - (counts.cumsum(0) - counts)[key]
    table[key, slot] = e
    table = table.view(n // 16, splits, cap, 2)
    live = table[..., 0] != 0xFFFF
    g2 = torch.arange(n // 16, device=dev)[:, None, None].expand_as(live)[live]
    s2 = torch.arange(splits, device=dev)[None, :, None].expand_as(live)[live]
    te = table[live]
    if not torch.equal(((te[:, 0].to(torch.int64) & 0xFFFF) // 64) // (k // 64 // splits), s2):
        raise RuntimeError("pr pooler: an escape sits outside its K split")
    if not torch.equal(entries(g2, te), ref):
        raise RuntimeError("pr pooler: the regrouped escapes differ from _sab12_pack's")
    return wp, table, base4


POOL_ROUTER_MIN_M, POOL_ROUTER_MAX_M = 9, 32
POOL_ROUTER_PLANS = {16: 8, 32: 8}
POOL_ROUTER_SPLITS = 2
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_EPS = 1e-15


def _pr_keys():
    """Kernel template keys (MT, STAGES) of the plans, in dispatch order."""
    return sorted({(mt, stages) for mt, stages in POOL_ROUTER_PLANS.items()})


def _pool_router(x, local_start, routes, state):
    """(pooler output BF16 [T, 4096], top-k weights FP32 [T, 8], top-k ids int32 [T, 8]); fills routes."""
    m = x.shape[0]
    mt = 16 if m <= 16 else 32
    stages = POOL_ROUTER_PLANS[mt]
    dev = x.device
    pool = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    topk_w = torch.empty((m, TOP_K), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
    ws, cnt = state["projection_scratch"]["pool_router"]
    pl, pesc, base4 = state["pr_l12"]
    state["pr_ext"].pr_forward(x.contiguous(), state["pr_w"], pl, pesc, base4, pool, ws, cnt, state["router_bias"],
                               topk_w, topk_ids, local_start, *routes, _pr_keys().index((mt, stages)),
                               POOL_ROUTER_SPLITS, ROUTER_MULTIPLIER, ROUTE_EPS)
    return pool, topk_w, topk_ids


def _wgmma_src(n):
    """wgmma.m64n{n}k16, FP32 += BF16 x BF16, A and B from shared memory, both K-major."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f"template <> __device__ __forceinline__ void wgmma_n<{n}>(float (&d)[{nd}], uint64_t a, uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'%{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f"               : {outs}\n"
            f'               : "l"(a), "l"(b), "r"(1));\n'
            "}\n")


_BIG_DECL = r"""
void ol_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan);
void qb_bf16(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
"""
_BIG_HEAD = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_n(float (&d)[N / 2], uint64_t a, uint64_t b);
"""
_BIG_CU = r"""

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

CUtensorMap bf16_map(void* ptr, int64_t rows, int64_t cols, int box_rows, CUtensorMapL2promotion promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "big: cuTensorMapEncodeTiled failed");
  return map;
}


template <int BN, int BK, int ST>
struct Ol {
  static constexpr int AB = 64 * BK * 2, SB = AB + BN * BK * 2, EPI = BN * 72 * 2;
  static constexpr int SMEM = (ST * SB > EPI ? ST * SB : EPI) + 1024;
  static_assert(BK % 64 == 0 && BN % 16 == 0 && BN <= 256 && SB % 1024 == 0, "ol: bad tile");
  static_assert(SMEM <= 227 * 1024, "ol: shared memory");
};

template <int BN, int BK, int ST>
__global__ void __launch_bounds__(256, 1)
ol_kernel(const __grid_constant__ CUtensorMap xm, const unsigned char* __restrict__ wp, bf16* __restrict__ out, int M,
          int N, int KB) {
  using P = Ol<BN, BK, ST>;
  constexpr int AB = P::AB, SB = P::SB, KU = BK / 64;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[ST]);
  const int tid = threadIdx.x, rt = blockIdx.x, tok0 = blockIdx.y * BN, it = KB / KU;
  const unsigned char* const src = wp + (size_t)rt * KB * 8192;  // this row tile's units, k order
  const uint64_t pw = l2_evict_first(), px = l2_evict_last();
  auto load = [&](int i) {
    const uint32_t st = (uint32_t)(i % ST), bar = full0 + 8 * st;
    mbar_expect_tx(bar, SB);
    bulk_load(sb + st * SB, src + (size_t)i * AB, AB, bar, pw);
    tma_load_3d(sb + st * SB + AB, &xm, bar, 0, tok0, i * KU, px);
  };
  if (tid == 128) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid >= 128 && tid < 192) asm volatile("bar.sync 2, 64;\n" ::: "memory");
  if (tid == 128) {
    for (int i = 0; i < ST && i < it; ++i) {  // prepared, immutable weights: staged before the wait
      mbar_expect_tx(full0 + 8 * i, SB);
      bulk_load(sb + i * SB, src + (size_t)i * AB, AB, full0 + 8 * i, pw);
    }
  } else if (tid == 160) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // x is attention's output
    for (int i = 0; i < ST && i < it; ++i) tma_load_3d(sb + i * SB + AB, &xm, full0 + 8 * i, 0, tok0, i * KU, px);
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // every thread, before any store of out
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < it; ++i) {
        mbar_wait(empty0 + 8 * (i % ST), ((i / ST) - 1) & 1);
        load(i);
      }
  } else {
    float acc[BN / 2];
#pragma unroll
    for (int e = 0; e < BN / 2; ++e) acc[e] = 0.f;
    for (int i = 0; i < it; ++i) {
      const int st = i % ST;
      mbar_wait(full0 + 8 * st, (i / ST) & 1);
      const uint32_t a = sb + st * SB, b = a + AB;
      reg_fence(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk)
        wgmma_n<BN>(acc, gmma_desc(a + (kk / 4) * 8192 + (kk % 4) * 32),
                    gmma_desc(b + (kk / 4) * BN * 128 + (kk % 4) * 32));
      wg_commit();
      wg_wait<1>();
      reg_fence(acc);
      if (i > 0 && i - 1 + ST < it && tid == 0) mbar_arrive(empty0 + 8 * ((i - 1) % ST));
    }
    wg_wait<0>();
    reg_fence(acc);
    asm volatile("bar.sync 1, 128;\n" ::: "memory");  // every consumer warp is past the ring
    const int lane = tid & 31, mi = lane >> 3, i8 = lane & 7, row = 16 * (tid >> 5) + 8 * (mi & 1);
#pragma unroll
    for (int j = 0; j < BN / 8; j += 2) {
      const int tok = 8 * (j + (mi >> 1)) + i8;
      stmatrix_x4_trans(sb + (uint32_t)(2 * (tok * 72 + row)), pack_bf16(acc[4 * j], acc[4 * j + 1]),
                        pack_bf16(acc[4 * j + 2], acc[4 * j + 3]), pack_bf16(acc[4 * j + 4], acc[4 * j + 5]),
                        pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
    }
  }
  __syncthreads();
  for (int q = tid; q < BN * 8; q += 256) {
    const int t = q >> 3, r = (q & 7) * 8;
    if (tok0 + t < M)
      *reinterpret_cast<uint4*>(out + (size_t)(tok0 + t) * N + rt * 64 + r) =
          *reinterpret_cast<const uint4*>(sbp + 2 * (t * 72 + r));
  }
}

template <int BN, int BK, int ST>
void launch_ol(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Ol<BN, BK, ST>;
  auto kern = ol_kernel<BN, BK, ST>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % BK == 0 && x.stride(1) == 1 && x.stride(0) == k &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "ol: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.numel() == (int64_t)n * k && out.size(0) == m && out.stride(1) == 1 &&
                  out.stride(0) == n && out.scalar_type() == at::kBFloat16 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "ol: bad w/out");
  CUtensorMap xm;
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(k / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)k * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)BN, (cuuint32_t)(BK / 64)};
  cuuint32_t es[3] = {1, 1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "ol: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / 64), (unsigned)((m + BN - 1) / BN));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, reinterpret_cast<const unsigned char*>(wp.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, n, k / 64));
}

__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(src), "r"(c0), "r"(c1) : "memory");
}

// t-1055 qbpk-t128: the BF16 row ced30c5c's qb, ported with c69's entry launch_dependents and evict_first
// weights (tune/t1055/mk_qbpk.py; standalone m128 -0.600 us vs c69's qb, t-1056 slot 3 124715Z).
// qkv_gate at 113-128 tokens (qb_kernel; the public NathenFernandes/muse-bf16-proj "qkvbig"
// kernel, its judged config (64, 36, 128, 3, 8, 539, 5)): swap-AB, one CTA per 64 weight rows,
// TM-token tile and K split; the S splits of a row block form a cluster.
//   ring    ST stages, each the [64 rows x 64 k] weight unit (one 8 KB bulk copy at L2 evict first from
//           _qb_pack's repack, swizzle applied by the repack) and the [TM tokens x 64 k] x box (2D TMA over the
//           call's x, 128-byte swizzle; tokens past m read as zero), completing one mbarrier per stage;
//           thread 128 (warpgroup 1) refills a stage once all four consumer warps have freed it.
//   mma     warpgroup 0 issues wgmma m64n{TM}k16 (A = weight unit, B = x box) and keeps DEPTH commit
//           groups in flight.
//   reduce  the TM / 8 accumulator columns (8 tokens each) are dealt round-robin to the S splits:
//           each split st.asyncs the columns it does not own into their owner's shared memory (one
//           slot per sender), waits on an mbarrier for its own columns' bytes, and sums the S
//           partials in split order (deterministic). No global scratch, counter or atomic. The
//           reduce and store are instantiated per cluster rank, so the owned-column tests fold away.
//   store   stmatrix .trans stages each owned column as an [8 tokens x 64 rows] box (128-byte
//           swizzle) in its own region past the reduce slots; one TMA tensor store per box (tokens
//           past m are not written).
template <int TM, int S, int ST>
struct Qb {
  static constexpr int WB = 64 * 128, SB = WB + TM * 128, NJ = TM / 8;
  static constexpr int OWN = (NJ + S - 1) / S * 128;  // float4 slots per sender at an owner
  static constexpr int SMEM = ST * SB + (S - 1) * OWN * 16 + OWN * 8 + 1024;  // ring, slots, output boxes
  static_assert(TM % 64 == 0 && TM <= 256 && S >= 2 && S <= 8, "qb: bad tile");
  static_assert(SMEM <= 227 * 1024, "qb: shared memory");
};

template <int R>
struct QbRank {
  static constexpr int value = R;
};
// f(QbRank<rank>{}) for the runtime cluster rank 0 <= rank < S.
template <int S, int R = 0, class F>
__device__ __forceinline__ void qb_by_rank(int rank, F&& f) {
  if constexpr (R < S) {
    if (rank == R)
      f(QbRank<R>{});
    else
      qb_by_rank<S, R + 1>(rank, f);
  }
}

template <int TM, int S, int ST, int DEPTH>
__global__ void __launch_bounds__(256, 1)
qb_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
          const unsigned char* __restrict__ wp, int KB, int NT) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // as c69's qb: dependents launch now
  using P = Qb<TM, S, ST>;
  constexpr int WB = P::WB, SB = P::SB, NJ = P::NJ, OWN = P::OWN;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST + 1];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, recv = sb + ST * SB;
  const unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[ST]), red_bar = smem_u32(&bars[2 * ST]);
  const int tid = threadIdx.x, rank = (int)cluster_rank(), rt = blockIdx.x / S, row0 = rt * 64, tok0 = blockIdx.y * TM;
  const int k0 = KB * rank / S, nk = KB * (rank + 1) / S - k0;
  const int own = (NJ + S - 1 - rank) / S * 128;  // float4 slots this split receives from each other split
  const uint64_t pw = l2_evict_first(), px = l2_evict_last();  // c69's weight policy
  auto load = [&](int i) {
    const uint32_t st = (uint32_t)(i % ST), bar = full0 + 8 * st;
    mbar_expect_tx(bar, SB);
    bulk_load(sb + st * SB, wp + ((size_t)(i * S + rank) * NT + rt) * WB, WB, bar, pw);
    tma_load_2d(sb + st * SB + WB, &xm, bar, (k0 + i) * 64, tok0, px);
  };
  if (tid == 128) {
    // Start the x descriptor fetch while the barriers initialize (+0.5% in-process, t45-qb-var-6/-7).
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 4);
    }
    mbar_init(red_bar, 1);
    mbar_expect_tx(red_bar, (uint32_t)((S - 1) * own * 16));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int i = 0; i < ST && i < nk; ++i) load(i);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < nk; ++i) {
        mbar_wait(empty0 + 8 * (i % ST), ((i / ST) - 1) & 1);
        load(i);
      }
    return;
  }
  const int lane = tid & 31;
  float acc[TM / 2];
#pragma unroll
  for (int e = 0; e < TM / 2; ++e) acc[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int st = i % ST;
    mbar_wait(full0 + 8 * st, (i / ST) & 1);
    const uint32_t a = sb + st * SB, b = a + WB;
    reg_fence(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_n<TM>(acc, gmma_desc(a + kk * 32), gmma_desc(b + kk * 32));
    wg_commit();
    wg_wait<DEPTH>();
    reg_fence(acc);
    // Free the stage of the group that just retired, unless no load will ever wait for it.
    const int done = i - DEPTH;
    if (done >= 0 && done + ST < nk && lane == 0) mbar_arrive(empty0 + 8 * (done % ST));
  }
  wg_wait<0>();
  reg_fence(acc);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every split armed its red_bar
  const float4* const slots = reinterpret_cast<const float4*>(sbp + ST * SB);
  const uint32_t stage = recv + (S - 1) * OWN * 16;  // the owned columns' output boxes
  qb_by_rank<S>(rank, [&](auto rank_c) {
    constexpr int R = decltype(rank_c)::value, OWNED = (NJ + S - 1 - R) / S;  // columns R, R + S, ...
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int dst = j % S;
      if (dst != R) {
        const uint32_t slot = recv + (uint32_t)(((R - (R > dst)) * OWN + (j / S) * 128 + tid) * 16);
        st_async_v4(mapa(slot, dst), mapa(red_bar, dst), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2],
                    acc[4 * j + 3]);
      }
    }
    mbar_wait_cluster(red_bar, 0);
    // Owned column c (j = R + S c), box c at stage + 1024 c holding tokens 8 j .. + 7 x rows row0 .. + 63
    // (token t at 128 t, 16-byte chunk q of its rows at q ^ t): lanes 0 .. 7 address tokens t at rows
    // 16 warp .. + 7 (chunk 2 warp), lanes 8 .. 15 the same tokens at rows 16 warp + 8 .. + 15.
    const int t = lane & 7, chunk = 2 * (tid >> 5) + ((lane >> 3) & 1);
#pragma unroll
    for (int c = 0; c < OWNED; ++c) {
      const int j = R + S * c;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < S; ++r) {
        const float4 p = r == R ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3])
                                : slots[(r - (r > R)) * OWN + c * 128 + tid];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      stmatrix_x2_trans(stage + (uint32_t)(1024 * c + 128 * t + 16 * (chunk ^ t)), pack_bf16(sum.x, sum.y),
                        pack_bf16(sum.z, sum.w));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the boxes are visible to the TMA unit
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    if (tid < OWNED) {
      tma_store_2d(&om, stage + (uint32_t)(1024 * tid), row0, tok0 + 8 * (R + S * tid));
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");  // the box is read before exit
    }
  });
}

template <int TM, int S, int ST, int DEPTH>
void launch_qb(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Qb<TM, S, ST>;
  auto kern = qb_kernel<TM, S, ST, DEPTH>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % 64 == 0 && k / 64 >= S && x.stride(1) == 1 &&
                  x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "qb: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.scalar_type() == at::kBFloat16 &&
                  wp.numel() == (int64_t)((k / 64 + S - 1) / S) * S * n * 64 &&
                  wp.is_contiguous() && reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 &&
                  out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  out.scalar_type() == at::kBFloat16 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "qb: bad w/out");
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, k, TM, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, 8, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / 64 * S), (unsigned)((m + TM - 1) / TM));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()), k / 64,
                                    n / 64));
}
}  // namespace
"""


def _big_dispatch(ol_keys, qb_keys):
    """The plan-index switches over ol_kernel keys (BN, BK, ST) and qb_kernel keys (TM, S, ST, DEPTH)."""
    def switch(fn, launcher, fkeys):
        cases = "".join(f"    case {i}: {launcher}<{', '.join(map(str, k))}>(x, wp, out); return;\n"
                        for i, k in enumerate(fkeys))
        return (f"void {fn}(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan) {{\n"
                f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"{fn}: unknown plan\");\n}}\n")
    return switch("ol_bf16", "launch_ol", ol_keys) + switch("qb_bf16", "launch_qb", qb_keys)


def _build_big(ol_keys, qb_keys, name="okc_layer_z53_fin_big_v51b_qbt_t1055pk_ol256"):
    from torch.utils.cpp_extension import load_inline
    widths = sorted({k[0] for k in ol_keys + qb_keys})
    src = _BIG_HEAD + "".join(_wgmma_src(w) for w in widths) + _BIG_CU + _big_dispatch(ol_keys, qb_keys)
    return load_inline(name, _BIG_DECL, cuda_sources=src, functions=["ol_bf16", "qb_bf16"],
                       with_cuda=True, extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])


def _big_pack(w, r):
    """Lossless unit-major repack: [N/r][K/64][r rows][8 groups of 8 k], the groups of row i
    permuted so physical group p holds logical group p ^ (i % 8); viewed as [N, K]."""
    n, k = w.shape
    t = w.reshape(n // r, r, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    rows = torch.arange(r, device=w.device)
    src = torch.arange(8, device=w.device)[None, :] ^ (rows[:, None] & 7)
    return t[:, :, rows[:, None], src, :].contiguous().view(n, k)


def _qb_pack(w, s):
    """qb_kernel's weights for s K splits: _big_pack(w, 64)'s 8 KB units (64 rows x 64 k, swizzled) as
    [step within split][split][N/64], split r taking the k steps [K/64 r / s, K/64 (r + 1) / s), so the
    units every CTA reads at one step are adjacent. Lossless; the slots of steps a short split lacks are
    zero. Returned flat, ceil(K/64 / s) s N 64 elements."""
    n, k = w.shape
    kb, nt = k // 64, n // 64
    units = _big_pack(w, 64).view(nt, kb, 64 * 64)
    out = torch.zeros((kb + s - 1) // s, s, nt, 64 * 64, dtype=w.dtype, device=w.device)
    for r in range(s):
        k0, k1 = kb * r // s, kb * (r + 1) // s
        out[: k1 - k0, r] = units[:, k0:k1].transpose(0, 1)
    return out.view(-1)


_OL_PLANS = {
    ("o", 8192): (113, 128, (128, 128, 4)),
}

# t-1055 ol256 (HEADROOM #7): o at OL256_FIRST..OL256_LAST tokens on ol_kernel<OL256_BN, OL256_BK, OL256_ST>, ahead of
# the L120 pin and its NEARBY anchor. ol is a programmatic dependent: its first ST weight stages load before
# griddepcontrol.wait, under attention's tail; the pinned nvjet started 0.80 us (v32s) / 0.42 us (v32f) after
# attention ended (c70c v81). Scalars, so tune/v81-timeline.py's FILE:NAME=VALUE can sweep them; OL256_LAST = 0
# turns the route off.
OL256_FIRST, OL256_LAST = 240, 256
OL256_BN, OL256_BK, OL256_ST = 256, 64, 4

_QB_PLANS = {
    ("qkv_gate", 2304): (113, 128, (128, 3, 8, 2)),
}


def _plan_keys(plans):
    """The distinct template keys of (first m, last m, key) plans, in order."""
    keys = []
    for _, _, key in plans:
        if key not in keys:
            keys.append(key)
    return keys


def _ol_keys():
    """ol_kernel template keys: _OL_PLANS' keys, then t-1055 ol256's (appended, so the T=128 plan keeps its index)."""
    keys = _plan_keys(_OL_PLANS.values())
    if OL256_FIRST <= OL256_LAST and (OL256_BN, OL256_BK, OL256_ST) not in keys:
        keys.append((OL256_BN, OL256_BK, OL256_ST))
    return keys



_LQ_DECL = r"""
void lq12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
"""


def _lq_mma_src():
    """lq_mma: four wgmma.m64n128k16 over one 64-k step (A: 16 registers, k16 fragment kk in a[4 kk..4 kk + 3]; B: the
    x box at descriptor b, 32 bytes on per kk) as one committed group, after wgmma.fence; no wait.
    lq_mma_ss4 / lq_mma_ss2: the escape correction group, SS wgmma.m64n128k16 with A at descriptor a + 32 kk bytes
    (E_g) and B at descriptor b + 32 (kk & 1) bytes (the warpgroup's gathered slots 0-15, 16-31), kk = 0, 1, 2, 3
    (slots 0-31: -w', then w) or kk = 0, 2 (slots 0-15)."""
    nd = 64
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))

    def group(head, ops, ins, pred):
        return (head +
                f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{pred}, 0;\\nwgmma.fence.sync.aligned;\\n"\n'
                + ops +
                '               "wgmma.commit_group.sync.aligned;\\n}\\n"\n'
                f"               : {outs}\n"
                f"               : {ins}\n"
                '               : "memory");\n'
                "}\n")
    ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, '
                  f'{{{", ".join(f"%{nd + 4 * kk + i}" for i in range(4))}}}, %{nd + 16 + kk}, p, 1, 1, 0;\\n"\n'
                  for kk in range(4))
    ins = ", ".join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b + {2 * kk})' for kk in range(4)] + ['"r"(1)'])
    src = group("__device__ __forceinline__ void lq_mma(float (&d)[64], const uint32_t (&a)[16], uint64_t b) {\n",
                ops, ins, nd + 20)
    for kks in ((0, 1, 2, 3), (0, 2)):
        n = len(kks)
        ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, '
                      f'%{nd + i}, %{nd + n + (kk & 1)}, p, 1, 1, 0, 0;\\n"\n' for i, kk in enumerate(kks))
        ins = ", ".join([f'"l"(a + {2 * kk})' for kk in kks] + [f'"l"(b + {2 * h})' for h in range(2)] + ['"r"(1)'])
        src += group(f"__device__ __forceinline__ void lq_mma_ss{n}(float (&d)[64], uint64_t a, uint64_t b) {{\n",
                     ops, ins, nd + n + 2)
    return src


_LQ_HEAD = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
namespace lq {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t swz128(int row, int k) {
  return (uint32_t)(row * 128 + ((((k >> 3) ^ (row & 7)) << 4) | ((k & 7) << 1)));
}
__device__ __forceinline__ void st_shared_u16(uint32_t a, unsigned short v) {
  asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"(v) : "memory");
}
__device__ __forceinline__ unsigned short ld_shared_u16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_zero16(uint32_t a) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(a), "r"(0) : "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* w) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  w[0] = __byte_perm(l0, ha, 0x5140);
  w[1] = __byte_perm(l0, ha, 0x7362);
  w[2] = __byte_perm(l1, hb, 0x5140);
  w[3] = __byte_perm(l1, hb, 0x7362);
}
""" + _lq_mma_src() + r"""
}  // namespace lq
}  // namespace
"""

_LQ_CU = r"""
namespace {
namespace lq {
template <int WR, int WKU, int SW, int SX, int S>
struct Lq {
  static constexpr int R = 64 * WR, NT = 128 * WR;               // consumer warpgroups
  static constexpr int THREADS = NT + 96;                          // + the W / x producer warps and the gather warp
  static constexpr int WU = 6144, WB = WU * WR * WKU, XB = 16384;  // a 64-row 64-k unit; a W and an x stage
  static constexpr int XRING = SX * XB, RING = XRING + SW * WB;
  static constexpr int TB = S == 1 ? 128 : 64;                     // tokens per stored box
  static constexpr int OUTB = WR * TB * 128;                       // the staged BF16 boxes
  static constexpr int BUF = RING > OUTB ? RING : OUTB;
  static constexpr int RECV = S > 1 ? NT * 128 : 0;                // the partner's token half
  static constexpr int ES = 32;                                    // escape slots per warpgroup
  static constexpr int XG = 16384, EB = 8192;                      // gathered x [128 tokens][64 slots]; E_g [64][64]
  static constexpr int ZB = XG + WR * EB;                          // x tile + E_g, zeroed by the gather warp
  static constexpr int CORR = ZB + WR * ES * 8;                    // + the copy list
  static constexpr int SMEM = BUF + RECV + CORR + 1024;
  static_assert(WR <= 2 && (S == 1 || S == 2), "lq: WR <= 2, S is 1 or 2");
  static_assert(SMEM <= 227 * 1024, "lq: shared memory");
};

template <int J0, int JN>
__device__ __forceinline__ void lq_stage(const float (&acc)[64], uint32_t box, int lane, int q) {
  const int mi = lane >> 3, i8 = lane & 7;
#pragma unroll
  for (int jj = 0; jj < JN; jj += 2) {
    const int j = J0 + jj, tok = 8 * (jj + (mi >> 1)) + i8, chunk = 2 * q + (mi & 1);
    stmatrix_x4_trans(box + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)),
                      pack_bf16(acc[4 * j], acc[4 * j + 1]), pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
                      pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
  }
}

template <int GIVE, int OWN, int NT>
__device__ __forceinline__ void lq_swap(float (&acc)[64], uint32_t slot, uint32_t partner, uint32_t bar,
                                        const float4* got, int tid) {
  const uint32_t rbar = mapa(bar, partner);
#pragma unroll
  for (int q4 = 0; q4 < 8; ++q4) {
    const int e = 4 * (GIVE + q4);
    st_async_v4(mapa(slot + (uint32_t)((q4 * NT + tid) * 16), partner), rbar, acc[e], acc[e + 1], acc[e + 2],
                acc[e + 3]);
  }
  mbar_wait_cluster(bar, 0);
#pragma unroll
  for (int q4 = 0; q4 < 8; ++q4) {
    const int e = 4 * (OWN + q4);
    const float4 p = got[q4 * NT + tid];
    acc[e] += p.x;
    acc[e + 1] += p.y;
    acc[e + 2] += p.z;
    acc[e + 3] += p.w;
  }
}

template <int WR, int WKU, int SW, int SX, int S>
__global__ void __launch_bounds__(Lq<WR, WKU, SW, SX, S>::THREADS, 1)
lq_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
          const unsigned char* __restrict__ wp, const int2* __restrict__ esc, bf16* __restrict__ out, int M, int KS,
          uint32_t base4) {
  using P = Lq<WR, WKU, SW, SX, S>;
  constexpr int NT = P::NT, WU = P::WU, WB = P::WB, XB = P::XB, TB = P::TB, ES = P::ES;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SX + 2];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, wb0 = sb + P::XRING;
  unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t cx = sb + P::BUF + P::RECV, ce = cx + P::XG;  // the gathered x tile, E_0 (E_1 at ce + EB)
  int2* const clist = reinterpret_cast<int2*>(sbp + P::BUF + P::RECV + P::ZB);  // {k, slot} by k, {-1, -1} at the end
  static_assert(WR * ES % 32 == 0, "lq: the gather warp's lanes take whole list rows");
  const uint32_t wfull0 = smem_u32(&bars[0]), wempty0 = smem_u32(&bars[SW]);
  const uint32_t xfull0 = smem_u32(&bars[2 * SW]), xempty0 = smem_u32(&bars[2 * SW + SX]);
  const uint32_t red_bar = smem_u32(&bars[2 * SW + 2 * SX]), cready = smem_u32(&bars[2 * SW + 2 * SX + 1]);
  const int tid = threadIdx.x;
  const int s = S > 1 ? (int)cluster_rank() : 0;
  const int rt = (int)blockIdx.x / S, row0 = rt * P::R;
  const int nk = KS / S, k0 = s * nk, nw = nk / WKU;
  if (tid == 0) {
    for (int i = 0; i < SW; ++i) {
      mbar_init(wfull0 + 8 * i, 1);
      mbar_init(wempty0 + 8 * i, 4 * WR);
    }
    for (int i = 0; i < SX; ++i) {
      mbar_init(xfull0 + 8 * i, 1);
      mbar_init(xempty0 + 8 * i, 4 * WR + 1);  // + the gather warp
    }
    mbar_init(cready, 32);
    if (S > 1) {
      mbar_init(red_bar, 1);
      mbar_expect_tx(red_bar, (uint32_t)P::RECV);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (tid >= NT) {
    if (tid == NT) {
      const unsigned char* src = wp + (size_t)rt * KS * WR * WU;
      const uint64_t pol = l2_evict_first();
      for (int j = 0; j < nw; ++j) {
        const int st = j % SW;
        if (j >= SW) mbar_wait(wempty0 + 8 * st, ((j / SW) - 1) & 1);
        mbar_expect_tx(wfull0 + 8 * st, WB);
        bulk_load(wb0 + st * WB, src + (size_t)(k0 + j * WKU) * WR * WU, WB, wfull0 + 8 * st, pol);
      }
    } else if (tid >= NT + 32 && tid < NT + 64) {
      const int xl = tid - (NT + 32);
      if (xl == 0) asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      const uint64_t pol = l2_evict_normal();
      for (int j = 0; j < nk; ++j) {
        const int st = j % SX;
        if (j >= SX) mbar_wait(xempty0 + 8 * st, ((j / SX) - 1) & 1);
        __syncwarp();
        if (xl == 0) {
          mbar_expect_tx(xfull0 + 8 * st, XB);
          tma_load_2d(sb + st * XB, &xm, xfull0 + 8 * st, (k0 + j) * 64, 0, pol);
        }
      }
    } else if (tid >= NT + 64) {
      const int gl = tid - (NT + 64);
      const int2* el = esc + (size_t)blockIdx.x * 2 * WR * ES;
      int2 e[WR * ES / 32];
#pragma unroll
      for (int h = 0; h < WR * ES / 32; ++h) {
        e[h] = __ldg(el + gl + 32 * h);
        clist[gl + 32 * h] = __ldg(el + WR * ES + gl + 32 * h);
      }
      __syncwarp();  // clist is visible to every lane
      for (int o = gl * 16; o < P::ZB; o += 32 * 16) st_shared_zero16(cx + (uint32_t)o);
      __syncwarp();
#pragma unroll
      for (int h = 0; h < WR * ES / 32; ++h) {
        const int i = gl + 32 * h;
        if (e[h].x >= 0) {
          const uint32_t et = ce + (uint32_t)((i / ES) * P::EB);
          const int r = e[h].x >> 16, j = i % ES;
          st_shared_u16(et + swz128(r, j), (unsigned short)((e[h].y & 0xffff) ^ 0x8000));  // -w'
          st_shared_u16(et + swz128(r, 32 + j), (unsigned short)((uint32_t)e[h].y >> 16));  // w
        }
      }
      __syncwarp();
      int cp = 0;
      int2 nx = clist[0];  // the next entry (k < 0: none left)
      for (int j = 0; j < nk; ++j) {
        const int st = j % SX, kend = (k0 + j + 1) * 64;
        const uint32_t stage = sb + (uint32_t)(st * XB);
        mbar_wait(xfull0 + 8 * st, (j / SX) & 1);
        while (nx.x >= 0 && nx.x < kend) {  // warp-uniform
          unsigned short v[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) v[t] = ld_shared_u16(stage + swz128(gl + 32 * t, nx.x & 63));
#pragma unroll
          for (int t = 0; t < 4; ++t) st_shared_u16(cx + swz128(gl + 32 * t, nx.y), v[t]);
          nx = ++cp < WR * ES ? clist[cp] : make_int2(-1, -1);
        }
        __syncwarp();
        if (gl == 0 && j + SX < nk) mbar_arrive(xempty0 + 8 * st);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // E_g and the x tile are visible to wgmma
      mbar_arrive(cready);
    }
    return;
  }
  const int wr = tid >> 7, lane = tid & 31, q = (tid >> 5) & 3;
  float acc[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) acc[e] = 0.f;
  const bool big = __ldg(&esc[(size_t)blockIdx.x * 2 * WR * ES + wr * ES + 16].x) >= 0;
  {  // A warp-wide shuffle before the loop: with it ptxas keeps the loop's stage and barrier addresses in uniform
    const uint32_t nx = __shfl_sync(0xffffffffu, 0xffffffffu, 0);
    asm volatile("" :: "r"(nx));
  }
  const uint32_t wt = wb0 + (uint32_t)(wr * WU + (tid & 127) * 16);
  auto step = [&](int j, uint32_t (&a)[16], uint32_t (&ap)[16]) {
    const int jw = j / WKU, ui = j - jw * WKU, sw = jw % SW, sx = j % SX;
    if (ui == 0) mbar_wait(wfull0 + 8 * sw, (jw / SW) & 1);
    const uint32_t pa = wt + (uint32_t)(sw * WB + ui * WR * WU);
    const uint4 r0 = ld_shared_v4(pa), r1 = ld_shared_v4(pa + 2048), r2 = ld_shared_v4(pa + 4096);
    const uint32_t landed = r0.x & r1.x & r2.x & ((uint32_t)M >> 16);
    dec8(r0.x, r0.y, r2.x, base4, a);
    dec8(r0.z, r0.w, r2.y, base4, a + 4);
    dec8(r1.x, r1.y, r2.z, base4, a + 8);
    dec8(r1.z, r1.w, r2.w, base4, a + 12);
    if (ui == WKU - 1) {  // this warp's reads of the W stage are in registers
      __syncwarp();
      if (lane == 0 && jw + SW < nw) mbar_arrive(wempty0 + 8 * sw + landed);
    }
    mbar_wait(xfull0 + 8 * sx, (j / SX) & 1);
    reg_fence(acc);
    lq_mma(acc, a, gmma_desc(sb + sx * XB));
    reg_fence(acc);
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(ap[i]));
    if (j >= 1 && lane == 0 && j - 1 + SX < nk) mbar_arrive(xempty0 + 8 * ((j - 1) % SX));
  };
  uint32_t a0[16], a1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) a1[i] = 0u;
#pragma unroll 1
  for (int j = 0; j < nk; j += 2) {  // nk is even (launch_lq)
    step(j, a0, a1);
    step(j + 1, a1, a0);
  }
  mbar_wait(cready, 0);
  reg_fence(acc);
  const uint64_t ead = gmma_desc(ce + (uint32_t)(wr * P::EB)), xgd = gmma_desc(cx) + (uint64_t)(4 * wr);
  if (big)  // warpgroup-uniform
    lq_mma_ss4(acc, ead, xgd);
  else
    lq_mma_ss2(acc, ead, xgd);
  reg_fence(acc);
  wg_wait<0>();
  reg_fence(acc);
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(a1[i]));  // the last k step's A registers live until here
  if (M <= 0) return;
  if constexpr (S > 1) {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the partner armed its mbarrier
    const float4* got = reinterpret_cast<const float4*>(sbp + P::BUF);
    if (s == 0)
      lq_swap<8, 0, NT>(acc, sb + P::BUF, 1u, red_bar, got, tid);
    else
      lq_swap<0, 8, NT>(acc, sb + P::BUF, 0u, red_bar, got, tid);
  }
  const int tok0 = TB == 128 ? 0 : s * 64;  // this CTA's stored tokens
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");  // every consumer is past the rings
  const uint32_t box = sb + (uint32_t)(wr * TB * 128);
  if constexpr (TB == 128) {
    lq_stage<0, 16>(acc, box, lane, q);
  } else {
    if (s == 0)
      lq_stage<0, 8>(acc, box, lane, q);
    else
      lq_stage<8, 8>(acc, box, lane, q);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the stores are visible to the TMA unit
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < WR; ++b) tma_store_2d(&om, sb + (uint32_t)(b * TB * 128), row0 + 64 * b, tok0);
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

CUtensorMap bf16_map(void* ptr, int64_t rows, int64_t cols, int box_rows, CUtensorMapL2promotion promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "lq: cuTensorMapEncodeTiled failed");
  return map;
}

template <int WR, int WKU, int SW, int SX, int S>
void launch_lq(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Lq<WR, WKU, SW, SX, S>;
  auto kern = lq_kernel<WR, WKU, SW, SX, S>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 128 && k % (128 * WKU * S) == 0 && k < 65536 &&
                  x.stride(1) == 1 && x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "lq: bad x");
  TORCH_CHECK(n % P::R == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * 6144 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / P::R * S * 2 * WR * P::ES * 2,
              "lq: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "lq: bad out");
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, k, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, P::TB, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / P::R * S));
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = S;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()),
                                    reinterpret_cast<const int2*>(esc.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, k / 64, (uint32_t)base4));
}
}  // namespace lq
}  // namespace
"""


def _lq_dispatch(keys):
    """The plan-index switch over lq_kernel template keys (WR, WKU, SW, SX, S)."""
    cases = "".join(f"    case {i}: lq::launch_lq<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                    for i, k in enumerate(keys))
    return ("void lq12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"lq12: unknown plan\");\n}}\n")


LQ_ES = 32  # escape slots per warpgroup and K split (Lq::ES)


def _lq_units(w):
    """W [n, K] in 6 KB 12-bit units [n/64][K/64][6144] (wgmma A-fragment order): (units, the BF16 bits u int32
    [n, k], the in-window mask, b7). Unlike _l12_encode, an out-of-window weight keeps its sign and low byte with
    d = 0, so it decodes to w' = sign | b7 << 8 | low byte."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    lo, s, d = u & 0xFF, u >> 15, torch.where(inw, d, torch.zeros_like(d))

    def frag(t):  # [n, k] -> [rb][ks][t = (w, g, c)][kk][i = (hi, h, e)]
        t = t.reshape(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8)
        return t.reshape(n // 64, k // 64, 128, 4, 8)
    lo = frag(lo).reshape(n // 64, k // 64, 128, 2, 16).permute(0, 1, 3, 2, 4).reshape(n // 64, k // 64, 4096)
    s, d = frag(s), frag(d)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    units = torch.cat([lo, code.reshape(n // 64, k // 64, 2048)], -1).to(torch.uint8)
    return units, u, inw, b7


def _lq_unpack(wpk, b7, n, k, wr):
    """The BF16 bits (int32 [n, k]) that lq_kernel's dec8 steps rebuild from _lq_pack's stream."""
    ks = k // 64
    unit = wpk.view(n // (64 * wr), ks, wr, 6144).permute(0, 2, 1, 3).reshape(n // 64, ks, 6144).to(torch.int64)
    lo = unit[..., :4096].reshape(n // 64, ks, 2, 128, 2, 8).permute(0, 1, 3, 2, 4, 5).reshape(n // 64, ks, 128, 4, 8)
    cw = unit[..., 4096:].reshape(n // 64, ks, 128, 4, 4)
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    base4 = b7 * 0x01010101
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wpk.device)
    hi = torch.cat([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -1)
    uu = (hi << 8 | lo).reshape(n // 64, ks, 4, 8, 4, 4, 2, 2, 2)  # [rb][ks][w][g][c][kk][hi][h][e]
    return uu.permute(0, 2, 7, 3, 1, 5, 6, 4, 8).reshape(n, k).to(torch.int32)


def _lq_index(mask):
    """(row, column) of the true entries of a 2D mask in row-major order (a stable sort; _lq_pack runs in prepare)."""
    flat = torch.argsort(mask.flatten().to(torch.int8), descending=True, stable=True)[: int(mask.sum())]
    return flat // mask.shape[1], flat % mask.shape[1]


def _lq_pack(w, wr, splits):
    """lq_kernel's form of W [n, K] for WR, S: (stream uint8, escapes int32 [n / (64 WR) S][2 WR ES][2], base4), or None
    when a warpgroup (64 rows, one K split) holds more than ES out-of-window weights.
    Per CTA, entries [ES g, ES g + ES) list warpgroup g's escapes (sorted by k; the j-th takes slot j) as {row in the
    warpgroup << 16 | k, bits(w') | bits(w) << 16}, unused {-1, 0}, for the decoded w' = sign | b7 << 8 | low byte.
    Entries [WR ES, 2 WR ES) are the copy list {k, slot 32 g + j}, sorted by k, {-1, -1} past the end.
    Raises unless W round-trips from this form alone: dec8 rebuilds every in-window weight bit for bit, every escaped
    weight decodes to its entry's w', and the entries' w bits put back at (row, k of the slot) give W's bits."""
    n, k = w.shape
    ks, r = k // 64, 64 * wr
    if k % 64 or ks % splits or n % r or k >= 65536:
        raise RuntimeError(f"lq_pack: W [{n}, {k}] does not split into {r}-row tiles and {splits} K parts")
    units, u, inw, b7 = _lq_units(w)
    nk = ks // splits
    nct, dev = n // r * splits, u.device
    wpk = units.view(n // r, wr, ks, 6144).permute(0, 2, 1, 3).contiguous().view(-1)
    wbar = (u & 0x80FF) | (b7 << 8)
    dec = _lq_unpack(wpk, b7, n, k, wr)
    if not torch.equal(dec, torch.where(inw, u, wbar)):
        raise RuntimeError("lq: the 12-bit stream does not decode to W's bits (escapes to sign | b7 | low byte)")
    rows, cols = _lq_index(~inw)
    lists = ((rows // r) * splits + (cols // 64) // nk) * wr + (rows // 64) % wr  # CTA * WR + warpgroup
    counts = torch.bincount(lists, minlength=nct * wr)
    if rows.numel() and int(counts.max()) > LQ_ES:
        return None
    order = torch.argsort(lists * 65536 + cols, stable=True)
    rows, cols, lists = rows[order], cols[order], lists[order]
    j = torch.arange(rows.numel(), device=dev) - (counts.cumsum(0) - counts)[lists]  # slot in the warpgroup
    rw = rows % 64
    bits = wbar[rows, cols].to(torch.int64) | u[rows, cols].to(torch.int64) << 16
    ent = torch.zeros((nct * wr, LQ_ES, 2), dtype=torch.int32, device=dev)
    ent[..., 0] = -1
    ent[lists, j, 0] = (rw << 16 | cols).to(torch.int32)
    ent[lists, j, 1] = (bits - (bits >= 2 ** 31).to(torch.int64) * 2 ** 32).to(torch.int32)
    slotk = torch.full((nct * wr, LQ_ES), -1, dtype=torch.int64, device=dev)
    slotk[lists, j] = cols
    li, si = _lq_index(slotk >= 0)
    cta = li // wr
    o = torch.argsort(cta * 65536 + slotk[li, si], stable=True)
    cnt = torch.bincount(cta, minlength=nct)
    p = torch.arange(o.numel(), device=dev) - (cnt.cumsum(0) - cnt)[cta[o]]
    cl = torch.full((nct, wr * LQ_ES, 2), -1, dtype=torch.int32, device=dev)
    cl[cta[o], p, 0] = slotk[li[o], si[o]].to(torch.int32)
    cl[cta[o], p, 1] = ((li[o] % wr) * 32 + si[o]).to(torch.int32)
    esc = torch.cat([ent.view(nct, wr * LQ_ES, 2), cl], 1).contiguous()
    li, ji = _lq_index(ent[..., 0] >= 0)
    x = ent[li, ji, 0].to(torch.int64)
    cta, g = li // wr, li % wr
    ck = torch.full((nct, wr * LQ_ES), -1, dtype=torch.int64, device=dev)
    cv = cl[..., 0] >= 0
    ck[_lq_index(cv)[0], cl[..., 1][cv].to(torch.int64)] = cl[..., 0][cv].to(torch.int64)
    rr = (cta // splits) * r + g * 64 + (x >> 16)
    cc = x & 0xFFFF
    y = ent[li, ji, 1].to(torch.int64) & 0xFFFFFFFF
    rec = dec.clone()
    if not torch.equal(ck[cta, g * 32 + ji], cc) or not torch.equal(rec[rr, cc].to(torch.int64), y & 0xFFFF):
        raise RuntimeError("lq: an escape entry's slot, k or w' does not match the stream")
    rec[rr, cc] = (y >> 16).to(torch.int32)
    if not torch.equal(rec, u) or int(((cc // 64) // nk != cta % splits).sum()):
        raise RuntimeError("lq: the 12-bit stream plus the escape list does not rebuild W bit for bit")
    return wpk, esc, b7 * 0x01010101


_LQ_PLANS = {
    ("unpooler", HIDDEN): (128, 128, (2, 1, 5, 6, 2)),
}


def _lq_keys():
    return _plan_keys(_LQ_PLANS.values())


def _lq_plans(weights, lq_ext):
    """(layer, n) -> (first m, last m, plan index, weight stream, escapes, base4) for lq12, kept only where the
    escape lists hold W and the one-hot check rebuilds every weight exactly."""
    keys, plans = _lq_keys(), {}
    for (layer, n), (first, last, key) in _LQ_PLANS.items():
        w = weights[layer][:n].contiguous()
        packed = _lq_pack(w, key[0], key[4])
        if packed is None:
            continue
        idx = keys.index(key)
        if _onehot_ok(lambda xs, o, e=packed, i=idx: lq_ext.lq12(xs, *e, o, i), w, 128, f"lq {layer} m{first}-{last}"):
            plans[(layer, n)] = (first, last, idx) + packed
    print("lq:", ", ".join(f"{layer} m{first}-{last}" for (layer, _), (first, last, *_) in plans.items()) or "none")
    return plans


def _build(tiny_keys, sab_keys):
    """Compile the nine extension modules concurrently. Each load_inline runs its own ninja and
    nvcc processes in its own build directory (distinct module names, so distinct directories and
    file locks), and its thread waits on them with the GIL released: prepare() pays about the
    slowest module instead of the sum (judge prepare limit 300 s, cold build, no ccache)."""
    flags = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
    pr_cases = "".join(f"    case {i}: launch_pr<{', '.join(map(str, key))}>(x, a, (int)splits); return;\n"
                       for i, key in enumerate(_pr_keys()))
    jobs = {
        "attn": lambda: load_inline(
            name="okc_layer_z55_attn_s2_D15QaBounds4_s39_p6t275_segh32_ls1_t1051fe_t222sr_t1069vf32ex_t1026ls3v_v1fp1_t1026vfpes_t1052vf2f16g_fenc_t1026segwf33", cpp_sources=_ATTN_CPP, cuda_sources=_ATTN_CUDA,
            functions=["attn_run", "qkv_attn_t1"], extra_cuda_cflags=flags, extra_cflags=["-O3"], verbose=False),
        "moe": lambda: load_inline(
            name=f"okc_layer_z53_fin_moe_c12stk3{MID16_DC}{min(MID16_DC2, MID16_DC)}_s2_D11P8Code_s39_ls1_t1026ls3d_t1026ls3v_t1036m33_t1070ww0", cpp_sources=_MOE_CPP,
            cuda_sources=f"#define MID16_DC_V {MID16_DC}\n#define MID16_DC2_V {min(MID16_DC2, MID16_DC)}\n"
            + _MOE_CUDA.replace("@DECODE_STEP@", _moe_decode_source())
            .replace("@WGMMA_RS@", _wgmma_source()),
            functions=["moe_init", "moe_forward", "moe_route", "proj_forward"], extra_cuda_cflags=flags,
            extra_cflags=["-O3"], verbose=False),
        "lt": lambda: load_inline(
            name="okc_layer_z53_fin_cublaslt_v51b", cpp_sources=_LT_CPP, functions=["lt_version", "lt_accepts", "lt_matmul"],
            with_cuda=True, extra_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False),
        "tiny": lambda: load_inline(
            name="okc_layer_z53_fin_tiny_dstack_zr_t1039_om8const_t1020l12xlast_orf", cpp_sources=_TINY_DECL,
            cuda_sources=_TINY_CU + _tiny_dispatch(tiny_keys["tiny_bf16"], tiny_keys["tiny_f32"]),
            functions=["tiny_bf16", "tiny_f32", "tiny_l12", "orf", "pre_expert", "pool_router8"], extra_cuda_cflags=flags,
            extra_cflags=["-O3"], verbose=False),
        "sab": lambda: load_inline(
            name="okc_layer_z53_fin_sab_c10s111g13s39_ls1_t1026ls3d_t1053s16w", cpp_sources=_SAB_DECL + _BND_DECL,
            cuda_sources=_SAB_CU + _MID_CU + _GV_CU + _GV13_CU + _sab_dispatch(sab_keys) + _mid_dispatch(*_mid_keys())
            + _gv_dispatch(_gv_keys()) + _gv_dispatch(_gv_keys(_GV13_PLANS), "gv13", "launch_gv13") + _BND_CU,
            functions=["sab12", "mw12", "cps12", "gv12", "gv13", "ost12", "bnd_attn", "bnd_ffn", "bnd16_attn", "bnd16_ffn"],
            extra_cuda_cflags=flags,
            extra_cflags=["-O3"], verbose=False),
        "mega": lambda: load_inline(
            name=f"okc_layer_z53_fin_mega_t1_c14w2d_t1004dt_pd{MEGA_PREDEC13}{MEGA_PREDEC2}k{MEGA_PARK}_s39_t1051fe_ndd_w2rw", cpp_sources=_MEGA_DECL,
            cuda_sources=_MEGA_CU.replace("@DECODE_STEP@", _moe_decode_source()),
            functions=["mega_t1", "mega_grid"], extra_cuda_cflags=flags, extra_cflags=["-O3"], verbose=False),
        "pr": lambda: load_inline(
            name="okc_layer_z53_fin_pr_dstack_zr_t963n_ls1_t1026ls3d_t1026ls3v_t1036m33", cpp_sources=_PR_DECL, cuda_sources=_PR_CU.replace("@PR_CASES@", pr_cases),
            functions=["pr_forward", "route_compact"], extra_cuda_cflags=flags, extra_cflags=["-O3"],
            verbose=False),
        "big": lambda: _build_big(_ol_keys(), _plan_keys(_QB_PLANS.values())),
        "lq": lambda: load_inline(
            name="okc_layer_z53_fin_lq_t44up2", cpp_sources=_LQ_DECL, cuda_sources=_LQ_HEAD + _LQ_CU + _lq_dispatch(_lq_keys()),
            functions=["lq12"], extra_cuda_cflags=flags, extra_cflags=["-O3"], verbose=False),
    }
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job) for key, job in jobs.items()}
        return tuple(futures[key].result() for key in jobs)


def _codes(packed):
    """uint8 [R, K/2] -> uint8 [R, K] E2M1 codes, element 2i from the low nibble."""
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)


def _pack_codes(codes, layout=LAYOUT):
    """uint8 codes [R, K] -> int32 [R/64, K/64, 4, 32, 4]: per 64-row tile and 64-wide k group,
    tile t and lane 4g+c, the 128-bit fragment (layout: LAYOUT or HOT_LAYOUT) of the 32 codes lane
    (g, c) feeds mma.m16n8k16 over the group's four k16 steps: rows 16t+g and 16t+g+8 at
    k = 16c + (0..15). Bits move, codes do not change."""
    r, k = codes.shape
    c = codes.view(r // 64, 4, 2, 8, k // 64, 4, 4, 4)       # [rt, t, h, g, kg, cc, j, kk]
    c = c.permute(0, 4, 1, 3, 5, 6, 2, 7).reshape(-1, 32)   # [rt, kg, t, g, cc | j, h, kk]
    shifts = torch.arange(4, dtype=torch.uint8, device=c.device)
    bits = ((c.unsqueeze(-1) >> shifts) & 1).reshape(-1, 128)
    frag = bits[:, torch.tensor(_frag_sources(layout), device=c.device)].view(-1, 4, 32)
    word = torch.zeros(frag.shape[:2], dtype=torch.int64, device=c.device)
    for b in range(32):
        word |= frag[:, :, b].to(torch.int64) << b
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
    return word.reshape(r // 64, k // 64, 4, 32, 4).to(torch.int32)


def _pack_scales(sf):
    """E4M3 [R, K/16] -> uint8 [R/64, K/64, 32, 8]: lane 4g+c of a tile/k group gets the scales of
    rows 16t+g, 16t+g+8 (t = 0..3) for k block 4*kg + c, as two 32-bit words (tiles 2w, 2w+1): the
    bytes [tile 2w row g, tile 2w+1 row g, tile 2w row g+8, tile 2w+1 row g+8] rotated left by 4
    bits (tile_word in the CUDA source). Bits move, values do not change."""
    r, kb = sf.shape
    b = sf.view(torch.uint8).view(r // 64, 2, 2, 2, 8, kb // 4, 4)  # [rt, tw, tb, h, g, kg, cc]
    b = b.permute(0, 5, 4, 6, 1, 3, 2).reshape(r // 64, kb // 4, 32, 8).contiguous()
    v = b.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    v = ((v << 4) | (v >> 28)) & 0xFFFFFFFF
    v = torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
    return v.view(torch.uint8).view(r // 64, kb // 4, 32, 8)


def _positive_normal(sf):
    """Whether every E4M3 block scale is a positive normal number (sign 0, exponent field 1-15, not
    NaN): the T>=2 expert kernels' fast scale conversion is exact for these. A property of the weights alone."""
    b = sf.view(torch.uint8)
    return bool(((b < 0x80) & ((b & 0x78) != 0) & (b != 0x7F)).all())


def _scale_bases(sf):
    """Census of a positive normal E4M3 block-scale stack [E, R, K/16]: per bank (expert) the lowest
    exponent field eb (int64 [E]) when every bank's exponent fields lie in [eb, eb + 7], else None.
    Then byte - 8 * eb is an exact six-bit code of every scale of the bank (_pack_scales6)."""
    ex = sf.view(torch.uint8).flatten(1) >> 3
    lo, hi = ex.amin(1).to(torch.int64), ex.amax(1).to(torch.int64)
    return lo if bool((hi - lo <= 7).all()) else None


def _pack_scales6(sf, eb):
    """E4M3 [R, K/16] of one bank whose exponent fields lie in [eb, eb + 7] -> int32
    [R/64, K/256, 3, 64], the six-bit stream of mid_w13_six / mid_w2_six (pos_scales6, six_part): word
    lane * 2 + w of k group 4q + j (j < 3), lane 4g + c, holds the codes byte - 8 * eb of
    [tile 2w row g, tile 2w+1 row g, tile 2w row g+8, tile 2w+1 row g+8] for k block 4 * kg + c (the
    scales _pack_scales puts in word w) on bits 4-9, 10-15, 20-25, 26-31, and in its nibbles 0 and 4
    nibbles j + 1 and j + 5 of k group 4q + 3's word. Bits move; the codes rebuild every byte."""
    r, kb = sf.shape
    b = sf.view(torch.uint8).view(r // 64, 2, 2, 2, 8, kb // 4, 4)  # [rt, tw, tb, h, g, kg, cc]
    c = b.permute(0, 5, 4, 6, 1, 3, 2).to(torch.int64) - 8 * eb     # [rt, kg, g, cc, tw, h, tb]
    w = (c[..., 0, 0] << 4) | (c[..., 0, 1] << 10) | (c[..., 1, 0] << 20) | (c[..., 1, 1] << 26)
    w = w.reshape(r // 64, kb // 16, 4, 64)                          # [rt, kq, j, lane * 2 + tw]
    w3 = w[:, :, 3]
    words = torch.stack([w[:, :, j] | ((w3 >> (4 * j + 4)) & 0xF) | (((w3 >> (4 * j + 20)) & 0xF) << 16)
                         for j in range(3)], dim=2)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()


def _unpack_scales6(words, eb, r, kb):
    """The E4M3 bytes [R, K/16] the CUDA decode reads from _pack_scales6's words (its inverse)."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    w3 = ((w[:, :, 0] << 4) & 0x00F000F0) | ((w[:, :, 1] << 8) & 0x0F000F00) | ((w[:, :, 2] << 12) & 0xF000F000)
    w = torch.cat((w, w3.unsqueeze(2)), dim=2)                      # [rt, kq, j, lane * 2 + tw]
    f = torch.stack(((w >> 4) & 63, (w >> 10) & 63, (w >> 20) & 63, (w >> 26) & 63), dim=-1) + 8 * eb
    f = f.view(r // 64, kb // 4, 8, 4, 2, 2, 2)                      # [rt, kg, g, cc, tw, h, tb]
    return f.permute(0, 4, 6, 5, 2, 1, 3).reshape(r, kb).to(torch.uint8)


def _six_bank(sf_stack, perm, gs):
    """The six-bit scale stream (_pack_scales6) of a bank stack and its global scales with 2^eb folded in, or None
    when a bank does not fit six bits or a single rebuilt byte differs from the original scale."""
    if not _positive_normal(sf_stack):
        return None
    eb = _scale_bases(sf_stack)
    if eb is None:
        return None
    words = []
    for e in range(sf_stack.shape[0]):
        sf = sf_stack[e] if perm is None else sf_stack[e][perm]
        r, kb = sf.shape
        we = _pack_scales6(sf, int(eb[e]))
        if not torch.equal(_unpack_scales6(we, int(eb[e]), r, kb), sf.view(torch.uint8)):
            return None
        words.append(we)
    gs6 = gs.float() * torch.exp2(eb.to(device=gs.device, dtype=torch.float32))
    return torch.stack(words).contiguous(), gs6.contiguous()


def _pack_experts(weights):
    """The local NVFP4 banks in the expert kernels' fragment order (lossless permutations): the codes
    twice, w13q / w2q in LAYOUT and w13qh / w2qh in HOT_LAYOUT (p8_fused and the hot path)."""
    n_i = weights["w13"].shape[1] // 2
    j = torch.arange(n_i // 32, device=weights["w13"].device).view(-1, 1, 1, 1)
    q = torch.arange(2, device=j.device).view(1, 2, 1, 1)
    half = torch.arange(2, device=j.device).view(1, 1, 2, 1)
    i = torch.arange(16, device=j.device).view(1, 1, 1, 16)
    perm13 = (half * n_i + j * 32 + q * 16 + i).flatten()
    w13q, w13s, w2q, w2s, w13qh, w2qh = [], [], [], [], [], []
    for e in range(LOCAL_EXPERTS):
        c13, c2 = _codes(weights["w13"][e][perm13]), _codes(weights["w2"][e])
        w13q.append(_pack_codes(c13))
        w13qh.append(_pack_codes(c13, HOT_LAYOUT))
        w13s.append(_pack_scales(weights["w13_sf"][e][perm13]))
        w2q.append(_pack_codes(c2))
        w2qh.append(_pack_codes(c2, HOT_LAYOUT))
        w2s.append(_pack_scales(weights["w2_sf"][e]))
    six13 = _six_bank(weights["w13_sf"], perm13, weights["w13_gs"]) if SIX_SCALES else None
    six2 = _six_bank(weights["w2_sf"], None, weights["w2_gs"]) if SIX_SCALES else None
    w13s = torch.stack(w13s).contiguous()
    w2s = torch.stack(w2s).contiguous()
    return {
        "w13q": torch.stack(w13q).contiguous(),
        "w13qh": torch.stack(w13qh).contiguous(),
        "w13s": w13s,
        "gs13": weights["w13_gs"].float().contiguous(),
        "w2q": torch.stack(w2q).contiguous(),
        "w2qh": torch.stack(w2qh).contiguous(),
        "w2s": w2s,
        "gs2": weights["w2_gs"].float().contiguous(),
        "post_w": weights["post_expert_norm"].contiguous(),
        "pos13": _positive_normal(weights["w13_sf"]),
        "pos2": _positive_normal(weights["w2_sf"]),
        "six13": six13 is not None,
        "w13s6": six13[0] if six13 is not None else w13s,
        "gs13_6": six13[1] if six13 is not None else weights["w13_gs"].float().contiguous(),
        "six2": six2 is not None,
        "w2s6": six2[0] if six2 is not None else w2s,
        "gs2_6": six2[1] if six2 is not None else weights["w2_gs"].float().contiguous(),
    }


WS_FLOATS = 1 << 20
CNT_SLOTS = 1 << 14
ROUTER_TRITON_MAX_M = WS_FLOATS // N_EXPERTS


@triton.jit
def _xwt_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, k_per,
                stride_xm, stride_xk, stride_wn, stride_wl, stride_om,
                BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                SPLIT_K: tl.constexpr, HILO: tl.constexpr, PAD_BLOCKS: tl.constexpr):
    tl_cuda.gdc_launch_dependents()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * k_per + tl.arange(0, BK)
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    xt_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None] * stride_xk
    xt_mask = offs_m[None, :] < M
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(0, k_per, BK):
        xt = tl.load(xt_ptrs, mask=xt_mask, other=0.0)
        acc = tl.dot(tl.load(w_ptrs), xt, acc)
        if HILO:
            acc = tl.dot(tl.load(w_ptrs + stride_wl), xt, acc)
        w_ptrs += BK
        xt_ptrs += BK * stride_xk
    o_mask = (offs_m[None, :] < M) & (offs_n[:, None] < N)
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)
        for block in tl.static_range(1, PAD_BLOCKS):
            tl.store(out_ptrs + block * N, 0, mask=o_mask)
    else:
        ws_ptrs = ws_ptr + offs_n[:, None] * M + offs_m[None, :]
        tl.atomic_add(ws_ptrs, acc, mask=o_mask, sem="relaxed")
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            total = tl.load(ws_ptrs, mask=o_mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=o_mask)
            for block in tl.static_range(1, PAD_BLOCKS):
                tl.store(out_ptrs + block * N, 0, mask=o_mask)
            tl.debug_barrier()
            tl.store(ws_ptrs, tl.zeros((BN, BM), dtype=tl.float32), mask=o_mask)
            tl.store(cnt_ptr + tile, 0)


ROUTER_PLANS = {
    16: (64, 16, 64, 32, 4, 3),
    32: (64, 32, 64, 32, 4, 4),
    128: (64, 64, 128, 16, 4, 3),
    256: (64, 64, 128, 8, 4, 3),
}
ROUTER_PLANS_BESIDE_LT = {128: (64, 64, 64, 8, 4, 3), 256: (64, 64, 64, 4, 4, 3)}


def _router_plan(m):
    plan = ROUTER_PLANS_BESIDE_LT.get(_lt_bucket("pooler", m))
    if plan is not None:
        return plan
    return ROUTER_PLANS[next((b for b in ROUTER_PLANS if m <= b), max(ROUTER_PLANS))]


_SKINNY_PLANS = {
    ("qkv_gate", 2304): (64, 16, 128, 8, 4, 3),
    ("pooler", 4096): (64, 16, 128, 4, 4, 3),
    ("o", 8192): (64, 16, 128, 1, 4, 4),
}

_LT_PLANS = {
    ("pooler", 32): (55834574914, 4294967331, 0, 1125899906842625, 558779540176897, 60129542158,
                     292058693646, 0),
    ("pooler", 128): (115964117058, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158,
                      292058693646, 0),
    ("pooler", 256): (579820585026, 4294967331, 0, 1970324836974594, 558779540176897, 60129542158,
                      292058693646, 0),
    ("qkv_gate", 128): (64424509506, 4294967331, 0, 1125899906842625, 558779540176897, 60129542158,
                        292058693646, 0),
}

LT_PINNED_VERSION = 130101
_LT_PINNED = {
    ("qkv_gate", 256): (0, (66, 124, 1, 0, 0, 0, 35, 0, 2)),
    ("o", 256): (3, (66, 20, 1, 0, 1, 4, 35, 0, 2)),  # lb20_ul / lb-0020 L120 (muse_bf16_proj o m256)
    ("unpooler", 128): (2, (66, 18, 1, 0, 0, 3, 35, 0, 5)),
    ("unpooler", 256): (3, (66, 20, 1, 0, 0, 4, 35, 0, 2)),
    # NEARBY-0315 LT4 (t-1029): exact nearby m, searched at that m (t-1070 slot7 064305Z/080958Z, us vs F.linear)
    ("unpooler", 129): (3, (66, 399, 1, 0, 0, 3, 35, 0, 5)),  # 20.58 vs 23.04
    ("o", 129): (3, (66, 399, 1, 0, 0, 1, 35, 0, 5)),  # 8.42 vs 9.18
    ("unpooler", 192): (3, (66, 33, 1, 0, 0, 3, 35, 0, 5)),  # 20.51 vs 26.11 (route: x @ Wt)
    ("pooler", 264): (2, (66, 323, 1, 0, 0, 1, 35, 0, 2)),  # 26.46 vs 36.26 (t-1070 slot7 062131Z; LSv33)
}


def _lt_bucket(layer, m):
    if 17 <= m <= 32:
        return 32
    if (104 if layer == "pooler" else 113) <= m <= 128:
        return 128
    if 176 <= m <= 256:
        return 256
    return None


# NEARBY-0315 (t-1026 design, t-1029 build): nearby token counts that today miss every plan and fall through to
# SGLang's GEMM run on a tuned cuBLASLt config instead. (layer, first m, last m) -> the tuned m whose plan serves
# them. Used only by _gemm; _lt_bucket and with it the router plan (_router_plan) stay as they are. No range
# contains a scored m, and exact keys are looked up first, so every scored shape keeps its dispatch.
_LT_NEARBY = {  # (layer, first m, last m) -> tuned anchor m of its pinned config (state["lt_pinned"])
    ("qkv_gate", 240, 255): 256, ("o", 240, 255): 256, ("unpooler", 240, 255): 256,
}


def _lt_anchor(layer, m):
    """The tuned m whose pinned cuBLASLt config serves (layer, m) at a nearby m, else None."""
    for (lay, lo, hi), anchor in _LT_NEARBY.items():
        if lay == layer and lo <= m <= hi:
            return anchor
    return None

def _launch_projection(x, w, stride_wl, out, scratch, plan, hilo):
    bn, bm, bk, split_k, warps, stages = plan
    m, k = x.shape
    n = w.shape[0]
    grid_m = triton.cdiv(m, bm)
    if split_k > 1 and (m * n > WS_FLOATS or (n // bn) * grid_m > CNT_SLOTS):
        split_k = 1
    ws, cnt = scratch
    _xwt_kernel[(n // bn, split_k, grid_m)](
        x, w, out, ws, cnt, m, n, k // split_k,
        x.stride(0), x.stride(1), w.stride(0), stride_wl, out.stride(0),
        BN=bn, BM=bm, BK=bk, SPLIT_K=split_k, HILO=hilo, PAD_BLOCKS=out.shape[1] // n,
        num_warps=warps, num_stages=stages)
    return out


def _router(x, state):
    hilo = state["router_hilo"]
    m = x.shape[0]
    if m > ROUTER_TRITON_MAX_M:
        out = torch.mm(x, hilo[0].t(), out_dtype=torch.float32)
        out += torch.mm(x, hilo[1].t(), out_dtype=torch.float32)
        return out
    out = torch.empty((m, N_EXPERTS), dtype=torch.float32, device=x.device)
    tiny = _tiny_lookup(state, "router", N_EXPERTS, m)
    if tiny is not None:
        idx, w = tiny
        state["tiny_ext"].tiny_f32(x.contiguous(), w, out, idx)
        return out
    return _launch_projection(x, hilo[0], hilo.stride(0), out,
                              state["projection_scratch"]["router"], _router_plan(m), True)


PDL_PROJ_MAX_TOKENS = 1
PDL_PROJ_PLANS = {"o": (8192, 0), "unpooler": (UNPOOL_SLICE, 1)}  # layer: (output columns, kernel plan)


def _pack_fragments(w):
    """BF16 [N, K] -> [N/16, K/16, 32, 8]: block (rt, kt), lane 4g + c holds rows 16rt + g, 16rt + g + 8 at
    k = 16kt + 2c, 2c + 1 and 16kt + 2c + 8, 2c + 9 in mma.m16n8k16 A order. Values do not change."""
    n, k = w.shape
    t = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)  # [rt, row half, g, kt, k half, c, pair]
    return t.permute(0, 3, 2, 5, 4, 1, 6).reshape(n // 16, k // 16, 32, 8).contiguous()


def _unpack_fragments(f, n, k):
    """The inverse of _pack_fragments: [N/16, K/16, 32, 8] -> [N, K]."""
    return f.reshape(n // 16, k // 16, 8, 4, 2, 2, 2).permute(0, 5, 2, 1, 4, 3, 6).reshape(n, k)


def _l12_bits(w):
    """BF16 [N, K] -> its bits as int32 in [0, 65536), the 12-bit window base b7 (the first of the 8
    consecutive values of bits 8-14, exponent bits 1-7, that hold the most weights) and the in-window
    mask."""
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    return u, b7, (hi7 >= b7) & (hi7 <= b7 + 7)


def _l12_encode(u, b7):
    """BF16 bits u (int32 [..., 8], dec8 groups w0..w7) -> (low bytes uint8 [..., 8], code word bytes uint8
    [..., 4]); a weight outside the window encodes v' (bits b7 << 8: sign 0, offset 0, low byte 0)."""
    d = ((u >> 8) & 0x7F) - b7
    inw = (d >= 0) & (d <= 7)
    zero = torch.zeros_like(u)
    lo, s, d = torch.where(inw, u & 0xFF, zero), torch.where(inw, (u >> 15) & 1, zero), torch.where(inw, d, zero)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    return lo.to(torch.uint8), code.to(torch.uint8)


def _l12_decode(lo, code, b7):
    """dec8's integer steps: (low bytes [..., 8], code word bytes [..., 4]) -> BF16 bits int64 [..., 8]."""
    c = code.to(torch.int64)
    word = c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16 | c[..., 3] << 24
    ha = (word & 0x87878787) + b7 * 0x01010101
    hb = ((word >> 4 | word << 28) & 0x87878787) + b7 * 0x01010101
    sh = torch.arange(0, 32, 8, device=lo.device)
    return torch.cat([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -1) << 8 | lo.to(torch.int64)


def _l12_escapes(u, inw, b7, group):
    """The escape table of BF16 bits u [N, K] outside the window (~inw): int32 [N / group][cap][2], a row
    group's escapes in row-major order {row % group << 16 | k, bits(v') << 16 | bits(w)}, unused slots
    {0xffff, 0}; cap = the most any group has (at least 1), sized from these weights."""
    n, k = u.shape
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    rows, cols = flat // k, flat % k
    counts = torch.bincount(rows // group, minlength=n // group)
    cap = max(1, int(counts.max()) if rows.numel() else 0)
    esc = torch.tensor([0xFFFF, 0], dtype=torch.int32, device=u.device).repeat(n // group, cap, 1)
    slot = torch.arange(rows.numel(), device=u.device) - (counts.cumsum(0) - counts)[rows // group]
    esc[rows // group, slot] = torch.stack([(rows % group) << 16 | cols, b7 << 24 | u[rows, cols].long()],
                                           1).to(torch.int32)
    return esc, cap


def _l12_check(dec, u, esc, group, what):
    """Raises unless the decoded bits dec [N, K] hold v' at every escape and, with the escape table's
    weights put back, equal u bit for bit."""
    e = esc.view(-1, 2).to(torch.int64)
    used = e[:, 0] != 0xFFFF
    grp = torch.arange(u.shape[0] // group, device=u.device).repeat_interleave(esc.shape[1])[used]
    e = e[used]
    rows, cols = grp * group + (e[:, 0] >> 16), e[:, 0] & 0xFFFF
    if not torch.equal(dec[rows, cols], e[:, 1] >> 16):
        raise RuntimeError(f"l12 {what}: an escaped slot does not decode to its v'")
    dec = dec.clone()
    dec[rows, cols] = e[:, 1] & 0xFFFF
    if not torch.equal(dec, u.to(torch.int64)):
        raise RuntimeError(f"l12 {what}: the packed weights do not rebuild W bit for bit")


def _mega_pool_l12(pooler):
    """mega_t1's pooler in the 12-bit form: (chunks uint8 [256 units][8][24576], escape table int32
    [256][cap][2] by 16-row unit, base4, cap). Chunk (unit, s) is [warp w][piece][lane][16 B] over the
    k tiles 64 s + 4 w + kk of _pack_fragments(pooler): pieces 0 and 1 the low bytes of tiles kk = 0, 1
    and 2, 3 (the 8 weights of each A fragment), piece 2 the four code words (see l12_chunk)."""
    n, k = pooler.shape
    u, b7, inw = _l12_bits(pooler)
    lo, code = _l12_encode(_pack_fragments(u), b7)  # [n/16][k/16][lane][8], [..][4]
    rt, s = n // 16, k // 1024
    lo = lo.view(rt, s, 16, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(rt, s, 16, 2, 32, 16)
    code = code.view(rt, s, 16, 4, 32, 4).permute(0, 1, 2, 4, 3, 5).reshape(rt, s, 16, 1, 32, 16)
    chunks = torch.cat([lo, code], 3).contiguous()
    esc, cap = _l12_escapes(u, inw, b7, 16)
    lo = chunks[:, :, :, :2].reshape(rt, s, 16, 2, 32, 2, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(rt, k // 16, 32, 8)
    code = chunks[:, :, :, 2].reshape(rt, s, 16, 32, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(rt, k // 16, 32, 4)
    _l12_check(_unpack_fragments(_l12_decode(lo, code, b7), n, k), u, esc, 16, "mega pooler")
    return chunks.view(-1), esc, b7 * 0x01010101, cap


def _l12_tiny_pack(w):
    """The 12-bit planes of W [N, K] for tiny_l12 and qkv_attn_t1: (low bytes uint8 [N/8][K/64][lane][16],
    code words uint8 [N/8][K/128][lane][step t][word q][4], escape table int32 [N/8][cap][2], base4).
    Lane 4g + c of row block rb holds row 8 rb + g at k 64 s + 16 c + 0..15 of step s = 2p + t; its code
    word q covers weights 8q..8q+7 of those 16."""
    n, k = w.shape
    u, b7, inw = _l12_bits(w)
    lo, code = _l12_encode(u.reshape(n // 8, 8, k // 64, 4, 2, 8).permute(0, 2, 1, 3, 4, 5), b7)
    wb = lo.contiguous().view(-1)  # [rb][s][g][c][q][8]
    wn = code.reshape(n // 8, k // 128, 2, 8, 4, 2, 4).permute(0, 1, 3, 4, 2, 5, 6).contiguous().view(-1)
    esc, _ = _l12_escapes(u, inw, b7, 8)
    code = wn.view(n // 8, k // 128, 8, 4, 2, 2, 4).permute(0, 1, 4, 2, 3, 5, 6).reshape(n // 8, k // 64, 8, 4, 2, 4)
    dec = _l12_decode(wb.view(n // 8, k // 64, 8, 4, 2, 8), code, b7).permute(0, 2, 1, 3, 4, 5).reshape(n, k)
    _l12_check(dec, u, esc, 8, "tiny planes")
    return wb, wn, esc, b7 * 0x01010101


def _gemm(x, state, layer, n=None, pad_to=None):
    w = state["dense"][layer]
    if n is not None:
        w = w[:n]
    m = x.shape[0]
    n = w.shape[0]
    sk = state["sk"].get((layer, n, m))
    if sk is not None:  # lb20_ul split12 (verify 16): a resident grid that zeroes out and reduce-adds into it
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _sk_run(sk, x.contiguous(), out)
        return out
    gv = state["gv"].get((layer, n, 16 if m <= 16 else 32)) if GV_MIN_M <= m <= GV_MAX_M else None
    if gv is not None:  # qkv_gate at 9-32 tokens on gv13 or gv12; see _GV13_CU and _GV_CU
        fn, idx, wp, esc, base4 = gv
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        getattr(state["sab_ext"], fn)(x.contiguous(), wp, esc, base4, out, idx)
        return out
    sab = state["sab"].get((layer, n, 16 if m <= 16 else 32)) if SAB_MIN_M <= m <= SAB_MAX_M else None
    if sab is not None:  # cps12, mw12 or sab12, all programmatic dependents of the expert norm
        fn, idx, wp, esc, base4 = sab
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        getattr(state["sab_ext"], fn)(x.contiguous(), wp, esc, base4, out, idx)
        return out
    lq = state["lq"].get((layer, n))
    if lq is not None and lq[0] <= m <= lq[1]:  # the unpooler at exactly 128 tokens; see _LQ_PLANS
        _, _, idx, wp, esc, base4 = lq
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["lq_ext"].lq12(x.contiguous(), wp, esc, base4, out, idx)
        return out
    o256 = state["ol256"].get((layer, n))
    if o256 is not None and o256[0] <= m <= o256[1]:  # t-1055 ol256, ahead of the pin: see OL256_FIRST
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["big_ext"].ol_bf16(x.contiguous(), state["ol"][(layer, n)][3], out, o256[2])
        return out
    pinned = state["lt_pinned"].get((layer, n, m))
    if pinned is None and (a := _lt_anchor(layer, m)) is not None:  # NEARBY-0315
        pinned = state["lt_pinned"].get((layer, n, a))
    if pinned is not None:
        layout, cfg = pinned
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["lt"].lt_matmul(x.contiguous(), state["wt"][layer] if layout else w, out, cfg, layout, state["lt_ws"])
        return out
    qb = state["qb"].get((layer, n))
    if qb is not None and qb[0] <= m <= qb[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["big_ext"].qb_bf16(x.contiguous(), state["qb_wp"][(layer, n)], out, qb[2])
        return out
    ol = state["ol"].get((layer, n))
    if ol is not None and ol[0] <= m <= ol[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["big_ext"].ol_bf16(x.contiguous(), ol[3], out, ol[2])
        return out
    words = _LT_PLANS.get((layer, _lt_bucket(layer, m)))
    if words is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["lt"].lt_matmul(x.contiguous(), w, out, list(words), 0, state["lt_ws"])
        return out
    if m > 32:
        return _bf16_gemm_dispatch_impl(x, w, None)
    out = torch.empty((m, n if pad_to is None else pad_to), dtype=torch.bfloat16, device=x.device)
    plan = PDL_PROJ_PLANS.get(layer)
    if m <= PDL_PROJ_MAX_TOKENS and plan is not None and plan[0] == n:
        ws, cnt = state["pdl_scratch"][layer]
        state["moe"].proj_forward(x, state["fragments"][layer], out, ws, cnt, n, plan[1])
        return out
    if layer == "qkv_gate" and m <= TINY_MAX_M:
        state["tiny_ext"].tiny_l12(x.contiguous(), *state["qkv_l12"], out)
        return out
    tiny = _tiny_lookup(state, layer, n, m)
    if tiny is not None:
        idx, wt = tiny
        state["tiny_ext"].tiny_bf16(x.contiguous(), wt, out, idx)
        return out
    plan = _SKINNY_PLANS[(layer, n)]
    if m > 16:
        plan = (plan[0], 32) + plan[2:]
    return _launch_projection(x, w, 0, out, state["projection_scratch"][layer], plan, False)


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


_SPLITK_INCLUDES = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
"""

_SPLITK_DEVICE = r"""
#include <cuda_bf16.h>
#include <stdint.h>

namespace splitk {  // ---------------- helpers of the split12 kernel
struct alignas(128) TensorMap { unsigned long long words[16]; };

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nSPLITK_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra SPLITK_WAIT_%=;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_hint(uint32_t dst, const TensorMap* map, int c0, int c1, uint32_t bar,
                                              uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)map), "r"(c0), "r"(c1), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ void bulk_load_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar,
                                               uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void pin(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(v[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void pin(uint32_t (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(v[i]) :: "memory");
}
}  // namespace splitk

namespace split12_t1055bf {  // ---------------- 12-bit W, BF16 split-K
using namespace splitk;

struct Args {
  const uint8_t* w;       // [nb][kc][8 tiles][1536 B]: one stage's 12,288 B chunk per (block, k chunk)
  const uint32_t* esc;    // escape lists [ks][nb][8 warps][ecap], each sentinel-terminated, then 32 sentinels
  __nv_bfloat16* out;     // [m][n]; each split TMA-stores its 64-token half of the FP32-summed block, BF16
  int* counters;          // unused (the zero-lane protocol's [2][nb])
  int ecap, m, n, kc, nb;
  uint32_t base;          // the exponent window's first value in every byte
};

template <int TOKENS, int STAGES>
struct Shape {
  static constexpr int X_BYTES = TOKENS * 128;  // x box per stage: TOKENS x 64 k
  static constexpr int W_BYTES = 12288;         // W chunk per stage: 8 tiles x 3 parts x 32 lanes x 16 B
  static constexpr int ACC = TOKENS / 2;        // FP32 accumulators per thread
  static constexpr int SMEM = 1024 + STAGES * (X_BYTES + W_BYTES) + 24 * STAGES + 16;
};

template <int TOKENS> __device__ __forceinline__ void mma_rs(float (&D)[TOKENS / 2], const uint32_t* a, uint64_t desc,
                                                             int scale_d);
@@MMA_RS@@
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises wgmma
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {  // acquires the peer's st.async bytes
  asm volatile("{\n.reg .pred p;\nSPLIT12_CW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra SPLIT12_CW_%=;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
template <int GIVE, int OWN, int TOKENS>
__device__ __forceinline__ void swap_half(float (&D)[TOKENS / 2], uint32_t slab, uint32_t bar, uint32_t peer, int t) {
  const uint32_t rs = mapa(slab, peer) + t * 16, rb = mapa(bar, peer);
#pragma unroll
  for (int q = 0; q < TOKENS / 32; q++)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(rs + q * 2048), "r"(pack_bf16x2(D[GIVE + 8 * q], D[GIVE + 8 * q + 1])),
                    "r"(pack_bf16x2(D[GIVE + 8 * q + 2], D[GIVE + 8 * q + 3])),
                    "r"(pack_bf16x2(D[GIVE + 8 * q + 4], D[GIVE + 8 * q + 5])),
                    "r"(pack_bf16x2(D[GIVE + 8 * q + 6], D[GIVE + 8 * q + 7])), "r"(rb) : "memory");
  mbar_wait_cluster(bar, 0);
#pragma unroll
  for (int q = 0; q < TOKENS / 32; q++) {
    const uint4 p = lds128(slab + t * 16 + q * 2048);
    D[OWN + 8 * q] += __uint_as_float(p.x << 16); D[OWN + 8 * q + 1] += __uint_as_float(p.x & 0xffff0000u);
    D[OWN + 8 * q + 2] += __uint_as_float(p.y << 16); D[OWN + 8 * q + 3] += __uint_as_float(p.y & 0xffff0000u);
    D[OWN + 8 * q + 4] += __uint_as_float(p.z << 16); D[OWN + 8 * q + 5] += __uint_as_float(p.z & 0xffff0000u);
    D[OWN + 8 * q + 6] += __uint_as_float(p.w << 16); D[OWN + 8 * q + 7] += __uint_as_float(p.w & 0xffff0000u);
  }
}
template <int I0, int TOKENS>
__device__ __forceinline__ void stage_half(const float (&D)[TOKENS / 2], uint32_t slab, int w, int lane) {
  const int j = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int pp = 0; pp < TOKENS / 32; pp++) {
    const int i0 = I0 + 2 * pp, tok = 8 * (2 * pp + (j >> 1)) + rr, ch = 2 * w + (j & 1);
    const uint32_t r0 = pack_bf16x2(D[4 * i0], D[4 * i0 + 1]), r1 = pack_bf16x2(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = pack_bf16x2(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = pack_bf16x2(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(slab + tok * 128 + ((ch ^ rr) << 4)), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
}
__device__ __forceinline__ void decode_step(uint32_t lo0, uint32_t lo1, uint32_t ctl, uint32_t base, uint32_t* a) {
  const uint32_t h0 = (ctl & 0x87878787u) + base, h1 = (__funnelshift_r(ctl, ctl, 4) & 0x87878787u) + base;
  a[0] = prmt(lo0, h0, 0x5140); a[1] = prmt(lo0, h0, 0x7362); a[2] = prmt(lo1, h1, 0x5140); a[3] = prmt(lo1, h1, 0x7362);
}
__device__ __forceinline__ void decode_stage(const uint4 (&q)[3], uint32_t base, uint32_t (&A)[16]) {
  decode_step(q[0].x, q[0].y, q[2].x, base, A); decode_step(q[0].z, q[0].w, q[2].y, base, A + 4);
  decode_step(q[1].x, q[1].y, q[2].z, base, A + 8); decode_step(q[1].z, q[1].w, q[2].w, base, A + 12);
}
// The warp's escape list, sorted by stage: entry = stage << 17 | lane << 12 | register << 8 | half << 7 | exponent xor.
struct EscapeCursor {
  const uint32_t* list;
  uint32_t window, next, next_stage;
  int index;
};
__device__ __forceinline__ void patch_escapes(uint32_t (&A)[16], int stage, EscapeCursor& c, int lane) {
  while (c.next_stage == (uint32_t)stage) {
    const uint32_t e = c.next;
    const uint32_t x = lane == (int)((e >> 12) & 31) ? (e & 0x7fu) << (8 + ((e >> 7) & 1) * 16) : 0u;
    ++c.index;
    if ((c.index & 31) == 0) c.window = __ldg(c.list + c.index + lane);
    c.next = __shfl_sync(0xffffffffu, c.window, c.index & 31);
    c.next_stage = c.next >> 17;
    switch ((e >> 8) & 15) {
      case 0: A[0] ^= x; break;   case 1: A[1] ^= x; break;   case 2: A[2] ^= x; break;   case 3: A[3] ^= x; break;
      case 4: A[4] ^= x; break;   case 5: A[5] ^= x; break;   case 6: A[6] ^= x; break;   case 7: A[7] ^= x; break;
      case 8: A[8] ^= x; break;   case 9: A[9] ^= x; break;   case 10: A[10] ^= x; break; case 11: A[11] ^= x; break;
      case 12: A[12] ^= x; break; case 13: A[13] ^= x; break; case 14: A[14] ^= x; break; default: A[15] ^= x; break;
    }
  }
}

template <int TOKENS, int STAGES, bool PRELOAD, int EPI>
__global__ void __launch_bounds__(384, 1) kernel(const Args a, const __grid_constant__ TensorMap xmap,
                                                 const __grid_constant__ TensorMap omap) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using S = Shape<TOKENS, STAGES>;
  constexpr int XB = S::X_BYTES, WB = S::W_BYTES, ACC = S::ACC;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STAGES * XB, bars = wring + STAGES * WB;
  const uint32_t full = bars, wempty = bars + 8 * STAGES, xempty = bars + 16 * STAGES, rbar = bars + 24 * STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y, col0 = nb * 128;
  const int s0 = ks * a.kc / KS, ns = (ks + 1) * a.kc / KS - s0;
  // the first escape window loads before the producers start the W flood (a load issued after it waits behind it)
  const uint32_t* list = a.esc + (size_t)((ks * a.nb + nb) * 8 + (warp & 7)) * a.ecap;
  const uint32_t window0 = warp < 8 ? __ldg(list + lane) : 0u;
  if (tid == (PRELOAD ? 256 : 0)) {
    for (int i = 0; i < STAGES; i++) {
      mbar_init(full + 8 * i, 2);
      if (!(EPI & 4)) {
        mbar_init(wempty + 8 * i, 8);
        mbar_init(xempty + 8 * i, 8);
      }
    }
    for (int i = 0; i < 2; i++) { mbar_init(rbar + 8 * i, 1); mbar_expect(rbar + 8 * i, XB / 2); }  // a slab's peer bytes
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (PRELOAD) {  // the W lane's thread issues the first stages (both lanes' bytes) before the CTA barrier:
      const uint8_t* src = a.w + ((size_t)nb * a.kc + s0) * WB;
      const uint64_t pw = policy_evict_first(), px = policy_evict_last();
      for (int s = 0; s < STAGES && s < ns; s++) {
        mbar_expect(full + 8 * s, WB);
        bulk_load_hint(wring + s * WB, src + (size_t)s * WB, WB, full + 8 * s, pw);
      }
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      for (int s = 0; s < STAGES && s < ns; s++) {
        mbar_expect(full + 8 * s, XB);
        tma_load_hint(xring + s * XB, &xmap, (s0 + s) * 64, 0, full + 8 * s, px);
      }
    }
    if (EPI & 4) {  // the empty barriers are first used after the CTA barrier
      for (int i = 0; i < STAGES; i++) { mbar_init(wempty + 8 * i, 8); mbar_init(xempty + 8 * i, 8); }
    }
  }
  if (tid == 320) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&xmap) : "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");  // the slab barriers are armed
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (warp >= 8) {  // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {  // W lane: W is read once (evict first)
      const uint8_t* src = a.w + ((size_t)nb * a.kc + s0) * WB;
      const uint64_t pol = policy_evict_first();
      const int first = PRELOAD ? (ns < STAGES ? ns : STAGES) : 0;  // PRELOAD: stages 0 .. STAGES - 1 are issued
      int slot = 0, round = PRELOAD ? 1 : 0;
      for (int s = first; s < ns; s++) {
        if (s >= STAGES) mbar_wait(wempty + 8 * slot, (round & 1) ^ 1);
        mbar_expect(full + 8 * slot, WB);
        bulk_load_hint(wring + slot * WB, src + (size_t)s * WB, WB, full + 8 * slot, pol);
        if (++slot == STAGES) { slot = 0; round++; }
      }
    } else if (warp == 9 && lane == 0) {  // x lane: every block's CTAs read x (evict last)
      const uint64_t pol = policy_evict_last();
      const int first = PRELOAD ? (ns < STAGES ? ns : STAGES) : 0;
      int slot = 0, round = PRELOAD ? 1 : 0;
      for (int s = first; s < ns; s++) {
        if (s >= STAGES) mbar_wait(xempty + 8 * slot, (round & 1) ^ 1);
        mbar_expect(full + 8 * slot, XB);
        tma_load_hint(xring + slot * XB, &xmap, (s0 + s) * 64, 0, full + 8 * slot, pol);
        if (++slot == STAGES) { slot = 0; round++; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  EscapeCursor esc = {list, window0, 0u, 0u, 0};
  esc.next = __shfl_sync(0xffffffffu, window0, 0);
  esc.next_stage = esc.next >> 17;
  uint32_t base = a.base;
  asm volatile("" : "+r"(base));
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // this warp's tile, this lane's 16 B of each of the 3 parts
  const uint64_t xdesc = sw128_desc(xring);
  float D[ACC];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
  uint32_t A0[16], A1[16];  // A fragments, alternating by stage: one in flight while the next decodes
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 q[3];
  q[0] = q[1] = q[2] = make_uint4(0, 0, 0, 0);
  auto load_stage = [&](int s) {  // wait for stage s, LDS this lane's 48 B
    if (s < ns) {
      const int slot = s % STAGES;
      mbar_wait(full + 8 * slot, (s / STAGES) & 1);
      const uint32_t at = wl + slot * WB;
      q[0] = lds128(at); q[1] = lds128(at + 512); q[2] = lds128(at + 1024);
    }
  };
  auto release_w = [&](int s, uint32_t (&A)[16]) {
    pin(A);  // the decoded fragment (a function of all 3 LDS results) exists before the arrive
    __syncwarp();
    if (lane == 0 && s < ns) mbar_arrive(wempty + 8 * (s % STAGES));
  };
  auto release_x = [&](int s) {  // stage s's wgmmas retired: its x slot may refill
    __syncwarp();
    if (lane == 0 && s < ns) mbar_arrive(xempty + 8 * (s % STAGES));
  };
  auto issue = [&](int s, uint32_t (&A)[16]) {  // D += A x x box, 4 k16 steps; scale-d 0 only on the first
    pin(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xdesc + (uint64_t)(((s % STAGES) * XB) >> 4);
#pragma unroll
    for (int k = 0; k < 4; k++) mma_rs<TOKENS>(D, A + 4 * k, d + 2 * k, (s | k) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    pin(D);
  };
  auto step = [&](int s, uint32_t (&A)[16], uint32_t (&Aprev)[16]) {
    decode_stage(q, base, A);
    patch_escapes(A, s, esc, lane);
    issue(s, A);
    release_w(s, A);
    if (s + 1 < ns) load_stage(s + 1);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    pin(Aprev);
    if (s > 0) release_x(s - 1);
  };
  load_stage(0);
  step(0, A0, A1);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < ns; s += 2) {
    step(s, A1, A0);
    step(s + 1, A0, A1);
  }
  if (s < ns) step(s, A1, A0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  pin(D);
  pin(A0);
  pin(A1);
  release_x(ns - 1);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the peer armed its slab barriers
  const uint32_t slab = bars + 2048 + g * XB, sbar = rbar + 8 * g;
  if (ks == 0) swap_half<ACC / 2, 0, TOKENS>(D, slab, sbar, 1u, tid & 127);
  else swap_half<0, ACC / 2, TOKENS>(D, slab, sbar, 0u, tid & 127);
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");  // the warpgroup has read its slab
  if (ks == 0) stage_half<0, TOKENS>(D, slab, w, lane);
  else stage_half<TOKENS / 16, TOKENS>(D, slab, w, lane);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (w == 0 && lane == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&omap), "r"(col0 + 64 * g), "r"(ks * (TOKENS / 2)), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}
}  // namespace split12_t1055bf

"""

_SPLITK_HOST = r"""
namespace splitk {  // ---------------- host
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(TensorMap) && alignof(TensorMap) % alignof(CUtensorMap) == 0, "TensorMap");

static TensorMap bf16_map(const torch::Tensor& t, int box_outer) {
  static EncodeTiled encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "splitk: cuTensorMapEncodeTiled not found");
    encode = (EncodeTiled)fn;
  }
  TORCH_CHECK(t.dim() == 2 && t.scalar_type() == torch::kBFloat16 && t.is_contiguous() && t.is_cuda(),
              "splitk: a tensor map needs a contiguous 2D BF16 CUDA tensor");
  TORCH_CHECK((uintptr_t)t.data_ptr() % 16 == 0 && t.size(1) * 2 % 16 == 0 && box_outer >= 1 && box_outer <= 256,
              "splitk: tensor map alignment");
  cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  TensorMap m;
  const CUresult r = encode((CUtensorMap*)&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box,
                            estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "splitk: cuTensorMapEncodeTiled failed (", (int)r, ")");
  return m;
}
}  // namespace splitk

namespace split12_t1055bf {
template <int TOKENS, int STAGES, bool PRELOAD, int EPI>
static void launch(const Args& a, const torch::Tensor& x, const torch::Tensor& out, int ks) {
  using S = Shape<TOKENS, STAGES>;
  constexpr int SMEM = S::SMEM + 2048 + 2 * S::X_BYTES;  // the bars' 2 KB, 2 slabs
  static_assert(SMEM <= 227 * 1024, "split12: shared memory");
  auto k = kernel<TOKENS, STAGES, PRELOAD, EPI>;
  TORCH_CHECK(a.m >= 1 && a.m <= TOKENS && ks == 2, "split12: ", a.m, " tokens on a ", TOKENS, "-token variant, KS ", ks,
              " (the epilogue swaps K halves: KS 2 only)");
  const TensorMap xmap = bf16_map(x, TOKENS), omap = bf16_map(out, TOKENS / 2);
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.nb, ks);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = 1;
  attr[1].val.clusterDim.y = ks;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, a, xmap, omap));
}
}  // namespace split12_t1055bf

// [m][64 kc] and out [m][128 nb] (BF16), the plan's escape lists and its own counters [2 nb]
void split12_run(int64_t variant, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc,
                 torch::Tensor counters, int64_t ks, int64_t base) {
  TORCH_CHECK(w.dim() == 4 && w.size(2) == 8 && w.size(3) == 1536 && w.scalar_type() == torch::kUInt8 &&
              w.is_contiguous(), "split12: packed W");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && x.size(0) == out.size(0) && x.size(1) == 64 * w.size(1) &&
              out.size(1) == 128 * w.size(0), "split12: x / out shapes");
  TORCH_CHECK(ks >= 1 && ks <= 64 && ks <= w.size(1), "split12: ", ks, " K splits of ", w.size(1), " chunks");
  const int64_t lists = ks * w.size(0) * 8;
  TORCH_CHECK(esc.scalar_type() == torch::kInt32 && esc.is_contiguous() && esc.numel() >= 32 * lists + 32 &&
              (esc.numel() - 32) % lists == 0, "split12: escape lists");
  TORCH_CHECK(counters.scalar_type() == torch::kInt32 && counters.numel() >= 2 * w.size(0), "split12: counters");
  split12_t1055bf::Args a = {};
  a.w = (const uint8_t*)w.data_ptr();
  a.esc = (const uint32_t*)esc.data_ptr();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.counters = counters.data_ptr<int>();
  a.ecap = (int)((esc.numel() - 32) / lists);
  a.m = (int)x.size(0);
  a.n = (int)out.size(1);
  a.kc = (int)w.size(1);
  a.nb = (int)w.size(0);
  a.base = (uint32_t)(base & 0xffffffff);
  switch (variant) {
@@SK_CASES@@
  }
  TORCH_CHECK(false, "split12: no variant ", variant);
}

"""
_SPLITK_DECL = ("void split12_run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                "int64_t, int64_t);")
_SK_VARIANTS = [(128, 5, True, 1), (128, 5, True, 7)]
_SK_PLANS = {("unpooler", 8192, 128): (1, 2)}  # D10V16Pooler s194: T=128 concurrent (qb parent; qkv already on qb)
# NEARBY-0315 SKX (t-1029): token counts the m=128 route also serves, each checked at prepare like m=128
# (one-hot, random x, counters); without the key they stay on SGLang's GEMM. Same route object, so no
# new tensor: the arena and its copies are unchanged.
# SKXN (t-1029, t-1026 085306Z): down to 80, the split12-vs-GEMM edge (SKXL: d96s STRICT, 33..64 lose)
_SK_NEARBY = {("unpooler", 8192, 128): range(80, 128)}


def _mma_rs_src(n):
    """split12's mma_rs<n>: wgmma m64n<n>k16, FP32 += BF16 A from 4 registers x BF16 B (the x box) by descriptor;
    scale-d from a register (0 on a CTA's first k16, so the accumulators are never zero-filled)."""
    acc = n // 2
    regs = ", ".join("%%%d" % i for i in range(acc))
    a = ", ".join("%%%d" % (acc + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(acc))
    return ("template <> __device__ __forceinline__ void mma_rs<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, "
            "int scale_d) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '               "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n'
            "               : %s\n"
            '               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n'
            % (n, acc, acc + 5, n, regs, a, acc + 4, outs))




def _splitk_device_source():
    """split12's device code, with the wgmma wrappers the variants use."""
    widths = sorted({v[0] for v in _SK_VARIANTS})
    return _SPLITK_DEVICE.replace("@@MMA_RS@@", "".join(_mma_rs_src(n) for n in widths))


def _splitk_source():
    cases = "\n".join("    case %d: split12_t1055bf::launch<%d, %d, %s, %d>(a, x, out, (int)ks); return;"
                      % (i, tokens, stages, "true" if preload else "false", epi)
                      for i, (tokens, stages, preload, epi) in enumerate(_SK_VARIANTS))
    src = _SPLITK_INCLUDES + _splitk_device_source() + _SPLITK_HOST.replace("@@SK_CASES@@", cases)
    for a, b in (("splitk", "splitk_ul"), ("split12_t1055bf", "split12_t1055bf_ul")):
        src = src.replace("namespace %s {" % a, "namespace %s {" % b).replace("%s::" % a, "%s::" % b)
        src = src.replace("using namespace %s;" % a, "using namespace %s;" % b)
    return src


_SPLITK = {}  # the split12 extension, built on a thread prepare() starts first: "thread", "ext"/"error"


def _build_splitk():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_layer_z53_fin_splitk_t963b_s39_t1055s12bf", cpp_sources=_SPLITK_DECL, cuda_sources=_splitk_source(),
                       functions=["split12_run"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _splitk_start():
    """Compile the split12 extension on a thread while prepare() builds the incumbent's (CPU work)."""
    import threading

    def build():
        try:
            _SPLITK["ext"] = _build_splitk()
        except (RuntimeError, ImportError, OSError) as e:
            _SPLITK["error"] = str(e).splitlines()[-1][:200] if str(e) else type(e).__name__
    _SPLITK["thread"] = threading.Thread(target=build, daemon=True)
    _SPLITK["thread"].start()


def _splitk_ext():
    """The built extension, or None after printing why the build failed (the incumbent routes then run)."""
    if "thread" not in _SPLITK:
        _splitk_start()
    _SPLITK["thread"].join()
    if "ext" not in _SPLITK:
        print(f"split12 build failed ({_SPLITK.get('error')}): the incumbent unpooler route runs")
    return _SPLITK.get("ext")

_SK_OFFSET_BITS = (0, 8, 16, 24, 4, 12, 20, 28)  # value v's exponent offset (3 bits) in its step's control word
_SK_SIGN_BITS = (7, 15, 23, 31, 11, 19, 27, 3)  # value v's sign bit


def _sk_fragments(w):
    """W [n, k] BF16 -> wgmma A-fragment order [n / 16 tiles, k / 64 chunks, 4 steps, 32 lanes, 8 values]"""
    n, k = w.shape
    f = w.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, half, g, chunk, step, kh, t, e
    return f.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(n // 16, k // 64, 4, 32, 8)


def _sk_encode(bits):
    """BF16 bits [T, KC, 4, 32, 8] (int32) -> (units uint8 [T, KC, 3, 32, 16], window base, escapes int64 [E, 6] =
    (tile, chunk, step, lane, value, exponent xor base))"""
    t, kc = bits.shape[:2]
    dev = bits.device
    exp7, sign = (bits >> 8) & 127, bits >> 15
    base = int(torch.bincount(exp7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    off = exp7 - base
    inside = (off >= 0) & (off < 8)
    off = torch.where(inside, off, 0).long()
    ctl = ((off << torch.tensor(_SK_OFFSET_BITS, device=dev))
           | (sign.long() << torch.tensor(_SK_SIGN_BITS, device=dev))).sum(-1)  # disjoint bits: the sum is the OR
    ctl = torch.where(ctl >= 2 ** 31, ctl - 2 ** 32, ctl).int()  # [T, KC, 4 steps, 32 lanes]
    low = (bits & 255).to(torch.uint8)
    parts = (low[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16),
             low[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16),
             ctl.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(t, kc, 32, 16))
    out = torch.argwhere(~inside)
    esc = torch.cat((out, (exp7[tuple(out.t())] ^ base)[:, None].long()), 1)
    return torch.stack(parts, 2).contiguous(), base, esc


def _sk_decode(units, base, esc):
    """Independent decoder of _sk_encode's units (the kernel's byte permutes, vectorised) -> BF16 bits [T, KC, 4, 32, 8]"""
    t, kc = units.shape[:2]
    dev = units.device
    words = units.view(torch.int32).view(t, kc, 3, 32, 4).long() & 0xffffffff
    low = words[:, :, 0:2].reshape(t, kc, 2, 32, 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(t, kc, 4, 32, 2, 1)
    low = ((low >> (8 * torch.arange(4, device=dev))) & 255).reshape(t, kc, 4, 32, 8)
    ctl = words[:, :, 2].permute(0, 1, 3, 2)[..., None]  # [T, KC, 4 steps, 32 lanes, 1]
    off = (ctl >> torch.tensor(_SK_OFFSET_BITS, device=dev)) & 7
    sign = (ctl >> torch.tensor(_SK_SIGN_BITS, device=dev)) & 1
    val = (((base + off) | (sign << 7)) << 8) | low
    if len(esc):
        tile, chunk, step, lane, value, xor = esc.t()
        val[tile, chunk, step, lane, value] ^= xor << 8
    return val.int()


def _sk_unpack(blocks, word, esc, n, k):
    """_sk_pack's inverse through the independent decoder: blocks [n / 128, k / 64, 8, 1536] -> BF16 bits [n, k]"""
    units = blocks.permute(0, 2, 1, 3).reshape(n // 16, k // 64, 3, 32, 16)
    f = _sk_decode(units, word & 255, esc).view(n // 16, k // 64, 4, 8, 4, 2, 2, 2)  # tile, chunk, step, g, t, kh, half, e
    return f.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(n, k)


def _sk_pack(w):
    """split12's form of W [n, k] BF16: (blocks uint8 [n / 128, k / 64, 8 tiles, 1536]: one stage's 12,288 B per block
    and chunk, contiguous for one bulk copy; the base in every byte of a word; escapes), or None unless _sk_unpack
    returns W bit for bit"""
    n, k = w.shape
    if n % 128 or k % 64:
        return None
    units, base, esc = _sk_encode(_sk_fragments(w).view(torch.int16).int() & 0xffff)
    blocks = units.reshape(n // 128, 8, k // 64, 1536).permute(0, 2, 1, 3).contiguous()
    word = base * 0x01010101
    if not torch.equal(_sk_unpack(blocks, word, esc, n, k), w.view(torch.int16).int() & 0xffff):
        return None
    return blocks, word, esc


def _sk_escape_lists(esc, nb, kc, ks):
    """The kernel's escape lists for grid (nb, ks), int32: one slot of `cap` entries per (split, block, warp), cap a
    multiple of 32 above the longest list so every list ends in a sentinel (-1), then 32 sentinels for the last window
    load. Entry = stage within the split << 17 | lane << 12 | A register << 8 | half << 7 | exponent xor."""
    dev = esc.device
    slots, cap = ks * nb * 8, 32
    if len(esc):
        tile, chunk, step, lane, value, xor = esc.t()
        starts = torch.arange(ks + 1, device=dev) * kc // ks  # each split's first chunk, as the kernel splits K
        split = torch.searchsorted(starts, chunk.contiguous(), right=True) - 1
        stage = chunk - starts[split]
        entry = (stage << 17) | (lane << 12) | ((4 * step + value // 2) << 8) | ((value % 2) << 7) | xor
        slot = (split * nb + tile // 8) * 8 + tile % 8
        order = torch.argsort(slot * 65536 + stage, stable=True)
        slot, entry = slot[order], entry[order]
        rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
        cap = (int(torch.bincount(slot, minlength=slots).max()) + 1 + 31) // 32 * 32
    lists = torch.full((slots * cap + 32,), -1, dtype=torch.int64, device=dev)
    if len(esc):
        lists[slot * cap + rank] = entry
    return lists.to(torch.int32)


def _sk_lane_lists_u4(esc, nb, kc, ks):
    """The kernel's escapes for grid (nb, ks) as per-lane lists, int32 [ks][nb][8 warps][4 entries][32 lanes]: each
    lane's entries in stage then A-register order, -1 after the last (entry i of all 32 lanes is one coalesced row).
    Entry = stage within the split << 17 | lane << 12 | A register << 8 | half << 7 | exponent xor. None when a lane
    holds more than 4 escapes or more than 3 in one stage (the kernel's registers and patch rounds)."""
    dev = esc.device
    slots = ks * nb * 8
    lanes = torch.full((slots * 32, 4), -1, dtype=torch.int64, device=dev)
    if len(esc):
        tile, chunk, step, lane, value, xor = esc.t()
        starts = torch.arange(ks + 1, device=dev) * kc // ks  # each split's first chunk, as the kernel splits K
        split = torch.searchsorted(starts, chunk.contiguous(), right=True) - 1
        stage = chunk - starts[split]
        reg = 4 * step + value // 2
        entry = (stage << 17) | (lane << 12) | (reg << 8) | ((value % 2) << 7) | xor
        key = ((split * nb + tile // 8) * 8 + tile % 8) * 32 + lane  # (split, block, warp) slot and lane
        order = torch.argsort(key * 2 ** 20 + stage * 32 + reg * 2 + value % 2, stable=True)
        key, stage, entry = key[order], stage[order], entry[order]
        rank = torch.arange(len(key), device=dev) - torch.searchsorted(key, key)
        four = (key[3:] == key[:-3]) & (stage[3:] == stage[:-3])  # sorted: a fourth entry of one lane and stage
        if int(rank.max()) >= 4 or bool(four.any()):
            return None
        lanes[key, rank] = entry
    return lanes.view(slots, 32, 4).transpose(1, 2).contiguous().view(-1).to(torch.int32)


def _splitk_device_source_peu4():
    """_SPLITK_DEVICE with E65 UNI's escape walk replaced by peu-cap4 lane registers (bf16 t193-peu-cap4
    e873701f, verbatim device logic); every anchor is asserted, so a drift fails the build loudly."""
    uni_walk = """// The warp's escape list, sorted by stage: entry = stage << 17 | lane << 12 | register << 8 | half << 7 | exponent xor.
struct EscapeCursor {
  const uint32_t* list;
  uint32_t window, next, next_stage;
  int index;
};
__device__ __forceinline__ void patch_escapes(uint32_t (&A)[16], int stage, EscapeCursor& c, int lane) {
  while (c.next_stage == (uint32_t)stage) {
    const uint32_t e = c.next;
    const uint32_t x = lane == (int)((e >> 12) & 31) ? (e & 0x7fu) << (8 + ((e >> 7) & 1) * 16) : 0u;
    ++c.index;
    if ((c.index & 31) == 0) c.window = __ldg(c.list + c.index + lane);
    c.next = __shfl_sync(0xffffffffu, c.window, c.index & 31);
    c.next_stage = c.next >> 17;
    switch ((e >> 8) & 15) {
      case 0: A[0] ^= x; break;   case 1: A[1] ^= x; break;   case 2: A[2] ^= x; break;   case 3: A[3] ^= x; break;
      case 4: A[4] ^= x; break;   case 5: A[5] ^= x; break;   case 6: A[6] ^= x; break;   case 7: A[7] ^= x; break;
      case 8: A[8] ^= x; break;   case 9: A[9] ^= x; break;   case 10: A[10] ^= x; break; case 11: A[11] ^= x; break;
      case 12: A[12] ^= x; break; case 13: A[13] ^= x; break; case 14: A[14] ^= x; break; default: A[15] ^= x; break;
    }
  }
}"""
    lane_patch = """// A lane's next escapes (at most 4 per lane and 3 per lane and stage: _sk_lane_lists_u4 refuses other plans),
struct LaneEscapes {
  uint32_t e0, e1, e2, e3;
};
__device__ __forceinline__ void apply_escape(uint32_t (&A)[16], int stage, LaneEscapes& l) {
  const bool hit = (l.e0 >> 17) == (uint32_t)stage;
  const int r = (int)((l.e0 >> 8) & 15);
  const uint32_t x = hit ? (l.e0 & 0x7fu) << (8 + ((l.e0 >> 7) & 1) * 16) : 0u;
#pragma unroll
  for (int i = 0; i < 16; i++) A[i] ^= i == r ? x : 0u;
  l.e0 = hit ? l.e1 : l.e0;
  l.e1 = hit ? l.e2 : l.e1;
  l.e2 = hit ? l.e3 : l.e2;
  l.e3 = hit ? 0xffffffffu : l.e3;
}
__device__ __forceinline__ void patch_escapes(uint32_t (&A)[16], int stage, LaneEscapes& l) {
  if (__any_sync(0xffffffffu, (l.e0 >> 17) == (uint32_t)stage)) {
    apply_escape(A, stage, l);
    if (__any_sync(0xffffffffu, (l.e0 >> 17) == (uint32_t)stage)) {
      apply_escape(A, stage, l);
      if (__any_sync(0xffffffffu, (l.e0 >> 17) == (uint32_t)stage)) apply_escape(A, stage, l);
    }
  }
}"""
    uni_prologue = """  // the first escape window loads before the producers start the W flood (a load issued after it waits behind it)
  const uint32_t* list = a.esc + (size_t)((ks * a.nb + nb) * 8 + (warp & 7)) * a.ecap;
  const uint32_t window0 = warp < 8 ? __ldg(list + lane) : 0u;"""
    lane_prologue = """  // the lane's escapes load before the producers start the W flood (a load issued after it waits behind it)
  LaneEscapes esc = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  if (warp < 8) {
    const uint32_t* el = a.esc + (size_t)((ks * a.nb + nb) * 8 + warp) * 128 + lane;
    esc.e0 = __ldg(el);
    esc.e1 = __ldg(el + 32);
    esc.e2 = __ldg(el + 64);
    esc.e3 = __ldg(el + 96);
  }"""
    uni_init = """  EscapeCursor esc = {list, window0, 0u, 0u, 0};
  esc.next = __shfl_sync(0xffffffffu, window0, 0);
  esc.next_stage = esc.next >> 17;"""
    edits = [
        ("  const uint32_t* esc;    // escape lists [ks][nb][8 warps][ecap], each sentinel-terminated, then 32 sentinels",
         "  const uint32_t* esc;    // lane escape lists [ks][nb][8 warps][4 entries][32 lanes], ~0 past a lane's last"),
        ("  int ecap, m, n, kc, nb;", "  int m, n, kc, nb;"),
        (uni_walk, lane_patch),
        (uni_prologue, lane_prologue),
        (uni_init, ""),
        ("    patch_escapes(A, s, esc, lane);", "    patch_escapes(A, s, esc);"),
    ]
    src = _SPLITK_DEVICE
    for old, new in edits:
        assert src.count(old) == 1, "peu4 device anchor missing: %r" % old[:70]
        src = src.replace(old, new)
    widths = sorted({v[0] for v in _SK_VARIANTS})
    return src.replace("@@MMA_RS@@", "".join(_mma_rs_src(n) for n in widths))


def _splitk_host_peu4():
    """_SPLITK_HOST with the lane-list shape check (cap4: 128 entries per (split, block, warp)) and no ecap."""
    edits = [
        ("// [m][64 kc] and out [m][128 nb] (BF16), the plan's escape lists and its own counters [2 nb]",
         "// [m][64 kc] and out [m][128 nb] (BF16), the plan's lane escape lists and its own counters [2 nb]"),
        ("""  TORCH_CHECK(esc.scalar_type() == torch::kInt32 && esc.is_contiguous() && esc.numel() >= 32 * lists + 32 &&
              (esc.numel() - 32) % lists == 0, "split12: escape lists");""",
         """  TORCH_CHECK(esc.scalar_type() == torch::kInt32 && esc.is_contiguous() && esc.numel() == 128 * lists,
              "split12: lane escape lists");"""),
        ("  a.ecap = (int)((esc.numel() - 32) / lists);\n", ""),
        ("void split12_run(int64_t variant,", "void split12_u4_run(int64_t variant,"),
    ]
    src = _SPLITK_HOST
    for old, new in edits:
        assert src.count(old) == 1, "peu4 host anchor missing: %r" % old[:70]
        src = src.replace(old, new)
    return src


def _splitk_source_peu4():
    cases = "\n".join("    case %d: split12_t1055bf::launch<%d, %d, %s, %d>(a, x, out, (int)ks); return;"
                      % (i, tokens, stages, "true" if preload else "false", epi)
                      for i, (tokens, stages, preload, epi) in enumerate(_SK_VARIANTS))
    src = _SPLITK_INCLUDES + _splitk_device_source_peu4() + _splitk_host_peu4().replace("@@SK_CASES@@", cases)
    for a, b in (("splitk", "splitk_u4"), ("split12_t1055bf", "split12_t1055bf_u4")):
        src = src.replace("namespace %s {" % a, "namespace %s {" % b).replace("%s::" % a, "%s::" % b)
        src = src.replace("using namespace %s;" % a, "using namespace %s;" % b)
    return src


_SPLITK_DECL_PEU4 = ("void split12_u4_run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                     "torch::Tensor, int64_t, int64_t);")
_SPLITK_PEU4 = {}  # the peu4 split12 extension, built on a thread like _SPLITK: "thread", "ext"/"error"


def _build_splitk_peu4():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_layer_z53_splitk_s2_D10V16Unpool_s39_t1055s12bf", cpp_sources=_SPLITK_DECL_PEU4,
                       cuda_sources=_splitk_source_peu4(), functions=["split12_u4_run"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                            "--expt-relaxed-constexpr"])


def _splitk_start_peu4():
    """Compile the peu4 split12 extension on a thread while prepare() builds the incumbent's (CPU work)."""
    import threading

    def build():
        try:
            _SPLITK_PEU4["ext"] = _build_splitk_peu4()
        except (RuntimeError, ImportError, OSError) as e:
            _SPLITK_PEU4["error"] = str(e).splitlines()[-1][:200] if str(e) else type(e).__name__
    _SPLITK_PEU4["thread"] = threading.Thread(target=build, daemon=True)
    _SPLITK_PEU4["thread"].start()


def _splitk_ext_peu4():
    """The built peu4 extension, or None after printing why the build failed (UNI then runs)."""
    if "thread" not in _SPLITK_PEU4:
        _splitk_start_peu4()
    _SPLITK_PEU4["thread"].join()
    if "ext" not in _SPLITK_PEU4:
        print(f"split12 peu4 build failed ({_SPLITK_PEU4.get('error')}): UNI runs")
    return _SPLITK_PEU4.get("ext")


def _splitk_start_peu4_if_wanted(w):
    """Start the peu4 split12 build on a thread when the v16 unpooler passes the cap4 lane census (fast: one
    pack and census on the untimed path); otherwise UNI runs and peu4 never builds."""
    plan = _SK_PLANS.get(("unpooler", 8192, 128))
    try:
        pack = _sk_pack(w.contiguous()) if (plan is not None and w.shape[0] == 8192 and w.shape[1] % 64 == 0) else None
        if pack is None:
            return
        blocks, _, esc = pack
        if _sk_lane_lists_u4(esc, blocks.shape[0], blocks.shape[1], plan[1]) is None:
            print("split12 unpooler m=128: a lane overflows cap4; peu4 does not build (UNI runs)")
            return
    except Exception as e:
        print(f"split12 unpooler m=128: lane census failed ({e}); peu4 does not build (UNI runs)")
        return
    _splitk_start_peu4()


def _sk_random_ok(run, w, m, tag):
    """normal and 'outliers' x within 0.8 of the task's bounds (rel L2 1e-2, any row 5x) against FP64"""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(175)
    for scale in (1.0, 30.0):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=w.device)[: k // 100]] *= scale
        x = x.to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        run(x, out)
        ref = x.double() @ w.double().t()
        err = float((out.double() - ref).norm() / ref.norm())
        row = float(((out.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (bool(torch.isfinite(out).all()) and err <= 8e-3 and row <= 4e-2):
            print(f"{tag}: random x scale {scale} rel L2 {err:.2e}, worst row {row:.2e}")
            return False
    return True


def _sk_run(route, xs, o):
    """One split12 launch from a plain state["sk"] tuple (extension, peu4 form, variant, blocks, lists, counters,
    KS, word). The tuple keeps its tensors in plain state, where PAD-ARENA places them and the judge copies them."""
    ext, peu, variant, blocks, lists, counters, ks, word = route
    if peu:
        ext.split12_u4_run(variant, blocks, xs, o, lists, counters, ks, word)
    else:
        ext.split12_run(variant, blocks, xs, o, lists, counters, ks, word)


def _sk_setup(dense):
    """state["sk"]: (layer, n, m) -> _sk_run tuple for each _SK_PLANS shape whose plan fits and whose build, exact
    pack, one-hot, random-x and counter checks pass; any failure leaves that shape on its incumbent route."""
    routes = {}
    ext = _splitk_ext()
    if ext is None:
        return routes
    packs = {}
    for (layer, n, m), (variant, ks) in _SK_PLANS.items():
        w = dense[layer]
        tag = f"split12 {layer} m={m}"
        tokens = _SK_VARIANTS[variant][0] if 0 <= variant < len(_SK_VARIANTS) else 0
        fits = w.shape[0] == n and n % 128 == 0 and w.shape[1] % 64 == 0
        if not (fits and 1 <= m <= tokens and 1 <= ks <= min(64, w.shape[1] // 64)):
            print(f"{tag}: plan {(variant, ks)} does not fit W {tuple(w.shape)}; split12 does not run")
            continue
        if layer not in packs:
            packs[layer] = _sk_pack(w)
        if packs[layer] is None:
            print(f"{tag}: the 12-bit pack is not exact; split12 does not run")
            continue
        blocks, word, esc = packs[layer]
        nb, kc = blocks.shape[0], blocks.shape[1]
        peu, peu_ext = None, None
        if (layer, n) == ("unpooler", 8192):  # s167: peu-cap4 on the v16 unpooler; UNI below is the fallback
            peu = _sk_lane_lists_u4(esc, nb, kc, ks)
            if peu is None:
                print(f"{tag}: a lane overflows cap4; the unpooler keeps UNI")
            else:
                peu_ext = _splitk_ext_peu4()
                if peu_ext is None:
                    peu = None
        lists = peu if peu is not None else _sk_escape_lists(esc, nb, kc, ks)
        counters = torch.zeros(2 * blocks.shape[0], dtype=torch.int32, device=w.device)  # this route's own

        route = (peu_ext if peu is not None else ext, peu is not None, variant, blocks, lists, counters, ks, word)

        def run(xs, o, route=route):  # the checks below only; state keeps the plain tuple
            _sk_run(route, xs, o)
        try:
            ok = _onehot_ok(run, w, m, tag) and _sk_random_ok(run, w, m, tag)
            torch.cuda.synchronize()
            ok = ok and int(counters.abs().sum()) == 0  # every block's last poller reset both counters
        except RuntimeError as e:
            print(f"{tag} check failed ({e})")
            ok = False
        if ok:
            routes[(layer, n, m)] = route
        print(f"{tag} variant {variant} KS {ks}: {'runs' if ok else 'does not run'}")
        for mm in _SK_NEARBY.get((layer, n, m), ()) if ok else ():  # NEARBY-0315 SKX: this route at fewer tokens
            t = f"split12 {layer} m={mm} (the m={m} route)"
            try:
                good = _onehot_ok(run, w, mm, t) and _sk_random_ok(run, w, mm, t)
                torch.cuda.synchronize()
                good = good and int(counters.abs().sum()) == 0
            except RuntimeError as e:
                print(f"{t} check failed ({e})")
                good = False
            if good:
                routes[(layer, n, mm)] = route
            print(f"{t}: {'runs' if good else 'does not run'}")
    return routes








POOL256_PIN = False


def _lt_pinned_plans():
    plans = dict(_LT_PINNED)
    if POOL256_PIN:
        plans[("pooler", 256)] = (3, (66, 18, 1, 0, 0, 0, 35, 0, 2))
    return plans


# PAD-ARENA (layout:judge-prepare-pad): prepare() ends by moving every tensor of its plain dict/list/tuple state
# into one uint8 storage at fixed offsets, so a pad allocated before prepare() moves the arena's base, not our
# internal layout, and a copy of the state copies the arena as one block. Values are copied bit for bit; the pad
# and every other allocation are never read.
PAD_ARENA = True
PAD_ARENA_OFFSET = 0  # bytes past the arena's 2 MiB-aligned base, a multiple of 512: the owners' layout knob
_ARENA_BIG, _ARENA_BIG_ALIGN, _ARENA_ALIGN = 1 << 20, 2 << 20, 512  # >= 1 MiB on 2 MiB, as cudaMalloc segments


def _arena_storages(obj, device, order):
    """The distinct storages on `device` of every tensor in a plain dict/list/tuple state, first-seen order."""
    if isinstance(obj, torch.Tensor):
        s = obj.untyped_storage()
        if obj.device == device and s.data_ptr() not in order:
            order[s.data_ptr()] = s
    elif type(obj) is dict:
        for v in obj.values():
            _arena_storages(v, device, order)
    elif type(obj) in (list, tuple):
        for v in obj:
            _arena_storages(v, device, order)


def _arena_views(obj, device, arena, offsets):
    """The state with each such tensor rebuilt as a plain view of the arena: same dtype, size, stride and storage
    offset at its storage's arena offset, so tensors that shared storage still share it."""
    if isinstance(obj, torch.Tensor):
        if obj.device != device:
            return obj
        off = offsets[obj.untyped_storage().data_ptr()]
        return torch.empty(0, dtype=obj.dtype, device=device).set_(
            arena, off // obj.element_size() + obj.storage_offset(), obj.size(), obj.stride())
    if type(obj) is dict:
        return {k: _arena_views(v, device, arena, offsets) for k, v in obj.items()}
    if type(obj) in (list, tuple):
        return type(obj)(_arena_views(v, device, arena, offsets) for v in obj)
    return obj


def _pad_arena(state, device):
    """PAD-ARENA: state's device tensors as views of one 2 MiB-aligned arena, storages placed in first-seen order."""
    if PAD_ARENA_OFFSET < 0 or PAD_ARENA_OFFSET % _ARENA_ALIGN:
        raise ValueError("PAD_ARENA_OFFSET must be a non-negative multiple of 512")
    order = {}
    _arena_storages(state, device, order)
    offsets, end = {}, 0
    for key, s in order.items():
        align = _ARENA_BIG_ALIGN if s.nbytes() >= _ARENA_BIG else _ARENA_ALIGN
        offsets[key] = -(-end // align) * align
        end = offsets[key] + s.nbytes()
    raw = torch.empty(end + PAD_ARENA_OFFSET + _ARENA_BIG_ALIGN, dtype=torch.uint8, device=device)
    base = -raw.data_ptr() % _ARENA_BIG_ALIGN + PAD_ARENA_OFFSET  # our own arena's alignment, nothing else's
    for key, s in order.items():
        offsets[key] += base
        src = torch.empty(0, dtype=torch.uint8, device=device).set_(s, 0, (s.nbytes(),), (1,))
        raw[offsets[key]:offsets[key] + s.nbytes()].copy_(src)
    placed = _arena_views(state, device, raw.untyped_storage(), offsets)
    torch.cuda.synchronize()
    print(f"pad arena: {len(order)} storages, {end} B, offset {PAD_ARENA_OFFSET}")
    return placed


def prepare(weights):
    _splitk_start()  # the split12 build overlaps _build's modules
    _splitk_start_peu4_if_wanted(weights["unpooler"])  # s167: the peu4 unpooler build overlaps _build too
    device = weights["qkv_gate"].device
    tiny_keys = {"tiny_bf16": [], "tiny_f32": []}
    tiny_plans = {}
    for (layer, n, bucket), plan in _TINY_PLANS.items():
        fn, key = _tiny_key(layer, weights[layer].shape[1], bucket, plan)
        if key not in tiny_keys[fn]:
            tiny_keys[fn].append(key)
        tiny_plans[(layer, n, bucket)] = (fn, tiny_keys[fn].index(key))
    sab_keys = []
    for (layer, n, mt), plan in _SAB_PLANS.items():
        if _sab_key(plan, mt) not in sab_keys:
            sab_keys.append(_sab_key(plan, mt))
    attn_ext, moe_ext, lt_ext, tiny_ext, sab_ext, mega_ext, pr_ext, big_ext, lq_ext = _build(tiny_keys, sab_keys)
    moe_ext.moe_init()  # the hot path's wide-item side stream and fork/join events, created once per process
    ol_keys, qb_keys = _ol_keys(), _plan_keys(_QB_PLANS.values())
    tiny_weights = {"router": weights["router"].contiguous()}
    for layer, n, _ in tiny_plans:
        if layer != "router" and (layer, n) not in tiny_weights:
            tiny_weights[(layer, n)] = _tiny_pack(weights[layer].contiguous(), n)
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    boundaries = {}
    for name, post, gate, pre in (
        ("attn_boundary", post_attn, weights["attn_residual_gate"], pre_ffn),
        ("ffn_boundary", post_ffn, weights["ffn_residual_gate"], next_pre_attn),
    ):
        op = FusedPostNormResidualPreNorm(post, _residual(gate), pre)
        op._ensure_cached_weights(torch.bfloat16)
        boundaries[name] = {
            "post": op._cc_post_weight, "pre": op._cc_pre_weight,
            "alpha": op._cc_alpha, "beta": op._cc_beta,
        }
    state = {
        "attn": attn_ext,
        "moe": moe_ext,
        "lt": lt_ext,
        "tiny_ext": tiny_ext,
        "sab_ext": sab_ext,
        "sab": _mid_plans(weights, sab_ext, sab_keys),
        "gv": _gv_plans(weights, sab_ext),
        "ost": _ost_plan(weights, sab_ext),
        "big_ext": big_ext,
        "lq_ext": lq_ext,
        "lq": _lq_plans(weights, lq_ext),
        "ol": {(layer, n): (first, last, ol_keys.index(key), _big_pack(weights[layer][:n].contiguous(), 64))
               for (layer, n), (first, last, key) in _OL_PLANS.items()},
        "qb": {(layer, n): (first, last, qb_keys.index(key)) for (layer, n), (first, last, key) in _QB_PLANS.items()},
        "tiny": {key: (idx, tiny_weights["router" if key[0] == "router" else key[:2]])
                 for key, (_, idx) in tiny_plans.items()},
        "orf_grid": torch.cuda.get_device_properties(device).multi_processor_count - ORF_VCL_SMS,
        "lt_ws": torch.empty(LT_WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router_hilo": torch.stack((hi, lo)).contiguous(),
        "projection_scratch": {
            name: (torch.zeros(WS_FLOATS, dtype=torch.float32, device=device),
                   torch.zeros(CNT_SLOTS, dtype=torch.int32, device=device))
            for name in ("qkv_gate", "o", "pooler", "router")
        },
        "fragments": {"o": _pack_fragments(weights["o"]),
                      "unpooler": _pack_fragments(weights["unpooler"][:UNPOOL_SLICE])},
        "pdl_scratch": {
            name: (torch.zeros(4 * PDL_PROJ_MAX_TOKENS * HIDDEN, dtype=torch.float32, device=device),
                   torch.zeros(HIDDEN // 16, dtype=torch.int32, device=device))
            for name in ("o", "unpooler")
        },
        "router_bias": weights["router_bias"].float().contiguous(),
        "attn_counters": torch.zeros(ATTN_COUNTERS, dtype=torch.int32, device=device),
        "inv_freq": {500000.0: _inv_freq(500000.0, device), 0.0: _inv_freq(0.0, device)},
        **boundaries,
        "pre_expert_weight": weights["pre_expert_norm"].contiguous(),
        "experts": _pack_experts(weights),
        "side_stream": torch.cuda.Stream(device),
    }
    state["pr8"] = (*_l12_tiny_pack(weights["pooler"]), _tiny_pack(torch.cat((hi, lo), 1).contiguous(), N_EXPERTS))
    state["pdl_scratch"]["pr8"] = (torch.zeros(PR8_WS_FLOATS, dtype=torch.float32, device=device),
                                   torch.zeros(2, dtype=torch.int32, device=device))
    state["pdl_scratch"]["p8"] = (torch.zeros(1, dtype=torch.float32, device=device),
                                  torch.zeros(P8_COUNTERS, dtype=torch.int32, device=device))
    state["pdl_scratch"]["route_compact"] = (torch.zeros(1, dtype=torch.int64, device=device),
                                             torch.zeros(1, dtype=torch.int32, device=device))
    state["route_panel"] = torch.empty((MID16_MAX_M * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=device)
    state["qkv_l12"] = _l12_tiny_pack(weights["qkv_gate"])
    state["pr_ext"] = pr_ext
    state["pr_w"] = _pr_router_pack(weights["router"].contiguous())
    state["pr_l12"] = _pr_pool_pack(weights["pooler"].contiguous(), POOL_ROUTER_SPLITS)
    state["projection_scratch"]["pool_router"] = (
        torch.zeros(16 * 32 * N_EXPERTS, dtype=torch.float32, device=device),
        torch.zeros(72 + N_EXPERTS // 32, dtype=torch.int32, device=device))
    state["mega_ext"] = mega_ext
    state["mega_grid"] = int(mega_ext.mega_grid())
    state["mega_grid"] = min(state["mega_grid"], 130)
    state["mega_ctr"] = torch.zeros(MEGA_COUNTERS, dtype=torch.int32, device=device)
    mega_w, state["mega_pool"] = _mega_weights(weights, state)
    state["mega_w"] = mega_w + [torch.zeros(MEGA_LL_WORDS, dtype=torch.int64, device=device)]
    state["qa_ll"] = torch.zeros(QA_LL_WORDS + QA_PART_WORDS, dtype=torch.int64, device=device)
    for (layer, m), words in _LT_PLANS.items():  # report which tuned algorithms this cuBLASLt takes
        w = state["dense"][layer]
        x = torch.zeros((m, w.shape[1]), dtype=torch.bfloat16, device=device)
        ok = lt_ext.lt_accepts(x, w, list(words), 0, state["lt_ws"])
        print(f"cuBLASLt {layer} m={m}: {'tuned algorithm' if ok else 'heuristic fallback'}")
    state["wt"], state["lt_pinned"] = {}, {}
    version = int(lt_ext.lt_version())
    if version != LT_PINNED_VERSION:
        print(f"cuBLASLt {version}: the pinned algorithms need {LT_PINNED_VERSION}; none run")
    for (layer, m), (layout, cfg) in _lt_pinned_plans().items() if version == LT_PINNED_VERSION else ():
        w = state["dense"][layer]
        if layout and layer not in state["wt"]:
            state["wt"][layer] = w.t().contiguous()
        x = torch.zeros((m, w.shape[1]), dtype=torch.bfloat16, device=device)
        ok = lt_ext.lt_accepts(x, state["wt"][layer] if layout else w, list(cfg), layout, state["lt_ws"])
        if ok:
            state["lt_pinned"][(layer, w.shape[0], m)] = (layout, list(cfg))
        print(f"cuBLASLt {layer} m={m}: {'pinned algorithm' if ok else 'pinned algorithm rejected'}")
    state["sk"] = _sk_setup(state["dense"])
    state["rewrite"] = _rewrite_prepare(weights, state)
    torch.cuda.synchronize()
    # t-1055 qbpk: the qb plans' packed weights, added last so PAD-ARENA keeps every other storage's offset
    state["qb_wp"] = {(layer, n): _qb_pack(weights[layer][:n].contiguous(), key[1])
                      for (layer, n), (first, last, key) in _QB_PLANS.items()}
    # t-1055 ol256: o's route at OL256_FIRST..OL256_LAST tokens. No tensor (it reuses state["ol"]'s packed weights),
    # so PAD-ARENA keeps every storage's offset.
    state["ol256"] = {}
    if OL256_FIRST <= OL256_LAST:
        assert ("o", 8192) in state["ol"], "ol256 reuses the o ol plan's packed weights"
        state["ol256"][("o", 8192)] = (OL256_FIRST, OL256_LAST, ol_keys.index((OL256_BN, OL256_BK, OL256_ST)))
    return _pad_arena(state, device) if PAD_ARENA else state


def _orf_vcl(cfg, max_tokens):
    """t1026 orf: _attention runs attn_verify_vcl for one request of this sliding verify (8 tokens, window 2048,
    past one cluster), whose 2 x 16 CTAs leave orf_grid SMs free."""
    length = cfg["q_len"]
    span = min(cfg["window"] + length - 1, max_tokens) if cfg["window"] else max_tokens
    return (cfg["batch"] == 1 and length == 8 and cfg["window"] == 2048 and bool(float(cfg["rope_theta"]))
            and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and span > _VCL * 64)


_ATTN_SPLIT = {33: 32}  # NEARBY-0315 VS33 (t-1029): full verify batch -> its first sub-batch (seg takes <= 32)


def _attention_split(data, qkv, state, head):
    """NEARBY-0315 VS33: full verify at a batch whose units exceed seg's 32, as two launches over request
    slices: the first `head` requests and the rest, each on its own batch's path and writing its rows of one
    output. Requests are independent and request-major, so each per-request input slices by rows."""
    cfg = data["config"]
    length = cfg["q_len"]
    out = torch.empty((cfg["tokens"], cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    for lo, hi in ((0, head), (head, cfg["batch"])):
        rows = slice(lo * length, hi * length)
        part = dict(data, config=dict(cfg, batch=hi - lo, tokens=(hi - lo) * length),
                    cache_loc=data["cache_loc"][rows], seq_lens=data["seq_lens"][lo:hi],
                    page_table=data["page_table"][lo:hi])
        _attention(part, qkv[rows], state, out[rows])
    return out


def _attention(data, qkv, state, out=None):
    """Gated, per-head-normed attention output [T, 1024] BF16; writes the new K/V cache rows."""
    cfg = data["config"]
    head = _ATTN_SPLIT.get(cfg["batch"]) if cfg["q_len"] > 1 and not cfg["window"] else None
    if head is not None:  # NEARBY-0315 VS33
        return _attention_split(data, qkv, state, head)
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    dev = qkv.device
    theta = float(cfg["rope_theta"])
    inv_freq = state["inv_freq"].get(theta)
    if inv_freq is None:
        inv_freq = _inv_freq(theta, dev)
    max_tokens = data["page_table"].shape[1] * page
    nsplit = _nsplit(batch, hkv, length, cfg["window"], max_tokens)
    units = batch * (hkv // 2)
    span = min(cfg["window"] + length - 1, max_tokens) if cfg["window"] else max_tokens
    vcl = (length == 8 and cfg["window"] == 2048 and bool(theta) and units <= 2 and hkv == 2 and hq == 16
           and span > _VCL * 64)  # NEARBY-0315 D: batch 2 (v2s) too; attn_verify_vcl indexes requests by blockIdx.z
    if vcl:
        nsplit = _VCL
    small = vcl or (cfg["window"] and 1 < nsplit <= _CLUSTER_MAX
                    and units * nsplit <= (_DEC_CLUSTER_CTAS if length == 1 else _CLUSTER_CTAS))
    vfold = (DEC_VFOLD and length == 8 and cfg["window"] == 2048 and bool(theta) and page == 1 and hq == 16
             and hkv == 2 and batch in _VFOLD_SPLITS and qkv.shape[-1] == 2304)
    if vfold:
        nsplit = _VFOLD_SPLITS[batch]
        small = nsplit == _VFOLD_CLUSTER
    fcl = (length == 1 and not cfg["window"] and nsplit >= _FCL_MIN_SPLIT and nsplit % _FCL == 0
           and units * nsplit <= _FCL * _FCL_MAX_CLUSTERS)
    cluster = nsplit if small else (_FCL if fcl else 1)
    unroll = 4 if not vfold and span // (nsplit * 64) >= _UNROLL_MIN_STAGES else 1
    bal = 0
    if (_DEC_BAL and length == 1 and not cfg["window"] and cluster == 1 and 1 < nsplit
            and nsplit * 16 * 256 <= _ONE_MAX and page == 1 and hq == 16 and hkv == 2 and not theta
            and batch <= 32):
        budget = _SMS * _DEC_ONE_CTAS_PER_SM
        stride = 1 << (-(-budget * 6 // (5 * units))).bit_length()
        if (2 * units <= budget and units * -(-span // 64) >= _BAL_MIN_STAGES * budget
                and stride * 16 * 256 <= _ONE_MAX):
            bal, nsplit = budget, stride
    lean = (length > 1 and not cfg["window"] and page == 1 and cluster == 1 and unroll > 1 and nsplit > 1
            and units * nsplit > _SMS)
    seg = _SMS if (_VER_SEG and lean and _SEG_MIN_UNITS <= units <= 32 and hq == 8 * hkv and length <= 8
                   and units * -(-span // 64) >= _SEG_MIN_STAGES * _SEG_CTAS) else 0
    dseg = (_DEC_SEG and length == 1 and not cfg["window"] and page == 1 and hq == 16 and hkv == 2 and not theta
            and cluster == 1 and _DEC_SEG_MIN_UNITS <= units <= 32
            and units * -(-span // 64) >= _DEC_SEG_MIN_STAGES * _DEC_SEG_CTAS)
    if dseg:
        seg, bal = _SMS, 0
    if seg:
        nsplit = (_DEC_SEG_CTAS if dseg else _SEG_CTAS) + units  # the partial column stride
    if out is None:  # VS33 passes its row slice of one output
        out = torch.empty((tokens, hq * 64), dtype=torch.bfloat16, device=dev)
    slots = batch * hq * length * nsplit // cluster if nsplit > 1 and not small else 1
    if seg:
        slots = 16 * length * nsplit
    part_o = torch.empty((slots, 64), dtype=torch.float32, device=dev)
    part_ml = torch.empty((slots, 2), dtype=torch.float32, device=dev)
    state["attn"].attn_run(
        qkv, data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], inv_freq, part_o, part_ml, out, state["attn_counters"],
        length, hq, hkv, int(math.log2(page)), cfg["window"], nsplit, cluster, unroll,
        1 if theta else 0, cfg["qk_scale_factor"], cfg["sm_scale"], _ONE_MAX, int(vcl), bal,
        seg, _DEC_SEG_CTAS if dseg else _SEG_CTAS, _DEC_SEG_GAP if dseg else _SEG_GAP,
        pow(_DEC_SEG_STRIDE, -1, _DEC_SEG_CTAS) if dseg else 0,
        int(_PF_DEC) | 2 * int(_PF_VER and batch == 1), int(vfold))
    return out


QA_CTAS = 2304 // 8
QA_LL_WORDS = 2304 // 2
QA_PART_WORDS = 16 * _CLUSTER_MAX * 68 // 2  # qkv_attn_t1's split partials after its LL words (mega_t1 merges)
QA_MAX_PER = 128
MEGA_EPOCH = 15


def _qkv_attention_t1(data, state):
    """qkv_gate plus attention at one token in one launch: the split count of the per-head attention
    partials it leaves in state["qa_ll"] for mega_t1 to merge, norm and gate (and the new K/V cache
    rows), or None where that launch does not apply."""
    cfg = data["config"]
    window, page, hq, hkv = cfg["window"], cfg["page_size"], cfg["num_q_heads"], cfg["num_kv_heads"]
    if not window or cfg["batch"] != 1 or hq != 16 or hkv != 2:
        return None
    max_tokens = data["page_table"].shape[1] * page
    nsplit = _nsplit(1, hkv, 1, window, max_tokens)
    per = -(-min(window, max_tokens) // nsplit)
    if not (1 < nsplit <= _CLUSTER_MAX and QA_CTAS % nsplit == 0 and -(-per // 64) * 64 <= QA_MAX_PER):
        return None
    x = data["attn_input"]
    dev = x.device
    theta = float(cfg["rope_theta"])
    inv_freq = state["inv_freq"].get(theta)
    if inv_freq is None:
        inv_freq = _inv_freq(theta, dev)
    state["attn"].qkv_attn_t1(
        x, *state["qkv_l12"], state["qa_ll"], state["mega_ctr"], MEGA_EPOCH, data["cache_loc"], data["seq_lens"],
        data["page_table"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], inv_freq,
        hq, hkv, int(math.log2(page)), window, nsplit, 1 if theta else 0, cfg["qk_scale_factor"], cfg["sm_scale"])
    return nsplit


PDL_EXPERTS = True
SIX_SCALES = True
SIX_W13 = True
SIX_W2 = True


def _route_buffers(m, dev, mid33=False):
    """meta, items, sorted_route, route_pos for the route compaction of m tokens (mid33: mid16's 8-token
    items at T 33..36, at most (8T + 7 x 32) / 8 = T + 28 <= 64 of them)."""
    n_routes = m * TOP_K
    chunk = 8 if 8 < m <= 32 or mid33 else 32
    max_items = 64 if mid33 else LOCAL_EXPERTS + (n_routes + chunk - 1) // chunk
    tab = 4 + 4 * 64 if chunk == 8 else 0
    return (torch.empty((3 + 3 * 32 + 1 + max(2 * max_items, 4 * LOCAL_EXPERTS) + tab,), dtype=torch.int32, device=dev),
            torch.empty((max_items,), dtype=torch.int32, device=dev),
            torch.empty((n_routes,), dtype=torch.int32, device=dev),
            torch.empty((n_routes,), dtype=torch.int32, device=dev))


P8_COUNTERS = 2 * LOCAL_EXPERTS + 2


def _experts(x, topk_weights, topk_ids, local_start, state, routes=None, xperm=None, routes_wait=False,
             route_flag=None, panel=None):
    """Local routed experts' (1 + w) RMSNormed outputs, weighted by route and summed: [T, 4096] BF16.
    x is pre-expert normed, except at one token with PDL_EXPERTS, where it is the pooler's output and
    w13 applies the pre-expert norm itself. routes: buffers moe_route already filled on another
    stream, or None to compact here. xperm: above WIDE_ABOVE_TOKENS tokens, x in the wide items'
    k order (the pre-expert norm writes both). routes_wait: the routes' producer is a programmatic
    predecessor of the hot path's first grid (the side stream joined after the norm launched).
    route_flag: at T=2..8, pool_router8's counters when it produced the ids and weights in this call
    (p8_fused then takes them through its routed flag); None when they come from a completed grid.
    panel: the route panel the pre-expert norm filled for mid_w13_16 (_route_panel), else None."""
    ex = state["experts"]
    m = x.shape[0]
    n_routes = m * TOP_K
    nslots = min(LOCAL_EXPERTS, n_routes)
    mid33 = _mid33(m, state)
    hot = 0 if m <= 32 or mid33 else (2 if m > WIDE_ABOVE_TOKENS else 1)
    dev = x.device
    meta, items, sorted_route, route_pos = _route_buffers(m, dev) if routes is None else routes
    inter = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    banks = 2 if hot or (PDL_EXPERTS and 1 < m <= 8) else 1
    y = torch.empty((n_routes, banks * D_EXPERT), dtype=torch.bfloat16 if hot or 8 < m <= 32 or mid33 else torch.float32, device=dev)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    state["moe"].moe_forward(x.contiguous(), topk_ids.contiguous(), topk_weights.float().contiguous(),
                             ex["w13q"], ex["w13s"], ex["gs13"], ex["w2q"], ex["w2s"], ex["gs2"], ex["post_w"],
                             meta, items, sorted_route, route_pos, x if xperm is None else xperm, inter, y, out,
                             local_start, LOCAL_EXPERTS, nslots, hot, POST_NORM_EPS, int(PDL_EXPERTS),
                             int(routes is not None), state["pre_expert_weight"], RMS_EPS, ex["pos13"], ex["pos2"],
                             state["pdl_scratch"]["p8"][1],
                             state["pdl_scratch"]["pr8"][1] if route_flag is None else route_flag,
                             route_flag is not None, routes_wait,
                             ex["w13s6"], ex["gs13_6"],
                             ex["six13"] and SIX_W13, ex["w2s6"], ex["gs2_6"], ex["six2"] and SIX_W2,
                             ex["w13qh"], ex["w2qh"], x if panel is None else panel)
    return out


@triton.jit
def _pre_expert_kernel(x_ptr, w_ptr, out_ptr, xp_ptr, rp_ptr, panel_ptr, D: tl.constexpr, EPS: tl.constexpr,
                       TRIGGER: tl.constexpr, WIDE: tl.constexpr, PANEL: tl.constexpr, K: tl.constexpr):
    if TRIGGER:
        tl_cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    col = tl.arange(0, D)
    x = tl.load(x_ptr + row * D + col).to(tl.float32)
    w = tl.load(w_ptr + col).to(tl.float32)
    gain = (1.0 + w).to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    y = (x * inv) * gain
    tl.store(out_ptr + row * D + col, y)
    if WIDE:
        perm = (col & ~63) | (((col >> 1) & 7) << 3) | (((col >> 4) & 3) << 1) | (col & 1)
        tl.store(xp_ptr + row * D + perm, y)
    if PANEL:
        for k in tl.static_range(K):
            p = tl.load(rp_ptr + row * K + k)
            if p >= 0:
                tl.store(panel_ptr + p * D + col, y)


PRE_EXPERT_TRIGGER = 1


def _pre_expert_norm(x, state, panel=None):
    """(normed x, x in the wide items' k order above WIDE_ABOVE_TOKENS tokens else None).
    panel: (route_pos, route panel) from _route_panel, whose rows it also writes, or None."""
    out = torch.empty_like(x)
    if x.shape[0] <= TINY_MAX_M:
        state["tiny_ext"].pre_expert(x, state["pre_expert_weight"], out, RMS_EPS, PRE_EXPERT_TRIGGER)
        return out, None
    wide = x.shape[0] > WIDE_ABOVE_TOKENS
    xperm = torch.empty_like(x) if wide else None
    rp, pp = (out, out) if panel is None else panel
    _pre_expert_kernel[(x.shape[0],)](x, state["pre_expert_weight"], out, xperm if wide else out, rp, pp,
                                      D=D_EXPERT, EPS=RMS_EPS, TRIGGER=True, WIDE=wide, PANEL=panel is not None,
                                      K=TOP_K, num_warps=4)
    return out, xperm


MID16_MIN_M, MID16_MAX_M = 9, 32
# mid33 (t-1036; ADMIT t-1020 20261104T084433Z): T 33..36 run mid16 on route_compact's 8-token items instead of
# the hot path (items <= T + 28 <= 64); the pre-expert norm then runs after the join and fills a per-call panel
MID33_MIN_M, MID33_MAX_M = 33, 36


def _mid33(tokens, state):
    """True when this T runs mid33: T 33..36 with both six-bit banks (mid16's route panel path)."""
    ex = state["experts"]
    return MID33_MIN_M <= tokens <= MID33_MAX_M and ex["six13"] and SIX_W13 and ex["six2"] and SIX_W2


def _route_panel(tokens, routes, state):
    """(route_pos, route panel) when mid_w13_16 runs this call on routes compacted before the
    pre-expert norm, else None."""
    ex = state["experts"]
    if routes is not None and _mid33(tokens, state):  # mid33: a per-call panel keeps prepare's buffers as they are
        return routes[3], torch.empty((tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=routes[3].device)
    if routes is None or not (MID16_MIN_M <= tokens <= MID16_MAX_M and ex["six13"] and SIX_W13 and ex["six2"]
                              and SIX_W2):
        return None
    return routes[3], state["route_panel"]


CLUSTER_BOUNDARY_MAX_TOKENS = 32
# SGLang boundary (threads, prefetch) by row count where H200 measured better than SGLang's own choice
# nrgband (t-1036; nr_band_bench on H200, t-1056 074344Z): per-m (threads, prefetch) where H200
# measured faster than SGLang's choice; m=128 is nrg128 (t-1070 071143Z)
BND_LAUNCH = {
    **dict.fromkeys(range(128, 129), (1024, True)),
    **dict.fromkeys(range(133, 192), (512, False)),
}
WIDE_BND_MIN_M = 192


def _boundary(stream, branch, state, scaled):
    w = state["ffn_boundary" if scaled else "attn_boundary"]
    m = branch.shape[0]
    if m >= WIDE_BND_MIN_M:
        # fp16-s1 (t-1053; RULE-2230 1c(1)): from WIDE_BND_MIN_M rows s1, the stream between the two boundaries,
        # crosses in FP16; the FFN boundary returns the FP32 stream.
        out = torch.empty_like(branch)
        if scaled:
            new_stream = torch.empty(stream.shape, dtype=torch.float32, device=stream.device)
            state["sab_ext"].bnd16_ffn(branch, stream, out, new_stream, w["alpha"], w["beta"], w["post"], w["pre"],
                                       POST_NORM_EPS, RMS_EPS)
        else:
            new_stream = torch.empty(stream.shape, dtype=torch.float16, device=stream.device)
            state["sab_ext"].bnd16_attn(branch, stream, out, new_stream, w["alpha"], w["beta"], w["pre"],
                                        POST_NORM_EPS, RMS_EPS)
        return out, new_stream
    out, new_stream, _ = fused_norm_residual(
        branch, stream, POST_NORM_EPS, RMS_EPS, post_norm_is_input_scale=scaled,
        post_weight=w["post"] if scaled else None, pre_weight=w["pre"], alpha=w["alpha"], beta=w["beta"],
        cluster_size=cluster_size_for_num_tokens(m) if m <= CLUSTER_BOUNDARY_MAX_TOKENS else 1,
        launch_config=BND_LAUNCH.get(m))
    return out, new_stream


BND_MIN_TOKENS, BND_MAX_TOKENS = 2, 32


def _attn_boundary(stream, a, state):
    """(ffn input BF16, post-norm rstd FP32 [T]) of the post-attention boundary."""
    w = state["attn_boundary"]
    h = torch.empty_like(a)
    ra = torch.empty((a.shape[0],), dtype=torch.float32, device=a.device)
    state["sab_ext"].bnd_attn(a, stream, h, ra, w["alpha"], w["beta"], w["pre"], POST_NORM_EPS, RMS_EPS)
    return h, ra


def _ffn_boundary(stream, a, ra, f, state):
    """(next attention input BF16, output stream FP32) from the input stream, o's output a, its rstd
    and the unpooler output f (physical 1024-column prefix at T=2-8, logical width 8192)."""
    w1, w2 = state["attn_boundary"], state["ffn_boundary"]
    x = torch.empty_like(a)
    s2 = torch.empty_like(stream)
    state["sab_ext"].bnd_ffn(f, a, stream, ra, x, s2, w1["alpha"], w1["beta"], w2["alpha"], w2["beta"], w2["post"],
                             w2["pre"], POST_NORM_EPS, RMS_EPS)
    return x, s2


ROUTER_MULT, ROUTER_EPS = 0.1767766952966369, 1e-15


def _routing(logits, state):
    weights, ids, _ = fused_muse_spark_routing(
        logits, state["router_bias"], TOP_K, 1.0, router_output_multiplier=ROUTER_MULT,
        router_score_division_eps=ROUTER_EPS)
    return weights, ids


ROUTE_COMPACT_MIN_M, ROUTE_COMPACT_MAX_M = 33, 1024


def _route_compact(logits, local_start, routes, state, mid33=False):
    """(top-k weights FP32 [T, 8], top-k ids int32 [T, 8]) of the router logits; fills routes (mid33: mid16's
    8-token items and paired-entry table)."""
    m = logits.shape[0]
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=logits.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=logits.device)
    state["pr_ext"].route_compact(logits, state["router_bias"], topk_weights, topk_ids, local_start, *routes,
                                  LOCAL_EXPERTS, m > WIDE_ABOVE_TOKENS, mid33, ROUTER_MULT, ROUTER_EPS,
                                  state["pdl_scratch"]["route_compact"][0])
    return topk_weights, topk_ids


PR8_WS_FLOATS = 8 * TINY_MAX_M * N_EXPERTS  # [router K' part][token][expert] partials


def _pool_router8(x, data, state, routes):
    """T=2-8: (pooler output, routing weights, expert ids) from one pool_router8 launch, which also
    fills the local route compaction buffers `routes`."""
    m = x.shape[0]
    pool = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=x.device)
    ws, cnt = state["pdl_scratch"]["pr8"]
    state["tiny_ext"].pool_router8(x, *state["pr8"], pool, ws, cnt, state["pdl_scratch"]["p8"][1],
                                   state["router_bias"], topk_weights, topk_ids, data["local_start"], LOCAL_EXPERTS,
                                   *routes, ROUTER_MULT, ROUTER_EPS)
    return pool, topk_weights, topk_ids


SIDE_ROUTE_MIN_TOKENS = 2


def _mega_weights(weights, state):
    """mega_t1's weights in its argument order, and the pooler's (base4, escape cap). New repacks
    (lossless): the pooler's 12-bit chunks (_mega_pool_l12, k-chunk-major here) with its escape table last, and w2 split
    into 32-row tiles: [e, 64-row tile, half, k group, m16 tile, lane] codes and [e, tile, half,
    k group, lane, 4 scale bytes]."""
    ex = state["experts"]
    e = ex["w2q"].shape[0]
    w2q = ex["w2qh"].view(e, 64, 64, 2, 2, 32, 4).permute(0, 1, 3, 2, 4, 5, 6).contiguous()
    w2s = ex["w2s"].view(e, 64, 64, 32, 2, 4).permute(0, 1, 4, 2, 3, 5).contiguous()
    a, f = state["attn_boundary"], state["ffn_boundary"]
    pool, pool_esc, base4, cap = _mega_pool_l12(weights["pooler"])
    pool = pool.view(256, 8, 24576).permute(1, 0, 2).contiguous().view(-1)
    return [state["fragments"]["o"], weights["router"].float().contiguous(), state["router_bias"],
            pool, ex["w13qh"], ex["w13s"], ex["gs13"], w2q, w2s,
            ex["gs2"], state["fragments"]["unpooler"], a["alpha"].float().contiguous(),
            a["beta"].float().contiguous(), a["pre"].contiguous(), state["pre_expert_weight"], ex["post_w"],
            f["alpha"].float().contiguous(), f["beta"].float().contiguous(), f["post"].contiguous(),
            f["pre"].contiguous(), pool_esc], (base4, cap)


def _mega_t1(data, attn, fe_ns, state):
    """One token: o projection through the ffn boundary in the persistent mega_t1 launch. attn: the
    attention output [1, 1024] BF16 (fe_ns 0), or state["qa_ll"] holding fe_ns split partials per head."""
    dev = attn.device
    next_attn_input = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=dev)
    stream = torch.empty((1, HIDDEN), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((1, TOP_K), dtype=torch.int32, device=dev)
    ws = torch.empty((MEGA_WS_FLOATS,), dtype=torch.float32, device=dev)
    w = state["mega_w"]
    base4, cap = state["mega_pool"]
    state["mega_ext"].mega_t1(attn, data["stream"], data["local_start"], w, next_attn_input, stream, topk_ids, ws,
                              state["mega_ctr"], state["mega_grid"], int(w[11].numel() == HIDDEN),
                              int(w[16].numel() == HIDDEN), MEGA_INFLIGHT, MEGA_HOLD_INFLIGHT,
                              MEGA_POOL_INFLIGHT, base4, cap, int(MEGA_POS and state["experts"]["pos13"]
                                                                   and state["experts"]["pos2"]),
                              data["v_scale"], fe_ns)
    return next_attn_input, stream, topk_ids


PRE_NORM_BEFORE_JOIN = True


class RewriteTrack(NamedTuple):
    """One REWRITE-2035 drop-in for the token counts in `tokens`; every other T keeps the incumbent path.

    prepare(weights, state) runs once at the end of prepare(), after the incumbent state is complete, and
    returns the track's state, or None to decline (the decline is printed and the incumbent path runs for
    those T). accepts(config), when given, chooses per call from config alone, never from input values, so
    the choice is fixed when the graph is captured. Give exactly one of:
      run(data, state, track_state) -> (next_attn_input, stream, topk_ids), replacing the whole layer;
      experts(track_state, *args, **kwargs), replacing the _experts call (same arguments) at T >= 2.
    """
    name: str
    tokens: frozenset
    prepare: Callable
    run: Optional[Callable] = None
    experts: Optional[Callable] = None
    accepts: Optional[Callable] = None


REWRITE_TRACKS = ()  # c55: none registered, so every T runs c54's path


def _rewrite_index(tracks):
    """T -> track. Rejects a track with neither or both hooks, an experts hook at T=1 (mega_t1 runs the
    experts inside its own launch) and two tracks claiming one T."""
    by_t = {}
    for tr in tracks:
        if (tr.run is None) == (tr.experts is None):
            raise ValueError(f"rewrite track {tr.name}: give exactly one of run, experts")
        if tr.experts is not None and 1 in tr.tokens:
            raise ValueError(f"rewrite track {tr.name}: T=1 runs its experts inside mega_t1; use run")
        for t in tr.tokens:
            if t in by_t:
                raise ValueError(f"rewrite tracks {by_t[t].name} and {tr.name} both claim T={t}")
            by_t[t] = tr
    return by_t


_REWRITE_BY_T = _rewrite_index(REWRITE_TRACKS)


def _rewrite_prepare(weights, state):
    """{track name: track state} of the tracks that accepted at prepare."""
    ready = {}
    for tr in REWRITE_TRACKS:
        track_state = tr.prepare(weights, state)
        if track_state is None:
            print(f"rewrite track {tr.name} declined at prepare: the incumbent path runs at T {sorted(tr.tokens)}")
        else:
            ready[tr.name] = track_state
    return ready


def _rewrite_for(cfg, state):
    """(track, track state) for this call's config, or None for the incumbent path."""
    tr = _REWRITE_BY_T.get(cfg["tokens"])
    if tr is None or tr.name not in state["rewrite"] or (tr.accepts is not None and not tr.accepts(cfg)):
        return None
    return tr, state["rewrite"][tr.name]


def kernel_fn(data, state):
    cfg = data["config"]
    tokens = cfg["tokens"]
    rewrite = _rewrite_for(cfg, state)
    if rewrite is not None and rewrite[0].run is not None:
        return rewrite[0].run(data, state, rewrite[1])
    if tokens == 1 and state["mega_grid"]:
        nsplit = _qkv_attention_t1(data, state)
        if nsplit is not None:
            return _mega_t1(data, state["qa_ll"], nsplit, state)
        return _mega_t1(data, _attention(data, _gemm(data["attn_input"], state, "qkv_gate"), state), 0, state)
    qkv = _gemm(data["attn_input"], state, "qkv_gate")
    attn = _attention(data, qkv, state)
    if OST_MIN_M <= tokens <= (OST_MAX_M if cfg["window"] else OST_FULL_MAX_M) and state["ost"] is not None:
        attn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=attn.device)
        state["sab_ext"].ost12(attn, *state["ost"], attn_output)
    else:
        if (ORF and tokens == TINY_MAX_M and state["orf_grid"] >= ORF_MIN_GRID
                and _orf_vcl(cfg, data["page_table"].shape[1] * cfg["page_size"])):  # t1026 orf
            attn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=attn.device)
            state["tiny_ext"].orf(attn, state["tiny"][("o", HIDDEN, TINY_MAX_M)][1], attn_output, state["orf_grid"])
        else:
            attn_output = _gemm(attn, state, "o")  # all-reduce: identity

    dense_boundaries = BND_MIN_TOKENS <= tokens <= BND_MAX_TOKENS
    if dense_boundaries:
        ffn_input, attn_rstd = _attn_boundary(data["stream"], attn_output, state)
    else:
        ffn_input, stream = _boundary(data["stream"], attn_output, state, False)
    mid33 = _mid33(tokens, state)
    routes = _route_buffers(tokens, ffn_input.device, mid33) if tokens >= SIDE_ROUTE_MIN_TOKENS else None
    xperm, normed = None, False
    if 1 < tokens <= TINY_MAX_M:
        expert_input, topk_weights, topk_ids = _pool_router8(ffn_input, data, state, routes)
    elif POOL_ROUTER_MIN_M <= tokens <= POOL_ROUTER_MAX_M:
        expert_input, topk_weights, topk_ids = _pool_router(ffn_input, data["local_start"], routes, state)
    else:
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _gemm(ffn_input, state, "pooler")
        with torch.cuda.stream(side_stream):
            logits = _router(ffn_input, state)
            if routes is not None and ROUTE_COMPACT_MIN_M <= tokens <= ROUTE_COMPACT_MAX_M:
                topk_weights, topk_ids = _route_compact(logits, data["local_start"], routes, state, mid33)
            else:
                topk_weights, topk_ids = _routing(logits, state)
                if routes is not None:
                    state["moe"].moe_route(topk_ids.contiguous(), data["local_start"], LOCAL_EXPERTS, *routes,
                                           tokens > WIDE_ABOVE_TOKENS)
        if PRE_NORM_BEFORE_JOIN and tokens > CLUSTER_BOUNDARY_MAX_TOKENS and not mid33:
            expert_input, xperm = _pre_expert_norm(expert_input, state)
            normed = True
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
    panel = None
    if not normed and not (PDL_EXPERTS and tokens == 1):  # at one token w13 applies the pre-expert norm itself
        panel = _route_panel(tokens, routes, state)
        expert_input, xperm = _pre_expert_norm(expert_input, state, panel)
    experts = _experts if rewrite is None else functools.partial(rewrite[0].experts, rewrite[1])
    expert_output = experts(expert_input, topk_weights, topk_ids, data["local_start"], state, routes, xperm,
                             routes_wait=normed,  # all-reduce: identity
                             route_flag=state["pdl_scratch"]["pr8"][1] if 1 < tokens <= TINY_MAX_M else None,
                             panel=None if panel is None else panel[1])
    if 1 < tokens <= SLICED_UNPOOL_MAX_TOKENS:
        ffn_output = _gemm(expert_output, state, "unpooler", UNPOOL_SLICE)
    elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
        ffn_output = _gemm(expert_output, state, "unpooler", UNPOOL_SLICE, pad_to=HIDDEN)
    else:
        ffn_output = _gemm(expert_output, state, "unpooler")
    if dense_boundaries:
        next_attn_input, stream = _ffn_boundary(data["stream"], attn_output, attn_rstd, ffn_output, state)
    else:
        next_attn_input, stream = _boundary(stream, ffn_output, state, True)
    return next_attn_input, stream, topk_ids

# REDRAW-1915 c75 rd2 (t-0632, byte twin approved by Shishir; TWIN-RULE): code identical to c75 blob 3c3b3bf386248d8c2ad626268a7a5389f33d93d4; this comment line is the only change.
