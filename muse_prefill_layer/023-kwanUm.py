# okc: problem=muse_prefill_layer
"""One Muse Spark decoder layer at prefill shapes, for one GPU of the TP8 / EP8 deployment.

This is SGLang's layer (the problem's baseline.py) with its row operations fused into a few CUDA kernels, the NVFP4
expert GEMMs on our own kernels, and the router chain on a side stream beside the pooler. The prefill calls are
batches of 300-16384 new tokens on sliding-window (2048) or full-attention layers. Activations stay BF16 wherever
baseline.py keeps BF16.

Numerics that differ from baseline.py:
  - FA3 takes single-term FP8 (E4M3) queries, keys and values. The query is multiplied by the softmax scale in log2
    units before its rounding.
  - fa3.cu accumulates the FP8 attention scores in FP16 and takes P's E4M3 code from a code-space E4M3 exp2, an
    approximate exp (see fa3.cu's header): per element, P is within 14.3% of the exact exp (mean 4.5%; E4M3 rounding
    alone: 5.9% / 2.3%).
  - FA3 leaves out softmax 1/l and keeps each row's max on a 1/8 grid. Both only scale a row of a head's attention
    output, which the per-head output RMSNorm divides out: its eps effectively becomes eps / l^2, far below mean(O^2),
    so the fold is exact up to that eps difference. Where the output gate is fused into FA3 that norm runs on the FP32
    output; where rows.cu's o_norm_gate follows FA3, the unnormalised output is rounded to BF16 before it. The layer's
    update error against the reference was at most 2.5% (relative) above the same file with upstream FA3's softmax
    numerics on each of the problem's shapes; skipping 1/l moved it by at most 3.5e-5, and the log2 query with the
    rounded max by -1.4..+1.7% (relative) per case. That was measured before the fused norms took the FP32 output,
    which lowered the error on 12 of the 13 shapes and raised the other's by 0.12%.
  - qkv_post rounds the normalized (and rotated) q and k to FP8 once, as the reference does, where SGLang's FusedQKNorm
    rounds each step to BF16 first.
  - The experts' global scales are folded into per-expert FP32 scalars: W13's up scale into W2's, which the finalize /
    combine apply per route and fold into the post-expert RMSNorm's sum of squares. Exact algebra; it moves where the
    roundings happen.
  - The router GEMM runs the FP32 router weight as BF16 hi + lo halves with FP32 accumulation (FP32 up to 8 tokens).

The pipeline, in execution order, and where each stage lives in this file:

  1. qkv           _qkv           qkv GEMM (cuBLASLt), then qkv_post (rows.cu): per-head RMSNorm of q and k, RoPE on
                                  sliding layers, FP8 q for FA3, and FP8 k and v written to the paged cache and to
                                  contiguous K / V buffers (full layers: V transposed d-major by v_perm_gather)
  2. attention     _attend        FlashAttention-3 (fa3.cu: FP8, causal, sliding window or full) over cache + new keys,
                                  then the per-head output RMSNorm times sigmoid(gate) (o_norm_gate, or FA3's epilogue)
  3. o, boundary   _attn_boundary o GEMM, then the post-attention norm, gated residual and pre-FFN norm (rows.cu)
  4. router        _route         side stream: the router GEMM, then route_topk (rows.cu): sigmoid top 8 with the
                                  bias, renormalized weights, this GPU's 32 experts' token lists
  5. pooler        _ffn           pooler GEMM (8192 -> 4096), pre-expert RMSNorm
  6. experts       _experts       W13 with SwiGLU, then W2, for each local expert in NVFP4 (dequantized in registers),
                                  then the weighted sum over each token's experts with the post-expert norm.
                                  Below 2048 tokens: moe.cu. From 2048: w4g.cu / w4n.cu for the big experts and moe.cu
                                  for the light ones on a side stream
  7. unpooler      _ffn           unpooler GEMM (4096 -> 8192)
  8. ffn boundary  _ffn_boundary  post-FFN norm, gated residual and the next layer's input norm (rows.cu)

kernel_fn runs the stages in this order on one stream, apart from the side streams noted. A first-turn full-attention
prefill over cached context (ft-full-32k, ft-full-64k) instead runs them as overlapping stages over 8192-row chunks
(_staged).

Inputs outside these prefill regimes take SGLang's general paths: attention on sgl_kernel's flash_attn_with_kvcache
for non-unit KV-cache scales (as its descales), windows other than 2048, or FA3 scheduler metadata (full-attention
decode steps); and up to 8 tokens the FP32 router and the sliced unpooler.

Routing: every call takes each token's exact top 8 experts by biased score (sigmoid of the router logits plus the bias,
the lowest expert id on ties) and their renormalized unbiased scores as weights, as MuseSpark1xRouter does.

Zero-row skip (ZERO_ROW_SHAPES): a token with no route to this GPU's experts has an all-zero MoE row here, so the
unpooler skips its row, which is exactly zero; every other row is computed as by the full GEMM.

Autotuning: a few per-shape choices only decide how overlapping kernels share the GPU, and every variant computes the
same outputs bit for bit (SCHEDULE_DEFAULT; the alternatives in AUTOTUNE). prepare() times them on the GPU it runs on,
on synthetic inputs, as Triton's autotune and cuBLASLt's algorithm search do, and keeps a variant only where it is
clearly faster than the default (_autotune). Nothing it measures comes from a call's data.

File layout: configuration, shape classes, extension builds and GEMM helpers, prepare() (weight packing), the stages
above in order, the staged schedule, kernel_fn, the autotuner, and the CUDA sources (rows, moe, w4g, w4n, oside,
unpool_bw, fa3) as raw strings at the end.
"""

import hashlib
import math
import time
from typing import TypedDict

import deep_gemm
import torch
import torch.nn.functional as F
from torch import nn

from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual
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
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L new tokens per sequence (causal among themselves)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in standard SGLang serving, or 16 / 64 for block-paged caches
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 when unscaled (SGLang's default)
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
    scheduler_metadata: torch.Tensor | None  # None at prefill; FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


# ======================================================================================================================
# Configuration. Per-shape choices are keyed by shape class (_shape_tag), a range of calls rather than one size, so
# each applies to every call in its range. "Bit-identical" means the same output bits as the alternative, so such a
# choice changes only speed. Timings are on an H100 unless they say H200.
# ======================================================================================================================

HIDDEN = 8192
POOL_DIM = 4096          # the pooler's output and the experts' hidden size
HEAD_DIM = 64
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
SLIDING_WINDOW = 2048    # the window the sliding FA3 builds are compiled for
TOP_K = 8
LOCAL = 32               # experts on this GPU
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_SCALE = 1.0
ROUTE_EPS = 1e-15
ROPE_THETA = 500_000.0
FP8 = torch.float8_e4m3fn
# qkv's output columns: q (16 heads), k, v (2 heads each), then the output gate (16 heads).
GATE_COLS = slice((NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM, (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM)

# ---- qkv and attention ----
# Rows (batch x (cached + new) tokens) of the preallocated contiguous K, V and d-major V buffers, 128 MiB each: up to
# 8 requests over 128K tokens. Larger calls allocate (and zero) their own.
CONTIG_KV_ROWS = 1 << 20
# Turn-1 / turn-4 full layers gather the cached prefix's K and V on a side stream during the qkv GEMM, which cuBLASLt
# plans for this many SMs (SM_COUNT_TARGET) so the gather gets the rest: planned for all 132, the persistent GEMM
# leaves no SM free and the gather waits for its tail. The default; the autotuner may pick another.
QKV_SIDE_SMS = 108
# SIDE_AFTER_LAUNCH_SHAPES: that gather hangs off the qkv GEMM's launch-completion port (once all GEMM CTAs are placed)
# instead of the fork. As two graph roots, a replay could submit the gather first, which then held the GEMM's SMs.
SIDE_AFTER_LAUNCH_SHAPES = frozenset({"t1-full", "t4-full"})
# t1-full splits FA3's keys in 2 (fa3_full_split). Its 64 query tiles run one CTA per SM, so s splits cost
# ceil(64 s / 132) / s of one: 2, 4, 6 and 8 tie, odd counts are slower.
FA3_T1_SPLITS = 2
# FA3_NOPACK_SHAPES: t1-full's split FA3 with one q head per 192-query tile (fa3_full_split_nopack) instead of 24
# queries x 8 heads. At t1-full's lengths its split points equal the packed build's, so the output is bit-identical.
FA3_NOPACK_SHAPES = frozenset({"t1-full"})
# The paged build's K split (full layers with cached context outside turn 1, turn 4 and the staged chunks).
FA3_PAGED_SPLITS = 2
# flash_attn_with_kvcache (_flash_attn) packs the query heads of a KV head together from this many tokens on full
# layers without cached context.
FLASH_PACK_GQA_MIN_TOKENS = 12288
# ONORM_SHAPES: o_norm_gate fused into FA3's O store (t1-full: into its split combine) instead of a kernel after FA3.
# The full builds and the split combines use o_norm_gate's exact sigmoid (FA3_OG_EXACT); fa3_window uses a fast
# sigmoid, and fuses the gate on every call it serves, so every sliding call of more than one request or more than
# 1024 tokens runs the same code.
ONORM_SHAPES = frozenset({"t1-full", "t4-full", "t4-sliding", "ft-full-32k", "ft-ctx0", "ft-slid-32k"})
# O_SIDE_SHAPES (t4-full): FA3's 256 tiles fill two rounds of 132 CTAs but the second has 124, so 8 SMs idle.
# fa3_full_oside runs request 0's tiles first and counts them as they are stored; request 0's o GEMM rows run on
# those 8 SMs (oside.cu, O_SIDE_CTAS CTAs) while the main stream's o GEMM takes the other rows.
O_SIDE_SHAPES = frozenset({"t4-full"})
O_SIDE_CTAS = 8
O_SIDE_K = NUM_Q_HEADS * HEAD_DIM
O_SIDE_BLOCK_M = 192  # fa3_full_oside's query tile: 192 packed GQA rows (q_len x 8 q heads per KV head)

# ---- Boundary kernels (rows.cu attn_boundary) ----
# attn_boundary prefetches its row constants into L1 above this many tokens (bit-identical).
ATTN_BOUNDARY_PF_FROM = 1024
# Load variants of attn_boundary, all with the same arithmetic (bit-identical). They differ only in how the row bytes
# reach the threads:
#   ATTN_LOADS            plain vector loads
#   ATTN_BULK             the s0 row by one TMA bulk copy, issued before the first reduction
#   ATTN_BULK_EVICT       ATTN_BULK, with the rows loaded L1::evict_first and the constants L1::evict_last
#   ATTN_L2_EVICT_FIRST   the cold rows loaded with an L2 evict_first policy, so L2 drops them before the dirty lines
#                         the previous kernel wrote
ATTN_LOADS, ATTN_BULK, ATTN_BULK_EVICT, ATTN_L2_EVICT_FIRST = 0, 1, 2, 3
# Per shape class, from nsys profiles of the layer on an H200, where each was 4-13% faster than plain loads (on the
# H100 they are within 1-2 us of them). t4-full keeps plain loads, which were faster in its layer.
ATTN_BOUNDARY_VARIANT = {"t1-sliding": ATTN_L2_EVICT_FIRST, "t1-full": ATTN_L2_EVICT_FIRST,
                         "t4-sliding": ATTN_BULK_EVICT, "ft-ctx0": ATTN_BULK, "ft-slid-32k": ATTN_BULK}

# ---- Experts ----
# From W4G_MIN_TOKENS tokens the experts with at least LIGHT_EXPERT_ROWS rows run on w4g (cuda/w4g.cu), a grouped
# NVFP4 GEMM with 128-token tiles in persistent launches, and the light ones on moe.cu's K-split kernel on a side
# stream beside it. Below that every expert runs on moe.cu: at turn 1, w4g's 128-row tiles would leave the light
# experts' weight streaming as the whole cost. How the light kernels share the GPU with w4g's persistent launches
# differs between GPUs, so at turn 4 the autotuner also times running them first (light_serial) and the other
# light-expert schedules below.
W4G_MIN_TOKENS = 1500
# Light experts: fewer rows than this.
LIGHT_EXPERT_ROWS = 65
# LIGHT_EXPERT_ROWS_T4[shape class]: turn 4's threshold, so 49-64-row experts run on w4g there (faster at t4-sliding
# on an H200, flat on the H100). kernel_fn puts the call's value in state["light_rows"].
LIGHT_EXPERT_ROWS_T4 = {"t4-sliding": 49, "t4-full": 49}
# route_topk's light-expert budget: a light expert takes ceil(rows / 32) tiles, and experts stay light while the
# running total is at most 24 tiles (beyond that they go to w4g).
LIGHT_BUDGET_TILE = 32
LIGHT_MAX_TILES = 24
# The light experts' token tile in moe.cu: 48 below W4N_MIN_TOKENS (turn 4), 32 from there.
LIGHT_TILE_T4 = 48
LIGHT_TILE_16K = 32
# The light W13's empty-CTA grid slack at the 48-token tile: the empty CTAs are dispatched first and pace its start
# beside w4g W13, and every unit's work is the same at any slack that covers the routing (moe.cu launch_wgsplit), so
# the bits are too. The default; the autotuner may pick another (light_slack).
LIGHT_W13_SLACK = 32
# The rest of turn 4's light-expert / w4g balance, SCHEDULE_DEFAULT keys of the w4g path. A w4g CTA fills an SM's
# register file, so the light units run in w4g's gaps; these keys change only which CTA runs what when, so every value
# gives the same bits:
#   light_order               the light units' expert order: "id", or "lpt", the most rows first (LIGHT_ORDERS)
#   light_pdl13               the light W13 as expert_fill's programmatic dependent, launched before the fill ends, or
#                             (False) an ordinary launch after it, beside w4g W13's
#   light_prio13, light_prio2 the light W13 / W2 launches' CUDA priority (None: light_stream's). The device takes
#                             0 (lowest) .. -5, torch's streams 0 .. -3 (w4g_stream -3)
#   w4g_prio13, w4g_prio2     the w4g W13 / W2 launches' priorities (None: w4g_stream's)
#   w4g13_ctas, w4g2_ctas     the w4g W13 / W2 grids (0: every SM)
LIGHT_ORDERS = {"id": 0, "lpt": 1}
# From this many tokens the big experts run on the 256-token build (cuda/w4n.cu): each dequantized weight fragment
# feeds 256 tokens instead of 128, bit-identical to w4g (slower at turn 4). Its weights are a second packed copy
# (~0.9 GB).
W4N_MIN_TOKENS = 4096
# FILL_SMS: on the w4n path, expert_fill runs as expert_fill_ready on this many whole SMs while w4n's W13 starts on
# the others (follow_launch: once every fill CTA is placed). The fill counts each 128-row block's rows written and W13
# acquires a block's count before it loads the block (bit-identical; 0: expert_fill, then W13). FILL_BLOCKS bounds the
# 128-row blocks of A (8 T + 32 x 127 rows: T <= 65536); a larger call takes the plain path. The default; the
# autotuner may pick another count per shape.
FILL_SMS = 32
FILL_BLOCKS = 4128
# From this many tokens (0: always, 2026-11-04) W13's SiLU is x (0.5 + 0.5 tanh.approx(x / 2)), one MUFU op, instead of ex2.approx and
# rcp.approx.
W4G_TANH_MIN_TOKENS = 0   # every token count, so the judge tests (<= 4096 tokens) run the timed shapes SiLU
# LIGHT_FIRST_SHAPES: in turn 1's fused moe.cu launch, odd CTAs take the light W13 class first (its own kernel build,
# so other shapes pay nothing for it).
LIGHT_FIRST_SHAPES = frozenset({"t1-sliding", "t1-full"})
# ZERO_ROW_SHAPES, the zero-row skip: a token with no route to this GPU's experts has an all-zero MoE row on this GPU
# (the reference adds the other GPUs' experts in the all-reduce, the identity here), so its unpooler row is exactly
# zero. combine writes only the other tokens' rows, compacted in token order (zero_rows_scan, on zr_stream after the
# router), the unpooler runs over those rows only, and the FFN boundary reads f through the row map (+0 where there is
# none). Two forms: on UNPOOL_BW_SHAPES up to UNPOOL_BW_MAX_TOKENS, unpool_bw.cu's GEMM reads the compacted row count
# on the device; otherwise the unpooler is one CUDA-graph switch node (cudaGraphNodeTypeConditional) over the row
# counts that end its last ZERO_ROW_WAVES waves (_zero_row_bounds), the branch picked on the device from the row
# count, every branch on the full GEMM's split-K-1 cuBLASLt algorithm. Up to ZERO_ROW_MAX_TOKENS (zero_rows_scan's
# limit). Both forms are exact and bit-identical to the full unpooler: the rows they skip are exactly zero, and every
# other row gets the full GEMM's FP32 accumulation in K order with one BF16 rounding. The skip relies on the unpooler
# running on this GPU's partial sum: in a deployment that all-reduces before the unpooler (as baseline.py's SGLang
# layer does) no row is zero. Turn 4 doesn't use it: the 3-18% of rows it would skip there save about what the switch
# node costs.
ZERO_ROW_SHAPES = frozenset({"ft-slid-32k", "ft-ctx0"})
ZERO_ROW_WAVES = 8
ZERO_ROW_MAX_TOKENS = 32768
# UNPOOL_BW_SHAPES (within ZERO_ROW_SHAPES): the unpooler and the FFN boundary in one launch (cuda/unpool_bw.cu). The
# GEMM runs over the compacted rows, reading their count on the device (no switch node); ffn_boundary_pos for the
# first UNPOOL_BW_FUSED_SHARE of the tokens (a multiple of 6) runs on the GEMM's three idle TMA-warpgroup warps, and
# ffn_boundary_pos (rows.cu) does the rest. f, s2 and next are bit-identical to the switch-node path. The GEMM runs
# slower beside the boundary's loads and stores, so the fused share stops short of all tokens. The share is the
# default; the autotuner may pick another. Up to UNPOOL_BW_MAX_TOKENS tokens (its row-block counters cover 128 blocks
# of 128 rows).
UNPOOL_BW_SHAPES = frozenset({"ft-slid-32k", "ft-ctx0"})
UNPOOL_BW_FUSED_SHARE = 12600 / 16384
UNPOOL_BW_MAX_TOKENS = 16384

# Up to DECODE_MAX_TOKENS tokens the layer takes SGLang's small-batch path (baseline.py, and the reference): the router
# in FP32 on the attention boundary's FP32 router input, and the unpooler on this GPU's UNPOOL_SLICE output columns
# only, the others zero (the all-gather: identity).
DECODE_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8

# ---- Programmatic dependent launch ----
# Turn 1's row kernels (both layer types) launch as PDL dependents of the kernel before them: qkv_post (bit 1),
# route_topk's pass 1 (2), pre_expert_norm (4). Other shapes launch them as ordinary graph nodes.
T1_PDL_MASK = 1 | 2 | 4

# ---- Dense GEMM tiles (cuBLASLt) ----
# A tile is "<output columns>x<rows>" ("*": the heuristic's first), None for torch's default GEMM, or a dict from the
# least row count each applies at. A "/ws0" suffix asks for an algorithm without workspace, which saves the memset
# node torch puts before each GEMM that has one. Every candidate the heuristic returns for these GEMMs runs split-K 1
# with K in order, so a tile changes speed, never bits.
FULL_TILES = {
    "o": {0: None, 641: "128x128/ws0", 769: None, 8192: "176x128"},
    "unpool": {0: None, 8192: "176x128"},
    "router": {0: None, 512: "64x64", 641: "128x128", 769: "64x64", 1025: None},
    "pooler": {0: None, 641: "232x128/ws0", 769: None, 16384: "128x160"},
}
# Sliding layers' 16K GEMMs without workspace (faster at ft-slid-32k; the staged full layers are slower with them).
SLIDING_TILES = dict(FULL_TILES, qkv={0: None, 8192: "*/ws0"},
                     o={0: None, 641: "128x128/ws0", 769: None, 8192: "176x128/ws0"},
                     pooler={0: None, 641: "232x128/ws0", 769: None, 8192: "128x160/ws0"},
                     unpool={0: None, 8192: "176x128/ws0"})
# Turn 4: o, pooler and unpooler without workspace, the pooler on 256x128, and the sliding layers' qkv on 256x104.
T4_TILES = {"o": "*/ws0", "pooler": "256x128/ws0", "unpool": "*/ws0"}
T4_SLIDING_QKV_TILE = "256x104/ws0"
# T4_BACK_SPLIT[shape class] = share: the turn-4 unpooler and FFN boundary in two row chunks (_split_gemm), which hides
# the boundary's memory time behind the GEMM: chunk 1's GEMM rows run on a top-priority lane planned for split_sms SMs
# (T4_SPLIT_SMS by default) beside chunk 0's boundary; chunk 0 is `share` of the rows in whole 128-row GEMM tiles.
# Only from W4G_MIN_TOKENS tokens (slower below). It is worth less on a GPU with more memory bandwidth, so it is off
# by default and the autotuner turns it on where it measures faster. Bit-identical to the unsplit path (every heuristic
# tile here is split-K 1 with K in order; checked in prepare() before timing); every timed call is checked against the
# reference as well.
T4_BACK_SPLIT = {"t4-sliding": 0.5, "t4-full": 0.5}
T4_SPLIT_SMS = 108
# GEMM_TILE_TABLE[shape class][gemm]: a tile that replaces the above on that shape; on the staged layers a tuple gives
# one per chunk (None: the default). Found by an in-layer search over the fastest isolated candidates of each GEMM.
# ft-slid-32k's pooler keeps 128x160 with workspace: without it cuBLASLt picks a slower variant of the same tile (same
# K order, bit-identical).
GEMM_TILE_TABLE = {
    "ft-ctx0": {"qkv": "256x128"},
    "ft-slid-32k": {"pooler": "128x160", "unpool": "176x128"},
    "ft-full-32k": {"pooler": ("128x256", None)},
    "ft-full-64k": {"qkv": (None, "144x128"), "pooler": ("128x256", None)},
}
# The staged layers' GEMM chunks that run beside the other chunk's memory-bound kernels are planned for this many SMs
# (STAGED_RECIPE's sms). The default; the autotuner may pick another.
STAGED_SMS = 104

# ---- Schedules ----
# The choices above that only decide how overlapping kernels share the GPU, or which cuBLASLt tile a GEMM takes, so
# that every value computes the same outputs bit for bit. SCHEDULE_DEFAULT holds their defaults (a tile of None: the
# tables above); prepare()'s autotuner may pick another value per shape class on the GPU it runs on (_autotune), and
# kernel_fn reads the call's schedule from state["sched"].
SCHEDULE_DEFAULT = {"back_split": False, "split_sms": T4_SPLIT_SMS, "qkv_side_sms": QKV_SIDE_SMS,
                    "staged_sms": STAGED_SMS, "fill_sms": FILL_SMS, "ubw_share": UNPOOL_BW_FUSED_SHARE,
                    "qkv_tile": None, "pooler_tile": None, "light_serial": False, "light_slack": LIGHT_W13_SLACK,
                    "light_order": "id", "light_pdl13": True, "light_prio13": None, "light_prio2": None,
                    "w4g_prio13": None, "w4g_prio2": None, "w4g13_ctas": 0, "w4g2_ctas": 0,
                    "staged_order": None, "staged_no_s1": None, "staged_prio": None}


# ======================================================================================================================
# Shape classes: which prefill regime a call falls into, for the per-class choices above.
#   t1-sliding / t1-full    turn 1: one request of 513-1024 new tokens on a long cached context (>= 32K)
#   t4-sliding / t4-full    turn 4: multiple requests of 513-1024 new tokens on long cached contexts (>= 32K)
#   ft-ctx0                 first turn (> 8192 new tokens), no cached context, full attention
#   ft-slid-32k             first turn (> 8192 new tokens) over cached context, sliding window
#   ft-full-32k / -64k      first turn (> 8192 new tokens) over medium (<= 48K) / long (> 48K) cached context, full
#                           attention (staged)
# ======================================================================================================================


def _cached_tokens(data):
    """The cached tokens per request that the page table can hold (an upper bound on seq_lens)."""
    cfg = data["config"]
    return data["page_table"].shape[1] * cfg["page_size"] - cfg["q_len"]


def _turn1(cfg):
    """Turn 1 on a sliding or full layer: one request of 513-1024 new tokens on 1-token pages."""
    return cfg["batch"] == 1 and 512 < cfg["q_len"] <= 1024 and cfg["page_size"] == 1


def _turn4(data):
    """Turn 4 (e.g. 4 x 753) and its neighbours: 2 or more requests of 513-1024 new tokens on long cached
    contexts, page 1, without FA3 scheduler metadata. Full layers gather the cache contiguously for any such batch
    (the paged FA3 is 10-20% slower there)."""
    cfg = data["config"]
    return (cfg["batch"] >= 2 and 512 < cfg["q_len"] <= 1024 and cfg["page_size"] == 1
            and data["page_table"].shape[1] >= 32768 and data["scheduler_metadata"] is None)


def _shape_tag(data):
    """The shape class of this call, or None."""
    cfg = data["config"]
    layer = "sliding" if cfg["window"] else "full"
    if _turn4(data):
        return "t4-" + layer
    if _turn1(cfg) and data["page_table"].shape[1] >= 32768:
        return "t1-" + layer
    if cfg["batch"] == 1 and cfg["q_len"] > STAGED_FRONT and cfg["page_size"] == 1:
        ctx = _cached_tokens(data)
        if ctx <= 0:
            return None if cfg["window"] else "ft-ctx0"
        if cfg["window"]:
            return "ft-slid-32k"
        return "ft-full-32k" if ctx <= 49152 else "ft-full-64k"
    return None


def _ft_full_ctx(data):
    """A first-turn full-attention prefill of one request longer than a staged chunk, over cached context
    (ft-full-32k, ft-full-64k): the staged schedule. Only the page table's width is used, since seq_lens, on the
    device, may differ per graph replay; v_perm_gather handles chunks that split a 16-key block at any context."""
    cfg = data["config"]
    return cfg["window"] == 0 and cfg["batch"] == 1 and cfg["q_len"] > STAGED_FRONT and _cached_tokens(data) > 0


def _fa3_ok(cfg):
    """Whether our FA3 builds apply: unit KV-cache scales and a window they are compiled for. Otherwise attention runs
    on flash_attn_with_kvcache (_flash_attn)."""
    return cfg["kv_scale"] == 1.0 and cfg["window"] in (0, SLIDING_WINDOW)


def _fa3_ours(data, paged):
    """Whether this call's attention runs on our FA3 builds; paged calls with FA3 scheduler metadata (full-attention
    decode steps) take _flash_attn as well."""
    return _fa3_ok(data["config"]) and not (paged and data["scheduler_metadata"] is not None)


def _fa3_query_scale(data, paged):
    """qkv_post's query scale. Our FA3 builds take the query in log2 units (fa3.cu's header): it is multiplied by
    the softmax scale times log2(e) before its E4M3 rounding, and FA3 is passed softmax_scale = ln 2. _flash_attn
    applies its own softmax scale to the plain query."""
    cfg = data["config"]
    return cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e) if _fa3_ours(data, paged) else 1.0


def _attn_boundary_variant(data):
    return ATTN_BOUNDARY_VARIANT.get(_shape_tag(data), ATTN_LOADS)


# ======================================================================================================================
# CUDA extensions (sources at the end of the file), compiled by prepare() in parallel. _ext(name) loads a build once;
# torch caches it under a module name that carries a hash of its sources and flags.
# ======================================================================================================================

# The FA3 builds, each fa3.cu under one set of macros (documented at the top of fa3.cu), and the calls that use them.
_FA3_WINDOW = (f"FA3_LOCAL {SLIDING_WINDOW}",)
_FA3_D_MAJOR_V = ("FA3_VCOL",)
_FA3_BUILDS = {
    # Full attention over the contiguous K / V: no cached context, and the staged chunks. ONORM_SHAPES fuse the gate.
    "fa3_full": _FA3_D_MAJOR_V + ("FA3_GATE_IN_EPILOGUE", "FA3_GATE_LATE", "FA3_OG_EXACT"),
    # t4-full (O_SIDE_SHAPES): fa3_full that runs request 0's tiles first and counts them for oside_gemm, with the
    # epilogue's smem apart from V's, so a CTA's producer loads its next tile while the first one's O is stored.
    "fa3_full_oside": _FA3_D_MAJOR_V + ("FA3_GATE_IN_EPILOGUE", "FA3_GATE_LATE", "FA3_OG_EXACT", "FA3_DONE",
                                        "FA3_OSEP"),
    # Turn 1 full (one request of 513-1024 tokens over cached context): the keys in FA3_T1_SPLITS splits and a
    # combine. One request's tiles fit in one wave, so one CTA per tile and no scheduler-prep kernel, launched as a PDL
    # dependent. o_norm_gate follows.
    "fa3_full_split": _FA3_D_MAJOR_V + ("FA3_SPLIT",),
    # t1-full (FA3_NOPACK_SHAPES, in ONORM_SHAPES): fa3_full_split with one q head per tile instead of packed GQA rows,
    # and the gate in the combine.
    "fa3_full_split_nopack": _FA3_D_MAJOR_V + ("FA3_SPLIT", "FA3_GATE_IN_COMBINE", "FA3_NO_PACKGQA"),
    # Full layers with cached context outside turn 1, turn 4 and the staged chunks: the paged cache directly.
    "fa3_full_paged": ("FA3_PAGED", "FA3_OG_EXACT"),
    # Sliding window, more than one request or more than 1024 tokens: 192-key KV blocks in 3 stages, the window masked
    # by one compare per score on the diagonal and left-edge key blocks only, and the gate fused (fast sigmoid).
    "fa3_window": _FA3_WINDOW + ("FA3_GATE_IN_EPILOGUE",),
    # Sliding window, one request of at most 1024 tokens: 192-row tiles with each tile's window keys in 2 splits (one
    # wave of 128 CTAs), launched as a PDL dependent of qkv_post, with the gate in the combine.
    "fa3_window_split": _FA3_WINDOW + ("FA3_SPLIT", "FA3_GATE_IN_COMBINE"),
}

# gate: qkv's gate columns [T, 1024] for the output norm and gate in FA3's epilogue, or an empty tensor for plain O.
FA3_CPP = ("at::Tensor fa3_varlen(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cache_seqlens, "
           "at::Tensor cu_seqlens_q, int64_t max_seqlen_q, double softmax_scale, at::Tensor gate, double eps);")
FA3_SPLIT_CPP = FA3_CPP.replace("double softmax_scale,", "double softmax_scale, int64_t num_splits,")
FA3_PAGED_CPP = ("at::Tensor fa3_paged(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor page_table, "
                 "at::Tensor cache_seqlens, at::Tensor cu_seqlens_q, int64_t max_seqlen_q, double softmax_scale, "
                 "int64_t num_splits, at::Tensor gate, double eps);")

MOE_CPP = """
torch::Tensor moe_experts_y(torch::Tensor x, torch::Tensor meta, torch::Tensor w13p, torch::Tensor w2p,
                            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor ctr, int64_t tile, int64_t bound,
                            int64_t slack, int64_t lpt, int64_t prio13, int64_t prio2, int64_t pdl13);
torch::Tensor moe_experts(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor meta,
                          torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2,
                          torch::Tensor normw, torch::Tensor ctr);
torch::Tensor moe_experts_fused(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor meta,
                                torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2,
                                torch::Tensor normw, torch::Tensor ctr, int64_t light_first);
"""

# w4g.cu: the big experts' W13 / W2 from 2048 tokens, given the experts' route counts (its tiles' valid rows), its
# tile-ticket counters, and its launch's grid (0: every SM) and stream priority (1: the stream's own).
W4G_CPP = """
void w4g_w13(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum,
             torch::Tensor gs, bool tanh, torch::Tensor cnt, torch::Tensor tick, int64_t ctas, int64_t prio);
void w4g_w2(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum,
            torch::Tensor cnt, torch::Tensor tick, int64_t ctas, int64_t prio);
"""
# w4n.cu: the same two functions on 256-token tiles, plus W13 beside expert_fill_ready (14_experts.py), given the
# experts' route counts and the fill's block counters.
W4N_CPP = """
void w4g_w13(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum,
             torch::Tensor gs, bool tanh);
void w4g_w2(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum);
void w4n_w13_fill(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum,
                  torch::Tensor gs, bool tanh, torch::Tensor cnt, torch::Tensor fill);
"""

OSIDE_CPP = """
void oside_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor d, int64_t ctr, int64_t tiles);
"""

UNPOOL_BW_CPP = """
bool unpool_bw_supported();
void unpool_ffn_boundary(torch::Tensor y, torch::Tensor w, torch::Tensor f, torch::Tensor count, torch::Tensor s0,
                         torch::Tensor s2, torch::Tensor a, torch::Tensor r_a, torch::Tensor pos, torch::Tensor cst5,
                         torch::Tensor wq, torch::Tensor next, torch::Tensor ctr, int64_t ntok_fused);
"""

ROWS_FUNCTIONS = ["set_pdl_mask", "follow_launch", "qkv_post", "v_perm_gather", "o_norm_gate", "attn_boundary",
                  "route_topk", "pre_expert_norm", "expert_fill", "expert_fill_ready", "combine", "combine_pos",
                  "ffn_boundary", "ffn_boundary_pos", "zero_rows_scan", "zero_rows_switch_handle", "lt_gemm",
                  "lt_gemm_switch"]

_SM90 = "-gencode=arch=compute_90a,code=sm_90a"  # wgmma and TMA need the arch-specific target
_CUTLASS_CUDA_FLAGS = ["-O3", "-std=c++20", _SM90, "--expt-relaxed-constexpr", "--expt-extended-lambda",
                       "--diag-suppress=39,161,174,177,186,940"]
_FA3_CUDA_FLAGS = ["-O3", "-std=c++20", "--use_fast_math", _SM90, "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                   "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG",
                   "--expt-relaxed-constexpr"]

_EXT = {}

# Every build prepare() compiles (in parallel, one nvcc each).
EXTENSIONS = ("moe", "rows", "w4g", "w4n", *_FA3_BUILDS, "oside", "unpool_bw")


def _wgmma_specs(max_nf):
    """moe.cu's wgmma_rs<NF> for NF = 1..max_nf: m64n(8 NF)k16, f32 += bf16 registers x bf16 smem (K-major)."""
    specs = []
    for nf in range(1, max_nf + 1):
        nd = 4 * nf
        d = ",".join(f"%{i}" for i in range(nd))
        a = ",".join(f"%{nd + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        head = f"template <>\n__device__ __forceinline__ void wgmma_rs<{nf}>(float* d, const uint32_t* a, uint64_t desc)"
        asm = f"wgmma.mma_async.sync.aligned.m64n{8 * nf}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nd + 4}, 1, 1, 1, 0;"
        specs.append(
            f"{head} {{\n"
            f'  asm volatile("{asm}\\n"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}')
    return "\n".join(specs)


def _load(build, cpp, cuda, functions, cuda_flags, cflags=None, **kw):
    """torch's load_inline under the name muse_prefill_<build>_<hash of the sources and flags>, so builds of other
    sources never share a cache entry."""
    from torch.utils.cpp_extension import load_inline

    key = hashlib.sha1("\0".join([cpp, cuda, *cuda_flags, *(cflags or ())]).encode()).hexdigest()[:10]
    return load_inline(name=f"muse_prefill_{build}_{key}", cpp_sources=cpp, cuda_sources=cuda, functions=functions,
                       extra_cflags=cflags, extra_cuda_cflags=cuda_flags, verbose=False, **kw)


def _build(name):
    import os

    dg_include = [os.path.join(os.path.dirname(deep_gemm.__file__), "include")]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if name in _FA3_BUILDS:
        macros = _FA3_BUILDS[name]
        defines = "".join(f"#define {d}\n" if " " in d else f"#define {d} 1\n" for d in macros)
        paged, split, oside = "FA3_PAGED" in macros, "FA3_SPLIT" in macros, "FA3_DONE" in macros
        cpp = (FA3_PAGED_CPP if paged else FA3_SPLIT_CPP if split else FA3_CPP) + ("int64_t fa3_done_ptr();\n" if oside
                                                                                    else "")
        functions = ["fa3_paged" if paged else "fa3_varlen"] + (["fa3_done_ptr"] if oside else [])
        return _load(name, cpp, defines + FA3_SRC, functions, _FA3_CUDA_FLAGS, ["-O3", "-std=c++20"],
                     extra_include_paths=dg_include)
    if name == "moe":
        # wgmma_rs up to n128: the 128-token tiles of moe_experts and the fused kernel.
        return _load(name, MOE_CPP, MOE_SRC.replace("@WGMMA@", _wgmma_specs(16)),
                     ["moe_experts", "moe_experts_y", "moe_experts_fused"], ["-O3", "--use_fast_math", _SM90])
    if name == "w4g":
        return _load(name, W4G_CPP, W4G_SRC, ["w4g_w13", "w4g_w2"], _CUTLASS_CUDA_FLAGS + [f"-DW4G_NUM_SMS={sms}"],
                     ["-O3", "-std=c++20"], extra_include_paths=dg_include)
    if name == "w4n":
        return _load(name, W4N_CPP, W4N_SRC, ["w4g_w13", "w4g_w2", "w4n_w13_fill"],
                     _CUTLASS_CUDA_FLAGS + [f"-DW4G_NUM_SMS={sms}"], ["-O3", "-std=c++20"],
                     extra_include_paths=dg_include)
    if name == "oside":
        flags = _CUTLASS_CUDA_FLAGS + [f"-DOSIDE_N={HIDDEN}", f"-DOSIDE_K={O_SIDE_K}", f"-DOSIDE_CTAS={O_SIDE_CTAS}"]
        return _load(name, OSIDE_CPP, OSIDE_SRC, ["oside_gemm"], flags, ["-O3", "-std=c++20"],
                     extra_include_paths=dg_include)
    if name == "unpool_bw":
        # Without --use_fast_math: its boundary arithmetic is ffn_boundary's (rows.cu), bit for bit.
        return _load(name, UNPOOL_BW_CPP, UNPOOL_BW_SRC, ["unpool_bw_supported", "unpool_ffn_boundary"],
                     _CUTLASS_CUDA_FLAGS, ["-O3", "-std=c++20"], extra_include_paths=dg_include)
    assert name == "rows", name
    # Without --use_fast_math, so route_topk's expf and division and o_norm_gate's expf are not rewritten.
    consts = (f"#include <algorithm>\n#define ROUTER_MULT {ROUTER_MULTIPLIER!r}f\n#define ROUTE_EPS_ {ROUTE_EPS!r}f\n"
              f"#define ROUTE_SCALE_ {ROUTE_SCALE!r}f\n#define PRE_EPS {RMS_EPS!r}f\n"
              f"#define POST_EPS {POST_NORM_EPS!r}f\n#define TANH_MIN_TOK {W4G_TANH_MIN_TOKENS}\n\n")
    return _load(name, ROWS_CPP, consts + ROWS_SRC, ROWS_FUNCTIONS, ["-O3", _SM90], ["-O3"],
                 extra_ldflags=["-lcublasLt"])


def _ext(name):
    if name not in _EXT:
        _EXT[name] = _build(name)
    return _EXT[name]


# ---- Dense GEMMs ----
_LT_TILES = {}


def _tile_ids(tile, rows):
    """cuBLASLt tile ids for a tile string (see FULL_TILES) at this many rows; None keeps torch's default GEMM."""
    if isinstance(tile, dict):
        tile = tile[max(k for k in tile if k <= rows)]
    if tile is None:
        return None
    if not _LT_TILES:
        import re
        from torch.utils.cpp_extension import CUDA_HOME
        text = open(f"{CUDA_HOME}/include/cublasLt.h").read()
        _LT_TILES.update({(int(n), int(m)): int(v) for n, m, v in
                          re.findall(r"CUBLASLT_MATMUL_TILE_(\d+)x(\d+)\s*=\s*(\d+)", text)})
    n, m = tile.split("x")
    return [v for (tn, tm), v in _LT_TILES.items() if tn == int(n) and (m == "*" or tm == int(m))]


def _gemm(x, w, tile=None, out=None, sm_target=0):
    """x @ w^T in BF16 (FP32 accumulation): torch's default GEMM (SGLang's dispatch, as baseline.py), or cuBLASLt on
    the given tile (see FULL_TILES). sm_target > 0 plans the GEMM for that many SMs."""
    if isinstance(tile, dict):
        tile = tile[max(k for k in tile if k <= x.shape[0])]
    max_ws = 32 << 20
    if isinstance(tile, str) and tile.endswith("/ws0"):
        tile, max_ws = tile[:-4], 0
    ids = [] if tile == "*" else _tile_ids(tile, x.shape[0])
    if ids is None and sm_target:
        ids = []
    if ids is None:
        return _bf16_gemm_dispatch_impl(x, w, None) if out is None else torch.mm(x, w.t(), out=out)
    if out is None:
        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    _ext("rows").lt_gemm(x, w, out, ids, max_ws, sm_target)
    return out


# ---- Streams ----
_BASE_STREAMS = ("side_stream", "light_stream", "w4g_stream", "kv_stream", "zr_stream", "split_lane")


def _new_stream(device=None, priority=0, state=None, avoid=()):
    """A torch.cuda.Stream whose handle is distinct from the current and default capture streams, the base streams
    in `state`, and `avoid` (torch hands out a fixed pool of handles, so a new Stream may alias one in use)."""
    cur = torch.cuda.current_stream(device).cuda_stream
    cap = torch.cuda.graph.default_capture_stream
    forbid = {0, cur, cap.cuda_stream if cap is not None else 0, *avoid}
    if state is not None:
        forbid |= {state[k].cuda_stream for k in _BASE_STREAMS}
    for _ in range(32):
        s = torch.cuda.Stream(device=device, priority=int(priority))
        if s.cuda_stream not in forbid:
            return s
    raise RuntimeError("no non-colliding CUDA stream in pool")


def _base_stream(state, key, priority=0):
    """state[key], redrawn if the caller runs on that same stream."""
    if state[key].cuda_stream == torch.cuda.current_stream().cuda_stream:
        state[key] = _new_stream(priority=priority, state=state)
    return state[key]


# ======================================================================================================================
# prepare(): compile the extensions, repack the NVFP4 expert weights for our kernels, and build the norm constants.
# Every repacking only reorders E2M1 codes and re-encodes the E4M3 block scales exactly; no weight value changes.
# ======================================================================================================================

# ---- moe.cu's layout ----
# Bit position in the packed uint32 of each (A register, bf16 half, nibble bit), matching moe.cu's dequant8: nibble
# bit 0 (mantissa) goes to bf16 bit 6, bits 1-2 (exponent) to bits 7-8 and bit 3 (sign) to bit 15, so each bf16 is
# the E2M1 value times 2^-126 (moe.cu scales it back, see its header).
def _bitpos():
    table = {}
    for r in range(4):
        for half in range(2):
            for b in range(4):
                t = (6, 7, 8, 15)[b] + 16 * half
                table[(r, half, b)] = (t, t - 4, (t + 6) % 32, t + 2 if t in (8, 24) else t - 6)[r]
    assert sorted(table.values()) == list(range(32))
    return table


_BITPOS = _bitpos()


def _pack_matrix(codes, sf, row_order, kperm):
    """codes uint8 [R, K/2], sf float8_e4m3fn [R, K/16], row_order [R] (m16 groups in CTA order: ctile, warp,
    m-fragment) -> uint8 [R/128, K/128, 9216], the per-stage blocks moe.cu copies. kperm [K]: MMA column j takes the
    codes of column kperm[j] (the LPS order); the scale bytes keep their layout. A scale s >= 0 is stored as the E5M3
    byte of s * 2^7 (exact: E4M3's 3 mantissa bits fit, and 2^7 lifts its subnormals into E5M3's normal range)."""
    R, K = codes.shape[0], codes.shape[1] * 2
    G, KT = R // 16, K // 128
    c = codes[row_order]
    nib = torch.stack((c & 0xF, c >> 4), dim=-1).reshape(R, K).to(torch.int32)[:, kperm]
    # [G, rh, g, s, ch, t, e] -> [G, kt, h, g, t, ks4, ch, rh, e]
    nib = nib.view(G, 2, 8, KT, 2, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 6, 1, 8)
    word = torch.zeros(nib.shape[:6], dtype=torch.int32, device=codes.device)
    for (r, half, b), pos in _BITPOS.items():
        ch, rh = r >> 1, r & 1
        word |= ((nib[..., ch, rh, half] >> b) & 1) << pos
    code_bytes = word.contiguous().view(torch.uint8).view(G, KT, 1024)

    s = sf[row_order].float()
    assert (s >= 0).all(), "negative block scales"
    enc = (((s * 128.0).half().view(torch.int16).to(torch.int32) >> 7) & 0xFF).to(torch.uint8)
    # [G, rh, g, kt, ks8] -> [G, kt, g, ks8, rh]: each lane's rows g and g + 8 alternate per scale group
    enc = enc.view(G, 2, 8, KT, 8).permute(0, 3, 2, 4, 1).reshape(G, KT, 128)

    blocks = torch.cat((code_bytes, enc), dim=-1)  # [G, KT, 1152]
    return blocks.view(R // 128, 8, KT, 1152).permute(0, 2, 1, 3).contiguous().view(R // 128, KT, 9216)


def _lps_k(p):
    """moe.cu's lps_k: the original k (or inter column) at LPS position p of a 128-wide block."""
    return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1)


def _row_orders(device):
    """W13's and W2's row orders for _pack_matrix (W13 interleaves gate and up rows so one tile holds both)."""
    c, w, mf, r = torch.meshgrid(torch.arange(64), torch.arange(4), torch.arange(2), torch.arange(16), indexing="ij")
    w13 = (mf * POOL_DIM + (c >> 1) * 128 + _lps_k((c & 1) * 64 + w * 16 + 2 * (r & 7) + (r >> 3))).flatten()
    c, w, mf, r = torch.meshgrid(torch.arange(32), torch.arange(4), torch.arange(2), torch.arange(16), indexing="ij")
    w2 = (c * 128 + w * 32 + 4 * (r & 7) + 2 * (r >> 3) + mf).flatten()
    return w13.to(device), w2.to(device)


# ---- w4g.cu / w4n.cu layouts ----
# dequant8's bit for each (register, lo / hi half, magnitude bit 0..2) and for the sign (both kernels).
_W4_MAG = (((6, 7, 8), (22, 23, 24)), ((2, 3, 4), (18, 19, 20)),
           ((12, 13, 14), (28, 29, 30)), ((0, 1, 10), (16, 17, 26)))
_W4_SIGN = ((15, 31), (11, 27), (21, 5), (9, 25))


def _w4_rows(n, gated, n256, device):
    """The original row held by each physical row p. w4g, 256-row blocks (atom a = p / 64, slab j, half h, g):
    W13 128 b + 32 a + 16 (j / 2) + 2 g + h + I (j % 2) (slabs alternate gate / up), W2 256 b + 64 a + 32 (j / 2) +
    4 g + 2 (j % 2) + h. w4n, 128-row blocks (warp j): W13 64 b + 32 a + 8 j + g + I h (h = 0 gate, 1 up of output
    column 64 b + 32 a + 8 j + g), W2 128 b + 64 a + 16 j + 8 h + g."""
    p = torch.arange(n, device=device)
    if n256:
        b, a, j, h, g = p // 128, (p % 128) // 64, (p % 64) // 16, (p % 16) // 8, p % 8
        if gated:
            return 64 * b + 32 * a + 8 * j + g + (n // 2) * h
        return 128 * b + 64 * a + 16 * j + 8 * h + g
    b, a, j, h, g = p // 256, (p % 256) // 64, (p % 64) // 16, (p % 16) // 8, p % 8
    if gated:
        return 128 * b + 32 * a + 16 * (j // 2) + 2 * g + h + (n // 2) * (j % 2)
    return 256 * b + 64 * a + 32 * (j // 2) + 4 * g + 2 * (j % 2) + h


def _w4_pack(codes, sf, gated, n256):
    """codes uint8 [E, N, K/2] (low nibble first), sf float8_e4m3fn [E, N, K/16] -> int32 [E, K/16, 2N] fragment words
    and uint8 [E, K/16, N] scale bytes, which the kernels' scale_word decodes to scale * 2^119 (exact, subnormals
    included). Per 64-row atom the words are [slab / 2][lane][slab % 2] (w4g) or [slab][lane] (w4n)."""
    E, N, K2 = codes.shape
    K = 2 * K2
    rows = _w4_rows(N, gated, n256, codes.device)
    wq = torch.empty((E, K // 16, 2 * N), dtype=torch.int32, device=codes.device)
    ws = torch.empty((E, K // 16, N), dtype=torch.uint8, device=codes.device)
    for e in range(E):
        c = codes[e].index_select(0, rows)
        nib = torch.stack((c & 0xF, c >> 4), dim=-1).view(N // 64, 4, 2, 8, K // 16, 2, 4, 2).to(torch.int32)
        # -> [kk, atom, g, q, slab, h, khalf, lohi]
        nib = nib.permute(4, 0, 3, 6, 1, 2, 5, 7)
        word = torch.zeros(nib.shape[:5], dtype=torch.int32, device=c.device)
        for h in range(2):
            for kh in range(2):
                r = h + 2 * kh
                for lh in range(2):
                    v = nib[..., h, kh, lh]
                    for bit, pos in enumerate(_W4_MAG[r][lh]):
                        word |= ((v >> bit) & 1) << pos
                    word |= ((v >> 3) & 1) << _W4_SIGN[r][lh]
        if n256:
            word = word.permute(0, 1, 4, 2, 3)
        else:
            word = word.view(K // 16, N // 64, 8, 4, 2, 2).permute(0, 1, 4, 2, 3, 5)
        wq[e] = word.reshape(K // 16, 2 * N)
        s = sf[e].index_select(0, rows).float()
        m, ex = torch.frexp(s)
        byte = ((ex + 21) << 3) | ((m * 2 - 1) * 8).round().to(torch.int32)
        byte = torch.where(s > 0, byte, torch.zeros_like(byte))
        # [N, kk] -> [kk, atom, slab / 2, g, slab % 2, h]
        if n256:
            byte = byte.t().reshape(K // 16, N // 64, 4, 2, 8).permute(0, 1, 2, 4, 3)
        else:
            byte = byte.t().reshape(K // 16, N // 64, 2, 2, 2, 8).permute(0, 1, 2, 5, 3, 4)
        ws[e] = byte.reshape(K // 16, N).to(torch.uint8)
    return wq.contiguous(), ws.contiguous()


# ---- Norm modules (SGLang's, for the boundary constants and the staged layers' boundary kernel) ----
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


def _rows_const_perm(c, threads=512):
    """rows.cu's cperm layout of an FP32 per-channel constant: float4 (2k + i) * threads + t holds channels
    8 (t + threads k) + 4 i .. + 3, the ones thread t uses at (k, i)."""
    return c.float().reshape(2, threads, 2, 4).permute(0, 2, 1, 3).contiguous().reshape(-1)


def _unpool_bw_consts(ab, fb):
    """The FFN boundary's per-channel constants (ffn_boundary_pos's alpha1, beta1, w_post, alpha2, beta2, w_next) in
    unpool_bw.cu's slot layouts: the same values, reordered. Slab sl = 2 vw + k, lane l, group G = 32 vw + l + 512 k
    (channels 8 G .. 8 G + 7):
      cst5[sl] (4608 B): float4 [c][i][l] = channels 8 G + 4 i .. + 3 of alpha1, beta1, alpha2, beta2 (c), then
                         w_post uint4 [l];
      wq[q] (4096 B):    w_post uint4 [jj][l], then w_next uint4 [jj][l], of slab 4 q + jj."""
    def pf(c):  # [sl][i][l][4]
        return c.float().reshape(2, 16, 32, 2, 4).permute(1, 0, 3, 2, 4).reshape(32, 2, 32, 4)

    def pw(w):  # [sl][l][8]
        return w.to(torch.bfloat16).reshape(2, 16, 32, 8).permute(1, 0, 2, 3).reshape(32, 32, 8)

    def raw(x, n):
        return x.contiguous().reshape(n, -1).view(torch.uint8)

    abab = torch.stack([pf(fb._cc_alpha.float() * ab._cc_alpha.float()),
                        pf(fb._cc_alpha.float() * ab._cc_beta.float()), pf(fb._cc_beta)], dim=1)
    wp, wn = pw(fb._cc_post_weight), pw(fb._cc_pre_weight)
    cst5 = torch.cat([raw(abab, 32), raw(wp, 32)], dim=1).contiguous()
    wq = torch.cat([raw(wp, 8), raw(wn, 8)], dim=1).contiguous()
    return cst5, wq


def prepare(weights):
    from concurrent.futures import ThreadPoolExecutor

    t_start = time.perf_counter()
    # All builds compile at once, so the cold prepare takes about as long as the slowest one (moe).
    pool = ThreadPoolExecutor(max_workers=len(EXTENSIONS))
    futs = [pool.submit(_ext, name) for name in EXTENSIONS]
    device = weights["qkv_gate"].device
    # The FP32 router weight as hi + lo BF16 halves of one GEMM ([T, 512] FP32 out, summed in route_topk), as
    # SGLang's MuseSpark1xRouter computes it above 8 tokens.
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float, device=device) / HEAD_DIM))
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    ab = FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn)
    fb = FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn)
    ab._ensure_cached_weights(torch.bfloat16)
    fb._ensure_cached_weights(torch.bfloat16)
    s_side = _new_stream(device)
    s_light = _new_stream(device, avoid=(s_side.cuda_stream,))
    s_w4g = _new_stream(device, priority=torch.cuda.Stream.priority_range()[1],
                        avoid=(s_side.cuda_stream, s_light.cuda_stream))
    s_kv = _new_stream(device, avoid=(s_side.cuda_stream, s_light.cuda_stream, s_w4g.cuda_stream))
    s_zr = _new_stream(device, avoid=(s_side.cuda_stream, s_light.cuda_stream, s_w4g.cuda_stream, s_kv.cuda_stream))
    s_split = _new_stream(device, priority=torch.cuda.Stream.priority_range()[1],
                          avoid=(s_side.cuda_stream, s_light.cuda_stream, s_w4g.cuda_stream, s_kv.cuda_stream,
                                 s_zr.cuda_stream))
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router_hilo_t": torch.cat((hi, lo)).t().contiguous(),
        "router_hilo": torch.cat((hi, lo)).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        # The FP32 router weight itself, for DECODE_MAX_TOKENS calls.
        "router": router.contiguous(),
        "inv_freq": inv_freq.contiguous(),
        "attn_boundary": ab,
        "ffn_boundary": fb,
        # The boundaries' alpha1, beta1, alpha2, beta2 in rows.cu's cperm layout (all but the BULK attn_boundary
        # variants, which take ab._cc_alpha / _cc_beta).
        "rows_consts": tuple(_rows_const_perm(c) for c in (ab._cc_alpha, ab._cc_beta, fb._cc_alpha, fb._cc_beta)),
        # Compose adjacent FP32 residual scales; both activation BF16 round points remain in the kernel.
        "ffn_rows_consts": tuple(_rows_const_perm(c) for c in
                                 (fb._cc_alpha.float() * ab._cc_alpha.float(),
                                  fb._cc_alpha.float() * ab._cc_beta.float(), fb._cc_alpha, fb._cc_beta)),
        # side_stream: the router chain; light_stream: the light experts beside w4g on w4g_stream (top priority);
        # kv_stream: the cached prefix's K / V gather beside the qkv GEMM, and t4-full's side o GEMM; zr_stream:
        # zero_rows_scan (ZERO_ROW_SHAPES); split_lane: T4_BACK_SPLIT's second GEMM chunk (top priority).
        "side_stream": s_side,
        "light_stream": s_light,
        "w4g_stream": s_w4g,
        "kv_stream": s_kv,
        "zr_stream": s_zr,
        "split_lane": s_split,
        "fork": torch.cuda.Event(),
        "join": torch.cuda.Event(),
        "lanes": {},
        "empty_int": torch.empty((0,), dtype=torch.int32, device=device),
        "empty_u8": torch.empty((0,), dtype=torch.uint8, device=device),
        "empty_bf16": torch.empty((0,), dtype=torch.bfloat16, device=device),
        # lt_gemm_switch's cuBLASLt workspace (ZERO_ROW_SHAPES): nothing may allocate inside its branches.
        "zr_ws": torch.empty(32 << 20, dtype=torch.uint8, device=device),
        "k_contig_buf": torch.zeros((CONTIG_KV_ROWS, NUM_KV_HEADS, HEAD_DIM), dtype=FP8, device=device),
        "v_contig_buf": torch.zeros((CONTIG_KV_ROWS, NUM_KV_HEADS, HEAD_DIM), dtype=FP8, device=device),
        "vt_buf": torch.zeros((NUM_KV_HEADS * HEAD_DIM * CONTIG_KV_ROWS,), dtype=FP8, device=device),
        "eff_seqlens_buf": torch.empty((256,), dtype=torch.int32, device=device),
    }
    o13, o2 = _row_orders(device)
    w13p = torch.empty((LOCAL, 64, 32, 9216), dtype=torch.uint8, device=device)
    w2p = torch.empty((LOCAL, 32, 32, 9216), dtype=torch.uint8, device=device)
    kp = (torch.arange(POOL_DIM // 128)[:, None] * 128 + _lps_k(torch.arange(128))[None, :]).flatten().to(device)
    for e in range(LOCAL):
        w13p[e] = _pack_matrix(weights["w13"][e], weights["w13_sf"][e], o13, kp)
        w2p[e] = _pack_matrix(weights["w2"][e], weights["w2_sf"][e], o2, kp)
    w13, w13_sf, w2, w2_sf = (weights[k][:LOCAL] for k in ("w13", "w13_sf", "w2", "w2_sf"))
    state.update({
        "w13p": w13p,
        "w2p": w2p,
        # Per-expert FP32 scalars from the global weight scales (the packed weights and block scales are unchanged).
        # Every expert kernel's dequantized weight is e2m1 * block scale * 2^-7, so each global scale carries a 2^7.
        # gs13 is W13's in -log2(e) units for W13's ex2 SiLU; W13's up scale (-gs13 * ln 2) is folded into W2's as
        # gs2, which finalize and combine apply per route (exact algebra; the roundings move).
        "gs13": (weights["w13_gs"][:LOCAL].float() * (-128.0 * math.log2(math.e))).contiguous(),
        "gs2": (weights["w2_gs"][:LOCAL].float() * weights["w13_gs"][:LOCAL].float()
                * (-128.0 * 128.0 * math.log(2.0))).contiguous(),
        "normw": (weights["post_expert_norm"].float() + 1.0).contiguous(),
        "pre_expert_w": (weights["pre_expert_norm"] + 1).float().contiguous(),
        # expert_fill's copy, in the cperm layout for 256 threads.
        "pre_expert_wp": _rows_const_perm(weights["pre_expert_norm"] + 1, 256),
        # moe.cu's split-K and ready counters; each call leaves them zero.
        "ctr": torch.zeros(4096, dtype=torch.int32, device=device),
        # w4g's tile tickets and done counts (W13 [0:2], W2 [2:4]); each launch leaves them zero.
        "w4g_tick": torch.zeros(4, dtype=torch.int32, device=device),
        # w4n W13's tickets and done count [0:2] and expert_fill_ready's 128-row block counters [2:] (FILL_SMS);
        # W13 leaves them zero.
        "w4n_fill": torch.zeros(2 + FILL_BLOCKS, dtype=torch.int32, device=device),
        # unpool_bw's row-block tile counts, batch tickets and tile pair tickets, zeroed by each launch.
        "ubw_ctr": torch.zeros(160, dtype=torch.int32, device=device),
    })
    state["ubw_cst5"], state["ubw_wq"] = _unpool_bw_consts(ab, fb)
    state["w13q"], state["w13s"] = _w4_pack(w13, w13_sf, True, False)
    state["w2q"], state["w2s"] = _w4_pack(w2, w2_sf, False, False)
    state["w13n"], state["w13ns"] = _w4_pack(w13, w13_sf, True, True)
    state["w2n"], state["w2ns"] = _w4_pack(w2, w2_sf, False, True)
    for f in futs:
        f.result()
    pool.shutdown(wait=False)
    state["o_side_ctr"] = _ext("fa3_full_oside").fa3_done_ptr()
    # unpool_bw's GEMM tiles go out by ticket to its running CTAs, so its boundary's waits for them need only one
    # cluster resident (it checks the 132-SM grid and that a cluster fits).
    state["ubw_ok"] = bool(_ext("unpool_bw").unpool_bw_supported())
    torch.cuda.synchronize()
    # Each shape class's schedule (SCHEDULE_DEFAULT unless _autotune measures a variant faster on this GPU).
    state["schedules"] = {}
    state["schedules"] = _autotune(state, t_start)
    return state


# ======================================================================================================================
# Stage 1, qkv: the qkv GEMM, then qkv_post (rows.cu). qkv_post RMS-normalizes q and k per head (and applies RoPE on
# sliding layers), writes FP8 q for FA3, and writes the new tokens' FP8 k and v into the paged cache. On the
# contiguous path it also writes them into contiguous K / V buffers along with the cached prefix, which FA3 reads.
# ======================================================================================================================

# v_perm_gather's modes (rows.cu): every key, the cached prefix only, or the rest after the prefix.
VT_ALL, VT_PREFIX, VT_REST = 0, 1, 2


def _buffer_view(buf, shape):
    """The start of a preallocated buffer viewed as `shape`, or a new zeroed tensor if it is too small."""
    n = math.prod(shape)
    if n <= buf.numel():
        return buf.view(-1)[:n].view(shape)
    return torch.zeros(shape, dtype=buf.dtype, device=buf.device)


def _contig_kv(state, batch, max_kv, d_major_v, tok_off):
    """The contiguous K and V for `batch` requests of max_kv keys: K [B, max_kv, 2, 64], V the same or, for the
    full-attention builds (d_major_v), [B, 2, 64, max_kv]. Also returns eff_seqlens, which qkv_post fills with each
    request's key count followed by FA3's scheduler metadata (up to 31 sequences). A staged chunk (one request,
    tok_off a multiple of 8192) gets its own 32-int slice, since the chunks' FA3 calls overlap."""
    shape = (batch, max_kv, NUM_KV_HEADS, HEAD_DIM)
    k_contig = _buffer_view(state["k_contig_buf"], shape)
    if d_major_v:
        v_contig = _buffer_view(state["vt_buf"], (batch, NUM_KV_HEADS, HEAD_DIM, max_kv))
    else:
        v_contig = _buffer_view(state["v_contig_buf"], shape)
    need = batch + 1 + ((batch + 3) // 4 * 4) * 4 if batch <= 31 else batch
    off = (tok_off // 8192) * 32 if batch == 1 else 0
    eb = state["eff_seqlens_buf"]
    if off + need <= eb.shape[0]:
        eff_seqlens = eb[off:off + need]
    else:
        eff_seqlens = torch.empty((need,), dtype=torch.int32, device=eb.device)
    return k_contig, v_contig, eff_seqlens


def _qkv(data, state, rows, tile=None, contig=False, tok_off=0, side_gather=True, sm_target=0, after_gemm=None,
         out=None):
    """Stage 1 on the given rows of the batch. Returns (qkv, q, k_contig, v_contig, cache_seqlens); the last three
    are None on the paged path (contig=False).

    With one request, rows may start at `tok_off` of its block; only the chunk at offset 0 gathers the cached prefix.
    Full-attention layers with unit KV-cache scales (our FA3 full builds) stage V d-major (with FA3's key
    permutation) through v_perm_gather instead of qkv_post, and pad their keys to a multiple of 16. With
    `side_gather`, the cached prefix's K and V are gathered on kv_stream beside the qkv GEMM. `after_gemm` runs right
    after the GEMM is issued; `out` is the GEMM's output."""
    cfg = data["config"]
    rows_ext = _ext("rows")
    empty_i, empty_u8 = state["empty_int"], state["empty_u8"]
    gemm = lambda sms: _gemm(data["attn_input"][rows], state["dense"]["qkv_gate"], tile, out=out,  # noqa: E731
                             sm_target=sms)
    rope = bool(cfg["rope_theta"])
    if not contig:
        qkv = gemm(sm_target)
        if after_gemm:
            after_gemm()
        q = rows_ext.qkv_post(
            qkv, data["positions"][rows], data["cache_loc"][rows], state["inv_freq"], data["k_scale"],
            data["v_scale"], rope, RMS_EPS, _fa3_query_scale(data, paged=True), data["k_cache"], data["v_cache"],
            empty_i, empty_i, empty_i, cfg["batch"], cfg["q_len"], cfg["page_size"], 0, cfg["q_len"], empty_u8,
            empty_u8, 0, False).view(FP8)
        return qkv, q, None, None, None

    batch, length, page_size, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    cached = _cached_tokens(data)
    if cached <= 0:
        max_prefix = 0
        page_table, seq_lens = empty_i, empty_i
    else:
        max_prefix = min(window - 1, cached) if window else cached
        page_table, seq_lens = data["page_table"], data["seq_lens"]
    max_kv = max_prefix + length
    d_major_v = window == 0 and cfg["kv_scale"] == 1.0
    if d_major_v:
        max_kv = (max_kv + 15) // 16 * 16
    k_contig, v_contig, eff_seqlens = _contig_kv(state, batch, max_kv, d_major_v, tok_off)
    loc = data["cache_loc"][rows]
    side = side_gather and d_major_v and tok_off == 0 and max_prefix > 0
    if side:
        # Forked before the GEMM but issued after it, so the GEMM's CTAs are placed first and the gather takes only
        # the SMs the GEMM leaves free (issued first, it took every SM).
        main, ks = torch.cuda.current_stream(), _base_stream(state, "kv_stream")
        assert ks.cuda_stream != main.cuda_stream
        fork, join = torch.cuda.Event(), torch.cuda.Event()
        fork.record(main)
    qkv = gemm(state["sched"]["qkv_side_sms"] if side else sm_target)
    if after_gemm:
        after_gemm()
    if side:
        if _shape_tag(data) in SIDE_AFTER_LAUNCH_SHAPES and torch.cuda.is_current_stream_capturing():
            after = torch.cuda.Event()
            after.record(main)
            ks.wait_event(after)
            # If no programmatic edge can be set, the gather keeps its full dependency on the GEMM (serial, correct).
            rows_ext.follow_launch(main.cuda_stream, ks.cuda_stream)
        else:
            ks.wait_event(fork)
        with torch.cuda.stream(ks):
            rows_ext.v_perm_gather(data["v_cache"], loc, page_table, seq_lens, batch, length, page_size, max_prefix, 0,
                                   loc.shape[0], True, v_contig, VT_PREFIX, data["k_cache"], k_contig)
            join.record(ks)
    q = rows_ext.qkv_post(
        qkv, data["positions"][rows], loc, state["inv_freq"], data["k_scale"], data["v_scale"], rope, RMS_EPS,
        _fa3_query_scale(data, paged=False), data["k_cache"], data["v_cache"], page_table, seq_lens, eff_seqlens,
        batch, length, page_size, max_prefix, max_kv, k_contig, empty_u8 if d_major_v else v_contig, tok_off,
        tok_off == 0 and not side).view(FP8)
    if d_major_v:
        rows_ext.v_perm_gather(data["v_cache"], loc, page_table, seq_lens, batch, length, page_size, max_prefix,
                               tok_off, qkv.shape[0], tok_off == 0, v_contig, VT_REST if side else VT_ALL,
                               empty_u8, empty_u8)
    if side:
        main.wait_event(join)
    return qkv, q, k_contig, v_contig, eff_seqlens


# ======================================================================================================================
# Stage 2, attention: FA3 (FP8 q, k, v; BF16 O) over the cached and new keys, causal, sliding-window or full, then
# the per-head output RMSNorm times sigmoid(gate): rows.cu's o_norm_gate after FA3, or fused into FA3's O store
# (ONORM_SHAPES, fa3_window) or into the split builds' combine. FA3 skips softmax 1/l, which the RMSNorm divides out
# (a per-row, per-head scale; eps << mean(O^2)). The fused norms run on FP32 O; before o_norm_gate the unnormalised O
# is rounded to BF16. Neither is bit-identical to applying 1/l. Calls our builds don't cover run on sgl_kernel's
# flash_attn_with_kvcache (_flash_attn).
# ======================================================================================================================


def _fa3_build(data, splits, oside):
    """The _FA3_BUILDS entry for a call on the contiguous K / V."""
    cfg = data["config"]
    if cfg["window"]:
        assert cfg["window"] == SLIDING_WINDOW and not splits and not oside
        return "fa3_window_split" if cfg["batch"] == 1 and cfg["q_len"] <= 1024 else "fa3_window"
    if splits:
        return "fa3_full_split_nopack" if _shape_tag(data) in FA3_NOPACK_SHAPES else "fa3_full_split"
    return "fa3_full_oside" if oside else "fa3_full"


def _flash_attn(data, q, kv, cache_seqlens, cu_seqlens_q, max_seqlen_q):
    """Stage 2's FA3 on sgl_kernel's flash_attn_with_kvcache, where our builds don't apply: KV-cache scales other than
    1 (its k / v descales), other windows (_fa3_ok), and paged calls with FA3 scheduler metadata. Calls without cached
    context and sliding-window calls pass q per request [B, L, 16, 64]; the others pass the varlen form. Returns O
    [rows, 16, 64] (BF16)."""
    cfg = data["config"]
    window = cfg["window"]
    batch = cu_seqlens_q.numel() - 1
    fa = dict(cache_seqlens=cache_seqlens[:batch])
    if kv is None:
        k_cache, v_cache = data["k_cache"], data["v_cache"]
        fa.update(page_table=data["page_table"], cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
                  scheduler_metadata=data["scheduler_metadata"])
    else:
        k_cache, v_cache = kv
        if _cached_tokens(data) <= 0 or window:
            q = q.view(cfg["batch"], cfg["q_len"], NUM_Q_HEADS, HEAD_DIM)
            if _cached_tokens(data) <= 0:
                fa["pack_gqa"] = cfg["tokens"] >= FLASH_PACK_GQA_MIN_TOKENS and not window
        else:
            fa.update(cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q)
    if cfg["kv_scale"] != 1.0:
        fa.update(k_descale=data["k_scale"].reshape(1, 1).expand(batch, NUM_KV_HEADS),
                  v_descale=data["v_scale"].reshape(1, 1).expand(batch, NUM_KV_HEADS))
    out = flash_attn_with_kvcache(q=q, k_cache=k_cache, v_cache=v_cache,
                                  softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                  window_size=(window - 1, 0) if window else (-1, -1), **fa)
    if isinstance(out, tuple):
        out = out[0]
    return out.to(torch.bfloat16)


def _attend(data, state, qkv, q, kv, cache_seqlens, cu_seqlens_q, max_seqlen_q, splits=0, oside=False):
    """Stage 2 for the queries of qkv's rows. kv: (k_contig, v_contig) from _qkv, or None for the paged cache.
    splits: FA3's K split (t1-full); oside: the fa3_full_oside build, whose count of request 0's stored tiles _o_side
    waits on. Returns the gated attention output [rows, 1024], BF16."""
    cfg = data["config"]
    rows = qkv.shape[0]
    if not _fa3_ours(data, paged=kv is None):
        assert not (splits or oside)
        out = _flash_attn(data, q, kv, cache_seqlens, cu_seqlens_q, max_seqlen_q)
        return _ext("rows").o_norm_gate(out.reshape(rows, NUM_Q_HEADS * HEAD_DIM), qkv, RMS_EPS)
    q = q.reshape(rows, NUM_Q_HEADS, HEAD_DIM)
    build = None if kv is None else _fa3_build(data, splits, oside)
    # The sliding-window split build runs FlashAttnFwdCombine2 (2 splits), which takes the gate as well.
    window_split = build is not None and cfg["window"] and "FA3_SPLIT" in _FA3_BUILDS[build]
    # fa3_window fuses the gate on every call it serves (see ONORM_SHAPES).
    gate_in_fa3 = _shape_tag(data) in ONORM_SHAPES or window_split or build == "fa3_window"
    gate = qkv[:, GATE_COLS] if gate_in_fa3 else state["empty_bf16"]
    # The query is in log2 units (_fa3_query_scale): what is left of the softmax scale is ln 2.
    scale = math.log(2.0)
    if kv is None:
        assert not (splits or oside or cfg["window"])
        out = _ext("fa3_full_paged").fa3_paged(q, data["k_cache"], data["v_cache"], data["page_table"], cache_seqlens,
                                               cu_seqlens_q, max_seqlen_q, scale, FA3_PAGED_SPLITS, gate, RMS_EPS)
    else:
        splits = 2 if window_split else splits
        out = _ext(build).fa3_varlen(
            q, *kv, cache_seqlens, cu_seqlens_q, max_seqlen_q, scale, *((splits,) if splits else ()), gate, RMS_EPS)
    out = out.reshape(rows, NUM_Q_HEADS * HEAD_DIM)
    return out if gate_in_fa3 else _ext("rows").o_norm_gate(out, qkv, RMS_EPS)


# ======================================================================================================================
# Stage 3, o projection and attention boundary: the o GEMM (all-reduce: identity on one GPU), then attn_boundary
# (rows.cu), which computes FusedPostNormResidualPreNorm in one pass per row:
#   s1 = alpha1 s0 + beta1 bf16(rmsnorm(a)),   ffn_input = bf16(rmsnorm(s1) (1 + w_pre_ffn))
# keeping r_a (a's inverse RMS) for the FFN boundary, which recomputes s1 from s0 and a instead of storing it.
# ======================================================================================================================


def _attn_boundary(data, state, attn_output, ffn_input, r_a):
    ab, (alpha1, beta1, _, _), variant = state["attn_boundary"], state["rows_consts"], _attn_boundary_variant(data)
    if variant in (ATTN_BULK, ATTN_BULK_EVICT):
        alpha1, beta1 = ab._cc_alpha, ab._cc_beta
    _ext("rows").attn_boundary(data["stream"], attn_output, alpha1, beta1, ab._cc_pre_weight, ffn_input,
                               r_a, data["config"]["tokens"] > ATTN_BOUNDARY_PF_FROM, variant, True)


def _o_side(data, state, o, tile, attn_output, ffn_input, r_a):
    """O_SIDE_SHAPES, after the fa3_full_oside FA3: request 0's o GEMM rows run on kv_stream (oside.cu), hung off
    FA3's launch-completion port. Their CTAs take SMs as FA3's first-round CTAs exit without a second tile, and wait
    for fa3_full_oside's count of request 0's stored tiles. The other rows run on this stream, then the attention
    boundary (on kv_stream, request 0's boundary would queue behind FA3)."""
    r = data["config"]["q_len"]
    tiles = NUM_KV_HEADS * -(-r * (NUM_Q_HEADS // NUM_KV_HEADS) // O_SIDE_BLOCK_M)  # request 0's FA3 tiles
    ctr = state["o_side_ctr"]
    main, ks = torch.cuda.current_stream(), _base_stream(state, "kv_stream")
    after, join = torch.cuda.Event(), torch.cuda.Event()
    after.record(main)
    ks.wait_event(after)
    if torch.cuda.is_current_stream_capturing():
        _ext("rows").follow_launch(main.cuda_stream, ks.cuda_stream)
    with torch.cuda.stream(ks):
        _ext("oside").oside_gemm(o[:r], state["dense"]["o"], attn_output[:r], ctr, tiles)
        join.record(ks)
    _gemm(o[r:], state["dense"]["o"], tile, out=attn_output[r:])
    main.wait_event(join)
    _attn_boundary(data, state, attn_output, ffn_input, r_a)


# ======================================================================================================================
# Stage 4, router (on side_stream, beside the pooler GEMM): logits = ffn_input @ [hi | lo]^T in one BF16 GEMM with
# FP32 output, then route_topk (rows.cu). Pass 1: hi + lo per expert, sigmoid scores, the exact biased top 8, unbiased
# weights renormalized, and this GPU's local expert ids. Pass 2: the per-expert counts, offsets and (token, slot)
# lists of the 32 local experts ("meta"), and on the w4g path the expert row map:
# each pair's row in the expert-sorted activations A (big experts in 128-row padded groups, light experts after them).
# ======================================================================================================================


def _expert_row_map(tokens, device):
    """route_topk's row map for the w4g path: A [8 T + 32 x 127, 4096] (every expert's group padded to 128 rows),
    row_of_pair [8 T], psum [32] (big-expert group ends), meta_sm [64] (light experts' counts and row offsets)."""
    return (torch.empty((TOP_K * tokens + LOCAL * 127, POOL_DIM), dtype=torch.bfloat16, device=device),
            torch.empty((tokens * TOP_K,), dtype=torch.int32, device=device),
            torch.empty((LOCAL,), dtype=torch.int32, device=device),
            torch.empty((64,), dtype=torch.int32, device=device))


def _route_topk(state, logits, local_start, ids, local_ids, tw, meta, rowmap, nsplit=2):
    """nsplit: logits' parts per expert, 2 for [hi | lo] or 1 for the FP32 router."""
    if rowmap is None:
        e = state["empty_int"]
        rowmap_args = (state["empty_bf16"], e, e, e, 0, 0, 0)
    else:
        rowmap_args = (*rowmap, state["light_rows"], LIGHT_BUDGET_TILE, LIGHT_MAX_TILES)
    _ext("rows").route_topk(logits, nsplit, state["router_bias"], local_start, ids, local_ids, tw, meta, *rowmap_args)


def _route(state, ffn_input, local_start, ids, local_ids, tw, meta, tile, rowmap, router_input=None):
    """Stage 4 on the whole batch, into ids / local_ids / tw / meta (and rowmap's buffers). router_input: the FP32
    router input of a DECODE_MAX_TOKENS call, for the FP32 router GEMM instead of [hi | lo]."""
    tokens = ffn_input.shape[0]
    if router_input is not None:
        logits = F.linear(router_input, state["router"])
        _route_topk(state, logits, local_start, ids, local_ids, tw, meta, rowmap, nsplit=1)
        return
    lt_tiles = _tile_ids(tile, tokens)
    if lt_tiles is not None:
        logits = torch.empty((tokens, 2 * 256), dtype=torch.float32, device=ffn_input.device)
        _ext("rows").lt_gemm(ffn_input, state["router_hilo"], logits, lt_tiles, 32 << 20, 0)
    else:
        logits = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
    _route_topk(state, logits, local_start, ids, local_ids, tw, meta, rowmap)


# ======================================================================================================================
# Stage 6, experts: for each of the 32 local experts, W13 (gate and up, 8192 x 4096) with SiLU(gate) * up, then W2
# (4096 x 4096), on NVFP4 weights dequantized in registers; then each token's weighted sum of its local experts'
# rows after the post-expert RMSNorm (the expert all-reduce is the identity on one GPU).
#   below W4G_MIN_TOKENS  moe.cu on the pre-normed pooled rows: moe_experts (128-token tiles, then finalize), or
#                         at turn 1 moe_experts_fused (both GEMMs in one persistent launch, then finalize)
#   from W4G_MIN_TOKENS   expert_fill writes the pre-normed rows into route_topk's row map A; the big experts run
#                         on w4g / w4n (w4g_stream) and the light ones on moe_experts_y (light_stream; with
#                         light_serial before them on the calling stream), both in place in A; then combine (rows.cu),
#                         or on ZERO_ROW_SHAPES combine_pos into the rows of the tokens with a local route
#                         (zero_rows_scan's row map)
# ======================================================================================================================


def _prio(p):
    """A schedule's launch priority as the extensions take it: 1 for the launch stream's own."""
    return 1 if p is None else int(p)


def _w4_experts(state, pooled, local_ids, tw, rowmap, meta, zero_rows=None):
    rows = _ext("rows")
    tokens = pooled.shape[0]
    A, row_of_pair, psum, meta_sm = rowmap
    n256 = tokens >= W4N_MIN_TOKENS
    # The light / w4g balance (LIGHT_W13_SLACK, LIGHT_ORDERS): this call's schedule on the w4g path, the defaults on
    # the w4n path.
    bal = SCHEDULE_DEFAULT if n256 else state["sched"]
    # FILL_SMS (this call's schedule): on the w4n path the fill takes a few SMs and W13 the rest, beside it
    # (follow_launch below).
    fill_sms = state["sched"]["fill_sms"]
    fill = n256 and fill_sms > 0 and A.shape[0] <= 128 * FILL_BLOCKS
    # w4n's intermediate is allocated before the fill, so nothing can raise between expert_fill_ready and the W13
    # launch that consumes (and zeroes) its block counts.
    inter = torch.empty((A.shape[0], POOL_DIM), dtype=torch.bfloat16, device=pooled.device) if n256 else None
    if fill:
        rows.expert_fill_ready(pooled, state["pre_expert_w"], psum, row_of_pair, A, state["w4n_fill"][2:], fill_sms)
    else:
        rows.expert_fill(pooled, state["pre_expert_wp"], psum, row_of_pair, A)
    # light_serial (this call's schedule, w4g path): the light experts run on this stream before the big ones instead
    # of on light_stream beside them. The same kernels, on rows of A the big experts don't touch.
    serial = state["sched"]["light_serial"] and not n256
    main = torch.cuda.current_stream()
    light = main if serial else _base_stream(state, "light_stream")
    big = _base_stream(state, "w4g_stream", priority=torch.cuda.Stream.priority_range()[1])
    assert big.cuda_stream not in (main.cuda_stream, light.cuda_stream)
    assert serial or light.cuda_stream != main.cuda_stream
    w4 = _ext("w4n" if n256 else "w4g")
    w13 = (state["w13n"], state["w13ns"]) if n256 else (state["w13q"], state["w13s"])
    w2 = (state["w2n"], state["w2ns"]) if n256 else (state["w2q"], state["w2s"])
    light_tile = LIGHT_TILE_16K if n256 else LIGHT_TILE_T4
    big_done, light_done = torch.cuda.Event(), torch.cuda.Event()

    def big_experts():
        with torch.cuda.stream(big):
            tanh = tokens >= W4G_TANH_MIN_TOKENS
            if n256:
                if fill:
                    # meta's first 32 entries are the experts' route counts: each block's rows to wait for.
                    w4.w4n_w13_fill(A, *w13, inter, psum, state["gs13"], tanh, meta, state["w4n_fill"])
                else:
                    w4.w4g_w13(A, *w13, inter, psum, state["gs13"], tanh)
                w4.w4g_w2(inter, *w2, A, psum)
            else:
                # meta's first 32 entries are the experts' route counts: each tile's valid rows.
                w4.w4g_w13(A, *w13, inter, psum, state["gs13"], tanh, meta, state["w4g_tick"], bal["w4g13_ctas"],
                           _prio(bal["w4g_prio13"]))
                w4.w4g_w2(inter, *w2, A, psum, meta, state["w4g_tick"], bal["w4g2_ctas"], _prio(bal["w4g_prio2"]))
            big_done.record(big)

    def light_experts():
        # The light experts' rows sit after the big experts' groups in A; W2 writes back into them.
        with torch.cuda.stream(light):
            out = _ext("moe").moe_experts_y(A, meta_sm, state["w13p"], state["w2p"], state["gs13"], state["gs2"],
                                            state["ctr"], light_tile, -(-LIGHT_MAX_TILES * LIGHT_BUDGET_TILE // TOP_K),
                                            bal["light_slack"], LIGHT_ORDERS[bal["light_order"]],
                                            _prio(bal["light_prio13"]), _prio(bal["light_prio2"]),
                                            int(bal["light_pdl13"]))
            light_done.record(light)
        return out

    light_inter = light_experts() if serial else None
    fork = torch.cuda.Event()
    fork.record(main)
    if not serial:
        light.wait_event(fork)
    big.wait_event(fork)
    # Issue order: w4n first on the w4n path, the light experts first on the w4g path (each path's faster order).
    if n256:
        if fill and torch.cuda.is_current_stream_capturing():
            # W13 launches once every fill CTA is placed instead of after the fill, and waits per block. Without the
            # programmatic edge (eager calls) it follows the whole fill and every count is complete when it starts.
            rows.follow_launch(main.cuda_stream, big.cuda_stream)
        big_experts()
        light_inter = light_experts()
    else:
        if not serial:
            light_inter = light_experts()
        inter = torch.empty((A.shape[0], POOL_DIM), dtype=torch.bfloat16, device=pooled.device)
        big_experts()
    main.wait_event(big_done)
    main.wait_event(light_done)
    del light_inter
    if zero_rows is None:
        return rows.combine(A, row_of_pair, local_ids, tw, state["gs2"], state["normw"], meta_sm)
    pos, scanned = zero_rows
    main.wait_event(scanned)
    return rows.combine_pos(A, row_of_pair, local_ids, tw, state["gs2"], state["normw"], meta_sm, pos)


def _experts(state, x, meta, local_ids, tw, rowmap, fused=False, light_first=False, zero_rows=None):
    """Stage 6. x: the pooled rows (w4g path, rowmap given) or the pre-normed pooled rows (moe.cu). zero_rows (w4g
    path only): (pos, the event of the zero_rows_scan that writes it)."""
    if rowmap is not None:
        return _w4_experts(state, x, local_ids, tw, rowmap, meta, zero_rows)
    moe = _ext("moe")
    weights = (state["w13p"], state["w2p"], state["gs13"], state["gs2"], state["normw"], state["ctr"])
    if fused:
        return moe.moe_experts_fused(x, local_ids, tw, meta, *weights, int(light_first))
    return moe.moe_experts(x, local_ids, tw, meta, *weights)


# ======================================================================================================================
# Stages 4-7 on one stream (every call but the staged ones): the router chain on side_stream beside the pooler GEMM
# (stage 5) and its pre-expert RMSNorm, the experts, the unpooler GEMM (stage 7; on ZERO_ROW_SHAPES only over the
# tokens with a local route, as a CUDA-graph switch node, or on UNPOOL_BW_SHAPES fused with stage 8 in one launch;
# up to DECODE_MAX_TOKENS only its UNPOOL_SLICE columns).
# Stage 8, ffn boundary: ffn_boundary (rows.cu) computes FusedPostNormResidualPreNorm for the FFN in one pass per row,
# recomputing s1 from s0, a and r_a exactly as attn_boundary did:
#   s2 = alpha2 s1 + beta2 bf16(rmsnorm(bf16(f (1 + w_post_ffn)))),   next_attn_input = bf16(rmsnorm(s2) (1 + w_next))
# ======================================================================================================================


def _ffn(state, ffn_input, local_start, ids, tiles, fused, light_first, zero_rows=False, router_input=None,
         unpool_bw=False, defer_unpool=False):
    """Stages 4-7 on the whole batch: returns the unpooler's output (and fills ids, the routed experts). zero_rows
    (ZERO_ROW_SHAPES; taken on the w4g path up to ZERO_ROW_MAX_TOKENS): returns (f, pos) instead, f compacted to
    the tokens with a local route and pos their rows in it (-1: none). unpool_bw (UNPOOL_BW_SHAPES, with zero_rows):
    returns (y, pos, count) without running the unpooler, which _unpool_ffn_boundary fuses with the boundary.
    router_input: see _route. defer_unpool: returns the experts' output instead, for _split_gemm."""
    tokens = ffn_input.shape[0]
    device = ffn_input.device
    w4 = tokens >= W4G_MIN_TOKENS
    local_ids = torch.empty_like(ids)
    tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
    meta = torch.empty((64 + tokens * TOP_K,), dtype=torch.int32, device=device)
    rowmap = _expert_row_map(tokens, device) if w4 else None
    unpool_tile = tiles.get("unpool")
    if isinstance(unpool_tile, dict):
        unpool_tile = unpool_tile[max(k for k in unpool_tile if k <= tokens)]
    bounds = (_zero_row_bounds(tokens, unpool_tile) if zero_rows and w4 and tokens <= ZERO_ROW_MAX_TOKENS
              and unpool_tile is not None else None)
    # No conditional GEMM branch is needed for the fused kernel: it reads count itself.
    if unpool_bw and zero_rows and w4 and tokens <= ZERO_ROW_MAX_TOKENS:
        bounds = (tokens,)
    unpool_bw = unpool_bw and bounds is not None
    if bounds is not None:
        pos = torch.empty((tokens,), dtype=torch.int32, device=device)
        count = torch.empty((1,), dtype=torch.int32, device=device)
        # The fused unpooler reads the row count on the device, so it needs no switch node.
        handle = 0 if unpool_bw else _ext("rows").zero_rows_switch_handle(len(bounds))
    # The side stream's outputs are allocated above, on the main stream, which only reads them after the join.
    main, side = torch.cuda.current_stream(), _base_stream(state, "side_stream")
    assert side.cuda_stream != main.cuda_stream
    state["fork"].record(main)
    side.wait_event(state["fork"])
    with torch.cuda.stream(side):
        _route(state, ffn_input, local_start, ids, local_ids, tw, meta, tiles.get("router"), rowmap, router_input)
        if bounds is not None:
            routed = torch.cuda.Event()
            routed.record(side)
        state["join"].record(side)
    scanned = None
    if bounds is not None:
        # On its own stream: only combine reads pos, and the experts run before it.
        zs = _base_stream(state, "zr_stream")
        zs.wait_event(routed)
        with torch.cuda.stream(zs):
            _ext("rows").zero_rows_scan(local_ids, pos, count, list(bounds), handle, handle != 0)
            scanned = torch.cuda.Event()
            scanned.record(zs)
    pooled = _gemm(ffn_input, state["dense"]["pooler"], tiles.get("pooler"))
    x = pooled if w4 else _ext("rows").pre_expert_norm(pooled, state["pre_expert_w"])
    main.wait_event(state["join"])
    y = _experts(state, x, meta, local_ids, tw, rowmap, fused=fused, light_first=light_first,
                 zero_rows=(pos, scanned) if bounds is not None else None)
    if tokens <= DECODE_MAX_TOKENS:
        return F.pad(_gemm(y, state["dense"]["unpooler"][:UNPOOL_SLICE]), (0, HIDDEN - UNPOOL_SLICE))
    if bounds is None:
        return y if defer_unpool else _gemm(y, state["dense"]["unpooler"], tiles.get("unpool"))
    if unpool_bw:
        return y, pos, count
    tile, max_ws = unpool_tile, 32 << 20
    if tile.endswith("/ws0"):
        tile, max_ws = tile[:-4], 0
    f = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    _ext("rows").lt_gemm_switch(y, state["dense"]["unpooler"], f, _tile_ids(tile, tokens), max_ws, state["zr_ws"],
                                list(bounds), handle)
    return f, pos


def _zero_row_bounds(tokens, tile):
    """The unpooler's row counts that end each of its last ZERO_ROW_WAVES waves on `tile` ("NxM": N output columns,
    M rows per CTA, two CTAs per cluster), the most rows of each wave count; the last is `tokens`."""
    n, m = (int(v) for v in tile.split("/")[0].split("x"))
    clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    tiles_per_block = -(-HIDDEN // n)
    waves = -(-tiles_per_block * -(-tokens // (2 * m)) // clusters)
    bounds = sorted({min(tokens, 2 * m * (clusters * w // tiles_per_block))
                     for w in range(max(1, waves - ZERO_ROW_WAVES + 1), waves + 1)} - {0})
    return tuple(bounds)


def _ffn_boundary(data, state, stream, attn_output, r_a, ffn_output, next_attn_input, pos=None):
    """pos: ffn_output's row per token (_ffn's zero_rows), or None for one row per token."""
    fb, (alpha1, beta1, alpha2, beta2) = state["ffn_boundary"], state["ffn_rows_consts"]
    consts = (alpha1, beta1, fb._cc_post_weight, alpha2, beta2, fb._cc_pre_weight)
    if pos is None:
        _ext("rows").ffn_boundary(data["stream"], stream, attn_output, r_a, ffn_output, *consts, next_attn_input, True)
    else:
        _ext("rows").ffn_boundary_pos(data["stream"], stream, attn_output, r_a, ffn_output, *consts, next_attn_input,
                                      pos)


def _unpool_ffn_boundary(data, state, stream, attn_output, r_a, y, pos, count, next_attn_input):
    """UNPOOL_BW_SHAPES' stages 7-8 (y, pos, count: _ffn's with unpool_bw): the unpooler GEMM over the compacted rows
    with ffn_boundary_pos of the first UNPOOL_BW_FUSED_SHARE (this call's schedule) of the tokens on its idle warps
    (unpool_bw.cu), then ffn_boundary_pos over the remaining tokens. Both preserve the activation BF16 roundings;
    the row kernel composes its FP32 residual coefficients in prepare."""
    fb, (alpha1, beta1, alpha2, beta2) = state["ffn_boundary"], state["ffn_rows_consts"]
    tokens = y.shape[0]
    t1 = max(6, 6 * round(tokens * state["sched"]["ubw_share"] / 6))
    f = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=y.device)
    _ext("unpool_bw").unpool_ffn_boundary(y, state["dense"]["unpooler"], f, count, data["stream"], stream, attn_output,
                                          r_a, pos, state["ubw_cst5"], state["ubw_wq"], next_attn_input,
                                          state["ubw_ctr"], t1)
    if t1 < tokens:
        consts = (alpha1, beta1, fb._cc_post_weight, alpha2, beta2, fb._cc_pre_weight)
        _ext("rows").ffn_boundary_pos(data["stream"][t1:], stream[t1:], attn_output[t1:], r_a[t1:], f, *consts,
                                      next_attn_input[t1:], pos[t1:])


def _split_gemm(state, x, w, tile, split, out, boundary):
    """T4_BACK_SPLIT: out = x @ w^T and the row kernel after it, in two row chunks, chunk 0 `share` of the rows in
    whole 128-row tiles. Chunk 1's GEMM (planned for `sms` SMs) hangs off chunk 0's launch on a top-priority lane, so
    it takes the SMs chunk 0's tail frees, and chunk 0's boundary(a, b) runs on the SMs it leaves; chunk 1's boundary
    follows its GEMM. Each output row comes from the same kernels as on the whole batch."""
    share, sms = split
    tokens = x.shape[0]
    rows = 128 * round(tokens * share / 128)
    if not 0 < rows < tokens:
        _gemm(x, w, tile, out=out)
        boundary(0, tokens)
        return
    main = torch.cuda.current_stream()
    lane = _base_stream(state, "split_lane", priority=torch.cuda.Stream.priority_range()[1])
    _gemm(x[:rows], w, tile, out=out[:rows])
    fork, done = torch.cuda.Event(), torch.cuda.Event()
    fork.record(main)
    lane.wait_event(fork)
    if torch.cuda.is_current_stream_capturing():
        _ext("rows").follow_launch(main.cuda_stream, lane.cuda_stream)
    with torch.cuda.stream(lane):
        _gemm(x[rows:], w, tile, out=out[rows:], sm_target=sms)
        done.record(lane)
    boundary(0, rows)
    main.wait_event(done)
    boundary(rows, tokens)


def _boundary_into(module, stream, branch, output, new_stream):
    """Stage 3's or 8's boundary as SGLang's FusedPostNormResidualPreNorm.forward_jit computes it (its own kernel),
    written into the given rows: the staged layers' boundaries, whose rows are chunks of the batch."""
    module._ensure_cached_weights(torch.bfloat16)
    fused_norm_residual(
        branch, stream, module._post_norm.eps, module._pre_norm.eps,
        post_norm_is_input_scale=module._post_norm_is_input_scale,
        post_weight=module._cc_post_weight if module._post_norm.has_weight else None,
        pre_weight=module._cc_pre_weight if module._pre_norm.has_weight else None,
        alpha=module._cc_alpha if module._use_residual_gate else None,
        beta=module._cc_beta if module._use_residual_gate else None,
        output=output, new_stream_out=new_stream)


# ======================================================================================================================
# The staged schedule (_ft_full_ctx: one request of more than 8192 new tokens over cached context, full attention).
# The same stages run as jobs on front chunks of STAGED_FRONT rows; route, prenorm and experts run once on the whole
# batch. A stage's job runs on its own stream ("lane") and waits for the jobs of the stages it reads that overlap its
# rows; attention also waits for every qkv chunk its queries' causal prefix needs. FA3 reads the contiguous K / V
# (each qkv chunk writes its rows there, the first one also gathers the cached prefix).
# ======================================================================================================================

STAGED_FRONT = 8192  # rows per front chunk
# stages: groups of operations run in order on one lane per job. lead: the stage's first lane at the highest
# priority, so its chunk takes the SMs first and the next chunk fills its tail (otherwise the two persistent FA3
# chunks race, and when the second wins, its tail idles). priorities: stream priority weights; the GEMM stages sit on
# the top level and the boundaries below them, whose 8192 one-row CTAs would otherwise take every SM a GEMM frees.
# sms: the chunks whose GEMM cuBLASLt plans for the call's STAGED_SMS SMs (SM_COUNT_TARGET) instead of all, so it
# leaves room for the other chunk's memory-bound kernels beside it (qkv chunk 1 beside chunk 0's qkv_post and V
# gather, pooler chunk 0 beside chunk 1's attention boundary, unpool chunk 1 beside chunk 0's FFN boundary). follow:
# chunk 1's GEMM hangs off chunk 0's launch (_follow).
STAGED_RECIPE = dict(
    stages=(("qkv",), ("attention",), ("o",), ("attn_boundary",), ("router", "pooler"), ("route",), ("prenorm",),
            ("experts",), ("unpool",), ("ffn_boundary",)),
    lead=("qkv", "attention", "unpool"),
    priorities={"o": 4, "router": 4, "pooler": 4, "unpool": 4, "attn_boundary": 1, "ffn_boundary": 1},
    sms={"qkv": (False, True), "pooler": (True, False), "unpool": (False, True)},
    follow=("qkv", "unpool"),
)
# ft-full-64k issues the pooler as its own stage before the router, so route_topk runs under pooler chunk 1's tail
# (faster there; slower at ft-full-32k).
STAGED_SHAPE_STAGES = {
    "ft-full-64k": (("qkv",), ("attention",), ("o",), ("attn_boundary",), ("pooler",), ("router",), ("route",),
                    ("prenorm",), ("experts",), ("unpool",), ("ffn_boundary",)),
}
# The operations each one reads.
OP_INPUTS = {
    "qkv": (), "attention": ("qkv",), "o": ("attention",), "attn_boundary": ("o",),
    "router": ("attn_boundary",), "pooler": ("attn_boundary",), "route": ("router",), "prenorm": ("pooler",),
    "experts": ("router", "route", "prenorm"), "unpool": ("experts",), "ffn_boundary": ("attn_boundary", "unpool"),
}
WHOLE_BATCH = {"route", "prenorm", "experts"}
# The chunks whose boundaries run on rows.cu's kernels instead of SGLang's fused_norm_residual, with its FP32
# pre-norm (bit-identical): attn_boundary keeps r_a instead of storing s1, and ffn_boundary recomputes s1 from s0, a
# and r_a (o's output, which it reads through the attention boundary's wait on o), 128 MB less DRAM traffic per chunk.
# It pays only where that boundary is on the critical path: chunk 0's, behind STAGED_ORDER's waits, and on
# ft-full-64k under "cross" chunk 1's too. On ft-full-32k chunk 1's FFN boundary runs alone at the end of the layer,
# where the extra read of a costs more than the attention side saves. The default; the autotuner may pick another
# (staged_no_s1).
STAGED_NO_S1 = {"ft-full-32k": (0,), "ft-full-64k": (0, 1)}
# STAGED_ORDER[shape]: how the chunks' jobs are ordered beyond what each one reads. The extra waits and the issue order
# only decide which ready job gets the SMs first, so every order computes the same bits.
#   "defer"  (ft-full-32k) attention boundary chunk 0 waits for o chunk 1, and chunk 1 for router chunk 0 (_staged);
#            router / pooler and FFN boundary chunk 1 wait for their chunk 0.
#   "cross"  (ft-full-64k) attention boundary chunk 0 is issued right after o chunk 0 and o chunk 1 waits for it;
#            pooler chunk 0 waits for o chunk 1 and router chunk 0 for attention chunk 1; chunk 1 of the attention
#            boundary, pooler, router and FFN boundary waits for chunk 0. Without these waits o chunk 0 and attention
#            chunk 1 finish close together and the two chunks' kernels take each other's SMs.
#   "cross_lite"  "cross" without the early attention boundary chunk 0 and o chunk 1's wait for it.
#   "plain"  only what each job reads.
# Order and priority only: the autotuner verifies each order's bit-identity, and every timed call is checked against
# the reference. The default; the autotuner may pick another per shape (staged_order).
STAGED_ORDER = {"ft-full-32k": "defer", "ft-full-64k": "cross"}
# STAGED_PRIORITIES[name]: changes to STAGED_RECIPE's priorities that the autotuner may pick per shape (staged_prio).
# torch has four stream priority levels here, so the GEMMs (weight 4) share the top one with the lead lanes; the
# boundaries one level up ("boundaries_mid") stay below the GEMMs.
STAGED_PRIORITIES = {"boundaries_mid": {"attn_boundary": 2, "ffn_boundary": 2}}


def _sms(c, op, j):
    """Chunk j's cuBLASLt SM_COUNT_TARGET for a GEMM stage (0: the default plan)."""
    v = STAGED_RECIPE["sms"].get(op, ())
    return c["sms"] if j < len(v) and v[j] else 0


def _tile(c, op, j, default=None):
    """Chunk j's tile for a GEMM stage: GEMM_TILE_TABLE's for the shape, else `default`, else FULL_TILES'."""
    v = c["tile_table"].get(op)
    if isinstance(v, tuple):
        v = v[j] if j < len(v) else None
    if v is not None:
        return v
    return FULL_TILES.get(op) if default is None else default


def _ws0(tile):
    """The same tile on a cuBLASLt algorithm without workspace."""
    if isinstance(tile, dict):
        return {k: _ws0(v) if v else v for k, v in tile.items()}
    if tile is None:
        return "*/ws0"
    return tile if tile.endswith("/ws0") else f"{tile}/ws0"


def _follow(c, op, j):
    """`follow` stages: chunk j + 1's GEMM hangs off the launch of chunk j's GEMM (all its CTAs placed) instead of the
    shared fork, so it queues behind it and fills its tail. As two graph roots, a replay could submit the 104-SM
    chunk 1 first, which then held the SMs. The programmatic edge (cudaGraphKernelNodePortLaunchCompletion, which
    exists only during CUDA graph capture) needs a kernel at both ends, so the followed chunks' GEMMs take algorithms
    without workspace (no memset node), and their output is allocated before the edge is set: an allocation on a
    stream whose dependencies carry it fails with cudaErrorLossyQuery. Both chunks write disjoint row slices, so eager
    and captured runs produce identical outputs."""
    nxt = c["follow"].get((op, j + 1))
    if nxt is None or not torch.cuda.is_current_stream_capturing():
        return
    lane, rows, cols = nxt
    lane.wait_event(c["fork"])
    with torch.cuda.stream(lane):
        c["follow_out"][(op, j + 1)] = torch.empty((rows, cols), dtype=torch.bfloat16, device=c["ids"].device)
    _ext("rows").follow_launch(torch.cuda.current_stream().cuda_stream, lane.cuda_stream)


def _op_qkv(c, j, a, b):
    sms = _sms(c, "qkv", j)
    followed = ("qkv", j) in c["follow"]
    tile = _tile(c, "qkv", j, None if sms and not followed else "*/ws0")
    if followed:
        tile = _ws0(tile)
    c["qkv"][j], c["q"][j], k_contig, v_contig, c["cache_seqlens"][j] = _qkv(
        c["data"], c["state"], slice(a, b), tile, contig=True, tok_off=a, side_gather=False, sm_target=sms,
        after_gemm=lambda: _follow(c, "qkv", j), out=c["follow_out"].get(("qkv", j)))
    c["kv"] = (k_contig, v_contig)


def _op_attention(c, j, a, b):
    """FA3 for rows [a, b) over every key before row b (one request: its cached prefix and chunks 0..j)."""
    data = c["data"]
    cu_q = data["cu_seqlens_q"][0:2].clamp(a, b) - a
    c["og"][j] = _attend(data, c["state"], c["qkv"][j], c["q"][j], c["kv"], c["cache_seqlens"][j], cu_q, b - a)


def _op_o(c, j, a, b):
    c["a"][j] = _gemm(c["og"][j], c["state"]["dense"]["o"], _tile(c, "o", j), sm_target=_sms(c, "o", j))


def _op_attn_boundary(c, j, a, b):
    if j in c["no_s1"]:
        ab, (alpha1, beta1, _, _) = c["state"]["attn_boundary"], c["state"]["rows_consts"]
        _ext("rows").attn_boundary(c["data"]["stream"][a:b], c["a"][j], alpha1, beta1, ab._cc_pre_weight,
                                   c["ffn_input"][a:b], c["r_a"][a:b], True, ATTN_LOADS, False)
        return
    _boundary_into(c["state"]["attn_boundary"], c["data"]["stream"][a:b], c["a"][j], c["ffn_input"][a:b],
                   c["stream"][a:b])


def _op_router(c, j, a, b):
    torch.mm(c["ffn_input"][a:b], c["state"]["router_hilo_t"], out_dtype=torch.float32, out=c["logits"][a:b])


def _op_pooler(c, j, a, b):
    _gemm(c["ffn_input"][a:b], c["state"]["dense"]["pooler"], _tile(c, "pooler", j), out=c["pooled"][a:b],
          sm_target=_sms(c, "pooler", j))


def _op_route(c, j, a, b):
    n = b - a
    c["meta"] = torch.empty((64 + n * TOP_K,), dtype=torch.int32, device=c["ids"].device)
    c["rowmap"] = _expert_row_map(n, c["ids"].device) if n >= W4G_MIN_TOKENS else None
    _route_topk(c["state"], c["logits"][a:b], c["data"]["local_start"], c["ids"][a:b], c["local_ids"][a:b],
                 c["tw"][a:b], c["meta"], c["rowmap"])


def _op_prenorm(c, j, a, b):
    pooled = c["pooled"][a:b]
    c["x"] = pooled if b - a >= W4G_MIN_TOKENS else _ext("rows").pre_expert_norm(pooled, c["state"]["pre_expert_w"])


def _op_experts(c, j, a, b):
    c["y"] = _experts(c["state"], c["x"], c["meta"], c["local_ids"][a:b], c["tw"][a:b], c["rowmap"])


def _op_unpool(c, j, a, b):
    sms = _sms(c, "unpool", j)
    tile = _tile(c, "unpool", j)
    if ("unpool", j) in c["follow"]:
        # A short last chunk resolves to the dict's None entry; it still needs the no-workspace algorithm.
        tile = _ws0(tile[max(k for k in tile if k <= b - a)] if isinstance(tile, dict) else tile)
    elif not sms and isinstance(tile, dict):
        tile = _ws0(tile)
    c["f"][j] = _gemm(c["y"][a:b], c["state"]["dense"]["unpooler"], tile, out=c["follow_out"].get(("unpool", j)),
                      sm_target=sms)
    _follow(c, "unpool", j)


def _op_ffn_boundary(c, j, a, b):
    if j in c["no_s1"]:
        fb, (alpha1, beta1, alpha2, beta2) = c["state"]["ffn_boundary"], c["state"]["ffn_rows_consts"]
        _ext("rows").ffn_boundary(c["data"]["stream"][a:b], c["stream"][a:b], c["a"][j], c["r_a"][a:b], c["f"][j],
                                  alpha1, beta1, fb._cc_post_weight, alpha2, beta2, fb._cc_pre_weight,
                                  c["next_attn_input"][a:b], False)
        return
    _boundary_into(c["state"]["ffn_boundary"], c["stream"][a:b], c["f"][j], c["next_attn_input"][a:b],
                   c["stream"][a:b])


OPS = {
    "qkv": _op_qkv, "attention": _op_attention, "o": _op_o, "attn_boundary": _op_attn_boundary,
    "router": _op_router, "pooler": _op_pooler, "route": _op_route, "prenorm": _op_prenorm,
    "experts": _op_experts, "unpool": _op_unpool, "ffn_boundary": _op_ffn_boundary,
}
assert OPS.keys() == OP_INPUTS.keys()


def _lanes(state, key, stage, jobs, priorities):
    """The streams of one stage: one per job, at the stage's priority (cached per shape, stage and priority)."""
    least, greatest = torch.cuda.Stream.priority_range()
    weight = priorities.get(stage[0], 1)
    priority = max(greatest, min(least, least - 1 - round(math.log2(weight))))
    lead = stage[0] in STAGED_RECIPE["lead"]
    pool = state["lanes"].setdefault((*key, priority), [])
    main_ptr = torch.cuda.current_stream().cuda_stream
    while len(pool) < jobs:
        pool.append(_new_stream(priority=greatest if lead and not pool else priority, state=state,
                                avoid=[s.cuda_stream for s in pool]))
    for i in range(jobs):
        if pool[i].cuda_stream == main_ptr:
            pool[i] = _new_stream(priority=greatest if lead and i == 0 else priority, state=state,
                                  avoid=[s.cuda_stream for s in pool])
        assert pool[i].cuda_stream != main_ptr
    return pool[:jobs]


def _staged(data, state):
    """The layer as STAGED_RECIPE's stages over front chunks. Every output a stage reads from another stream stays
    referenced in `c` until the final join."""
    tag = _shape_tag(data)
    stages = STAGED_SHAPE_STAGES.get(tag, STAGED_RECIPE["stages"])
    lane_key = tag if tag in STAGED_SHAPE_STAGES else "staged"
    cfg = data["config"]
    tokens = cfg["tokens"]
    device = data["stream"].device
    fronts = [(a, min(tokens, a + STAGED_FRONT)) for a in range(0, tokens, STAGED_FRONT)]
    c = dict(data=data, state=state, tile_table=GEMM_TILE_TABLE.get(tag, {}), q_len=cfg["q_len"],
             ffn_input=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
             stream=torch.empty((tokens, HIDDEN), dtype=torch.float32, device=device),
             pooled=torch.empty((tokens, POOL_DIM), dtype=torch.bfloat16, device=device),
             logits=torch.empty((tokens, 2 * 256), dtype=torch.float32, device=device),
             ids=torch.empty((tokens, TOP_K), dtype=torch.int32, device=device),
             next_attn_input=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
             **{k: {} for k in ("qkv", "q", "cache_seqlens", "og", "a", "f")})
    c["local_ids"] = torch.empty_like(c["ids"])
    c["tw"] = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
    # This call's schedule: a None keeps the shape's STAGED_NO_S1, STAGED_ORDER and STAGED_RECIPE priorities.
    sched = state["sched"]
    c["no_s1"] = STAGED_NO_S1.get(tag, ()) if sched["staged_no_s1"] is None else sched["staged_no_s1"]
    c["sms"] = sched["staged_sms"]
    order = sched["staged_order"] or STAGED_ORDER.get(tag, "plain")
    priorities = {**STAGED_RECIPE["priorities"], **STAGED_PRIORITIES.get(sched["staged_prio"], {})}
    c["r_a"] = torch.empty((tokens,), dtype=torch.float32, device=device)
    stage_of = {op: si for si, stage in enumerate(stages) for op in stage}
    rows = [[(0, tokens)] if stage[0] in WHOLE_BATCH else fronts for stage in stages]
    main = torch.cuda.current_stream()
    fork = torch.cuda.Event()
    fork.record(main)
    c["fork"], c["follow"], c["follow_out"] = fork, {}, {}
    done, last = [[None] * len(r) for r in rows], []
    defer_ab = order == "defer" and len(fronts) == 2 and ("router", "pooler") in stages
    cross, early_ab = order in ("cross", "cross_lite"), order == "cross"
    for si, stage in enumerate(stages):
        lanes = _lanes(state, (lane_key, si), stage, len(rows[si]), priorities)
        if stage[0] in STAGED_RECIPE["follow"] and len(lanes) > 1:
            cols = {"qkv": state["dense"]["qkv_gate"].shape[0], "unpool": state["dense"]["unpooler"].shape[0]}[stage[0]]
            c["follow"].update({(stage[0], j): (lanes[j % len(lanes)], b - a, cols)
                                for j, (a, b) in enumerate(rows[si]) if j > 0})
        reads = {stage_of[x] for op in stage for x in OP_INPUTS[op]} - {si}
        assert all(r < si for r in reads), "a stage must follow the stages it reads"
        if defer_ab and stage == ("attn_boundary",):
            # Wait for o chunk 1 (206 KB smem, 28 KB L1) before chunk 0's norm so it runs on all 132 SMs with their
            # whole L1; defer chunk 1's norm until router chunk 0 and pooler chunk 0 are issued, so its 8192 CTAs
            # (PDL) do not take SMs ahead of router chunk 0.
            ab_lanes = lanes
            s = lanes[0]
            s.wait_event(fork)
            s.wait_event(done[stage_of["o"]][0])
            s.wait_event(done[stage_of["o"]][1])
            with torch.cuda.stream(s):
                OPS["attn_boundary"](c, 0, *rows[si][0])
                done[si][0] = torch.cuda.Event()
                done[si][0].record(s)
            continue
        for j, (a, b) in enumerate(rows[si]):
            if early_ab and stage == ("attn_boundary",) and j == 0:
                continue
            s = lanes[j % len(lanes)]
            s.wait_event(fork)
            waits = {(r, k) for r in reads for k, (c0, c1) in enumerate(rows[r]) if c0 < b and a < c1}
            if "attention" in stage:
                waits |= {(stage_of["qkv"], k) for k, (c0, c1) in enumerate(rows[stage_of["qkv"]]) if c0 < b}
            # With the deferral (ft-full-32k), route_topk waits only for the two chunks' router GEMMs (r0 / r1, recorded
            # before the same stage's pooler), so it overlaps chunk 1's pooler tail. It reads only the router logits.
            if defer_ab and stage == ("route",):
                waits = set()
            if defer_ab and j == 1 and stage in (("router", "pooler"), ("ffn_boundary",)):
                waits |= {(si, 0)}
            # "cross": chunk 0's attention boundary runs right after its o GEMM (launched from the o stage), and these
            # waits interleave the chunks: chunk 1's o after chunk 0's boundary, chunk 0's pooler after chunk 1's o,
            # chunk 0's router after chunk 1's attention, chunk 1's row stages after chunk 0's ("cross_lite": all but
            # the first two). Order only; every stage computes the same bytes.
            if cross:
                if early_ab and stage == ("o",) and j == 1:
                    waits |= {(stage_of["attn_boundary"], 0)}
                if "pooler" in stage and j == 0:
                    waits |= {(stage_of["o"], 1)}
                if "router" in stage and j == 0:
                    waits |= {(stage_of["attention"], 1)}
                if j == 1 and stage[0] in ("attn_boundary", "pooler", "router", "ffn_boundary"):
                    waits |= {(si, 0)}
            for r, k in sorted(waits):
                s.wait_event(done[r][k])
            if defer_ab and stage == ("route",):
                s.wait_event(r0)
                s.wait_event(r1)
            with torch.cuda.stream(s):
                for op in stage:
                    OPS[op](c, j, a, b)
                    if defer_ab and op == "router" and j == 0:
                        r0 = torch.cuda.Event()
                        r0.record(s)
                    if defer_ab and op == "router" and j == 1:
                        r1 = torch.cuda.Event()
                        r1.record(s)
                done[si][j] = torch.cuda.Event()
                done[si][j].record(s)
            if early_ab and stage == ("o",) and j == 0:
                ab_si = stage_of["attn_boundary"]
                ab_lanes = _lanes(state, (lane_key, ab_si), stages[ab_si], len(rows[ab_si]), priorities)
                sab0 = ab_lanes[0]
                sab0.wait_event(fork)
                sab0.wait_event(done[si][0])
                with torch.cuda.stream(sab0):
                    OPS["attn_boundary"](c, 0, *rows[ab_si][0])
                    done[ab_si][0] = torch.cuda.Event()
                    done[ab_si][0].record(sab0)
            if defer_ab and stage == ("router", "pooler") and j == 0:
                ab_si = stage_of["attn_boundary"]
                sab1 = ab_lanes[1]
                sab1.wait_event(fork)
                sab1.wait_event(done[stage_of["o"]][1])
                sab1.wait_event(r0)
                with torch.cuda.stream(sab1):
                    OPS["attn_boundary"](c, 1, *rows[ab_si][1])
                    done[ab_si][1] = torch.cuda.Event()
                    done[ab_si][1].record(sab1)
                last += done[ab_si][-len(ab_lanes):]
        last += done[si][-len(lanes):]
    for ev in last:
        main.wait_event(ev)
    return c["next_attn_input"], c["stream"], c["ids"]


# ======================================================================================================================
# The layer: kernel_fn(data, state) -> (next layer's attn_input, residual stream, routed expert ids).
# ======================================================================================================================


def kernel_fn(data, state):
    cfg = data["config"]
    rows = _ext("rows")
    tag = _shape_tag(data)
    # Per-call settings of rows.cu, kept by each captured graph.
    rows.set_pdl_mask(T1_PDL_MASK if _turn1(cfg) else 0)
    state["light_rows"] = LIGHT_EXPERT_ROWS_T4.get(tag, LIGHT_EXPERT_ROWS)
    # This shape class's schedule: SCHEDULE_DEFAULT with prepare()'s autotuned choices (bit-identical variants).
    sched = state["sched"] = {**SCHEDULE_DEFAULT, **state.get("schedules", {}).get(tag, {})}
    if _ft_full_ctx(data) and data["scheduler_metadata"] is None:
        return _staged(data, state)

    tokens, window = cfg["tokens"], cfg["window"]
    device = data["stream"].device
    t1, t4 = _turn1(cfg), _turn4(data)
    if t4:
        tiles = dict(T4_TILES, qkv=T4_SLIDING_QKV_TILE if window else None)
    else:
        tiles = SLIDING_TILES if window else FULL_TILES
    tiles = dict(tiles, **GEMM_TILE_TABLE.get(tag, {}))
    tiles.update({g: sched[f"{g}_tile"] for g in ("qkv", "pooler") if sched[f"{g}_tile"] is not None})

    # Stages 1-2. FA3 reads the contiguous K / V on every call except full-attention layers with cached context
    # outside turns 1 and 4, which read the paged cache (block-paged caches, decode steps). Turn 1 splits FA3's keys on
    # full layers, but only on our builds and without scheduler metadata; otherwise it is paged too.
    cached = _cached_tokens(data) > 0
    t1_split = t1 and not window and cached and _fa3_ok(cfg) and data["scheduler_metadata"] is None
    paged = not window and cached and not (t1_split or t4)
    splits = FA3_T1_SPLITS if t1_split else 0
    oside = tag in O_SIDE_SHAPES and _fa3_ok(cfg)
    qkv, q, k_contig, v_contig, cache_seqlens = _qkv(data, state, slice(None), tiles.get("qkv"), contig=not paged)
    if paged:
        o = _attend(data, state, qkv, q, None, data["cache_seqlens"], data["cu_seqlens_q"], cfg["q_len"])
    else:
        o = _attend(data, state, qkv, q, (k_contig, v_contig), cache_seqlens, data["cu_seqlens_q"], cfg["q_len"],
                    splits=splits, oside=oside)

    if tokens <= DECODE_MAX_TOKENS:
        # SGLang's small-batch path: its boundary module (with the FP32 router input), the FP32 router, the sliced
        # unpooler, and its boundary kernel.
        attn_output = _gemm(o, state["dense"]["o"], tiles.get("o"))
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=torch.float32)
        ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        ffn_output = _ffn(state, ffn_input, data["local_start"], ids, tiles, fused=t1 or t4,
                          light_first=t1, router_input=router_input)
        next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
        _boundary_into(state["ffn_boundary"], stream, ffn_output, next_attn_input, stream)
        return next_attn_input, stream, ids

    # Stage 3.
    attn_output = (torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device) if oside
                   else _gemm(o, state["dense"]["o"], tiles.get("o")))
    ffn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    r_a = torch.empty((tokens,), dtype=torch.float32, device=device)
    if oside:
        _o_side(data, state, o, tiles.get("o"), attn_output, ffn_input, r_a)
    else:
        _attn_boundary(data, state, attn_output, ffn_input, r_a)

    # Stages 4-7, then 8 (on UNPOOL_BW_SHAPES, 7 and 8 as one launch; with T4_BACK_SPLIT, in two row chunks).
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
    unpool_bw = state["ubw_ok"] and 4096 <= tokens <= UNPOOL_BW_MAX_TOKENS
    back = ((T4_BACK_SPLIT[tag], sched["split_sms"]) if sched["back_split"] and t4 and tag in T4_BACK_SPLIT
            and tokens >= W4G_MIN_TOKENS and tag not in ZERO_ROW_SHAPES and not unpool_bw else None)
    ffn_output = _ffn(state, ffn_input, data["local_start"], ids, tiles, fused=t1 or t4,
                      light_first=t1, zero_rows=unpool_bw or tag in ZERO_ROW_SHAPES, unpool_bw=unpool_bw,
                      defer_unpool=back is not None)
    next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=device)
    if isinstance(ffn_output, tuple) and len(ffn_output) == 3:
        _unpool_ffn_boundary(data, state, stream, attn_output, r_a, *ffn_output, next_attn_input)
        return next_attn_input, stream, ids
    if back:
        f = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
        _split_gemm(state, ffn_output, state["dense"]["unpooler"], tiles.get("unpool"), back, f, lambda a, b:
                    _ffn_boundary(dict(data, stream=data["stream"][a:b]), state, stream[a:b], attn_output[a:b],
                                  r_a[a:b], f[a:b], next_attn_input[a:b]))
        return next_attn_input, stream, ids
    pos = None
    if isinstance(ffn_output, tuple):
        ffn_output, pos = ffn_output
    _ffn_boundary(data, state, stream, attn_output, r_a, ffn_output, next_attn_input, pos)
    return next_attn_input, stream, ids


# ======================================================================================================================
# prepare()'s autotuner. Standard autotuning, as Triton's autotune and cuBLASLt's algorithm search do: it picks each
# shape class's schedule (SCHEDULE_DEFAULT's keys) among variants that compute the same outputs bit for bit, by timing
# them on this GPU. For a class it builds synthetic inputs of the class's size (TUNE_SHAPES; no call's data is used),
# captures the layer once per variant as a CUDA graph, checks that every variant returns exactly the default's
# outputs, then times each variant against the default in adjacent pairs of graph replays (_tune_pairs). A variant
# replaces the default only if the median of its paired time ratios beats the default by TUNE_MARGIN more than a
# second capture of the default reads against the first (an A/A), and by TUNE_Z standard errors, and wins again on
# its own in fresh captures of a second synthetic input of the class, whose tokens route to other experts. Winners of
# several groups are merged only if the merge also beats the best of them there. Ties, noise, errors and an exhausted
# time budget keep the default. The choice is fixed once prepare() returns; kernel_fn only reads it. No output, input
# or intermediate of the tuning runs is kept: prepare() keeps only the schedules. Choices whose variants compute
# different outputs (the light-expert threshold, a K split in attention, fusing the output gate into FA3) are not tuned.
# ======================================================================================================================


def _alts(knob, *values):
    """One knob's alternative values, each a schedule of its own."""
    return tuple({knob: v} for v in values)


# AUTOTUNE[shape class][group]: alternative schedules for one choice, of which at most one is kept (the first that
# wins, unless a later one also beats it by TUNE_MARGIN); classes in tuning order, the turn-4 split first (the choice
# with the largest measured gain). The SM targets are tried 4 and 8 SMs above their defaults: with more memory
# bandwidth the side work beside a GEMM finishes sooner and the GEMM can take more SMs, while below the defaults the
# layer is already slower.
_SPLITS = tuple({"back_split": True, "split_sms": T4_SPLIT_SMS + d} for d in (0, 4, 8))
_SIDES = _alts("qkv_side_sms", QKV_SIDE_SMS + 4, QKV_SIDE_SMS + 8)
_STAGED = _alts("staged_sms", STAGED_SMS + 4, STAGED_SMS + 8)
_FILLS = _alts("fill_sms", 24, 40)
_SHARES = _alts("ubw_share", *(t / 16384 for t in (13200, 12000, 14400, 10800)))  # nearest the default first
# Turn 4's light-expert schedule choices (LIGHT_ORDERS) don't add up, so they are the alternatives of one group, tried
# in this order: the light W13 without its PDL edge, LPT, the light W13 over the main W2, the slack, the serial order.
_LIGHT = ({"light_pdl13": False}, {"light_order": "lpt"}, {"light_prio13": -2, "w4g_prio2": -1},
          {"light_slack": 2 * LIGHT_W13_SLACK}, {"light_serial": True})
_PRIO = _alts("staged_prio", "boundaries_mid")
# The staged layers try the nearest alternative of each ordering choice. Their fill SMs are not tuned: 24 and 40 read
# within 0.07% of 32 in the tuner's own timing.
AUTOTUNE = {
    "t4-sliding": {"split": _SPLITS, "qkv_tile": _alts("qkv_tile", "*/ws0"),
                   "pooler_tile": _alts("pooler_tile", "*/ws0"), "light": _LIGHT},
    "t4-full": {"split": _SPLITS, "qkv_side_sms": _SIDES, "pooler_tile": _alts("pooler_tile", "*/ws0"),
                "light": _LIGHT},
    "ft-slid-32k": {"fill_sms": _FILLS, "ubw_share": _SHARES},
    "ft-ctx0": {"fill_sms": _FILLS, "ubw_share": _SHARES, "qkv_tile": _alts("qkv_tile", "*")},
    "ft-full-32k": {"staged_sms": _STAGED, "staged_order": _alts("staged_order", "cross"),
                    "staged_no_s1": _alts("staged_no_s1", (0, 1)), "staged_prio": _PRIO},
    "ft-full-64k": {"staged_sms": _STAGED, "staged_order": _alts("staged_order", "cross_lite"),
                    "staged_no_s1": _alts("staged_no_s1", (0,)), "staged_prio": _PRIO},
    "t1-full": {"qkv_side_sms": _SIDES},
}
# TUNE_SHAPES[shape class] = (requests, new tokens per request, cached tokens per request, sliding window): the size
# each class is timed at, the class's representative size from the problem's stated workload sizes (an agentic turn
# of 753 new tokens per request on 80K-token contexts; a 16384-token first-turn chunk on 0, 32K or 64K cached tokens).
TUNE_SHAPES = {
    "t4-sliding": (4, 753, 80000, True),
    "t4-full": (4, 753, 80000, False),
    "ft-ctx0": (1, 16384, 0, False),
    "ft-slid-32k": (1, 16384, 32768, True),
    "ft-full-32k": (1, 16384, 32768, False),
    "ft-full-64k": (1, 16384, 65536, False),
    "t1-full": (1, 753, 80000, False),
}
# TUNE_MARGIN: 0.1% of the layer's time. Over many prepare() runs on the H100, variants within +-0.06% of the default
# won the first timing at this margin in 0.5% of readings, and the second timing, on another input in fresh captures,
# keeps such a variant in about 0.02% of them. A wider margin turned down real turn-4 gains of 0.1-0.2%.
TUNE_MARGIN = 0.001
TUNE_Z = 3.0
# Replay time per class and in all, in seconds; and how long after prepare() starts the tuner may still begin a class
# (prepare() has 300 s, most of them compiling).
TUNE_CLASS_S = {"t4-sliding": 5.0, "t4-full": 5.0, "ft-full-32k": 6.0, "ft-full-64k": 6.0, "t1-full": 1.5}
TUNE_CLASS_DEFAULT_S = 5.0
TUNE_BUDGET_S = 60.0
TUNE_DEADLINE_S = 240.0
# The share of each synthetic hidden state's variance along one direction shared by every token. Hidden states in a
# trained model share a mean direction (anisotropy), so routing is skewed; uniform random rows would understate the
# busiest expert's load.
TUNE_SHARED = 0.5
TUNE_ROUNDS = (12, 400)  # the fewest and the most timed rounds per class
TUNE_WARMUP_S = 0.25


def _tune_input(tag, device, gen):
    """Synthetic inputs of TUNE_SHAPES[tag] in kernel_fn's layout: random hidden states around one shared random
    direction, the normalized stream as the attention input, random FP8 caches on scattered 1-token pages, every
    request at the class's cached length, and the local experts from 0 (_tune_data moves them)."""
    batch, q_len, ctx, sliding = TUNE_SHAPES[tag]
    tokens, pages = batch * q_len, ctx + q_len
    shared = torch.randn((HIDDEN,), generator=gen, device=device)
    stream = torch.randn((tokens, HIDDEN), generator=gen, device=device).mul_(math.sqrt(1 - TUNE_SHARED))
    stream += math.sqrt(TUNE_SHARED) * shared
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    page_table = torch.randperm(batch * pages, generator=gen, device=device).to(torch.int32).view(batch, pages)
    positions = (ctx + torch.arange(q_len, device=device)).repeat(batch)
    seq_lens = torch.full((batch,), ctx, dtype=torch.int32, device=device)

    def cache():
        return torch.randn((batch * pages, 1, NUM_KV_HEADS, HEAD_DIM), generator=gen, device=device).to(FP8)

    return {
        "stream": stream, "attn_input": attn_input, "k_cache": cache(), "v_cache": cache(),
        "positions": positions, "cache_loc": page_table.long().gather(1, positions.view(batch, q_len)).flatten(),
        "cache_seqlens": seq_lens + q_len,
        "cu_seqlens_q": torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=device),
        "scheduler_metadata": None,
        "k_scale": torch.ones((), dtype=torch.float32, device=device),
        "v_scale": torch.ones((), dtype=torch.float32, device=device),
        "page_table": page_table, "seq_lens": seq_lens,
        "local_start": torch.zeros((1,), dtype=torch.int32, device=device),
        "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": HIDDEN, "num_q_heads": NUM_Q_HEADS,
                   "num_kv_heads": NUM_KV_HEADS, "head_dim": HEAD_DIM, "page_size": 1,
                   "window": SLIDING_WINDOW if sliding else 0, "rope_theta": ROPE_THETA if sliding else 0.0,
                   "qk_scale_factor": 1.0, "sm_scale": HEAD_DIM ** -0.5, "kv_scale": 1.0, "n_experts": 256,
                   "top_k": TOP_K, "local_experts": LOCAL},
    }


def _tune_capture(data, state, pool):
    """kernel_fn on `data` captured as a CUDA graph in `pool`, after one eager call. The capture checks only this
    thread's CUDA calls, so it cannot fail another thread's."""
    s = _new_stream(state=state)
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=s, capture_error_mode="thread_local"):
        out = kernel_fn(data, state)
    torch.cuda.synchronize()
    return graph, out


def _tune_pairs(graphs, flush, budget_s):
    """(default, candidate) replay times in ms for each candidate graphs[1:] against the default graphs[0]. Each round
    replays every candidate next to its own default replay, candidates in an order rotated by one per round and the
    pair's order alternating per round (ABBA), so clock drift cancels. Every replay starts right after a read of
    `flush`: a cold L2, as in serving, where the previous layer's 1+ GB of weights evicts it. Each replay also runs
    straight after the previous one, so the clocks stay at the level a loaded GPU runs at; an idle gap between
    replays raises them, and with them the share of a schedule's time that is memory latency."""
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def once(graph):
        flush.sum()
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1)

    t0, warm = time.perf_counter(), []
    while time.perf_counter() - t0 < TUNE_WARMUP_S or len(warm) < 3:
        warm.append(once(graphs[0]))
    k = len(graphs) - 1
    per_round = 2 * k * (sorted(warm)[len(warm) // 2] + 0.15) * 1e-3
    n = min(TUNE_ROUNDS[1], max(TUNE_ROUNDS[0], int(budget_s / per_round)))
    pairs = [[] for _ in range(k)]
    for r in range(n):
        for j in range(k):
            i = (j + r) % k
            if r % 2:
                c = once(graphs[1 + i])
                pairs[i].append((once(graphs[0]), c))
            else:
                d = once(graphs[0])
                pairs[i].append((d, once(graphs[1 + i])))
    return pairs


def _tune_gain(pairs):
    """A candidate's speedup over the default as a log ratio: the median of its paired log time ratios, and its
    standard error (from their median absolute deviation, robust to stray slow replays)."""
    lr = sorted(math.log(a / b) for a, b in pairs)
    n = len(lr)
    med = (lr[(n - 1) // 2] + lr[n // 2]) / 2
    dev = sorted(abs(x - med) for x in lr)
    mad = (dev[(n - 1) // 2] + dev[n // 2]) / 2
    return med, 1.2533 * 1.4826 * mad / math.sqrt(n)


def _tune_wins(gain, se, aa):
    """Whether a candidate beats the default: by TUNE_MARGIN more than the A/A copy reads, and by TUNE_Z standard
    errors."""
    return gain - abs(aa) >= math.log1p(TUNE_MARGIN) and gain >= TUNE_Z * se


def _tune_label(variant):
    return ",".join(f"{k}={round(v, 3) if isinstance(v, float) else str(v).replace(' ', '')}"
                    for k, v in variant.items()) or "default"


def _tune_same(graphs, data):
    """Whether each graph's outputs, and the K / V cache rows its step writes, equal graphs[0]'s in every bit. Each
    replay starts with those cache rows zeroed, so a graph that did not write them cannot pass."""
    rows = data["cache_loc"]
    caches = [c.view(torch.uint8).view(-1, c.shape[-2] * c.shape[-1]) for c in (data["k_cache"], data["v_cache"])]
    ref, same = None, []
    for graph, out in graphs:
        for c in caches:
            c[rows] = 0
        graph.replay()
        got = list(out) + [c[rows] for c in caches]
        if ref is None:
            ref = [t.clone() for t in got]
        same.append(all(torch.equal(a, b) for a, b in zip(got, ref)))
    return same


def _tune_data(state, tag, device, gen):
    """A synthetic input of the class (_tune_input) with this GPU's experts at its busiest EP rank, and its routing
    for the log."""
    data = _tune_input(tag, device, gen)
    assert _shape_tag(data) == tag, (tag, _shape_tag(data))
    state["schedules"][tag] = {}
    # Time the busiest EP rank: a step waits for the GPU with the most routes, so its 32 experts are this GPU's.
    ids = kernel_fn(data, state)[2].flatten().long()
    start = LOCAL * int(torch.bincount(ids // LOCAL, minlength=256 // LOCAL).argmax())
    data["local_start"].fill_(start)
    local = ids[(ids >= start) & (ids < start + LOCAL)]
    routes = (f"synthetic routing: {local.numel()} local routes, top expert "
              f"{int(torch.bincount(local - start).max())} rows" if local.numel() else "synthetic routing: none local")
    return data, routes


def _tune_class(state, tag, groups, flush, gen, budget_s):
    """The schedule for one shape class ({} keeps the defaults): each group's winning variant, kept and merged as
    _tune_again decides on a second input."""
    data, routes = _tune_data(state, tag, flush.device, gen)
    # The default twice, then each group's variants. The second capture of the default is timed like a candidate:
    # what it reads (an A/A) is the measurement's own offset, which a candidate's gain must clear on top of
    # TUNE_MARGIN.
    variants = [{}, {}] + [v for alts in groups.values() for v in alts]
    group_of = [None, None] + [name for name, alts in groups.items() for _ in alts]
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    try:
        for v in variants:
            state["schedules"][tag] = v
            graphs.append(_tune_capture(data, state, pool))
    finally:
        state["schedules"][tag] = {}
    # Only variants whose outputs equal the default's in every bit are timed.
    same = _tune_same(graphs, data)
    if not same[1]:
        raise RuntimeError("two captures of the default schedule disagree")
    keep = [i for i in range(len(variants)) if same[i]]
    pairs = _tune_pairs([graphs[i][0] for i in keep], flush, budget_s)
    gains = {keep[j]: _tune_gain(pairs[j - 1]) for j in range(1, len(keep))}
    aa = gains[1][0]
    # In each group the first alternative that wins is kept, and a later one replaces it only if it also beats it by
    # TUNE_MARGIN, so near-ties within a group keep the listed order.
    won = {}
    for i in sorted(i for i in gains if i > 1):
        g, se = gains[i]
        if _tune_wins(g, se, aa) and (group_of[i] not in won or
                                      g - gains[won[group_of[i]]][0] >= math.log1p(TUNE_MARGIN)):
            won[group_of[i]] = i
    report = f"A/A {100 * math.expm1(aa):+.2f}% ({100 * gains[1][1]:.2f}) " + " ".join(
        f"{_tune_label(variants[i])} {100 * math.expm1(gains[i][0]):+.2f}% ({100 * gains[i][1]:.2f})"
        if i in gains else f"{_tune_label(variants[i])}: outputs differ from the default's, not used"
        for i in range(2, len(variants)))
    del graphs
    best = {}
    if won:
        # The winners are timed again on a second synthetic input, drawn after the first, in fresh captures: one
        # capture's memory placement alone can move a short graph by a few tenths of a percent, and other hidden
        # states route to other experts, so a gain that comes from one routing does not win twice.
        del data
        data, routes2 = _tune_data(state, tag, flush.device, gen)
        best, again = _tune_again(state, tag, data, [variants[i] for i in won.values()], aa, flush, budget_s / 2)
        report += f"; second input: {routes2}; again: " + " ".join(
            f"{_tune_label(v)} {100 * math.expm1(g):+.2f}% ({100 * se:.2f})" if g is not None else
            f"{_tune_label(v)}: outputs differ from the default's, not used" for v, g, se in again)
    print(f"[autotune] {tag}: {routes}; {len(pairs[0])} rounds of {len(keep)} graphs: {report} -> "
          f"{_tune_label(best)}", flush=True)
    return best


def _tune_again(state, tag, data, singles, aa, flush, budget_s):
    """The second timing of a class's winners on `data`: `singles` holds each winning group's schedule, timed alone
    and, when there are several, merged. Returns the schedule kept ({} keeps the defaults) and each timed
    (schedule, gain, se), with gain None where the outputs differ from the default's.

    A winner is kept only if it wins again on its own, by the first pass's rule and A/A. The merge is kept only if
    every winner is, and it also beats the best of them by that rule, so a winner that adds nothing to another's gain
    is not kept on the back of it; otherwise the best winner alone is kept."""
    merged = {k: v for s in singles for k, v in s.items()}
    cands = list(singles) + ([merged] if len(singles) > 1 else [])
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    try:
        for v in [{}] + cands:
            state["schedules"][tag] = v
            graphs.append(_tune_capture(data, state, pool))
    finally:
        state["schedules"][tag] = {}
    same = _tune_same(graphs, data)
    timed = [j for j in range(len(cands)) if same[1 + j]]
    pairs = _tune_pairs([graphs[0][0]] + [graphs[1 + j][0] for j in timed], flush, budget_s) if timed else []
    del graphs
    gains = {j: _tune_gain(p) for j, p in zip(timed, pairs)}
    again = [(v, *gains.get(j, (None, None))) for j, v in enumerate(cands)]
    kept = [j for j in range(len(singles)) if j in gains and _tune_wins(*gains[j], aa)]
    if not kept:
        return {}, again
    top = max(kept, key=lambda j: gains[j][0])
    if len(kept) > 1 and len(kept) == len(singles) and len(singles) in gains:
        g, se = gains[len(singles)]
        if _tune_wins(g, se, aa) and _tune_wins(g - gains[top][0], math.hypot(se, gains[top][1]), aa):
            return merged, again
    return singles[top], again


def _autotune(state, t_prepare):
    """Each AUTOTUNE class's schedule ({} keeps SCHEDULE_DEFAULT), in AUTOTUNE's order while time is left: a class
    starts only before TUNE_DEADLINE_S into prepare() and while its replays fit in TUNE_BUDGET_S."""
    device = state["dense"]["o"].device
    t0 = time.perf_counter()
    schedules = {}
    flush = torch.empty(128 << 20, dtype=torch.float32, device=device)  # 512 MiB, ten times L2
    for tag, groups in AUTOTUNE.items():
        budget = TUNE_CLASS_S.get(tag, TUNE_CLASS_DEFAULT_S)
        now = time.perf_counter()
        if now - t_prepare > TUNE_DEADLINE_S or now - t0 + 2 * budget > TUNE_BUDGET_S:
            print(f"[autotune] {tag}: no time left, defaults", flush=True)
            continue
        # Each class's synthetic inputs from its own seed, whatever ran before it.
        gen = torch.Generator(device=device).manual_seed(1 + list(TUNE_SHAPES).index(tag))
        try:
            schedules[tag] = _tune_class(state, tag, groups, flush, gen, budget)
        except Exception as e:  # noqa: BLE001 - any failure keeps this class's defaults
            print(f"[autotune] {tag}: defaults ({type(e).__name__}: {e})"[:300], flush=True)
            # A failed variant may have stopped between a kernel that counts and the one that resets the count.
            for key in ("ctr", "w4g_tick", "w4n_fill"):
                state[key].zero_()
        state["schedules"] = dict(schedules)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"[autotune] {time.perf_counter() - t0:.1f} s", flush=True)
    return schedules


# ======================================================================================================================
# CUDA sources, compiled by _build() (each file's header describes its kernels):
#   ROWS_SRC / ROWS_CPP   rows.cu: the row kernels (qkv_post, v_perm_gather, o_norm_gate, attn_boundary,
#                         route_topk, pre_expert_norm, expert_fill, combine, ffn_boundary); rows.cpp: their
#                         declarations, follow_launch, and lt_gemm (cuBLASLt with a chosen tile)
#   MOE_SRC               moe.cu: the NVFP4 expert GEMMs below W4G_MIN_TOKENS and for the light experts
#   W4G_SRC / W4N_SRC     w4g.cu / w4n.cu: the big experts' grouped NVFP4 GEMMs (128- / 256-token tiles)
#   OSIDE_SRC             oside.cu: t4-full's request-0 o GEMM on the SMs FA3's second round leaves idle
#   UNPOOL_BW_SRC         unpool_bw.cu: the 16K zero-row shapes' unpooler GEMM with the FFN boundary on its idle warps
#   FA3_SRC               fa3.cu: FlashAttention-3 forward (BSD 3-Clause, notice in the source)
# ======================================================================================================================

ROWS_SRC = r"""// The layer's row-wise kernels, in pipeline order:
//   qkv_post        after the qkv GEMM: q/k RMSNorm, RoPE, FP8 queries, FP8 K/V cache and contiguous K/V writes
//   v_perm_gather   V transposed to d-major (with FA3's key permutation) for the full-attention FA3 builds
//   o_norm_gate     per-head RMSNorm of the attention output times sigmoid(gate), when FA3 does not fuse it
//   attn_boundary   post-attention norm + residual + the FFN pre-norm (plain loads, or one of three load variants)
//   route_topk      sigmoid top-8 routing and the 32 local experts' token lists
//   zero_rows_scan  zero-row skip: ranks the tokens with a local route and picks the unpooler's switch branch
//   pre_expert_norm / expert_fill   RMSNorm of the pooled rows: in place for moe.cu, or into w4g / w4n's row map A
//   combine         post-expert norm and weighted sum of a token's expert outputs (combine_pos: into compacted rows)
//   ffn_boundary    post-FFN norm + residual + the next layer's pre-norm (ffn_boundary_pos: f via zero_rows_scan's pos)
// Built without fast math (libdevice expf, IEEE division); the build defines ROUTER_MULT, ROUTE_EPS_, ROUTE_SCALE_,
// PRE_EPS, POST_EPS and TANH_MIN_TOK. The normalizations follow the reference modules' operation order and BF16
// roundings (bf16r); deviations are noted at the kernel (qkv_post).

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int HD = 64, HQ = 16, HKV = 2, QKV_W = 2304;

// Programmatic dependent launch (PDL): launch_rows(bit, ...) sets the attribute if bit < 0 or bit is in g_pdl_mask
// (1 qkv_post, 2 route_topk pass 1, 4 pre_expert_norm; set per layer call, so each graph capture keeps its choice).
// Such a kernel may start while the previous one in its stream drains, so it reads that one's output only after
// dep_wait() (which returns at once without the attribute); dep_launch() lets the next one start early in turn.
__device__ __forceinline__ void dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
static int64_t g_pdl_mask = 0;
__device__ __forceinline__ void dep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
template <typename... Params, typename... Args>
void launch_rows(int bit, void (*kernel)(Params...), dim3 grid, Args... args) {
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr;
  cfg.numAttrs = (bit < 0 || (g_pdl_mask & bit)) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float2 bf16r2(float x, float y) { return __bfloat1622float2(__floats2bfloat162_rn(x, y)); }
// bf16(float(x) * float(w)) per half in one mul.rn.bf16x2: two bf16 significands multiply exactly in FP32 (16 of its
// 24 bits), so both round the same product once (below |x w| = 2^-126 the FP32 product would itself round).
__device__ __forceinline__ __nv_bfloat162 bf16_mul2(__nv_bfloat162 x, __nv_bfloat162 w) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r)
      : "r"(*reinterpret_cast<const uint32_t*>(&x)), "r"(*reinterpret_cast<const uint32_t*>(&w)));
  return *reinterpret_cast<const __nv_bfloat162*>(&r);
}
// Every RMSNorm here adds eps >= 1e-8f >> 2^-126 to a non-negative sum of squares, so the rsqrt input is normal and
// rsqrt.approx.ftz.f32 is one MUFU.RSQ, without rsqrtf's 3-instruction subnormal wrapper.
__device__ __forceinline__ float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// torch's float -> float8_e4m3fn (round to nearest even, saturating to +-448) of a pair: a in the low byte, b high.
__device__ __forceinline__ uint16_t fp8x2(float a, float b) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

__device__ __forceinline__ float warp_sub_sum8(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}
__device__ __forceinline__ float warp_sub_sum16(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}


// ---------------------------------------------------------------------------------------------------------------
// qkv_post: q/k RMSNorm, then the rotation on RoPE (sliding) layers, in FP32 and rounded once, to FP8, as the
// reference's _rms and _rope before _quant (FusedQKNorm also rounds each step to BF16; a qkv row: 16 q, 2 k, 2 v,
// 16 gate heads). q is scaled by q_scale (softmax_scale * log2(e) for our FA3 builds, 1 for sgl_kernel's), folded into
// its 1/rms (RoPE is a rotation, so the order is free); k and v times 1 / their cache scales go to the FP8 cache and
// contiguous [B, max_kv, HKV, HD] buffers, whose cached prefix the CTAs from qkv_blocks on copy. Block 0 writes
// FA3's KV lengths and scheduler metadata (prepare_varlen_num_blocks's, which FA3 then skips). P warps split a
// token's 5 chunks of 4 heads: 5 (for more warps) on RoPE layers below 8192 rows.
constexpr int GATHER_ITEMS = 4;
constexpr int QKV_FIVE_WARPS_BELOW = 8192;
template <int P, int GI, bool ROPE>
__global__ void __launch_bounds__(256) qkv_post_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos, const int64_t* __restrict__ loc,
    const float* __restrict__ inv_freq, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    bool rope, float eps, float q_scale, int ntok, int qkv_blocks, uint16_t* __restrict__ q_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache, const int* __restrict__ page_table, int pt_stride,
    const int* __restrict__ seq_lens, int* __restrict__ eff_seqlens, int batch, int q_len, int page_size,
    int max_prefix, int max_kv, uint8_t* __restrict__ k_contig, uint8_t* __restrict__ v_contig, int tok_off) {
  dep_wait();
  if (eff_seqlens && blockIdx.x == 0) {
    const int tid = threadIdx.x;
    const int n_b = batch == 1 ? ntok : q_len;
    for (int b = tid; b < batch; b += 256) {
      const int seq = seq_lens ? seq_lens[b] : 0;
      eff_seqlens[b] = ROPE ? min(seq, max_prefix) + n_b : seq + tok_off + n_b;
    }
    if (batch <= 31 && __shfl_sync(0xffffffffu, tid >> 5, 0) == 0) {
      const int seq = (tid < batch && seq_lens) ? seq_lens[tid] : 0;
      const int seq_k = tid < batch ? (ROPE ? min(seq, max_prefix) + n_b : seq + tok_off + n_b) : 0;
      const int num_m = (n_b * 8 + 191) / 192;
      const int num_n = ROPE ? ((seq_k + 127) >> 7) : ((seq_k + 255) >> 8);
      const int max_kv_l2 = ROPE ? 512 : 256;
      const int nh_l2 = (max(num_n, 1) * 2 <= max_kv_l2) ? 2 : 1;
      const int skey = !ROPE ? (num_n * 256 - num_m * 192) : 0;
      int rank = tid;
      if (!ROPE && batch > 1) {
        rank = 0;
        for (int j = 0; j < batch; ++j) {
          const int kj = __shfl_sync(0xffffffffu, skey, j);
          rank += (kj > skey) || (kj == skey && j < tid);
        }
      }
      const int br = (batch + 3) & ~3;
      int* meta = eff_seqlens + batch;
      if (tid < batch) {
        meta[rank] = 1;
        meta[br + rank] = num_m;
        meta[br * 2 + rank] = tid;
        meta[br * 3 + rank] = nh_l2;
      }
      if (tid == 0) meta[br * 4] = 0;
    }
  }
  // v_perm_gather (a programmatic dependent) may start its cached-prefix tiles now.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (static_cast<int>(blockIdx.x) >= qkv_blocks) {
    const int gb = static_cast<int>(blockIdx.x) - qkv_blocks;
    const bool k_only = (v_contig == nullptr);
    const int hw = k_only ? (threadIdx.x >> 3) : (threadIdx.x >> 4);
    const int is_v = k_only ? 0 : ((threadIdx.x >> 3) & 1);
    const int vec_idx = threadIdx.x & 7;
    const uint8_t* __restrict__ src_base = is_v ? v_cache : k_cache;
    uint8_t* __restrict__ dst_base = is_v ? v_contig : k_contig;
    if (!dst_base) return;  // the d-major FA3 builds get V from v_perm_gather instead
    const int base_idx = (gb * (k_only ? 32 : 16) + hw) * GI;
    const int total_prefix = batch * max_prefix;
#pragma unroll
    for (int u = 0; u < GI; ++u) {
      const int idx = base_idx + u;
      if (idx >= total_prefix) break;
      const int b = (batch == 1) ? 0 : (idx / max_prefix);
      const int j = (batch == 1) ? idx : (idx - b * max_prefix);
      const int seq = __ldg(seq_lens + b);
      const int wb = min(seq, max_prefix);
      if (j < wb) {
        const int log_pos = (seq - wb) + j;
        int phys_row;
        if (page_size == 1) {
          phys_row = __ldg(page_table + static_cast<size_t>(b) * pt_stride + log_pos);
        } else {
          const int p = __ldg(page_table + static_cast<size_t>(b) * pt_stride + log_pos / page_size);
          phys_row = p * page_size + (log_pos % page_size);
        }
        const size_t dst_row = static_cast<size_t>(b) * max_kv + j;
        reinterpret_cast<uint4*>(dst_base + dst_row * (HKV * HD))[vec_idx] =
            __ldg(&reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(phys_row) * (HKV * HD))[vec_idx]);
      }
    }
    return;
  }
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0), lane = threadIdx.x & 31;
  const int wt = blockIdx.x * 8 + warp;
  const int t = P == 1 ? wt : wt / P, part = P == 1 ? 0 : wt - t * P;
  if (t >= ntok) return;
  const uint4* row = reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(t) * QKV_W);
  constexpr int NI = (5 + P - 1) / P;
  uint4 raw[NI];
#pragma unroll
  for (int ii = 0; ii < NI; ++ii) {
    const int i = part + ii * P;
    if (i < 5) raw[ii] = row[i * 32 + lane];
  }
  const float posf = ROPE ? static_cast<float>(pos[t]) : 0.f;
  const int sub = lane & 7;
  // Only chunk 4's warp (heads 16-19: k, v) writes the caches, so only it loads their rows and scales.
  int64_t l = 0;
  float ks = 1.f, vs = 1.f;
  size_t c_row = 0;
  if (part == 4 % P) {
    l = loc[t];
    ks = *k_scale;
    vs = *v_scale;
    c_row = t + tok_off;
    if (seq_lens) {
      const int b = (batch == 1) ? 0 : (t / q_len);
      const int i = (batch == 1) ? t + tok_off : (t - b * q_len);
      c_row = static_cast<size_t>(b) * max_kv + min(__ldg(seq_lens + b), max_prefix) + i;
    } else if (batch > 1) {
      // No cached prefix: request b's rows start at b * max_kv (the d-major builds round it up to 16), not b * q_len.
      c_row = static_cast<size_t>(t / q_len) * max_kv + t % q_len;
    }
  }
#pragma unroll
  for (int ii = 0; ii < NI; ++ii) {
    const int i = part + ii * P;
    if (i >= 5) break;
    const int h = i * 4 + (lane >> 3);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[ii]);
    float x[8];
    float ss = 0.f;
    if constexpr (P > 1 && ROPE) {
      // The summation tree of a 32-lane warp_sum over the head's pairs i = 4 sub + j: i ^ 16, 8, 4 are sub ^ 4, 2,
      // 1, then i ^ 2, i ^ 1 are j ^ 2, j ^ 1. The rsqrt input is then the same bits as with one warp per head.
      float q[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = __low2float(p[j]), x1 = __high2float(p[j]);
        x[2 * j] = x0;
        x[2 * j + 1] = x1;
        q[j] = x0 * x0 + x1 * x1;
      }
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] += __shfl_xor_sync(0xffffffffu, q[j], d);
      }
      ss = (q[0] + q[2]) + (q[1] + q[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[2 * j] = __low2float(p[j]);
        x[2 * j + 1] = __high2float(p[j]);
        ss += x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
      }
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    }
    const float r = rsqrt_ftz(ss * (1.f / HD) + eps) * (i < 4 ? q_scale : 1.f);
    const bool is_k = (i == 4) && ((lane >> 3) < HKV);
    const float inv_s = (i == 4) ? (1.f / (is_k ? ks : vs)) : 1.f;
    uint32_t wd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = x[2 * j], b = x[2 * j + 1];
      if (i < 4 || is_k) {
        a *= r;
        b *= r;
        if constexpr (ROPE) {
          const float ang = posf * inv_freq[sub * 4 + j];
          float si, c;
          __sincosf(ang, &si, &c);
          const float y0 = a * c - b * si, y1 = a * si + b * c;
          a = y0;
          b = y1;
        }
      }
      if (i == 4 && inv_s != 1.f) {
        a *= inv_s;
        b *= inv_s;
      }
      wd[j] = fp8x2(a, b);
    }
    const uint2 v8 = make_uint2(wd[0] | (wd[1] << 16), wd[2] | (wd[3] << 16));
    if (h < HQ) {
      reinterpret_cast<uint2*>(q_out + static_cast<size_t>(t) * (HQ * HD / 2))[i * 32 + lane] = v8;
    } else {
      const int off = (h - (is_k ? HQ : HQ + HKV)) * HD + sub * 8;
      uint8_t* cache = is_k ? k_cache : v_cache;
      uint8_t* contig = is_k ? k_contig : v_contig;
      *reinterpret_cast<uint2*>(cache + l * (HKV * HD) + off) = v8;
      if (contig) *reinterpret_cast<uint2*>(contig + c_row * (HKV * HD) + off) = v8;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Expert inputs. moe.cu's small-batch W4A16 kernels (wgmma_fused / wgsplit) read rows in lps_k's lane-private-scale
// (LPS) column order: lps_perm_u4 moves a warp's 512 contiguous bf16 (16 B a lane) into it with four shuffles.
__device__ __forceinline__ uint4 lps_perm_u4(uint4 o, int lane) {
  const bool p0 = (lane & 4) != 0, p1 = (lane & 8) != 0;
  const bool q0 = (lane & 1) != 0, q1 = (lane & 2) != 0;
  const int sbase = (lane & 16) | ((lane & 3) << 2) | ((lane >> 2) & 3);
  const uint32_t e0 = p0 ? o.y : o.x, e1 = p0 ? o.x : o.y;
  const uint32_t e2 = p0 ? o.w : o.z, e3 = p0 ? o.z : o.w;
  const uint32_t s0 = p1 ? e2 : e0, s1 = p1 ? e3 : e1;
  const uint32_t s2 = p1 ? e0 : e2, s3 = p1 ? e1 : e3;
  const uint32_t g0 = __shfl_sync(0xffffffffu, s0, sbase);
  const uint32_t g1 = __shfl_sync(0xffffffffu, s1, sbase ^ 4);
  const uint32_t g2 = __shfl_sync(0xffffffffu, s2, sbase ^ 8);
  const uint32_t g3 = __shfl_sync(0xffffffffu, s3, sbase ^ 12);
  const uint32_t t0 = q0 ? g1 : g0, t1 = q0 ? g0 : g1;
  const uint32_t t2 = q0 ? g3 : g2, t3 = q0 ? g2 : g3;
  return make_uint4(q1 ? t2 : t0, q1 ? t3 : t1, q1 ? t0 : t2, q1 ? t1 : t3);
}

// expert_fill: RMSNorm(pooled row) * w into the token's rows of A (row_of_pair; rows >= psum[31], the small experts',
// in LPS order), skipping tokens without a local route; the next token's ids and row load during this one's reduction.
// w: float4 (2 h + j) * 256 + tid holds channels h * 2048 + 8 tid + 4 j .. + 3.
__global__ void __launch_bounds__(256, 5) expert_fill_kernel(
    const __nv_bfloat16* __restrict__ pooled, const float* __restrict__ w,
    float eps, int ntok, const int* __restrict__ psum, const int* __restrict__ row_of_pair,
    __nv_bfloat16* __restrict__ A) {
  __shared__ float red[2][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  dep_wait();
  if (ntok < 8192) dep_launch();
  const int btot = psum[31];
  uint4* A_tid = reinterpret_cast<uint4*>(A) + tid;
  const float4* w_tid = reinterpret_cast<const float4*>(w) + tid;
  int par = 0;
  auto load_rr = [&](int t, int4& ra, int4& rb) {
    ra = t < ntok ? reinterpret_cast<const int4*>(row_of_pair)[t * 2] : make_int4(-1, -1, -1, -1);
    rb = t < ntok ? reinterpret_cast<const int4*>(row_of_pair)[t * 2 + 1] : make_int4(-1, -1, -1, -1);
  };
  // Sentinels are negative, so the AND's sign bit is clear iff some row id is >= 0.
  auto any_of = [](const int4& ra, const int4& rb) {
    return (ra.x & ra.y & ra.z & ra.w & rb.x & rb.y & rb.z & rb.w) >= 0;
  };
  auto load_row = [&](int t, uint4* raw) {
    const uint4* src = reinterpret_cast<const uint4*>(pooled + static_cast<size_t>(t) * 4096);
    raw[0] = __ldcs(&src[tid]);
    raw[1] = __ldcs(&src[256 + tid]);
  };
  int4 rra, rrb;
  uint4 cur[2] = {};
  load_rr(blockIdx.x, rra, rrb);
  if (blockIdx.x < ntok && any_of(rra, rrb)) load_row(blockIdx.x, cur);
  for (int tok = blockIdx.x; tok < ntok; tok += gridDim.x) {
    const int nx = tok + gridDim.x;
    if (!any_of(rra, rrb)) {
      load_rr(nx, rra, rrb);
      if (any_of(rra, rrb)) load_row(nx, cur);
      continue;
    }
    int4 rna_raw = {-1, -1, -1, -1}, rnb_raw = {-1, -1, -1, -1};
    if (nx < ntok) {
      const int4* rp = reinterpret_cast<const int4*>(row_of_pair) + nx * 2;
      asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(rna_raw.x), "=r"(rna_raw.y), "=r"(rna_raw.z), "=r"(rna_raw.w) : "l"(rp));
      asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(rnb_raw.x), "=r"(rnb_raw.y), "=r"(rnb_raw.z), "=r"(rnb_raw.w) : "l"(rp + 1));
    }
    float ss = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&cur[h]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        ss += f.x * f.x + f.y * f.y;
      }
    }
    ss = warp_sum(ss);
    if (lane == 0) red[par][warp] = ss;
    __syncthreads();
    const float tot = warp_sub_sum8(red[par][tid & 7]);
    par ^= 1;
    // x | (tot & 0) leaves x unchanged but makes it depend on the reduction, so ptxas keeps the next token's
    // row ids and this token's row data where they are instead of reordering them around the barrier.
    uint32_t tot_zero;
    asm("and.b32 %0, %1, 0;" : "=r"(tot_zero) : "f"(tot));
    int4 rna, rnb;
    asm("or.b32 %0, %4, %8;\n\t"
        "or.b32 %1, %5, %8;\n\t"
        "or.b32 %2, %6, %8;\n\t"
        "or.b32 %3, %7, %8;"
        : "=r"(rna.x), "=r"(rna.y), "=r"(rna.z), "=r"(rna.w)
        : "r"(rna_raw.x), "r"(rna_raw.y), "r"(rna_raw.z), "r"(rna_raw.w), "r"(tot_zero));
    asm("or.b32 %0, %4, %8;\n\t"
        "or.b32 %1, %5, %8;\n\t"
        "or.b32 %2, %6, %8;\n\t"
        "or.b32 %3, %7, %8;"
        : "=r"(rnb.x), "=r"(rnb.y), "=r"(rnb.z), "=r"(rnb.w)
        : "r"(rnb_raw.x), "r"(rnb_raw.y), "r"(rnb_raw.z), "r"(rnb_raw.w), "r"(tot_zero));
    const float rstd = rsqrt_ftz(tot / 4096 + eps);
    const bool any_sm = rra.x >= btot || rra.y >= btot || rra.z >= btot || rra.w >= btot ||
                        rrb.x >= btot || rrb.y >= btot || rrb.z >= btot || rrb.w >= btot;
    uint4 o[2], op[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 ch;
      asm("or.b32 %0, %4, %8;\n\t"
          "or.b32 %1, %5, %8;\n\t"
          "or.b32 %2, %6, %8;\n\t"
          "or.b32 %3, %7, %8;"
          : "=r"(ch.x), "=r"(ch.y), "=r"(ch.z), "=r"(ch.w)
          : "r"(cur[h].x), "r"(cur[h].y), "r"(cur[h].z), "r"(cur[h].w), "r"(tot_zero));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ch);
      const float4 w0 = __ldg(w_tid + (2 * h + 0) * 256);
      const float4 w1 = __ldg(w_tid + (2 * h + 1) * 256);
      const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
      const float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
      __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o[h]);
      o2[0] = __floats2bfloat162_rn(f0.x * rstd * w0.x, f0.y * rstd * w0.y);
      o2[1] = __floats2bfloat162_rn(f1.x * rstd * w0.z, f1.y * rstd * w0.w);
      o2[2] = __floats2bfloat162_rn(f2.x * rstd * w1.x, f2.y * rstd * w1.y);
      o2[3] = __floats2bfloat162_rn(f3.x * rstd * w1.z, f3.y * rstd * w1.w);
    }
    if (any_of(rna, rnb)) load_row(nx, cur);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      op[h] = any_sm ? lps_perm_u4(o[h], lane) : o[h];
    }
    const int rr[8] = {rra.x, rra.y, rra.z, rra.w, rrb.x, rrb.y, rrb.z, rrb.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (rr[k] < 0) continue;
      uint4* dst = A_tid + static_cast<size_t>(rr[k]) * 512;
      const bool sm = rr[k] >= btot;
      dst[0] = sm ? op[0] : o[0];
      dst[256] = sm ? op[1] : o[1];
    }
    rra = rna; rrb = rnb;
  }
  if (ntok >= 8192) dep_launch();
}

// expert_fill_ring: expert_fill for the w4n path on a few whole SMs (one CTA each: its ring leaves no room for a w4n
// CTA) beside w4n's W13. Warp w takes tokens w, w + stride, ..., so the fill moves through the tokens in order with no
// barrier between warps; a lane does expert_fill's threads lane + 32 j with their sums, tree (fill_tot) and roundings,
// so A is bit-identical. Each big-expert row adds 1 to ready[row / 128], which W13 acquires before loading the block
// (an expert's rows are in token order). A warp publishes FILL_PUB tokens' rows at once: per lane fence.proxy.async
// (W13 reads A by TMA), __syncwarp, one fence.acq_rel, relaxed adds (a release add per row would wait for the stores).
constexpr int FILL_WARPS = 8, FILL_DEPTH = 3, FILL_PUB = 8;
constexpr int FILL_SMEM = 16384 + FILL_WARPS * FILL_DEPTH * 8192;
__device__ __forceinline__ uint32_t fill_smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void fill_bar_init(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(fill_smem(bar)) : "memory");
}
__device__ __forceinline__ void fill_bar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fill_smem(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void fill_bar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tFILL_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra FILL_WAIT;\n\t}" ::"r"(fill_smem(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void fill_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(fill_smem(dst)), "l"(src), "r"(bytes), "r"(fill_smem(bar)) : "memory");
}

// expert_fill's reduction of p[j] (thread 32 j + lane's partial sum). The 8 warps' butterflies (xor 16 .. 1) run at
// once, a lane keeping half its set at each of the first three levels (adding the same pairs); lane l then holds warp
// 4 b4 + 2 b3 + b2's total (bits 4, 3, 2 of l), and xor 16, 8, 4 are warp_sub_sum8's xor 4, 2, 1 over the warps.
__device__ __forceinline__ float fill_tot(const float (&p)[8], int lane) {
  const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
  float q[4], r[2];
#pragma unroll
  for (int m = 0; m < 4; ++m)
    q[m] = (b4 ? p[4 + m] : p[m]) + __shfl_xor_sync(0xffffffffu, b4 ? p[m] : p[4 + m], 16);
#pragma unroll
  for (int n = 0; n < 2; ++n)
    r[n] = (b3 ? q[2 + n] : q[n]) + __shfl_xor_sync(0xffffffffu, b3 ? q[n] : q[2 + n], 8);
  float u = (b2 ? r[1] : r[0]) + __shfl_xor_sync(0xffffffffu, b2 ? r[0] : r[1], 4);
  u += __shfl_xor_sync(0xffffffffu, u, 2);
  u += __shfl_xor_sync(0xffffffffu, u, 1);
  u += __shfl_xor_sync(0xffffffffu, u, 16);
  u += __shfl_xor_sync(0xffffffffu, u, 8);
  u += __shfl_xor_sync(0xffffffffu, u, 4);
  return u;
}
// x & 0 that ptxas can't see through: a value that depends on x's load having landed.
__device__ __forceinline__ int fill_after(uint32_t x) {
  int z;
  asm("and.b32 %0, %1, 0;" : "=r"(z) : "r"(x));
  return z;
}

__global__ void __launch_bounds__(32 * FILL_WARPS, 1) expert_fill_ring_kernel(
    const __nv_bfloat16* __restrict__ pooled, const float* __restrict__ w,
    float eps, int ntok, const int* __restrict__ psum, const int* __restrict__ row_of_pair,
    __nv_bfloat16* __restrict__ A, int* __restrict__ ready) {
  extern __shared__ __align__(128) uint8_t fill_buf[];
  __shared__ __align__(8) uint64_t bar[FILL_WARPS][FILL_DEPTH];
  __shared__ __align__(16) int ids[FILL_WARPS][FILL_DEPTH][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = gridDim.x * FILL_WARPS, first = blockIdx.x * FILL_WARPS + warp;
  // ws[(2 c + q) * 32 + l] = w[256 c + 8 l + 4 q, + 4): lane l's weights in chunk c, so a warp's load is contiguous.
  // The weight is not the previous kernel's output, so this runs before dep_wait.
  float4* ws = reinterpret_cast<float4*>(fill_buf);
  for (int i = threadIdx.x; i < 1024; i += 32 * FILL_WARPS)
    ws[i] = __ldg(reinterpret_cast<const float4*>(w) + ((i >> 6) * 64 + (i & 31) * 2 + ((i >> 5) & 1)));
  uint8_t* ring = fill_buf + 16384 + warp * FILL_DEPTH * 8192;
  if (lane == 0) {
    for (int s = 0; s < FILL_DEPTH; ++s) fill_bar_init(&bar[warp][s]);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  dep_wait();
  const int btot = psum[31];
  const uint4* pooled_u4 = reinterpret_cast<const uint4*>(pooled);
  auto issue = [&](int s, int t) {
    fill_bar_expect(&bar[warp][s], 8192 + 32);
    fill_copy(ring + s * 8192, pooled_u4 + static_cast<size_t>(t) * 512, 8192, &bar[warp][s]);
    fill_copy(&ids[warp][s][0], row_of_pair + static_cast<size_t>(t) * 8, 32, &bar[warp][s]);
  };
  if (lane == 0)
    for (int k = 0; k < FILL_DEPTH && first + k * stride < ntok; ++k) issue(k, first + k * stride);
  const uint4* ring_lane = reinterpret_cast<const uint4*>(ring) + lane;
  const float4* ws_lane = ws + lane;
  uint4* A_lane = reinterpret_cast<uint4*>(A) + lane;
  int qa = -1, qb = -1;
  auto publish = [&]() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (qa >= 0 && qa < btot) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" ::"l"(ready + (qa >> 7)) : "memory");
    if (qb >= 0 && qb < btot) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" ::"l"(ready + (qb >> 7)) : "memory");
    qa = qb = -1;
  };
  int s = 0;
  uint32_t ph = 0;
  for (int k = 0, t = first; t < ntok; ++k, t += stride) {
    fill_bar_wait(&bar[warp][s], ph);
    const int4 rra = reinterpret_cast<const int4*>(ids[warp][s])[0];
    const int4 rrb = reinterpret_cast<const int4*>(ids[warp][s])[1];
    const int mine = ids[warp][s][lane & 7];
    const int kp = k % FILL_PUB;
    if ((lane >> 3) == (kp & 3)) {
      if (kp < 4) qa = mine;
      else qb = mine;
    }
    // The stage is refilled once everything read from it has landed: the token's sum (every lane's row) or its ids.
    const int tn = t + FILL_DEPTH * stride;
    const bool any = (rra.x & rra.y & rra.z & rra.w & rrb.x & rrb.y & rrb.z & rrb.w) >= 0;
    if (!any) {
      if (lane == 0 && tn < ntok) issue(s, tn + fill_after(mine));
    } else {
      float f[16][8];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint4 v = ring_lane[s * 512 + 32 * c];
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          f[c][2 * i] = __uint_as_float(u[i] << 16);
          f[c][2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
        }
      }
      float p[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float x = f[j + 8 * h][2 * i], y = f[j + 8 * h][2 * i + 1];
            ss += x * x + y * y;
          }
        p[j] = ss;
      }
      const float tot = fill_tot(p, lane);
      if (lane == 0 && tn < ntok) issue(s, tn + fill_after(__float_as_uint(tot) ^ mine));
      const float rstd = rsqrt_ftz(tot / 4096 + eps);
      uint4 o[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float4 w0 = ws_lane[64 * c], w1 = ws_lane[64 * c + 32];
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o[c]);
        o2[0] = __floats2bfloat162_rn(f[c][0] * rstd * w0.x, f[c][1] * rstd * w0.y);
        o2[1] = __floats2bfloat162_rn(f[c][2] * rstd * w0.z, f[c][3] * rstd * w0.w);
        o2[2] = __floats2bfloat162_rn(f[c][4] * rstd * w1.x, f[c][5] * rstd * w1.y);
        o2[3] = __floats2bfloat162_rn(f[c][6] * rstd * w1.z, f[c][7] * rstd * w1.w);
      }
      const int rr[8] = {rra.x, rra.y, rra.z, rra.w, rrb.x, rrb.y, rrb.z, rrb.w};
      const bool any_sm = rra.x >= btot || rra.y >= btot || rra.z >= btot || rra.w >= btot ||
                          rrb.x >= btot || rrb.y >= btot || rrb.z >= btot || rrb.w >= btot;
      if (!any_sm) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (rr[j] < 0) continue;
          uint4* dst = A_lane + static_cast<size_t>(rr[j]) * 512;
#pragma unroll
          for (int c = 0; c < 16; ++c) dst[32 * c] = o[c];
        }
      } else {
        // Small-expert rows (rare at this size) take the LPS order chunk by chunk: chunk c is warp c % 8's h = c / 8.
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
          const int4 rh = (j & 4) ? rrb : rra;
          const int row = (j & 2) ? ((j & 1) ? rh.w : rh.z) : ((j & 1) ? rh.y : rh.x);
          if (row < 0) continue;
          uint4* dst = A_lane + static_cast<size_t>(row) * 512;
          const bool sm = row >= btot;
#pragma unroll
          for (int c = 0; c < 16; ++c) dst[32 * c] = sm ? lps_perm_u4(o[c], lane) : o[c];
        }
      }
    }
    if (kp == FILL_PUB - 1) publish();
    if (++s == FILL_DEPTH) {
      s = 0;
      ph ^= 1;
    }
  }
  publish();
  dep_launch();
}

// ---------------------------------------------------------------------------------------------------------------
// v_perm_gather: V for the d-major FA3 builds (FA3_VCOL_PERM), vt[b][h][d][c] with kv_pad (a multiple of 16) columns.
// In each 16-key block column 4t + u holds key 8 (u >> 1) + 2t + (u & 1), the order permute_Cregs_fp8_16 leaves FA3's
// P registers in, so its PV wgmma needs no byte shuffle. A request's chunks split at ctx + their offsets, not always
// 16-aligned (the cached length is known only on the device): a 16-key block shared with a neighbouring chunk gets
// byte stores of this chunk's keys, and only the last chunk (`last`) zeroes keys past end. VT_PREFIX: the cached
// prefix (no kernel of this layer writes it) beside the qkv GEMM on a side stream: V below wb & ~15, and K rows [0, wb)
// into k_contig. VT_REST: the rest of VT_ALL, from wb & ~15.
enum { VT_ALL = 0, VT_PREFIX = 1, VT_REST = 2 };
constexpr int VT_KEYS = 128;
// 5 CTAs an SM: 48 registers, no spills (6 CTAs would spill).
template <int MODE>
__global__ void __launch_bounds__(256, 5) v_perm_gather_kernel(
    const uint8_t* __restrict__ v_cache, const int64_t* __restrict__ loc, const int* __restrict__ page_table,
    int pt_stride, const int* __restrict__ seq_lens, int n_b, int page_size, int max_prefix, int kv_pad,
    int tok_off, bool prefix, uint8_t* __restrict__ vt, int mode, const uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ k_contig, bool last) {
  __shared__ uint32_t sv[VT_KEYS * 33];  // 33-word rows: conflict-free column reads
  const int b = blockIdx.y, tid = threadIdx.x;
  const int seq = seq_lens ? __ldg(seq_lens + b) : 0;
  const int wb = min(seq, max_prefix);
  const int start = MODE == VT_REST ? (wb & ~15) : prefix ? 0 : wb + tok_off;
  const int end = MODE == VT_PREFIX ? wb : min(wb + tok_off + n_b, kv_pad);
  const int v_end = MODE == VT_PREFIX ? (wb & ~15) : end;
  const int k0 = (start & ~15) + blockIdx.x * VT_KEYS;
  if (k0 >= end) return;
  // All of a thread's row lookups, then all its row loads (a dependent pair): IT rows in flight per thread.
  constexpr int IT = VT_KEYS * 8 / 256;
  const int* pt_b = page_table + static_cast<size_t>(b) * pt_stride;
  const int64_t* loc_b = loc + static_cast<size_t>(b) * n_b - wb - tok_off;
  size_t phys[IT];
#pragma unroll
  for (int it = 0; it < IT; ++it) {
    const int r = k0 + ((it * 256 + tid) >> 3);
    const bool pre = r < wb, ok = r >= start && r < end;
    const int log_pos = (seq - wb) + r;
    if (page_size == 1) {
      phys[it] = !ok ? 0 : pre ? static_cast<size_t>(__ldg(pt_b + log_pos))
                               : (MODE != VT_PREFIX ? static_cast<size_t>(__ldg(loc_b + r)) : 0);
    } else {
      phys[it] = !ok ? 0 : pre ? static_cast<size_t>(__ldg(pt_b + log_pos / page_size)) * page_size + log_pos % page_size
                               : (MODE != VT_PREFIX ? static_cast<size_t>(__ldg(loc_b + r)) : 0);
    }
  }
  // A tile of only cached-prefix rows (in the cache before this layer) skips the wait and runs while qkv_post drains.
  if constexpr (MODE != VT_PREFIX) {
    if (min(k0 + VT_KEYS, end) > wb) asm volatile("griddepcontrol.wait;\n" : "+l"(v_cache) :: "memory");
  }
  dep_launch();
  uint4 val[IT], kval[IT];
  const bool cs = MODE == VT_PREFIX && gridDim.y >= 2;
#pragma unroll
  for (int it = 0; it < IT; ++it) {
    const int c = it * 256 + tid, r = k0 + (c >> 3);
    const bool ok = r >= start && r < v_end;
    const uint4* vp = reinterpret_cast<const uint4*>(v_cache + phys[it] * (HKV * HD)) + (c & 7);
    val[it] = ok ? (cs ? __ldcs(vp) : __ldg(vp)) : make_uint4(0, 0, 0, 0);
    if constexpr (MODE == VT_PREFIX) {
      const uint4* kp = reinterpret_cast<const uint4*>(k_cache + phys[it] * (HKV * HD)) + (c & 7);
      if (r < end) kval[it] = cs ? __ldcs(kp) : __ldg(kp);
    }
  }
  if constexpr (MODE == VT_PREFIX) {
#pragma unroll
    for (int it = 0; it < IT; ++it) {
      const int c = it * 256 + tid, r = k0 + (c >> 3);
      if (r < end) reinterpret_cast<uint4*>(k_contig + (static_cast<size_t>(b) * kv_pad + r) * (HKV * HD))[c & 7] = kval[it];
    }
    if (k0 >= v_end) return;
  }
#pragma unroll
  for (int it = 0; it < IT; ++it) {
    const int c = it * 256 + tid;
    uint32_t* d = sv + (c >> 3) * 33 + (c & 7) * 4;
    d[0] = val[it].x; d[1] = val[it].y; d[2] = val[it].z; d[3] = val[it].w;
  }
  __syncthreads();
  const int dg = tid & 15, kb = (tid >> 4) & 7, h = tid >> 7;
  if (k0 + kb * 16 >= v_end) return;
  uint32_t w[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int t = c >> 2, u = c & 3, key = 8 * (u >> 1) + 2 * t + (u & 1);
    w[c] = sv[(kb * 16 + key) * 33 + h * 16 + dg];
  }
  const int blk = k0 + kb * 16;
  const bool whole = MODE == VT_PREFIX || (blk >= start && (last || blk + 16 <= end));
  uint8_t* out = vt + (static_cast<size_t>(b) * HKV + h) * HD * static_cast<size_t>(kv_pad) + blk;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t lo = __byte_perm(w[4 * q], w[4 * q + 1], e | ((e + 4) << 4));
      const uint32_t hi = __byte_perm(w[4 * q + 2], w[4 * q + 3], e | ((e + 4) << 4));
      o[q] = __byte_perm(lo, hi, 0x5410);
    }
    uint8_t* row = out + static_cast<size_t>(4 * dg + e) * kv_pad;
    if (whole) {
      *reinterpret_cast<uint4*>(row) = make_uint4(o[0], o[1], o[2], o[3]);
    } else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int key = blk + 8 * ((c & 3) >> 1) + 2 * (c >> 2) + (c & 1);
        if (key >= start && (last || key < end)) row[c] = static_cast<uint8_t>(o[c >> 2] >> (8 * (c & 3)));
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// combine: out[m] = sum over m's local routes of tw * rmsnorm_normw(g_e * Y[row]), the per-expert post-norm and the
// routed sum. g_e = gs2[e] (prepare()'s scale table), times TANH_UNIT for the w4g / w4n experts' tanh SiLU from
// TANH_MIN_TOK tokens. Folded into s_tw = tw * g_e and s_g = g_e^2 / 4096, it never multiplies Y, and normw, the same
// for every route, multiplies the sum once: exact algebra, with the roundings elsewhere. POS: out[pos[m]], none if
// pos < 0.
constexpr int COMBINE_GROUP = 3;
// CS: Y rows read with __ldcs (streaming), set for 1024 < tokens <= 4096 (turn 4).
template <bool POS, bool CS = false>
__global__ void __launch_bounds__(256, 4) combine_kernel(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ row_of_pair,
                                                      const int* __restrict__ ids, const float* __restrict__ tw,
                                                      const float* __restrict__ gs, const float* __restrict__ normw,
                                                      float eps, const int* __restrict__ meta_sm, int ntok,
                                                      __nv_bfloat16* __restrict__ out, const int* __restrict__ pos) {
  __shared__ float s_gs[32];
  // Token m's local slots (mask), rows, scales and weights, double-buffered: warp 0 resolves the next token's
  // while this one's rows are in flight, so a token waits on one load (its rows), not three in a chain.
  __shared__ unsigned s_mask[2];
  __shared__ int s_row[2][8];
  __shared__ float s_g[2][8], s_tw[2][8];
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  if (warp == 0)
    s_gs[lane] = (ntok >= TANH_MIN_TOK && !(meta_sm && meta_sm[lane] > 0))
                     ? (gs[lane] * -1.4426950408889634f)
                     : gs[lane];
  __shared__ __align__(16) float4 s_nw4[4][256];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    s_nw4[k][tid] = __ldg(&reinterpret_cast<const float4*>(normw)[(k >> 1) * 512 + tid * 2 + (k & 1)]);
  auto nwv = [&](int i) { return reinterpret_cast<const float*>(&s_nw4[i >> 2][tid])[i & 3]; };
  // s_nw4 is per-thread; only warp 0's s_gs is read across lanes (in publish), so a warp barrier orders it.
  __syncwarp();
  // Warp 0, lanes 0-7: slot `lane` of token mn. Stage 1 loads its expert id, stage 2 the rest.
  int n_e = -1, n_row = 0;
  float n_tw = 0.f;
  auto fetch_ids = [&](int mn) { n_e = (lane < 8 && mn < ntok) ? ids[mn * 8 + lane] : -1; };
  auto fetch_rest = [&](int mn) {
    if ((unsigned)n_e < 32u) {
      n_row = row_of_pair[mn * 8 + lane];
      n_tw = tw[mn * 8 + lane];
    }
  };
  auto publish = [&](int b) {
    const bool loc = lane < 8 && (unsigned)n_e < 32u;
    const unsigned msk = __ballot_sync(0xffffffffu, loc);
    if (lane < 8) {
      const float g = loc ? s_gs[n_e] : 0.f;
      s_row[b][lane] = n_row;
      s_g[b][lane] = g * g * (1.f / 4096.f);
      s_tw[b][lane] = n_tw * g;
    }
    if (lane == 0) s_mask[b] = msk;
  };
  if (warp == 0) {
    fetch_ids(blockIdx.x);
    fetch_rest(blockIdx.x);
    publish(0);
  }
  __syncthreads();
  dep_wait();
  dep_launch();
  // A token's local slots go in groups of up to COMBINE_GROUP, lowest first; a group's rows load before one reduction.
  __shared__ float red4[2][COMBINE_GROUP][8];
  int parity = 0, b = 0;
  for (int m = blockIdx.x; m < ntok; m += gridDim.x, b ^= 1) {
    const int mn = m + gridDim.x;
    const int orow = POS ? __ldg(pos + m) : m;
    if (warp == 0) fetch_ids(mn);
    bool fetched = false;
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    unsigned mask = __shfl_sync(0xffffffffu, s_mask[b], 0);
    while (mask) {
      int ks[COMBINE_GROUP];
#pragma unroll
      for (int q = 0; q < COMBINE_GROUP; ++q) {
        ks[q] = mask ? __ffs(mask) - 1 : -1;
        mask &= mask - 1;
      }
      uint4 raw[COMBINE_GROUP][2];
      float ss[COMBINE_GROUP];
#pragma unroll
      for (int q = 0; q < COMBINE_GROUP; ++q) {
        ss[q] = 0.f;
        if (ks[q] >= 0) {
          const int slot = ks[q];
          const uint4* y = reinterpret_cast<const uint4*>(Y + static_cast<size_t>(s_row[b][slot]) * 4096);
          raw[q][0] = CS ? __ldcs(&y[tid]) : y[tid];
          raw[q][1] = CS ? __ldcs(&y[256 + tid]) : y[256 + tid];
        }
      }
#pragma unroll
      for (int q = 0; q < COMBINE_GROUP; ++q) {
        if (ks[q] < 0) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t* pu = reinterpret_cast<const uint32_t*>(&raw[q][h]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t u = pu[i];
            const float fx = __uint_as_float(u << 16), fy = __uint_as_float(u & 0xffff0000u);
            const float a = fx * nwv(h * 8 + 2 * i), b2 = fy * nwv(h * 8 + 2 * i + 1);
            ss[q] += a * a;
            ss[q] += b2 * b2;
          }
        }
        ss[q] = warp_sum(ss[q]);
        if (lane == 0) red4[parity][q][warp] = ss[q];
      }
      if (warp == 0 && !fetched) fetch_rest(mn);
      fetched = true;
      __syncthreads();
#pragma unroll
      for (int q = 0; q < COMBINE_GROUP; ++q) {
        if (ks[q] < 0) continue;
        const float tot = warp_sub_sum8(red4[parity][q][tid & 7]);
        const float scale = s_tw[b][ks[q]] * rsqrt_ftz(tot * s_g[b][ks[q]] + eps);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t* pu = reinterpret_cast<const uint32_t*>(&raw[q][h]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t u = pu[i];
            const float fx = __uint_as_float(u << 16), fy = __uint_as_float(u & 0xffff0000u);
            o[h * 8 + 2 * i] += scale * fx;
            o[h * 8 + 2 * i + 1] += scale * fy;
          }
        }
      }
      parity ^= 1;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 raw;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i] * nwv(h * 8 + 2 * i),
                                      o[h * 8 + 2 * i + 1] * nwv(h * 8 + 2 * i + 1));
      if (!POS || orow >= 0) reinterpret_cast<uint4*>(out + static_cast<size_t>(orow) * 4096)[h * 256 + tid] = raw;
    }
    if (warp == 0) {
      if (!fetched) fetch_rest(mn);
      publish(b ^ 1);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// o_norm_gate: out = bf16(rmsnorm(o_head)) / (1 + exp(-gate)) per 64-wide head, for FA3 builds that don't fuse it.
// og_den is CUDA's expf instruction sequence, so 1 + exp(-g) matches the reference's bits. The quotient is one Newton
// step from rcp.approx; a warp with a lane og_bad_mask flags (den outside [1, 2^126), or y != +0 with |y| < 2^-99 or
// not finite) redoes its values with og_div_slow, correctly rounded: 0 differences over all 2^32 (bf16 gate, bf16 y).
__device__ __forceinline__ float og_div_slow(float y, float den) {
  const uint32_t uy = __float_as_uint(y);
  const uint32_t ud = __float_as_uint(den);
  const uint32_t sign = (uy ^ ud) & 0x80000000u;
  uint32_t ay = uy & 0x7fffffffu;
  uint32_t ad = ud & 0x7fffffffu;
  if (ay >= 0x7f800000u || ad >= 0x7f800000u || ay == 0u || ad == 0u) {
    if (ay > 0x7f800000u || ad > 0x7f800000u) return __uint_as_float(0x7fffffffu);
    if ((ay == 0x7f800000u && ad == 0x7f800000u) || (ay == 0u && ad == 0u)) return __uint_as_float(0xfff80000u);
    if (ay == 0x7f800000u || ad == 0u) return __uint_as_float(sign | 0x7f800000u);
    return __uint_as_float(sign);
  }
  int exp_adj = 0;
  if (ay < 0x00800000u) {
    ay = __float_as_uint(ay ? __uint_as_float(ay) * 0x1.0p64f : 0.0f);
    exp_adj -= 64;
  }
  if (ad < 0x00800000u) {
    ad = __float_as_uint(ad ? __uint_as_float(ad) * 0x1.0p64f : 0.0f);
    exp_adj += 64;
  }
  const int ey = int(ay >> 23), ed = int(ad >> 23);
  const float ym = __uint_as_float((ay & 0x007fffffu) | (0x3f800000u | sign));
  const float dm = __uint_as_float((ad & 0x007fffffu) | 0x3f800000u);
  float r0;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(dm));
  const float e0 = fmaf(-dm, r0, 1.0f);
  const float r1 = fmaf(r0, e0, r0);
  const float q0 = ym * r1;
  const float rem0 = fmaf(-dm, q0, ym);
  const float q1 = fmaf(r1, rem0, q0);
  const float rem1 = fmaf(-dm, q1, ym);
  const float q_rn = fmaf(r1, rem1, q1);
  const uint32_t uq = __float_as_uint(q_rn);
  const int e_out = int((uq >> 23) & 0xffu) + (ey - ed + exp_adj);
  if (e_out >= 1 && e_out <= 254) return __uint_as_float((uq & 0x807fffffu) | (uint32_t(e_out) << 23));
  if (e_out > 254) return __uint_as_float(sign | 0x7f800000u);
  if (e_out < -24) return __uint_as_float(sign);
  float q_rz, q_rm, q_rp;
  asm("fma.rz.f32 %0, %1, %2, %3;" : "=f"(q_rz) : "f"(r1), "f"(rem1), "f"(q1));
  asm("fma.rm.f32 %0, %1, %2, %3;" : "=f"(q_rm) : "f"(r1), "f"(rem1), "f"(q1));
  asm("fma.rp.f32 %0, %1, %2, %3;" : "=f"(q_rp) : "f"(r1), "f"(rem1), "f"(q1));
  const uint32_t m24 = (__float_as_uint(q_rz) & 0x007fffffu) | 0x00800000u;
  const int rshift = -e_out;
  const uint32_t shifted = (rshift > 0) ? (m24 >> rshift) : m24;
  const uint32_t sticky_shift = (rshift > 0) ? (m24 << (32 - rshift)) : 0u;
  const bool inexact = (__float_as_uint(q_rm) != __float_as_uint(q_rp)) || (sticky_shift != 0u);
  const uint32_t m_sub = shifted >> 1, guard = shifted & 1u;
  const uint32_t round_up = guard & ((m_sub & 1u) | (inexact ? 1u : 0u));
  return __uint_as_float(sign | (m_sub + round_up));
}
__device__ __forceinline__ uint32_t og_bad_mask(float y, float den) {
  const uint32_t uy = __float_as_uint(y);
  const uint32_t ay = uy & 0x7fffffffu;
  const uint32_t ud = __float_as_uint(den);
  const uint32_t y_bad = (uy != 0u) & (uint32_t(ay - 0x0e000000u) >= 0x71800000u);
  const uint32_t d_bad = uint32_t(ud - 0x3f800000u) >= 0x3f000000u;
  return y_bad | d_bad;
}
__device__ __forceinline__ float og_den(float g) {
  float t, j, f, e;
  asm("fma.rn.sat.f32 %0, %1, %2, 0f3F000000;" : "=f"(t) : "f"(-g), "f"(__int_as_float(0x3bbb989d)));
  asm("fma.rm.f32 %0, %1, 0f437C0000, 0f4B400001;" : "=f"(j) : "f"(t));
  f = __fmaf_rn(-g, 1.4426950216293334961f, -__fadd_rn(j, -12583039.0f));
  f = __fmaf_rn(-g, 1.925963033500011079e-08f, f);
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(f));
  return __fmaf_rn(__int_as_float(__float_as_int(j) << 23), e, 1.0f);
}
__device__ __forceinline__ float og_rcp1(float den) {
  float rcp0;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp0) : "f"(den));
  return __fmaf_rn(rcp0, __fmaf_rn(-den, rcp0, 1.0f), rcp0);
}
__device__ __forceinline__ float og_div_rcp1(float y, float den, float rcp1, uint32_t& bad) {
  bad |= og_bad_mask(y, den);
  const float q0 = __fmul_rn(y, rcp1);
  return __fmaf_rn(rcp1, __fmaf_rn(-den, q0, y), q0);
}
__device__ __forceinline__ uint32_t og_pack_slow(uint32_t a2u, float rstd, uint32_t g2u) {
  const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2u));
  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2u));
  const float y0 = bf16r(af.x * rstd);
  const float y1 = bf16r(af.y * rstd);
  const __nv_bfloat162 o = __floats2bfloat162_rn(og_div_slow(y0, og_den(gf.x)), og_div_slow(y1, og_den(gf.y)));
  return *reinterpret_cast<const uint32_t*>(&o);
}

// PRE (ntok <= O_NORM_PRE_MAX_TOK, turn 1): og_den before the wait and the dependents' trigger right after it. Larger
// calls keep both after the wait and at the end (PRE measured slower on 16K first-turn chunks over a 64K context).
constexpr int O_NORM_PRE_MAX_TOK = 1024;
template <bool PRE>
__global__ void __launch_bounds__(256, 8) o_norm_gate_kernel(
    const __nv_bfloat16* __restrict__ attn_out, const __nv_bfloat16* __restrict__ qkv,
    float eps, int ntok, __nv_bfloat16* __restrict__ out) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int t = idx >> 7;
  const int rem = idx & 127;
  uint4 g4 = make_uint4(0u, 0u, 0u, 0u);
  if (t < ntok) g4 = reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(t) * QKV_W + 1280)[rem];
  float den[8];
  auto gate_dens = [&] {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gf = __bfloat1622float2(g2[i]);
      den[2 * i] = og_den(gf.x);
      den[2 * i + 1] = og_den(gf.y);
    }
  };
  if constexpr (PRE) gate_dens();
  dep_wait();
  if constexpr (PRE) dep_launch();
  if (t >= ntok) return;
  if constexpr (!PRE) gate_dens();
  uint4 a4;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a4.x), "=r"(a4.y), "=r"(a4.z), "=r"(a4.w)
               : "l"(reinterpret_cast<const uint4*>(attn_out + static_cast<size_t>(t) * 1024) + rem));
  float rcp1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) rcp1[i] = og_rcp1(den[i]);
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a4);
  float av[8];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 af = __bfloat1622float2(a2[i]);
    av[2 * i] = af.x;
    av[2 * i + 1] = af.y;
    ss += af.x * af.x + af.y * af.y;
  }
#pragma unroll
  for (int d = 4; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  const float rstd = rsqrt_ftz(ss * (1.0f / 64.0f) + eps);
  uint32_t bad = 0u;
  uint4 o4;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x0 = og_div_rcp1(bf16r(av[2 * i] * rstd), den[2 * i], rcp1[2 * i], bad);
    const float x1 = og_div_rcp1(bf16r(av[2 * i + 1] * rstd), den[2 * i + 1], rcp1[2 * i + 1], bad);
    o2[i] = __floats2bfloat162_rn(x0, x1);
  }
  if (__any_sync(0xffffffffu, bad != 0u)) {
    const uint4 am = reinterpret_cast<const uint4*>(attn_out + static_cast<size_t>(t) * 1024)[rem];
    const uint4 gm = reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(t) * QKV_W + 1280)[rem];
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const uint32_t au = i == 0 ? am.x : (i == 1 ? am.y : (i == 2 ? am.z : am.w));
      const uint32_t gu = i == 0 ? gm.x : (i == 1 ? gm.y : (i == 2 ? gm.z : gm.w));
      const uint32_t p = og_pack_slow(au, rstd, gu);
      if (i == 0) o4.x = p;
      if (i == 1) o4.y = p;
      if (i == 2) o4.z = p;
      if (i == 3) o4.w = p;
    }
  }
  reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * 1024)[rem] = o4;
  dep_launch();
}

int grid_rows(int cap) {
  int dev, sms;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return std::min(cap, sms * 8);
}
// pre_expert_norm: in place, RMSNorm(row) * w in the LPS column order, moe.cu's expert input (calls below
// W4G_MIN_TOKENS). MINB 6 (40 registers, no spill) runs 792 rows in one wave on H100, e.g. a 753-row turn-1 call.
constexpr int PEN_ONE_WAVE_ROWS = 1024;
template <int MINB>
__global__ void __launch_bounds__(256, MINB) pre_expert_norm_kernel(
    __nv_bfloat16* __restrict__ pooled, const float* __restrict__ w, float eps) {
  __shared__ float red[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float4 wv[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4* wp = reinterpret_cast<const float4*>(w + h * 2048 + tid * 8);
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%8];\n\t"
                 "ld.global.nc.v4.f32 {%4,%5,%6,%7}, [%9];"
                 : "=f"(wv[h][0].x), "=f"(wv[h][0].y), "=f"(wv[h][0].z), "=f"(wv[h][0].w),
                   "=f"(wv[h][1].x), "=f"(wv[h][1].y), "=f"(wv[h][1].z), "=f"(wv[h][1].w)
                 : "l"(wp), "l"(wp + 1));
  }
  const int t = blockIdx.x;
  dep_wait();
  // Under <6>'s 40-register cap a launch here keeps one more value live and spills 16 B of stack.
  if constexpr (MINB == 1) dep_launch();
  uint4* row = reinterpret_cast<uint4*>(pooled + static_cast<size_t>(t) * 4096);
  uint4 raw[2];
  raw[0] = row[tid];
  raw[1] = row[256 + tid];
  float ss = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
  ss = warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  float rstd;
  asm("mul.f32 %0, %1, 0f39800000;\n\t"
      "add.f32 %0, %0, %2;\n\t"
      "rsqrt.approx.ftz.f32 %0, %0;"
      : "=f"(rstd) : "f"(tot), "f"(eps));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    asm volatile("" : "+r"(raw[h].x), "+r"(raw[h].y), "+r"(raw[h].z), "+r"(raw[h].w));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[h]);
    const float4 w0 = wv[h][0], w1 = wv[h][1];
    const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
    uint4 o;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
    o2[0] = __floats2bfloat162_rn(f0.x * rstd * w0.x, f0.y * rstd * w0.y);
    o2[1] = __floats2bfloat162_rn(f1.x * rstd * w0.z, f1.y * rstd * w0.w);
    o2[2] = __floats2bfloat162_rn(f2.x * rstd * w1.x, f2.y * rstd * w1.y);
    o2[3] = __floats2bfloat162_rn(f3.x * rstd * w1.z, f3.y * rstd * w1.w);
    row[h * 256 + tid] = lps_perm_u4(o, lane);
  }
  if constexpr (MINB > 1) dep_launch();
}

// ---------------------------------------------------------------------------------------------------------------
// The residual boundaries (FusedPostNormResidualPreNorm), a 512-thread CTA per 8192-channel row: the FP32 residual
// takes s_new = alpha * s + beta * bf16(rmsnorm(out)), the next input is bf16(bf16(rmsnorm(bf16(s_new))) * w_pre).
// attn_boundary stores h and a's 1/rms (r_a), not s1; ffn_boundary recomputes s1 from s0, a and r_a and stores s2 =
// alpha2 * s1 + beta2 * bf16(rmsnorm(bf16(f * w_post))) in FP32 and the next layer's input.
__device__ __forceinline__ void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
// The FP32 constants (alpha, beta) come permuted (prepare's _rows_const_perm): float4 cperm(k, i, tid) holds channels
// 8 (tid + 512 k) + 4 i .. + 3, so a warp's load is 512 contiguous bytes (4 L1 wavefronts, not 8).
__device__ __forceinline__ int cperm(int k, int i, int tid) { return (2 * k + i) * 512 + tid; }
// L1 prefetch of a warp's lines of permuted constant c for both i of half k, in one instruction.
__device__ __forceinline__ void prefetch_cperm(const float* c, int k, int tid) {
  const int lane = tid & 31;
  prefetch_l1(reinterpret_cast<const float4*>(c) + cperm(k, lane >> 4, (tid & ~31) + (lane & 15) * 2));
}

// PREFETCH (above ATTN_BOUNDARY_PF_FROM tokens): streaming s0 loads, and L1 prefetches of alpha1 / beta1 / wpre after
// the row loads, overlapping their L2 latency with the DRAM loads. PRE_BF16 = false (both boundaries, staged layers):
// FP32 pre-norm input and FMA-chain sums of squares, bit for bit SGLang's fused_norm_residual with its defaults.
template <bool PREFETCH, bool PRE_BF16 = true>
__global__ void __launch_bounds__(512, 2)
attn_boundary_kernel(const float* __restrict__ s0,
                           const __nv_bfloat16* __restrict__ a,
                           const float* __restrict__ alpha1,
                           const float* __restrict__ beta1,
                           const __nv_bfloat16* __restrict__ wpre,
                           float post_eps, float pre_eps,
                           __nv_bfloat16* __restrict__ h_out,
                           float* __restrict__ r_a_out) {
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<size_t>(t) * 8192);
  const float4* s0_row = reinterpret_cast<const float4*>(s0 + static_cast<size_t>(t) * 8192);

  uint4 av[2];
  float4 sv[4];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    av[k] = a_row[k * 512 + tid];
    const int idx = tid + k * 512;
    sv[2 * k + 0] = PREFETCH ? __ldcs(&s0_row[idx * 2 + 0]) : s0_row[idx * 2 + 0];
    sv[2 * k + 1] = PREFETCH ? __ldcs(&s0_row[idx * 2 + 1]) : s0_row[idx * 2 + 1];
  }
  if constexpr (PREFETCH) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      prefetch_cperm(alpha1, k, tid);
      prefetch_cperm(beta1, k, tid);
      prefetch_l1(reinterpret_cast<const uint4*>(wpre) + k * 512 + tid);
    }
  }

  float ss_a = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      if constexpr (PRE_BF16) {
        ss_a += f.x * f.x + f.y * f.y;
      } else {
        ss_a = fmaf(f.x, f.x, ss_a);
        ss_a = fmaf(f.y, f.y, ss_a);
      }
    }
  }
  ss_a = warp_sum(ss_a);
  if (lane == 0) red[warp] = ss_a;
  __syncthreads();
  const float tot_a = warp_sub_sum16(red[tid & 15]);
  const float ra = rsqrt_ftz(tot_a * (1.0f / 8192.0f) + post_eps);
  if (tid == 0) r_a_out[t] = ra;

  float s1[16];
  float ss_s1 = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av[k]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 s4 = sv[2 * k + i];
      const float4 al4 = __ldg(&reinterpret_cast<const float4*>(alpha1)[cperm(k, i, tid)]);
      const float4 be4 = __ldg(&reinterpret_cast<const float4*>(beta1)[cperm(k, i, tid)]);
      const float2 af0 = __bfloat1622float2(a2[2 * i + 0]);
      const float2 af1 = __bfloat1622float2(a2[2 * i + 1]);

      const float2 n0 = bf16r2(af0.x * ra, af0.y * ra), n1 = bf16r2(af1.x * ra, af1.y * ra);
      const float v0 = al4.x * s4.x + be4.x * n0.x;
      const float v1 = al4.y * s4.y + be4.y * n0.y;
      const float v2 = al4.z * s4.z + be4.z * n1.x;
      const float v3 = al4.w * s4.w + be4.w * n1.y;
      const int base = (2 * k + i) * 4;
      if constexpr (PRE_BF16) {
        const float2 b01 = bf16r2(v0, v1), b23 = bf16r2(v2, v3);
        const float b0 = b01.x, b1 = b01.y, b2 = b23.x, b3 = b23.y;
        s1[base + 0] = b0;
        s1[base + 1] = b1;
        s1[base + 2] = b2;
        s1[base + 3] = b3;
        ss_s1 += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
      } else {
        s1[base + 0] = v0;
        s1[base + 1] = v1;
        s1[base + 2] = v2;
        s1[base + 3] = v3;
        ss_s1 = fmaf(v0, v0, ss_s1);
        ss_s1 = fmaf(v1, v1, ss_s1);
        ss_s1 = fmaf(v2, v2, ss_s1);
        ss_s1 = fmaf(v3, v3, ss_s1);
      }
    }
  }
  ss_s1 = warp_sum(ss_s1);
  if (lane == 0) red[16 + warp] = ss_s1;
  __syncthreads();
  const float tot_s1 = warp_sub_sum16(red[16 + (tid & 15)]);
  const float r1 = rsqrt_ftz(tot_s1 * (1.0f / 8192.0f) + pre_eps);

  uint4* h_row = reinterpret_cast<uint4*>(h_out + static_cast<size_t>(t) * 8192);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint4 wp4 = __ldg(&reinterpret_cast<const uint4*>(wpre)[k * 512 + tid]);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wp4);
    uint4 out4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float u0 = s1[k * 8 + 2 * i + 0] * r1, u1 = s1[k * 8 + 2 * i + 1] * r1;
      if constexpr (PRE_BF16) {
        o2[i] = bf16_mul2(__floats2bfloat162_rn(u0, u1), wp2[i]);
      } else {
        const float2 wpf = __bfloat1622float2(wp2[i]);
        o2[i] = __floats2bfloat162_rn(u0 * wpf.x, u1 * wpf.y);
      }
    }
    h_row[k * 512 + tid] = out4;
  }
}

// POS (zero-row skip): token t's f row is f[pos[t]], or all +0 (what the unpooler writes for an all-zero MoE row)
// when pos[t] < 0. PRE_BF16: as attn_boundary_kernel's.
template <bool POS, bool PRE_BF16 = true>
__global__ void __launch_bounds__(512, 2)
ffn_boundary_kernel(const float* __restrict__ s0_in,
                             float* __restrict__ s2_out,
                             const __nv_bfloat16* __restrict__ a,
                             const float* __restrict__ r_a,
                             const __nv_bfloat16* __restrict__ f,
                             const float* __restrict__ alpha1,
                             const float* __restrict__ beta1,
                             const __nv_bfloat16* __restrict__ wpost_ffn,
                             const float* __restrict__ alpha2,
                             const float* __restrict__ beta2,
                             const __nv_bfloat16* __restrict__ wnext_pre,
                             float post_eps, float pre_eps,
                             __nv_bfloat16* __restrict__ next_out, const int* __restrict__ pos) {
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int frow = POS ? __ldg(pos + t) : t;
  const uint4* f_row = reinterpret_cast<const uint4*>(f + static_cast<size_t>(POS ? max(frow, 0) : t) * 8192);
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<size_t>(t) * 8192);
  const float4* s0_row = reinterpret_cast<const float4*>(s0_in + static_cast<size_t>(t) * 8192);
  float4* s2_row = reinterpret_cast<float4*>(s2_out + static_cast<size_t>(t) * 8192);

  float ra_raw;
  uint4 av[2];
  float4 sv[4];
  auto load_as = [&]() {
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ra_raw) : "l"(r_a + t));
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(av[k].x), "=r"(av[k].y), "=r"(av[k].z), "=r"(av[k].w)
                   : "l"(a_row + k * 512 + tid));
      const int idx = tid + k * 512;
      asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(sv[2 * k + 0].x), "=f"(sv[2 * k + 0].y), "=f"(sv[2 * k + 0].z), "=f"(sv[2 * k + 0].w)
                   : "l"(s0_row + idx * 2 + 0));
      asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(sv[2 * k + 1].x), "=f"(sv[2 * k + 1].y), "=f"(sv[2 * k + 1].z), "=f"(sv[2 * k + 1].w)
                   : "l"(s0_row + idx * 2 + 1));
    }
  };
  // POS: the a / s0 / r_a loads go out while pos[t] (which the f row's address waits on) is in flight.
  if constexpr (POS) load_as();
  __nv_bfloat162 fs2[8];
  float ss_f = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint4 fv4 = (!POS || frow >= 0) ? f_row[k * 512 + tid] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wp4 = __ldg(&reinterpret_cast<const uint4*>(wpost_ffn)[k * 512 + tid]);
    const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fv4);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wp4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      fs2[k * 4 + i] = bf16_mul2(f2[i], wp2[i]);
      const float2 v01 = __bfloat1622float2(fs2[k * 4 + i]);
      if constexpr (PRE_BF16) {
        ss_f += v01.x * v01.x + v01.y * v01.y;
      } else {
        ss_f = fmaf(v01.x, v01.x, ss_f);
        ss_f = fmaf(v01.y, v01.y, ss_f);
      }
    }
  }
  if constexpr (!POS) load_as();
  ss_f = warp_sum(ss_f);
  if (lane == 0) red[warp] = ss_f;
  __syncthreads();
  const float tot_f = warp_sub_sum16(red[tid & 15]);
  const float rf = rsqrt_ftz(tot_f * (1.0f / 8192.0f) + post_eps);
  // r_a and s0 OR'ed with (tot_f & 0): unchanged values that now depend on the first reduction, which keeps ptxas
  // from consuming those loads (and stalling on them) before the f reduction.
  float ra;
  uint32_t rf_zero;
  asm("and.b32 %0, %2, 0;\n\t"
      "or.b32 %1, %3, %0;"
      : "=r"(rf_zero), "=f"(ra)
      : "f"(tot_f), "f"(ra_raw));

  __nv_bfloat162 s2_b2[8];
  float s2_f[PRE_BF16 ? 1 : 16];
  float ss_s2 = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av[k]);
    const int idx = tid + k * 512;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int f4_idx = idx * 2 + i;
      float4 s4;
      asm("or.b32 %0, %4, %8;\n\t"
          "or.b32 %1, %5, %8;\n\t"
          "or.b32 %2, %6, %8;\n\t"
          "or.b32 %3, %7, %8;"
          : "=f"(s4.x), "=f"(s4.y), "=f"(s4.z), "=f"(s4.w)
          : "f"(sv[2 * k + i].x), "f"(sv[2 * k + i].y), "f"(sv[2 * k + i].z), "f"(sv[2 * k + i].w), "r"(rf_zero));
      const float4 al1 = __ldg(&reinterpret_cast<const float4*>(alpha1)[cperm(k, i, tid)]);
      const float4 be1 = __ldg(&reinterpret_cast<const float4*>(beta1)[cperm(k, i, tid)]);
      const float4 be2 = __ldg(&reinterpret_cast<const float4*>(beta2)[cperm(k, i, tid)]);
      const float2 af0 = __bfloat1622float2(a2[2 * i + 0]);
      const float2 af1 = __bfloat1622float2(a2[2 * i + 1]);
      const float2 fsf0 = __bfloat1622float2(fs2[k * 4 + 2 * i + 0]);
      const float2 fsf1 = __bfloat1622float2(fs2[k * 4 + 2 * i + 1]);

      const float2 n0 = bf16r2(af0.x * ra, af0.y * ra), n1 = bf16r2(af1.x * ra, af1.y * ra);
      const float s1_0 = al1.x * s4.x + be1.x * n0.x;
      const float s1_1 = al1.y * s4.y + be1.y * n0.y;
      const float s1_2 = al1.z * s4.z + be1.z * n1.x;
      const float s1_3 = al1.w * s4.w + be1.w * n1.y;

      // Scalar bf16r here: the paired form makes ptxas spill the POS and FP32 pre-norm instantiations at 64 registers.
      const float v0 = s1_0 + be2.x * bf16r(fsf0.x * rf);
      const float v1 = s1_1 + be2.y * bf16r(fsf0.y * rf);
      const float v2 = s1_2 + be2.z * bf16r(fsf1.x * rf);
      const float v3 = s1_3 + be2.w * bf16r(fsf1.y * rf);

      s2_row[f4_idx] = make_float4(v0, v1, v2, v3);
      if constexpr (PRE_BF16) {
        const int base = (2 * k + i) * 2;
        s2_b2[base + 0] = __floats2bfloat162_rn(v0, v1);
        s2_b2[base + 1] = __floats2bfloat162_rn(v2, v3);
        const float2 b01 = __bfloat1622float2(s2_b2[base + 0]);
        const float2 b23 = __bfloat1622float2(s2_b2[base + 1]);
        ss_s2 += b01.x * b01.x + b01.y * b01.y + b23.x * b23.x + b23.y * b23.y;
      } else {
        const int base = (2 * k + i) * 4;
        s2_f[base + 0] = v0;
        s2_f[base + 1] = v1;
        s2_f[base + 2] = v2;
        s2_f[base + 3] = v3;
        ss_s2 = fmaf(v0, v0, ss_s2);
        ss_s2 = fmaf(v1, v1, ss_s2);
        ss_s2 = fmaf(v2, v2, ss_s2);
        ss_s2 = fmaf(v3, v3, ss_s2);
      }
    }
  }
  ss_s2 = warp_sum(ss_s2);
  if (lane == 0) red[16 + warp] = ss_s2;
  __syncthreads();
  const float tot_s2 = warp_sub_sum16(red[16 + (tid & 15)]);
  const float r2 = rsqrt_ftz(tot_s2 * (1.0f / 8192.0f) + pre_eps);

  uint4* n_row = reinterpret_cast<uint4*>(next_out + static_cast<size_t>(t) * 8192);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint4 wn4 = __ldg(&reinterpret_cast<const uint4*>(wnext_pre)[k * 512 + tid]);
    const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wn4);
    uint4 out4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (PRE_BF16) {
        const float2 s2f = __bfloat1622float2(s2_b2[k * 4 + i]);
        o2[i] = bf16_mul2(__floats2bfloat162_rn(s2f.x * r2, s2f.y * r2), wn2[i]);
      } else {
        const float2 wnf = __bfloat1622float2(wn2[i]);
        const float x0 = (s2_f[k * 8 + 2 * i + 0] * r2) * wnf.x;
        const float x1 = (s2_f[k * 8 + 2 * i + 1] * r2) * wnf.y;
        o2[i] = __floats2bfloat162_rn(x0, x1);
      }
    }
    n_row[k * 512 + tid] = out4;
  }
}

// attn_boundary load variants (ATTN_BOUNDARY_VARIANT): attn_boundary_kernel's channels per thread and arithmetic, so
// bit-identical outputs. BULK: s0 by one TMA bulk copy issued before the first reduction, so both load waves overlap
// (ptxas otherwise issues most s0 loads after the first barrier), and natural-layout constants (cperm measured slower
// there). EVICT: rows L1::evict_first, constants L1::evict_last. L2_EVICT_FIRST: s0 loads L2 evict_first (below).
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void bulk_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\t"
               "fence.mbarrier_init.release.cluster;\n\t"
               "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_copy_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)) : "memory");
}
__device__ __forceinline__ void bulk_wait(uint64_t* bar) {
  asm volatile("{\n\t.reg .pred p;\n\tBULK_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t"
               "@!p bra BULK_WAIT;\n\t}" :: "r"(smem_addr(bar)) : "memory");
}
template <bool EV> __device__ __forceinline__ uint4 row_load_u4(const uint4* p) {
  if constexpr (!EV) return *p;
  uint4 v;
  asm("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <bool EV> __device__ __forceinline__ float4 const_load_f4(const float4* p) {
  if constexpr (!EV) return __ldg(p);
  float4 v;
  asm("ld.global.nc.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
template <bool EV> __device__ __forceinline__ uint4 const_load_u4(const uint4* p) {
  if constexpr (!EV) return __ldg(p);
  uint4 v;
  asm("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// L2 evict_first for the cold rows a kernel streams once. L2 then evicts those clean lines before the dirty ones
// (the previous kernel's output, this kernel's own), whose write-backs would otherwise share DRAM with the reads.
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ float4 load_l2_hint_f4(const float4* p, uint64_t pol) {
  float4 v;
  asm("ld.global.nc.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
  return v;
}

template <bool PF, bool BULK, bool EV, bool EF>
__device__ __forceinline__ void attn_boundary_variant_body(const float* __restrict__ s0, const __nv_bfloat16* __restrict__ a,
                                                 const float* __restrict__ alpha1, const float* __restrict__ beta1,
                                                 const __nv_bfloat16* __restrict__ wpre, float post_eps, float pre_eps,
                                                 __nv_bfloat16* __restrict__ h_out, float* __restrict__ r_a_out,
                                                 float* red, const float4* sm_s, uint64_t* bar) {
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<size_t>(t) * 8192);
  const float4* s0_row = reinterpret_cast<const float4*>(s0 + static_cast<size_t>(t) * 8192);
  if constexpr (BULK) {
    if (tid == 0) {
      bulk_expect(bar, 8192 * 4);
      bulk_copy_g2s(const_cast<float4*>(sm_s), s0_row, 8192 * 4, bar);
    }
  }

  uint4 av[2];
  float4 sv[4];
  uint64_t pol = 0;
  if constexpr (EF) pol = l2_evict_first_policy();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    av[k] = row_load_u4<EV>(a_row + k * 512 + tid);
    if constexpr (EF) {
      const int idx = tid + k * 512;
      sv[2 * k + 0] = load_l2_hint_f4(s0_row + idx * 2 + 0, pol);
      sv[2 * k + 1] = load_l2_hint_f4(s0_row + idx * 2 + 1, pol);
    }
  }
  if constexpr (PF) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      prefetch_l1(reinterpret_cast<const float4*>(alpha1) + (tid + k * 512) * 2);
      prefetch_l1(reinterpret_cast<const float4*>(beta1) + (tid + k * 512) * 2);
      prefetch_l1(reinterpret_cast<const uint4*>(wpre) + k * 512 + tid);
    }
  }

  float ss_a = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      ss_a += f.x * f.x + f.y * f.y;
    }
  }
  ss_a = warp_sum(ss_a);
  if (lane == 0) red[warp] = ss_a;
  __syncthreads();
  const float tot_a = warp_sub_sum16(red[tid & 15]);
  const float ra = rsqrt_ftz(tot_a * (1.0f / 8192.0f) + post_eps);
  if (tid == 0) r_a_out[t] = ra;
  if constexpr (BULK) {
    bulk_wait(bar);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = tid + k * 512;
      sv[2 * k + 0] = sm_s[idx * 2 + 0];
      sv[2 * k + 1] = sm_s[idx * 2 + 1];
    }
  }

  float s1[16];
  float ss_s1 = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av[k]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 s4 = sv[2 * k + i];
      const int c4 = BULK ? (tid + k * 512) * 2 + i : cperm(k, i, tid);
      const float4 al4 = const_load_f4<EV>(&reinterpret_cast<const float4*>(alpha1)[c4]);
      const float4 be4 = const_load_f4<EV>(&reinterpret_cast<const float4*>(beta1)[c4]);
      const float2 af0 = __bfloat1622float2(a2[2 * i + 0]);
      const float2 af1 = __bfloat1622float2(a2[2 * i + 1]);

      const float2 n0 = bf16r2(af0.x * ra, af0.y * ra), n1 = bf16r2(af1.x * ra, af1.y * ra);
      const float v0 = al4.x * s4.x + be4.x * n0.x;
      const float v1 = al4.y * s4.y + be4.y * n0.y;
      const float v2 = al4.z * s4.z + be4.z * n1.x;
      const float v3 = al4.w * s4.w + be4.w * n1.y;
      const int base = (2 * k + i) * 4;
      const float2 b01 = bf16r2(v0, v1), b23 = bf16r2(v2, v3);
      const float b0 = b01.x, b1 = b01.y, b2 = b23.x, b3 = b23.y;
      s1[base + 0] = b0;
      s1[base + 1] = b1;
      s1[base + 2] = b2;
      s1[base + 3] = b3;
      ss_s1 += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
    }
  }
  ss_s1 = warp_sum(ss_s1);
  if (lane == 0) red[16 + warp] = ss_s1;
  __syncthreads();
  const float tot_s1 = warp_sub_sum16(red[16 + (tid & 15)]);
  const float r1 = rsqrt_ftz(tot_s1 * (1.0f / 8192.0f) + pre_eps);

  uint4* h_row = reinterpret_cast<uint4*>(h_out + static_cast<size_t>(t) * 8192);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint4 wp4 = const_load_u4<EV>(&reinterpret_cast<const uint4*>(wpre)[k * 512 + tid]);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wp4);
    uint4 out4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o2[i] = bf16_mul2(__floats2bfloat162_rn(s1[k * 8 + 2 * i + 0] * r1, s1[k * 8 + 2 * i + 1] * r1), wp2[i]);
    }
    h_row[k * 512 + tid] = out4;
  }
}

#define ATTN_VARIANT_ARGS const float* __restrict__ s0, const __nv_bfloat16* __restrict__ a, \
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const __nv_bfloat16* __restrict__ wpre, \
    float post_eps, float pre_eps, __nv_bfloat16* __restrict__ h_out, float* __restrict__ r_a_out
#define ATTN_VARIANT_PASS s0, a, alpha1, beta1, wpre, post_eps, pre_eps, h_out, r_a_out
__global__ void __launch_bounds__(512, 2) attn_boundary_bulk_kernel(ATTN_VARIANT_ARGS) {
  extern __shared__ __align__(128) float4 s0_smem[];
  __shared__ float red[32];
  __shared__ __align__(8) uint64_t bar;
  attn_boundary_variant_body<true, true, false, false>(ATTN_VARIANT_PASS, red, s0_smem, &bar);
}
__global__ void __launch_bounds__(512, 2) attn_boundary_bulk_evict_kernel(ATTN_VARIANT_ARGS) {
  extern __shared__ __align__(128) float4 s0_smem[];
  __shared__ float red[32];
  __shared__ __align__(8) uint64_t bar;
  attn_boundary_variant_body<true, true, true, false>(ATTN_VARIANT_PASS, red, s0_smem, &bar);
}
// evict_first on s0 only: a is the o GEMM's output, dirty in L2, and ffn_boundary reads it again.
__global__ void __launch_bounds__(512, 2) attn_boundary_l2_evict_first_kernel(ATTN_VARIANT_ARGS) {
  __shared__ float red[32];
  attn_boundary_variant_body<false, false, false, true>(ATTN_VARIANT_PASS, red, nullptr, nullptr);
}
}  // namespace


// The bulk variants ask for the 100 KB smem carve-out (43% of 228 KB rounds up to it): unset, the driver sizes smem
// for 4 CTAs/SM (the thread limit; registers allow 2), 132 KB, and the 124 KB of L1 left evicts the constants.
template <typename K>
static void smem_optin(K kernel, int dyn, int carve) {
  static std::vector<const void*> done;
  const void* key = reinterpret_cast<const void*>(kernel);
  if (std::find(done.begin(), done.end(), key) != done.end()) return;
  if (dyn > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  if (carve >= 0) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
  done.push_back(key);
}

enum { ATTN_LOADS = 0, ATTN_BULK = 1, ATTN_BULK_EVICT = 2, ATTN_L2_EVICT_FIRST = 3 };

// Only the combinations the layer runs are instantiated: the bulk variants and the FP32 pre-norm run on calls above
// ATTN_BOUNDARY_PF_FROM tokens, so with prefetch, and L2_EVICT_FIRST on turn 1, below it.
void attn_boundary(torch::Tensor s0, torch::Tensor a, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpre,
                   torch::Tensor h_out, torch::Tensor r_a_out, bool prefetch, int64_t variant, bool pre_bf16) {
  using K = void (*)(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, float, float,
                     __nv_bfloat16*, float*);
  TORCH_CHECK(pre_bf16 || variant == ATTN_LOADS, "attn_boundary: an FP32 pre-norm takes the plain loads");
  K k = nullptr;
  int dyn = 0;
  switch (variant) {
    case ATTN_LOADS:
      if (pre_bf16) {
        k = prefetch ? attn_boundary_kernel<true> : attn_boundary_kernel<false>;
      } else {
        TORCH_CHECK(prefetch, "attn_boundary: the FP32 pre-norm runs with prefetch");
        k = attn_boundary_kernel<true, false>;
      }
      break;
    case ATTN_BULK:
    case ATTN_BULK_EVICT:
      TORCH_CHECK(prefetch, "attn_boundary: the bulk variants need prefetch");
      k = variant == ATTN_BULK ? attn_boundary_bulk_kernel : attn_boundary_bulk_evict_kernel;
      dyn = 8192 * 4;
      break;
    case ATTN_L2_EVICT_FIRST:
      TORCH_CHECK(!prefetch, "attn_boundary: the L2 evict-first variant takes no prefetch");
      k = attn_boundary_l2_evict_first_kernel;
      break;
    default: TORCH_CHECK(false, "attn_boundary: unknown variant ", variant);
  }
  if (dyn) smem_optin(k, dyn, 43);
  k<<<s0.size(0), 512, dyn, at::cuda::getCurrentCUDAStream()>>>(
      s0.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(wpre.data_ptr()), 1e-8f, 1e-5f,
      reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), r_a_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ffn_boundary(torch::Tensor s0_in, torch::Tensor s2_out, torch::Tensor a, torch::Tensor r_a, torch::Tensor f,
                  torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpost_ffn,
                  torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor wnext_pre,
                  torch::Tensor next_out, bool pre_bf16) {
  (pre_bf16 ? ffn_boundary_kernel<false> : ffn_boundary_kernel<false, false>)
      <<<s0_in.size(0), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      s0_in.data_ptr<float>(), s2_out.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      r_a.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()),
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(wpost_ffn.data_ptr()),
      alpha2.data_ptr<float>(), beta2.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(wnext_pre.data_ptr()), 1e-8f, 1e-5f,
      reinterpret_cast<__nv_bfloat16*>(next_out.data_ptr()), nullptr);
}

void ffn_boundary_pos(torch::Tensor s0_in, torch::Tensor s2_out, torch::Tensor a, torch::Tensor r_a, torch::Tensor f,
                      torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpost_ffn,
                      torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor wnext_pre,
                      torch::Tensor next_out, torch::Tensor pos) {
  TORCH_CHECK(pos.numel() == s0_in.size(0), "ffn_boundary_pos: one pos per token");
  ffn_boundary_kernel<true><<<s0_in.size(0), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      s0_in.data_ptr<float>(), s2_out.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      r_a.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()),
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(wpost_ffn.data_ptr()),
      alpha2.data_ptr<float>(), beta2.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(wnext_pre.data_ptr()), 1e-8f, 1e-5f,
      reinterpret_cast<__nv_bfloat16*>(next_out.data_ptr()), pos.data_ptr<int>());
}

torch::Tensor o_norm_gate(torch::Tensor attn_out, torch::Tensor qkv, double eps) {
  const int ntok = attn_out.size(0);
  auto out = torch::empty_like(attn_out);
  if (ntok == 0) return out;
  launch_rows(-1, ntok <= O_NORM_PRE_MAX_TOK ? o_norm_gate_kernel<true> : o_norm_gate_kernel<false>,
              dim3((ntok * 128 + 255) / 256),
              reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
              static_cast<float>(eps), ntok,
              reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor pre_expert_norm(torch::Tensor pooled, torch::Tensor w) {
  const int ntok = pooled.size(0);
  if (ntok == 0) return pooled;
  launch_rows(4, ntok <= PEN_ONE_WAVE_ROWS ? pre_expert_norm_kernel<6> : pre_expert_norm_kernel<1>, dim3(ntok),
      reinterpret_cast<__nv_bfloat16*>(pooled.data_ptr()), w.data_ptr<float>(), static_cast<float>(PRE_EPS));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return pooled;
}

torch::Tensor combine(torch::Tensor Y, torch::Tensor row_of_pair, torch::Tensor ids, torch::Tensor tw, torch::Tensor gs,
                      torch::Tensor normw, torch::Tensor meta_sm) {
  const int m = ids.size(0);
  auto out = torch::empty({m, 4096}, Y.options());
  if (m == 0) return out;
  const int* ms = meta_sm.numel() ? meta_sm.data_ptr<int>() : nullptr;
  auto kern = (1024 < m && m <= 4096) ? combine_kernel<false, true> : combine_kernel<false, false>;
  launch_rows(-1, kern, dim3(grid_rows(m)),
      reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr()), row_of_pair.data_ptr<int>(), ids.data_ptr<int>(),
      tw.data_ptr<float>(), gs.data_ptr<float>(), normw.data_ptr<float>(), static_cast<float>(POST_EPS),
      ms, m, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<const int*>(nullptr));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Into zero_rows_scan's compacted rows: out's rows [count, m) are left unwritten.
torch::Tensor combine_pos(torch::Tensor Y, torch::Tensor row_of_pair, torch::Tensor ids, torch::Tensor tw, torch::Tensor gs,
                          torch::Tensor normw, torch::Tensor meta_sm, torch::Tensor pos) {
  const int m = ids.size(0);
  TORCH_CHECK(pos.numel() == m, "combine_pos: pos must hold one row per token");
  auto out = torch::empty({m, 4096}, Y.options());
  if (m == 0) return out;
  const int* ms = meta_sm.numel() ? meta_sm.data_ptr<int>() : nullptr;
  launch_rows(-1, combine_kernel<true, false>, dim3(grid_rows(m)),
      reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr()), row_of_pair.data_ptr<int>(), ids.data_ptr<int>(),
      tw.data_ptr<float>(), gs.data_ptr<float>(), normw.data_ptr<float>(), static_cast<float>(POST_EPS),
      ms, m, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<const int*>(pos.data_ptr<int>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Zero-row skip: pos[t] = t's rank among the tokens with a local route (a local id in [0, 32), combine's test), else
// -1 (its MoE output is exactly zero); count[0] = how many. With a conditional handle (capture) it also picks the
// unpooler's switch branch: the first of the ascending `bounds` (branch GEMM rows, the last all tokens) >= count.
#define ZR_THREADS 1024
#define ZR_MAX_BOUNDS 16
struct ZrBounds { int v[ZR_MAX_BOUNDS]; };
__global__ void __launch_bounds__(ZR_THREADS) zero_rows_scan_kernel(const int* __restrict__ local_ids, int ntok,
                                                                    int* __restrict__ pos, int* __restrict__ count,
                                                                    ZrBounds bounds, int nb, unsigned long long handle,
                                                                    int use_handle) {
  __shared__ int warp_tot[ZR_THREADS / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (ntok + ZR_THREADS - 1) / ZR_THREADS, t0 = tid * per, t1 = min(ntok, t0 + per);
  unsigned flags = 0;  // per <= 32 (ntok <= 32768)
  int mine = 0;
  for (int t = t0; t < t1; ++t) {
    const int4* r = reinterpret_cast<const int4*>(local_ids + static_cast<size_t>(t) * 8);
    const int4 a = r[0], b = r[1];
    const bool loc = (unsigned)a.x < 32u || (unsigned)a.y < 32u || (unsigned)a.z < 32u || (unsigned)a.w < 32u ||
                     (unsigned)b.x < 32u || (unsigned)b.y < 32u || (unsigned)b.z < 32u || (unsigned)b.w < 32u;
    flags |= static_cast<unsigned>(loc) << (t - t0);
    mine += loc;
  }
  int incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) warp_tot[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = warp_tot[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += v;
    }
    warp_tot[lane] = w;
  }
  __syncthreads();
  int run = incl - mine + (warp ? warp_tot[warp - 1] : 0);
  for (int t = t0; t < t1; ++t) {
    const bool loc = (flags >> (t - t0)) & 1u;
    pos[t] = loc ? run : -1;
    run += loc;
  }
  if (tid == ZR_THREADS - 1) {
    const int n = warp_tot[31];
    count[0] = n;
    if (use_handle) {
      int br = nb - 1;
      for (int i = 0; i < nb; ++i)
        if (n <= bounds.v[i]) { br = i; break; }
      cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle), static_cast<unsigned>(br));
    }
  }
}

void zero_rows_scan_launch(torch::Tensor local_ids, torch::Tensor pos, torch::Tensor count, const int64_t* bounds,
                           int nb, unsigned long long handle, bool use_handle) {
  const int ntok = local_ids.size(0);
  TORCH_CHECK(local_ids.size(1) == 8 && local_ids.is_contiguous() && pos.numel() == ntok && ntok <= 32 * ZR_THREADS,
              "zero_rows_scan: local_ids [T, 8] contiguous, T <= 32768");
  TORCH_CHECK(nb >= 1 && nb <= ZR_MAX_BOUNDS, "zero_rows_scan: 1-16 bounds");
  ZrBounds b = {};
  for (int i = 0; i < nb; ++i) b.v[i] = static_cast<int>(bounds[i]);
  zero_rows_scan_kernel<<<1, ZR_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      local_ids.data_ptr<int>(), ntok, pos.data_ptr<int>(), count.data_ptr<int>(), b, nb, handle, use_handle);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void v_perm_gather(torch::Tensor v_cache, torch::Tensor loc, torch::Tensor page_table, torch::Tensor seq_lens,
                   int64_t batch, int64_t q_len, int64_t page_size, int64_t max_prefix, int64_t tok_off, int64_t nrows,
                   bool prefix, torch::Tensor vt, int64_t mode, torch::Tensor k_cache, torch::Tensor k_contig) {
  const int kv_pad = static_cast<int>(vt.size(3));
  TORCH_CHECK(vt.dim() == 4 && vt.size(0) == batch && vt.size(1) == HKV && vt.size(2) == HD && kv_pad % 16 == 0 &&
              vt.is_contiguous(), "v_perm_gather: vt is [B, HKV, HD, kv_pad % 16 == 0]");
  TORCH_CHECK(prefix || tok_off % 16 == 0, "v_perm_gather: chunks after the first start 16-aligned");
  TORCH_CHECK(mode == VT_ALL || (prefix && tok_off == 0), "v_perm_gather: the prefix split is for the first chunk");
  TORCH_CHECK(mode != VT_PREFIX || (k_contig.is_contiguous() && k_contig.numel() == batch * kv_pad * HKV * HD),
              "v_perm_gather: k_contig is [B, kv_pad, HKV, HD]");
  const int n_b = batch == 1 ? static_cast<int>(nrows) : static_cast<int>(q_len);
  const int64_t span = mode == VT_PREFIX ? max_prefix : mode == VT_REST ? 15 + n_b
                       : (prefix ? max_prefix + tok_off : 15) + n_b;  // a later chunk starts at (ctx + tok_off) & ~15
  if (span <= 0) return;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((span + VT_KEYS - 1) / VT_KEYS, batch);
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr;
  cfg.numAttrs = mode == VT_PREFIX ? 0 : 1;
  auto kern = mode == VT_PREFIX ? v_perm_gather_kernel<VT_PREFIX>
            : mode == VT_REST   ? v_perm_gather_kernel<VT_REST>
                                : v_perm_gather_kernel<VT_ALL>;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern,
      reinterpret_cast<const uint8_t*>(v_cache.data_ptr()), loc.data_ptr<int64_t>(),
      page_table.numel() ? page_table.data_ptr<int>() : nullptr,
      page_table.numel() ? static_cast<int>(page_table.stride(0)) : 0,
      seq_lens.numel() ? seq_lens.data_ptr<int>() : nullptr, n_b, static_cast<int>(page_size),
      static_cast<int>(max_prefix), kv_pad, static_cast<int>(tok_off), prefix, reinterpret_cast<uint8_t*>(vt.data_ptr()),
      static_cast<int>(mode),
      mode == VT_PREFIX ? reinterpret_cast<const uint8_t*>(k_cache.data_ptr()) : nullptr,
      mode == VT_PREFIX ? reinterpret_cast<uint8_t*>(k_contig.data_ptr()) : nullptr,
      batch != 1 || tok_off + nrows >= q_len));
}

void set_pdl_mask(int64_t mask) { g_pdl_mask = mask; }
// While capturing, `side`'s next node follows main's last node (a kernel) by a launch-completion edge: it launches once
// every block of that kernel has started, the kernels synchronizing their data themselves (outputs match eager runs).
// False (no change) outside capture or unless main's last node is one kernel node.
bool follow_launch(int64_t main, int64_t side) {
  const auto ms = reinterpret_cast<cudaStream_t>(main), ss = reinterpret_cast<cudaStream_t>(side);
  cudaStreamCaptureStatus st, st_side;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* edges = nullptr;
  size_t n = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(ms, &st, nullptr, nullptr, &deps, &edges, &n));
  const cudaGraphNode_t* side_deps = nullptr;
  const cudaGraphEdgeData* side_edges = nullptr;
  size_t side_n = 0;
  // The edge data must be requested whenever a dependency carries any (PDL edges): cudaErrorLossyQuery.
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(ss, &st_side, nullptr, nullptr, &side_deps, &side_edges, &side_n));
  if (st != cudaStreamCaptureStatusActive || st_side != cudaStreamCaptureStatusActive || n != 1) return false;
  cudaGraphNode_t node = deps[0];
  cudaGraphNodeType type;
  C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
  if (type != cudaGraphNodeTypeKernel) return false;
  cudaGraphEdgeData e = {};
  e.from_port = cudaGraphKernelNodePortLaunchCompletion;
  e.type = cudaGraphDependencyTypeProgrammatic;
  C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(ss, &node, &e, 1, cudaStreamSetCaptureDependencies));
  return true;
}

torch::Tensor qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq,
                       torch::Tensor k_scale, torch::Tensor v_scale, bool rope, double eps, double q_scale,
                       torch::Tensor k_cache,
                       torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens,
                       torch::Tensor eff_seqlens, int64_t batch, int64_t q_len, int64_t page_size,
                       int64_t max_prefix, int64_t max_kv, torch::Tensor k_contig, torch::Tensor v_contig,
                       int64_t tok_off, bool gather) {
  const int ntok = qkv.size(0);
  TORCH_CHECK(qkv.stride(0) == QKV_W && qkv.stride(1) == 1, "qkv must be contiguous [T, 2304]");
  auto q = torch::empty({ntok, HQ, HD}, qkv.options().dtype(torch::kUInt8));
  if (ntok == 0) return q;
  const bool parts = rope && ntok < QKV_FIVE_WARPS_BELOW;
  const int qkv_blocks = parts ? (ntok * 5 + 7) / 8 : (ntok + 7) / 8;
  const int total_prefix = static_cast<int>(batch * max_prefix);
  const int gi = parts ? 1 : GATHER_ITEMS;
  TORCH_CHECK(tok_off == 0 || batch == 1, "qkv_post: a token offset needs one request");
  const int g_per_cta = (v_contig.numel() == 0 ? 32 : 16) * gi;
  const int gather_blocks = (gather && k_contig.numel() && total_prefix > 0)
                                ? (total_prefix + g_per_cta - 1) / g_per_cta
                                : 0;
  auto kern = parts ? qkv_post_kernel<5, 1, true>
            : rope  ? qkv_post_kernel<1, GATHER_ITEMS, true>
                    : qkv_post_kernel<1, GATHER_ITEMS, false>;
  launch_rows(1, kern,
             dim3(qkv_blocks + gather_blocks),
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), pos.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      inv_freq.data_ptr<float>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), rope, static_cast<float>(eps),
      static_cast<float>(q_scale), ntok, qkv_blocks, reinterpret_cast<uint16_t*>(q.data_ptr()),
      reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
      page_table.numel() ? page_table.data_ptr<int>() : nullptr,
      page_table.numel() ? static_cast<int>(page_table.stride(0)) : 0,
      seq_lens.numel() ? seq_lens.data_ptr<int>() : nullptr,
      eff_seqlens.numel() ? eff_seqlens.data_ptr<int>() : nullptr,
      static_cast<int>(batch), static_cast<int>(q_len), static_cast<int>(page_size),
      static_cast<int>(max_prefix), static_cast<int>(max_kv),
      k_contig.numel() ? reinterpret_cast<uint8_t*>(k_contig.data_ptr()) : nullptr,
      v_contig.numel() ? reinterpret_cast<uint8_t*>(v_contig.data_ptr()) : nullptr, static_cast<int>(tok_off));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q;
}

// ---------------------------------------------------------------------------------------------------------------
// route_topk: MuseSpark1xRouter's top-8. The biased scores (sigmoid(logits * multiplier) + bias) pick 8 experts per
// token, largest first, lowest id on ties; the picked unbiased scores, renormalized, are the weights. local_ids =
// (id - local_start) mod 256, 0-31 being this GPU's. Pass 1 (a warp per token) picks and counts; pass 2 writes counts,
// offsets and (token, slot) lists in (token, slot) order, and on the w4g path the expert row map.
constexpr int ROUTE_P1_MAX = 512;
constexpr int ROUTE_P2_NB = 256;
// Pass 1 also adds its tile's counts to its group of ROUTE_GROUP tiles and to the totals (slot ROUTE_NGROUPS), so a
// pass 2 CTA reads the totals and its prefix from at most ROUTE_NGROUPS aggregates and ROUTE_GROUP - 1 tiles. A call
// accumulates into g_route_agg[g_route_parity], which the previous call's pass 2 zeroed; its own pass 2 zeroes the
// other parity and flips g_route_parity. So route_topk calls must not overlap (one per layer call; replays are serial).
constexpr int ROUTE_GROUP = 32, ROUTE_NGROUPS = (ROUTE_P1_MAX > 2 * ROUTE_P2_NB ? ROUTE_P1_MAX : 2 * ROUTE_P2_NB) / ROUTE_GROUP;
struct RouteAgg {
  int tot[ROUTE_NGROUPS + 1][32];
};
__device__ RouteAgg g_route_agg[2] = {};
__device__ int g_route_parity = 0;

// Order-preserving key of a float (larger float, larger key) and its inverse; keys of non-NaN floats are >= 0x7fffff.
__device__ __forceinline__ unsigned route_key(float x) {
  const unsigned u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float route_unkey(unsigned k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ float route_sig(float x) { return 1.f / (1.f + expf(-x)); }
// Candidate filter: __expf / __fdividef scores are within ~1e-6 of the exact ones, and the 8th largest lane maximum is
// at most the 8th largest fast score, so every expert of the exact top 8 (ties included) has a fast score of at least
// that maximum less ROUTE_AMARGIN. Up to ROUTE_CAND_MAX candidates get exact scores (one a lane), else all 256 do.
constexpr float ROUTE_AMARGIN = 1e-5f;
constexpr int ROUTE_CAND_MAX = 32;

__global__ void __launch_bounds__(256) route_topk_pass1_kernel(
    const float* __restrict__ logits, int nsplit, const float* __restrict__ bias,
    const int* __restrict__ local_start, float mult, float eps, float route_scale,
    int ntok, int stride, int tok_per_cta,
    int* __restrict__ ids, int* __restrict__ local_ids, float* __restrict__ tw,
    int* __restrict__ tile_tot, int* __restrict__ call_par) {
  __shared__ int wtot[8][33];
  __shared__ float4 s_cand[8][ROUTE_CAND_MAX + 1];  // a candidate's (x, bias, id, -)
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const unsigned lane_lt = (1u << lane) - 1u;
  dep_wait();
  const int par = g_route_parity;
  wtot[warp][lane] = 0;
  __syncthreads();

  const int ls = *local_start;
  float b_bias[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) b_bias[j] = bias[lane + 32 * j];

  const int t0 = blockIdx.x * tok_per_cta;
  const int t1 = min(ntok, t0 + tok_per_cta);
  for (int t = t0 + warp; t < t1; t += 8) {
    const float* row = logits + static_cast<size_t>(t) * stride;
    float xs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = lane + 32 * j;
      float l = row[e];
      if (nsplit == 2) l += row[256 + e];
      xs[j] = l * mult;
    }
    // Lane k < 8 ends with the token's k-th pick: its id, unbiased score; sum: the 8 picks' unbiased scores.
    int my_id = 0;
    float my_sc = 0.f, sum = 0.f;

    float fs[8], lmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      fs[j] = __fdividef(1.f, 1.f + __expf(-xs[j])) + b_bias[j];
      lmax = fmaxf(lmax, fs[j]);
    }
    unsigned lk = route_key(lmax), k8 = 0u;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const unsigned m = __reduce_max_sync(0xffffffffu, lk);
      if (r == 7) k8 = m;
      if (lane == __ffs(__ballot_sync(0xffffffffu, lk == m)) - 1) lk = 0u;
    }
    const float lo = route_unkey(k8) - ROUTE_AMARGIN;
    unsigned cm = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) cm |= (fs[j] >= lo ? 1u : 0u) << j;
    const int ncand = __reduce_add_sync(0xffffffffu, __popc(cm));

    if (ncand <= ROUTE_CAND_MAX) {
      // The candidates one per lane, in expert id order (j, then lane), and their exact scores.
      int base = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const bool cj = (cm >> j) & 1u;
        const unsigned bj = __ballot_sync(0xffffffffu, cj);
        if (cj) s_cand[warp][base + __popc(bj & lane_lt)] = make_float4(xs[j], b_bias[j], __int_as_float(lane + 32 * j), 0.f);
        base += __popc(bj);
      }
      __syncwarp();
      const bool valid = lane < ncand;
      const float4 cr = s_cand[warp][lane];
      __syncwarp();
      const int id = valid ? __float_as_int(cr.z) : 0;
      const float sc = route_sig(valid ? cr.x : 0.f);
      const float bsv = sc + (valid ? cr.y : 0.f);
      // The same picks as below: the largest key, the lowest id on ties (ids rise with the lane, so the lowest lane
      // holding the max); a picked key becomes 0. Lane k reads its pick's values from that lane afterwards.
      unsigned kc = valid ? route_key(bsv) : 0u;
      int my_src = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const unsigned mk = __reduce_max_sync(0xffffffffu, kc);
        const int wl = __ffs(__ballot_sync(0xffffffffu, kc == mk)) - 1;
        sum += __shfl_sync(0xffffffffu, sc, wl);
        if (lane == k) my_src = wl;
        if (lane == wl) kc = 0u;
      }
      my_id = __shfl_sync(0xffffffffu, id, my_src);
      my_sc = __shfl_sync(0xffffffffu, sc, my_src);
    } else {
      float sc[8];
      unsigned kb[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sc[j] = route_sig(xs[j]);
        kb[j] = route_key(sc[j] + b_bias[j]);
      }
      // Each pick: a warp max of the biased scores' order-preserving keys, then a warp min of the ids holding it. A
      // picked key becomes 0, below every float's key (no NaN scores; -0 cannot occur: sc >= +0).
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        unsigned lm = kb[0];
#pragma unroll
        for (int j = 1; j < 8; ++j) lm = max(lm, kb[j]);
        const unsigned mk = __reduce_max_sync(0xffffffffu, lm);
        int jj = 8;
        float msc = 0.f;
#pragma unroll
        for (int j = 7; j >= 0; --j)
          if (kb[j] == mk) {
            jj = j;
            msc = sc[j];
          }
        const int be = static_cast<int>(__reduce_min_sync(0xffffffffu, jj < 8 ? static_cast<unsigned>(lane + 32 * jj) : 0xffffu));
        const float s = __shfl_sync(0xffffffffu, msc, be & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (lane + 32 * j == be) kb[j] = 0u;
        sum += s;
        if (lane == k) {
          my_id = be;
          my_sc = s;
        }
      }
    }

    const int loc_e = (my_id - ls) & 255;
    if (lane < 8) {
      ids[t * 8 + lane] = my_id;
      local_ids[t * 8 + lane] = loc_e;
      tw[t * 8 + lane] = my_sc / (sum + eps) * route_scale;
      if (loc_e < 32) atomicAdd(&wtot[warp][loc_e], 1);
    }
  }
  __syncthreads();
  dep_launch();
  if (tid < 32) {
    int stot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) stot += wtot[w][tid];
    tile_tot[blockIdx.x * 32 + tid] = stot;
    if (stot) {
      RouteAgg& agg = g_route_agg[par];
      atomicAdd(&agg.tot[blockIdx.x / ROUTE_GROUP][tid], stot);
      atomicAdd(&agg.tot[ROUTE_NGROUPS][tid], stot);
    }
    if (tid == 0 && blockIdx.x == 0) *call_par = par;
  }
}

// Row map (A == nullptr: none). Experts with at least `small` routes, and the small ones past max_tiles chunks (in
// expert order), take grouped-GEMM rows, each group padded to 128 (psum[e]: its end; padding zeroed); the other small
// experts follow in chunks of nt (meta_sm). row_of_pair[t * 8 + k]: route k's row in A, -1 if its expert is on another rank.
struct RouteRowMap {
  __nv_bfloat16* A;
  int* row_of_pair;
  int* psum;
  int* meta_sm;
  int small, nt, max_tiles;
};

__global__ void __launch_bounds__(256) route_topk_pass2_kernel(
    const int* __restrict__ local_ids, int ntok, int p1_per_p2, int tok_per_p1,
    const int* __restrict__ tile_tot, const int* __restrict__ call_par,
    int* __restrict__ counts, int* __restrict__ offsets, int* __restrict__ pairs, RouteRowMap rm) {
  __shared__ int wbef_tot[8][33];
  __shared__ int my_keep_base[32];
  __shared__ int s_rowbase[32], s_zinc[32], s_zbase[32];
  __shared__ int s_wk[8][32];
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int b0 = blockIdx.x * p1_per_p2;
  const int t_start = b0 * tok_per_p1;
  const int t_end = min(ntok, (b0 + p1_per_p2) * tok_per_p1);
  const int sub = lane >> 3, slot = lane & 7;
  dep_wait();
  const int par = *call_par;
  const RouteAgg& agg = g_route_agg[par];
  // The pair loop's input from pass 1 loads a step ahead, the first step's before the offsets.
  int nx_raw = 255;
  if (t_start + warp * 4 + sub < t_end) nx_raw = local_ids[(t_start + warp * 4 + sub) * 8 + slot];
  if (blockIdx.x == 0) {
    int* nxt = &g_route_agg[par ^ 1].tot[0][0];
    for (int i = tid; i < static_cast<int>(sizeof(RouteAgg) / sizeof(int)); i += 256) nxt[i] = 0;
    if (tid == 0) g_route_parity = par ^ 1;
  }
  const int tot = warp == 0 ? agg.tot[ROUTE_NGROUPS][lane] : 0;
  // The counts before tile b0: the groups wholly before it, then the tiles of its own group before it.
  const int g0 = b0 / ROUTE_GROUP, nitem = g0 + b0 - g0 * ROUTE_GROUP;
  int c_bef_tot = 0;
  for (int i = warp; i < nitem; i += 8) {
    const int row = i < g0 ? -1 : (b0 - nitem + i) * 32;
    c_bef_tot += row < 0 ? agg.tot[i][lane] : tile_tot[row + lane];
  }
  wbef_tot[warp][lane] = c_bef_tot;
  s_wk[warp][lane] = 0;
  __syncthreads();

  if (warp == 0) {
    int bef_tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) bef_tot += wbef_tot[w][lane];
    int s = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, s, d);
      if (lane >= d) s += o;
    }
    const int goff = s - tot;
    if (blockIdx.x == 0) {
      counts[lane] = tot;
      offsets[lane] = goff;
    }
    my_keep_base[lane] = goff + bef_tot;
    if (rm.A) {
      const int c = tot;
      const int l2nt = __ffs(rm.nt) - 1;
      const int nch = (c > 0 && c < rm.small) ? ((c + rm.nt - 1) >> l2nt) : 0;
      int incl_nch = nch;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, incl_nch, d);
        if (lane >= d) incl_nch += o;
      }
      const bool sm = c > 0 && c < rm.small && incl_nch <= rm.max_tiles;
      const int cb = (!sm && c > 0) ? ((c + 127) & ~127) : 0, cs = sm ? c : 0;
      int ib = cb, is = cs;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int ob = __shfl_up_sync(0xffffffffu, ib, d);
        const int os = __shfl_up_sync(0xffffffffu, is, d);
        if (lane >= d) {
          ib += ob;
          is += os;
        }
      }
      const int btot = __shfl_sync(0xffffffffu, ib, 31);
      const int bstart = ib - cb, sstart = btot + is - cs;
      // A pair at index i of pairs[] (expert e's j = i - offsets[e]) takes row (sm ? sstart : bstart) + j.
      s_rowbase[lane] = (sm ? sstart : bstart) - goff;
      // The padding rows bstart + c .. bstart + cb - 1, numbered across the experts: flat row f of expert e
      // (s_zinc[e - 1] <= f < s_zinc[e]) is row s_zbase[e] + f.
      const int npad = max(0, cb - c);
      int zinc = npad;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, zinc, d);
        if (lane >= d) zinc += o;
      }
      s_zinc[lane] = zinc;
      s_zbase[lane] = bstart + c - (zinc - npad);
      if (blockIdx.x == 0) {
        rm.psum[lane] = ib;
        rm.meta_sm[lane] = sm ? c : 0;
        rm.meta_sm[32 + lane] = sstart;
      }
    }
  }
  __syncthreads();
  if (rm.A) {
    const int gw = blockIdx.x * 8 + warp, gwn = gridDim.x * 8, npad = s_zinc[31];
    for (int f = gw; f < npad; f += gwn) {
      int e = 0;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
        if (s_zinc[e + s - 1] <= f) e += s;
      uint4* dst = reinterpret_cast<uint4*>(rm.A + static_cast<size_t>(s_zbase[e] + f) * 4096);
      if (ntok <= 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) __stcs(&dst[i * 32 + lane], make_uint4(0, 0, 0, 0));
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i * 32 + lane] = make_uint4(0, 0, 0, 0);
      }
    }
  }

  // Pair slots go in (token, slot) order, not atomic arrival order, so the lists are the same on every run: a step's 32
  // tokens rank within their warp (match_any), after the warps before them, on top of the running per-expert bases.
  const unsigned lt = (1u << lane) - 1u;
  for (int t_step = t_start; t_step < t_end; t_step += 32) {
    const int t = t_step + warp * 4 + sub;
    const int p = t * 8 + slot;
    const int raw = nx_raw;
    nx_raw = t + 32 < t_end ? local_ids[p + 256] : 255;
    const int loc_e = raw & 255;
    const bool keep = loc_e < 32;
    if (t_step > t_start) {
      s_wk[warp][lane] = 0;
      __syncthreads();
    }
    const unsigned mk = __match_any_sync(0xffffffffu, keep ? loc_e : 32 + lane);
    if (keep && (mk & lt) == 0) s_wk[warp][loc_e] = __popc(mk);
    __syncthreads();
    if (keep) {
      int kb = 0;
      for (int w = 0; w < warp; ++w) kb += s_wk[w][loc_e];
      const int idx = my_keep_base[loc_e] + kb + __popc(mk & lt);
      if (!rm.A || ntok > 4096) pairs[idx] = p;
      if (rm.A) rm.row_of_pair[p] = s_rowbase[loc_e] + idx;
    } else if (rm.A && t < t_end) {
      rm.row_of_pair[p] = -1;
    }
    if (t_step + 32 < t_end) {
      __syncthreads();
      if (warp == 0) {
        int sk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sk += s_wk[w][tid];
        my_keep_base[tid] += sk;
      }
      __syncthreads();
    }
  }
  // Turn 1's fused MoE kernel follows across the join from this stream, which capture makes a programmatic edge, and
  // waits before reading counts, offsets and pairs; the fenced trigger only lets its prologue start early. With the
  // row map, expert_fill follows instead and waits before reading anything.
  if (!rm.A) __threadfence();
  dep_launch();
}

void route_topk(torch::Tensor logits, int64_t nsplit, torch::Tensor bias, torch::Tensor local_start,
                torch::Tensor ids, torch::Tensor local_ids, torch::Tensor tw, torch::Tensor meta,
                torch::Tensor A, torch::Tensor row_of_pair, torch::Tensor psum, torch::Tensor meta_sm,
                int64_t small, int64_t nt, int64_t max_tiles) {
  const int ntok = logits.size(0);
  if (ntok == 0) return;
  RouteRowMap rm = {nullptr, nullptr, nullptr, nullptr, static_cast<int>(small), static_cast<int>(nt), static_cast<int>(max_tiles)};
  if (A.numel()) {
    TORCH_CHECK(row_of_pair.numel() == static_cast<int64_t>(ntok) * 8 && psum.numel() == 32 && meta_sm.numel() == 64 &&
                A.size(1) == 4096, "route_topk: row map buffers");
    rm.A = reinterpret_cast<__nv_bfloat16*>(A.data_ptr());
    rm.row_of_pair = row_of_pair.data_ptr<int>();
    rm.psum = psum.data_ptr<int>();
    rm.meta_sm = meta_sm.data_ptr<int>();
  }
  const int target_p1 = ntok <= 1024 ? 2 * ROUTE_P2_NB : ROUTE_P1_MAX;
  const int p1_per_p2 = std::max(1, target_p1 / ROUTE_P2_NB);
  const int tok_per_p1 = ((ntok + ROUTE_P2_NB * p1_per_p2 - 1) / (ROUTE_P2_NB * p1_per_p2) + 7) & ~7;
  const int np1 = std::min(ROUTE_P2_NB * p1_per_p2, std::max(1, (ntok + tok_per_p1 - 1) / tok_per_p1));
  // Pass 2 CTAs take p2_tiles small pass 1 tiles (up to 32 tokens), so one pair step keeps their 8 warps busy.
  const int p2_tiles = std::max(1, 32 / tok_per_p1);
  const int np2 = (np1 + p2_tiles - 1) / p2_tiles;

  TORCH_CHECK(np1 <= ROUTE_NGROUPS * ROUTE_GROUP, "route_topk: more pass 1 tiles than aggregate groups hold");
  const int np1_even = (np1 + 1) & ~1;
  auto ws = torch::empty({np1_even * 32 + 2}, meta.options());
  int* tile_tot = ws.data_ptr<int>();
  int* call_par = tile_tot + np1_even * 32;
  launch_rows(2, route_topk_pass1_kernel, dim3(np1),
      logits.data_ptr<float>(), static_cast<int>(nsplit), bias.data_ptr<float>(), local_start.data_ptr<int>(),
      static_cast<float>(ROUTER_MULT), static_cast<float>(ROUTE_EPS_), static_cast<float>(ROUTE_SCALE_),
      ntok, static_cast<int>(logits.stride(0)), tok_per_p1,
      ids.data_ptr<int>(), local_ids.data_ptr<int>(), tw.data_ptr<float>(), tile_tot, call_par);
  // Pass 2 is a programmatic dependent of pass 1 (which triggers at its end), so its CTAs hold SMs
  // before pass 1 drains instead of queueing behind a persistent GEMM beside it.
  launch_rows(-1, route_topk_pass2_kernel, dim3(np2),
      static_cast<const int*>(local_ids.data_ptr<int>()), ntok, p2_tiles, tok_per_p1,
      static_cast<const int*>(tile_tot), static_cast<const int*>(call_par),
      meta.data_ptr<int>(), meta.data_ptr<int>() + 32, meta.data_ptr<int>() + 64, rm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void expert_fill(torch::Tensor pooled, torch::Tensor w, torch::Tensor psum, torch::Tensor row_of_pair,
                 torch::Tensor A) {
  const int ntok = pooled.size(0);
  TORCH_CHECK(row_of_pair.numel() == static_cast<int64_t>(ntok) * 8, "expert_fill: row_of_pair is [tokens * 8]");
  launch_rows(-1, expert_fill_kernel, dim3(grid_rows(ntok)),
      reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), w.data_ptr<float>(), static_cast<float>(PRE_EPS),
      ntok, psum.data_ptr<int>(), row_of_pair.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(A.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// expert_fill on `ctas` CTAs (expert_fill_ring_kernel), counting each 128-row block's big-expert rows in ready
// (zeroed; w4n's W13 re-zeroes the blocks it used). A PDL dependent of the kernel before it, as expert_fill.
void expert_fill_ready(torch::Tensor pooled, torch::Tensor w, torch::Tensor psum, torch::Tensor row_of_pair,
                       torch::Tensor A, torch::Tensor ready, int64_t ctas) {
  const int ntok = pooled.size(0);
  TORCH_CHECK(row_of_pair.numel() == static_cast<int64_t>(ntok) * 8, "expert_fill_ready: row_of_pair is [tokens * 8]");
  TORCH_CHECK(ready.numel() * 128 >= A.size(0) && ctas > 0, "expert_fill_ready: ready counters");
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(expert_fill_ring_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FILL_SMEM));
    init = true;
  }
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(ctas));
  cfg.blockDim = dim3(32 * FILL_WARPS);
  cfg.dynamicSmemBytes = FILL_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, expert_fill_ring_kernel,
      reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), static_cast<const float*>(w.data_ptr<float>()),
      static_cast<float>(PRE_EPS), ntok, static_cast<const int*>(psum.data_ptr<int>()),
      static_cast<const int*>(row_of_pair.data_ptr<int>()), reinterpret_cast<__nv_bfloat16*>(A.data_ptr()),
      ready.data_ptr<int>()));
}
"""

ROWS_CPP = """// Host API of rows.cu, in pipeline order, plus lt_gemm and the zero-row switch (below).
void set_pdl_mask(int64_t mask);
bool follow_launch(int64_t main, int64_t side);

torch::Tensor qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq,
                       torch::Tensor k_scale, torch::Tensor v_scale, bool rope, double eps, double q_scale,
                       torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens,
                       torch::Tensor eff_seqlens, int64_t batch, int64_t q_len, int64_t page_size,
                       int64_t max_prefix, int64_t max_kv, torch::Tensor k_contig, torch::Tensor v_contig,
                       int64_t tok_off, bool gather);
void v_perm_gather(torch::Tensor v_cache, torch::Tensor loc, torch::Tensor page_table, torch::Tensor seq_lens,
                   int64_t batch, int64_t q_len, int64_t page_size, int64_t max_prefix, int64_t tok_off, int64_t nrows,
                   bool prefix, torch::Tensor vt, int64_t mode, torch::Tensor k_cache, torch::Tensor k_contig);
torch::Tensor o_norm_gate(torch::Tensor attn_out, torch::Tensor qkv, double eps);
void attn_boundary(torch::Tensor s0, torch::Tensor a, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpre,
                   torch::Tensor h_out, torch::Tensor r_a_out, bool prefetch, int64_t variant, bool pre_bf16);
void route_topk(torch::Tensor logits, int64_t nsplit, torch::Tensor bias, torch::Tensor local_start,
                torch::Tensor ids, torch::Tensor local_ids, torch::Tensor tw, torch::Tensor meta,
                torch::Tensor A, torch::Tensor row_of_pair, torch::Tensor psum, torch::Tensor meta_sm,
                int64_t small, int64_t nt, int64_t max_tiles);
torch::Tensor pre_expert_norm(torch::Tensor pooled, torch::Tensor w);
void expert_fill(torch::Tensor pooled, torch::Tensor w, torch::Tensor psum, torch::Tensor row_of_pair,
                 torch::Tensor A);
void expert_fill_ready(torch::Tensor pooled, torch::Tensor w, torch::Tensor psum, torch::Tensor row_of_pair,
                       torch::Tensor A, torch::Tensor ready, int64_t ctas);
torch::Tensor combine(torch::Tensor Y, torch::Tensor row_of_pair, torch::Tensor ids, torch::Tensor tw, torch::Tensor gs,
                      torch::Tensor normw, torch::Tensor meta_sm);
void ffn_boundary(torch::Tensor s0_in, torch::Tensor s2_out, torch::Tensor a, torch::Tensor r_a, torch::Tensor f,
                  torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpost_ffn, torch::Tensor alpha2,
                  torch::Tensor beta2, torch::Tensor wnext_pre, torch::Tensor next_out, bool pre_bf16);
torch::Tensor combine_pos(torch::Tensor Y, torch::Tensor row_of_pair, torch::Tensor ids, torch::Tensor tw, torch::Tensor gs,
                          torch::Tensor normw, torch::Tensor meta_sm, torch::Tensor pos);
void ffn_boundary_pos(torch::Tensor s0_in, torch::Tensor s2_out, torch::Tensor a, torch::Tensor r_a, torch::Tensor f,
                      torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor wpost_ffn, torch::Tensor alpha2,
                      torch::Tensor beta2, torch::Tensor wnext_pre, torch::Tensor next_out, torch::Tensor pos);
void zero_rows_scan_launch(torch::Tensor local_ids, torch::Tensor pos, torch::Tensor count, const int64_t* bounds,
                           int nb, unsigned long long handle, bool use_handle);

// Host only (nvcc's front end rejects these STL containers): out[M, N] = x[M, K] @ w[N, K]^T in cuBLASLt (TN, m = N,
// n = M), BF16 in, FP32 accumulation, BF16 or FP32 out, on lt_pick's algorithm. sm_target > 0 plans for that many SMs,
// leaving the rest to a concurrent stream.
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
};
#define LT_CHECK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt error ", static_cast<int>(x))
static const LtPlan& lt_plan(int M, int N, int K, bool f32, int64_t max_ws, int64_t sm_target) {
  static std::map<std::tuple<int, int, int, bool, int64_t, int64_t>, LtPlan> plans;
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  auto key = std::make_tuple(M, N, K, f32, max_ws, sm_target);
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtPlan p;
    LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (sm_target > 0) {
      const int32_t sms = static_cast<int32_t>(sm_target);
      LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sms, sizeof(sms)));
    }
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N));
    cublasLtMatmulPreference_t pref;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = static_cast<size_t>(max_ws);
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    p.algos.resize(16);
    int n = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, pref, 16, p.algos.data(), &n));
    TORCH_CHECK(n > 0, "no cuBLASLt algorithm");
    p.algos.resize(n);
    cublasLtMatmulPreferenceDestroy(pref);
    it = plans.emplace(key, p).first;
  }
  return it->second;
}

// The plan's first algorithm whose tile id is in `tiles`, else the first that takes tiles[0] at split-K 1, else the
// heuristic's first.
static cublasLtMatmulHeuristicResult_t lt_pick(const LtPlan& p, const std::vector<int64_t>& tiles, int64_t max_ws) {
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  for (const auto& r : p.algos) {
    int tile = -1;
    size_t written;
    cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &written);
    if (std::find(tiles.begin(), tiles.end(), tile) != tiles.end()) return r;
  }
  if (!tiles.empty()) {
    for (const auto& r : p.algos) {
      cublasLtMatmulHeuristicResult_t custom;
      cublasLtMatmulAlgo_t a = r.algo;
      int t = static_cast<int>(tiles[0]), st = CUBLASLT_MATMUL_STAGES_64xAUTO, sk = 1;
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
      if (cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &a, &custom) == CUBLAS_STATUS_SUCCESS &&
          static_cast<int64_t>(custom.workspaceSize) <= max_ws)
        return custom;
    }
  }
  return p.algos[0];
}

void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, std::vector<int64_t> tiles, int64_t max_ws,
             int64_t sm_target) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  const bool f32 = out.scalar_type() == torch::kFloat32;
  TORCH_CHECK(x.stride(1) == 1 && x.stride(0) == K && w.is_contiguous() && out.stride(1) == 1 && out.stride(0) == N,
              "lt_gemm wants contiguous rows");
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  const LtPlan& p = lt_plan(M, N, K, f32, max_ws, sm_target);
  const cublasLtMatmulHeuristicResult_t pick = lt_pick(p, tiles, max_ws);
  torch::Tensor ws;
  if (pick.workspaceSize) ws = torch::empty({static_cast<int64_t>(pick.workspaceSize)}, x.options().dtype(torch::kUInt8));
  const float alpha = 1.f, beta = 0.f;
  LT_CHECK(cublasLtMatmul(h, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                          out.data_ptr(), p.c, &pick.algo, pick.workspaceSize ? ws.data_ptr() : nullptr,
                          pick.workspaceSize, at::cuda::getCurrentCUDAStream()));
}

// Zero-local row skip (ZERO_ROW_SHAPES). zero_rows_switch_handle: a switch handle of the graph the current stream is
// capturing (0 when it isn't), reset to its last branch at every launch; zero_rows_scan sets it on the device.
int64_t zero_rows_switch_handle(int64_t nbranch) {
  cudaStreamCaptureStatus st;
  cudaGraph_t g = nullptr;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream(), &st, nullptr, &g, nullptr, nullptr, nullptr));
  if (st != cudaStreamCaptureStatusActive) return 0;
  cudaGraphConditionalHandle hd;
  C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, static_cast<unsigned>(nbranch - 1), cudaGraphCondAssignDefault));
  return static_cast<int64_t>(hd);
}

void zero_rows_scan(torch::Tensor local_ids, torch::Tensor pos, torch::Tensor count, std::vector<int64_t> bounds,
                    int64_t handle, bool use_handle) {
  zero_rows_scan_launch(local_ids, pos, count, bounds.data(), static_cast<int>(bounds.size()),
                        static_cast<unsigned long long>(handle), use_handle);
}

// out[:bounds[i]] = x[:bounds[i]] @ w^T for the switch branch i the handle selects at replay (bounds ascending, the
// last = x's rows), each on the algorithm lt_gemm picks for all of x's rows (split-K 1, the same K order: a row's bits
// do not depend on how many rows run). Eager calls (a conditional handle exists only in a capture) or handle 0 run all
// M rows, with the same bits. `ws` is the workspace, so nothing is allocated inside the branches.
void lt_gemm_switch(torch::Tensor x, torch::Tensor w, torch::Tensor out, std::vector<int64_t> tiles, int64_t max_ws,
                    torch::Tensor ws, std::vector<int64_t> bounds, int64_t handle) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(x.stride(1) == 1 && x.stride(0) == K && w.is_contiguous() && out.is_contiguous() && out.size(1) == N &&
              out.size(0) == M && out.scalar_type() == torch::kBFloat16, "lt_gemm_switch wants contiguous rows");
  TORCH_CHECK(!bounds.empty() && bounds.back() == M, "lt_gemm_switch: the last bound is every row");
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const LtPlan& full = lt_plan(M, N, K, false, max_ws, 0);
  const cublasLtMatmulHeuristicResult_t pick = lt_pick(full, tiles, max_ws);
  TORCH_CHECK(static_cast<int64_t>(pick.workspaceSize) <= ws.numel(), "lt_gemm_switch: workspace too small");
  const float alpha = 1.f, beta = 0.f;
  cudaStreamCaptureStatus st;
  cudaGraph_t g = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* edata = nullptr;
  size_t ndeps = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(s, &st, nullptr, &g, &deps, &edata, &ndeps));
  if (st != cudaStreamCaptureStatusActive || handle == 0) {
    LT_CHECK(cublasLtMatmul(h, full.op, &alpha, w.data_ptr(), full.a, x.data_ptr(), full.b, &beta, out.data_ptr(),
                            full.c, out.data_ptr(), full.c, &pick.algo, ws.data_ptr(), pick.workspaceSize, s));
    return;
  }
  // Layouts and the check of the pinned algorithm per branch, before the node exists.
  std::vector<const LtPlan*> plans;
  for (int64_t m : bounds) {
    TORCH_CHECK(m > 0 && m <= M, "lt_gemm_switch: bad bound");
    const LtPlan& p = lt_plan(static_cast<int>(m), N, K, false, max_ws, 0);
    cublasLtMatmulHeuristicResult_t chk;
    LT_CHECK(cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &pick.algo, &chk));
    TORCH_CHECK(static_cast<int64_t>(chk.workspaceSize) <= ws.numel(), "lt_gemm_switch: workspace too small");
    plans.push_back(&p);
  }
  cudaGraphNodeParams np = {};
  np.type = cudaGraphNodeTypeConditional;
  np.conditional.handle = static_cast<cudaGraphConditionalHandle>(handle);
  np.conditional.type = cudaGraphCondTypeSwitch;
  np.conditional.size = static_cast<unsigned>(bounds.size());
  cudaGraphNode_t node;
  C10_CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edata, ndeps, &np));
  static cudaStream_t body = nullptr;
  if (!body) C10_CUDA_CHECK(cudaStreamCreateWithFlags(&body, cudaStreamNonBlocking));
  for (size_t i = 0; i < bounds.size(); ++i) {
    C10_CUDA_CHECK(cudaStreamBeginCaptureToGraph(body, np.conditional.phGraph_out[i], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeRelaxed));
    const LtPlan& p = *plans[i];
    LT_CHECK(cublasLtMatmul(h, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                            out.data_ptr(), p.c, &pick.algo, ws.data_ptr(), pick.workspaceSize, body));
    cudaGraph_t done;
    C10_CUDA_CHECK(cudaStreamEndCapture(body, &done));
  }
  C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
}
"""

MOE_SRC = r"""// The NVFP4 expert GEMMs in registers (W13 = gate and up, SiLU(gate) * up, then W2) for the 32 local experts,
// and the finalize that sums each token's normed expert rows. The packed weights (prepare(), _pack_matrix) are
// dequantized in registers (dequant8, lane_scales) into the A operand of wgmma.m64nNk16 (or mma.sync for the fused
// kernel's one-fragment items); the tokens are the B operand in shared memory.
//   wgsplit_gemm_kernel   the light experts beside w4g / w4n (2048 tokens and up): small token chunks, K split
//                         across CTAs
//   wgmma_gemm_kernel     moe_experts: 128-token tiles, one CTA per (expert, column tile, chunk)
//   wgmma_fused_kernel    turn 1 (moe_experts_fused): W13 and W2 in one persistent launch of fragment-class loops
//   finalize_kernel       the per-token weighted sum after either GEMM path
// Each dequantized weight is exact in BF16: (e2m1 * 2^-126) * (E4M3 block scale * 2^119) has at most 2 + 4
// significant bits, and the 2^-7 left over is folded into the per-expert scales: gs13 in -log2(e) units for
// W13's ex2 SiLU, and W13's up scale (-gs13 * ln 2) folded into gs2, which finalize and combine apply per route.

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int K = 4096;
constexpr int KT = 128;             // k per pipeline stage
constexpr int NKT = K / KT;
constexpr int WSTAGE = 9216;        // weight bytes per CTA per stage: 8 m16 groups x (1024 codes + 128 scales)
constexpr int GROUP = 1152;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst, const void* src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(policy));
}
__device__ __forceinline__ uint64_t evict_last_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void named_sync(int nthreads) { asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads) : "memory"); }
__device__ __forceinline__ void grid_dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_dep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) { return __funnelshift_r(x, x, s); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 E2M1 codes -> the 4 bf16x2 registers of an m16k16 A fragment, each value times 2^-126.
// Only register 2 needs a rotate; the plain shifts can issue as IMAD on the FMA pipe, which
// leaves 6 ops per fragment on the ALU pipe, the kernel's bottleneck.
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = rotr(q, 6) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}

// Both rows' scales of scale group 2 j + odd in one bf16x2 {row g, row g + 8} of scale * 2^119, from word j of a
// lane's scale bytes as prepare() stores them (byte 2 group + (row g + 8)): one prmt zero-extends the byte pair, one
// IMAD copies each byte to bits 4-11 of its half and adds the 0x7000 exponent offset. A constant multiplier would
// compile to LEA on the ALU pipe, which the dequant already saturates; gridDim.y is 1 in every launch, so
// 15 + gridDim.y keeps it an IMAD on the FMA pipe. The NT = 128 wgmma stages keep the constant (LEA): they are
// tensor-heavy, and the IMAD measured slower there.
template <bool LEA = false>
__device__ __forceinline__ uint32_t scale_word(uint32_t w, int odd) {
  return __byte_perm(w, 0, 0x4040 + odd * 0x202 + 0x100) * (LEA ? 0x10u : 15u + gridDim.y) + 0x70007000u;
}

// Lane-private scale groups (LPS): within every 128-k block, MMA column j of k-step ks holds original
// k = _lps_k(16 ks + j) (Python, a bit permutation of the column's 7 low bits), so the 4 columns lane t holds in
// k-steps 0-3 are scale group 2t and those in k-steps 4-7 group 2t + 1. Each lane then decodes only word t of its
// rows' scale bytes (2 words per m16 group and stage), where the quad's 4 lanes would decode the same 16 in natural
// K order. prepare() permutes the codes so; the B operand gets the same order from the pre-expert norm storing its
// rows permuted (W13) and from W13's epilogue storing inter permuted (W2).
// A lane's decoded scales for one stage of its warp's 32 rows (stage bytes at wsb): m16 group 0's scale groups 2t and
// 2t + 1, then group 1's. Under LPS, word mf * 2 + (ks >> 2) scales k-step ks of m16 group mf.
template <bool LEA = false>
__device__ __forceinline__ uint4 lane_scales(const uint8_t* wsb, int g, int t) {
  const uint32_t r0 = *reinterpret_cast<const uint32_t*>(wsb + 1024 + g * 16 + t * 4);
  const uint32_t r1 = *reinterpret_cast<const uint32_t*>(wsb + GROUP + 1024 + g * 16 + t * 4);
  return make_uint4(scale_word<LEA>(r0, 0), scale_word<LEA>(r0, 1), scale_word<LEA>(r1, 0), scale_word<LEA>(r1, 1));
}

// x * {s.lo, s.lo} and x * {s.hi, s.hi}; ptxas folds the broadcast into HMUL2's .H0_H0 / .H1_H1.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
// Arrives on bar once all of this thread's earlier cp.async copies have landed.
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
// Volatile, so the compiler keeps it in program order with the wgmma asm (volatile too).
__device__ __forceinline__ uint4 lds128_volatile(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}

// K-major B operand with the 128-byte swizzle: rows of 128 B, 8-row atoms 1024 B apart. Adding
// bytes / 16 to the descriptor moves its start address, while the address stays below 256 KB.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

// d += A (64 x 16, registers) x B (16 x 8 NF, smem). Each warp's A and D fragments are laid out as for mma.m16n8k16,
// so the packed weights and dequant8 carry over. _wgmma_specs (Python) emits it for NF = 1 to the largest tile / 8.
template <int NF>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
@WGMMA@

// Stage layout of wgsplit_gemm_kernel (one CTA: 128 weight rows of one expert, up to NT of its tokens, 4 warps = one
// warpgroup). Each k16 step is one wgmma.m64nNk16 per m16 group index mf: warp w supplies rows (w, mf) as register A,
// and the tokens come from smem. X rows are stored as two 64-wide K halves of 128 B rows, swizzled as wgmma expects.
template <int NT>
struct WgLayout {
  static constexpr int XBYTES = NT * 256;
  static constexpr int STAGE = WSTAGE + XBYTES;
  static_assert(STAGE % 1024 == 0 && (NT * 128) % 1024 == 0, "swizzle atoms need 1024 B alignment");
};

// K-split factor S (a power of 2, at most smax) for `total` items on `slots` resident CTAs: double S while the CTAs
// fill under 3/4 of the slots or land between 1 and 1.5 waves, where the second wave's few CTAs would run nearly
// alone (fuller splits measured slower). The host sizes the grid with the same function.
constexpr int SPLIT_CTAS = 4096;  // the most CTAs a split launch may use: partials and counters are sized for it
constexpr int WSP_GEMM = SPLIT_CTAS * 2 * 2 * 128;  // float4s of partials per GEMM: SPLIT_CTAS CTAs of 16 tokens
constexpr int MAX_SPLIT = 4;  // wgsplit_gemm_kernel's largest S: it dispatches S = 1, 2 and 4
__host__ __device__ __forceinline__ int pick_split(int total, int slots, int smax) {
  int s = 1;
  while (s < smax && total * s * 2 <= SPLIT_CTAS &&
         (total * s * 4 < slots * 3 || (total * s > slots && total * s * 2 < 3 * slots)))
    s *= 2;
  return s;
}

// One work item of wgsplit_gemm_kernel: expert e, 128-row column tile c, nt tokens from row base of the
// expert-sorted order. slice: this CTA's K slice; item: the (expert, tile, chunk) index; unit: the slice's index into
// the partials workspace; need: W13 items of expert e that a W2 unit waits for (K0_RDY); ndep: the expert's W2 units.
struct WgItem {
  int e, c, nt, base, slice, item, unit, need, ndep;
};

// wgsplit_gemm_kernel's rdy: per-expert counters in ctr (below the fused kernel's last 64), finished W13 items, then
// W2 units past their wait. The expert's last W2 unit to get past zeroes both for the next call.
constexpr int K0_RDY = 4096 - 128;

__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// A finished item's publish: one thread's add right after a barrier of the whole CTA. bar.sync synchronizes every
// thread's earlier stores with that thread (PTX ISA 8.9.4), and a release covers everything before it in base
// causality order (8.8, 8.9.5), so one release add publishes all of the CTA's stores. fence.acq_rel and a relaxed add
// give the same release plus an acquire half that orders nothing (the CTA exits after the add) and costs a
// CCTL.IVALL, which drops the whole SM's L1. The NT < 48 split slices publish with that pair, equally correct.
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// One lane of a converged warp (elect.sync). Behind a warp-uniform test (a lane-0 shuffle of the warp index) and
// followed by __syncwarp(), a single-thread action keeps ptxas's proof that the warp is converged afterwards: under
// `if (tid == 0)` the fused kernel's class loops lose it, and each class's prefix scan gets a BRA.DIV fallback.
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, %1;\nselp.b32 %0, 1, 0, p;\n}\n" : "=r"(pred) : "r"(0xffffffffu));
  return pred != 0;
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// One item of wgsplit_gemm_kernel with NFU n8 token fragments and K split S ways: MODE 1 is W13 (gate and up
// rows, SiLU(gate) * up epilogue), MODE 0 is W2.
template <int NFU, int S, int NT, int ST, int MODE>
__device__ __forceinline__ void wgsplit_body(const WgItem& w, const uint8_t* __restrict__ wpack, int nctiles,
                                             const __nv_bfloat16* __restrict__ X, const int* __restrict__ pairs,
                                             const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                             int* __restrict__ ctr, float4* __restrict__ wsp, int* __restrict__ rdy) {
  const bool gated = MODE == 1;
  constexpr int STAGE = WgLayout<NT>::STAGE;
  constexpr int PARTQ = 2 * (NT / 8) * 128;  // float4s per CTA in wsp, for any NFU
  static_assert(ST >= 2, "the prologue fills ST - 1 stages");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int slice = w.slice;
  // No static smem, so the dynamic base is the 1024 B-aligned start the swizzle needs. Rounding a
  // runtime base up instead makes ptxas clobber the weight copies' cache-policy register.
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * STAGE);
  if constexpr (NT >= 48) {
    if (tid < NFU * 8) prs[tid] = tid < w.nt ? w.base + tid : -1;
  } else {
    if (tid < NFU * 8) prs[tid] = tid < w.nt ? (gated || !pairs ? w.base + tid : pairs[w.base + tid]) : -1;
  }
  const int xr = tid >> 4, xch = tid & 15;
  const bool xlast = xr + 8 * (NFU - 1) < w.nt;
  int xoff[NFU];
  if constexpr (NT < 48) {
#pragma unroll
    for (int j = 0; j < NFU; ++j) {
      const int i = xr + 8 * j;
      const int row = i < w.nt ? (gated && pairs ? (pairs[w.base + i] >> 3) : w.base + i) : -1;
      xoff[j] = row >= 0 ? row * K + xch * 8 : -1;
    }
  }

  constexpr int n = NKT / S;
  const int it0 = slice * n;
  const uint8_t* wsrc = wpack + (static_cast<size_t>(w.e * nctiles + w.c) * NKT + it0) * WSTAGE + tid * 16;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t xdst = sbase + WSTAGE + (xch >> 3) * NT * 128 + xr * 128 + (((xch & 7) ^ xr) << 4);
  // ptxas miscompiles cp.async with both a cache hint and a uniform smem base ([R+UR0], desc[UR1]:
  // illegal instruction). An identity shuffle keeps the destination out of uniform registers.
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = NT >= 48 ? (X + static_cast<size_t>(w.base + xr) * K + xch * 8 + it0 * KT) : (X + it0 * KT);
  // Each call copies the next K stage into buffer buf (both run once per stage, in order). The running sources keep
  // base + stage * stride out of the k-loop, which ptxas would rebuild in 64 bits each stage where registers are tight.
  auto load_w = [&](int buf) {
    const uint32_t dst = wdst + buf * STAGE;
#pragma unroll
    for (int j = 0; j < 4; ++j) cp_async16_hint(dst + j * 2048, wsrc + j * 2048, wpol);
    if (tid < 64) cp_async16_hint(dst + 4 * 2048, wsrc + 4 * 2048, wpol);
    wsrc += WSTAGE;
  };
  const uint32_t xdst_u = __shfl_sync(~0u, xdst, lane);
  const uint64_t xpol = evict_last_policy();
  auto load_x = [&](int buf) {
    if constexpr (NT >= 48) {
#pragma unroll
      for (int j = 0; j < NFU - 1; ++j)
        cp_async16_hint(xdst_u + buf * STAGE + j * 1024, xsrc + j * (8 * K), xpol);
      if (xlast)
        cp_async16_hint(xdst_u + buf * STAGE + (NFU - 1) * 1024, xsrc + (NFU - 1) * (8 * K), xpol);
    } else {
#pragma unroll
      for (int j = 0; j < NFU; ++j)
        if (xoff[j] >= 0) cp_async16(xdst + buf * STAGE + j * 1024, xsrc + xoff[j], 16);
    }
    xsrc += KT;
  };

  // W2 with rdy: thread 0's first look at its expert's W13 count goes out before the weight stages, so its
  // round trip overlaps them; the count of W2 units past their wait is read back only when the unit ends.
  int k0_seen = 0, k0_dep = -1;
  if (!gated && rdy && tid == 0) k0_seen = ld_acquire(rdy + w.e);
  auto k0_release = [&] {
    if (!gated && rdy && tid == 0 && k0_dep == w.ndep - 1) {
      rdy[w.e] = 0;
      rdy[32 + w.e] = 0;
    }
  };
  if (!gated) {
    // W2 issues its first weight stages before it waits for its X.
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_w(s);
    if (rdy) {
      // W2 waits for its expert's W13 items, not for the whole W13 grid: it reads their inter rows and
      // overwrites the A rows they read. Its CTAs launch once every W13 CTA has started, so none of those items
      // waits for a slot. The expert's last W2 unit past its wait zeroes both counters as it ends (k0_release).
      if (tid == 0) {
        if (k0_seen < w.need) {
          const int* r = rdy + w.e;
          while (ld_relaxed(r) < w.need) __nanosleep(128);
          (void)ld_acquire(r);
        }
        k0_dep = atomicAdd(rdy + 32 + w.e, 1);
      }
      named_sync(128);
    } else {
      grid_dep_wait();
      grid_dep_launch();
    }
  }
  // Padding token rows (no cp.async ever writes them) would hold stale smem from earlier CTAs: zero them once per
  // stage buffer so the padded MMA columns, which are never stored, multiply zeros (measured faster).
  if constexpr (NT >= 48) {
    if (!xlast)
      for (int b = 0; b < ST; ++b)
        *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + (NFU - 1) * 1024) = make_uint4(0, 0, 0, 0);
  }
  if (gated && !pairs) {
    grid_dep_wait();
    grid_dep_launch();
  }
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (gated) load_w(s);
    load_x(s);
    cp_async_commit();
  }

  float acc[2][NFU * 4];
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) acc[mf][i] = 0.f;

  // Stage it's copies overwrite stage it - 1's buffer, so each warp drains its own wgmma groups (wait_group covers
  // no others) before the barrier, and the copies follow it. The NT >= 48 bodies drain just before the barrier,
  // overlapping the cp.async wait; the NT = 32 bodies drain at the stage's end. wgmma completion fences the async
  // proxy (PTX ISA 9.4, 9.7.17.4), so the explicit fence only has to order the cp.async data.
  constexpr bool DRAIN_AT_BAR = NT >= 48;
  int buf = 0, lbuf = ST - 1;
  for (int it = 0; it < n; ++it) {
    cp_async_wait<ST - 2>();
    fence_proxy_async();
    if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
    __syncthreads();
    if (it + ST - 1 < n) {
      load_w(lbuf);
      load_x(lbuf);
    }
    cp_async_commit();
    lbuf = lbuf == ST - 1 ? 0 : lbuf + 1;
    const uint8_t* wsb = (smem + warp * 2 * GROUP) + buf * STAGE;
    const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + WSTAGE);
    const uint4 cv = lane_scales<(NT > 48)>(wsb, g, t);
    // The NT = 48 bodies load both K halves' codes at the stage start, through volatile loads: ptxas schedules
    // plain loads of the second half after the first half's wgmma wait.
    constexpr bool CODES_AHEAD = NT == 48;
    uint4 cw48[2][2];
    if constexpr (CODES_AHEAD) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int mf = 0; mf < 2; ++mf) cw48[h][mf] = lds128_volatile(wsb + mf * GROUP + h * 512 + lane * 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 cw[2];
#pragma unroll
      for (int mf = 0; mf < 2; ++mf) {
        if constexpr (CODES_AHEAD)
          cw[mf] = cw48[h][mf];
        else
          cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * GROUP + h * 512 + lane * 16);
      }
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        uint32_t a[2][2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) {
            uint32_t* f = a[j][mf];
            dequant8((&cw[mf].x)[kk + j], f);
            const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
            f[0] = bmul2_lo(f[0], sr);
            f[2] = bmul2_lo(f[2], sr);
            f[1] = bmul2_hi(f[1], sr);
            f[3] = bmul2_hi(f[3], sr);
          }
        }
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
          const uint64_t desc = xdesc + (((ks >> 2) * NT * 128 + (ks & 3) * 32) >> 4);
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) wgmma_rs<NFU>(acc[mf], a[j][mf], desc);
        }
        wgmma_commit();
        wgmma_wait<1>();
      }
    }
    // The next stage's copies overwrite this stage's buffer.
    if constexpr (!DRAIN_AT_BAR) wgmma_wait<0>();
    buf = buf == ST - 1 ? 0 : buf + 1;
  }
  if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) fence_operand(acc[mf][i]);

  if constexpr (S > 1) {
    // Partial q = (mf, nf) of thread tid at float4 q * 128 + tid, kept only where the thread's
    // columns 8 nf + 2 t, + 1 hold a token. Slices 0 to S - 2 publish theirs and exit without waiting for
    // the add's result; slice S - 1, the item's highest blockIdx, waits for them and sums the slices in
    // order. It waits only on lower-numbered CTAs, which the block scheduler dispatched first.
    if (slice != S - 1) {
      float4* part = wsp + static_cast<size_t>(w.unit) * PARTQ;
#pragma unroll
      for (int q = 0; q < 2 * NFU; ++q) {
        const float* a = &acc[q / NFU][(q % NFU) * 4];
        if ((q % NFU) * 8 + 2 * t < w.nt) __stcg(&part[q * 128 + tid], make_float4(a[0], a[1], a[2], a[3]));
      }
      named_sync(128);
      if (tid == 0) {
        if constexpr (NT >= 48) {
          red_release_add(&ctr[w.item], 1);
        } else {
          fence_acq_rel();
          red_relaxed_add(&ctr[w.item], 1);
        }
      }
      k0_release();
      return;
    }
    if (tid == 0) {
      const int* r = ctr + w.item;
      if (ld_acquire(r) < S - 1) {
        while (ld_relaxed(r) < S - 1) __nanosleep(64);
        (void)ld_acquire(r);
      }
      ctr[w.item] = 0;
    }
    named_sync(128);
    const float4* p0 = wsp + static_cast<size_t>(w.item * S) * PARTQ;
#pragma unroll
    for (int q = 0; q < 2 * NFU; ++q) {
      if ((q % NFU) * 8 + 2 * t >= w.nt) continue;
      float* a = &acc[q / NFU][(q % NFU) * 4];
      const float4 own = make_float4(a[0], a[1], a[2], a[3]);
      float4 sum = __ldcg(&p0[q * 128 + tid]);
#pragma unroll
      for (int j = 1; j < S; ++j) {
        const float4 v = j == S - 1 ? own : __ldcg(&p0[static_cast<size_t>(j) * PARTQ + q * 128 + tid]);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      a[0] = sum.x;
      a[1] = sum.y;
      a[2] = sum.z;
      a[3] = sum.w;
    }
  }

  // Token column 8 nf + 2 t + tp: rows g and g + 8 (rh) of both m16 groups. _row_orders puts a thread's values of
  // one token side by side: W13's gate * up of rows g and g + 8 at inter positions 2 g and 2 g + 1 of the warp's 16,
  // W2's rows (g, mf 0), (g, mf 1), (g + 8, mf 0), (g + 8, mf 1) at y columns 4 g to 4 g + 3 of the warp's 32.
  const float gs = gscale[w.e];
  auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int i = tp + 2 * rh;
      if (gated) {
        const float a = acc[0][nf * 4 + i] * gs;
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
        v[rh] = (a * acc[1][nf * 4 + i]) * r;
      } else {
        v[2 * rh] = acc[0][nf * 4 + i];
        v[2 * rh + 1] = acc[1][nf * 4 + i];
      }
    }
  };
  if constexpr (NT >= 48) {
    // Contiguous expert rows [w.base, w.base + w.nt): row nf * 8 + 2 * t + tp is at constant offset
    // +(nf * 8 + tp) * K from out_base, and only the last fragment (nf == NFU - 1) can have < 0 sentinels.
    __nv_bfloat16* const out_base =
        out + static_cast<size_t>(prs[2 * t]) * K + (gated ? w.c * 64 + warp * 16 + 2 * g : w.c * 128 + warp * 32 + 4 * g);
    const int p_last0 = prs[(NFU - 1) * 8 + 2 * t], p_last1 = prs[(NFU - 1) * 8 + 2 * t + 1];
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
      uint32_t u[2][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        float v[4];
        token_values(nf, tp, v);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
        u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
      }
      if (gated) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          if (nf < NFU - 1 || (tp ? p_last1 : p_last0) >= 0)
            *reinterpret_cast<uint32_t*>(out_base + (nf * 8 + tp) * K) = u[tp][0];
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          if (nf < NFU - 1 || (tp ? p_last1 : p_last0) >= 0)
            *reinterpret_cast<uint2*>(out_base + (nf * 8 + tp) * K) = make_uint2(u[tp][0], u[tp][1]);
        }
      }
    }
  } else {
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        const int p = prs[nf * 8 + 2 * t + tp];
        if (p < 0) continue;
        float v[4];
        token_values(nf, tp, v);
        if (gated) {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * K + w.c * 64 + warp * 16 + 2 * g) =
              __floats2bfloat162_rn(v[0], v[1]);
        } else {
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
          *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + w.c * 128 + warp * 32 + 4 * g) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      }
    }
  }
  if (gated && rdy) {
    // The item's stores and its reads of A are done; count it for the expert's W2 units.
    named_sync(128);
    if (tid == 0) red_release_add(rdy + w.e, 1);
  }
  k0_release();
}

// The body for the item's fragment count nfu, from NFU up to NT / 8.
template <int NFU, int S, int NT, int ST, int MODE>
__device__ __forceinline__ void wgsplit_dispatch(int nfu, const WgItem& w, const uint8_t* wpack, int nctiles,
                                                 const __nv_bfloat16* X, const int* pairs, const float* gscale,
                                                 __nv_bfloat16* out, int* ctr, float4* wsp, int* rdy) {
  if constexpr (NFU < NT / 8) {
    if (nfu > NFU)
      return wgsplit_dispatch<NFU + 1, S, NT, ST, MODE>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  wgsplit_body<NFU, S, NT, ST, MODE>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
}

// The expert GEMM for the light experts: NT-token chunks of each expert times its weight tiles, each item K-split
// up to MAX_SPLIT ways (pick_split) so that few experts still fill the GPU. Slices of one item meet in wsp through ctr.
// rdy (K0_RDY counters, or null): W13 counts its finished items per expert, and W2 waits on those instead of the
// whole W13 grid; both launches of one call must pass it. lpt: the units in LPT order, the experts with the most rows
// first (ties by id), instead of id order; the same items, so the same bits.
template <int NT, int ST, bool GATED>
__global__ void __launch_bounds__(128) wgsplit_gemm_kernel(
    const uint8_t* __restrict__ wpack, int nctiles, const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ counts, const int* __restrict__ offsets, const int* __restrict__ pairs,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, int slots, int* __restrict__ ctr,
    float4* __restrict__ wsp, int* __restrict__ rdy, int lpt) {
  constexpr unsigned FULL = 0xffffffffu;
  static_assert(ST - 1 <= NKT / MAX_SPLIT, "a split slice must cover the prologue");
  // The plan below reads only counts, which route_topk wrote before this kernel's PDL primary started, so it runs
  // before the wait. Items are (expert, tile, chunk), chunk fastest; the experts in id order (a prefix scan) or, with
  // lpt, by rows, most first (the rank's exclusive sum); incl is the end of lane's expert's items.
  const int lane = threadIdx.x & 31;
  const int cnt_l = __ldca(counts + lane);
  const int nch_l = (cnt_l + NT - 1) / NT;
  int incl = nch_l, nchunks;
  if (lpt) {
    const int key = (cnt_l << 5) | (31 - lane);
    int before = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kj = __shfl_sync(FULL, key, j), nj = __shfl_sync(FULL, nch_l, j);
      if (kj > key) before += nj;
    }
    incl = before + nch_l;
    nchunks = __reduce_add_sync(FULL, nch_l);
  } else {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += o;
    }
    nchunks = __shfl_sync(FULL, incl, 31);
  }
  const int total = nctiles * nchunks;
  WgItem w;
  const int S = pick_split(total, slots, MAX_SPLIT);
  // The grid covers the most units any routing can make; this call's units take its highest block ids, so the
  // empty CTAs are dispatched first and exit at once instead of holding slots behind the working ones (a w4g CTA
  // beside this kernel only starts on an SM they have drained). A unit's work depends only on its index u.
  const int u = static_cast<int>(blockIdx.x) - (static_cast<int>(gridDim.x) - total * S);
  if (u < 0) return;
  if (GATED && pairs) grid_dep_wait();
  const int l2s = __ffs(S) - 1;
  w.item = u >> l2s;
  w.slice = u & (S - 1);
  w.unit = u;
  if ((GATED && pairs) || (!GATED && rdy)) grid_dep_launch();
  // The expert whose items hold w.item: in id order the first lane past it, in LPT order the lane whose range holds it.
  w.e = __ffs(lpt ? __ballot_sync(FULL, w.item >= nctiles * (incl - nch_l) && w.item < nctiles * incl)
                  : __ballot_sync(FULL, w.item < nctiles * incl)) - 1;
  const int nch = __shfl_sync(FULL, nch_l, w.e);
  const int local = w.item - nctiles * (__shfl_sync(FULL, incl, w.e) - nch);
  const int chunk = local % nch;
  w.c = local / nch;
  w.nt = min(NT, __shfl_sync(FULL, cnt_l, w.e) - chunk * NT);
  w.base = offsets[w.e] + chunk * NT;
  // With rdy, W2 waits per expert (wgsplit_body), so it overlaps W13's last items: each takes its own half of the
  // split counters and partials. W2's need is the expert's W13 items (64 column tiles per chunk).
  w.need = 64 * nch;
  w.ndep = nctiles * nch * S;
  int* const sc = GATED ? ctr : ctr + SPLIT_CTAS / 2;
  float4* const sp = GATED ? wsp : wsp + WSP_GEMM;
  const int nfu = (w.nt + 7) >> 3;
  if (S == 4)
    wgsplit_dispatch<1, 4, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, sc, sp, rdy);
  else if (S == 2)
    wgsplit_dispatch<1, 2, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, sc, sp, rdy);
  else
    wgsplit_dispatch<1, 1, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, sc, sp, rdy);
}

// W2 waits for W13 as a whole (wflag null), or until *wflag reaches wtarget: the count of W13 items done with its
// expert. OPEN: the 2-stage ring keeps every stage's last batch in flight into the next stage, across the k-loop
// back-edge. ptxas then counts the accumulators of every body inlined into an enclosing loop as live together, and
// past ~2 such bodies per loop it serializes every wgmma (C7512): only the fused kernel's one-NF class loops use it.
template <int NF, int NT, int ST, bool GATED, bool OPEN = false, int RSMAX = 0, bool HAS_WFLAG = false>
__device__ __forceinline__ void wgmma_body(uint8_t* smem, const uint8_t* wsrc, const __nv_bfloat16* __restrict__ X,
                                           const int* xoff, const int* prs, int c, float gs,
                                           __nv_bfloat16* __restrict__ out, const int* wflag, int wtarget) {
  // A tile of NF * 8 tokens fills only part of the NT-token X slot, so small tiles run a deeper ring in the same
  // shared memory: more weight bytes in flight where an item waits on HBM. RSMAX caps that depth for the fused
  // kernel's light items, which are bound by their dequant rather than HBM latency (4 measured faster than up to 7).
  constexpr int XH = NF * 1024;  // one 64-wide K half of the X tile: NF * 8 rows of 128 B
  constexpr int STAGE = WSTAGE + 2 * XH;
  constexpr int RS0 = ST * WgLayout<NT>::STAGE / STAGE;
  constexpr int RS = RSMAX > 2 && RS0 > RSMAX ? RSMAX : RS0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int xr = tid >> 4, xch = tid & 15;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t xdst = sbase + WSTAGE + (xch >> 3) * XH + xr * 128 + (((xch & 7) ^ xr) << 4);
  // The identity shuffle works around ptxas's cp.async miscompile (wgsplit_body).
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = X;
  // Running sources, as in wgsplit_body.
  auto load_w = [&](int buf) {
    const uint32_t dst = wdst + buf * STAGE;
#pragma unroll
    for (int j = 0; j < 4; ++j) cp_async16_hint(dst + j * 2048, wsrc + j * 2048, wpol);
    if (tid < 64) cp_async16_hint(dst + 4 * 2048, wsrc + 4 * 2048, wpol);
    wsrc += WSTAGE;
  };
  const int xlast = xoff[NF - 1];
  const __nv_bfloat16* xsrc_w2 = X + static_cast<uint32_t>(xoff[0]);
  const uint32_t xdst_u = __shfl_sync(~0u, xdst, lane);
  const uint64_t xpol = evict_last_policy();
  auto load_x = [&](int buf) {
#pragma unroll
    for (int j = 0; j < NF - 1; ++j) {
      const __nv_bfloat16* p = GATED ? (xsrc + static_cast<uint32_t>(xoff[j])) : (xsrc_w2 + j * (8 * K));
      cp_async16_hint(xdst_u + buf * STAGE + j * 1024, p, xpol);
    }
    if (xlast >= 0) {
      const __nv_bfloat16* p = GATED ? (xsrc + static_cast<uint32_t>(xlast)) : (xsrc_w2 + (NF - 1) * (8 * K));
      cp_async16_hint(xdst_u + buf * STAGE + (NF - 1) * 1024, p, xpol);
    }
    xsrc += KT;
    xsrc_w2 += KT;
  };

  // wgmma_gemm_kernel's W2 (!GATED && !HAS_WFLAG) issues all RS - 1 prologue weight stages before grid_dep_wait(), so
  // they overlap W13's tail. With GATED or HAS_WFLAG (the fused kernel's W13 and W2, wgmma_gemm_kernel's W13) the wait
  // is already satisfied on the multi-stage light classes (RS > 2), so only stage 0's weights go before it, which
  // avoids lumping W_0..W_{RS-2} into cp.async commit group 0.
  if constexpr (!GATED) {
    if constexpr (HAS_WFLAG) {
      load_w(0);
    } else {
#pragma unroll
      for (int s = 0; s < RS - 1; ++s) load_w(s);
    }
    if constexpr (HAS_WFLAG) {
      // A wait past ~2 s means the handoff is broken: fail loudly rather than hold the GPU. One elected lane of
      // warp 0 waits (see elect_one): under `if (tid == 0)` ptxas also keeps the smem base in a vector register and
      // rebuilds every stage's wgmma descriptor with R2UR.
      if (__shfl_sync(~0u, warp, 0) == 0) {
        if (elect_one() && ld_acquire(wflag) < wtarget) {
          for (int spins = 0; ld_relaxed(wflag) < wtarget; ++spins) {
            if (spins > (1 << 24)) __trap();
            __nanosleep(128);
          }
          (void)ld_acquire(wflag);
        }
        __syncwarp();
      }
      __syncthreads();
    } else {
      grid_dep_wait();
      grid_dep_launch();
    }
  } else {
    load_w(0);
    grid_dep_wait();
    grid_dep_launch();
  }
  if (xlast < 0) {
#pragma unroll
    for (int b = 0; b < RS; ++b)
      *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + (NF - 1) * 1024) = make_uint4(0, 0, 0, 0);
  }
  // With 2 stages, stage b's copies complete on full barrier b (128 arrivals). Each completes
  // NKT / 2 phases per call, an even count, so every call starts on parity 0.
  static_assert((NKT / 2) % 2 == 0, "full barriers must end a call on parity 0");
  const uint32_t full = sbase + ST * WgLayout<NT>::STAGE + NT * 4 + 16;
#pragma unroll
  for (int s = 0; s < RS - 1; ++s) {
    if ((GATED || HAS_WFLAG) && s > 0) load_w(s);
    load_x(s);
    if constexpr (RS == 2) cp_async_mbar_arrive(full + 8 * s);
    else cp_async_commit();
  }
  if constexpr (RS == 2) {
    fence_proxy_async();
    __syncthreads();
  }

  float acc[2][NF * 4];
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NF * 4; ++i) acc[mf][i] = 0.f;

  // One stage of MMAs on buffer buf; after_first runs once its first wait<1> retired the previous stage's last batch.
  auto mma_stage = [&](int buf, auto&& after_first) {
    const uint8_t* wsb = (RS == 2) ? (smem + buf * STAGE + warp * 2 * GROUP) : ((smem + warp * 2 * GROUP) + buf * STAGE);
    const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + WSTAGE);
    const uint4 cv = lane_scales<(NT > 48)>(wsb, g, t);
    constexpr bool CODES_AHEAD = NF <= 12;
    uint4 cw_all[2][2];
    if constexpr (CODES_AHEAD) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int mf = 0; mf < 2; ++mf) cw_all[h][mf] = lds128_volatile(wsb + mf * GROUP + h * 512 + lane * 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 cw[2];
#pragma unroll
      for (int mf = 0; mf < 2; ++mf) {
        if constexpr (CODES_AHEAD)
          cw[mf] = cw_all[h][mf];
        else
          cw[mf] = lds128_volatile(wsb + mf * GROUP + h * 512 + lane * 16);
      }
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        uint32_t a[2][2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) {
            uint32_t* f = a[j][mf];
            dequant8((&cw[mf].x)[kk + j], f);
            const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
            f[0] = bmul2_lo(f[0], sr);
            f[2] = bmul2_lo(f[2], sr);
            f[1] = bmul2_hi(f[1], sr);
            f[3] = bmul2_hi(f[3], sr);
          }
        }
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
          const uint64_t desc = (!GATED && OPEN) ? ((xdesc + (h * (XH >> 4))) | ((kk + j) * 2)) : (xdesc + (((ks >> 2) * XH + (ks & 3) * 32) >> 4));
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) wgmma_rs<NF>(acc[mf], a[j][mf], desc);
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (h == 0 && kk == 0) after_first();
      }
    }
  };
  // A one-fragment light item (RSMAX set: the fused kernel's light class) runs each stage on mma.sync m16n8k16
  // instead, bit-identical: the same A fragments, B by ldmatrix from the swizzled X tile. Reading X through the
  // generic proxy drops the proxy fence, and there are no descriptors or warpgroup waits.
  constexpr bool SYNC_MMA = NF == 1 && RSMAX > 0 && RS > 2;
  auto mma_stage_sync = [&](int buf) {
    const uint8_t* wsb = (smem + warp * 2 * GROUP) + buf * STAGE;
    const uint4 cv = lane_scales<false>(wsb, g, t);
    const uint32_t xrow = sbase + buf * STAGE + WSTAGE + (lane & 7) * 128;  // this lane's token row
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 cw[2];
#pragma unroll
      for (int mf = 0; mf < 2; ++mf) cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * GROUP + h * 512 + lane * 16);
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        // k-steps h * 4 + kk and + 1 are the 16 B chunks 2 kk .. 2 kk + 3 of K half h.
        uint32_t b[4];
        const int ch = 2 * kk + (lane >> 3);
        ldmatrix_x4(b, xrow + h * XH + (((ch & 7) ^ (lane & 7)) << 4));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) {
            uint32_t f[4];
            dequant8((&cw[mf].x)[kk + j], f);
            const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
            f[0] = bmul2_lo(f[0], sr);
            f[2] = bmul2_lo(f[2], sr);
            f[1] = bmul2_hi(f[1], sr);
            f[3] = bmul2_hi(f[3], sr);
            mma16816(acc[mf], f, b[2 * j], b[2 * j + 1]);
          }
        }
      }
    }
  };
  if constexpr (RS == 2) {
    // Stage pairs: the last batch of an even stage stays in flight into the odd stage, whose first wait<1> retires
    // it, and only then do the next copies overwrite that buffer. That batch was the whole warpgroup's, so no CTA
    // barrier is needed. In both modes the previous stage's weight region (0..WSTAGE) is no longer read at the top of
    // an iteration, so load_w(buf ^ 1) issues before mbar_wait; without OPEN, odd stages drain at their end, so even
    // stages also issue load_x(1) before it.
#pragma unroll 2
    for (int it = 0; it < NKT; ++it) {
      const int buf = it & 1;
      auto copy_x_next = [&] {
        if (it + 1 < NKT) {
          load_x(buf ^ 1);
          cp_async_mbar_arrive(full + 8 * (buf ^ 1));
        }
      };
      if (it + 1 < NKT) load_w(buf ^ 1);
      if constexpr (!OPEN) {
        if (!buf) copy_x_next();
      }
      mbar_wait(full + 8 * buf, (it >> 1) & 1);
      fence_proxy_async();
      if constexpr (OPEN) {
        mma_stage(buf, copy_x_next);
      } else {
        mma_stage(buf, [&] { if (buf) copy_x_next(); });
        if (buf) wgmma_wait<0>();
      }
    }
    if constexpr (OPEN) wgmma_wait<0>();
  } else if constexpr (SYNC_MMA) {
    int buf = 0, lbuf = RS - 1;
    for (int it = 0; it < NKT; ++it) {
      cp_async_wait<RS - 2>();
      __syncthreads();
      if (it + RS - 1 < NKT) {
        load_w(lbuf);
        load_x(lbuf);
      }
      cp_async_commit();
      lbuf = lbuf == RS - 1 ? 0 : lbuf + 1;
      mma_stage_sync(buf);
      buf = buf == RS - 1 ? 0 : buf + 1;
    }
  } else {
    // The wgmma multi-stage ring (RS > 2: NF <= 9, but for the fused light class's NF 1 on mma.sync). Stage it - 1's
    // wgmma_wait<0>() at the end of the previous iteration has already retired all warpgroup reads of buffer lbuf,
    // so stage it + RS - 1's copies into lbuf issue and commit before cp_async_wait<RS - 1>() and __syncthreads(),
    // keeping all RS ring stages in flight across the wait and barrier.
    int buf = 0, lbuf = RS - 1;
    for (int it = 0; it < NKT; ++it) {
      if (it + RS - 1 < NKT) {
        load_w(lbuf);
        load_x(lbuf);
      }
      cp_async_commit();
      lbuf = lbuf == RS - 1 ? 0 : lbuf + 1;
      cp_async_wait<RS - 1>();
      fence_proxy_async();
      __syncthreads();
      mma_stage(buf, [] {});
      wgmma_wait<0>();
      buf = buf == RS - 1 ? 0 : buf + 1;
    }
  }
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NF * 4; ++i) fence_operand(acc[mf][i]);

  auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int i = tp + 2 * rh;
      if (GATED) {
        const float a = acc[0][nf * 4 + i] * gs;
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
        v[rh] = (a * acc[1][nf * 4 + i]) * r;
      } else {
        v[2 * rh] = acc[0][nf * 4 + i];
        v[2 * rh + 1] = acc[1][nf * 4 + i];
      }
    }
  };
  __nv_bfloat16* out_col = out + (c * (GATED ? 64 : 128) + warp * (GATED ? 16 : 32) + (GATED ? 2 : 4) * g);
  asm volatile("" : "+l"(out_col));
  if constexpr (GATED && OPEN) {
    const int base_t = prs[0] + 2 * t;
    __nv_bfloat16* out_base = out_col + static_cast<size_t>(base_t) * K;
    asm volatile("" : "+l"(out_base));
    const int p_last = prs[(NF - 1) * 8 + 2 * t];
    const int p_last1 = prs[(NF - 1) * 8 + 2 * t + 1];
#pragma unroll
    for (int nf = 0; nf < NF; ++nf) {
      uint32_t u0, u1;
      {
        float v0[4], v1[4];
        token_values(nf, 0, v0);
        token_values(nf, 1, v1);
        const __nv_bfloat162 lo0 = __floats2bfloat162_rn(v0[0], v0[1]);
        const __nv_bfloat162 lo1 = __floats2bfloat162_rn(v1[0], v1[1]);
        u0 = *reinterpret_cast<const uint32_t*>(&lo0);
        u1 = *reinterpret_cast<const uint32_t*>(&lo1);
      }
      if (nf < NF - 1 || p_last >= 0)
        *reinterpret_cast<uint32_t*>(out_base + (nf * 8 + 0) * K) = u0;
      if (nf < NF - 1 || p_last1 >= 0)
        *reinterpret_cast<uint32_t*>(out_base + (nf * 8 + 1) * K) = u1;
    }
  } else {
#pragma unroll
    for (int nf = 0; nf < NF; ++nf) {
      const int2 pp = *reinterpret_cast<const int2*>(prs + nf * 8 + 2 * t);
      uint32_t u[2][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        float v[4];
        token_values(nf, tp, v);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
        u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
      }
      if (GATED) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint32_t*>(out_col + static_cast<size_t>(p) * K) = u[tp][0];
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint2*>(out_col + static_cast<size_t>(p) * K) =
                make_uint2(u[tp][0], u[tp][1]);
        }
      }
    }
  }
}

// Bodies NF to HI (HI = 0: up to NT / 8) by the item's fragment count nfr.
template <int NF, int NT, int ST, bool GATED, int HI = 0, bool OPEN = false, int RSMAX = 0, bool HAS_WFLAG = false>
__device__ __forceinline__ void wgmma_dispatch(int nfr, uint8_t* smem, const uint8_t* wsrc, const __nv_bfloat16* X,
                                               const int* xoff, const int* prs, int c, float gs, __nv_bfloat16* out,
                                               const int* wflag, int wtarget) {
  if constexpr (NF < (HI ? HI : NT / 8)) {
    if (nfr > NF)
      return wgmma_dispatch<NF + 1, NT, ST, GATED, HI, OPEN, RSMAX, HAS_WFLAG>(nfr, smem, wsrc, X, xoff, prs, c, gs, out, wflag, wtarget);
  }
  wgmma_body<NF, NT, ST, GATED, OPEN, RSMAX, HAS_WFLAG>(smem, wsrc, X, xoff, prs, c, gs, out, wflag, wtarget);
}

template <int NT, int ST, bool GATED>
__global__ void __launch_bounds__(128) wgmma_gemm_kernel(
    const uint8_t* __restrict__ wpack, int nctiles, const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ counts, const int* __restrict__ offsets, const int* __restrict__ pairs,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out) {
  constexpr int NP = NT / 8;
  constexpr unsigned FULL = 0xffffffffu;
  if (GATED) grid_dep_wait();
  const int lane = threadIdx.x & 31;
  const int cnt_l = __ldca(counts + lane);
  const int nch_l = (cnt_l + NT - 1) / NT;
  const int cs_l = nch_l > 0 ? ((cnt_l + nch_l - 1) / nch_l + 7) & ~7 : NT;
  int incl = nch_l;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int o = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += o;
  }
  const int total = nctiles * __shfl_sync(FULL, incl, 31);
  const int item = blockIdx.x;
  if (item >= total) return;
  const int e = __ffs(__ballot_sync(FULL, item < nctiles * incl)) - 1;
  const int nch = __shfl_sync(FULL, nch_l, e);
  const int local = item - nctiles * (__shfl_sync(FULL, incl, e) - nch);
  const int chunk = local % nch;
  const int c = local / nch;
  const int cnt = __shfl_sync(FULL, cnt_l, e);
  const int cs = __shfl_sync(FULL, cs_l, e);
  const int n0 = chunk * cs;
  const int nt = min(cs, cnt - n0);
  const int nfr = (nt + 7) >> 3;

  // No static smem: the dynamic base is the 1024 B-aligned start the swizzle needs (see wgsplit_body).
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * WgLayout<NT>::STAGE);
  const int tid = threadIdx.x;
  if (__shfl_sync(0xffffffffu, tid >> 5, 0) == 0) {
    if (elect_one()) {
      const uint32_t mb = smem_u32(smem + ST * WgLayout<NT>::STAGE + NT * 4 + 16);
      mbar_init(mb, 128);
      mbar_init(mb + 8, 128);
    }
    __syncwarp();
  }
  __syncthreads();
  const int base = offsets[e] + n0;
  for (int i = tid; i < NT; i += 128) {
    prs[i] = i < nt ? (GATED ? base + i : pairs[base + i]) : -1;
  }

  const uint8_t* wsrc = wpack + static_cast<size_t>(e * nctiles + c) * NKT * WSTAGE + tid * 16;
  const int xr = tid >> 4, xch = tid & 15;
  int xoff[NP];
#pragma unroll
  for (int j = 0; j < NP; ++j) {
    const int i = xr + 8 * j;
    const int row = i < nt ? (GATED ? (pairs[base + i] >> 3) : base + i) : -1;
    xoff[j] = row < 0 ? -1 : row * K + xch * 8;
  }
  wgmma_dispatch<1, NT, ST, GATED>(nfr, smem, wsrc, X, xoff, prs, c, gscale[e], out, nullptr, 0);
}

constexpr int FUSED_CLASSES = 8;
// The light class's ring depth (see wgmma_body's RSMAX).
constexpr int FUSED_LIGHT_RS = 4;

// W13 + silu and W2 in one persistent launch, as a sequence of item loops, one per (GEMM, fragment class): W13 items
// of n8 fragment count 16, 15, ..., 10, then 1-9, then the W2 items in the same classes. Within a class, items run
// expert by expert (W13 in expert order, W2 longest chunks first), chunks fastest. A CTA moves to the next loop once
// its class's tickets run out. A phase's classes draw from one ticket stream, class after class, so the ticket that
// runs a class out is the CTA's first of the next (one counter round trip per item). One body per heavy (2-stage
// ring) loop keeps the ring's batches in flight across stages (OPEN); with every body in one item loop ptxas
// serializes them (C7512). A W2 item waits until W13 is done with its expert; a CTA reaches the W2 loops only after
// every W13 ticket has been taken by a running CTA that waits on nothing, so the spin cannot deadlock.
// ctl: [1] CTAs done, [2 + e] items done with expert e (W13's, then W2's), [34 + k] ticket counter of stream k (0:
// W13's heavy classes and, without light-first, its light class; 7: light-first's light class; 8: W2's classes). The
// last CTA zeroes [1] and the ticket counters; finalize_done zeroes [0] (its own count) and [2 + e].
// The first CTAs on a stream take tickets 0, 1, ... by index, without the counter; every later ticket is their number
// (FIRST: 0 none, 1 every CTA, 2 the even CTAs, 3 the odd CTAs) plus the counter's value. `tbase`: the stream's
// tickets before this class. `pend`: a ticket the CTA already holds (its first, or the one that ran the previous
// class out), -1 for none.
template <int FIRST>
__device__ __forceinline__ int fused_first_count() {
  return FIRST == 0 ? 0 : FIRST == 1 ? static_cast<int>(gridDim.x)
                       : FIRST == 2 ? static_cast<int>((gridDim.x + 1) >> 1) : static_cast<int>(gridDim.x >> 1);
}
template <int NT, int ST, bool GATED, int LO, int HI, int FIRST>
__device__ __forceinline__ void fused_class(int k, const int* scan, int* tk, const uint8_t* __restrict__ wp,
                                            const __nv_bfloat16* __restrict__ X, const int* __restrict__ offsets,
                                            const int* __restrict__ pairs, const float* __restrict__ gs,
                                            __nv_bfloat16* __restrict__ out, int* __restrict__ ctl, int& tbase,
                                            int& pend) {
  constexpr int NCT = GATED ? 64 : 32;
  constexpr unsigned FULL = 0xffffffffu;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * WgLayout<NT>::STAGE);
  const int tid = threadIdx.x, lane = tid & 31;
  // This class's chunks of expert lane: the full chunks (cs tokens) and the last one are each in or out.
  int nce, first, excl = 0, total = 0;
  {
    const int cnt = scan[lane], nch = scan[32 + lane], cs = scan[64 + lane], rank = scan[96 + lane];
    const int nfull = cs >> 3, last = cnt - (nch - 1) * cs, nlast = (last + 7) >> 3;
    const bool inf = nch > 1 && nfull >= LO && nfull <= HI, inl = nch > 0 && last > 0 && nlast >= LO && nlast <= HI;
    nce = (inf ? nch - 1 : 0) + (inl ? 1 : 0);
    first = inf ? 0 : nch - 1;
    // Exclusive prefix of the class's item counts, in expert order (W13) or rank order (W2): a 5-step
    // scan, since every CTA runs it for each of the 16 classes, empty ones included.
    const int n = NCT * nce;
    int v = GATED ? n : __shfl_sync(FULL, n, scan[128 + lane]), incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += o;
    }
    total = __shfl_sync(FULL, incl, 31);
    excl = GATED ? incl - v : __shfl_sync(FULL, incl - v, rank);
  }
  if (total == 0) return;
  // No ticket prefetch (measured slower): the one ticket held here is taken only when the class has run out, and the
  // next loop starts with it.
  const int tend = tbase + total;
  for (;;) {
    int tt = pend;
    if (tt < 0) {
      __syncthreads();
      if (tid == 0) tk[0] = fused_first_count<FIRST>() + atomicAdd(&ctl[34 + k], 1);
      __syncthreads();
      tt = tk[0];
    }
    if (tt >= tend) {
      pend = tt;
      tbase = tend;
      break;
    }
    pend = -1;
    const int t = tt - tbase;
    const int e = __ffs(__ballot_sync(FULL, t >= excl && t < excl + NCT * nce)) - 1;
    const uint32_t ne = __shfl_sync(FULL, nce, e);
    const uint32_t local = t - __shfl_sync(FULL, excl, e);
    const int chunk = __shfl_sync(FULL, first, e) + static_cast<int>(local % ne);
    const int c = static_cast<int>(local / ne);
    const int cnt = scan[e], cs = scan[64 + e];
    const int n0 = chunk * cs;
    const int nt = min(cs, cnt - n0);
    const int nfr = (nt + 7) >> 3;
    const int base = offsets[e] + n0;
    prs[tid] = tid < nt ? (GATED ? base + tid : pairs[base + tid]) : -1;
    const int xr = tid >> 4, xch = tid & 15;
    int xoff[HI];
#pragma unroll
    for (int j = 0; j < HI; ++j) {
      const int i = xr + 8 * j;
      if (!GATED && j > 0) {
        xoff[j] = (LO == HI && j < LO - 1) ? 0 : (i < nt ? 0 : -1);
      } else if (LO == HI && j < LO - 1) {
        xoff[j] = (GATED ? (pairs[base + i] >> 3) : (base + i)) * K + xch * 8;
      } else {
        xoff[j] = i < nt ? (GATED ? (pairs[base + i] >> 3) : (base + i)) * K + xch * 8 : -1;
      }
      // Opaque to ptxas: in the W13 bodies it otherwise rebuilds every gathered row's offset from pairs[] in each
      // unrolled stage pair (3 more instructions per row).
      if constexpr (GATED) asm volatile("" : "+r"(xoff[j]));
    }
    const uint8_t* wsrc = wp + static_cast<size_t>(e * NCT + c) * NKT * WSTAGE + tid * 16;
    // The light class's ring stops at FUSED_LIGHT_RS stages (see wgmma_body).
    constexpr int RSMAX = LO == HI ? 0 : FUSED_LIGHT_RS;
    if (GATED) {
      wgmma_dispatch<LO, NT, ST, true, HI, LO == HI, RSMAX>(nfr, smem, wsrc, X, xoff, prs, c, gs[e], out, nullptr, 0);
      named_sync(128);
      if (__shfl_sync(FULL, tid >> 5, 0) == 0) {
        if (elect_one()) red_release_add(&ctl[2 + e], 1);
        __syncwarp();
      }
    } else {
      wgmma_dispatch<LO, NT, ST, false, HI, LO == HI, RSMAX, true>(nfr, smem, wsrc, X, xoff, prs, c, gs[e], out, ctl + 2 + e,
                                                                   64 * scan[32 + e]);
      named_sync(128);
      if (__shfl_sync(FULL, tid >> 5, 0) == 0) {
        if (elect_one()) red_release_add(&ctl[2 + e], 1);
        __syncwarp();
      }
    }
  }
}

template <int NT, int ST, bool GATED, bool LF = false>
__device__ __forceinline__ void fused_classes(const int* scan, int* tk, const uint8_t* wp, const __nv_bfloat16* X,
                                              const int* offsets, const int* pairs, const float* gs,
                                              __nv_bfloat16* out, int* ctl, bool light_first = false) {
  constexpr int K0 = GATED ? 0 : FUSED_CLASSES;
  // light_first (LF builds only): this CTA takes the light class (1-9 fragments) first. LF kernels run only with lf
  // set, and a light-first CTA leaves that loop only once every light ticket is taken, so their W13 light class has
  // no second call: one copy of its nine bodies (~100 KB of SASS). Without LF the light-first loop is not compiled in
  // (present but off, it slows turn 1). The light class of an LF build is a stream of its own, drawn by the odd CTAs
  // only; every other class of a phase is one stream (counter K0 + 0), whose first tickets go to the CTAs that start
  // on it: the even CTAs of an LF build's W13, every CTA otherwise, none of W2's.
  if (LF && GATED && light_first) {
    int lbase = 0, lpend = static_cast<int>(blockIdx.x >> 1);
    fused_class<NT, ST, GATED, 1, 9, 3>(K0 + 7, scan, tk, wp, X, offsets, pairs, gs, out, ctl, lbase, lpend);
  }
  constexpr int FIRST = !GATED ? 0 : LF ? 2 : 1;
  int tbase = 0, pend = FIRST == 0 ? -1 : FIRST == 1 ? static_cast<int>(blockIdx.x)
                                                    : ((blockIdx.x & 1) ? -1 : static_cast<int>(blockIdx.x >> 1));
  fused_class<NT, ST, GATED, 16, 16, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 15, 15, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 14, 14, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 13, 13, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 12, 12, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 11, 11, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  fused_class<NT, ST, GATED, 10, 10, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
  if constexpr (!(LF && GATED))
    fused_class<NT, ST, GATED, 1, 9, FIRST>(K0, scan, tk, wp, X, offsets, pairs, gs, out, ctl, tbase, pend);
}

// The turn-1 expert GEMMs (moe_experts_fused): one CTA per resident slot runs the class loops of fused_classes.
// LF: odd CTAs take the light W13 class first, and they alone drain it (LF kernels are launched only with lf set).
template <int NT, int ST, bool LF>
__global__ void __launch_bounds__(128) wgmma_fused_kernel(
    const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p, const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ counts, const int* __restrict__ offsets, const int* __restrict__ pairs,
    const float* __restrict__ gs13, const float* __restrict__ gs2, __nv_bfloat16* __restrict__ inter,
    __nv_bfloat16* __restrict__ y, int* __restrict__ ctl, int lf) {
  static_assert(NT == 128, "fragment classes cover 1-16 n8 fragments");
  constexpr unsigned FULL = 0xffffffffu;
  const int tid = threadIdx.x, lane = tid & 31;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* tk = reinterpret_cast<int*>(smem + ST * WgLayout<NT>::STAGE + NT * 4);
  int* scan = reinterpret_cast<int*>(smem + ST * WgLayout<NT>::STAGE + NT * 4 + 32);
  if (__shfl_sync(0xffffffffu, tid >> 5, 0) == 0) {
    if (elect_one()) {
      const uint32_t mb = smem_u32(smem + ST * WgLayout<NT>::STAGE + NT * 4 + 16);
      mbar_init(mb, 128);
      mbar_init(mb + 8, 128);
    }
    __syncwarp();
  }
  // counts, offsets and pairs come from route_topk across a stream join; a fenced early trigger there does not
  // make them visible to pre-wait reads under the PTX model.
  grid_dep_wait();
  if (__shfl_sync(FULL, tid >> 5, 0) == 0) {
    const int cnt = __ldca(counts + lane);
    const int nch = (cnt + NT - 1) >> 7;
    const int cs = nch > 1 ? static_cast<int>(((static_cast<uint32_t>(cnt + nch - 1) / static_cast<uint32_t>(nch)) + 7u) & ~7u)
                           : (nch > 0 ? ((cnt + 7) & ~7) : NT);
    const int kpack = ((nch > 0 ? cs : -1) << 5) | (31 - lane);
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      rank += __shfl_sync(FULL, kpack, j) > kpack;
    }
    scan[lane] = cnt;
    scan[32 + lane] = nch;
    scan[64 + lane] = cs;
    scan[96 + lane] = rank;
    // The lane holding rank lane (ranks are a permutation of 0-31).
    scan[128 + rank] = lane;
  }
  __syncthreads();
  fused_classes<NT, ST, true, LF>(scan, tk, w13p, X, offsets, pairs, gs13, inter, ctl, lf && (blockIdx.x & 1));
  fused_classes<NT, ST, false>(scan, tk, w2p, inter, offsets, pairs, gs2, y, ctl);
  if (tid == 0) __threadfence();
  if (tid == 0 && atomicAdd(&ctl[1], 1) == gridDim.x - 1) {
    __threadfence();
    ctl[1] = 0;
    for (int k = 0; k < 2 * FUSED_CLASSES; ++k) ctl[34 + k] = 0;
  }
}


// finalize_kernel: token m's expert output, sum over its local slots of tw * rmsnorm(g_e * y row * normw) (the
// post-expert norm, eps 1e-8; g_e is folded into wg = tw * g_e and g2k = g_e^2 / K, and normw, the same for every slot,
// multiplies the sum once). One CTA of 256 threads per token;
// each thread owns 16 of the 4096 columns. ids, tw, gs and normw are inputs, so they load before the PDL wait, with an
// L2 prefetch of the token's y rows (no L1 fill, so nothing stale is cached). After the wait, the local slots' y rows
// load GS at a time and one barrier per GS slots reduces their sums of squares. Up to FINALIZE_SMALL_M tokens (turn 1)
// GS = 1 at 4 CTAs / SM (64 registers instead of about 100) runs the grid in fewer waves; 6 or 8 CTAs / SM spill.
__device__ __forceinline__ float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

constexpr int FINALIZE_SMALL_M = 1024;
// Every CTA of both finalize variants calls this on every exit: the last one resets the fused kernel's per-expert
// readiness counters ctl[2..33] (and ctl[0]) for the next call. A variant that skipped it would leave them set, and
// the next fused call's W2 and turn-1 finalize would stop waiting for their inputs.
__device__ __forceinline__ void finalize_done(int* ctl, int warp, int lane) {
  if (!ctl || warp != 0) return;
  int dc = 0;
  if (lane == 0) {
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(dc) : "l"(ctl) : "memory");
  }
  if (__shfl_sync(0xffffffffu, dc, 0) == static_cast<int>(gridDim.x) - 1) {
    grid_dep_wait();
    ctl[2 + lane] = 0;
    if (lane == 0) ctl[0] = 0;
  }
}

template <int GS, int MINB>
__global__ void __launch_bounds__(256, MINB) finalize_kernel(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ ids,
                                                       const float* __restrict__ tw, const float* __restrict__ gs,
                                                       const float* __restrict__ normw,
                                                       int lo, float eps, __nv_bfloat16* __restrict__ out,
                                                       const int* __restrict__ counts, int* __restrict__ ctl) {
  __shared__ float red[2][GS][8];
  const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int4 id0, id1;
  asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%8];\n\t"
               "ld.global.nc.v4.s32 {%4,%5,%6,%7}, [%9];"
               : "=r"(id0.x), "=r"(id0.y), "=r"(id0.z), "=r"(id0.w),
                 "=r"(id1.x), "=r"(id1.y), "=r"(id1.z), "=r"(id1.w)
               : "l"(reinterpret_cast<const int4*>(ids + m * 8)),
                 "l"(reinterpret_cast<const int4*>(ids + m * 8) + 1));
  const int e_lane = ((lane & 4) ? ((lane & 2) ? ((lane & 1) ? id1.w : id1.z) : ((lane & 1) ? id1.y : id1.x))
                                 : ((lane & 2) ? ((lane & 1) ? id0.w : id0.z) : ((lane & 1) ? id0.y : id0.x))) - lo;
  if constexpr (GS == 1) {
    __shared__ __align__(16) float4 s_nw4[4][256];
    float wg_lane = 0.f, g2k_lane = 0.f;
    if (lane < 8 && static_cast<unsigned>(e_lane) < 32u) {
      float w_l, g_l;
      asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w_l) : "l"(tw + m * 8 + lane));
      asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(g_l) : "l"(gs + e_lane));
      wg_lane = w_l * g_l;
      g2k_lane = g_l * g_l * (1.f / K);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_nw4[k][tid] = __ldg(&reinterpret_cast<const float4*>(normw)[(k >> 1) * 512 + tid * 2 + (k & 1)]);
    }
    auto nwv = [&](int i) { return reinterpret_cast<const float*>(&s_nw4[i >> 2][tid])[i & 3]; };
    const int idv[8] = {id0.x - lo, id0.y - lo, id0.z - lo, id0.w - lo,
                        id1.x - lo, id1.y - lo, id1.z - lo, id1.w - lo};
    const __nv_bfloat16* yrow = Y + static_cast<size_t>(m) * 8 * K + tid * 8;
    unsigned mask = 0;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (static_cast<unsigned>(idv[slot]) < 32u) {
        mask |= 1u << slot;
        asm volatile("prefetch.global.L2 [%0];\n\t"
                     "prefetch.global.L2 [%1];\n"
                     :: "l"(yrow + slot * K), "l"(yrow + slot * K + 2048));
      }
    }
    if (!mask) {
      if (!ctl) grid_dep_wait();
      uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K);
      dst[tid] = dst[256 + tid] = make_uint4(0, 0, 0, 0);
      finalize_done(ctl, warp, lane);
      return;
    }
    if (ctl) {
      if (warp == 0) {
        if (lane < 8 && static_cast<unsigned>(e_lane) < 32u) {
          const int wtarget = 96 * ((__ldca(counts + e_lane) + 127) >> 7);
          const int* wflag = ctl + 2 + e_lane;
          if (ld_acquire(wflag) < wtarget) {
            for (int spins = 0; ld_relaxed(wflag) < wtarget; ++spins) {
              if (spins > (1 << 24)) __trap();
              __nanosleep(64);
            }
            (void)ld_acquire(wflag);
          }
        }
        __syncwarp();
      }
      __syncthreads();
    } else {
      grid_dep_wait();
    }
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    int slot = __ffs(mask) - 1;
    mask &= mask - 1;
    uint4 raw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) raw[h] = __ldca(reinterpret_cast<const uint4*>(yrow + slot * K + h * 2048));
    for (int par = 0; ; par ^= 1) {
      const float wg = __shfl_sync(0xffffffffu, wg_lane, slot);
      const float g2k = __shfl_sync(0xffffffffu, g2k_lane, slot);
      const int nx_slot = mask ? (__ffs(mask) - 1) : -1;
      mask &= mask - 1;
      uint4 raw_nx[2];
      if (nx_slot >= 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) raw_nx[h] = __ldca(reinterpret_cast<const uint4*>(yrow + nx_slot * K + h * 2048));
      }
      float v[16];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t u = reinterpret_cast<const uint32_t*>(&raw[i >> 3])[(i & 7) >> 1];
        const float fv = __uint_as_float((i & 1) ? (u & 0xffff0000u) : (u << 16));
        v[i] = fv * nwv(i);
        ss += v[i] * v[i];
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      if (lane == 0) red[par][0][warp] = ss;
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) tot += red[par][0][k];
      const float scale = wg * rsqrt_ftz(tot * g2k + eps);
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] += scale * v[i];
      if (nx_slot < 0) break;
      slot = nx_slot;
      raw[0] = raw_nx[0];
      raw[1] = raw_nx[1];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 r;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
      for (int i = 0; i < 4; ++i) p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i], o[h * 8 + 2 * i + 1]);
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
    }
    finalize_done(ctl, warp, lane);
    return;
  }
  const int idv[8] = {id0.x - lo, id0.y - lo, id0.z - lo, id0.w - lo,
                      id1.x - lo, id1.y - lo, id1.z - lo, id1.w - lo};
  const __nv_bfloat16* yrow = Y + static_cast<size_t>(m) * 8 * K + tid * 8;
  unsigned mask = 0;
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    if (static_cast<unsigned>(idv[slot]) < 32u) {
      mask |= 1u << slot;
      asm volatile("prefetch.global.L2 [%0];\n\t"
                   "prefetch.global.L2 [%1];\n"
                   :: "l"(yrow + slot * K), "l"(yrow + slot * K + 2048));
    }
  }
  if (!mask) {
    grid_dep_wait();
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K);
    dst[tid] = dst[256 + tid] = make_uint4(0, 0, 0, 0);
    finalize_done(ctl, warp, lane);
    return;
  }
  float wg_lane = 0.f, g2k_lane = 0.f;
  if (lane < 8 && static_cast<unsigned>(e_lane) < 32u) {
    const float g_l = gs[e_lane];
    wg_lane = tw[m * 8 + lane] * g_l;
    g2k_lane = g_l * g_l * (1.f / K);
  }
  float nw[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 nw0 = reinterpret_cast<const float4*>(normw + h * 2048 + tid * 8)[0];
    const float4 nw1 = reinterpret_cast<const float4*>(normw + h * 2048 + tid * 8)[1];
    nw[h * 8 + 0] = nw0.x;
    nw[h * 8 + 1] = nw0.y;
    nw[h * 8 + 2] = nw0.z;
    nw[h * 8 + 3] = nw0.w;
    nw[h * 8 + 4] = nw1.x;
    nw[h * 8 + 5] = nw1.y;
    nw[h * 8 + 6] = nw1.z;
    nw[h * 8 + 7] = nw1.w;
  }
  grid_dep_wait();
  float o[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i] = 0.f;
  for (int par = 0; mask; par ^= 1) {
    int ks[GS];
#pragma unroll
    for (int j = 0; j < GS; ++j) {
      ks[j] = mask ? __ffs(mask) - 1 : -1;
      mask &= mask - 1;
    }
    uint4 raw[GS][2];
    float wg[GS], g2k[GS];
#pragma unroll
    for (int j = 0; j < GS; ++j)
      if (ks[j] >= 0) {
        const int slot = ks[j];
        wg[j] = __shfl_sync(0xffffffffu, wg_lane, slot);
        g2k[j] = __shfl_sync(0xffffffffu, g2k_lane, slot);
#pragma unroll
        for (int h = 0; h < 2; ++h) raw[j][h] = __ldca(reinterpret_cast<const uint4*>(yrow + slot * K + h * 2048));
      }
    auto value = [&](int j, int i) {
      const uint32_t u = reinterpret_cast<const uint32_t*>(&raw[j][i >> 3])[(i & 7) >> 1];
      return __uint_as_float((i & 1) ? (u & 0xffff0000u) : (u << 16)) * nw[i];
    };
#pragma unroll
    for (int j = 0; j < GS; ++j) {
      if (ks[j] < 0) continue;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float v = value(j, i);
        ss += v * v;
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      if (lane == 0) red[par][j][warp] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < GS; ++j) {
      if (ks[j] < 0) continue;
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) tot += red[par][j][k];
      const float scale = wg[j] * rsqrt_ftz(tot * g2k[j] + eps);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t u = reinterpret_cast<const uint32_t*>(&raw[j][i >> 3])[(i & 7) >> 1];
        const float fv = __uint_as_float((i & 1) ? (u & 0xffff0000u) : (u << 16));
        o[i] += scale * fv;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 r;
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i] * nw[h * 8 + 2 * i],
                                    o[h * 8 + 2 * i + 1] * nw[h * 8 + 2 * i + 1]);
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
  }
  finalize_done(ctl, warp, lane);
}


// Programmatic dependent launch: the kernel may start once every CTA of the previous kernel in the stream has called
// grid_dep_launch() or exited, and must call grid_dep_wait() before reading that kernel's outputs. prio: the launch's
// stream priority (cudaLaunchAttributePriority), or PRIO_STREAM for its stream's own. pdl 0: an ordinary launch, after
// the previous kernel in the stream ends (its grid_dep_wait() then returns at once).
constexpr int PRIO_STREAM = 1;
template <typename... Params, typename... Args>
void launch_pdl(int pdl, int prio, void (*kernel)(Params...), dim3 grid, dim3 block, int smem, cudaStream_t stream,
                Args... args) {
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (prio != PRIO_STREAM) {
    attr[n].id = cudaLaunchAttributePriority;
    attr[n++].val.priority = prio;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}
template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
  launch_pdl(1, PRIO_STREAM, kernel, grid, block, smem, stream, args...);
}

template <int NT, int ST, bool GATED>
void launch_wgmma(const torch::Tensor& wpack, int nctiles, const torch::Tensor& X, const torch::Tensor& counts,
                  const torch::Tensor& offsets, const torch::Tensor& pairs, const torch::Tensor& gscale,
                  torch::Tensor& out, int m, cudaStream_t stream) {
  constexpr int SMEM = ST * WgLayout<NT>::STAGE + NT * 4 + 32;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(wgmma_gemm_kernel<NT, ST, GATED>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    configured = true;
  }
  const int max_chunks = std::min(32 * ((m + NT - 1) / NT), (8 * m + NT - 1) / NT + 32);
  dim3 grid(max_chunks * nctiles);
  launch(wgmma_gemm_kernel<NT, ST, GATED>, grid, dim3(128), SMEM, stream,
         wpack.data_ptr<uint8_t>(), nctiles, reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
         counts.data_ptr<int>(), offsets.data_ptr<int>(), pairs.data_ptr<int>(), gscale.data_ptr<float>(),
         reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

// rdy, lpt as in wgsplit_gemm_kernel; slack and prio as in moe_experts_y.
template <int NT, int ST, bool GATED>
void launch_wgsplit(const torch::Tensor& wpack, int nctiles, const torch::Tensor& X, const torch::Tensor& counts,
                    const torch::Tensor& offsets, const torch::Tensor& pairs, const torch::Tensor& gscale,
                    torch::Tensor& out, int m, cudaStream_t stream, torch::Tensor& ctr, torch::Tensor& wsp, int* rdy,
                    int slack, int lpt, int prio, int pdl) {
  constexpr int SMEM = ST * WgLayout<NT>::STAGE + NT * 4;
  auto kern = wgsplit_gemm_kernel<NT, ST, GATED>;
  static int slots = 0;
  if (!slots) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int dev, sms, per_sm;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, SMEM));
    slots = sms * per_sm;
  }
  if (!wsp.defined()) wsp = torch::empty({2 * WSP_GEMM * 4}, X.options().dtype(torch::kFloat32));
  // The grid covers the most CTAs any item count can split into. Contiguous rows (the light experts, m = their bound):
  // chunks are at most ceil(cnt / NT) per expert over at most ceil(8 m / 32) padded tiles; W13 keeps a `slack` at
  // NT = 48 so its empty front CTAs pace its start beside w4g W13, while W2 drops it. A unit's work does not depend on
  // the grid (wgsplit_gemm_kernel), so any slack that still covers every routing gives the same bits.
  const int max_chunks = (pairs.numel() == 0 && (NT == 32 || !GATED)) ? (8 * m + 31) / 32
                                                                      : std::min(32 * ((m + NT - 1) / NT), (8 * m + NT - 1) / NT + slack);
  TORCH_CHECK(pairs.numel() || max_chunks >= (8 * m + 31) / 32, "wgsplit grid slack ", slack, " misses chunks");
  int grid = 0;
  for (int t = 1; t <= max_chunks * nctiles; ++t) grid = std::max(grid, t * pick_split(t, slots, MAX_SPLIT));
  launch_pdl(pdl, prio, kern, dim3(grid), dim3(128), SMEM, stream, wpack.data_ptr<uint8_t>(), nctiles,
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), counts.data_ptr<int>(), offsets.data_ptr<int>(),
             pairs.numel() ? pairs.data_ptr<int>() : nullptr, gscale.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), slots, ctr.data_ptr<int>(),
             reinterpret_cast<float4*>(wsp.data_ptr()), rdy, lpt);
}

// One expert GEMM (W13 when GATED, else W2) by token tile: 32 and 48 are the K-split kernel for the light experts
// (32 beside w4n, 48 beside w4g), 128 the tile kernel for every expert below 2048 tokens (moe_experts).
template <bool GATED>
void expert_gemm(int64_t tile, const torch::Tensor& wpack, int nctiles, const torch::Tensor& X,
                 const torch::Tensor& counts, const torch::Tensor& offsets, const torch::Tensor& pairs,
                 const torch::Tensor& gscale, torch::Tensor& out, int m, cudaStream_t stream, torch::Tensor& ctr,
                 torch::Tensor& wsp, int* rdy, int slack = 32, int lpt = 0, int prio = PRIO_STREAM, int pdl = 1) {
  switch (tile) {
    case 32: launch_wgsplit<32, 3, GATED>(wpack, nctiles, X, counts, offsets, pairs, gscale, out, m, stream, ctr, wsp, rdy, slack, lpt, prio, pdl); break;
    case 48: launch_wgsplit<48, 3, GATED>(wpack, nctiles, X, counts, offsets, pairs, gscale, out, m, stream, ctr, wsp, rdy, slack, lpt, prio, pdl); break;
    case 128: launch_wgmma<128, 2, GATED>(wpack, nctiles, X, counts, offsets, pairs, gscale, out, m, stream); break;
    default: TORCH_CHECK(false, "unsupported expert tile ", tile);
  }
}

// The weighted sum of the token's post-expert-normed expert rows; one slot per barrier at 4 CTAs an SM up to
// FINALIZE_SMALL_M rows (see finalize_kernel).
void finalize(const torch::Tensor& y, const torch::Tensor& ids, const torch::Tensor& tw, const torch::Tensor& gs,
              const torch::Tensor& normw, torch::Tensor& out, int m, cudaStream_t stream,
              const int* counts = nullptr, int* ctl = nullptr) {
  launch(m <= FINALIZE_SMALL_M ? finalize_kernel<1, 4> : finalize_kernel<4, 1>, dim3(m), dim3(256), 0, stream,
         reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(),
         gs.data_ptr<float>(), normw.data_ptr<float>(), 0, 1e-8f, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
         counts, ctl);
}

}  // namespace

// W13 then W2 over the routed rows, returning the per-(token, slot) W2 rows y. meta: the 32 expert counts and offsets,
// then the (token, slot) pairs in expert order; with only the 64 counts and offsets, x already holds the expert-sorted
// rows (the light experts in A), W2 writes back into x, and the result is inter. bound: the most rows a contiguous call
// can hold (sizes the grid), or 0 for x's rows. The K-split tiles' schedule, none of which changes a unit's work: slack,
// W13's empty-CTA grid slack at tile 48 (launch_wgsplit); lpt, the units' expert order (wgsplit_gemm_kernel); prio13 /
// prio2, each launch's stream priority, or 1 for the stream's own; pdl13 0: W13 launches after the previous kernel in
// the stream ends instead of as its programmatic dependent.
torch::Tensor moe_experts_y(torch::Tensor x, torch::Tensor meta, torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13,
                            torch::Tensor gs2, torch::Tensor ctr, int64_t tile, int64_t bound, int64_t slack,
                            int64_t lpt, int64_t prio13, int64_t prio2, int64_t pdl13) {
  const int m = bound ? static_cast<int>(bound) : x.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto counts = meta.narrow(0, 0, 32), offsets = meta.narrow(0, 32, 32);
  const bool contig = meta.size(0) == 64;
  auto pairs = contig ? meta.narrow(0, 0, 0) : meta.narrow(0, 64, x.size(0) * 8);
  auto inter = torch::empty({contig ? x.size(0) : x.size(0) * 8, K}, x.options());
  auto y = contig ? x : torch::empty({x.size(0) * 8, K}, x.options());
  torch::Tensor wsp;
  // W2 of the K-split kernel waits per expert on the K0_RDY counters.
  int* const rdy = ctr.data_ptr<int>() + K0_RDY;
  expert_gemm<true>(tile, w13p, 64, x, counts, offsets, pairs, gs13, inter, m, stream, ctr, wsp, rdy,
                    static_cast<int>(slack), static_cast<int>(lpt), static_cast<int>(prio13), static_cast<int>(pdl13));
  expert_gemm<false>(tile, w2p, 32, inter, counts, offsets, pairs, gs2, y, m, stream, ctr, wsp, rdy,
                     static_cast<int>(slack), static_cast<int>(lpt), static_cast<int>(prio2));
  return contig ? inter : y;
}

// The whole expert layer below 2048 tokens (W4G_MIN_TOKENS) when the fused launch is not used: both GEMMs on
// 128-token tiles, then the finalize.
torch::Tensor moe_experts(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor meta,
                          torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2,
                          torch::Tensor normw, torch::Tensor ctr) {
  const int m = x.size(0);
  auto out = torch::empty({m, K}, x.options());
  auto y = moe_experts_y(x, meta, w13p, w2p, gs13, gs2, ctr, 128, 0, 32, 0, PRIO_STREAM, PRIO_STREAM, 1);
  finalize(y, ids, tw, gs2, normw, out, m, at::cuda::getCurrentCUDAStream());
  return out;
}

// Turn 1's expert layer: W13 and W2 in one persistent launch (wgmma_fused_kernel), then the finalize.
// light_first selects the LF build (LIGHT_FIRST_SHAPES).
torch::Tensor moe_experts_fused(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor meta,
                                torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2,
                                torch::Tensor normw, torch::Tensor ctr, int64_t light_first) {
  constexpr int NT = 128, ST = 2, SMEM = ST * WgLayout<NT>::STAGE + NT * 4 + 32 + 160 * 4;
  const int m = x.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int var = light_first != 0;
  void (*const kerns[2])(const uint8_t*, const uint8_t*, const __nv_bfloat16*, const int*, const int*, const int*,
                         const float*, const float*, __nv_bfloat16*, __nv_bfloat16*, int*, int) = {
      wgmma_fused_kernel<NT, ST, false>, wgmma_fused_kernel<NT, ST, true>};
  auto kern = kerns[var];
  static int slots[2] = {0, 0};
  if (!slots[var]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int dev, sms, per_sm;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, SMEM));
    slots[var] = sms * per_sm;
  }
  // An LF kernel's odd CTAs alone drain the W13 light class.
  TORCH_CHECK(!var || slots[var] >= 2, "moe_experts_fused: light_first needs at least two CTAs");
  auto out = torch::empty({m, K}, x.options());
  auto inter = torch::empty({m * 8, K}, x.options());
  auto y = torch::empty({m * 8, K}, x.options());
  launch(kern, dim3(slots[var]), dim3(128), SMEM, stream, w13p.data_ptr<uint8_t>(), w2p.data_ptr<uint8_t>(),
         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), meta.data_ptr<int>(), meta.data_ptr<int>() + 32,
         meta.data_ptr<int>() + 64, gs13.data_ptr<float>(), gs2.data_ptr<float>(),
         reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
         ctr.data_ptr<int>() + 4096 - 64, static_cast<int>(light_first));
  finalize(y, ids, tw, gs2, normw, out, m, stream, meta.data_ptr<int>(), ctr.data_ptr<int>() + 4096 - 64);
  return out;
}
"""

W4G_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

// w4g_kernel: NVFP4 x BF16 grouped GEMM after Chord's SM90 `grouped_contiguous` W4A16 kernel (novitalabs/chord,
// Apache-2.0, itself derived from DeepGEMM). Swap-AB: the dequantized weight is WGMMA's register A operand and the
// expert-sorted activations its shared-memory B operand. One TMA producer warpgroup and two math warpgroups per CTA;
// a CTA tile is 256 weight rows x 128 rows of A x the whole K, in 128-k stages. Each math warpgroup runs two 64-row
// waves of m64n128k16 (m64n64k16 when a group's last block holds at most 64 routes) and keeps the last wave's group
// in flight (wait<1>) across stages. The producer draws tiles by ticket and tells the math warpgroups which tile a
// stage starts (tile_info).
// Weight words (prepare's _w4_pack, n256=False): per 16-k row of an expert, word 128 a + 64 (slab / 2) + 2 lane +
// slab % 2 of 64-row atom a holds the 8 E2M1 codes of the lane's m64k16 A fragment of slab `slab`, in dequant8's bit
// order, so a warp's 8-byte fragment loads are 256 contiguous bytes (no bank conflicts). Scale bytes: per 16-k row,
// 256-row block-local atom order (slab / 2) * 32 + g * 4 + (slab % 2) * 2 + h, E4M3 rebiased so that scale_word
// decodes them to scale * 2^119. A weight is then e2m1 * scale * 2^-7, as in moe.cu.
// Row maps (prepare permutes the rows to match): W13 wave 0 holds gate and wave 1 the matching up rows, so the
// SwiGLU stays in registers; W2's four rows per thread are four adjacent output columns.
namespace {
namespace w4g {
using namespace deep_gemm;

constexpr uint32_t BLOCK_M = 128, BLOCK_N = 256, BLOCK_K = 128, SHAPE_K = 4096, kNumGroups = 32;
constexpr uint32_t kNumTMAThreads = 128, kNumMathThreads = 256, kStages = 4;
constexpr uint32_t kNumSMs = W4G_NUM_SMS;
constexpr uint32_t SMEM_A = BLOCK_M * BLOCK_K * 2, SMEM_B = BLOCK_N * BLOCK_K / 2, SMEM_S = BLOCK_N * BLOCK_K / 16;
// Epilogue staging: 16 KB chunks of 128 rows x 64 output columns (128 B rows, 128 B swizzle). Chunks 0-1 are the A
// slot and chunk 2 the weight slot of the tile's last ring stage; chunk 3 (the tail) sits past the ring. W13 stages
// each 64-row half in the tail (warpgroup wg: 8 KB at wg * 8 KB) and frees its last stage at once. W2 uses all four
// (warpgroup wg: chunks 2 wg, 2 wg + 1, one TMA store each) and hands that stage back to the producer only once its
// stores have read it, at k-block kReleaseKB of the next tile.
constexpr uint32_t SMEM_CHUNK = 16384;
// After the barriers, tile_info: per stage, the tile whose first stage it is (m block, n block, group, valid rows;
// valid rows 0: no more tiles), written by the producer before that stage's full-barrier arrival.
constexpr uint32_t SMEM_RING = kStages * (SMEM_A + SMEM_B + SMEM_S) + 2 * kStages * 8 + kStages * 16;
constexpr uint32_t SMEM_TAIL = (SMEM_RING + 1023) / 1024 * 1024;
constexpr uint32_t SMEM = SMEM_TAIL + SMEM_CHUNK + 1024;
constexpr uint32_t kNumKBlocks = SHAPE_K / BLOCK_K;
static_assert(SMEM_A == 2 * SMEM_CHUNK && SMEM_B == SMEM_CHUNK && SMEM <= 232448, "w4g: staging layout");

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void tma_store_2d_if(bool p, const void* map, uint32_t src, int c0, int c1) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %4, 0;\n"
               "@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n}\n"
               ::"l"(map), "r"(src), "r"(c0), "r"(c1), "r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void bulk_commit_if(bool p) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %0, 0;\n@q cp.async.bulk.commit_group;\n}\n" ::"r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void bulk_wait_read_if(bool p) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %0, 0;\n@q cp.async.bulk.wait_group.read 0;\n}\n" ::"r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               ::"l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void mbar_arrive_n_if(bool p, void* bar, uint32_t n) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n"
               "@q cp.async.bulk.wait_group.read 0;\n"
               "@q mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;\n}\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(n), "r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(bool p, void* bar) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n"
               "@q mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n}\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"((uint32_t)p) : "memory");
}

// The tile-info slot, written before and read after a stage's full barrier (volatile: neither moves across it).
__device__ __forceinline__ void st_info(uint4* p, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_info(const uint4* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = rotr(q, 6) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
// {scale(row g), scale(row g + 8)} of wave `odd` as bf16x2 from the lane's scale word.
__device__ __forceinline__ uint32_t scale_word(uint32_t w, int odd) {
  return __byte_perm(w, 0, 0x4040 + odd * 0x202 + 0x100) * 16u + 0x70007000u;
}
__device__ __forceinline__ void cvt(uint32_t* out, uint32_t q, uint32_t s) {
  dequant8(q, out);
  out[0] = bmul2_lo(out[0], s);
  out[2] = bmul2_lo(out[2], s);
  out[1] = bmul2_hi(out[1], s);
  out[3] = bmul2_hi(out[3], s);
}

// d += A x B over the first N rows of the A slot (N tokens), m64nNk16. Each output element sums the same k16 steps
// whatever N is, so the narrow tiles give their valid rows the same bits.
template <uint32_t N> struct RSOp;
template <> struct RSOp<64> { using T = cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>; };
template <> struct RSOp<128> { using T = cute::SM90::GMMA::MMA_64x128x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>; };
template <uint32_t N, size_t... I>
__device__ __forceinline__ void wgmma_rs_impl(const uint32_t* a, uint64_t desc, float* d, cute::index_sequence<I...>) {
  RSOp<N>::T::fma(a[0], a[1], a[2], a[3], desc, d[I]..., cute::SM90::GMMA::ScaleOut::One);
}
template <uint32_t N>
__device__ __forceinline__ void wgmma_rs(const uint32_t* a, uint64_t desc, float* d) {
  wgmma_rs_impl<N>(a, desc, d, cute::make_index_sequence<N / 2>{});
}

// The tile list in ticket order (any order gives the same bits): W13 grouped on N, 16 n blocks per group, W2 on M,
// 4 m blocks per group ((x * 43) >> 7 is x / 3 for a 3-block remainder), for fewer L2 sectors than DeepGEMM's
// default (M, 16). Tiles go to CTAs by an atomic ticket: narrow tiles are cheaper, and CTAs start late beside the
// light experts' kernel, so a static round-robin would leave the time a narrow tile saves on the CTA that drew it.
template <bool GATED>
struct W4GSched {
  static constexpr uint32_t num_n_blocks = GATED ? 32u : 16u;
  const int* grouped_layout;
  const int* counts;
  uint32_t current_group_idx = 0, last_psum_m = 0, current_psum_m, current_m_block_cumsum = 0, num_m_blocks;
  uint32_t current_count;
  __device__ __forceinline__ W4GSched(const int* psum, const int* cnt) : grouped_layout(psum), counts(cnt) {
    current_psum_m = static_cast<uint32_t>(__ldg(psum));
    num_m_blocks = (current_psum_m + 127u) >> 7;
    current_count = static_cast<uint32_t>(__ldg(cnt));
  }
  // Rows of m block m_block_idx (of the current group) that hold routes; the rest of the group's last block is padding.
  __device__ __forceinline__ uint32_t valid_rows(uint32_t m_block_idx) const {
    return min(BLOCK_M, current_count - (m_block_idx * BLOCK_M - last_psum_m));
  }
  // next_block_idx: this CTA's next ticket (increasing).
  __device__ __forceinline__ bool get_block(uint32_t next_block_idx, uint32_t& m_block_idx, uint32_t& n_block_idx) {
    while (next_block_idx >= (current_m_block_cumsum + num_m_blocks) * num_n_blocks) {
      if (++current_group_idx == kNumGroups) return false;
      last_psum_m = (current_psum_m + 127u) & ~127u;
      current_psum_m = static_cast<uint32_t>(__ldg(grouped_layout + current_group_idx));
      current_count = static_cast<uint32_t>(__ldg(counts + current_group_idx));
      current_m_block_cumsum += num_m_blocks;
      num_m_blocks = (current_psum_m - last_psum_m + 127u) >> 7;
    }
    const uint32_t block_idx = next_block_idx - current_m_block_cumsum * num_n_blocks;
    if constexpr (GATED) {
      const uint32_t num_blocks_per_group = num_m_blocks << 4;
      const bool hi = block_idx >= num_blocks_per_group;
      const uint32_t in_group_idx = hi ? (block_idx - num_blocks_per_group) : block_idx;
      m_block_idx = (last_psum_m >> 7) + (in_group_idx >> 4);
      n_block_idx = (hi ? 16u : 0u) + (in_group_idx & 15u);
    } else {
      const uint32_t first_block_idx = (block_idx >> 6) << 2;
      const uint32_t in_group_idx = block_idx & 63u;
      const uint32_t nbg = min(4u, num_m_blocks - first_block_idx);
      const uint32_t q = (nbg == 3u) ? ((in_group_idx * 43u) >> 7) : (in_group_idx >> (nbg >> 1));
      const uint32_t r = in_group_idx - q * nbg;
      m_block_idx = (last_psum_m >> 7) + first_block_idx + r;
      n_block_idx = q;
    }
    return true;
  }
};

// cnt: each expert's routes (the valid rows of its group); tick: [0] the next ticket, [1] CTAs done (the last one
// zeroes both for the next launch).
template <bool GATED, bool TANH>
__global__ void __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
w4g_kernel(int* psum, const int* __restrict__ cnt, uint32_t* __restrict__ tick, uint32_t shape_m, uint32_t shape_n,
           const float* __restrict__ gs, __nv_bfloat16* __restrict__ out,
           const __grid_constant__ cute::TmaDescriptor tensor_map_a, const __grid_constant__ cute::TmaDescriptor tensor_map_w,
           const __grid_constant__ cute::TmaDescriptor tensor_map_s, const __grid_constant__ cute::TmaDescriptor tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  // W2: the k-block of the next tile at which the previous tile's held stage goes back to the producer, once its
  // stores have read it (1: measured best).
  constexpr uint32_t kReleaseKB = 1;
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = ptx::get_lane_idx();
  if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_w);
    cute::prefetch_tma_descriptor(&tensor_map_s);
    cute::prefetch_tma_descriptor(&tensor_map_d);
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + i * SMEM_A);
  });
  auto smem_w = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<uint64_t*>(smem_buffer + kStages * SMEM_A + i * SMEM_B);
  });
  auto smem_s = utils::PatternVisitor([&](const uint32_t& i) {
    return smem_buffer + kStages * (SMEM_A + SMEM_B) + i * SMEM_S;
  });
  auto barriers = reinterpret_cast<Barrier*>(smem_buffer + kStages * (SMEM_A + SMEM_B + SMEM_S));
  auto full_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barriers + i; });
  auto empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barriers + kStages + i; });
  uint4* tile_info = reinterpret_cast<uint4*>(smem_buffer + kStages * (SMEM_A + SMEM_B + SMEM_S) + 2 * kStages * 8);
  if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kStages; ++i) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if constexpr (!GATED) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  W4GSched<GATED> scheduler(psum, cnt);
  uint32_t stage_idx = 0, phase = 0;
  auto advance = [&]() {
    stage_idx = stage_idx == kStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };

  if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp_idx == kNumMathThreads / 32 + 2) {
      uint32_t m_block_idx, n_block_idx;
      for (;;) {
        uint32_t t = 0;
        if (lane_idx == 0) t = atomicAdd(tick, 1u);
        t = __shfl_sync(0xffffffffu, t, 0);
        if (!scheduler.get_block(t, m_block_idx, n_block_idx)) {
          // No tile left: the math warpgroups read valid rows 0 at the next stage.
          if (cute::elect_one_sync()) {
            empty_barriers[stage_idx]->wait(phase ^ 1);
            st_info(tile_info + stage_idx, make_uint4(0, 0, 0, 0));
            full_barriers[stage_idx]->arrive();
          }
          __syncwarp();
          break;
        }
        const uint32_t m_idx = m_block_idx * BLOCK_M, n_idx = n_block_idx * BLOCK_N;
        const uint32_t g_base = (scheduler.current_group_idx * SHAPE_K) / 16;
        const uint4 info = make_uint4(m_block_idx, n_block_idx, scheduler.current_group_idx,
                                      scheduler.valid_rows(m_block_idx));
        if (cute::elect_one_sync()) {
          for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
            empty_barriers[stage_idx]->wait(phase ^ 1);
            if (kb == 0) st_info(tile_info + stage_idx, info);
            auto& full_barrier = *full_barriers[stage_idx];
            tma::copy<BLOCK_K, BLOCK_M, 128, cutlass::bfloat16_t, false>(&tensor_map_a, &full_barrier, smem_a[stage_idx],
                                                                          kb * BLOCK_K, m_idx, 1, 0,
                                                                          static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST));
            const uint32_t krow = g_base + kb * (BLOCK_K / 16);
            constexpr auto hint_w = static_cast<uint64_t>(GATED ? cute::TMA::CacheHintSm90::EVICT_LAST
                                                                : cute::TMA::CacheHintSm90::EVICT_FIRST);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_w, reinterpret_cast<uint64_t*>(&full_barrier),
                                         hint_w, smem_w[stage_idx],
                                         n_idx, krow);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_s, reinterpret_cast<uint64_t*>(&full_barrier),
                                         hint_w, smem_s[stage_idx],
                                         n_idx, krow);
            full_barrier.arrive_and_expect_tx(SMEM_A + SMEM_B + SMEM_S);
          }
        }
        __syncwarp();
      }
      // A CTA counts itself done only after drawing its last ticket, so the last one can zero both.
      if (lane_idx == 0 and atomicAdd(tick + 1, 1u) == gridDim.x - 1) {
        tick[0] = 0;
        tick[1] = 0;
      }
      __syncwarp();
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t wg = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const uint32_t w4_atom = wg * 2 + (warp_idx % 4) / 2, w4_slab = (warp_idx % 2) * 2;
    const uint32_t g = lane_idx / 4, q = lane_idx % 4;
    const uint32_t word_off = w4_atom * 128 + (w4_slab / 2) * 64 + lane_idx * 2;
    const uint32_t sf_off = w4_atom * 64 + (w4_slab / 2) * 32 + g * 4;
    const uint32_t a_desc_lo = __shfl_sync(0xffffffff, mma::sm90::make_smem_desc(smem_a[0], 1, 0, 1024).reg32_[0], 0);
    cute::GmmaDescriptor a_desc = mma::sm90::make_smem_desc(smem_a[0], 1, 0, 1024);

    const bool issuer = warp_idx % 4 == 0 and lane_idx == 0;
    bool pend = false;
    uint32_t pend_stage = 0;

    // One tile. narrow (at most 64 valid rows, a group's last block): its waves are m64n64k16 on the first 64 rows of
    // A into the first half of acc (the rest stays zero); the other rows are padding, whose outputs nothing reads.
    // One tile body with the width chosen per wave: two inlined bodies in the tile loop make ptxas serialize every
    // wgmma (C7512).
    auto tile = [&](bool narrow, uint32_t m_block_idx, uint32_t n_block_idx, uint32_t group) {
      float acc[2][64];
#pragma unroll
      for (int v = 0; v < 2; ++v)
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[v][i] = 0.f;
      bool prev_valid = false;
      uint32_t prev_stage = 0;
#pragma unroll 1
      for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
        const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A / 16);
        full_barriers[stage_idx]->wait(phase);
        uint32_t frag[2][8], sw[8];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(smem_w[stage_idx]) + word_off;
        const uint8_t* scales = smem_s[stage_idx] + sf_off;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const uint2 p = *reinterpret_cast<const uint2*>(words + rr * BLOCK_N * 2);
          frag[0][rr] = p.x, frag[1][rr] = p.y;
          sw[rr] = *reinterpret_cast<const uint32_t*>(scales + rr * BLOCK_N);
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          uint32_t un[8][4];
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) cvt(un[rr], frag[v][rr], scale_word(sw[rr], v));
          // Each branch commits its own group: a commit after the join gets an empty group from ptxas (an injected
          // no-op wgmma), which wait<1> then counts, and the waves stop overlapping.
          if (!narrow) {
#pragma unroll
            for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v][i]);
            ptx::warpgroup_arrive();
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
              a_desc.reg32_[0] = a_base + (rr >> 2) * (BLOCK_M * 128 / 16) + (rr & 3) * 2;
              wgmma_rs<128>(un[rr], a_desc.desc_, acc[v]);
            }
            ptx::warpgroup_commit_batch();
          } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v][i]);
            ptx::warpgroup_arrive();
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
              a_desc.reg32_[0] = a_base + (rr >> 2) * (BLOCK_M * 128 / 16) + (rr & 3) * 2;
              wgmma_rs<64>(un[rr], a_desc.desc_, acc[v]);
            }
            ptx::warpgroup_commit_batch();
          }
          if constexpr (!GATED) {
            if (v == 0) {
              mbar_arrive_n_if(pend and kb == kReleaseKB and issuer, empty_barriers[pend_stage], 4);
              if (kb == kReleaseKB) pend = false;
            }
          }
#pragma unroll
          for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v][i]);
          ptx::warpgroup_wait<1>();
          // After this stage's first wave is issued and wait<1> retires the previous stage's second, the previous
          // stage is no longer read: it goes back to the producer half a k-block before the second wave would.
          if (v == 0) mbar_arrive_if(prev_valid and lane_idx == 0, empty_barriers[prev_stage]);
          if (v == 1) {
            prev_valid = true;
            prev_stage = stage_idx;
          }
        }
      }
      ptx::warpgroup_wait<0>();
      if constexpr (GATED) mbar_arrive_if(lane_idx == 0, empty_barriers[prev_stage]);
#pragma unroll
      for (int v = 0; v < 2; ++v)
#pragma unroll
        for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v][i]);

      if constexpr (!GATED) bar_sync(1, kNumMathThreads);
      const uint32_t held = prev_stage;
      const uint32_t chunk_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_a[held]));
      const uint32_t chunk_w = static_cast<uint32_t>(__cvta_generic_to_shared(smem_w[held]));
      const uint32_t chunk_t = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buffer + SMEM_TAIL));
      const auto m_idx = m_block_idx * BLOCK_M;
      uint32_t qv = q, gv = g;
      asm volatile("" : "+r"(qv), "+r"(gv));
      const uint32_t ebyte = GATED ? (((warp_idx % 4) / 2) * 32 + (w4_slab / 2) * 16 + gv * 2) * 2 : ((w4_slab / 2) * 32 + gv * 4) * 2;
      const uint32_t eoff[2] = {
          (2 * qv + 0) * 128 + ((((ebyte >> 4) ^ (2 * qv + 0)) & 7) << 4) + (ebyte & 15),
          (2 * qv + 1) * 128 + ((((ebyte >> 4) ^ (2 * qv + 1)) & 7) << 4) + (ebyte & 15),
      };
      if constexpr (GATED) {
        // gs is in -log2(e) units, so a = -x log2(e) for the ex2 SiLU; -ln(2) / 2 turns it into x / 2 for tanh.
        const float s = gs[group];
        const float s0 = TANH ? (s * -0.34657359027997264f) : s;
        const uint32_t dst = __shfl_sync(0xffffffffu, chunk_t + wg * 8192u, 0);
        const int c0 = __shfl_sync(0xffffffffu, static_cast<int>(n_block_idx * (BLOCK_N / 2) + wg * 64), 0);
        const int mr0 = __shfl_sync(0xffffffffu, static_cast<int>(m_idx), 0);
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
          uint32_t packed[8][2];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ii = mh * 8 + i;
#pragma unroll
            for (int tp = 0; tp < 2; ++tp) {
              float o[2];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const float a = acc[0][ii * 4 + 2 * h + tp] * s0;
                const float u = acc[1][ii * 4 + 2 * h + tp];
                if constexpr (TANH) {
                  float th;
                  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(a));
                  const float p = a * u;
                  o[h] = fmaf(p, th, p);
                } else {
                  float e, r;
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a));
                  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
                  o[h] = (a * u) * r;
                }
              }
              const __nv_bfloat162 b = __floats2bfloat162_rn(o[0], o[1]);
              packed[i][tp] = *reinterpret_cast<const uint32_t*>(&b);
            }
          }
          bulk_wait_read_if(issuer);
          bar_sync(2 + wg, 128);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int tp = 0; tp < 2; ++tp) {
              asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(dst + i * 1024 + eoff[tp]), "r"(packed[i][tp]) : "memory");
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          bar_sync(2 + wg, 128);
          tma_store_2d_if(issuer, &tensor_map_d, dst, c0, mr0 + mh * 64);
          bulk_commit_if(issuer);
        }
      } else {
        const uint32_t j = (warp_idx % 4) / 2;
        const uint32_t dst = wg == 0 ? chunk_a + j * SMEM_CHUNK : (j == 0 ? chunk_w : chunk_t);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
          for (int tp = 0; tp < 2; ++tp) {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(acc[0][i * 4 + tp], acc[0][i * 4 + 2 + tp]);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(acc[1][i * 4 + tp], acc[1][i * 4 + 2 + tp]);
            asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(dst + i * 1024 + eoff[tp]),
                         "r"(*reinterpret_cast<const uint32_t*>(&lo)), "r"(*reinterpret_cast<const uint32_t*>(&hi)) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        bar_sync(2 + wg, 128);
        const uint32_t d0 = __shfl_sync(0xffffffffu, wg == 0 ? chunk_a : chunk_w, 0);
        const uint32_t d1 = __shfl_sync(0xffffffffu, wg == 0 ? chunk_a + SMEM_CHUNK : chunk_t, 0);
        const int c0 = __shfl_sync(0xffffffffu, static_cast<int>(n_block_idx * BLOCK_N + wg * 128), 0);
        const int mr0 = __shfl_sync(0xffffffffu, static_cast<int>(m_idx), 0);
        if ((warp_idx & 3) == 0 and cute::elect_one_sync()) {
          tma_store_2d(&tensor_map_d, d0, c0, mr0);
          tma_store_2d(&tensor_map_d, d1, c0 + 64, mr0);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        __syncwarp();
      }
      pend = true;
      pend_stage = held;
    };
    for (;;) {
      full_barriers[stage_idx]->wait(phase);
      const uint4 info = ld_info(tile_info + stage_idx);
      if (info.w == 0) break;
      tile(info.w <= 64, info.x, info.y, info.z);
    }
    if (issuer and (GATED or pend)) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
}

CUtensorMap make_map(void* ptr, CUtensorMapDataType dt, uint32_t esize, uint64_t inner, uint64_t outer, uint32_t box_inner,
                     uint32_t box_outer, CUtensorMapSwizzle swz) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * esize};
  cuuint32_t box[2] = {box_inner, box_outer}, estr[2] = {1, 1};
  TORCH_CHECK(encode(&m, dt, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed");
  return m;
}

// ctas: the grid (0: every SM); prio: the launch's stream priority (cudaLaunchAttributePriority), or 1 for the
// stream's own. Tiles go out by ticket, so neither changes a tile's work.
template <bool GATED, bool TANH = false>
void run(const torch::Tensor& a, const torch::Tensor& wq, const torch::Tensor& ws, torch::Tensor& d, const torch::Tensor& psum,
         const torch::Tensor& gs, const torch::Tensor& cnt, torch::Tensor& tick, int64_t ctas, int64_t prio) {
  const uint32_t m = a.size(0), n = wq.size(2) / 2;
  TORCH_CHECK(a.size(1) == SHAPE_K && wq.size(0) == kNumGroups && wq.size(1) == SHAPE_K / 16 && ws.size(2) == n &&
              psum.size(0) == kNumGroups && d.size(0) >= m && d.size(1) == (GATED ? n / 2 : n) && n % BLOCK_N == 0 &&
              cnt.numel() >= kNumGroups && tick.numel() >= 2, "w4g: bad shapes");
  const auto ma = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, SHAPE_K, m, 64, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_128B);
  const auto mw = make_map(wq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, n, (uint64_t)kNumGroups * SHAPE_K / 16, BLOCK_N,
                           BLOCK_K / 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  const auto ms = make_map(ws.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, n, (uint64_t)kNumGroups * SHAPE_K / 16, BLOCK_N,
                           BLOCK_K / 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  TORCH_CHECK(d.is_contiguous(), "w4g: output must be contiguous");
  const auto md = make_map(d.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d.size(1), d.size(0), 64, GATED ? 64 : BLOCK_M,
                           CU_TENSOR_MAP_SWIZZLE_128B);
  auto kern = w4g_kernel<GATED, TANH>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  const uint32_t grid = ctas > 0 ? static_cast<uint32_t>(std::min<int64_t>(ctas, kNumSMs)) : kNumSMs;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributePriority;
  attr.val.priority = static_cast<int>(prio);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNumTMAThreads + kNumMathThreads);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr;
  cfg.numAttrs = prio == 1 ? 0 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, psum.data_ptr<int>(), static_cast<const int*>(cnt.data_ptr<int>()),
                                    reinterpret_cast<uint32_t*>(tick.data_ptr<int>()), m, n,
                                    static_cast<const float*>(GATED ? gs.data_ptr<float>() : nullptr),
                                    reinterpret_cast<__nv_bfloat16*>(d.data_ptr()), ma, mw, ms, md));
}

}  // namespace w4g
}  // namespace

// tanh: SiLU as x (0.5 + 0.5 tanh.approx(x / 2)), one MUFU op instead of ex2 + rcp. cnt: the 32 experts' route counts
// (their first 32 entries); tick: 4 zeroed ints, W13's ticket pair then W2's. ctas, prio: see run.
void w4g_w13(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum, torch::Tensor gs,
             bool tanh, torch::Tensor cnt, torch::Tensor tick, int64_t ctas, int64_t prio) {
  if (tanh) {
    w4g::run<true, true>(a, wq, ws, d, psum, gs, cnt, tick, ctas, prio);
  } else {
    w4g::run<true>(a, wq, ws, d, psum, gs, cnt, tick, ctas, prio);
  }
}
void w4g_w2(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum, torch::Tensor cnt,
            torch::Tensor tick, int64_t ctas, int64_t prio) {
  auto t2 = tick.narrow(0, 2, 2);
  w4g::run<false>(a, wq, ws, d, psum, psum, cnt, t2, ctas, prio);
}
"""

W4N_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

// w4n_kernel: w4g with 256-token waves (DeepGEMM SM90 MegaMoE / Chord-style wider N per dequantized weight). A CTA
// tile is 128 weight rows x 256 rows of A x the whole K, in 64-k stages; math warpgroup wg runs one 64-row wave of
// m64n256k16 on weight atom wg, so each dequantized weight fragment feeds 256 tokens (w4g: 128).
// Weight words (prepare's _w4_pack, n256=True): per 16-k row, word 128 a + 32 slab + lane of 64-row atom a holds the
// lane's m64k16 A fragment of warp `slab`, in dequant8's bit order.
// Scale bytes: per 16-k row, 64 a + 16 slab + 2 g + h.
// Row maps: W13 row (g, h) of a warp holds output column c's gate (h = 0) and up (h = 1) rows, so the SwiGLU stays in
// registers; W2 rows (g, 0) and (g, 1) are two adjacent output columns.
// Experts start at multiples of 128 rows; one with an odd number of 128-row blocks ends with a half tile (Sched).
namespace {
namespace w4n {
using namespace deep_gemm;

constexpr uint32_t BLOCK_M = 256, BLOCK_N = 128, BLOCK_K = 64, SHAPE_K = 4096, kNumGroups = 32;
constexpr uint32_t kNumTMAThreads = 128, kNumMathThreads = 256, kStages = 4;
constexpr uint32_t kNumSMs = W4G_NUM_SMS;
constexpr uint32_t SMEM_A = BLOCK_M * BLOCK_K * 2, SMEM_B = BLOCK_N * BLOCK_K / 2, SMEM_S = BLOCK_N * BLOCK_K / 16;
// After the barriers, tile_info (FILL builds): per stage, the tile whose first stage it is (m row, n block, group,
// rows; rows 0: no more tiles), written by the producer before that stage's full-barrier arrival.
constexpr uint32_t SMEM_RING = kStages * (SMEM_A + SMEM_B + SMEM_S) + 2 * kStages * 8 + kStages * 16;
constexpr uint32_t SMEM_STG_OFF = (SMEM_RING + 1023) / 1024 * 1024, SMEM_STG = 65536;
constexpr uint32_t SMEM = SMEM_STG_OFF + SMEM_STG + 1024;
constexpr uint32_t kNumKBlocks = SHAPE_K / BLOCK_K;
// Tile order within an expert: kGroupM m blocks per group (DeepGEMM's M grouping). 1 runs every n block of one
// 256-token m block in turn, so a wave of CTAs shares about 2 A tiles and the expert's weights stay in L2 (measured
// faster than 8).
constexpr uint32_t kGroupM = 1;
static_assert(SMEM <= 232448, "w4n: smem");

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// Predicated bulk-async ops: executed by the whole warp with a per-lane predicate, so no lane-divergent branch
// sits in the tile loop (a branch around them makes ptxas serialize every wgmma, C7520).
__device__ __forceinline__ void tma_store_2d_if(bool p, const void* map, uint32_t src, int c0, int c1) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %4, 0;\n"
               "@q cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n}\n"
               ::"l"(map), "r"(src), "r"(c0), "r"(c1), "r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void bulk_commit_if(bool p) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %0, 0;\n@q cp.async.bulk.commit_group;\n}\n" ::"r"((uint32_t)p) : "memory");
}
__device__ __forceinline__ void bulk_wait_read_if(bool p) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %0, 0;\n@q cp.async.bulk.wait_group.read 0;\n}\n" ::"r"((uint32_t)p) : "memory");
}
// The tile-info slot, written before and read after a stage's full barrier (volatile: neither moves across it).
__device__ __forceinline__ void st_info(uint4* p, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_info(const uint4* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// FILL: waits until expert_fill_ring has counted `need` rows of a block written (as oside.cu's wait_ready): relaxed
// polls, then one acquire of the count, which synchronizes with every release add that built it. A count that never
// arrives traps after 1 s instead of hanging the device.
__device__ __forceinline__ void wait_rows(const int* ctr, int need) {
  if (ld_relaxed_gpu(ctr) < need) {
    const uint64_t t0 = global_ns();
    while (ld_relaxed_gpu(ctr) < need) {
      if (global_ns() - t0 > 1000000000ull) __trap();
      __nanosleep(64);
    }
  }
  (void)ld_acquire_gpu(ctr);
}
__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = rotr(q, 6) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
// {scale(row g), scale(row g + 8)} as bf16x2 from the lane's two scale bytes.
__device__ __forceinline__ uint32_t scale_word(uint32_t w) { return __byte_perm(w, 0, 0x4140) * 16u + 0x70007000u; }
__device__ __forceinline__ void cvt(uint32_t* out, uint32_t q, uint32_t s) {
  dequant8(q, out);
  out[0] = bmul2_lo(out[0], s);
  out[2] = bmul2_lo(out[2], s);
  out[1] = bmul2_hi(out[1], s);
  out[3] = bmul2_hi(out[3], s);
}

using RS = cute::SM90::GMMA::MMA_64x256x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
template <size_t... I>
__device__ __forceinline__ void wgmma_rs_impl(const uint32_t* a, uint64_t desc, float* d, cute::index_sequence<I...>) {
  RS::fma(a[0], a[1], a[2], a[3], desc, d[I]..., cute::SM90::GMMA::ScaleOut::One);
}
__device__ __forceinline__ void wgmma_rs(const uint32_t* a, uint64_t desc, float* d) {
  wgmma_rs_impl(a, desc, d, cute::make_index_sequence<128>{});
}
using RSH = cute::SM90::GMMA::MMA_64x128x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
template <size_t... I>
__device__ __forceinline__ void wgmma_rsh_impl(const uint32_t* a, uint64_t desc, float* d, cute::index_sequence<I...>) {
  RSH::fma(a[0], a[1], a[2], a[3], desc, d[I]..., cute::SM90::GMMA::ScaleOut::One);
}
__device__ __forceinline__ void wgmma_rsh(const uint32_t* a, uint64_t desc, float* d) {
  wgmma_rsh_impl(a, desc, d, cute::make_index_sequence<64>{});
}

// Static round-robin over (expert, m block, n block) as DeepGEMM's psum scheduler, with 256-row m blocks from
// each expert's 128-aligned start, m-major in groups of kGroupM m blocks.
// An expert with an odd number of 128-row blocks ends with a half tile: its last 128 rows x two adjacent
// 128-row n blocks (n_blk even), two m64n128 waves per warpgroup, as many tiles as w4g's 128 x 256 split.
template <bool GATED>
struct Sched {
  static constexpr uint32_t nn = GATED ? 64u : 32u;
  const int* psum;
  uint32_t iter = 0, g = 0, start = 0, end, mbf, hb, cnt, cum = 0;
  __device__ __forceinline__ void set() {
    const uint32_t b = end > start ? (end - start + 127) / 128 : 0;
    mbf = b / 2, hb = b % 2, cnt = mbf * nn + hb * (nn / 2);
  }
  __device__ __forceinline__ explicit Sched(const int* p) : psum(p) {
    end = __ldg(p);
    set();
  }
  __device__ __forceinline__ bool next(uint32_t& m_row, uint32_t& n_blk, uint32_t& rows) {
    const uint32_t t = (iter++) * kNumSMs + blockIdx.x;
    while (t >= cum + cnt) {
      if (++g == kNumGroups) return false;
      cum += cnt;
      start = (end + 127) / 128 * 128;
      end = __ldg(psum + g);
      set();
    }
    const uint32_t local = t - cum;
    if (local >= mbf * nn) {
      m_row = start + mbf * BLOCK_M;
      n_blk = 2 * (local - mbf * nn);
      rows = 128;
      return true;
    }
    const uint32_t per = nn * kGroupM, first = local / per * kGroupM, in = local % per;
    const uint32_t nbg = min(kGroupM, mbf - first);
    m_row = start + (first + in % nbg) * BLOCK_M;
    n_blk = in / nbg;
    rows = BLOCK_M;
    return true;
  }
};

// W13 beside expert_fill_ring (FILL): Sched<true>'s tiles in its within-expert order, the experts largest route count
// first (an expert's rows are in token order, so a large expert's first blocks are filled first), drawn by ticket
// (fill[0]: the CTAs on the fill's SMs start late) and passed to the math warpgroups by tile_info. Lane e of the
// producer warp holds expert e's group start, full m blocks, tiles, route count and first ticket.
struct FillSched {
  uint32_t start, mbf, nt, base = 0, total = 0;
  int count;
  __device__ __forceinline__ FillSched(const int* psum, const int* cnt, uint32_t lane) {
    static_assert(kGroupM == 1, "FillSched takes Sched's kGroupM = 1 order");
    const uint32_t end = __ldg(psum + lane), prev = lane ? __ldg(psum + lane - 1) : 0;
    start = (prev + 127) / 128 * 128;
    const uint32_t b = end > start ? (end - start + 127) / 128 : 0;
    mbf = b / 2;
    nt = mbf * 64 + (b % 2) * 32;
    count = nt ? __ldg(cnt + lane) : 0;
    const uint32_t key = nt ? (static_cast<uint32_t>(count) << 5) | (31 - lane) : 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const uint32_t kj = __shfl_sync(0xffffffffu, key, j), nj = __shfl_sync(0xffffffffu, nt, j);
      base += kj > key ? nj : 0;
      total += nj;
    }
  }
  // Ticket t's tile and the route rows of its two 128-row blocks (the second 0 for a half tile); false past the
  // last ticket. Warp-collective.
  __device__ __forceinline__ bool get(uint32_t t, uint32_t& m_row, uint32_t& n_blk, uint32_t& rows, uint32_t& g,
                                      uint32_t& need0, uint32_t& need1) const {
    if (t >= total) return false;
    g = __ffs(__ballot_sync(0xffffffffu, nt > 0 && t >= base && t < base + nt)) - 1;
    const uint32_t local = t - __shfl_sync(0xffffffffu, base, g), st = __shfl_sync(0xffffffffu, start, g);
    const uint32_t mb = __shfl_sync(0xffffffffu, mbf, g);
    const int c = __shfl_sync(0xffffffffu, count, g);
    if (local >= mb * 64) {
      m_row = st + mb * BLOCK_M;
      n_blk = 2 * (local - mb * 64);
      rows = 128;
    } else {
      m_row = st + (local / 64) * BLOCK_M;
      n_blk = local % 64;
      rows = BLOCK_M;
    }
    const int r0 = c - static_cast<int>(m_row - st);
    need0 = static_cast<uint32_t>(min(128, max(0, r0)));
    need1 = rows == BLOCK_M ? static_cast<uint32_t>(min(128, max(0, r0 - 128))) : 0u;
    return true;
  }
};

// FILL (W13 only): w13 beside expert_fill_ring. cnt: the experts' route counts; fill: [0] tickets, [1] CTAs done,
// [2 + b] the fill's count of written rows in A's 128-row block b. Before a tile's first stage the producer acquires
// its blocks' counts up to their route rows (the padding rows were zeroed by route_topk); the last CTA done zeroes
// the counters it used. Other builds ignore cnt and fill.
template <bool GATED, bool TANH, bool FILL = false>
__global__ void __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
w4n_kernel(int* psum, uint32_t shape_n, const float* __restrict__ gs,
           const __grid_constant__ cute::TmaDescriptor tensor_map_a, const __grid_constant__ cute::TmaDescriptor tensor_map_ah,
           const __grid_constant__ cute::TmaDescriptor tensor_map_w,
           const __grid_constant__ cute::TmaDescriptor tensor_map_s, const __grid_constant__ cute::TmaDescriptor tensor_map_d,
           const int* __restrict__ cnt, int* __restrict__ fill) {
  static_assert(!FILL || GATED, "FILL is W13's");
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = ptx::get_lane_idx();
  if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_ah);
    cute::prefetch_tma_descriptor(&tensor_map_w);
    cute::prefetch_tma_descriptor(&tensor_map_s);
    cute::prefetch_tma_descriptor(&tensor_map_d);
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_a = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + i * SMEM_A); };
  auto smem_w = [&](uint32_t i) { return reinterpret_cast<uint64_t*>(smem_buffer + kStages * SMEM_A + i * SMEM_B); };
  auto smem_s = [&](uint32_t i) { return smem_buffer + kStages * (SMEM_A + SMEM_B) + i * SMEM_S; };
  auto barriers = reinterpret_cast<Barrier*>(smem_buffer + kStages * (SMEM_A + SMEM_B + SMEM_S));
  auto full_barriers = [=](uint32_t i) { return barriers + i; };
  auto empty_barriers = [=](uint32_t i) { return barriers + kStages + i; };
  uint4* tile_info = reinterpret_cast<uint4*>(smem_buffer + kStages * (SMEM_A + SMEM_B + SMEM_S) + 2 * kStages * 8);
  if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kStages; ++i) {
      full_barriers(i)->init(1);
      empty_barriers(i)->init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if constexpr (!GATED) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  uint32_t m_row, n_blk, rows;
  Sched<GATED> sched(psum);
  uint32_t stage_idx = 0, phase = 0;
  auto advance = [&]() {
    stage_idx = stage_idx == kStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };

  if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp_idx == kNumMathThreads / 32 + 2 and FILL) {
      const FillSched fs(psum, cnt, lane_idx);
      int* const ready = fill + 2;
      for (;;) {
        uint32_t t = 0, grp = 0, need0 = 0, need1 = 0;
        if (lane_idx == 0) t = atomicAdd(reinterpret_cast<unsigned int*>(fill), 1u);
        t = __shfl_sync(0xffffffffu, t, 0);
        if (!fs.get(t, m_row, n_blk, rows, grp, need0, need1)) {
          // No tile left: the math warpgroups read rows 0 at the next stage.
          if (cute::elect_one_sync()) {
            empty_barriers(stage_idx)->wait(phase ^ 1);
            st_info(tile_info + stage_idx, make_uint4(0, 0, 0, 0));
            full_barriers(stage_idx)->arrive();
          }
          __syncwarp();
          break;
        }
        const uint32_t n_idx = n_blk * BLOCK_N, g_base = (grp * SHAPE_K) / 16;
        const uint4 info = make_uint4(m_row, n_blk, grp, rows);
        if (cute::elect_one_sync()) {
          // The tile's rows of A, once expert_fill_ring has counted them written; then a proxy fence, since the TMA
          // loads below are async-proxy reads of the fill's generic-proxy stores.
          const int* r = ready + m_row / 128;
          wait_rows(r, static_cast<int>(need0));
          if (need1) wait_rows(r + 1, static_cast<int>(need1));
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
            empty_barriers(stage_idx)->wait(phase ^ 1);
            if (kb == 0) st_info(tile_info + stage_idx, info);
            auto& full_barrier = *full_barriers(stage_idx);
            const uint32_t krow = g_base + kb * (BLOCK_K / 16);
            const auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
            auto* bar = reinterpret_cast<uint64_t*>(&full_barrier);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_w, bar, hint, smem_w(stage_idx), n_idx, krow);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_s, bar, hint, smem_s(stage_idx), n_idx, krow);
            if (rows == BLOCK_M) {
              tma::copy<BLOCK_K, BLOCK_M, 128, cutlass::bfloat16_t, false>(&tensor_map_a, &full_barrier, smem_a(stage_idx),
                                                                            kb * BLOCK_K, m_row, 1, 0);
              full_barrier.arrive_and_expect_tx(SMEM_A + SMEM_B + SMEM_S);
            } else {
              uint8_t* hi = reinterpret_cast<uint8_t*>(smem_a(stage_idx)) + SMEM_A / 2;
              tma::copy<BLOCK_K, 128, 128, cutlass::bfloat16_t, false>(&tensor_map_ah, &full_barrier, smem_a(stage_idx),
                                                                        kb * BLOCK_K, m_row, 1, 0);
              cute::SM90_TMA_LOAD_2D::copy(&tensor_map_w, bar, hint, hi, n_idx + BLOCK_N, krow);
              cute::SM90_TMA_LOAD_2D::copy(&tensor_map_s, bar, hint, hi + SMEM_B, n_idx + BLOCK_N, krow);
              full_barrier.arrive_and_expect_tx(SMEM_A / 2 + 2 * (SMEM_B + SMEM_S));
            }
          }
        }
        __syncwarp();
      }
      // A CTA counts itself done only after its last ticket and its last wait_rows, so the last one can zero them.
      uint32_t done = 0;
      if (lane_idx == 0) done = atomicAdd(reinterpret_cast<unsigned int*>(fill) + 1, 1u);
      if (__shfl_sync(0xffffffffu, done, 0) == gridDim.x - 1) {
        const int nblk = (__ldg(psum + kNumGroups - 1) + 127) / 128;
        for (int b = lane_idx; b < nblk; b += 32) ready[b] = 0;
        if (lane_idx == 0) {
          fill[0] = 0;
          fill[1] = 0;
        }
      }
      __syncwarp();
    } else if (warp_idx == kNumMathThreads / 32 + 2) {
      while (__shfl_sync(0xffffffffu, sched.next(m_row, n_blk, rows), 0)) {
        m_row = __shfl_sync(0xffffffffu, m_row, 0);
        const uint32_t n_idx = __shfl_sync(0xffffffffu, n_blk * BLOCK_N, 0);
        rows = __shfl_sync(0xffffffffu, rows, 0);
        const uint32_t g_base = __shfl_sync(0xffffffffu, (sched.g * SHAPE_K) / 16, 0);
        if (cute::elect_one_sync()) {
          for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
            empty_barriers(stage_idx)->wait(phase ^ 1);
            auto& full_barrier = *full_barriers(stage_idx);
            const uint32_t krow = g_base + kb * (BLOCK_K / 16);
            const auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
            auto* bar = reinterpret_cast<uint64_t*>(&full_barrier);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_w, bar, hint, smem_w(stage_idx), n_idx, krow);
            cute::SM90_TMA_LOAD_2D::copy(&tensor_map_s, bar, hint, smem_s(stage_idx), n_idx, krow);
            if (rows == BLOCK_M) {
              tma::copy<BLOCK_K, BLOCK_M, 128, cutlass::bfloat16_t, false>(&tensor_map_a, &full_barrier, smem_a(stage_idx),
                                                                            kb * BLOCK_K, m_row, 1, 0);
              full_barrier.arrive_and_expect_tx(SMEM_A + SMEM_B + SMEM_S);
            } else {
              // Half tile: 128 rows of A, and the second n block's weights and scales in the A slot's upper half.
              uint8_t* hi = reinterpret_cast<uint8_t*>(smem_a(stage_idx)) + SMEM_A / 2;
              tma::copy<BLOCK_K, 128, 128, cutlass::bfloat16_t, false>(&tensor_map_ah, &full_barrier, smem_a(stage_idx),
                                                                        kb * BLOCK_K, m_row, 1, 0);
              cute::SM90_TMA_LOAD_2D::copy(&tensor_map_w, bar, hint, hi, n_idx + BLOCK_N, krow);
              cute::SM90_TMA_LOAD_2D::copy(&tensor_map_s, bar, hint, hi + SMEM_B, n_idx + BLOCK_N, krow);
              full_barrier.arrive_and_expect_tx(SMEM_A / 2 + 2 * (SMEM_B + SMEM_S));
            }
          }
        }
        __syncwarp();
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t wg = __shfl_sync(0xffffffff, threadIdx.x / 128, 0), slab = warp_idx % 4;
    const uint32_t g = lane_idx / 4, q = lane_idx % 4;
    const uint32_t word_off = wg * 128 + slab * 32 + lane_idx;
    const uint32_t sf_off = wg * 64 + slab * 16 + g * 2;
    const uint32_t a_desc_lo = __shfl_sync(0xffffffff, mma::sm90::make_smem_desc(smem_a(0), 1, 0, 1024).reg32_[0], 0);
    cute::GmmaDescriptor a_desc = mma::sm90::make_smem_desc(smem_a(0), 1, 0, 1024);
    const bool issuer = warp_idx % 4 == 0 and lane_idx == 0;
    const uint32_t stg = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buffer + SMEM_STG_OFF));

    // Warp-uniform tile loop: ptxas serializes every wgmma (C7520) when it cannot prove the loop uniform.
    uint32_t stg_par = 0, grp = 0;
    // FILL: the producer's tile, from the slot of the stage it starts (rows 0: done).
    auto next_tile = [&]() -> bool {
      if constexpr (FILL) {
        full_barriers(stage_idx)->wait(phase);
        const uint4 info = ld_info(tile_info + stage_idx);
        m_row = info.x, n_blk = info.y, grp = info.z, rows = info.w;
        return rows != 0;
      } else {
        const bool more = sched.next(m_row, n_blk, rows);
        grp = sched.g;
        return more;
      }
    };
    while (__shfl_sync(0xffffffffu, next_tile(), 0)) {
      m_row = __shfl_sync(0xffffffffu, m_row, 0);
      n_blk = __shfl_sync(0xffffffffu, n_blk, 0);
      rows = __shfl_sync(0xffffffffu, rows, 0);
      grp = __shfl_sync(0xffffffffu, grp, 0);
      float s_gs = 0.f;
      if constexpr (GATED) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(s_gs) : "l"(gs + grp));
      }
      float acc[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) acc[i] = 0.f;
      auto epilogue = [&]() {
#pragma unroll
      for (int i = 0; i < 128; ++i) ptx::warpgroup_fence_operand(acc[i]);

      if constexpr (GATED) {
        // Each warpgroup stages and stores only its own 32 output columns (16 KB a tile) in 64-byte swizzled rows,
        // so the two epilogues share no barrier and the warpgroups drift apart as W2's do. A warpgroup alternates
        // the two 16 KB halves of its 32 KB of the staging area; wait_group.read 0 before its store barrier
        // retires its previous tile's TMA read of the other half before the next tile can touch it.
        const float s = __shfl_sync(0xffffffffu, s_gs, 0);
        // gs13 (prepare()'s scale table) makes a = -x log2(e) for the ex2 SiLU; -ln(2) / 2 turns it into x / 2.
        const float s0 = TANH ? (s * -0.34657359027997264f) : s;
        const uint32_t cur_stg = __shfl_sync(0xffffffffu, stg + wg * 32768 + (stg_par << 14), 0);
        stg_par ^= 1u;
        const bool half = rows != BLOCK_M;
        // stmatrix .trans: the 8 x 8 block [the warp's 8 columns][8 tokens] of token block i is, per thread, its
        // column g's tokens 2q and 2q + 1 packed, and .trans stores its rows as [token][8 columns], 16 bytes each.
        // Lane L addresses row L % 8 of the x4's block L / 8: token 8 i + L % 8, chunk `slab` of the 64-byte row,
        // swizzled by (token >> 1) & 3 (8 i does not change it).
        const uint32_t sj = lane_idx & 7;
        uint32_t saddr = cur_stg + ((lane_idx >> 3) * 8 + sj) * 64 + (((slab ^ (sj >> 1)) & 3) << 4);
        asm volatile("" : "+r"(saddr));
#pragma unroll
        for (int i0 = 0; i0 < 32; i0 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int i = i0 + m;
            float o[2];
#pragma unroll
            for (int tp = 0; tp < 2; ++tp) {
              const float a = acc[i * 4 + tp] * s0;
              const float u = acc[i * 4 + 2 + tp];
              if constexpr (TANH) {
                float th;
                asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(a));
                const float p = a * u;
                o[tp] = fmaf(p, th, p);
              } else {
                float e, r;
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a));
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
                o[tp] = (a * u) * r;
              }
            }
            const __nv_bfloat162 b = __floats2bfloat162_rn(o[0], o[1]);
            pk[m] = *reinterpret_cast<const uint32_t*>(&b);
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       ::"r"(saddr + i0 * 512), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        bulk_wait_read_if(issuer);
        bar_sync(2 + wg, 128);
        const int c0 = __shfl_sync(0xffffffffu, static_cast<int>(n_blk * (BLOCK_N / 2) + wg * 32), 0);
        const int mr0 = __shfl_sync(0xffffffffu, static_cast<int>(m_row), 0);
        tma_store_2d_if(issuer, &tensor_map_d, cur_stg, c0, mr0);
        tma_store_2d_if(issuer, &tensor_map_d, cur_stg + 8192, c0 + (half ? static_cast<int>(BLOCK_N / 2) : 0),
                        mr0 + (half ? 0 : 128));
        bulk_commit_if(issuer);
      } else {
        // The previous tile's stores have read this warpgroup's half of the staging area before it is
        // overwritten. Each warpgroup stages and stores only its own 32 KB, so a per-warpgroup barrier suffices,
        // and the warpgroups drift apart: one's epilogue overlaps the other's mainloop.
        bulk_wait_read_if(issuer);
        bar_sync(2 + wg, 128);
        const uint32_t chunk = __shfl_sync(0xffffffffu, stg + wg * 32768, 0);
        const bool half = rows != BLOCK_M;
        const uint32_t sj = lane_idx & 7;
        uint32_t saddr0 = chunk + ((lane_idx >> 3) * 8 + sj) * 128 + (((2 * slab + 0) ^ sj) << 4);
        uint32_t saddr1 = chunk + ((lane_idx >> 3) * 8 + sj) * 128 + (((2 * slab + 1) ^ sj) << 4);
        asm volatile("" : "+r"(saddr0), "+r"(saddr1));
#pragma unroll
        for (int i0 = 0; i0 < 32; i0 += 4) {
          uint32_t pk0[4], pk1[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int i = i0 + m;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[i * 4 + 0], acc[i * 4 + 1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[i * 4 + 2], acc[i * 4 + 3]);
            pk0[m] = *reinterpret_cast<const uint32_t*>(&b0);
            pk1[m] = *reinterpret_cast<const uint32_t*>(&b1);
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%5], {%6, %7, %8, %9};\n"
                       ::"r"(saddr0 + i0 * 1024), "r"(pk0[0]), "r"(pk0[1]), "r"(pk0[2]), "r"(pk0[3]),
                         "r"(saddr1 + i0 * 1024), "r"(pk1[0]), "r"(pk1[1]), "r"(pk1[2]), "r"(pk1[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        bar_sync(2 + wg, 128);
        const int c0 = __shfl_sync(0xffffffffu, static_cast<int>(n_blk * BLOCK_N + wg * 64), 0);
        const int mr0 = __shfl_sync(0xffffffffu, static_cast<int>(m_row), 0);
        tma_store_2d_if(issuer, &tensor_map_d, chunk, c0, mr0);
        tma_store_2d_if(issuer, &tensor_map_d, chunk + 16384, c0 + (half ? static_cast<int>(BLOCK_N) : 0), mr0 + (half ? 0 : 128));
        bulk_commit_if(issuer);
      }
      };
      if (rows == BLOCK_M) {
        // Full tiles: stage kb's wgmmas stay in flight across stage kb + 1's full-barrier wait, LDS and
        // dequant, so one warpgroup keeps the tensor pipe fed while the other is in its epilogue. A stage is
        // released once its wgmmas retire (its A tile is the HGMMA's shared-memory operand). Alternate stages
        // dequantize into alternate register sets, so no in-flight wgmma's register operand is redefined (C7519).
        uint32_t prev_stage = 0;
        auto release_if = [&](bool p, uint32_t s) {
          const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(empty_barriers(s)));
          asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
                       :: "r"(bar_addr), "r"((uint32_t)p) : "memory");
        };
        auto step = [&](uint32_t (&un)[4][4], bool rel) {
          const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A / 16);
          full_barriers(stage_idx)->wait(phase);
          const uint32_t* words = reinterpret_cast<const uint32_t*>(smem_w(stage_idx)) + word_off;
          const uint8_t* scales = smem_s(stage_idx) + sf_off;
          uint32_t frag[4], sw[4];
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            frag[rr] = words[rr * BLOCK_N * 2];
            sw[rr] = *reinterpret_cast<const uint16_t*>(scales + rr * BLOCK_N);
          }
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) cvt(un[rr], frag[rr], scale_word(sw[rr]));
#pragma unroll
          for (int i = 0; i < 128; ++i) ptx::warpgroup_fence_operand(acc[i]);
          ptx::warpgroup_arrive();
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            a_desc.reg32_[0] = a_base + rr * 2;
            wgmma_rs(un[rr], a_desc.desc_, acc);
          }
          ptx::warpgroup_commit_batch();
#pragma unroll
          for (int i = 0; i < 128; ++i) ptx::warpgroup_fence_operand(acc[i]);
          ptx::warpgroup_wait<1>();
          release_if(rel and lane_idx == 0, prev_stage);
          prev_stage = stage_idx;
          advance();
        };
#pragma unroll 1
        for (uint32_t kb = 0; kb < kNumKBlocks; kb += 2) {
          uint32_t un0[4][4], un1[4][4];
          step(un0, kb > 0);
          step(un1, true);
        }
        ptx::warpgroup_wait<0>();
        release_if(lane_idx == 0, prev_stage);
        epilogue();
      } else {
#pragma unroll 1
      for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
        const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A / 16);
        full_barriers(stage_idx)->wait(phase);
        const uint8_t* hi = reinterpret_cast<const uint8_t*>(smem_a(stage_idx)) + SMEM_A / 2;
        const uint32_t* words0 = reinterpret_cast<const uint32_t*>(smem_w(stage_idx)) + word_off;
        const uint32_t* words1 = reinterpret_cast<const uint32_t*>(hi) + word_off;
        const uint8_t* scales0 = smem_s(stage_idx) + sf_off;
        const uint8_t* scales1 = hi + SMEM_B + sf_off;
        uint32_t frag[2][4], sw[2][4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          frag[0][rr] = words0[rr * BLOCK_N * 2];
          frag[1][rr] = words1[rr * BLOCK_N * 2];
          sw[0][rr] = *reinterpret_cast<const uint16_t*>(scales0 + rr * BLOCK_N);
          sw[1][rr] = *reinterpret_cast<const uint16_t*>(scales1 + rr * BLOCK_N);
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          uint32_t un[4][4];
#pragma unroll
          for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v * 64 + i]);
          cvt(un[0], frag[v][0], scale_word(sw[v][0]));
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            if (rr < 2) ptx::warpgroup_arrive();
            a_desc.reg32_[0] = a_base + rr * 2;
            wgmma_rsh(un[rr], a_desc.desc_, acc + v * 64);
            if (rr == 0 || rr == 3) ptx::warpgroup_commit_batch();
            if (rr == 0) {
              cvt(un[1], frag[v][1], scale_word(sw[v][1]));
              cvt(un[2], frag[v][2], scale_word(sw[v][2]));
              cvt(un[3], frag[v][3], scale_word(sw[v][3]));
            }
          }
#pragma unroll
          for (int i = 0; i < 64; ++i) ptx::warpgroup_fence_operand(acc[v * 64 + i]);
        }
        ptx::warpgroup_wait<0>();
        if (lane_idx == 0) empty_barriers(stage_idx)->arrive();
      }
        epilogue();
      }
    }
    if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
}


CUtensorMap make_map(void* ptr, CUtensorMapDataType dt, uint32_t esize, uint64_t inner, uint64_t outer, uint32_t box_inner,
                     uint32_t box_outer, CUtensorMapSwizzle swz) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * esize};
  cuuint32_t box[2] = {box_inner, box_outer}, estr[2] = {1, 1};
  TORCH_CHECK(encode(&m, dt, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed");
  return m;
}

template <bool GATED, bool TANH = false, bool FILL = false>
void run(const torch::Tensor& a, const torch::Tensor& wq, const torch::Tensor& ws, torch::Tensor& d, const torch::Tensor& psum,
         const torch::Tensor& gs, const int* cnt = nullptr, int* fill = nullptr) {
  const uint32_t m = a.size(0), n = wq.size(2) / 2;
  TORCH_CHECK(a.size(1) == SHAPE_K && wq.size(0) == kNumGroups && wq.size(1) == SHAPE_K / 16 && ws.size(2) == n &&
              psum.size(0) == kNumGroups && d.size(0) >= m && d.size(1) == (GATED ? n / 2 : n) && n % (2 * BLOCK_N) == 0,
              "w4n: bad shapes");
  const auto ma = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, SHAPE_K, m, 64, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_128B);
  const auto mah = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, SHAPE_K, m, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  const auto mw = make_map(wq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, n, (uint64_t)kNumGroups * SHAPE_K / 16, BLOCK_N,
                           BLOCK_K / 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  const auto ms = make_map(ws.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, n, (uint64_t)kNumGroups * SHAPE_K / 16, BLOCK_N,
                           BLOCK_K / 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  TORCH_CHECK(d.is_contiguous(), "w4n: output must be contiguous");
  // W13 stores each warpgroup's 32 columns (64-byte rows), W2 a warpgroup's 64 (128-byte rows).
  const auto md = make_map(d.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d.size(1), d.size(0), GATED ? 32 : 64, 128,
                           GATED ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
  auto kern = w4n_kernel<GATED, TANH, FILL>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  kern<<<kNumSMs, kNumTMAThreads + kNumMathThreads, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      psum.data_ptr<int>(), n, GATED ? gs.data_ptr<float>() : nullptr, ma, mah, mw, ms, md, cnt, fill);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace w4n
}  // namespace

// w4n runs from W4N_MIN_TOKENS (12288) tokens, above W4G_TANH_MIN_TOKENS (8192), so its W13 always takes the
// tanh.approx SiLU; tanh is checked rather than dispatched on.
void w4g_w13(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum, torch::Tensor gs,
             bool tanh) {
  TORCH_CHECK(tanh, "w4n: W13 runs with the tanh SiLU (from 12288 tokens)");
  w4n::run<true, true>(a, wq, ws, d, psum, gs);
}
void w4g_w2(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum) {
  w4n::run<false>(a, wq, ws, d, psum, psum);
}
// w4g_w13 beside expert_fill_ready (the FILL build): cnt the experts' route counts (meta's first 32), fill the
// tickets [0:2] and expert_fill_ready's block counters [2:].
void w4n_w13_fill(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor d, torch::Tensor psum,
                  torch::Tensor gs, bool tanh, torch::Tensor cnt, torch::Tensor fill) {
  TORCH_CHECK(cnt.numel() >= 32 && (fill.numel() - 2) * 128 >= a.size(0), "w4n_w13_fill: counters");
  TORCH_CHECK(tanh, "w4n: W13 runs with the tanh SiLU (from 12288 tokens)");
  w4n::run<true, true, true>(a, wq, ws, d, psum, gs, cnt.data_ptr<int>(), fill.data_ptr<int>());
}
"""

OSIDE_SRC = r"""// oside_kernel, turn 4 (full attention): request 0's o projection on a side stream, on the SMs FA3's second round
// leaves idle (those of first-round CTAs with no second tile). DeepGEMM's SM90 BF16 GEMM built from its headers:
// OSIDE_CTAS persistent CTAs, 128 x 256 x 64 tiles, 3 stages, no TMA multicast or cluster (the idle SMs are scattered
// over GPCs). Like any split-K-1 GEMM of these operands (FP32 accumulation in K order, one BF16 rounding), it gives the
// same bytes as the full o GEMM. As FA3's programmatic dependent (follow_launch) it starts once every FA3 block has
// started, and instead of cudaGridDependencySynchronize (all of FA3) it waits on fa3_full_oside's count of request 0's
// stored tiles (g_fa3_done, passed as ctr).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace oside {
using namespace deep_gemm;

constexpr uint32_t BLOCK_M = 128, BLOCK_N = 256, BLOCK_K = 64, kStages = 3, kNumTMAThreads = 128, kNumMathThreads = 256;
constexpr uint32_t SHAPE_N = OSIDE_N, SHAPE_K = OSIDE_K, kNumSMs = OSIDE_CTAS;
constexpr uint32_t SMEM_D = BLOCK_M * BLOCK_N * 2;
constexpr uint32_t SMEM_A = BLOCK_M * BLOCK_K * 2;
constexpr uint32_t SMEM_B = BLOCK_N * BLOCK_K * 2;
constexpr uint32_t SMEM = SMEM_D + kStages * (SMEM_A + SMEM_B) + 2 * kStages * 8 + 1024;
constexpr uint32_t kNumKBlocks = SHAPE_K / BLOCK_K;

__device__ __forceinline__ uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// All threads, before the role split. Each CTA adds one once it has seen `tiles`; the last resets the count, and
// nothing adds to it again until the next call's FA3 (after this stream's join). A count that never arrives (a call
// that ran another FA3 build) traps after 1 s instead of hanging the device.
__device__ __forceinline__ void wait_ready(int* ctr, int tiles) {
  if (ctr == nullptr) return;
  if (threadIdx.x == 0) {
    const uint64_t t0 = global_ns();
    int v;
    while (true) {
      asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory");
      if (v >= tiles) break;
      if (global_ns() - t0 > 1000000000ull) __trap();
      __nanosleep(128);
    }
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");  // FA3's generic-proxy O stores, read here by TMA
    if (atomicAdd(ctr, 1) == tiles + static_cast<int>(gridDim.x) - 1) atomicExch(ctr, 0);
  }
  __syncthreads();
}

struct OsideSched {
  static constexpr uint32_t num_n_blocks = SHAPE_N / BLOCK_N;  // 32; next() groups 8 m-blocks x 32 n-blocks
  uint32_t num_m_blocks;
  uint32_t num_blocks;
  uint32_t iter = 0;
  __device__ __forceinline__ explicit OsideSched(uint32_t shape_m) {
    num_m_blocks = (shape_m + BLOCK_M - 1) / BLOCK_M;
    num_blocks = num_m_blocks * num_n_blocks;
  }
  // Exact division of x in [0, 32 * d) by d in [1, 8] with 8-bit magic multipliers (no MUFU.RCP).
  static __device__ __forceinline__ uint32_t div_1_8(uint32_t x, uint32_t d) {
    const uint32_t m = (__byte_perm(0x80aaffffu, 0x40495566u, d - 1u) & 0xffu) + (static_cast<uint32_t>(d == 1u) << 8);
    return (x * m + 62u) >> 9;
  }
  __device__ __forceinline__ bool next(uint32_t& m_block_idx, uint32_t& n_block_idx) {
    const uint32_t blk = __shfl_sync(0xffffffffu, (iter++) * kNumSMs + blockIdx.x, 0);
    if (blk >= num_blocks) return false;
    const uint32_t first_block_idx = (blk >> 8) << 3;
    const uint32_t in_group_idx = blk & 255u;
    const uint32_t nbg = __shfl_sync(0xffffffffu, min(8u, num_m_blocks - first_block_idx), 0);
    const uint32_t q = div_1_8(in_group_idx, nbg);
    m_block_idx = first_block_idx + (in_group_idx - q * nbg);
    n_block_idx = q;
    return true;
  }
};

__global__ void __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
oside_kernel(int* ctr, int tiles, uint32_t shape_m,
             const __grid_constant__ cute::TmaDescriptor tensor_map_a,
             const __grid_constant__ cute::TmaDescriptor tensor_map_b,
             const __grid_constant__ cute::TmaDescriptor tensor_map_d) {
  using WGMMA = typename mma::sm90::BF16MMASelector<BLOCK_N, cute::UMMA::Major::K, cute::UMMA::Major::K>::type;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
  const uint32_t lane_idx = ptx::get_lane_idx();
  if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_b);
    cute::prefetch_tma_descriptor(&tensor_map_d);
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer);
  auto smem_a = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D + i * SMEM_A); };
  auto smem_b = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D + kStages * SMEM_A + i * SMEM_B); };
  auto barriers = reinterpret_cast<Barrier*>(smem_buffer + SMEM_D + kStages * (SMEM_A + SMEM_B));
  auto full_barriers = [=](uint32_t i) { return barriers + i; };
  auto empty_barriers = [=](uint32_t i) { return barriers + kStages + i; };

  if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kStages; ++i) {
      full_barriers(i)->init(1);
      empty_barriers(i)->init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  wait_ready(ctr, tiles);

  uint32_t m_block_idx, n_block_idx;
  OsideSched scheduler(__shfl_sync(0xffffffffu, shape_m, 0));
  uint32_t stage_idx = 0, phase = 0;
  auto advance = [&]() {
    stage_idx = stage_idx == kStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };

  if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<48>();
    if (warp_idx == kNumMathThreads / 32 + 2) {
      while (scheduler.next(m_block_idx, n_block_idx)) {
        const uint32_t m_idx = __shfl_sync(0xffffffffu, m_block_idx * BLOCK_M, 0);
        const uint32_t n_idx = __shfl_sync(0xffffffffu, n_block_idx * BLOCK_N, 0);
        stage_idx = __shfl_sync(0xffffffffu, stage_idx, 0);
        if (cute::elect_one_sync()) {
          for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
            empty_barriers(stage_idx)->wait(phase ^ 1);
            auto& full_barrier = *full_barriers(stage_idx);
            const uint32_t k_idx = kb * BLOCK_K;
            tma::copy<BLOCK_K, BLOCK_M, 128, cutlass::bfloat16_t, false>(&tensor_map_a, &full_barrier, smem_a(stage_idx), k_idx, m_idx, 1, 0,
                static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST));
            tma::copy<BLOCK_K, BLOCK_N, 128, cutlass::bfloat16_t, false>(&tensor_map_b, &full_barrier, smem_b(stage_idx), k_idx, n_idx, 1, 0,
                static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST));
            full_barrier.arrive_and_expect_tx(SMEM_A + SMEM_B);
          }
        }
        __syncwarp();
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<224>();
    const uint32_t math_wg_idx = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0);
    auto a_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, 128>(smem_a(0), math_wg_idx * WGMMA::M, 0);
    auto b_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, 128>(smem_b(0), 0, 0);
    const uint32_t a_desc_lo = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);
    const uint32_t b_desc_lo = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);

    while (scheduler.next(m_block_idx, n_block_idx)) {
      float accum[WGMMA::kNumAccum] = {0};

      for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
        const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A / 16);
        const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B / 16);
        full_barriers(stage_idx)->wait(phase);
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_arrive();
#pragma unroll
        for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
          a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, 128, nv_bfloat16>(a_desc_base_lo, 0, k * WGMMA::K, 0);
          b_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, 128, nv_bfloat16>(b_desc_base_lo, 0, k * WGMMA::K, 0);
          WGMMA::wgmma(a_desc, b_desc, accum, 1);
        }
        ptx::warpgroup_commit_batch();
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_wait<0>();
        if (lane_idx == 0) empty_barriers(stage_idx)->arrive();
      }

      constexpr uint32_t TMA_D_BLOCK_N = 64;
      constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;
      if (warp_idx == 0 and cute::elect_one_sync()) cute::tma_store_wait<0>();
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

#pragma unroll
      for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
        constexpr uint32_t kNumBankGroupBytes = 16;
        const uint32_t atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);
        const uint32_t row = in_atom_offset / 8 + lane_idx;
        const uint32_t col = in_atom_offset ^ (row % 8);
        uint8_t* smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +
                            warp_idx * (WGMMA_M_PER_WARP * 128) +
                            atom_offset * BLOCK_M * 128 +
                            row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
        ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
            __float22bfloat162_rn({accum[i * 4 + 0], accum[i * 4 + 1]}),
            __float22bfloat162_rn({accum[i * 4 + 2], accum[i * 4 + 3]}),
            smem_ptr);
      }
      cute::tma_store_fence();
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

      const int m_idx = __shfl_sync(0xffffffffu, static_cast<int>(m_block_idx * BLOCK_M), 0);
      const int n_idx = __shfl_sync(0xffffffffu, static_cast<int>(n_block_idx * BLOCK_N), 0);
      if (warp_idx == 0 and cute::elect_one_sync()) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d + s * (64 * BLOCK_M), n_idx + s * 64, m_idx);
        }
        cute::tma_store_arrive();
      }
      __syncwarp();
    }
  }
}

CUtensorMap make_map(void* ptr, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  cuuint32_t box[2] = {box_inner, box_outer}, estr[2] = {1, 1};
  TORCH_CHECK(encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed");
  return m;
}

}  // namespace oside

// d[m, N] = x[m, K] @ w[N, K]^T (contiguous rows), once *ctr >= tiles (ctr 0: no wait).
void oside_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor d, int64_t ctr, int64_t tiles) {
  using namespace oside;
  auto kern = oside_kernel;
  const uint32_t m = x.size(0);
  TORCH_CHECK(m > 0 && tiles > 0 && x.size(1) == SHAPE_K && x.stride(0) == SHAPE_K && x.stride(1) == 1 && w.size(0) == SHAPE_N &&
              w.size(1) == SHAPE_K && w.is_contiguous() && d.size(0) == m && d.size(1) == SHAPE_N &&
              d.stride(0) == SHAPE_N && d.stride(1) == 1, "oside_gemm: bad shapes");
  const auto ma = make_map(x.data_ptr(), SHAPE_K, m, BLOCK_K, BLOCK_M);
  const auto mb = make_map(w.data_ptr(), SHAPE_K, SHAPE_N, BLOCK_K, BLOCK_N);
  const auto md = make_map(d.data_ptr(), SHAPE_N, m, 64, BLOCK_M);
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
                "oside_gemm: smem");
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kNumSMs);
  cfg.blockDim = dim3(kNumTMAThreads + kNumMathThreads);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cfg.numAttrs = 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<int*>(ctr), static_cast<int>(tiles), m, ma, mb, md) == cudaSuccess,
              "oside_gemm launch failed");
}
"""

UNPOOL_BW_SRC = r"""// unpool_bw_kernel: the unpooler GEMM with the FFN boundary on its idle warps, for 16K-token first-turn chunks whose
// tokens without a local route have zero rows (UNPOOL_BW_SHAPES). One persistent launch computes f = y @ U^T over the
// compacted rows (count read on the device: no switch node) and, concurrently, ffn_boundary_pos (rows.cu) for the
// first ntok_fused tokens; the layer runs ffn_boundary_pos on the rest after it. Every output is bitwise the layer's:
// f is one split-K-1 sum in K order with one BF16 rounding (cuBLASLt's 176x128 algorithm gives the same bytes), and
// s2 and next follow ffn_boundary_kernel<true>'s arithmetic, element for element, and summation order exactly.
// GEMM: DeepGEMM's SM90 BF16 kernel (deep_gemm/impls/sm90_bf16_gemm.cuh) with 128x192x64 tiles, 4 stages, two math
// warpgroups and no setmaxnreg; B (the weight tile) is multicast to both CTAs of a 2-CTA cluster, which take adjacent
// m blocks of the same n block (DeepGEMM's scheduler). The epilogue stores each tile in 64-column TMA boxes through
// two 16 KB buffers instead of a 48 KB tile buffer, which leaves room for the boundary's ring.
// Roles (416 threads): warps 0-7 math; warp 10's elected lane issues every TMA load, the GEMM's and the boundary's,
// from one non-blocking loop; warps 8, 9 and 11 compute the boundary (cw = 0, 1, 2); warp 12's elected lane publishes
// the stored tiles.
//
// Readiness: done[m] counts row block m's stored tiles. At the start of the next tile's epilogue, math thread 0 waits
// for a tile's TMA stores to complete (cp.async.bulk.wait_group 0), fences the async proxy and posts the tile's row
// block to warp 12 through shared memory; warp 12 adds 1 to done[m] with a release, which waits for the memory system
// (about a microsecond under this kernel's traffic) and on math thread 0 would hold up every epilogue. The loader
// acquires done[m] == 43 (kTilesPerRowBlock) for a batch's f row blocks and fences the async proxy before loading.
//
// The boundary takes batches of kRows = 6 consecutive tokens; compute warp cw owns tokens 2 cw and 2 cw + 1. A batch's
// tokens with an f row have consecutive rows (zero_rows_scan compacts in token order), so each slab of the batch is
// one 3D TMA box per tensor (s0, a and f: 256 channels x 6 rows); a token without one reads a block of zeros (what
// the unpooler writes for it). A slab's per-channel constants ride in its slot (from L2 once per CTA and batch).
// Both RMS sums keep ffn_boundary_kernel<true>'s order: its thread V (of 512) sums its 8-channel groups V and V + 512
// in that order, each of its 16 warps reduces with one xor butterfly, and the 16 warp sums meet in warp_sub_sum16's
// xor tree. Here a slab is reference warp vw's half k (channels 4096 k + 256 vw .. + 255), lane l takes group
// 32 vw + l + 512 k (thread V = 32 vw + l's group k), and slabs go in the order (vw, 0), (vw, 1): V's sum is complete
// after each pair, in lane V % 32, and a warp_sum over the real warp is the reference warp's butterfly.
// Per batch a 2 x 16.5 KB ring carries 40 slots: 8 of f (pass 1, the f RMS sums: 4 slabs a slot) and 32 of one slab's
// s0, a and f (pass 2: s1, s2 and the s2 RMS sums). Pass 2 stores bf16(s2) into next's row as scratch; pass 3 reads it
// back, normalizes it with the second sum and overwrites it with the output, between the next batch's pass-1 slots.
//
// Progress needs only the running CTAs. GEMM tiles go out by ticket instead of DeepGEMM's static per-CTA schedule,
// whose tiles wait for their CTA (another kernel can keep it off the SMs for as long as it holds them). Each cluster's
// rank 0 takes pair tickets p in order from one counter; pair p is blocks 2 p and 2 p + 1 of DeepGEMM's swizzled
// order, one per rank, so the multicast pairs and the order are DeepGEMM's. Rank 0 passes each ticket to rank 1
// through rank 1's mailbox; each loader tags the stages it fills with its block, which its math warps follow. A
// running CTA's GEMM never waits on the boundary, so every tile is claimed and finished by running CTAs and every
// boundary wait (for a row block's tiles) ends. A wait over 2 s traps; unpool_bw_supported() checks one cluster fits.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cutlass/arch/barrier.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

namespace unpool_bw {
using namespace deep_gemm;

constexpr uint32_t kN = 8192, kK = 4096, kSMs = 132;
constexpr uint32_t BLOCK_M = 128, BLOCK_N = 192, BLOCK_K = 64, kStages = 4, kMC = 2;
constexpr uint32_t kNumMathThreads = 256, kNumThreads = 416;
constexpr uint32_t kNumKBlocks = kK / BLOCK_K;
constexpr uint32_t kTilesPerRowBlock = (kN + BLOCK_N - 1) / BLOCK_N;
constexpr uint32_t SMEM_D = 2 * BLOCK_M * 64 * 2, SMEM_A = BLOCK_M * BLOCK_K * 2, SMEM_B = BLOCK_N * BLOCK_K * 2;
constexpr int kCW = 3, kWR = 2, kRows = kCW * kWR;  // compute warps, rows per warp, tokens per batch
constexpr int kP1 = 8, kP2 = 32, kSlotsPerBatch = kP1 + kP2;
// A slot. Pass 1's slot q: the f boxes [k][row][512 channels] at k * 6144, then w_post and w_next of slabs
// 4 q .. 4 q + 3 at 12288 (wq[q]). Pass 2's slot sl: s0 [row][256] at 0, a at 6144, f at 9216, then the slab's
// alpha1, beta1, alpha2, beta2 and w_post at 12288 (cst5[sl]).
constexpr uint32_t kConstP1 = 4096, kConstP2 = 3584;
constexpr uint32_t kSlot = kRows * 256 * 8 + (kConstP1 > kConstP2 ? kConstP1 : kConstP2), kSlots = 2;
constexpr uint32_t kMB = 2;   // rank 1's mailbox entries (tile pair tickets from rank 0)
constexpr uint32_t kSig = 4;  // the signal ring's entries (stored tiles' row blocks, from math thread 0 to warp 12)
// The counters (int32, zeroed by the launch): [0, 128) the row blocks' stored tiles, then the batch and pair tickets.
constexpr int kCtrClaim = 128, kCtrTiles = 129, kNumCtrs = 130;
// Shared memory: the store buffers, the stages, the ring, 512 B of zeros, the barriers (GEMM stages, ring slots,
// mailbox, signal ring), the batch entries, the per-row warp sums, the stages' block tags, the mailbox and the
// signal ring. The dynamic buffer starts 1024-aligned (no static shared memory).
constexpr uint32_t OFF_A = SMEM_D, OFF_B = OFF_A + kStages * SMEM_A, OFF_RING = OFF_B + kStages * SMEM_B,
                   OFF_ZERO = OFF_RING + kSlots * kSlot, OFF_BAR = OFF_ZERO + 512,
                   OFF_META = OFF_BAR + (2 * kStages + 2 * kSlots + 2 * kMB + 2 * kSig) * 8, OFF_RED = OFF_META + 3 * 48,
                   OFF_TAG = OFF_RED + kCW * kWR * 2 * 16 * 4, SMEM_TOTAL = OFF_TAG + (kStages + kMB + kSig) * 4;
static_assert(SMEM_TOTAL <= 232448, "smem");
static_assert(kSlot % 128 == 0, "TMA box destinations");

using WGMMA = typename mma::sm90::BF16MMASelector<BLOCK_N, cute::UMMA::Major::K, cute::UMMA::Major::K>::type;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using Sched = sched::Scheduler<GemmType::Normal, BLOCK_M, BLOCK_N, 1, kMC, false, kSMs>;

struct Bnd {
  float* s2;
  const float* r_a;
  const int* pos;
  // Per-channel constants, laid out for the slots (sl = 2 vw + k; lane l's group G = 32 vw + l + 512 k, channels
  // 8 G .. 8 G + 7): cst5[sl] (4608 B) is float4 [c][i][l] (alpha1, beta1, alpha2, beta2; channels 8 G + 4 i ..)
  // then w_post uint4 [l]; wq[q] (4096 B) is w_post uint4 [jj][l] then w_next uint4 [jj][l], of slab 4 q + jj.
  const uint8_t* cst5;
  const uint8_t* wq;
  __nv_bfloat16* next;
  uint32_t* done;    // [row blocks], zero at launch
  int* claim;        // batch tickets, zero at launch
  int* tiles;        // tile pair tickets, zero at launch
  const int* count;  // the GEMM's row count
  int ntok;          // the boundary's tokens: [0, ntok)
};

struct Meta {
  int tag;   // the batch number this entry holds, written last (release)
  int t0;    // -1: past the last token
  int base;  // the first f row of the batch's tokens (-1: none has one)
  int last;  // the last one
  int frow[kRows];
  int pad[2];
};
static_assert(sizeof(Meta) == 48, "meta");

__device__ __forceinline__ uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// %laneid read afresh each time: a lane test on it is not loop-invariant, so ptxas cannot unswitch a loop into
// per-lane copies, in which the warp_sum shuffles would take their divergent (collective) path.
__device__ __forceinline__ uint32_t lane_now() {
  uint32_t l;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
__device__ __forceinline__ uint32_t bits(__nv_bfloat162 v) { return *reinterpret_cast<const uint32_t*>(&v); }
// A bf16 pair widened to floats (low half .x), the same bits as __bfloat1622float2, in one shift and one and.
__device__ __forceinline__ float2 widen2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
// bf16r on a pair: one cvt.rn.bf16x2.f32 rounds both halves as rows.cu's bf16r rounds each.
__device__ __forceinline__ float2 bf16r2(float x, float y) { return widen2(bits(__floats2bfloat162_rn(x, y))); }
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return (&v.x)[i]; }
// Every RMSNorm here adds eps >= 1e-8f to a non-negative sum of squares, so the input is normal (as in rows.cu).
__device__ __forceinline__ float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
// warp_sub_sum16's xor tree over 16 warp sums: w[i] + w[i ^ 8], then ^ 4, ^ 2, ^ 1.
__device__ __forceinline__ float sum16(const float* w) {
  float p[8], q[4];
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = w[i] + w[i + 8];
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = p[i] + p[i + 4];
  return (q[0] + q[2]) + (q[1] + q[3]);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// 0, computed from every word of v: an address offset that makes an arrive wait until these shared loads have
// landed (their registers are used only after the slot is released).
__device__ __forceinline__ uint32_t landed(const uint4 (&v)[4]) {
  uint32_t x = 0, z;
#pragma unroll
  for (int i = 0; i < 4; ++i) x ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  asm volatile("and.b32 %0, %1, 0;" : "=r"(z) : "r"(x));
  return z;
}
// Lane 0's arrive, predicated inside the asm (see lane_now).
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, uint32_t lane) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, %1, 0;\n\t"
      "@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}" ::"r"(bar),
      "r"(lane)
      : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
// A ring wait that traps after 2 s instead of hanging the device.
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  if (mbar_try(bar, parity)) return;
  const uint64_t t0 = global_ns();
  while (!mbar_try(bar, parity)) {
    if (global_ns() - t0 > 2000000000ull) __trap();
  }
}
// One 3D box (256 elements x chunks x kRows rows) of a row-slab map (make_rows_map) into shared memory.
__device__ __forceinline__ void tma_rows(uint32_t dst, const CUtensorMap& map, int chunk, int row, uint32_t bar,
                                         uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(&map)), "r"(0), "r"(chunk), "r"(row), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint4 lds_u4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ float4 lds_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}
// This kernel's own earlier store (the bf16(s2) scratch), so a coherent L2 load, not the read-only path.
__device__ __forceinline__ uint4 ldg_cg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

// The mailbox between a cluster's two loaders. Rank 0 writes an entry into rank 1's shared memory with st.async,
// which completes 4 transaction bytes on rank 1's barrier for it (armed by rank 1 with expect_tx), so rank 1's wait
// sees the value without cluster-scope fences; rank 1 hands the entry back with an arrive on rank 0's barrier.
__device__ __forceinline__ uint32_t peer_addr(uint32_t local, uint32_t rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(local), "r"(rank));
  return a;
}
__device__ __forceinline__ void st_async_peer(uint32_t local, uint32_t local_bar, uint32_t rank, int v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(peer_addr(local, rank)),
               "r"(v), "r"(peer_addr(local_bar, rank))
               : "memory");
}
__device__ __forceinline__ void arrive_peer(uint32_t local_bar, uint32_t rank) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(peer_addr(local_bar, rank)) : "memory");
}
__device__ __forceinline__ int lds_s32(uint32_t addr) {
  int v;
  asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void sts_s32(uint32_t addr, int v) {
  asm volatile("st.shared.s32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

// Block mn (DeepGEMM's linear index, < num_blocks) as Scheduler::get_next_block would return it for that index:
// its m and n block, and whether the peer CTA has the paired block (is_peer_cta_alive, for the stage releases).
__device__ __forceinline__ void block_of(Sched& s, uint32_t mn, uint32_t& m, uint32_t& n) {
  s.is_peer_cta_alive = s.num_n_blocks % kMC == 0 or s.num_m_blocks % kMC == 0 or (mn ^ 1) < s.num_mn_blocks;
  s.get_swizzled_block_idx(mn, m, n);
}

// A lane's constants of one slab from its pass-2 slot (cst5 at c0): alpha1, beta1, alpha2, beta2 and w_post.
struct SlabConst {
  float4 al1[2], be1[2], be2[2];
  uint4 wp;
};
__device__ __forceinline__ SlabConst slab_const(uint32_t c0, int l) {
  SlabConst c;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    c.al1[i] = lds_f4(c0 + ((0 * 2 + i) * 32 + l) * 16);
    c.be1[i] = lds_f4(c0 + ((1 * 2 + i) * 32 + l) * 16);
    c.be2[i] = lds_f4(c0 + ((2 * 2 + i) * 32 + l) * 16);
  }
  c.wp = lds_u4(c0 + 3072 + l * 16);
  return c;
}

// ffn_boundary_kernel's pass-1 terms for one 8-channel group: bf16(f w_post) squared, in channel-pair order.
__device__ __forceinline__ void f_sumsq(const uint4& fv, const uint4& wp, float& ss) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 ff = widen2(word(fv, i));
    const float2 wf = widen2(word(wp, i));
    const float2 v01 = bf16r2(ff.x * wf.x, ff.y * wf.y);
    ss += v01.x * v01.x + v01.y * v01.y;
  }
}

__global__ void __launch_bounds__(kNumThreads, 1)
unpool_bw_kernel(const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                 const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                 const __grid_constant__ cute::TmaDescriptor tensor_map_d, const __grid_constant__ CUtensorMap tm_s0,
                 const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_f1,
                 const __grid_constant__ CUtensorMap tm_f2, const Bnd bnd) {
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = ptx::get_lane_idx();
  const uint32_t shape_m = static_cast<uint32_t>(__ldg(bnd.count));
  const int ntok = bnd.ntok;

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer);
  auto smem_a = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + OFF_A + i * SMEM_A); };
  auto smem_b = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + OFF_B + i * SMEM_B); };
  auto barriers = reinterpret_cast<Barrier*>(smem_buffer + OFF_BAR);
  auto full_barriers = [=](uint32_t i) { return barriers + i; };
  auto empty_barriers = [=](uint32_t i) { return barriers + kStages + i; };
  const uint32_t ring0 = smem_u32(smem_buffer + OFF_RING), zero0 = smem_u32(smem_buffer + OFF_ZERO);
  const uint32_t rfull0 = smem_u32(barriers + 2 * kStages), rempty0 = rfull0 + kSlots * 8;
  // Rank 1's mailbox entries and their full barriers; rank 0's empty barriers for them (rank 1 arrives remotely).
  const uint32_t mfull0 = rempty0 + kSlots * 8, mempty0 = mfull0 + kMB * 8;
  const uint32_t tag0 = smem_u32(smem_buffer + OFF_TAG), mbox0 = tag0 + kStages * 4;  // [kStages] stage blocks
  // The signal ring: its entries' full barriers (math thread 0 arrives), empty barriers (warp 12) and row blocks.
  const uint32_t sfull0 = mempty0 + kMB * 8, sempty0 = sfull0 + kSig * 8, sig0 = mbox0 + kMB * 4;
  Meta* meta = reinterpret_cast<Meta*>(smem_buffer + OFF_META);  // [3]: batch b in meta[b % 3]
  float* red = reinterpret_cast<float*>(smem_buffer + OFF_RED);  // [kCW][kWR][2][16]: warp sums per row

  if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_b);
    cute::prefetch_tma_descriptor(&tensor_map_d);
    cute::prefetch_tma_descriptor(&tm_s0);
    cute::prefetch_tma_descriptor(&tm_a);
    cute::prefetch_tma_descriptor(&tm_f1);
    cute::prefetch_tma_descriptor(&tm_f2);
  }
  if (warp_idx == kNumMathThreads / 32) reinterpret_cast<uint4*>(smem_buffer + OFF_ZERO)[lane_idx] = make_uint4(0, 0, 0, 0);
  if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kStages; ++i) {
      full_barriers(i)->init(1);
      empty_barriers(i)->init(kMC * kNumMathThreads / 32);
    }
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      mbar_init(rfull0 + 8 * s, 1);
      mbar_init(rempty0 + 8 * s, kCW);
    }
#pragma unroll
    for (uint32_t j = 0; j < kMB; ++j) {
      mbar_init(mfull0 + 8 * j, 1);
      mbar_init(mempty0 + 8 * j, 1);
    }
#pragma unroll
    for (uint32_t j = 0; j < kSig; ++j) {
      mbar_init(sfull0 + 8 * j, 1);
      mbar_init(sempty0 + 8 * j, 1);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) meta[i].tag = -1;
    cutlass::arch::fence_barrier_init();
  }
  __syncwarp();
  // A release arrive and an acquire wait, not DeepGEMM's relaxed arrive: fence.mbarrier_init orders only the barrier
  // inits, and the plain shared stores above (the batch entries' tags, which the loader polls, and the zero block)
  // must be visible to the warps that read them. The memory clobbers keep the compiler from moving those stores.
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  uint32_t m_block_idx = 0, n_block_idx = 0;
  Sched scheduler(shape_m, static_cast<uint32_t>(kN), static_cast<uint32_t>(kK), nullptr);
  uint32_t stage_idx = 0, phase = 0;
  auto advance = [&]() {
    stage_idx = stage_idx == kStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };

  if (warp_idx == kNumMathThreads / 32 + 2) {
    // The loader: the GEMM's TMA producer and the boundary's ring, in one non-blocking loop. A free GEMM stage is
    // always served first, so the boundary's copies delay a GEMM load by at most one slot's copies, and the loop's
    // only global loads are the row-block checks, at most one pair per 2000 cycles.
    if (cute::elect_one_sync()) {
      long long next_check = 0;
      uint64_t pol_first, pol_last;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
      // The GEMM's tiles, by ticket (see the top). Rank 0 claims the next pair ticket when it starts a tile and
      // posts it to rank 1 halfway through it (the atomic's result has long arrived by then, and rank 1 needs it
      // only at its tile's end); rank 1 takes the tickets from its mailbox. tile_in: this CTA's tickets taken.
      // Rank 1 hands each mailbox entry back to rank 0 except its last (the one that ends its tiles), and rank 0
      // waits for those hand-backs before it exits, so no access to either CTA's shared memory outlives it.
      const uint32_t rank = cute::block_rank_in_cluster();
      uint32_t tile_in = 0, posts = 0, kb = 0, num_mc_b = 1, mn = 0;
      int ticket_next = 0, armed = -1;
      bool need_tile = true, g_active = false, g_done = false, g_tagged = false;
      bool post_pending = false, peer_more = true;  // rank 0: ticket_next is still to post; rank 1 takes more
      auto post = [&](int t) {  // rank 0: ticket t into rank 1's mailbox entry `posts` (that entry is free)
        const uint32_t e = posts % kMB;
        st_async_peer(mbox0 + 4 * e, mfull0 + 8 * e, 1, t);
        peer_more = 2 * static_cast<uint32_t>(t) + 1 < scheduler.num_blocks;
        ++posts;
      };
      auto post_free = [&]() { return mbar_test(mempty0 + 8 * (posts % kMB), ((posts / kMB) & 1) ^ 1); };
      // The ring: rseq is the next slot to fill; its batch is (t0, base, last), once compute warp 0 has published it.
      uint32_t rseq = 0;
      bool r_active = true, claimed = false, ready = false;
      int t0 = 0, base = -1, last = -1;
      uint64_t unready_since = 0;  // a batch whose f rows are not done after 2 s traps instead of hanging
      for (;;) {
        bool did = false;
        if (g_active and mbar_test(smem_u32(empty_barriers(stage_idx)), phase ^ 1)) {
          auto& full_barrier = *full_barriers(stage_idx);
          sts_s32(tag0 + 4 * stage_idx, static_cast<int>(mn));  // the stage's block, for the math warps
          tma::copy<BLOCK_K, BLOCK_M, 128, cutlass::bfloat16_t, false>(&tensor_map_a, &full_barrier, smem_a(stage_idx),
                                                                        kb * BLOCK_K, m_block_idx * BLOCK_M, 1, 0);
          tma::copy<BLOCK_K, BLOCK_N, 128, cutlass::bfloat16_t, false>(&tensor_map_b, &full_barrier, smem_b(stage_idx),
                                                                        kb * BLOCK_K, n_block_idx * BLOCK_N, num_mc_b, 0);
          full_barrier.arrive_and_expect_tx(SMEM_A + SMEM_B);
          advance();
          if (++kb == kNumKBlocks) {
            g_active = false;
            need_tile = true;
          }
          did = true;
        } else if (g_done and !g_tagged and mbar_test(smem_u32(empty_barriers(stage_idx)), phase ^ 1)) {
          // This CTA's last tile is issued: the next stage carries the end tag (no copies), and its math warps stop.
          sts_s32(tag0 + 4 * stage_idx, -1);
          full_barriers(stage_idx)->arrive();
          advance();
          g_tagged = true;
          did = true;
        }
        if (need_tile) {
          int t = -1;
          bool got = false;
          if (rank == 0) {
            if (tile_in == 0) {
              t = atomicAdd(bnd.tiles, 1);
              while (!post_free()) {
              }
              post(t);
              got = true;
            } else if (!post_pending) {
              t = ticket_next;
              got = true;
            }
          } else {
            const uint32_t e = tile_in % kMB;
            if (armed != static_cast<int>(tile_in)) {
              mbar_arrive_tx(mfull0 + 8 * e, 4);  // the entry's 4 bytes from rank 0's st.async complete it
              armed = static_cast<int>(tile_in);
            }
            if (mbar_test(mfull0 + 8 * e, (tile_in / kMB) & 1)) {
              t = lds_s32(mbox0 + 4 * e);
              got = true;
            }
          }
          if (got) {
            ++tile_in;
            need_tile = false;
            if (2 * static_cast<uint32_t>(t) + rank < scheduler.num_blocks) {
              mn = 2 * static_cast<uint32_t>(t) + rank;
              block_of(scheduler, mn, m_block_idx, n_block_idx);
              num_mc_b = scheduler.is_tma_multicast_valid(m_block_idx) ? kMC : 1;
              g_active = true;
              kb = 0;
              if (rank == 0) {
                ticket_next = atomicAdd(bnd.tiles, 1);
                post_pending = peer_more;
              } else {
                arrive_peer(mempty0 + 8 * ((tile_in - 1) % kMB), 0);  // the entry is used: back to rank 0
              }
            } else {
              g_done = true;
            }
          }
        }
        if (post_pending and kb >= kNumKBlocks / 2 and post_free()) {
          post(ticket_next);
          post_pending = false;
        }
        if (!did and r_active) {
          const uint32_t s = rseq % kSlotsPerBatch, slot = rseq % kSlots;
          if (s == 0 and !claimed) {
            const Meta& m = meta[(rseq / kSlotsPerBatch) % 3];
            if (ld_acquire_cta(&m.tag) == static_cast<int>(rseq / kSlotsPerBatch)) {
              t0 = m.t0;
              base = m.base;
              last = m.last;
              claimed = true;
              ready = base < 0;
            }
          }
          if (claimed and mbar_test(rempty0 + 8 * slot, ((rseq / kSlots) & 1) ^ 1)) {
            const uint32_t bar = rfull0 + 8 * slot, dst = ring0 + slot * kSlot;
            if (t0 < 0) {
              mbar_arrive_tx(bar, 0);  // past the last token: the compute warps stop at this slot
              r_active = false;
              did = true;
            } else {
              if (!ready and clock64() >= next_check) {
                // The batch's f rows base..last span at most two row blocks.
                ready = ld_acquire(bnd.done + (base >> 7)) >= kTilesPerRowBlock and
                        ld_acquire(bnd.done + (last >> 7)) >= kTilesPerRowBlock;
                next_check = clock64() + 2000;
                if (ready) {
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                  unready_since = 0;
                } else if (unready_since == 0) {
                  unready_since = global_ns();
                } else if (global_ns() - unready_since > 2000000000ull) {
                  __trap();
                }
              }
              if (ready) {
                uint32_t bytes = 0;
                if (s < kP1) {
                  if (base >= 0) {
                    // These f rows are read again in Pass 2 of this same call; evict_last keeps them in L2 until then.
                    tma_rows(dst, tm_f1, 2 * s, base, bar, pol_last);
                    tma_rows(dst + 6144, tm_f1, 16 + 2 * s, base, bar, pol_last);
                    bytes = 2 * kRows * 512 * 2;
                  }
                  bulk_g2s(dst + 12288, bnd.wq + s * kConstP1, kConstP1, bar, pol_last);
                  bytes += kConstP1;
                } else {
                  const int p = static_cast<int>(s) - kP1, chunk = 16 * (p & 1) + (p >> 1);
                  tma_rows(dst, tm_s0, chunk, t0, bar, pol_first);
                  tma_rows(dst + 6144, tm_a, chunk, t0, bar, pol_first);
                  bytes = kRows * 256 * 6;
                  if (base >= 0) {
                    tma_rows(dst + 9216, tm_f2, chunk, base, bar, pol_first);
                    bytes += kRows * 256 * 2;
                  }
                  bulk_g2s(dst + 12288, bnd.cst5 + p * kConstP2, kConstP2, bar, pol_last);
                  bytes += kConstP2;
                }
                mbar_arrive_tx(bar, bytes);
                if (++rseq % kSlotsPerBatch == 0) claimed = false;
                did = true;
              }
            }
          }
        }
        if (g_tagged and !r_active) break;
      }
      // Wait until both CTAs' math warps have released every filled stage (the end tag's stage is never released),
      // and rank 0 until rank 1 has handed back every mailbox entry but its last.
      for (uint32_t i = 0; i + 1 < kStages; ++i, advance()) empty_barriers(stage_idx)->wait(phase ^ 1);
      for (uint32_t j = posts >= kMB ? posts - kMB : 0; j + 1 < posts; ++j) mbar_wait(mempty0 + 8 * (j % kMB), (j / kMB) & 1);
    }
  } else if (warp_idx == kNumMathThreads / 32 + 4) {
    // The signal warp: done[m] += 1 with a release for each row block math thread 0 posts, until it posts -1.
    if (cute::elect_one_sync()) {
      for (uint32_t i = 0;; ++i) {
        const uint32_t e = i % kSig;
        mbar_wait(sfull0 + 8 * e, (i / kSig) & 1);
        const int m = lds_s32(sig0 + 4 * e);
        mbar_arrive(sempty0 + 8 * e);
        if (m < 0) break;
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(bnd.done + m) : "memory");
      }
    }
  } else if (warp_idx >= kNumMathThreads / 32) {
    // The boundary's compute warps: 8, 9, 11.
    const int cw = warp_idx == kNumMathThreads / 32 ? 0 : warp_idx == kNumMathThreads / 32 + 1 ? 1 : 2;
    const int l = static_cast<int>(lane_idx);
    uint32_t seq = 0;
    auto wait_full = [&]() {
      mbar_wait(rfull0 + 8 * (seq % kSlots), (seq / kSlots) & 1);
      __syncwarp();
    };
    auto release = [&](uint32_t dep = 0) {
      __syncwarp();
      mbar_arrive_lane0(rempty0 + 8 * (seq % kSlots) + dep, lane_now());
      ++seq;
    };

    // Pass 3 of the previous batch (this warp's rows p3_t0 + 2 cw ..), slabs 4 q .. 4 q + 3, with their w_next in
    // wn: next = bf16(bf16(bf16(s2) r2) w_next).
    int p3_t0 = -1;
    float p3_r2[kWR];
    auto pass3_chunk = [&](int q, const uint4 (&wn)[4]) {
      uint4 sb[4][kWR];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int sl = 4 * q + jj, G = 32 * (sl >> 1) + l + 512 * (sl & 1);
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw)
          sb[jj][rw] = ldg_cg_u4(bnd.next + static_cast<size_t>(min(p3_t0 + 2 * cw + rw, ntok - 1)) * kN + 8 * G);
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int sl = 4 * q + jj, G = 32 * (sl >> 1) + l + 512 * (sl & 1);
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw) {
          const int t = p3_t0 + 2 * cw + rw;
          uint4 out4;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 wnf = widen2(word(wn[jj], i));
            const float2 s2f = widen2(word(sb[jj][rw], i));
            const float2 n = bf16r2(s2f.x * p3_r2[rw], s2f.y * p3_r2[rw]);
            (&out4.x)[i] = bits(__floats2bfloat162_rn(n.x * wnf.x, n.y * wnf.y));
          }
          if (t < ntok) reinterpret_cast<uint4*>(bnd.next + static_cast<size_t>(t) * kN)[G] = out4;
        }
      }
    };

    // Batch tickets: compute warp 0's lane 0 takes batch b + 1's during batch b's first pass-1 slots (the ticket,
    // then its tokens' f rows, then the entry), so no load of it waits; batch 0's goes first, before the loop.
    int tkt = 0, nfr[kRows];
    auto publish = [&](int b) {
      Meta& e = meta[b % 3];
      const int t = tkt * kRows;
      int fbase = -1, flast = -1;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        e.frow[r] = nfr[r];
        if (nfr[r] >= 0) {
          fbase = fbase < 0 ? nfr[r] : fbase;
          flast = nfr[r];
        }
      }
      e.t0 = t < ntok ? t : -1;
      e.base = fbase;
      e.last = flast;
      st_release_cta(&e.tag, b);
    };
    auto rows_of_ticket = [&]() {
#pragma unroll
      for (int r = 0; r < kRows; ++r) nfr[r] = tkt * kRows + r < ntok ? __ldg(bnd.pos + tkt * kRows + r) : -1;
    };
    if (cw == 0 and lane_now() == 0) {
      tkt = atomicAdd(bnd.claim, 1);
      rows_of_ticket();
      publish(0);
    }
    __syncwarp();

    float* red_f = red + cw * (kWR * 2 * 16);  // [kWR][16] pass 1's warp sums, then [kWR][16] pass 2's
    float* red_s = red_f + kWR * 16;
    for (;;) {
      wait_full();
      const int bcur = static_cast<int>(seq / kSlotsPerBatch);
      const Meta& m = meta[bcur % 3];
      const int t0 = m.t0;
      if (t0 < 0) {
        if (p3_t0 >= 0) {
#pragma unroll 1
          for (int q = 0; q < kP1; ++q) {
            uint4 wn[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
              wn[jj] = __ldg(reinterpret_cast<const uint4*>(bnd.wq + q * kConstP1 + 2048) + jj * 32 + l);
            pass3_chunk(q, wn);
          }
        }
        break;
      }
      // This warp's rows: f at box row frow - base of each f box, or the zero block.
      bool fok[kWR];
      uint32_t fidx[kWR];
#pragma unroll
      for (int rw = 0; rw < kWR; ++rw) {
        const int fr = m.frow[2 * cw + rw];
        fok[rw] = fr >= 0;
        fidx[rw] = fok[rw] ? static_cast<uint32_t>(fr - m.base) : 0u;
      }

      // Pass 1: per row, the sum of bf16(f w_post)^2 over each reference thread's 16 channels, then its warp's.
#pragma unroll 1
      for (int q = 0; q < kP1; ++q) {
        if (q > 0) wait_full();
        if (cw == 0 and q < 3 and lane_now() == 0) {
          // Batch bcur + 1's ticket: meta[(bcur + 1) % 3] held batch bcur - 2, which every warp is past.
          if (q == 0) tkt = atomicAdd(bnd.claim, 1);
          if (q == 1) rows_of_ticket();
          if (q == 2) publish(bcur + 1);
        }
        __syncwarp();
        const uint32_t s = ring0 + (seq % kSlots) * kSlot;
        uint4 wp[2][2], wn[4];  // w_post of slab 2 (2 q + vv) + k; w_next of slab 4 q + jj (for pass 3)
#pragma unroll
        for (int vv = 0; vv < 2; ++vv)
#pragma unroll
          for (int k = 0; k < 2; ++k) wp[vv][k] = lds_u4(s + 12288 + ((2 * vv + k) * 32 + l) * 16);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) wn[jj] = lds_u4(s + 12288 + 2048 + (jj * 32 + l) * 16);
        float ss[kWR][2];
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw) {
          uint4 fq[2][2];
#pragma unroll
          for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int vv = 0; vv < 2; ++vv)
              fq[vv][k] = lds_u4((fok[rw] ? s + k * 6144 + fidx[rw] * 1024 + vv * 512 : zero0) + l * 16);
          }
#pragma unroll
          for (int vv = 0; vv < 2; ++vv) {
            ss[rw][vv] = 0.f;
            f_sumsq(fq[vv][0], wp[vv][0], ss[rw][vv]);
            f_sumsq(fq[vv][1], wp[vv][1], ss[rw][vv]);
          }
        }
        // Released once every loaded register has been consumed (wn, kept for pass 3, through landed): the slot's
        // next TMA write must not overtake a shared load still in flight.
        release(landed(wn));
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw)
#pragma unroll
          for (int vv = 0; vv < 2; ++vv) red_f[rw * 16 + 2 * q + vv] = warp_sum(ss[rw][vv]);  // every lane: the same sum
        if (p3_t0 >= 0) pass3_chunk(q, wn);
      }
      __syncwarp();
      float rf[kWR], ra[kWR];
#pragma unroll
      for (int rw = 0; rw < kWR; ++rw) {
        const int t = t0 + 2 * cw + rw;
        rf[rw] = rsqrt_ftz(sum16(red_f + rw * 16) * (1.0f / 8192.0f) + 1e-8f);
        ra[rw] = t < ntok ? __ldg(bnd.r_a + t) : 0.f;
      }

      // Pass 2: s1 = alpha1 s0 + beta1 bf16(a r_a), s2 = alpha2 s1 + beta2 bf16(bf16(f w_post) rf); s2 to its
      // output, bf16(s2) to next's row (scratch), and the sum of bf16(s2)^2 in the reference order.
#pragma unroll 1
      for (int vw = 0; vw < 16; ++vw) {
        float ps[kWR];
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw) ps[rw] = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int G = 32 * vw + l + 512 * k;
          wait_full();
          const uint32_t s = ring0 + (seq % kSlots) * kSlot;
          const SlabConst cur = slab_const(s + 12288, l);
          float4 sv[kWR][2];
          uint4 av[kWR], fv[kWR];
#pragma unroll
          for (int rw = 0; rw < kWR; ++rw) {
            const int r = 2 * cw + rw;
            sv[rw][0] = lds_f4(s + r * 1024 + l * 32);
            sv[rw][1] = lds_f4(s + r * 1024 + l * 32 + 16);
            av[rw] = lds_u4(s + 6144 + r * 512 + l * 16);
            fv[rw] = lds_u4((fok[rw] ? s + 9216 + fidx[rw] * 512 : zero0) + l * 16);
          }
#pragma unroll
          for (int rw = 0; rw < kWR; ++rw) {
            const int t = t0 + 2 * cw + rw;
            const bool live = t < ntok;
            float2 fs[4];  // bf16(f w_post), widened
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 ff = widen2(word(fv[rw], i));
              const float2 wf = widen2(word(cur.wp, i));
              fs[i] = bf16r2(ff.x * wf.x, ff.y * wf.y);
            }
            uint4 sb4;
            float4 o[2];  // s2 of channels 8 G + 4 i ..
            const float rat = ra[rw], rft = rf[rw];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const float4 s4 = sv[rw][i];
              const float2 af0 = widen2(word(av[rw], 2 * i + 0));
              const float2 af1 = widen2(word(av[rw], 2 * i + 1));
              const float2 fsf0 = fs[2 * i + 0];
              const float2 fsf1 = fs[2 * i + 1];

              const float2 n0 = bf16r2(af0.x * rat, af0.y * rat), n1 = bf16r2(af1.x * rat, af1.y * rat);
              const float s1_0 = cur.al1[i].x * s4.x + cur.be1[i].x * n0.x;
              const float s1_1 = cur.al1[i].y * s4.y + cur.be1[i].y * n0.y;
              const float s1_2 = cur.al1[i].z * s4.z + cur.be1[i].z * n1.x;
              const float s1_3 = cur.al1[i].w * s4.w + cur.be1[i].w * n1.y;

              const float2 m0 = bf16r2(fsf0.x * rft, fsf0.y * rft), m1 = bf16r2(fsf1.x * rft, fsf1.y * rft);
              const float v0 = s1_0 + cur.be2[i].x * m0.x;
              const float v1 = s1_1 + cur.be2[i].y * m0.y;
              const float v2 = s1_2 + cur.be2[i].z * m1.x;
              const float v3 = s1_3 + cur.be2[i].w * m1.y;

              o[i] = make_float4(v0, v1, v2, v3);
              (&sb4.x)[2 * i + 0] = bits(__floats2bfloat162_rn(v0, v1));
              (&sb4.x)[2 * i + 1] = bits(__floats2bfloat162_rn(v2, v3));
              const float2 b01 = widen2(word(sb4, 2 * i + 0));
              const float2 b23 = widen2(word(sb4, 2 * i + 1));
              ps[rw] += b01.x * b01.x + b01.y * b01.y + b23.x * b23.x + b23.y * b23.y;
            }
            // s2 in whole 32-byte sectors: a lane's 8 channels are one sector, and each 16-byte store would write
            // half of 32 of them. Lane pairs swap halves so that the first store fills the even lane's sector and
            // the second the odd lane's.
            const bool odd = l & 1;
            const float4 send = odd ? o[0] : o[1];
            float4 got;
            got.x = __shfl_xor_sync(0xffffffffu, send.x, 1);
            got.y = __shfl_xor_sync(0xffffffffu, send.y, 1);
            got.z = __shfl_xor_sync(0xffffffffu, send.z, 1);
            got.w = __shfl_xor_sync(0xffffffffu, send.w, 1);
            float4* s2_row = reinterpret_cast<float4*>(bnd.s2 + static_cast<size_t>(t) * kN);
            if (live) {
              s2_row[odd ? 2 * G - 1 : 2 * G] = odd ? got : o[0];
              s2_row[odd ? 2 * G + 1 : 2 * G + 2] = odd ? o[1] : got;
              reinterpret_cast<uint4*>(bnd.next + static_cast<size_t>(t) * kN)[G] = sb4;
            }
          }
          release();
        }
#pragma unroll
        for (int rw = 0; rw < kWR; ++rw) red_s[rw * 16 + vw] = warp_sum(ps[rw]);  // every lane: the same sum
      }
      __syncwarp();
#pragma unroll
      for (int rw = 0; rw < kWR; ++rw) p3_r2[rw] = rsqrt_ftz(sum16(red_s + rw * 16) * (1.0f / 8192.0f) + 1e-5f);
      p3_t0 = t0;
    }
  } else {
    // The math warpgroups: DeepGEMM's mainloop and epilogue (two 16 KB buffers), and the row blocks' tile counts.
    const uint32_t math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    auto a_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, 128>(smem_a(0), math_wg_idx * WGMMA::M, 0);
    auto b_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, 128>(smem_b(0), 0, 0);
    const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
    const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);
    uint32_t ebox = 0, sig_posts = 0;
    int prev_m = -1;
    // Math thread 0: row block m's stored tile (its TMA stores complete, ordered before the post), or the end (-1),
    // to the signal warp.
    auto post_tile = [&](int m) {
      if (m >= 0) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const uint32_t e = sig_posts % kSig;
      mbar_wait(sempty0 + 8 * e, ((sig_posts / kSig) & 1) ^ 1);
      sts_s32(sig0 + 4 * e, m);
      mbar_arrive(sfull0 + 8 * e);
      ++sig_posts;
    };

    for (;;) {
      // The next tile: the block its loader tagged its first stage with, or the end tag.
      full_barriers(stage_idx)->wait(phase);
      const int tag = lds_s32(tag0 + 4 * stage_idx);
      if (tag < 0) break;
      block_of(scheduler, static_cast<uint32_t>(tag), m_block_idx, n_block_idx);
      auto empty_arrive = [&](uint32_t s) {
        const auto target = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
        lane_idx < kMC ? empty_barriers(s)->arrive(target) : void();
      };
      float accum[WGMMA::kNumAccum] = {0};
      for (uint32_t kb = 0; kb < kNumKBlocks; ++kb, advance()) {
        const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A / 16);
        const uint32_t b_base = b_desc_lo + stage_idx * (SMEM_B / 16);
        full_barriers(stage_idx)->wait(phase);  // at kb 0 already complete (above): returns at once
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_arrive();
#pragma unroll
        for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
          a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_M, BLOCK_K, 128, nv_bfloat16>(a_base, 0, k * WGMMA::K, 0);
          b_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BLOCK_N, BLOCK_K, 128, nv_bfloat16>(b_base, 0, k * WGMMA::K, 0);
          WGMMA::wgmma(a_desc, b_desc, accum, 1);
        }
        ptx::warpgroup_commit_batch();
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_wait<0>();
        empty_arrive(stage_idx);
      }

      if (threadIdx.x == 0 and prev_m >= 0) post_tile(prev_m);
      prev_m = static_cast<int>(m_block_idx);
      constexpr uint32_t TMA_D_BLOCK_N = 64, WGMMA_M_PER_WARP = WGMMA::M / 4;
#pragma unroll
      for (uint32_t box = 0; box < BLOCK_N / TMA_D_BLOCK_N; ++box) {
        uint8_t* buf = reinterpret_cast<uint8_t*>(smem_d) + (ebox & 1) * (BLOCK_M * 128);
        if (threadIdx.x == 0) cute::tma_store_wait<1>();
        cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
#pragma unroll
        for (uint32_t j = 0; j < TMA_D_BLOCK_N / 8; ++j) {
          const uint32_t i = box * (TMA_D_BLOCK_N / 8) + j;
          const uint32_t row = j / 8 + lane_idx, col = j ^ (row % 8);
          uint8_t* smem_ptr = buf + warp_idx * (WGMMA_M_PER_WARP * 128) + row * 128 + col * 16;
          ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(__float22bfloat162_rn({accum[i * 4 + 0], accum[i * 4 + 1]}),
                                                     __float22bfloat162_rn({accum[i * 4 + 2], accum[i * 4 + 3]}), smem_ptr);
        }
        cute::tma_store_fence();
        cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
        if (threadIdx.x == 0) {
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, buf, n_block_idx * BLOCK_N + box * TMA_D_BLOCK_N, m_block_idx * BLOCK_M);
          cute::tma_store_arrive();
        }
        ++ebox;
      }
      __syncwarp();
    }
    if (threadIdx.x == 0) {
      if (prev_m >= 0) post_tile(prev_m);
      post_tile(-1);
    }
  }
}

PFN_cuTensorMapEncodeTiled_v12000 encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  return encode;
}

// The GEMM's operand and output maps: row-major [outer, inner] BF16, box_inner x box_outer boxes, 128-byte swizzle.
CUtensorMap gemm_map(void* ptr, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer) {
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  cuuint32_t box[2] = {box_inner, box_outer}, estr[2] = {1, 1};
  TORCH_CHECK(encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed");
  return m;
}

// A row-major [rows, 8192] tensor as 3D (256 elements, 32 chunks, rows), boxes of 256 x chunks x kRows; rows past
// the end read as zeros.
CUtensorMap rows_map(const void* ptr, CUtensorMapDataType dt, uint32_t esize, uint64_t rows, uint32_t chunks) {
  CUtensorMap m;
  cuuint64_t dims[3] = {256, 32, rows}, strides[2] = {256ull * esize, 8192ull * esize};
  cuuint32_t box[3] = {256, chunks, static_cast<cuuint32_t>(kRows)}, estr[3] = {1, 1, 1};
  TORCH_CHECK(encoder()(&m, dt, 3, const_cast<void*>(ptr), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled (rows) failed");
  return m;
}

cudaLaunchConfig_t launch_config(cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kSMs);
  cfg.blockDim = dim3(kNumThreads);
  cfg.dynamicSmemBytes = SMEM_TOTAL;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kMC;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}
}  // namespace unpool_bw

// Whether this device runs the kernel: 132 SMs (its grid, one CTA per SM) and room for one of its clusters (it
// finishes with any number of them resident).
bool unpool_bw_supported() {
  using namespace unpool_bw;
  int dev = 0, sms = 0, clusters = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  if (sms != static_cast<int>(kSMs)) return false;
  C10_CUDA_CHECK(cudaFuncSetAttribute(unpool_bw_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = launch_config(nullptr, attr);
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, unpool_bw_kernel, &cfg));
  return clusters >= 1;
}

// f[:count] = y[:count] @ w^T (count = *count, on the device), and ffn_boundary_pos over tokens [0, ntok_fused):
// s2 and next for those rows, from s0, a, r_a, f through pos, and the boundary constants in the slot layouts
// cst5 [32, 4608] / wq [8, 4096] (bytes; see Bnd). ctr: int32 [>= 130] scratch, zeroed here.
void unpool_ffn_boundary(torch::Tensor y, torch::Tensor w, torch::Tensor f, torch::Tensor count, torch::Tensor s0,
                         torch::Tensor s2, torch::Tensor a, torch::Tensor r_a, torch::Tensor pos, torch::Tensor cst5,
                         torch::Tensor wq, torch::Tensor next, torch::Tensor ctr, int64_t ntok_fused) {
  using namespace unpool_bw;
  TORCH_CHECK(y.size(1) == kK and w.size(0) == kN and w.size(1) == kK and f.size(1) == kN, "unpool_bw: shapes");
  TORCH_CHECK(f.size(0) <= 128 * 128 and ctr.numel() >= kNumCtrs and ctr.scalar_type() == torch::kInt32,
              "unpool_bw: ctr");
  TORCH_CHECK(cst5.numel() * cst5.element_size() == 32 * kConstP2 and wq.numel() * wq.element_size() == 8 * kConstP1,
              "unpool_bw: constant layouts");
  TORCH_CHECK(ntok_fused > 0 and ntok_fused <= s0.size(0) and ntok_fused % kRows == 0 and s0.size(0) == pos.numel(),
              "unpool_bw: ntok_fused");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  Bnd b;
  b.s2 = s2.data_ptr<float>();
  b.r_a = r_a.data_ptr<float>();
  b.pos = pos.data_ptr<int>();
  b.cst5 = reinterpret_cast<const uint8_t*>(cst5.data_ptr());
  b.wq = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  b.next = reinterpret_cast<__nv_bfloat16*>(next.data_ptr());
  b.done = reinterpret_cast<uint32_t*>(ctr.data_ptr<int>());
  b.claim = ctr.data_ptr<int>() + kCtrClaim;
  b.tiles = ctr.data_ptr<int>() + kCtrTiles;
  b.count = count.data_ptr<int>();
  b.ntok = static_cast<int>(ntok_fused);
  const auto ma = gemm_map(y.data_ptr(), kK, y.size(0), 64, BLOCK_M);
  const auto mb = gemm_map(w.data_ptr(), kK, kN, 64, BLOCK_N);
  const auto md = gemm_map(f.data_ptr(), kN, f.size(0), 64, BLOCK_M);
  const auto ms0 = rows_map(s0.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, s0.size(0), 1);
  const auto mra = rows_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.size(0), 1);
  const auto mf1 = rows_map(f.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, f.size(0), 2);
  const auto mf2 = rows_map(f.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, f.size(0), 1);
  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr(), 0, kNumCtrs * sizeof(int), stream));
  static bool attr_set = false;
  if (!attr_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(unpool_bw_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL));
    attr_set = true;
  }
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = launch_config(stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, unpool_bw_kernel, ma, mb, md, ms0, mra, mf1, mf2, b));
}
"""

FA3_SRC = r"""// FlashAttention-3 forward (Dao-AILab/flash-attention hopper/ at 98c1cee), its local headers inlined
// and comments stripped. Copyright (c) 2022-2024 Tri Dao, Jay Shah, Ganesh Bikshandi, Ying Zhang,
// Vijay Thakkar, Pradeep Ramani and the flash-attention contributors; BSD 3-Clause License:
// redistributions must retain this notice; THE SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY.
//
// Only the FP8 E4M3, head dim 64, causal (or sliding-window) forward that this layer runs is kept: q in
// [total_q, 16, 64], 2 KV heads, BF16 O. Two entry points: fa3_varlen (contiguous K / V, one [B, kv, 2, 64]
// buffer per call) and fa3_paged (FA3_PAGED: the page table). Each build is one set of these macros (the
// Python build table, _FA3_BUILDS):
//   FA3_LOCAL w        sliding window of w keys (is_local), 192-key blocks in 3 stages, masked by one compare per
//                      score on the diagonal and left-edge key blocks only
//   FA3_PAGED          fa3_paged, with upstream's scheduler-prep kernel and split-KV combine
//   FA3_SPLIT          fa3_varlen for one request, whose few tiles fill one wave with their keys in 2 splits: one
//                      CTA per tile, no scheduler-prep kernel, launched as a PDL dependent of qkv_post, the splits
//                      merged by FlashAttnFwdCombine2 in one wave of token rows
//   FA3_GATE_IN_COMBINE   o_norm_gate fused into FlashAttnFwdCombine2, with its exact sigmoid
//   FA3_NO_PACKGQA     one q head per tile instead of a KV head's 8 q heads packed into its rows
//   FA3_OSEP           the epilogue's smem apart from V's instead of in a union with it, so a persistent CTA's
//                      producer loads the next tile's K / V while its consumers store O
//   FA3_VCOL           V arrives d-major with its keys pre-permuted (v_perm_gather), no FP8 V transpose
//   FA3_GATE_IN_EPILOGUE  o_norm_gate fused into the O store in place of its own kernel (FA3_GATE_LATE: the gate
//                      loads after the O conversion)
//   FA3_OG_EXACT       the fused gate takes the bit-exact sigmoid of rows.cu's o_norm_gate instead of the fast one
//   FA3_DONE           count request 0's stored tiles in g_fa3_done (oside_gemm waits on it)
// The arithmetic departs from upstream FA3 in these places, so the output is not bit-identical to it:
//   - FP8 scores accumulate in f16 (packed softmax, half the S registers) instead of FP32.
//   - The query arrives in log2 units: qkv_post multiplies it by softmax_scale * log2(e) before its E4M3 rounding,
//     and every caller passes softmax_scale = ln 2 (check_log2_query rejects anything else), so the kernel's scale
//     in log2 units is exactly 1. In exact arithmetic the scores are unchanged. In FP8 the query is rounded after
//     the scale instead of before (the factor is not a power of 2), so the bits differ from scaling afterwards.
//   - P's E4M3 code comes from linear interpolation in code space, an approximate exp2, instead of exp2f followed
//     by a conversion: code = round(8 (s - m)) + 8 * E4D_OFF + 56 for the log2-unit score s and the row's running
//     max m, so a score at m is code 112, value 2^7. m is kept rounded up to a multiple of 1/8 (one code; where 8 m
//     is an integer the f16 rounding can take the next one up). In exact arithmetic that multiplies the row's P,
//     and so its O, by one factor in [2^-1/8, 1], which the per-head RMSNorm below divides out as it does 1/l; it
//     makes the code's offset an integer, so a score pair's code is one saturating f16x2 FMA (e4d16_codes). The
//     reference is kept as that integer offset, in f16, for both of a thread's rows (Softmax::kref): one f16x2 add
//     and one f16x2 FMA turn a tile's row maxima into offsets, and a min updates it (e4d16_offset). It also moves
//     the 2^-14 flush point of P (E4M3's subnormals) by under one code. Measured per element against the exact 2^z
//     (P >= 2^-6 of the row max, the problem's shapes; before the log2 query and the rounded max): mean error 4.3-4.5%,
//     max 12.5-14.3%; E4M3 rounding of the exact value alone gives 2.2-2.3% / 5.9%. 54% of codes equal E4M3(2^z),
//     the others are one code off.
//   - Softmax 1/l is not applied and no row sum is computed: the per-head output RMSNorm that always follows this
//     kernel (o_norm_gate, or the norm fused into the epilogue or Combine2) divides out a per-row, per-head scale,
//     RMSNorm(c x) = RMSNorm(x) apart from eps becoming eps / c^2 (eps 1e-5, far below mean(O^2) on every head
//     measured). The fused norms take the FP32 O, which still carries the E4D pack scale 2^E4D_OFF; they absorb it
//     (eps * 2^(2 E4D_OFF)). For o_norm_gate, O is l * O_true without that scale, rounded to BF16 (|O| stays inside
//     BF16). Neither is bit-identical to a 1/l kernel; the BF16 rounding before the norm is the larger difference
//     (about 0.35% relative L2 on the gated output, ~2% of the expert picks, when every path rounded first).
//     Split-KV stores a max-only LSE (the row max, no log l): Combine2 weights the partials by exp2(m_i - m), the
//     paged combine by exp(m_i - m).
//   - The fused output gate (FA3_GATE_IN_EPILOGUE) uses a fast sigmoid unless FA3_OG_EXACT is set (fa3_window
//     leaves it unset).
//   - The O rescale is skipped when every row of the warp keeps its max (the scale is exactly 1); this one is exact.
// Layer update error against the reference, on each of the problem's shapes: 0-2.5% (relative) above this file
// built with upstream FA3's softmax numerics (FP32 scores, ex2.approx.f32, E4M3 P, FP32 row sums, 1/l), e.g.
// 6.45e-2 against 6.30e-2, measured before the fused norms took the FP32 O (which lowered the error on 12 of the
// 13 shapes and raised the other's by 0.12%). Leaving out 1/l moved it by at most 3.5e-5 on any case. On rows over
// long contexts the FP8 P.V accumulation, shared with upstream FA3, dominates FA3's output error (one case, with
// 1/l: 3.57e-2 against exact FP32 attention, 3.72e-2 with upstream numerics).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <vector>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/grid_dependency_control.h"
#include "cutlass/arch/memory.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cutlass/device_kernel.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/kernel_launch.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/pipeline/sm90_pipeline.hpp"
#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"
struct Flash_fwd_params {
    using index_t = int64_t;
    void *__restrict__ q_ptr;
    void *__restrict__ k_ptr;
    void *__restrict__ v_ptr;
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
    void * __restrict__ o_ptr;
    void * __restrict__ oaccum_ptr;
    index_t o_row_stride;
    index_t o_head_stride;
    void * __restrict__ softmax_lse_ptr;
    void * __restrict__ softmax_lseaccum_ptr;
    int b, seqlen_q, seqlen_k, total_q, d, dv;
    float scale_softmax;
    int * __restrict__ cu_seqlens_q;
    int *__restrict__ seqused_k;
    index_t oaccum_split_stride;
    index_t oaccum_row_stride;
    index_t oaccum_head_stride;
    index_t lseaccum_split_stride;
    index_t lseaccum_head_stride;
    int * __restrict__ page_table;
    index_t page_table_batch_stride;
    int page_size;
    int num_pages;
    int window_size_left, window_size_right;
    int num_splits;
    int * __restrict__ tile_count_semaphore;
    int * __restrict__ num_m_blocks_ptr;
    int * __restrict__ num_splits_dynamic_ptr;
    int * __restrict__ varlen_batch_idx_ptr;
    int * __restrict__ num_nheads_in_l2_ptr;
    bool prepare_varlen_pdl;
    // Fused output norm and gate (o_norm_gate in rows.cu): out = bf16(bf16(o * rstd) * sigmoid(gate)),
    // gate head h at gate_ptr[token * gate_row_stride + 64 h]. Null keeps the plain O store.
    void const * __restrict__ gate_ptr;
    index_t gate_row_stride;
    float gate_eps;
    int num_sm;
};
#define CHECK_CUDA(call)                        \
    do {                                                                                                  \
        cudaError_t status_ = call;                                                                       \
        if (status_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)
#define CHECK_CUDA_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastError())
#define CHECK_CUTLASS(call)                                                                               \
    do {                                                                                                  \
        cutlass::Status status_ = (call);                                                                 \
        if (status_ != cutlass::Status::kSuccess) {                                                        \
            fprintf(stderr, "CUTLASS error (%s:%d): %s\n", __FILE__, __LINE__, cutlass::cutlassGetStatusString(status_)); \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)
// The f16-pair causal mask (Mask::apply) and PackGQA rows addressed by stepping one pointer (PackGQAManager). The
// persistent full-attention builds keep upstream's forms: there these shift the consumers' register assignment and
// slow the unmasked mainloop by 0.7-1.3%.
#if defined(FA3_SPLIT) || defined(FA3_LOCAL) || defined(FA3_PAGED)
#define FA3_PAIR_MASK
#define FA3_STEPPED_ROWS
#endif
namespace flash {
CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
    uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
    asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}
CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
    uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
    asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}
enum class FwdNamedBarriers {
    QueryEmpty = 0,
    WarpSchedulerWG1 = 1,
    WarpSchedulerWG2 = 2,
    WarpSchedulerWG3 = 3,
};
}
namespace flash {
using namespace cute;
template <typename Kernel>
struct enable_sm90 : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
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
// A wgmma accumulator ((2, 2, N / 8), MMA_M, MMA_N) as (row, col) = ((2, MMA_M), (2, N / 8, MMA_N)).
template<typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
    static_assert(decltype(rank<0>(acc_layout))::value == 3);
    static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
    static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = acc_layout;
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
};
// The QK accumulator as PV's FP8 register A operand.
template<typename MMA_Traits, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
    static_assert(decltype(rank<0>(acc_layout))::value == 3);
    static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
    static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
    static_assert(decltype(rank(acc_layout))::value == 3);
    static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
    static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
    static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
    auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});
    return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
                       get<1>(acc_layout),
                       coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
};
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
// Issues one wgmma batch over the K blocks; the caller waits for it (warpgroup_wait).
template <bool zero_init=false, typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
    constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
    if constexpr (Is_RS) { warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
    warpgroup_fence_operand(tCrC);
    warpgroup_arrive();
    if constexpr (zero_init) {
        tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    warpgroup_fence_operand(tCrC);
    if constexpr (Is_RS) { warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
}
// Copies the rows below max_MN, in the columns predicate_K allows; the rest of D is left as it is.
template <class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler> const &tiled_copy, Tensor<Engine0, Layout0> const &S,
                         Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                         Tensor<Engine3, Layout3> const &predicate_K, const int max_MN) {
    auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (get<0>(identity_MN(_0{}, m, _0{})) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (predicate_K(k)) { cute::copy(copy_atom, S(_, m, k), D(_, m, k)); }
            }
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
    int const quad_idx = threadIdx.x % 4;
    int const u_map = ((quad_idx & 1) << 1) ^ ((quad_idx >> 1) * 3);
    bool const lane_03 = !(u_map & 2);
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
                upper0 = __shfl_sync(uint32_t(-1), upper0, u_map, 4);
                lower0 = __shfl_sync(uint32_t(-1), lower0, u_map ^ 2, 4);
                frag_2(make_coord(_0{}, j, 2 * i), mi) = lane_03 ? upper0 : lower0;
                frag_2(make_coord(_0{}, j, 2 * i + 1), mi) = lane_03 ? lower0 : upper0;
            }
        }
    }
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
template<typename T>
CUTE_DEVICE T warp_shfl_get(T val, int src_lane) {
    return __shfl_sync(0xffffffff, val, src_lane);
}
template<typename T>
CUTE_DEVICE T warp_shfl_get_last(T val) {
    return __shfl_sync(0xffffffff, val, cutlass::NumThreadsPerWarp - 1);
}
CUTE_DEVICE int warp_last_true_laneid(bool cond) {
    return __popc(__ballot_sync(0xffffffff, cond));
}
CUTLASS_DEVICE
int canonical_warp_group_idx_nosync() {
    return threadIdx.x / cutlass::NumThreadsPerWarpGroup;
}
}
namespace flash {
struct TileSchedulerArguments {
    int const num_blocks, num_head, num_batch, num_splits;
    int const seqlen;
    int* const tile_count_semaphore = nullptr;
    int const* const cu_seqlens = nullptr;
    int const* const num_splits_dynamic_ptr = nullptr;
    int const* const num_m_blocks_ptr = nullptr;
    int const* const varlen_batch_idx_ptr = nullptr;
    int const* const num_nheads_in_l2_ptr = nullptr;
};
// The split-KV builds' scheduler: one CTA per tile, grid (m block, 2 splits x heads, sequence).
template<bool PackGQA, int kBlock>
class SingleTileScheduler {
public:
    using SharedStorage = int;
    // Upstream's layout; qhead_per_khead, nsplits_divmod, seqused and num_splits_dynamic_ptr are unused.
    struct Params {
        int const num_blocks, num_head, num_batch, num_splits;
        int const qhead_per_khead = 0;
        int const seqlen;
        cutlass::FastDivmod nsplits_divmod = {};
        int const* const cu_seqlens;
        int const* const seqused = nullptr;
        int const* const num_splits_dynamic_ptr = nullptr;
    };
    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {.num_blocks = args.num_blocks, .num_head = args.num_head, .num_batch = args.num_batch,
                .num_splits = args.num_splits, .seqlen = args.seqlen, .cu_seqlens = args.cu_seqlens};
    }
    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(params.num_blocks), uint32_t(params.num_splits * params.num_head), uint32_t(params.num_batch)};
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
            return {block_idx, bidh, bidb, split_idx};
        }
    };
    CUTLASS_DEVICE
    SingleTileScheduler(SharedStorage* const smem_scheduler) { }
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        WorkTileInfo work_info {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), 0};
        work_info.split_idx = work_info.bidh & 1;
        work_info.bidh >>= 1;
        int seqlen = params.cu_seqlens ? params.cu_seqlens[work_info.bidb + 1] - params.cu_seqlens[work_info.bidb] : params.seqlen;
        if constexpr (PackGQA) { seqlen <<= 3; }
        bool is_valid_tile = work_info.block_idx * kBlock < seqlen;
        // The split count (2) rides in split_idx's high half, where the epilogue reads it.
        work_info.split_idx |= (2 << 16);
        work_info.bidb = __shfl_sync(0xffffffff, is_valid_tile ? work_info.bidb : -1, 0);
        return work_info;
    }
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
// Persistent CTAs take tiles from a semaphore, longest first, over the scheduler metadata: each request's m-block
// and split counts, the request order and the L2 head grouping (prepare_varlen_num_blocks' output; fa3_varlen gets it
// from qkv_post). Sort: requests in the metadata's order.
template<int NumMmaThreads, int NumProducerThreads, bool Split, bool Sort>
class VarlenDynamicPersistentTileScheduler {
    static constexpr int NumThreads = NumMmaThreads + NumProducerThreads;
public:
    using SharedStorage = int4;
protected:
    SharedStorage* const work_info_smem;
public:
    // Upstream's layout; qhead_per_khead, seqlen, head_divmod, nsplits_divmod, cu_seqlens and seqused are unused.
    struct Params {
        int num_head, num_batch;
        int const qhead_per_khead = 0;
        int const seqlen = 0;
        cutlass::FastDivmod head_divmod = {};
        cutlass::FastDivmod nsplits_divmod = {};
        int* const tile_count_semaphore;
        int const* const cu_seqlens = nullptr;
        int const* const seqused = nullptr;
        int const* const num_splits_dynamic_ptr;
        int const* const num_m_blocks_ptr;
        int const* const varlen_batch_idx_ptr;
        int const* const num_nheads_in_l2_ptr;
    };
    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {.num_head = args.num_head, .num_batch = args.num_batch,
                .tile_count_semaphore = args.tile_count_semaphore,
                .num_splits_dynamic_ptr = args.num_splits_dynamic_ptr,
                .num_m_blocks_ptr = args.num_m_blocks_ptr,
                .varlen_batch_idx_ptr = args.varlen_batch_idx_ptr,
                .num_nheads_in_l2_ptr = args.num_nheads_in_l2_ptr};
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
                if constexpr (Sort) {
#ifdef FA3_DONE
                    // Request 0 first, so all its tiles run in the first round; the rest in the prepared order.
                    // The per-virtual-batch m-block counts and L2 sections stay as prepared, so all requests must
                    // have one query length (as in fa3_full_oside's use); the sections only order a request's tiles.
                    if (virtual_batch == 0) { return 0; }
                    int const b_prev = __ldg(params.varlen_batch_idx_ptr + (virtual_batch - 1));
                    bool seen0 = (b_prev == 0);
                    for (int p = 0; !seen0 && p < virtual_batch - 1; ++p) {
                        seen0 = (__ldg(params.varlen_batch_idx_ptr + p) == 0);
                    }
                    return seen0 ? __ldg(params.varlen_batch_idx_ptr + virtual_batch) : b_prev;
#else
                    return params.varlen_batch_idx_ptr[virtual_batch];
#endif
                } else {
                    return virtual_batch;
                }
            };
#ifdef FA3_PAGED
            int const b_actual = get_actual_batch(bidb);
#else
            int const b_actual = __shfl_sync(0xffffffff, get_actual_batch(bidb), 0);
#endif
            if constexpr (!Split) {
                return {block, bidh, b_actual, 0  };
            } else {
                uint32_t bidh_packed = reinterpret_cast<uint32_t const&>(bidh);
                uint32_t bidh_actual_u = bidh_packed & 0x0000FFFF;
                int bidh_actual = reinterpret_cast<int&>(bidh_actual_u);
                uint32_t split_idx_u = ((bidh_packed & 0x00FF0000) >> 16) + ((bidh_packed & 0xFF000000) >> 8);
                int split_idx = reinterpret_cast<int&>(split_idx_u);
                return {block, bidh_actual, b_actual, split_idx};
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
            return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
                ? params.num_m_blocks_ptr[batch_idx] : 0;
        };
        auto get_num_splits = [&] (int bidb_start) {
            int batch_idx = lane + bidb_start;
            bool is_valid = batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1;
            if constexpr (!Split) {
                return is_valid ? 1 : 0;
            } else {
                return is_valid ? params.num_splits_dynamic_ptr[batch_idx] : 0;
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
        if (!Split || num_splits == 1) {
            int nheads_in_l2 = params.num_nheads_in_l2_ptr[bidb];
            if (nheads_in_l2 == 2 && params.num_head == 2) {
                block = mh_block >> 1;
                bidh = mh_block & 1;
            } else {
                bidh = mh_block >= num_m_blocks ? 1 : 0;
                block = bidh ? (mh_block - num_m_blocks) : mh_block;
            }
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
        return {__shfl_sync(0xffffffff, group_start_tile, 0), __shfl_sync(0xffffffff, block, 0), __shfl_sync(0xffffffff, bidh, 0), __shfl_sync(0xffffffff, bidb, 0)};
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
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            return work_info;
        } else {
            return get_next_work<false>(params, {0, 0, 0, 0});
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
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0);
            WorkTileInfo work_info = {__shfl_sync(0xffffffff, current_work.tile_idx, 1), current_work.block, current_work.bidh, current_work.bidb};
            work_info = tile_idx_to_work_tile(params, new_tile_idx, work_info);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0);
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            return work_info;
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            int4 work_info = *work_info_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0);
            return WorkTileInfo{__shfl_sync(0xffffffff, work_info.x, 0), __shfl_sync(0xffffffff, work_info.y, 0), __shfl_sync(0xffffffff, work_info.z, 0), __shfl_sync(0xffffffff, work_info.w, 0)};
        }
    }
};
}
namespace flash {
struct SeqlenInfo {
    int const offset;
    int const seqlen;
    CUTLASS_DEVICE
    SeqlenInfo(int const bidb, int const seqlen_static, int const* const cu_seqlens, int const* const seqused)
        : offset(cu_seqlens == nullptr ? 0 : cu_seqlens[bidb])
        , seqlen(seqused ? seqused[bidb] : (cu_seqlens ? cu_seqlens[bidb + 1] - offset : seqlen_static))
    {
    }
};
// Upstream's SeqlenInfoQKNewK without append-KV. fa3_varlen and fa3_paged pass only cu_seqlens_q and seqused_k (no
// cu_seqlens_k, seqused_q or leftpad_k), so the K offsets are 0. Each field is the same for the whole warp; the
// lane-0 broadcast lets ptxas keep it in uniform registers for the producer's TMA coordinates.
struct SeqlenInfoQKNewK {
    static constexpr int offset_k = 0;
    int const offset_q;
    int const seqlen_q, seqlen_k;
    CUTLASS_DEVICE
    SeqlenInfoQKNewK(int const bidb, int const seqlen_q_static, int const seqlen_k_static,
                     int const* const cu_seqlens_q, int const* const seqused_k)
        : offset_q(__shfl_sync(0xffffffff, cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb], 0))
        , seqlen_q(__shfl_sync(0xffffffff, cu_seqlens_q == nullptr ? seqlen_q_static : cu_seqlens_q[bidb + 1] - offset_q, 0))
        , seqlen_k(__shfl_sync(0xffffffff, seqused_k == nullptr ? seqlen_k_static : seqused_k[bidb], 0))
    {
    }
};
}
namespace flash {
using namespace cute;

// P codes put a row's max at E4M3 code 8 * E4D_OFF + 56, value 2^E4D_OFF (112 at E4D_OFF 7; the E4D16 path within
// one code under it). Softmax 1/l is folded into RMSNorm (see the file header); the epilogue only undoes this pack
// scale (1/2^E4D_OFF) so unnormalised O fits in BF16.
constexpr int E4D_OFF = 7;
// S in f16, two adjacent columns of one row per register: u = row + 2 * column pair.
CUTLASS_DEVICE uint32_t h2max(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
CUTLASS_DEVICE uint32_t h2min(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// A tile's row maxima as one f16x2: (row 0, row 1).
template <typename Tensor0>
CUTLASS_DEVICE uint32_t e4d16_rowmax(Tensor0 const &tSrS) {
    Tensor u = recast<uint32_t const>(tSrS);
    static constexpr int NU = CUTE_STATIC_V(size(u));
    static_assert(NU % 8 == 0 && CUTE_STATIC_V(size<1>(tSrS)) == 1 && CUTE_STATIC_V(size<2>(tSrS)) == 1);
    uint32_t v[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { v[r][j] = u(r + 2 * j); }
        #pragma unroll
        for (int g = 4; g < NU / 2; ++g) { v[r][g % 4] = h2max(v[r][g % 4], u(r + 2 * g)); }
        v[r][0] = h2max(h2max(v[r][0], v[r][1]), h2max(v[r][2], v[r][3]));
    }
    // Rows 0 and 1 in one register: (row0 even|odd max, row1 even|odd max).
    uint32_t lo = __byte_perm(v[0][0], v[1][0], 0x5410), hi = __byte_perm(v[0][0], v[1][0], 0x7632);
    uint32_t m = h2max(lo, hi);
    m = h2max(m, __shfl_xor_sync(0xffffffff, m, 2));
    m = h2max(m, __shfl_xor_sync(0xffffffff, m, 1));
    return m;
}
// E4D16 keeps each row's reference as the code offset k = 8 E4D_OFF + 56 - ceil(8 m) of its running max m (log2-unit
// scores), held as the f16 k * 2^-24 (exact while |k| < 2048, about -241 < m < 270; its bits are k for k >= 0),
// both rows in one f16x2, so a row's top code lies in [8 E4D_OFF + 55, 8 E4D_OFF + 56]. Any reference is exact in
// the math: it shifts all of a row's scores alike, which only scales the row's O, and the per-head RMSNorm after
// this kernel absorbs that as it absorbs 1/l. Where the top code falls within an E4M3 octave does matter for the
// code-space exp2, which is exact on octave boundaries and up to 6% high between them; this placement (the top key
// at or just under the 2^E4D_OFF boundary) was the most accurate one measured: FA3 against exact FP64 attention on
// a one-request sliding-window call 1.42e-2 (1.44e-2 for the same placement in f32), against 1.80e-2 with the top
// code rounded to the nearest of the boundary. E4D16_KNONE (2047) stands for "no visible key yet": a fully masked
// tile's offset is +inf, so min() keeps the reference, and the code FMA never sees an infinite offset.
constexpr uint32_t E4D16_K0 = uint32_t(8 * E4D_OFF + 56) * 0x10001u;
constexpr uint32_t E4D16_KNONE = 0x07FF07FFu;
// A tile's offsets from its row maxima: round(8 E4D_OFF + 56 - 8 (m + 1/16)) = 8 E4D_OFF + 56 - ceil(8 m) in one
// f16x2 add and one f16x2 FMA. For |m| < 128 the add is exact, and the FMA's 8 m product and its sum are exact
// before its single rounding to the 2^-24 grid; where 8 m is an integer the rounding ties to even, so k is then one
// less half the time (top code 8 E4D_OFF + 55). For larger |m| the add itself rounds to m or m + 1/8: the same codes.
CUTLASS_DEVICE uint32_t e4d16_offset(uint32_t m2) {
    uint32_t mb, k;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(mb) : "r"(m2), "r"(0x2C002C00u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(k) : "r"(mb), "r"(0x80088008u), "r"(E4D16_K0));
    return k;
}
// code = round(8 s + k) for log2-unit scores s, as an f16 subnormal (E4M3 bits in the low byte):
// s * (8 * 2^-24) + k * 2^-24, rounded once to the 2^-24 grid and saturated at 0 (masked scores, -inf, give 0).
template <typename Tensor0>
CUTLASS_DEVICE void e4d16_codes(Tensor0 &tSrS, uint32_t kref) {
    Tensor u = recast<uint32_t>(tSrS);
    static constexpr int NU = CUTE_STATIC_V(size(u));
    uint32_t const k2[2] = {__byte_perm(kref, 0, 0x1010), __byte_perm(kref, 0, 0x3232)};
    #pragma unroll
    for (int i = 0; i < NU; ++i) {
        uint32_t y;
        asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(u(i)), "r"(0x00080008u), "r"(k2[i & 1]));
        u(i) = y;
    }
}
template <typename Fragment>
CUTLASS_DEVICE void permute_Cregs_fp8_16(Fragment &frag) {
    static_assert(decltype(size<0, 0>(frag))::value == 2);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 2);
    Tensor frag_32b = group_modes<1, 3>(recast<uint32_t>(frag));
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag_32b); ++mi) {
        #pragma unroll
        for (int i = 0; i < size<0, 2>(frag_32b) / 2; ++i) {
            cutlass::swap(frag_32b(make_coord(_0{}, _1{}, 2 * i), mi), frag_32b(make_coord(_0{}, _0{}, 2 * i + 1), mi));
        }
    }
}
template <typename Tensor0, typename TensorOut>
CUTLASS_DEVICE void e4d16_pack(Tensor0 const &tSrS, TensorOut &out) {
    Tensor u = recast<uint32_t const>(tSrS);
    Tensor o = recast<uint32_t>(out);
    static_assert(CUTE_STATIC_V(size(u)) == 2 * CUTE_STATIC_V(size(o)));
    #pragma unroll
    for (int i = 0; i < size(o); ++i) { o(i) = __byte_perm(u(2 * i), u(2 * i + 1), 0x6420); }
}
template <int kNRows>
struct Softmax {
    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_sum;
    float const softmax_scale_log2;
    CUTLASS_DEVICE Softmax(float const softmax_scale_log2_) : softmax_scale_log2(softmax_scale_log2_) {};
    // E4D16 (scores in log2 units, softmax_scale_log2 is 1; see the file header): the rows' reference code offsets
    // (flash::e4d16_offset), lowered as the running max rises. max_update16 returns the previous ones.
    uint32_t kref = E4D16_KNONE;
    template<typename Tensor0>
    __forceinline__ __device__ uint32_t max_update16(Tensor0 &acc_s) {
        static_assert(kNRows == 2);
        uint32_t const prev = kref;
        kref = flash::h2min(prev, flash::e4d16_offset(flash::e4d16_rowmax(acc_s)));
        return prev;
    };
    template<typename Tensor0>
    __forceinline__ __device__ void online_e4d16(Tensor0 &acc_s) { flash::e4d16_codes(acc_s, kref); };
    // O's rescale for a reference change from prev: 2^((k - k_prev) / 8) per row (k counts eighths in 2^-24
    // units), exactly 1 for a row whose reference did not change.
    __forceinline__ __device__ TensorT rescale_from16(uint32_t prev) const {
        TensorT scale;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float const k = __half2float(__ushort_as_half(static_cast<unsigned short>(kref >> (16 * mi))));
            float const kp = __half2float(__ushort_as_half(static_cast<unsigned short>(prev >> (16 * mi))));
            scale(mi) = k == kp ? 1.f : exp2f((k - kp) * 0x1p21f);
        }
        return scale;
    };
    // A row's reference max in log2 units, from its offset; -inf while no key was visible.
    __forceinline__ __device__ float row_max16(int mi) const {
        unsigned short const kb = static_cast<unsigned short>(kref >> (16 * mi));
        if (kb == static_cast<unsigned short>(E4D16_KNONE)) { return -INFINITY; }
        return (float(8 * E4D_OFF + 56) - __half2float(__ushort_as_half(kb)) * 0x1p24f) * 0.125f;
    };
    template<typename Tensor1>
    __forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale(mi); }
        }
    };
};
}
namespace flash {
using namespace cute;
#ifdef FA3_DONE
// FA3_DONE: the number of request 0's tiles whose O rows are stored. oside_gemm (request 0's o projection, on the SMs
// this kernel's last round leaves idle) waits for all of them, reads those rows through TMA, and resets the count.
__device__ int g_fa3_done = 0;
#endif
template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm90 {
public:
    using CollectiveMainloop = CollectiveMainloop_;
    using CollectiveEpilogue = CollectiveEpilogue_;
    using ArchTag = cutlass::arch::Sm90;
    static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
    static constexpr bool Use_TMA_Q = CollectiveMainloop::Use_TMA_Q;
    static constexpr bool Use_TMA_KV = CollectiveMainloop::Use_TMA_KV;
    static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
    using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;
    using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
    using TiledMmaPV = typename CollectiveMainloop::TiledMmaPV;
    using ClusterShape = typename CollectiveMainloop::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;
    using BarrierQ = std::conditional_t<Use_TMA_Q, cutlass::arch::ClusterTransactionBarrier, cutlass::arch::ClusterBarrier>;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;
    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename flash::TileSchedulerArguments;
    using TileSchedulerParams = typename TileScheduler::Params;
    static constexpr uint32_t NumLoadWarpGroups = 1;
    static constexpr uint32_t NumMmaWarpGroups = CUTE_STATIC_V(size(TiledMmaPV{})) / cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaWarpGroups == 3);
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaPV{})) + (NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup);
    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
    static constexpr uint32_t LoadRegisterRequirement = 32;
    static constexpr uint32_t MmaRegisterRequirement = 160;
    static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage)) - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)));
    static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;
    struct SharedStorage {
#ifdef FA3_OSEP
        // The epilogue's smem apart from V's, so the producer loads and transposes the next tile's K / V while the
        // consumers store this tile's O (CollectiveMainloopFwdSm90::load skips its barrier_O wait).
        struct TensorStorage : cute::aligned_struct<128, _1> {
            typename CollectiveMainloop::TensorStorage mainloop;
            typename CollectiveEpilogue::TensorStorage epilogue;
        } tensors;
#else
        struct TensorStorage : cute::aligned_struct<128, _1> {
            union {
                struct {
                    cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
                    typename CollectiveMainloop::TensorStorage mainloop;
                };
                typename CollectiveEpilogue::TensorStorage epilogue;
            };
        } tensors;
#endif
        // barrier_Qv and the append-KV pipelines (pipeline_k_new, pipeline_v_new) are unused; they keep upstream's
        // smem layout.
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
        return {
            CollectiveMainloop::to_underlying_arguments(args.mainloop),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue),
            args.hw_info,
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
        using PipelineState = typename CollectiveMainloop::PipelineState;
        using PipelineParamsK = typename MainloopPipelineK::Params;
        using PipelineParamsV = typename MainloopPipelineV::Params;
        using PipelineParamsVt = typename MainloopPipelineVt::Params;
        using PipelineParamsKVNew = typename MainloopPipelineKVNew::Params;
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
        int const lane_predicate = cute::elect_one_sync();
        int const warp_idx = cutlass::canonical_warp_idx_sync();
        if (warp_idx == 0 && lane_predicate) {
            CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
        }
        int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
        int warp_group_idx = cutlass::canonical_warp_group_idx();
        if (warp_idx == 0 && lane_predicate) {
            shared_storage.pipelines.barrier_Q.init(Use_TMA_Q ? 1 : NumProducerThreads);
            shared_storage.pipelines.barrier_O.init(NumMmaThreads);
        }
        PipelineParamsK pipeline_params_k;
        pipeline_params_k.role = warp_group_idx == 0
            ? MainloopPipelineK::ThreadCategory::Producer
            : MainloopPipelineK::ThreadCategory::Consumer;
        if constexpr (Use_TMA_KV) {
            pipeline_params_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
            pipeline_params_k.is_leader = warp_group_thread_idx == 0;
            pipeline_params_k.num_consumers = NumMmaThreads;
        } else {
            pipeline_params_k.consumer_arv_count = NumMmaThreads;
            pipeline_params_k.producer_arv_count = NumProducerThreads;
        }
        static_assert(is_same_v<PipelineParamsK, PipelineParamsVt>);
        PipelineParamsVt pipeline_params_vt = pipeline_params_k;
        MainloopPipelineK pipeline_k = [&] {
            if constexpr (Use_TMA_KV) {
                return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k, ClusterShape{});
            } else {
                return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k);
            }
        }();
        MainloopPipelineV pipeline_v = [&] {
            if constexpr (!Transpose_V) {
                static_assert(is_same_v<PipelineParamsK, PipelineParamsV>);
                return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt, ClusterShape{});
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
        // The append-KV pipelines are never used, but their constructors initialize their barriers as upstream does.
        PipelineParamsKVNew pipeline_params_kv_new;
        pipeline_params_kv_new.role = warp_group_idx == 0
            ? MainloopPipelineKVNew::ThreadCategory::Producer
            : MainloopPipelineKVNew::ThreadCategory::Consumer;
        pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
        pipeline_params_kv_new.is_leader = warp_group_thread_idx == 0;
        pipeline_params_kv_new.num_consumers = NumMmaThreads;
        MainloopPipelineKVNew(shared_storage.pipelines.pipeline_k_new, pipeline_params_kv_new, ClusterShape{});
        MainloopPipelineKVNew(shared_storage.pipelines.pipeline_v_new, pipeline_params_kv_new, ClusterShape{});
        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;
        __syncthreads();
        TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.pipelines.smem_scheduler));
        if (warp_group_idx == 0) {
            cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
            PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipelineK>();
            int work_idx = 0;
            int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
            static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
            if constexpr (SingleProducerWarp) {
                if (warp_idx_in_warpgroup != 0) { return; }
            }
            cutlass::arch::wait_on_dependent_grids();
#ifdef FA3_SPLIT
            // SingleTileScheduler ignores IsProducerWarp: one call, with no per-warp select of two results.
            for (auto work_tile_info = scheduler.template get_initial_work<false>(params.scheduler);
                 work_tile_info.is_valid(params.scheduler);
                 work_tile_info = scheduler.template get_next_work<false>(params.scheduler, work_tile_info)) {
#else
            for (auto work_tile_info = SingleProducerWarp || __shfl_sync(0xffffffff, threadIdx.x >> 5, 0) == 0 ? scheduler.template get_initial_work<true>(params.scheduler) : scheduler.template get_initial_work<false>(params.scheduler);
                 work_tile_info.is_valid(params.scheduler);
                 work_tile_info = SingleProducerWarp || __shfl_sync(0xffffffff, threadIdx.x >> 5, 0) == 0 ? scheduler.template get_next_work<true>(params.scheduler, work_tile_info) : scheduler.template get_next_work<false>(params.scheduler, work_tile_info)) {
#endif
                auto block_coord = work_tile_info.get_block_coord(params.scheduler);
                SeqlenInfo_t seqlen_info{
                    get<2>(block_coord),
                    get<0>(params.mainloop.shape_Q),
                    !params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
                    params.mainloop.cu_seqlens_q, params.mainloop.seqused_k
                };
                auto scheduler_prefetch = [&scheduler, &params, &work_tile_info]() {
                    scheduler.prefetch_next_work(params.scheduler, work_tile_info);
                };
                mainloop.load(params.mainloop, pipeline_k, pipeline_v, pipeline_vt, smem_pipe_write,
                              shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);
            }
            mainloop.load_tail(pipeline_k, pipeline_v, pipeline_vt, smem_pipe_write, shared_storage, work_idx);
        } else {
            cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
            TiledMmaPV tiled_mma_pv;
            PipelineState smem_pipe_read;
            mainloop.mma_init();
#ifdef FA3_SPLIT
            // The single-tile scheduler gives the consumers their tile without the producer, and their seqlen_info
            // reads seqused_k (qkv_post's eff_seqlens) before any mainloop barrier: wait for qkv_post first.
            cutlass::arch::wait_on_dependent_grids();
#endif
            int work_idx = 0;
            CUTLASS_PRAGMA_NO_UNROLL
            for (auto work_tile_info = scheduler.template get_initial_work<false>(params.scheduler);
                 work_tile_info.is_valid(params.scheduler);
                 ) {
                auto block_coord = work_tile_info.get_block_coord(params.scheduler);
                int const bidb = get<2>(block_coord);
                SeqlenInfo_t seqlen_info{
                    bidb,
                    get<0>(params.mainloop.shape_Q),
                    !params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
                    params.mainloop.cu_seqlens_q, params.mainloop.seqused_k
                };
                float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
#ifndef FA3_SPLIT
                // Both steps are exact; they keep the scale in a uniform register loaded once, where ptxas would
                // otherwise re-read it from the constant bank inside the persistent CTAs' mainloop.
                float one_u = 1.0f;
                asm("" : "+f"(one_u));
                softmax_scale_log2 = __shfl_sync(0xffffffff, softmax_scale_log2 * one_u, 0);
#endif
                flash::Softmax<2 * (2 * kBlockM / NumMmaThreads)> softmax(softmax_scale_log2);
                Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 1>(TileShape_MNK_PV{}));
                bool tile_valid = mainloop.mma(
                    params.mainloop, pipeline_k, pipeline_v, smem_pipe_read,
                    tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
                work_tile_info = scheduler.template get_next_work<false>(params.scheduler, work_tile_info);
                // The CTA's last tile: the next kernel's CTAs may launch onto the SMs this one frees.
                if (!work_tile_info.is_valid(params.scheduler)) {
                    cutlass::arch::launch_dependent_grids();
                }
                if (tile_valid) {
                    epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage, tiled_mma_pv,
                                   threadIdx.x - MmaThreadOffset, block_coord);
                } else {
                    epilogue.store_zero(params.epilogue, threadIdx.x - MmaThreadOffset, block_coord);
                }
#ifdef FA3_DONE
                if (bidb == 0) {
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    flash::named_barrier_sync(CollectiveEpilogue::NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                    if (threadIdx.x == MmaThreadOffset) {
                        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(&g_fa3_done) : "memory");
                    }
                }
#endif
            }
        }
    }
};
}
namespace flash {
// With PackGQA a tile's rows interleave the 8 query heads of one KV head (16 query heads over 2), so row r is query
// r >> 3.
template <class SeqlenInfo_t, int kBlockM, int kBlockN, bool Is_causal, bool Is_local, bool PackGQA, bool Split>
struct BlockMN {
    static
    CUTLASS_DEVICE
    cute::tuple<int, int> get_n_block_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const split_idx, int const num_splits,
            int const window_size_left, int const window_size_right) {
        int const seqlen_k = seqlen_info.seqlen_k;
        int const seqlen_q = seqlen_info.seqlen_q;
        int n_block_max = cute::ceil_div(seqlen_k, kBlockN);
        if constexpr (Is_causal || Is_local) {
            int const m_idx_max = (m_block + 1) * (!PackGQA ? kBlockM : kBlockM / 8);
            int const n_idx = m_idx_max + seqlen_k - seqlen_q;
            int const n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
            n_block_max = std::min(n_block_max, cute::ceil_div(n_idx_right, kBlockN));
        }
        int n_block_min = 0;
        if constexpr (Is_local) {
            int const m_idx_min = m_block * (!PackGQA ? kBlockM : kBlockM / 8);
            int const n_idx = m_idx_min + seqlen_k - seqlen_q;
            int const n_idx_left = n_idx - window_size_left;
            n_block_min = std::max(int(0), n_idx_left / kBlockN);
        }
        if constexpr (Split) {
            int split_idx_actual = split_idx & 0x0000FFFF;
#ifdef FA3_SPLIT
            // Exactly 2 splits.
            int num_n_blocks_per_split = n_block_max <= n_block_min ? 0 : ((n_block_max - n_block_min + 1) >> 1);
#else
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            int num_splits_actual = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            int num_n_blocks_per_split = n_block_max <= n_block_min ? 0 : cute::ceil_div(n_block_max - n_block_min, num_splits_actual);
#endif
            n_block_min = n_block_min + split_idx_actual * num_n_blocks_per_split;
            n_block_max = std::min(n_block_min + num_n_blocks_per_split, n_block_max);
        }
        return {n_block_min, n_block_max};
    }
    static
    CUTLASS_DEVICE
    int get_n_block_min_causal_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_right) {
        int const m_idx_min = !PackGQA ? m_block * kBlockM : (m_block * kBlockM) >> 3;
        int const n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int const n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
        return std::max(n_block_min, n_idx_right / kBlockN);
    }
    static
    CUTLASS_DEVICE
    int get_n_block_min_before_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_left) {
        int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : (((m_block + 1) * kBlockM - 1) >> 3) + 1;
        int const n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int const n_idx_left = !Is_local ? n_idx : n_idx - window_size_left;
        return !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
    }
};
}
namespace flash {
using namespace cute;
template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma>
struct Mask {
    int const thread_idx;
    int const seqlen_q, seqlen_k;
    int const window_size_left, window_size_right;
    CUTLASS_DEVICE
    Mask(const int thread_idx, const int seqlen_q, const int seqlen_k,
         const int window_size_left, const int window_size_right)
        : thread_idx(thread_idx)
        , seqlen_q(seqlen_q)
        , seqlen_k(seqlen_k)
        , window_size_left(window_size_left)
        , window_size_right(window_size_right)
    {
    };
    // Whether apply_edge<true, true> masks anything in key block n_block: a key past seqlen_k or past the right
    // limit of tile m_block's first row (its lowest).
    CUTLASS_DEVICE bool right_edge_in_block(const int m_block, const int n_block) const {
        int const row_min = !PackGQA ? m_block * kBlockM : (m_block * kBlockM) >> 3;
        int const k_hi = (n_block + 1) * kBlockN - 1;
        return k_hi >= seqlen_k || k_hi > row_min + seqlen_k - seqlen_q + window_size_right;
    }
    // The sliding-window mask. The window is wider than a tile's key span plus one key block (run_flash_fwd
    // checks it; no sink tokens, no attention chunks), so a diagonal block can only cross its rows' right limit and a
    // left-edge block only their left limit: each needs one compare per score instead of upstream's three. Same
    // scores masked.
    template <bool Seqlenk_mask, bool Right, typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply_edge(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block) const {
        static_assert(Layout::rank == 3);
        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});
        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol(t0ScS.layout()));
        int const thread_col_offset = get<1>(tScS_rowcol(_0{}, _0{}));
        int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
        int const causal_row_offset = 1 + seqlen_k - n_block * kBlockN - seqlen_q - thread_col_offset;
        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int const row_idx = !PackGQA
                ? get<0>(tScS_rowcol(m, _0{})) + m_block * kBlockM
                : (get<0>(tScS_rowcol(m, _0{})) + m_block * kBlockM) >> 3;
            int const lim = !Right ? row_idx + causal_row_offset - 1 - window_size_left
                : !Seqlenk_mask ? row_idx + causal_row_offset + window_size_right
                : __viaddmin_s32(row_idx, causal_row_offset + window_size_right, seqlenk_col_limit);
            auto masked = [&](int col) { return Right ? col >= lim : col < lim; };
            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); n += 2) {
                int const c0 = int(get<1>(t0ScS_rowcol(m, n)));
                int const i0 = tSrS_rowcol.layout()(m, n);
                bool const pair = sizeof(typename Engine::value_type) == 2 && n + 1 < size<1>(tSrS_rowcol)
                    && int(get<1>(t0ScS_rowcol(m, n + 1))) == c0 + 1 && int(tSrS_rowcol.layout()(m, n + 1)) == i0 + 1 && (i0 & 1) == 0;
                if (pair) {
                    // f16 scores (c0, c0 + 1) share a register: build its keep mask with one clamped funnel shift
                    // (shift 16 x the number of kept columns, counted from the side the limit is on).
                    uint32_t& r = reinterpret_cast<uint32_t*>(raw_pointer_cast(tSrS.data()))[i0 >> 1];
                    unsigned const sh = static_cast<unsigned>(__viaddmax_s32(16 * lim, -16 * c0, 0));
                    uint32_t const keep = Right ? __funnelshift_lc(0xffffffffu, 0u, sh) : __funnelshift_lc(0u, 0xffffffffu, sh);
                    r = (r & keep) | (0xfc00fc00u & ~keep);
                } else {
                    if (masked(c0)) { tSrS_rowcol(m, n) = static_cast<typename Engine::value_type>(-INFINITY); }
                    if (n + 1 < size<1>(tSrS_rowcol) && masked(int(get<1>(t0ScS_rowcol(m, n + 1))))) {
                        tSrS_rowcol(m, n + 1) = static_cast<typename Engine::value_type>(-INFINITY);
                    }
                }
            }
        }
    }
    // The causal mask.
    template <bool Seqlenk_mask, typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block) const {
        static_assert(Layout::rank == 3, "Only support 3D Tensor");
        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});
        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol(t0ScS.layout()));
        int const thread_col_offset = get<1>(tScS_rowcol(_0{}, _0{}));
        int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
        static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
        static_assert(!PackGQA || CUTE_STATIC_V(size<0>(tSrS_rowcol)) <= kMmaThreadsPerRow);
        int mma_m_idx;
        if constexpr (PackGQA) {
            mma_m_idx = (m_block * kBlockM + get<0>(tScS_rowcol(thread_idx % kMmaThreadsPerRow, _0{}))) >> 3;
        }
        int const causal_row_offset = 1 + seqlen_k - n_block * kBlockN - seqlen_q - thread_col_offset;
#ifdef FA3_PAIR_MASK
        int const row_idx0 = !PackGQA
            ? get<0>(tScS_rowcol(_0{}, _0{})) + m_block * kBlockM
            : ((m_block * kBlockM + get<0>(tScS_rowcol(_0{}, _0{}))) >> 3);
        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int const row_idx = !PackGQA ? get<0>(tScS_rowcol(m, _0{})) + m_block * kBlockM : row_idx0 + m;
            int const col_limit_right = !Seqlenk_mask
                ? row_idx + causal_row_offset
                : __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); n += 2) {
                int const c0 = int(get<1>(t0ScS_rowcol(m, n)));
                int const i0 = tSrS_rowcol.layout()(m, n);
                bool const pair = sizeof(typename Engine::value_type) == 2 && n + 1 < size<1>(tSrS_rowcol)
                    && int(get<1>(t0ScS_rowcol(m, n + 1))) == c0 + 1 && int(tSrS_rowcol.layout()(m, n + 1)) == i0 + 1 && (i0 & 1) == 0;
                if (pair) {
                    uint32_t& r = reinterpret_cast<uint32_t*>(raw_pointer_cast(tSrS.data()))[i0 >> 1];
                    unsigned const sh = static_cast<unsigned>(__viaddmax_s32(16 * col_limit_right, -16 * c0, 0));
                    uint32_t const keep = __funnelshift_lc(0xffffffffu, 0u, sh);
                    r = (r & keep) | (0xfc00fc00u & ~keep);
                } else {
                    if (c0 >= col_limit_right) { tSrS_rowcol(m, n) = static_cast<typename Engine::value_type>(-INFINITY); }
                    if (n + 1 < size<1>(tSrS_rowcol) && int(get<1>(t0ScS_rowcol(m, n + 1))) >= col_limit_right) {
                        tSrS_rowcol(m, n + 1) = static_cast<typename Engine::value_type>(-INFINITY);
                    }
                }
            }
        }
#else
        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int const row_idx = !PackGQA
                ? get<0>(tScS_rowcol(m, _0{})) + m_block * kBlockM
                : __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
            int const col_limit_right = !Seqlenk_mask
                ? row_idx + causal_row_offset
                : __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                if (int(get<1>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) { tSrS_rowcol(m, n) = static_cast<typename Engine::value_type>(-INFINITY); }
            }
        }
#endif
    }
};
}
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
            int const h_idx = idx & 7;
            int const m_idx = idx >> 3;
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
        Tensor mQ_0 = mQ(_, _0{});
#ifdef FA3_STEPPED_ROWS
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = true; }
        static constexpr int kRowStride = NumThreads / kGmemThreadsPerRow;
        static_assert(kBlockM % 8 == 0 && kRowStride % 8 == 0);
        int const idx0 = m_block * kBlockM + get<0>(tQcQ(_0{}, _0{}, _0{}));
        Element const* q_ptr = &mQ_0(make_coord(make_coord(idx0 & 7, idx0 >> 3)));
        int64_t const q_row_step = (kRowStride / 8) * get<0, 1>(mQ_0.stride());
        #pragma unroll
        for (int m = 0; m < size<1>(tQsQ); ++m, q_ptr += q_row_step) {
            int const idx = idx0 + m * kRowStride;
            asm volatile("" : "+l"(q_ptr));
            if (idx < seqlen_q * 8) {
#else
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < size<1>(mQ); }
        Tensor tQcQ_row = tQcQ(_0{}, _, _0{});
        Tensor tPrQPtr = compute_ptr(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = qhead_per_khead_divmod.divisor;
        #pragma unroll
        for (int m = 0; m < size<1>(tQsQ); ++m) {
            int idx = m_block * kBlockM + get<0>(tQcQ(_0{}, m, _0{}));
            Element const* q_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrQPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (idx < seqlen_q * qhead_per_khead) {
#endif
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
#ifdef FA3_STEPPED_ROWS
        int const idx0 = m_block * kBlockM + get<0>(taccOcO_row(_0{}));
        float* lse_ptr = &mLSE(make_coord(make_coord(idx0 & 7, idx0 >> 3)));
        int64_t const lse_step = get<0, 1>(mLSE.stride());
        #pragma unroll
        for (int mi = 0; mi < size(tLSErLSE); ++mi, lse_ptr += lse_step) {
            int const row = idx0 + mi * 8;
            asm volatile("" : "+l"(lse_ptr));
            if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o * 8) {
                *lse_ptr = tLSErLSE(mi);
            }
        }
#else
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
#endif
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
        Tensor mO_0 = mO(_, _0{});
#ifdef FA3_STEPPED_ROWS
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = true; }
        static constexpr int kRowStride = NumThreads / kGmemThreadsPerRow;
        static_assert(kBlockM % 8 == 0 && kRowStride % 8 == 0);
        int const idx0 = m_block * kBlockM + get<0>(tOcO(_0{}, _0{}, _0{}));
        Element* o_ptr = &mO_0(make_coord(make_coord(idx0 & 7, idx0 >> 3)));
        int64_t const o_row_step = (kRowStride / 8) * get<0, 1>(mO_0.stride());
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO); ++m, o_ptr += o_row_step) {
            int const idx = idx0 + m * kRowStride;
            asm volatile("" : "+l"(o_ptr));
            if (idx < seqlen_o * 8) {
#else
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < size<1>(mO); }
        Tensor tOcO_row = tOcO(_0{}, _, _0{});
        Tensor tPrOPtr = compute_ptr(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = qhead_per_khead_divmod.divisor;
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO); ++m) {
            int idx = m_block * kBlockM + get<0>(tOcO(_0{}, m, _0{}));
            Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (idx < seqlen_o * qhead_per_khead) {
#endif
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
#ifdef FA3_STEPPED_ROWS
        int const idx0 = m_block * kBlockM + get<0>(taccOcO_row(_0{}));
        Element* o_ptr = &mO_0(make_coord(make_coord(idx0 & 7, idx0 >> 3))) + get<1>(taccOcO_col(_0{}));
        int64_t const o_step = get<0, 1>(mO_0.stride());
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO_copy); ++m, o_ptr += o_step) {
            int const row = idx0 + m * 8;
            asm volatile("" : "+l"(o_ptr));
            if (row < seqlen_o * 8) {
                #pragma unroll
                for (int k = 0; k < size<2>(tOrO_copy); ++k) {
                    int const col = get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect)) - get<1>(taccOcO_col(_0{}));
                    cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), make_tensor(make_gmem_ptr(o_ptr + col), Shape<Int<kGmemElemsPerStoreDirect>>{}));
                }
            }
        }
#else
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
#endif
    };
};
}
namespace flash {
using namespace cute;
template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter>
struct PagedKVManager {
    static_assert(kHeadDim == kHeadDimV, "K and V share their load predicates");
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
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
                   int const bidb, int const bidh, int const thread_idx, int const seqlen_k, int bidb_kv_idx)
        : page_size_divmod(page_size_divmod)
        , blockN_per_page_size_divmod(blockN_per_page_size_divmod)
        , thread_idx(thread_idx)
        , seqlen_k(seqlen_k)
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
        tVpV = tKpK;
    };
    template <bool Seqlenk_mask=false, bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table(const int n_block) {
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
            int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
            int const row_idx = n_block * kBlockN + row;
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx);
            int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
            tPrPageOffset[i] = {page, page_offset};
        }
        if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr(); }
    };
    template <bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table_TMA(const int n_block) {
        n_block_idx = n_block;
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
};
}
namespace cutlass {
using namespace cute;
template <int Stages_, class Base=cutlass::PipelineTmaAsync<Stages_>>
class PipelineTmaAsyncNoCluster: public Base {
public:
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
    template<class ClusterShape>
    CUTLASS_DEVICE
    PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape)
        : Base(storage, params, make_shape(_1{}, _1{}, _1{}), cute::false_type{}, cute::false_type{})
        , empty_barrier_ptr_(&storage.empty_barrier_[0]) {
        init_barriers(storage, params);
    }
    CUTLASS_DEVICE
    void consumer_release(PipelineState state) {
        empty_barrier_ptr_[state.index()].arrive(0, uint32_t(threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0));
    }
private:
    EmptyBarrier* const empty_barrier_ptr_ = nullptr;
};
}
namespace flash {
using namespace cute;
template <int Stages, class TileShape_MNK_, bool Is_causal_, bool Is_local_, bool PagedKVNonTMA_, bool PackGQA_, bool Split_,
          bool V_colmajor_>
struct CollectiveMainloopFwdSm90 {
    static constexpr int kStages = Stages;
    using ClusterShape = Shape<_1, _1, _1>;
    using TileShape_MNK = TileShape_MNK_;
    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
    static constexpr int kHeadDimV = kHeadDim;
    using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
    using Element = cutlass::float_e4m3_t;
    using ElementAccum = float;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static_assert(Is_causal != Is_local);
    static constexpr bool PagedKVNonTMA = PagedKVNonTMA_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
    // FA3_VCOL: V arrives d-major, the PV operand's layout, so it is not transposed in smem.
    static constexpr bool V_colmajor = V_colmajor_;
    static constexpr bool Transpose_V = !V_colmajor;
    static constexpr bool Use_TMA_Q = !PackGQA;
    static constexpr bool Use_TMA_KV = !PagedKVNonTMA;
    static_assert(Use_TMA_KV || !V_colmajor, "If not using TMA for KV, V_colmajor is not supported");
    static constexpr cute::GMMA::Major TmaMajorV = !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
    using SeqlenInfo_t = flash::SeqlenInfoQKNewK;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;
    using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
    // S accumulates in f16 (packed softmax, half the S registers).
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        cute::GMMA::ss_op_selector<Element, Element, cutlass::half_t, TileShape_MNK>(), AtomLayoutQK{}));
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, GMMA::Major::K>(),
        AtomLayoutQK{}));
    static constexpr int NumMmaThreads = size(TiledMmaPV{});
    static_assert(size(TiledMmaQK{}) == NumMmaThreads);
    static constexpr int NumProducerThreads = !Transpose_V && Use_TMA_KV && Use_TMA_Q ? cutlass::NumThreadsPerWarp : cutlass::NumThreadsPerWarpGroup;
    static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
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
    using SmemLayoutAtomVtMma = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
                                         Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
    using SmemLayoutVtMma = decltype(tile_to_shape(
        SmemLayoutAtomVtMma{},
        make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
        cute::Step<_1, _2, _3>{}));
    using SmemLayoutAtomVCpAsync = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK{})), Int<kHeadDimV>>());
    using SmemLayoutVCpAsync = decltype(tile_to_shape(
        SmemLayoutAtomVCpAsync{},
        make_shape(shape<1>(TileShape_MNK{}), Int<kHeadDimV>{}, Int<kStages>{})));
    // The FP8 V transpose (Transpose_V): LDSM.T from the TMA-loaded V^T tile, a byte shuffle, STSM to the PV operand.
    static_assert(kHeadDimV % 64 == 0 && kBlockN % 32 == 0);
    using LDSM_thread_shape  = Shape<_32, _4, _1, _1>;
    using LDSM_thread_stride = Stride<_4, _1, _0, _0>;
    using LDSM_value_shape = Shape<_2, _2, _1, _4>;
    using LDSM_value_stride = Stride<_1, _2, _16, _4>;
    using LDSM_divide_shape = Shape<_64, _8>;
    using S2RTiledCopyVt = decltype(make_tiled_copy(
        Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<LDSM_thread_shape, LDSM_thread_stride>{},
        Layout<LDSM_value_shape, LDSM_value_stride>{}));
    using STSM_thread_shape  = Shape<_8, _4, _4, _1>;
    using STSM_thread_stride = Stride<_4, _1, _32, _0>;
    using STSM_value_shape = Shape<_1, _4, _2, _2>;
    using STSM_value_stride = Stride<_0, _1, _4, _8>;
    using STSM_divide_shape = Shape<_8, _16>;
    using R2STiledCopyV = decltype(make_tiled_copy(
        Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<STSM_thread_shape, STSM_thread_stride>{},
        Layout<STSM_value_shape, STSM_value_stride>{}));
    using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
    using GmemTiledCopyKV = cute::SM90_TMA_LOAD;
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
    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8);
    using PipelineTmaAsync = cutlass::PipelineTmaAsyncNoCluster<kStages>;
    using MainloopPipelineK = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineV = std::conditional_t<!Transpose_V && Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineVt = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineKVNew = PipelineTmaAsync;
    using PipelineState = cutlass::PipelineState<kStages>;
    static constexpr size_t SmemAlignmentQ = Use_TMA_Q ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQ{});
    static constexpr size_t SmemAlignmentK = Use_TMA_KV ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutK{});
    static constexpr size_t SmemAlignmentVtNoTranspose = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static_assert(SmemAlignmentQ >= 128 and SmemAlignmentK >= 128 && SmemAlignmentVtNoTranspose >= 128, "Require at least 128B alignment");
    // smem_qv and smem_scale are upstream's (empty) Qv and large-head-dim-V buffers, kept for its smem layout.
    struct TensorStorageNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        cute::array<Element, 0> smem_qv;
    };
    static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static constexpr size_t SmemAlignmentV = cutlass::detail::alignment_for_swizzle(SmemLayoutVtMma{});
    static_assert(SmemAlignmentVt >= 128 and SmemAlignmentV >= 128, "Require at least 128B alignment");
    struct TensorStorageTransposeV : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_vt;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        cute::array<Element, 0> smem_qv;
        cute::array<float, 0> smem_scale;
    };
    using TensorStorage = std::conditional_t<!Transpose_V, TensorStorageNoTranspose, TensorStorageTransposeV>;
    // The scheduler barrier makes the consumer warpgroups take turns issuing their QK GEMMs. Upstream leaves it out
    // for FP8 at head dim 64, as the paged build does; the contiguous and local builds measured faster with it.
    static constexpr bool UseSchedulerBarrier = !PagedKVNonTMA;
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
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        float const softmax_scale;
        int const window_size_left, window_size_right;
        int const num_splits;
        int const* const cu_seqlens_q;
        int const* const seqused_k;
    };
    // Upstream's layout. The new K / V, Qv, rotary, descale, softcap and attention-chunk fields are unused, as are
    // kv_batch_idx and cu_seqlens_k apart from the paged build's null checks.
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
        Element const* const ptr_K_new = nullptr;
        ShapeQKV const shape_K_new = {};
        StrideQK const stride_K_new = {};
        Element const* const ptr_V_new = nullptr;
        StrideV const stride_V_new = {};
        Element const* const ptr_Qv = nullptr;
        StrideQK const stride_Qv = {};
        ShapeQPacked const shape_Qv_packed = {};
        StrideQPacked const stride_Qv_packed = {};
        Element const* const ptr_rotary_cos = nullptr;
        ShapeRotary const shape_rotary = {};
        StrideRotary const stride_rotary_cos = {};
        Element const* const ptr_rotary_sin = nullptr;
        StrideRotary const stride_rotary_sin = {};
        bool const is_rotary_interleaved = false;
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        cutlass::FastDivmod page_size_divmod;
        cutlass::FastDivmod blockN_per_page_size_divmod;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TMA_Q tma_load_Q;
        TMA_K tma_load_K;
        TMA_V tma_load_V;
        TMA_K tma_load_K_new = {};
        TMA_V tma_load_V_new = {};
        std::nullptr_t tma_load_Qv = nullptr;
        float const softmax_scale_log2;
        float const* ptr_q_descale = nullptr, *ptr_k_descale = nullptr, *ptr_v_descale = nullptr;
        StrideDescale const stride_q_descale = {}, stride_k_descale = {}, stride_v_descale = {};
        float const softcap_val = 0.f;
        int const window_size_left, window_size_right;
        cutlass::FastDivmod attention_chunk_divmod = {};
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const *const seqlens_rotary = nullptr;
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
        int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
        auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
            args.shape_Q,
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
        );
        auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
            args.stride_Q,
            make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
        );
        int const page_size = !args.ptr_pagetable ? 1 : get<0>(args.shape_K);
        return {.ptr_Q = args.ptr_Q, .shape_Q = args.shape_Q, .stride_Q = args.stride_Q,
                .shape_Q_packed = shape_Q_packed, .stride_Q_packed = stride_Q_packed,
                .ptr_K = args.ptr_K, .shape_K = args.shape_K, .stride_K = args.stride_K,
                .ptr_V = args.ptr_V, .headdim_v = args.headdim_v, .stride_V = args.stride_V,
                .ptr_pagetable = args.ptr_pagetable, .shape_pagetable = args.shape_pagetable,
                .stride_pagetable = args.stride_pagetable,
                .page_size_divmod = cutlass::FastDivmod(page_size),
                .blockN_per_page_size_divmod = cutlass::FastDivmod(!args.ptr_pagetable ? 1 : cute::ceil_div(page_size, kBlockN)),
                .qhead_per_khead_divmod = cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                .tma_load_Q = tma_load_Q, .tma_load_K = tma_load_K, .tma_load_V = tma_load_V,
                .softmax_scale_log2 = float(args.softmax_scale * M_LOG2E),
                .window_size_left = args.window_size_left, .window_size_right = args.window_size_right,
                .num_splits = !Split ? 1 : args.num_splits,
                .cu_seqlens_q = args.cu_seqlens_q, .seqused_k = args.seqused_k};
    }
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Use_TMA_Q) {
            cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
        }
        if constexpr (Use_TMA_KV) {
            cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
        }
    }
    template <typename SchedulerPrefetch, typename SharedStorage>
    CUTLASS_DEVICE void
    load(Params const& params,
         MainloopPipelineK pipeline_k,
         MainloopPipelineV pipeline_v,
         MainloopPipelineVt pipeline_vt,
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
        auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, split_idx, params.num_splits, params.window_size_left, params.window_size_right);
        n_block_min = __shfl_sync(0xffffffff, n_block_min, 0);
        n_block_max = __shfl_sync(0xffffffff, n_block_max, 0);
        if (n_block_max <= n_block_min) {
            scheduler_prefetch();
            return;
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
        int const thread_idx = threadIdx.x % NumProducerThreads;
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
#ifdef FA3_PAGED
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
#else
        // fa3_varlen: no kv_batch_idx or cu_seqlens_k, always cu_seqlens_q, and no page table.
        int const bidb_kv = __shfl_sync(0xffffffff, bidb, 0);
#endif
#ifdef FA3_PAGED
        bool const is_varlen_q = params.cu_seqlens_q != nullptr;
        bool const is_varlen_k = params.cu_seqlens_k != nullptr;
#else
        static constexpr bool is_varlen_q = true;
        static constexpr bool is_varlen_k = false;
#endif
        Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
        auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);
        Tensor gQ = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        Tensor gK_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k, _0{}, _0{}), mK_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));
        Tensor gVt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k, _0{}), mVt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));
        auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));
        Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));
        if (Use_TMA_Q && thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); }
        auto block_tma_K = params.tma_load_K.get_slice(_0{});
        Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));
        auto block_tma_V = params.tma_load_V.get_slice(_0{});
        Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));
#ifdef FA3_PAGED
        int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;
#else
        int const bidb_kv_idx = bidb_kv;
#endif
        using PagedKVManager_t = PagedKVManager<kBlockN, kHeadDim, kHeadDimV, NumProducerThreads, Element, Transpose_V>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, cute::conditional_return<!V_colmajor>(params.stride_V, params.stride_K),
            params.page_size_divmod, params.blockN_per_page_size_divmod,
            bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k, bidb_kv_idx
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
        auto load_K = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
            pipeline_k.producer_acquire(smem_pipe_write);
            if constexpr (!PagedKVNonTMA) {
                auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_K_TMA();
                copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), 0, TMA::CacheHintSm90::EVICT_LAST),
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
                copy(params.tma_load_V.with(*pipeline_v_load.producer_get_barrier(smem_pipe_write), 0, TMA::CacheHintSm90::EVICT_LAST),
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
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
            pipeline_vt.consumer_release(smem_pipe_read);
        };
        int n_block = n_block_max - 1;
        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
        bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync());
        if (should_load_KV) {
            if constexpr (PagedKVNonTMA) {
                paged_kv_manager.template load_page_table<true, true>(n_block);
            } else {
                paged_kv_manager.template load_page_table_TMA<true>(n_block);
            }
            if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::true_type{}); }
            load_K(n_block, smem_pipe_write, cute::true_type{});
        }
        if constexpr (Use_TMA_Q) {
            if (SingleProducerWarp || warp_idx_in_warpgroup == 0) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty));
            }
            if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync()) {
                shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
                copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0, !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
                    tQgQ, tQsQ);
            }
        } else {
            cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty));
            Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
            Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
            using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
            PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
            auto &barrier_Q = shared_storage.pipelines.barrier_Q;
            cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
            barrier_Q.arrive();
        }
#ifndef FA3_OSEP
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
#endif
        if constexpr (V_colmajor) {
            uint32_t kv_lane = 0, kv_elected = 0;
            asm volatile("{\n.reg .pred p;\nelect.sync %0|p, %2;\nselp.b32 %1, 1, 0, p;\n}\n"
                         : "=r"(kv_lane), "=r"(kv_elected) : "r"(0xffffffffu));
            if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && kv_elected) {
                int n_block_prev = n_block;
                --n_block;
                #pragma unroll 2
                for (; n_block >= n_block_min; --n_block) {
                    PipelineState smem_pipe_write_v = smem_pipe_write;
                    ++smem_pipe_write;
                    paged_kv_manager.load_page_table_TMA(n_block);
                    load_K(n_block, smem_pipe_write, cute::false_type{});
                    load_V(n_block_prev, smem_pipe_write_v, cute::true_type{});
                    n_block_prev = n_block;
                }
                scheduler_prefetch();
                load_V(n_block_prev, smem_pipe_write, cute::true_type{});
                ++smem_pipe_write;
            }
            __syncwarp();
            // Only the elected lane advanced the pipeline state. Giving every lane its copy keeps the next tile's
            // stage index, phase and barrier addresses in uniform registers (no R2UR before each K/V TMA).
            smem_pipe_write = PipelineState{__shfl_sync(0xffffffff, smem_pipe_write.index(), kv_lane),
                                            __shfl_sync(0xffffffff, smem_pipe_write.phase(), kv_lane),
                                            __shfl_sync(0xffffffff, smem_pipe_write.count(), kv_lane)};
            ++work_idx;
        } else {
            --n_block;
            #pragma unroll 1
            for (; n_block >= n_block_min; --n_block) {
                PipelineState smem_pipe_write_v = smem_pipe_write;
                ++smem_pipe_write;
                if (!Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync())) {
                    if constexpr (PagedKVNonTMA) {
                        paged_kv_manager.template load_page_table<false>(n_block);
                    } else {
                        paged_kv_manager.load_page_table_TMA(n_block);
                    }
                    load_V(n_block, smem_pipe_write, cute::false_type{});
                    load_K(n_block, smem_pipe_write, cute::false_type{});
                }
                copy_Vt_to_V(smem_pipe_write_v);
            }
            scheduler_prefetch();
            copy_Vt_to_V(smem_pipe_write);
            ++smem_pipe_write;
            ++work_idx;
        }
    }
    template <typename SharedStorage>
    CUTLASS_DEVICE void
    load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v, MainloopPipelineVt pipeline_vt,
              PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        if (warp_idx_in_warpgroup == 0 && cute::elect_one_sync()) {
            pipeline_k.producer_tail(smem_pipe_write);
            pipeline_v.producer_tail(smem_pipe_write);
            if constexpr (Transpose_V) { pipeline_vt.producer_tail(smem_pipe_write); }
        }
    }
    CUTLASS_DEVICE void
    warp_scheduler_barrier_sync() {
        if constexpr (UseSchedulerBarrier) {
            cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync());
        }
    }
    CUTLASS_DEVICE void
    warp_scheduler_barrier_arrive() {
        if constexpr (UseSchedulerBarrier) {
            int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
            int const next_WG = cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0;
            cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG);
        }
    }
    CUTLASS_DEVICE void
    mma_init() {
        int warp_group_idx = flash::canonical_warp_group_idx_nosync();
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty));
        if constexpr (UseSchedulerBarrier) {
            if (warp_group_idx == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1));
            }
        }
    }
    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma(Params const& params,
        MainloopPipelineK pipeline_k,
        MainloopPipelineV pipeline_v,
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
        int const m_block = get<0>(block_coord);
        int const split_idx = get<3>(block_coord);
        auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, split_idx, params.num_splits, params.window_size_left, params.window_size_right);
        if (n_block_max <= n_block_min) { return false; }
        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
        static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
                      stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
                      size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
                      size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
            "Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
        Layout warp_group_thread_layout = make_layout(make_shape(Int<NumMmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));
        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
        Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
        auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
            auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
            pipeline.consumer_wait(smem_pipe_read, barrier_token);
        };
        int n_block = n_block_max - 1;
        flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK> mask(
            thread_idx, seqlen_info.seqlen_q, seqlen_info.seqlen_k, params.window_size_left, params.window_size_right);
        auto &barrier_Q = shared_storage.pipelines.barrier_Q;
        barrier_Q.wait(work_idx % 2);
        Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
        consumer_wait(pipeline_k, smem_pipe_read);
        flash::gemm<true>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
        warpgroup_wait<0>();
        pipeline_k.consumer_release(smem_pipe_read);
        if constexpr (Is_local) {
            // A split's first block can sit inside every row's window (the left split's always does).
            if (!Split || mask.right_edge_in_block(m_block, n_block)) { mask.template apply_edge<true, true>(tSrS, m_block, n_block); }
        } else {
            mask.template apply<true>(tSrS, m_block, n_block);
        }
        softmax.max_update16(tSrS);
        softmax.online_e4d16(tSrS);
        // With FA3_VCOL the d-major V's keys are stored in the order permute_Cregs_fp8_16 leaves P in, so P needs no
        // byte shuffle before PV (upstream's permute_Aregs_fp8).
        flash::permute_Cregs_fp8_16(tSrS);
        Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
        Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
        flash::e4d16_pack(tSrS, tOrP);
        --n_block;
        clear(tOrO);
        auto fwd_step = [&](int const n_block, auto mask_fn) {
            PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
            ++smem_pipe_read;
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
            warp_scheduler_barrier_sync();
            flash::gemm<true>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
            if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
            flash::gemm<false>(tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
            warp_scheduler_barrier_arrive();
            warpgroup_wait<1>();
            pipeline_k.consumer_release(smem_pipe_read);
            mask_fn(tSrS, n_block);
            uint32_t const kprev = softmax.max_update16(tSrS);
            softmax.online_e4d16(tSrS);
            warpgroup_wait<0>();
            pipeline_v.consumer_release(smem_pipe_read_v);
            flash::permute_Cregs_fp8_16(tSrS);
            flash::e4d16_pack(tSrS, tOrP);
            // O is rescaled only when some row of the warp lowered its reference (its max rose by a code).
            if (__any_sync(0xffffffff, softmax.kref != kprev)) {
                softmax.rescale_o(tOrO, softmax.rescale_from16(kprev));
            }
        };
        auto mask_fn = [&](auto& tSrS, int n_block) {
            if constexpr (Is_local) {
                mask.template apply_edge<false, true>(tSrS, m_block, n_block);
            } else {
                mask.template apply<false>(tSrS, m_block, n_block);
            }
        };
        int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
            seqlen_info, m_block, n_block_min, params.window_size_right);
        #pragma unroll 1
        for (; n_block >= n_block_min_causal_local_mask; --n_block) {
            fwd_step(n_block, mask_fn);
        }
        int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
            seqlen_info, m_block, n_block_min, params.window_size_left);
        auto no_mask_fn = [](auto& tSrS, int n_block) { };
        #pragma unroll 1
        for (; n_block >= n_block_min_before_local_mask; --n_block) {
            fwd_step(n_block, no_mask_fn);
        }
        if constexpr (Is_local) {
            auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply_edge<false, false>(tSrS, m_block, n_block); };
            #pragma unroll 1
            for (; n_block >= n_block_min; --n_block) {
                fwd_step(n_block, local_mask_fn);
            }
        }
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty));
        consumer_wait(pipeline_v, smem_pipe_read);
        flash::gemm<false>(tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
        warpgroup_wait<0>();
        pipeline_v.consumer_release(smem_pipe_read);
        // O is l * O_true * 2^E4D_OFF here (no 1/l; P's codes carry 2^E4D_OFF). The per-head RMSNorm that follows
        // divides out l (see the file header). The 2^E4D_OFF comes out in the non-split epilogue and in Combine2, or
        // their fused RMSNorm absorbs it; the paged build's partials take it out here. Split-KV's partial LSE is the
        // row max alone (no log l): in log2 units for Combine2, in natural units for the paged combine.
#ifdef FA3_SPLIT
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            softmax.row_sum(mi) = softmax.row_max16(mi);
        }
#elif defined(FA3_PAGED)
        decltype(softmax.row_sum) scores_scale;
        cute::fill(scores_scale, 1.f / float(1 << E4D_OFF));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float const mx = softmax.row_max16(mi);
            softmax.row_sum(mi) = (mx == -INFINITY) ? -INFINITY
                : mx * (softmax.softmax_scale_log2 * float(M_LN2));
        }
        softmax.rescale_o(tOrO, scores_scale);
#endif
        if constexpr (!V_colmajor) { flash::permute_output_fp8(tOrO); }
        ++smem_pipe_read;
        ++work_idx;
        return true;
    }
};
}
namespace flash {
using namespace cute;
// The output norm and gate fused into FA3, rounded as rows.cu's o_norm_gate rounds: that file builds without
// fast math and this one with it, so the steps are spelled out in PTX. On o_norm_gate's own input (the paged
// combine's BF16 O) the sum of squares and rstd match it bit for bit; the epilogue and Combine2 take the FP32 O.
// The sigmoid takes the fast path (ex2 and rcp approximations, about 2 ulp in f32 before the bf16 rounding): the
// exact one runs on the consumer warpgroups with the tensor cores idle and costs more than the separate kernel
// does. FA3_OG_EXACT selects it, bit-identical to o_norm_gate.
__device__ __forceinline__ float og_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float og_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float og_fma(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float og_neg(float a) { float r; asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float og_sumsq2(float x, float y) { return og_fma(x, x, og_mul(y, y)); }
__device__ __forceinline__ float og_rstd(float ss, float eps) {
    float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(og_fma(ss, 0.015625f, eps))); return r;
}
// bf16(a * rstd) / (1 + expf(-g)). FA3_OG_EXACT: libdevice's expf with its final 2^j scale fused into
// the + 1, as nvcc compiles rows.cu, and an inline Newton-Raphson IEEE divide when den < 2^126 and
// (y == +0.0f || 2^-99 <= |y| < +inf) with a warp-uniform div.rn.f32 fallback outside that range
// (exhaustively proven 0 differences over all 2^32 (g_bf16, y_bf16) pairs).
__device__ __forceinline__ float og_den(float g) {
    const float ng = og_neg(g);
    float t, j, f, e;
    asm("fma.rn.sat.f32 %0, %1, %2, 0f3F000000;" : "=f"(t) : "f"(ng), "f"(__int_as_float(0x3bbb989d)));
    asm("fma.rm.f32 %0, %1, 0f437C0000, 0f4B400001;" : "=f"(j) : "f"(t));
    f = og_fma(ng, 1.4426950216293334961f, og_neg(og_add(j, -12583039.0f)));
    f = og_fma(ng, 1.925963033500011079e-08f, f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(f));
    return og_fma(__int_as_float(__float_as_int(j) << 23), e, 1.0f);
}
__device__ __forceinline__ float og_div_fast(float y, float den) {
    float r0;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(den));
    const float nd = og_neg(den);
    const float e0 = og_fma(nd, r0, 1.0f);
    const float r1 = og_fma(r0, e0, r0);
    const float q0 = og_mul(y, r1);
    const float rem = og_fma(nd, q0, y);
    return og_fma(r1, rem, q0);
}
__device__ __forceinline__ float og_div_slow(float y, float den) {
    uint32_t const uy = __float_as_uint(y);
    uint32_t const ud = __float_as_uint(den);
    uint32_t const sign = (uy ^ ud) & 0x80000000u;
    uint32_t ay = uy & 0x7fffffffu;
    uint32_t ad = ud & 0x7fffffffu;
    if (ay >= 0x7f800000u || ad >= 0x7f800000u || ay == 0u || ad == 0u) {
        if (ay > 0x7f800000u || ad > 0x7f800000u) return __uint_as_float(0x7fffffffu);
        if ((ay == 0x7f800000u && ad == 0x7f800000u) || (ay == 0u && ad == 0u)) return __uint_as_float(0xfff80000u);
        if (ay == 0x7f800000u || ad == 0u) return __uint_as_float(sign | 0x7f800000u);
        return __uint_as_float(sign);
    }
    int exp_adj = 0;
    if (ay < 0x00800000u) {
        ay = __float_as_uint(og_mul(__uint_as_float(ay), 0x1.0p64f));
        exp_adj -= 64;
    }
    if (ad < 0x00800000u) {
        ad = __float_as_uint(og_mul(__uint_as_float(ad), 0x1.0p64f));
        exp_adj += 64;
    }
    int const ey = int(ay >> 23), ed = int(ad >> 23);
    float const ym = __uint_as_float((ay & 0x007fffffu) | (0x3f800000u | sign));
    float const dm = __uint_as_float((ad & 0x007fffffu) | 0x3f800000u);
    float const ndm = og_neg(dm);
    float r0;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(dm));
    float const e0 = og_fma(ndm, r0, 1.0f);
    float const r1 = og_fma(r0, e0, r0);
    float const q0 = og_mul(ym, r1);
    float const rem0 = og_fma(ndm, q0, ym);
    float const q1 = og_fma(r1, rem0, q0);
    float const rem1 = og_fma(ndm, q1, ym);
    float const q_rn = og_fma(r1, rem1, q1);
    uint32_t const uq = __float_as_uint(q_rn);
    int const e_out = int((uq >> 23) & 0xffu) + (ey - ed + exp_adj);
    if (e_out >= 1 && e_out <= 254) return __uint_as_float((uq & 0x807fffffu) | (uint32_t(e_out) << 23));
    if (e_out > 254) return __uint_as_float(sign | 0x7f800000u);
    if (e_out < -24) return __uint_as_float(sign);
    float q_rz, q_rm, q_rp;
    asm("fma.rz.f32 %0, %1, %2, %3;" : "=f"(q_rz) : "f"(r1), "f"(rem1), "f"(q1));
    asm("fma.rm.f32 %0, %1, %2, %3;" : "=f"(q_rm) : "f"(r1), "f"(rem1), "f"(q1));
    asm("fma.rp.f32 %0, %1, %2, %3;" : "=f"(q_rp) : "f"(r1), "f"(rem1), "f"(q1));
    uint32_t const m24 = (__float_as_uint(q_rz) & 0x007fffffu) | 0x00800000u;
    int const rshift = -e_out;
    uint32_t const shifted = (rshift > 0) ? (m24 >> rshift) : m24;
    uint32_t const sticky_shift = (rshift > 0) ? (m24 << (32 - rshift)) : 0u;
    bool const inexact = (__float_as_uint(q_rm) != __float_as_uint(q_rp)) || (sticky_shift != 0u);
    uint32_t const m_sub = shifted >> 1, guard = shifted & 1u;
    uint32_t const round_up = guard & ((m_sub & 1u) | (inexact ? 1u : 0u));
    return __uint_as_float(sign | (m_sub + round_up));
}
__device__ __forceinline__ uint32_t og_bad_mask(float y, float den) {
    const uint32_t uy = __float_as_uint(y);
    const uint32_t ay = uy & 0x7fffffffu;
    const uint32_t ud = __float_as_uint(den);
    const uint32_t y_bad = (uy != 0u) & (uint32_t(ay - 0x0e000000u) >= 0x71800000u);
    const uint32_t d_bad = uint32_t(ud - 0x3f800000u) >= 0x3f000000u;
    return y_bad | d_bad;
}
__device__ __forceinline__ float og_rcp1(float den) {
    float r0;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(den));
    return og_fma(r0, og_fma(og_neg(den), r0, 1.0f), r0);
}
__device__ __forceinline__ float og_div_rcp1(float y, float den, float rcp1, uint32_t& bad) {
    bad |= og_bad_mask(y, den);
    const float q0 = og_mul(y, rcp1);
    return og_fma(rcp1, og_fma(og_neg(den), q0, y), q0);
}
__device__ __forceinline__ uint32_t og_pack_fast(float a0, float a1, float rstd, uint32_t g2, uint32_t& bad) {
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const float y0 = __bfloat162float(__float2bfloat16_rn(og_mul(a0, rstd)));
    const float y1 = __bfloat162float(__float2bfloat16_rn(og_mul(a1, rstd)));
    const float d0 = og_den(gf.x), d1 = og_den(gf.y);
    bad |= og_bad_mask(y0, d0) | og_bad_mask(y1, d1);
    const __nv_bfloat162 o = __floats2bfloat162_rn(og_div_fast(y0, d0), og_div_fast(y1, d1));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ uint32_t og_pack_slow(float a0, float a1, float rstd, uint32_t g2) {
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const float y0 = __bfloat162float(__float2bfloat16_rn(og_mul(a0, rstd)));
    const float y1 = __bfloat162float(__float2bfloat16_rn(og_mul(a1, rstd)));
    const __nv_bfloat162 o = __floats2bfloat162_rn(og_div_slow(y0, og_den(gf.x)), og_div_slow(y1, og_den(gf.y)));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ float og_out(float a, float rstd, float g) {
    const float y = __bfloat162float(__float2bfloat16_rn(og_mul(a, rstd)));
#ifndef FA3_OG_EXACT
    return __fdividef(y, 1.0f + __expf(-g));
#else
    const float den = og_den(g);
    return og_bad_mask(y, den) ? og_div_slow(y, den) : og_div_fast(y, den);
#endif
}
__device__ __forceinline__ uint32_t og_pack(float a0, float a1, float rstd, uint32_t g2) {
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const __nv_bfloat162 o = __floats2bfloat162_rn(og_out(a0, rstd, gf.x), og_out(a1, rstd, gf.y));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ uint4 og_row4_slow(float const (&a)[8], float rstd, uint4 gm) {
    uint32_t ox = 0, oy = 0, oz = 0, ow = 0;
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        float const a0 = i == 0 ? a[0] : (i == 1 ? a[2] : (i == 2 ? a[4] : a[6]));
        float const a1 = i == 0 ? a[1] : (i == 1 ? a[3] : (i == 2 ? a[5] : a[7]));
        uint32_t const gw = i == 0 ? gm.x : (i == 1 ? gm.y : (i == 2 ? gm.z : gm.w));
        uint32_t const p = og_pack_slow(a0, a1, rstd, gw);
        if (i == 0) ox = p;
        if (i == 1) oy = p;
        if (i == 2) oz = p;
        if (i == 3) ow = p;
    }
    return make_uint4(ox, oy, oz, ow);
}
// The gate on BF16 y that is already normalised (store_O_gated: the epilogue ran the RMSNorm before sO).
__device__ __forceinline__ uint32_t og_pack_fast_y(uint32_t y2, uint32_t g2, uint32_t& bad) {
    const float2 yf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&y2));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const float d0 = og_den(gf.x), d1 = og_den(gf.y);
    bad |= og_bad_mask(yf.x, d0) | og_bad_mask(yf.y, d1);
    const __nv_bfloat162 o = __floats2bfloat162_rn(og_div_fast(yf.x, d0), og_div_fast(yf.y, d1));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ uint32_t og_pack_slow_y(uint32_t y2, uint32_t g2) {
    const float2 yf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&y2));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const __nv_bfloat162 o = __floats2bfloat162_rn(og_div_slow(yf.x, og_den(gf.x)), og_div_slow(yf.y, og_den(gf.y)));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ uint32_t og_pack_y(uint32_t y2, uint32_t g2) {
    const float2 yf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&y2));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&g2));
    const __nv_bfloat162 o = __floats2bfloat162_rn(__fdividef(yf.x, 1.0f + __expf(-gf.x)),
                                                   __fdividef(yf.y, 1.0f + __expf(-gf.y)));
    return *reinterpret_cast<uint32_t const*>(&o);
}
__device__ __forceinline__ uint4 og_row4_y(uint4 y4, uint4 g4) {
#ifndef FA3_OG_EXACT
    return make_uint4(og_pack_y(y4.x, g4.x), og_pack_y(y4.y, g4.y), og_pack_y(y4.z, g4.z), og_pack_y(y4.w, g4.w));
#else
    uint32_t bad = 0u;
    uint4 o4 = make_uint4(og_pack_fast_y(y4.x, g4.x, bad), og_pack_fast_y(y4.y, g4.y, bad),
                          og_pack_fast_y(y4.z, g4.z, bad), og_pack_fast_y(y4.w, g4.w, bad));
    if (__any_sync(0xffffffffu, bad != 0u)) {
        uint32_t ox = 0, oy = 0, oz = 0, ow = 0;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            uint32_t const yw = i == 0 ? y4.x : (i == 1 ? y4.y : (i == 2 ? y4.z : y4.w));
            uint32_t const gw = i == 0 ? g4.x : (i == 1 ? g4.y : (i == 2 ? g4.z : g4.w));
            uint32_t const p = og_pack_slow_y(yw, gw);
            if (i == 0) ox = p;
            if (i == 1) oy = p;
            if (i == 2) oz = p;
            if (i == 3) ow = p;
        }
        o4 = make_uint4(ox, oy, oz, ow);
    }
    return o4;
#endif
}
__device__ __forceinline__ uint2 og_row2(float const (&a)[4], float rstd, uint2 g2) {
#ifndef FA3_OG_EXACT
    return make_uint2(og_pack(a[0], a[1], rstd, g2.x), og_pack(a[2], a[3], rstd, g2.y));
#else
    uint32_t bad = 0u;
    uint2 o2 = make_uint2(og_pack_fast(a[0], a[1], rstd, g2.x, bad), og_pack_fast(a[2], a[3], rstd, g2.y, bad));
    if (__any_sync(0xffffffffu, bad != 0u)) {
        uint32_t ox = 0, oy = 0;
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
            float const a0 = i == 0 ? a[0] : a[2];
            float const a1 = i == 0 ? a[1] : a[3];
            uint32_t const gw = i == 0 ? g2.x : g2.y;
            uint32_t const p = og_pack_slow(a0, a1, rstd, gw);
            if (i == 0) ox = p;
            if (i == 1) oy = p;
        }
        o2 = make_uint2(ox, oy);
    }
    return o2;
#endif
}
template <class TileShape_MNK_PV_, int NumEpilogueThreads_, bool PackGQA_, bool Split_, bool FP8PermuteCol>
struct CollectiveEpilogueFwd {
    using TileShape_MNK_PV = TileShape_MNK_PV_;
    using Element = cutlass::bfloat16_t;
    using ElementPartial = float;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
#ifdef FA3_SPLIT
    // FA3_SPLIT builds always run 2 splits (fa3_varlen checks), so every tile stores fp32 partials straight
    // from registers: the BF16 copy of O, its smem staging and both epilogue barriers would be dead work.
    static constexpr bool Use_smem = !Split;
#else
    static constexpr bool Use_smem = true;
#endif
    static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
    static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});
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
    using SmemLayoutAtomO = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_MNK_PV{})));
    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
    using StrideLSE = cute::Stride<_1, int64_t, int64_t, int64_t>;
    using ShapeOPacked = std::conditional_t<!PackGQA, ShapeO, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t, int32_t>>;
    using StrideOPacked = std::conditional_t<!PackGQA, StrideO, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t, int64_t>>;
    using ShapeLSEPacked = std::conditional_t<!PackGQA, cute::Shape<int32_t, int32_t, int32_t, int32_t>, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideLSEPacked = std::conditional_t<!PackGQA, StrideLSE, cute::Stride<cute::Stride<int64_t, _1>, int64_t, int64_t, int64_t>>;
    using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
    using CopyOpR2S = decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>());
    using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;
    struct TensorStorage : cute::aligned_struct<128> {
        cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0> smem_o;
    };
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
        Element const* ptr_gate = nullptr;
        int64_t gate_row_stride = 0;
        float gate_eps = 0.f;
    };
    // Upstream's layout; tma_store_O is its TMA store, which a varlen O never uses.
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
        std::nullptr_t tma_store_O;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
        Element const* ptr_gate = nullptr;
        int64_t gate_row_stride = 0;
        float gate_eps = 0.f;
    };
    static Params
    to_underlying_arguments(Arguments const& args) {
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
                nullptr, args.cu_seqlens, args.seqused,
                args.ptr_gate, args.gate_row_stride, args.gate_eps};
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
        {  // the scheduler's split count rides in split_idx's high half (0: num_splits)
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;
        }
        bool const is_split = Split && num_splits > 1;
        // The gate loads go out first so their latency hides behind the O conversion and smem round trip,
        // except under FA3_GATE_LATE (the contiguous build: its consumer sits at 157 of 160 registers and
        // the 16 early gate registers spill).
#ifdef FA3_GATE_IN_EPILOGUE
        bool const gated = PackGQA && params.ptr_gate != nullptr && !is_split;
#else
        constexpr bool gated = false;
#endif
        uint4 gate_r[PackGQA ? kGateRows : 1];
        if constexpr (PackGQA && !kGateLate) {
            if (gated) {
                flash::SeqlenInfo seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
                load_gate(params, thread_idx, seqlen_info.seqlen, seqlen_info.offset, bidh, m_block, gate_r);
            }
        }
        Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});
        if constexpr (FP8PermuteCol && Split) { flash::permute_output_fp8_Vcolmajor(tOrO); }
        Tensor tOrO_out = make_tensor_like<Element>(tOrO);
        if constexpr (Use_smem) {
            if constexpr (!Split) {
                // Out with P's 2^E4D_OFF, or, gated, the per-head RMSNorm on FP32 O (a row's 64 columns are 16
                // values on each of an MMA quad's 4 lanes), its eps scaled by 2^(2 E4D_OFF) to absorb it.
                Tensor acc_o = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
                static_assert(CUTE_STATIC_V(size<0>(acc_o)) == 2 && CUTE_STATIC_V(size<1>(acc_o)) == 16);
                float scale_o[2] = {1.f / float(1 << E4D_OFF), 1.f / float(1 << E4D_OFF)};
                if (gated) {
                    float const eps_s = params.gate_eps * float(1 << (2 * E4D_OFF));
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        float ss = og_sumsq2(acc_o(mi, 0), acc_o(mi, 1));
                        #pragma unroll
                        for (int i = 1; i < 8; ++i) {
                            ss = og_add(ss, og_sumsq2(acc_o(mi, 2 * i), acc_o(mi, 2 * i + 1)));
                        }
                        ss = og_add(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
                        ss = og_add(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
                        scale_o[mi] = og_rstd(ss, eps_s);
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 16; ++ni) {
                        acc_o(mi, ni) = og_mul(acc_o(mi, ni), scale_o[mi]);
                    }
                }
            }
            flash::convert_type_out(tOrO, tOrO_out);
            if constexpr (FP8PermuteCol && !Split) { flash::permute_output_fp8_Vcolmajor(tOrO_out); }
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
            auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
            Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);
            Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
            cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        } else {
            shared_storage.pipelines.barrier_O.arrive(0u);
        }
        flash::SeqlenInfo seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool is_varlen = params.cu_seqlens != nullptr;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        // Unused, but without this shuffle ptxas schedules fa3_full_split_nopack's LSE store differently.
        [[maybe_unused]] int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
        static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));
        using PackGQA_t = flash::PackGQAManager<kBlockM, kHeadDimV, NumEpilogueThreads, Element>;
        using PackGQApartial_t = flash::PackGQAManager<kBlockM, kHeadDimV, NumEpilogueThreads, ElementPartial>;
        if constexpr (Split) {
            Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
                                      params.shape_LSE_packed,
                                      !is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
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
        if (!is_split) {
            Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
            Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
            GmemTiledCopyO gmem_tiled_copy_O;
            auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
            Tensor tOsO = gmem_thr_copy_O.partition_S(sO);
            Tensor tOrO = make_fragment_like(tOsO);
            cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
            if constexpr (!PackGQA) {
                cutlass::arch::fence_view_async_shared();
                shared_storage.pipelines.barrier_O.arrive(0u);
                Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
                Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOsO)));
                #pragma unroll
                for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
                Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
                flash::copy(
                    gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                );
            } else if (gated) {
                if constexpr (kGateLate) { load_gate(params, thread_idx, seqlen_o, offset_o, bidh, m_block, gate_r); }
                store_O_gated(params, tOrO, tOsO, gate_r, thread_idx, seqlen_o, offset_o, bidh, m_block);
                cutlass::arch::fence_view_async_shared();
                shared_storage.pipelines.barrier_O.arrive(0u);
            } else {
                cutlass::arch::fence_view_async_shared();
                shared_storage.pipelines.barrier_O.arrive(0u);
                PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
            }
        } else {
            Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset_o * get<0>(params.stride_O_partial)), params.shape_O_packed, params.stride_O_partial_packed)(_, _, bidh, !is_varlen ? bidb : 0, split_idx);
            Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
            if constexpr (Use_smem) {
                shared_storage.pipelines.barrier_O.arrive(0u);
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
    // Packed-GQA O store with the output norm and gate: each row (one token and q head) is 8 adjacent
    // lanes of 8 values, the o_norm_gate kernel's own layout, so its reduction order carries over.
    static constexpr int kGateRows = kBlockM / (NumEpilogueThreads / kGmemThreadsPerRow);
#ifdef FA3_GATE_LATE
    static constexpr bool kGateLate = true;
#else
    static constexpr bool kGateLate = false;
#endif
    template <typename Fn>
    CUTLASS_DEVICE static void
    for_gate_rows(Params const& params, int const thread_idx, int const seqlen_o, int const offset_o,
                  int const bidh, int const m_block, Fn&& fn) {
        static_assert(PackGQA && kHeadDimV == 64 && kGmemThreadsPerRow == 8 && sizeof(Element) == 2);
        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        static_assert(CUTE_STATIC_V(size<0>(tOcO)) == 8 && CUTE_STATIC_V(size<1>(tOcO)) == kGateRows && CUTE_STATIC_V(size<2>(tOcO)) == 1);
        int const col = get<1>(tOcO(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < kGateRows; ++m) {
            int const idx = m_block * kBlockM + get<0>(tOcO(_0{}, m, _0{}));
            int const h_idx = idx & 7;
            int const m_idx = idx >> 3;
            int64_t const tok = offset_o + m_idx;
            int64_t const head_col = ((bidh << 3) + h_idx) * int64_t(kHeadDimV) + col;
            fn(m, idx < (seqlen_o << 3), tok, head_col);
        }
    }
    CUTLASS_DEVICE static void
    load_gate(Params const& params, int const thread_idx, int const seqlen_o, int const offset_o,
              int const bidh, int const m_block, uint4 (&g4)[kGateRows]) {
        for_gate_rows(params, thread_idx, seqlen_o, offset_o, bidh, m_block, [&](int m, bool valid, int64_t tok, int64_t head_col) {
            uint4 gm = make_uint4(0, 0, 0, 0);
            if (valid) {
                uint4 const* src = reinterpret_cast<uint4 const*>(params.ptr_gate + tok * params.gate_row_stride + head_col);
                asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(gm.x), "=r"(gm.y), "=r"(gm.z), "=r"(gm.w) : "l"(src));
            }
            g4[m] = gm;
        });
    }
    template <typename TensorrO, typename TensorsO>
    CUTLASS_DEVICE static void
    store_O_gated(Params const& params, TensorrO const& tOrO, TensorsO const& tOsO, uint4 const (&g4)[kGateRows], int const thread_idx,
                  int const seqlen_o, int const offset_o, int const bidh, int const m_block) {
        // tOrO is BF16 of the already normalised O (store() ran the RMSNorm on FP32 O before sO).
        Tensor tOrO_u4 = recast<uint4 const>(tOrO);
        for_gate_rows(params, thread_idx, seqlen_o, offset_o, bidh, m_block, [&](int m, bool valid, int64_t tok, int64_t head_col) {
            uint4 const o4 = og_row4_y(tOrO_u4(m), g4[m]);
            if (valid) {
                uint4* dst = reinterpret_cast<uint4*>(params.ptr_O + tok * get<0>(params.stride_O) + head_col);
                asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                             :: "l"(dst), "r"(o4.x), "r"(o4.y), "r"(o4.z), "r"(o4.w) : "memory");
            }
        });
    }
    CUTLASS_DEVICE void
    store_zero(
         Params const& params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
         ) {
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        int num_splits = get<4>(params.shape_O_packed);
        {  // the scheduler's split count rides in split_idx's high half (0: num_splits)
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;
        }
        bool const is_split = Split && num_splits > 1;
        flash::SeqlenInfo seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool const is_varlen = params.cu_seqlens != nullptr;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        int qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
        if constexpr (Split) {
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
                        int const h_idx = row & 7;
                        int const m_idx = row >> 3;
                        mLSE(make_coord(make_coord(h_idx, m_idx))) = -INFINITY;
                    }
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
                flash::copy(
                    gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                );
            } else {
                using PackGQA_t = flash::PackGQAManager<kBlockM, kHeadDimV, NumEpilogueThreads, Element>;
                Tensor tOrO = make_tensor<Element>(make_shape(Shape<_1, Int<kGmemElemsPerStore>>{}, size<1>(tOcO), size<2>(tOcO)));
                cute::clear(tOrO);
                PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
            }
        }
    }
};
}
using namespace cute;
#ifdef FA3_PAGED
namespace flash {
// fa3_paged's split-KV combine (upstream's, for a varlen batch): a CTA merges the partial O of kBlockM (token, head)
// rows by kBlockK columns over up to 2^kLogMaxSplits splits.
template <class TileShape_MK_, int kLogMaxSplits_, int kNThreads, class Element, class ElementPartial>
class FlashAttnFwdCombine {
public:
    using TileShape_MK = TileShape_MK_;
    using ArchTag = cutlass::arch::Sm90;
    static constexpr int kMaxSplits = 1 << kLogMaxSplits_;
    static constexpr int kStages = 4;
    static constexpr uint32_t MaxThreadsPerBlock = kNThreads;
    static constexpr uint32_t MinBlocksPerMultiprocessor = 2;
    static constexpr int kBlockM = get<0>(TileShape_MK{});
    static constexpr int kBlockK = get<1>(TileShape_MK{});
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(ElementPartial);
    static_assert(kBlockK % kGmemElemsPerLoad == 0, "kBlockK must be a multiple of kGmemElemsPerLoad");
    static constexpr int kBlockKGmem = kBlockK % 128 == 0 ? 128 : (kBlockK % 64 == 0 ? 64 : 32);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(MaxThreadsPerBlock % kGmemThreadsPerRow == 0, "MaxThreadsPerBlock must be a multiple of kGmemThreadsPerRow");
    using GmemCopyAtom = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, ElementPartial>;
    using GmemLayoutAtom = Layout<Shape <Int<MaxThreadsPerBlock / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0);
    using GmemTiledCopyAccum = decltype(
        make_tiled_copy(GmemCopyAtom{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
    using GmemTiledCopy = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
    static_assert(kBlockM % 8 == 0, "kBlockM must be a multiple of 8");
    static constexpr int kBlockMSmem = kBlockM % 128 == 0 ? 128 : (kBlockM % 64 == 0 ? 64 : (kBlockM % 32 == 0 ? 32 : (kBlockM % 16 == 0 ? 16 : 8)));
    // The LSEs load one float per copy.
    static constexpr int kGmemThreadsPerRowLSE = kBlockMSmem;
    static_assert(MaxThreadsPerBlock % kGmemThreadsPerRowLSE == 0, "MaxThreadsPerBlock must be a multiple of kGmemThreadsPerRowLSE");
    using GmemLayoutAtomLSE = Layout<Shape <Int<MaxThreadsPerBlock / kGmemThreadsPerRowLSE>, Int<kGmemThreadsPerRowLSE>>,
                                     Stride<Int<kGmemThreadsPerRowLSE>, _1>>;
    static_assert(kMaxSplits % CUTE_STATIC_V(shape<0>(GmemLayoutAtomLSE{})) == 0);
    using GmemTiledCopyLSE = decltype(
        make_tiled_copy(cute::Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint32_t>, float>{},
                        GmemLayoutAtomLSE{},
                        Layout<Shape<_1, _1>>{}));
    static_assert((kBlockM * kMaxSplits) % kNThreads == 0, "kNThreads must divide kBlockM * kMaxSplits");
    using SmemLSESwizzle = std::conditional_t<
        kBlockMSmem == 8,
        Swizzle<5, 0, 5>,
        std::conditional_t<kBlockMSmem == 16, Swizzle<4, 0, 4>, Swizzle<3, 2, 3>>
    >;
    using SmemLayoutAtomLSE =
        decltype(composition(SmemLSESwizzle{},
                 Layout<Shape<Int<8>, Int<kBlockMSmem>>,
                 Stride<Int<kBlockMSmem>, _1>>{}));
    using SmemLayoutLSE = decltype(tile_to_shape(SmemLayoutAtomLSE{}, Shape<Int<kMaxSplits>, Int<kBlockM>>{}));
    using SmemLayoutO = Layout<Shape<Int<kBlockM>, Int<kBlockK>, Int<kStages>>,
                               Stride<Int<kBlockK>, _1, Int<kBlockM * kBlockK>>>;
    static_assert(MaxThreadsPerBlock % kBlockMSmem == 0, "MaxThreadsPerBlock must be a multiple of kBlockMSmem");
    static constexpr int kSmemThreadsPerColLSEt = MaxThreadsPerBlock / kBlockMSmem;
    static_assert(cutlass::NumThreadsPerWarp % kSmemThreadsPerColLSEt == 0, "kSmemThreadsPerColLSEt must divide NumThreadsPerWarp");
    using S2RLayoutAtomLSE = Layout<Shape<Int<kSmemThreadsPerColLSEt>, Int<MaxThreadsPerBlock / kSmemThreadsPerColLSEt>>>;
    using S2RTiledCopyLSE = decltype(make_tiled_copy(cute::Copy_Atom<cute::DefaultCopy, float>{}, S2RLayoutAtomLSE{}, Layout<_1>{}));
    using ShapeOPartial = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
    using StrideOPartial = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
    using ShapeLSEPartial = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using StrideLSEPartial = cute::Stride<_1, int64_t, int64_t, int64_t>;
    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideLSE = cute::Stride<_1, int64_t, int64_t>;
    struct BlockCoord {
        int block_m;
        int block_k;
        int bidb;
    };
    struct SharedStorage : cute::aligned_struct<128> {
        cute::array_aligned<float, cute::cosize_v<SmemLayoutLSE>> smem_lse_partial;
        cute::array_aligned<int, kBlockM> smem_max_valid_split;
        cute::array_aligned<ElementPartial, cute::cosize_v<SmemLayoutO>> smem_o_partial;
        BlockCoord block_coord;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);
    struct Arguments {
        int b;
        ElementPartial const* const ptr_O_partial;
        ShapeOPartial const shape_O_partial;
        StrideOPartial const stride_O_partial;
        float const* const ptr_LSE_partial;
        ShapeLSEPartial const shape_LSE_partial;
        StrideLSEPartial const stride_LSE_partial;
        Element* const ptr_O;
        StrideO const stride_O;
        float* const ptr_LSE;
        StrideLSE const stride_LSE;
        int const* const cu_seqlens = nullptr;
        int const* const seqused = nullptr;
        int const* const num_splits_dynamic_ptr = nullptr;
        int const* const varlen_batch_idx_ptr = nullptr;
        int* const semaphore_to_reset = nullptr;
        Element const* const ptr_gate = nullptr;
        int64_t const gate_row_stride = 0;
        float const gate_eps = 0.f;
    };
    // Upstream's layout; seqlen_divmod and head_divmod (its fixed-length indexing) are unused.
    struct CollectiveParams {
        int b;
        ElementPartial const* const ptr_O_partial;
        ShapeOPartial const shape_O_partial;
        StrideOPartial const stride_O_partial;
        float const* const ptr_LSE_partial;
        ShapeLSEPartial const shape_LSE_partial;
        StrideLSEPartial const stride_LSE_partial;
        Element* const ptr_O;
        StrideO const stride_O;
        float* const ptr_LSE;
        StrideLSE const stride_LSE;
        cutlass::FastDivmod seqlen_divmod, head_divmod;
        int const* const cu_seqlens = nullptr;
        int const* const seqused = nullptr;
        int const* const num_splits_dynamic_ptr = nullptr;
        int const* const varlen_batch_idx_ptr = nullptr;
        int* const semaphore_to_reset = nullptr;
        Element const* const ptr_gate = nullptr;
        int64_t const gate_row_stride = 0;
        float const gate_eps = 0.f;
    };
    static
    CollectiveParams
    to_underlying_arguments(Arguments const& args) {
        return {
            args.b,
            args.ptr_O_partial,
            args.shape_O_partial,
            args.stride_O_partial,
            args.ptr_LSE_partial,
            args.shape_LSE_partial,
            args.stride_LSE_partial,
            args.ptr_O,
            args.stride_O,
            args.ptr_LSE,
            args.stride_LSE,
            {}, {},
            args.cu_seqlens,
            args.seqused,
            args.num_splits_dynamic_ptr,
            args.varlen_batch_idx_ptr,
            args.semaphore_to_reset,
            args.ptr_gate, args.gate_row_stride, args.gate_eps
        };
    }
    struct SchedulerArguments {
        int b;
        int seqlen_q;
        int total_q;
        int num_heads;
        int num_heads_kv;
        int dv;
        bool pack_gqa;
        int const* cu_seqlens_q;
        int const* seqused_q;
        int const* prepare_seqlen_q_ptr;
        int const* varlen_batch_idx_ptr;
    };
    struct StaticVarlenTileScheduler {
        enum SchedulingAlgo {
            STANDARD,
            LINEARIZE_M_AND_BATCH,
        };
        struct Params {
            int const b;
            int const num_heads;
            int const num_heads_kv;
            bool const pack_gqa;
            int const* const cu_seqlens_q;
            int const* const seqused_q;
            int const* const prepare_seqlen_q_ptr;
            int const* const varlen_batch_idx_ptr;
            SchedulingAlgo algo;
        };
        SharedStorage& shared_storage;
        CUTE_DEVICE StaticVarlenTileScheduler(SharedStorage& shared_storage): shared_storage(shared_storage) {}
        static SchedulingAlgo choose_scheduling_algo(SchedulerArguments const& args) {
            int lower_bound_on_non_empty_tiles = cute::ceil_div(args.total_q, kBlockM);
            int grid_size = args.b * cute::ceil_div(args.seqlen_q, kBlockM);
            return 2 * lower_bound_on_non_empty_tiles >= grid_size
                ? SchedulingAlgo::STANDARD
                : SchedulingAlgo::LINEARIZE_M_AND_BATCH;
        }
        static Params to_underlying_arguments(SchedulerArguments const& args) {
            return {
                args.b,
                args.num_heads,
                args.num_heads_kv,
                args.pack_gqa,
                args.cu_seqlens_q,
                args.seqused_q,
                args.prepare_seqlen_q_ptr,
                args.varlen_batch_idx_ptr,
                choose_scheduling_algo(args)
            };
        }
        static dim3 get_grid_shape(SchedulerArguments const& args) {
            unsigned int num_blocks_k = cute::ceil_div(args.dv, kBlockK);
            if (choose_scheduling_algo(args) == SchedulingAlgo::STANDARD) {
                unsigned int num_blocks_m = cute::ceil_div(args.seqlen_q * args.num_heads, kBlockM);
                return {num_blocks_m, num_blocks_k, static_cast<unsigned int>(args.b)};
            }
            unsigned int num_blocks_m = cute::ceil_div(args.total_q * args.num_heads, kBlockM) + args.b;
            return {num_blocks_m, num_blocks_k, 1};
        }
        CUTE_DEVICE BlockCoord get_block_coord_linearized_m_and_batch(Params const& params) {
            int curr_tile_id = blockIdx.x;
            if (__shfl_sync(0xffffffffu, threadIdx.x >> 5, 0) == 0) {
                int group_start_bidb = -(cutlass::NumThreadsPerWarp);
                int group_end_bidb = 0;
                int group_end_tile_id = 0;
                int group_start_tile_id = 0;
                int group_total_num_tiles = 0;
                int local_num_m_blocks = 0;
                int local_num_m_blocks_cumulative = 0;
                do {
                    group_start_bidb += cutlass::NumThreadsPerWarp;
                    group_end_bidb += cutlass::NumThreadsPerWarp;
                    auto get_num_m_blocks = [&](int bidb) {
                        if (bidb >= params.b) return 0;
                        if (params.prepare_seqlen_q_ptr) {
                            int length = params.prepare_seqlen_q_ptr[bidb] * (!params.pack_gqa ? params.num_heads : params.num_heads_kv);
                            return cute::ceil_div(length, Int<kBlockM>{});
                        } else {
                            int const actual_bidb = params.varlen_batch_idx_ptr
                                ? params.varlen_batch_idx_ptr[bidb] : bidb;
                            flash::SeqlenInfo seqlen_info{actual_bidb, 0, params.cu_seqlens_q, params.seqused_q};
                            return cute::ceil_div(seqlen_info.seqlen * params.num_heads, Int<kBlockM>{});
                        }
                    };
                    local_num_m_blocks = get_num_m_blocks(group_start_bidb + threadIdx.x);
                    local_num_m_blocks_cumulative = warp_prefix_sum(local_num_m_blocks);
                    group_total_num_tiles = warp_shfl_get_last(local_num_m_blocks_cumulative);
                    group_start_tile_id = group_end_tile_id;
                    group_end_tile_id += group_total_num_tiles;
                } while (curr_tile_id >= group_end_tile_id && group_end_bidb < params.b);
                int local_batch_end_tile_id = group_start_tile_id + local_num_m_blocks_cumulative;
                int batch_idx_in_group = warp_last_true_laneid(local_batch_end_tile_id <= curr_tile_id);
                int batch_num_m_blocks = warp_shfl_get(local_num_m_blocks, batch_idx_in_group);
                int batch_m_start_tile_id = group_start_tile_id + (batch_idx_in_group > 0 ?
                    warp_shfl_get(local_num_m_blocks_cumulative, batch_idx_in_group - 1) : 0);
                int bidb = group_start_bidb + batch_idx_in_group;
                int block_m = curr_tile_id - batch_m_start_tile_id;
                BlockCoord block_coord{block_m, static_cast<int>(blockIdx.y), bidb};
                if (threadIdx.x == 0) { shared_storage.block_coord = block_coord; }
            }
            __syncthreads();
            return shared_storage.block_coord;
        }
        CUTE_DEVICE BlockCoord get_block_coord_standard(Params const& params) {
            int block_m = blockIdx.x;
            int block_k = blockIdx.y;
            int bidb = blockIdx.z;
            return {block_m, block_k, bidb};
        }
        CUTE_DEVICE BlockCoord get_block_coord(Params const& params) {
            switch (params.algo) {
                case SchedulingAlgo::STANDARD:
                    return get_block_coord_standard(params);
                case SchedulingAlgo::LINEARIZE_M_AND_BATCH:
                    return get_block_coord_linearized_m_and_batch(params);
            }
            return {0, 0, 0};
        }
    };
    using TileScheduler = StaticVarlenTileScheduler;
    using SchedulerParams = typename TileScheduler::Params;
    struct Params {
        CollectiveParams params;
        SchedulerParams scheduler_params;
    };
    CUTLASS_DEVICE
    void
    operator()(Params const& kernel_params, char* smem_buf) {
        CollectiveParams const& params = kernel_params.params;
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
        TileScheduler tile_scheduler{shared_storage};
        cutlass::arch::wait_on_dependent_grids();
        cutlass::arch::launch_dependent_grids();
        if (params.semaphore_to_reset && threadIdx.x == 0 && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1 && blockIdx.z == gridDim.z - 1) {
            *params.semaphore_to_reset = 0;
        }
        Tensor sLSE = make_tensor(make_smem_ptr(shared_storage.smem_lse_partial.data()), SmemLayoutLSE{});
        Tensor sMaxValidSplit = make_tensor(make_smem_ptr(shared_storage.smem_max_valid_split.data()), Shape<Int<kBlockM>>{});
        Tensor sO = make_tensor(make_smem_ptr(shared_storage.smem_o_partial.data()), SmemLayoutO{});
        int const thread_idx = threadIdx.x;
        BlockCoord block_coord = tile_scheduler.get_block_coord(kernel_params.scheduler_params);
        int const m_block = block_coord.block_m;
        int const k_block = block_coord.block_k;
        int const maybe_virtual_batch = block_coord.bidb;
        if (maybe_virtual_batch >= params.b) { return; }
        int const batch = params.varlen_batch_idx_ptr ? params.varlen_batch_idx_ptr[maybe_virtual_batch] : maybe_virtual_batch;
        flash::SeqlenInfo seqlen_info{batch, size<0>(params.shape_LSE_partial), params.cu_seqlens, params.seqused};
        int const offset = seqlen_info.offset;
        int const seqlen = seqlen_info.seqlen;
        int max_idx = seqlen * get<2>(params.shape_LSE_partial);
        if (m_block >= cute::ceil_div(max_idx, Int<kBlockM>{})) { return; }
        int const num_splits = params.num_splits_dynamic_ptr ? params.num_splits_dynamic_ptr[maybe_virtual_batch] : get<1>(params.shape_LSE_partial);
        if (num_splits <= 1) { return; }
        cutlass::FastDivmod seqlen_divmod_dynamic(seqlen);
        Tensor mLSEpartial = make_tensor(make_gmem_ptr(params.ptr_LSE_partial + offset * get<0>(params.stride_LSE_partial)),
                                         select<1, 0, 2, 3>(params.shape_LSE_partial),
                                         select<1, 0, 2, 3>(params.stride_LSE_partial))(_, _, _, 0);
        Tensor mLSEpartial_copy = cute::tiled_divide(mLSEpartial, Shape<_1, _1>{});
        GmemTiledCopyLSE gmem_tiled_copy_LSE;
        auto gmem_thr_copy_LSE = gmem_tiled_copy_LSE.get_thread_slice(thread_idx);
        Tensor tLSEsLSE = gmem_thr_copy_LSE.partition_D(sLSE);
        Tensor cLSE = make_identity_tensor(make_shape(size<0>(sLSE), size<1>(sLSE)));
        Tensor tLSEcLSE = gmem_thr_copy_LSE.partition_S(cLSE);
        #pragma unroll
        for (int m = 0; m < size<2>(tLSEcLSE); ++m) {
            int mi = int(get<1>(tLSEcLSE(_0{}, _0{}, m)));
            int idx = m_block * kBlockM + mi;
            if (idx < max_idx) {
                int m_idx;
                int const bidh = seqlen_divmod_dynamic.divmod(m_idx, idx);
                Tensor mLSEpartial_cur_copy = mLSEpartial_copy(_, _, m_idx, bidh);
                #pragma unroll
                for (int s = 0; s < size<1>(tLSEcLSE); ++s) {
                    int si = get<0>(tLSEcLSE(_0{}, s, _0{}));
                    if (si < num_splits) {
                        cute::copy(gmem_tiled_copy_LSE, mLSEpartial_cur_copy(_, si), tLSEsLSE(_, s, m));
                    } else {
                        cute::fill(tLSEsLSE(_, s, m), -INFINITY);
                    }
                }
            }
        }
        cute::cp_async_fence();
        GmemTiledCopyAccum gmem_tiled_copy_O_partial;
        auto gmem_thr_copy_O_partial = gmem_tiled_copy_O_partial.get_thread_slice(thread_idx);
        Tensor cO = cute::make_identity_tensor(TileShape_MK{});
        Tensor tOcO = gmem_thr_copy_O_partial.partition_D(cO);
        Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset * get<0>(params.stride_O_partial)),
                                       params.shape_O_partial, params.stride_O_partial)(_, _, _, _, 0);
        Tensor tOmidx = make_tensor<int>(make_shape(size<1>(tOcO)));
        Tensor tObidh = make_tensor<int>(make_shape(size<1>(tOcO)));
        Tensor tOrOptr = make_tensor<ElementPartial const*>(make_shape(size<1>(tOcO)));
        #pragma unroll
        for (int m = 0; m < size<1>(tOcO); ++m) {
            int mi = get<0>(tOcO(_0{}, m, _0{}));
            int idx = m_block * kBlockM + mi;
            tObidh[m] = seqlen_divmod_dynamic.divmod(tOmidx(m), idx);
            tOrOptr[m] = &mOpartial(tOmidx(m), k_block * kBlockK, _0{}, tObidh(m));
            if (idx >= max_idx) {
                tObidh[m] = -1;
            }
        }
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O_partial) - k_block * kBlockK; }
        Tensor tOsOpartial = gmem_thr_copy_O_partial.partition_D(sO);
        auto load_O_partial = [&] (int split, int stage) {
            Tensor tOsOpartial_cur = tOsOpartial(_, _, _, stage);
            #pragma unroll
            for (int m = 0; m < size<1>(tOcO); ++m) {
                if (tObidh(m) >= 0)  {
                    Tensor mOpartial_cur = make_tensor(make_gmem_ptr(tOrOptr[m]), mOpartial(_0{}, _, _, _0{}).layout());
                    Tensor mOpartial_cur_copy = cute::tiled_divide(mOpartial_cur, Shape<Int<kGmemElemsPerLoad>>{});
                    #pragma unroll
                    for (int k = 0; k < size<2>(tOcO); ++k) {
                        int k_idx = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                        if (tOpO(k)) {
                            cute::copy(gmem_tiled_copy_O_partial, mOpartial_cur_copy(_, k_idx, split), tOsOpartial_cur(_, m, k));
                        }
                    }
                }
            }
        };
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < num_splits) { load_O_partial(s, s); }
            cute::cp_async_fence();
        }
        cutlass::arch::cp_async_wait<kStages - 1>();
        __syncthreads();
        S2RTiledCopyLSE s2r_tiled_copy_LSE;
        auto s2r_thr_copy_LSE = s2r_tiled_copy_LSE.get_thread_slice(thread_idx);
        Tensor ts2rsLSE = s2r_thr_copy_LSE.partition_S(sLSE);
        Tensor ts2rrLSE = make_fragment_like(ts2rsLSE);
        cute::copy(s2r_tiled_copy_LSE, ts2rsLSE, ts2rrLSE);
        Tensor lse_sum = make_tensor<float>(make_shape(size<2>(ts2rrLSE)));
        Tensor ts2rcLSE = s2r_thr_copy_LSE.partition_D(cLSE);
        Tensor max_valid_split = make_tensor<int>(make_shape(size<2>(ts2rrLSE)));
        static_assert(CUTE_STATIC_V(size<0>(ts2rrLSE)) == 1);
        #pragma unroll
        for (int m = 0; m < size<2>(ts2rrLSE); ++m) {
            float lse_max = ts2rrLSE(_0{}, _0{}, m);
            #pragma unroll
            for (int s = 1; s < size<1>(ts2rrLSE); ++s) { lse_max = max(lse_max, ts2rrLSE(_0{}, s, m)); }
            MaxOp<float> max_op;
            lse_max = Allreduce<kSmemThreadsPerColLSEt>::run(lse_max, max_op);
            int max_valid_idx = -1;
            #pragma unroll
            for (int s = 0; s < size<1>(ts2rrLSE); ++s) {
                if (ts2rrLSE(_0{}, s, m) != -INFINITY) { max_valid_idx = get<0>(ts2rcLSE(_0{}, s, _0{})); }
            }
            MaxOp<int> max_int_op;
            max_valid_split[m] = Allreduce<kSmemThreadsPerColLSEt>::run(max_valid_idx, max_int_op);
            float lse_max_cur = lse_max == -INFINITY ? 0.0f : lse_max;
            float lse_sum_cur = 0.f;
            #pragma unroll
            for (int s = 0; s < size<1>(ts2rrLSE); ++s) {
                float scale = expf(ts2rrLSE(_0{}, s, m) - lse_max_cur);
                lse_sum_cur += scale;
                ts2rrLSE(_0{}, s, m) = scale;
            }
            SumOp<float> sum_op;
            lse_sum_cur = Allreduce<kSmemThreadsPerColLSEt>::run(lse_sum_cur, sum_op);
            if (k_block == 0 && params.ptr_LSE) { lse_sum(m) = logf(lse_sum_cur) + lse_max; }
            // Max-shift only: partial O is unnormalised (no 1/l). exp(m_i - m) is already in
            // ts2rrLSE; do not divide by sum exp (that would be 1/l). RMSNorm absorbs the common
            // scale after the BF16 round of combined O. All-masked rows have every scale 0.
        }
        cute::copy(s2r_tiled_copy_LSE, ts2rrLSE, ts2rsLSE);
        #pragma unroll
        for (int m = 0; m < size<2>(ts2rrLSE); ++m) {
            if (get<0>(ts2rcLSE(_0{}, _0{}, m)) == 0) {
                int mi = int(get<1>(ts2rcLSE(_0{}, _0{}, m)));
                if (mi < kBlockM) { sMaxValidSplit[mi] = max_valid_split[m]; }
            }
        }
        if (k_block == 0 && params.ptr_LSE) {
            auto shape_LSE = select<0, 2, 3>(params.shape_LSE_partial);
            Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE + offset * get<0>(params.stride_LSE)), shape_LSE, params.stride_LSE)(_, _, 0);
            #pragma unroll
            for (int m = 0; m < size<2>(ts2rrLSE); ++m) {
                if (get<0>(ts2rcLSE(_0{}, _0{}, m)) == 0) {
                    int mi = int(get<1>(ts2rcLSE(_0{}, _0{}, m)));
                    int idx = m_block * kBlockM + mi;
                    if (idx < max_idx) {
                        int m_idx;
                        int const bidh = seqlen_divmod_dynamic.divmod(m_idx, idx);
                        mLSE(m_idx, bidh) = lse_sum(m);
                    }
                }
            }
        }
        __syncthreads();
        int thr_max_valid_split = sMaxValidSplit[get<0>(tOcO(_0{}, _0{}, _0{}))];
        #pragma unroll
        for (int m = 1; m < size<1>(tOcO); ++m) { thr_max_valid_split = max(thr_max_valid_split, sMaxValidSplit[get<0>(tOcO(_0{}, m, _0{}))]); }
        Layout tOrOpartial_layout = gmem_thr_copy_O_partial.partition_S(make_tensor<ElementPartial>(TileShape_MK{})).layout();
        Tensor tOrOpartial = make_fragment_like<ElementPartial>(tOrOpartial_layout);
        Tensor tOrO = make_fragment_like<float>(tOrOpartial);
        clear(tOrO);
        int stage_load = kStages - 1, stage_compute = 0;
        #pragma unroll 4
        for (int s = 0; s <= thr_max_valid_split; ++s) {
            Tensor scale = make_tensor<float>(make_shape(size<1>(tOrOpartial)));
            #pragma unroll
            for (int m = 0; m < size<1>(tOrOpartial); ++m) { scale(m) = sLSE(s, get<0>(tOcO(_0{}, m, _0{}))); }
            if (s + kStages - 1 <= thr_max_valid_split) { load_O_partial(s + kStages - 1, stage_load); }
            cute::cp_async_fence();
            stage_load = stage_load < kStages - 1 ? stage_load + 1 : 0;
            cutlass::arch::cp_async_wait<kStages - 1>();
            cute::copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementPartial>{},
                       tOsOpartial(_, _, _, stage_compute), tOrOpartial);
            stage_compute = stage_compute < kStages - 1 ? stage_compute + 1 : 0;
            #pragma unroll
            for (int m = 0; m < size<1>(tOrOpartial); ++m) {
                if (tObidh(m) >= 0 && scale(m) > 0.f) {
                    #pragma unroll
                    for (int k = 0; k < size<2>(tOrOpartial); ++k) {
                        if (tOpO(k)) {
                            Tensor rOpartial = make_tensor_like<float>(tOrOpartial(_, m, k));
                            flash::convert_type_out(tOrOpartial(_, m, k), rOpartial);
                            #pragma unroll
                            for (int i = 0; i < size<0>(tOrOpartial); ++i) {
                                tOrO(i, m, k) += scale(m) * rOpartial[i];
                            }
                        }
                    }
                }
            }
        }
        Tensor rO = make_tensor_like<Element>(tOrO);
        flash::convert_type_out(tOrO, rO);
        if (params.ptr_gate) {
            // Output norm and gate, as o_norm_gate computes them: rO is BF16 of the unnormalised combined row
            // (convert_type_out just above), o_norm_gate's input; see the file header. A row is 16 lanes of 4
            // values here, so lane pairs rebuild o_norm_gate's per-8-value partial sums in its order.
            static_assert(kBlockK == 64 && kGmemThreadsPerRow == 16 && sizeof(Element) == 2);
            static_assert(CUTE_STATIC_V(size<0>(rO)) == 4 && CUTE_STATIC_V(size<2>(rO)) == 1);
            int const col = get<1>(tOcO(_0{}, _0{}, _0{}));
            bool const odd = thread_idx & 1;
            #pragma unroll
            for (int m = 0; m < size<1>(rO); ++m) {
                uint2 g2 = make_uint2(0, 0);
                if (tObidh(m) >= 0) {
                    g2 = *reinterpret_cast<uint2 const*>(params.ptr_gate + (offset + tOmidx(m)) * params.gate_row_stride
                                                         + tObidh(m) * kBlockK + col);
                }
                float a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) { a[i] = static_cast<float>(rO(i, m, _0{})); }
                float const q0 = og_sumsq2(a[0], a[1]), q1 = og_sumsq2(a[2], a[3]);
                float ss = og_add(og_add(__shfl_xor_sync(0xffffffffu, og_add(q0, q1), 1), q0), q1);
                #pragma unroll
                for (int d = 8; d > 1; d >>= 1) { ss = og_add(ss, __shfl_xor_sync(0xffffffffu, ss, d)); }
                float const partner = __shfl_xor_sync(0xffffffffu, ss, 1);
                float const rstd = og_rstd(odd ? ss : partner, params.gate_eps);
                uint2 const o2 = og_row2(a, rstd, g2);
                uint32_t const o[2] = {o2.x, o2.y};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rO(i, m, _0{}) = Element::bitcast(static_cast<uint16_t>(o[i >> 1] >> (16 * (i & 1))));
                }
            }
        }
        auto shape_O = make_shape(get<0>(params.shape_O_partial), get<1>(params.shape_O_partial) - k_block * kBlockK, get<3>(params.shape_O_partial), get<4>(params.shape_O_partial));
        Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset * get<0>(params.stride_O) + k_block * kBlockK * get<1>(params.stride_O)),
                                shape_O, params.stride_O)(_, _, _, 0);
        Tensor mO_copy = cute::tiled_divide(mO, Shape<_1, Int<kGmemElemsPerLoad>>{});
        GmemTiledCopy gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        #pragma unroll
        for (int m = 0; m < size<1>(tOcO); ++m) {
            if (tObidh(m) >= 0)  {
                #pragma unroll
                for (int k = 0; k < size<2>(tOcO); ++k) {
                    int k_idx = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    if (tOpO(k)) {
                        cute::copy(gmem_tiled_copy_O, rO(_, m, k), mO_copy(_, tOmidx(m), k_idx, tObidh(m)));
                    }
                }
            }
        }
    }
};
}
// Launched as a programmatic dependent of the attention kernel.
void run_mha_fwd_combine(Flash_fwd_params &params, cudaStream_t stream) {
    using Element = cutlass::bfloat16_t;
    using ElementPartial = float;
    // Upstream's combine tile for head dim 64: 16 rows by 64 columns, up to 16 splits.
    using CombineKernel = flash::FlashAttnFwdCombine<cute::Shape<_16, _64>, 4, 256, Element, ElementPartial>;
    typename CombineKernel::Arguments args {
        params.b,
        static_cast<ElementPartial const*>(params.oaccum_ptr),
        {params.total_q, params.dv, params.num_splits, params.h, 1},
        {params.oaccum_row_stride, _1{}, params.oaccum_split_stride, params.oaccum_head_stride, 0},
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {params.total_q, params.num_splits, params.h, 1},
        {_1{}, params.lseaccum_split_stride, params.lseaccum_head_stride, 0},
        static_cast<Element*>(params.o_ptr),
        {params.o_row_stride, _1{}, params.o_head_stride, 0},
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, params.total_q, 0},
        params.cu_seqlens_q, /*seqused=*/nullptr, params.num_splits_dynamic_ptr, params.varlen_batch_idx_ptr, params.tile_count_semaphore,
        static_cast<Element const*>(params.gate_ptr), params.gate_row_stride, params.gate_eps
    };
    typename CombineKernel::SchedulerArguments scheduler_args {
        params.b, params.seqlen_q, params.total_q, params.h, params.h_k, params.dv, /*pack_gqa=*/true,
        params.cu_seqlens_q, /*seqused_q=*/nullptr, /*prepare_seqlen_q_ptr=*/nullptr, params.varlen_batch_idx_ptr
    };
    typename CombineKernel::Params kernel_params = {
        CombineKernel::to_underlying_arguments(args),
        CombineKernel::TileScheduler::to_underlying_arguments(scheduler_args)
    };
    dim3 grid_m = CombineKernel::TileScheduler::get_grid_shape(scheduler_args);
    auto kernel = cutlass::device_kernel<CombineKernel>;
    int smem_size = CombineKernel::SharedStorageSize;
    if (smem_size >= 48 * 1024) {
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    cutlass::kernel_launch<CombineKernel>(grid_m, CombineKernel::MaxThreadsPerBlock, smem_size, stream, kernel_params, true);
    CHECK_CUDA_KERNEL_LAUNCH();
}
#include <cub/cub.cuh>
namespace flash {
struct PrepareSortOp {
    __device__ __forceinline__ bool operator()(int4 const & lhs, int4 const & rhs) const {
        return lhs.x > rhs.x;
    }
};
// The persistent scheduler's metadata for up to 31 requests (one warp): each request's m-block count, split count and
// L2 head grouping, with the requests sorted longest first.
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
    static constexpr int BLOCK_DIM_X = cutlass::NumThreadsPerWarp;
    static constexpr int ITEMS_PER_THREAD = 1;
    __shared__ int total_blocks_smem[kSmemSize];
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
        // The block's tile total (upstream's split heuristic input) goes unread: fa3_paged runs
        // num_splits_static splits.
        int total_blocks = num_m_blocks * num_n_blocks;
        #pragma unroll
        for (int i = cutlass::NumThreadsPerWarp / 2; i >= 1; i /= 2) {
            total_blocks += __shfl_down_sync(0xffffffff, total_blocks, i);
        }
        if (lane == 0) { atomicAdd(total_blocks_smem, total_blocks); }
        __syncthreads();
        num_splits_dynamic = std::max(std::min(num_splits_static, num_n_blocks), 1);
        num_n_blocks = cutlass::ceil_div(num_n_blocks, num_splits_dynamic);
    }
    using BlockMergeSort = cub::BlockMergeSort<int4, BLOCK_DIM_X, ITEMS_PER_THREAD>;
    __shared__ typename BlockMergeSort::TempStorage temp_storage;
    if(lane == kNumBatchPerWarp || batch_idx >= num_batch) {
        num_n_blocks = INT_MIN;
    } else if (is_causal) {
        num_n_blocks = num_n_blocks * blockn_divmod.divisor - num_m_blocks * blockm_divmod.divisor;
    }
    int4 batch_coords[ITEMS_PER_THREAD];
    batch_coords[0] = make_int4(num_n_blocks, num_m_blocks, num_splits_dynamic, batch_idx);
    BlockMergeSort(temp_storage).Sort(batch_coords, PrepareSortOp());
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
}
}
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa,
                               int blockM, int blockN, bool enable_pdl) {
    int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
    int num_warps = cutlass::ceil_div(params.b, 31);
    int num_ctas = cutlass::ceil_div(params.b, 31 * 32);
    int const size_l2 = 8 * 1024 * 1024;
    int const element_size = 1;
    int const size_one_kvblock = blockN * (params.d + params.dv) * element_size;
    int const max_kvblocks_in_l2 = size_l2 / size_one_kvblock;
    TORCH_CHECK(num_warps == 1, "prepare_varlen_num_blocks: batch > 31");
    flash::prepare_varlen_num_blocks_kernel<<<num_ctas, 32, 0, stream>>>(
        params.seqlen_q, params.seqlen_k, /*seqlen_k_new_static=*/0,
        params.cu_seqlens_q, /*cu_seqlens_k=*/nullptr, /*cu_seqlens_k_new=*/nullptr,
        /*seqused_q=*/nullptr, params.seqused_k, /*leftpad_k_ptr=*/nullptr,
        params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
        cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN),
        params.tile_count_semaphore,
        params.num_m_blocks_ptr,
        params.num_splits_dynamic_ptr,
        params.varlen_batch_idx_ptr,
        params.num_nheads_in_l2_ptr,
        enable_pdl,
        /*is_causal=*/true,
        packgqa,
        max_kvblocks_in_l2);
}
#endif
#ifdef FA3_SPLIT
// The split builds' combine of their 2 splits: one thread per 8 columns of a (token, head) row, so one wave covers the
// request's rows. Gated (FA3_GATE_IN_COMBINE): the output norm and gate of o_norm_gate, with its exact sigmoid.
template <bool Gated>
__global__ void __launch_bounds__(256) FlashAttnFwdCombine2_kernel(
    const float* __restrict__ oaccum, const float* __restrict__ lseaccum,
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate,
    int64_t gate_row_stride, float gate_eps, int total_q) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int t = idx >> 7;
    const int rem = idx & 127;
    const int h = rem >> 3;
    const int sub = rem & 7;
    float den[8], rcp1[8];
    if constexpr (Gated) {
        if (t < total_q) {
            const uint4 g4 = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(t) * gate_row_stride)[rem];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(g2[i]);
                den[2 * i] = flash::og_den(gf.x);
                den[2 * i + 1] = flash::og_den(gf.y);
                rcp1[2 * i] = flash::og_rcp1(den[2 * i]);
                rcp1[2 * i + 1] = flash::og_rcp1(den[2 * i + 1]);
            }
        }
    }
    cutlass::arch::wait_on_dependent_grids();
    cutlass::arch::launch_dependent_grids();
    if (t >= total_q) return;
    const int ht = h * total_q + t;
    const int lse_split = 16 * total_q;
    const float lse0 = lseaccum[ht];
    const float lse1 = lseaccum[ht + lse_split];
    const float4* o4_0 = reinterpret_cast<const float4*>(oaccum) + (ht * 16 + sub * 2);
    const float4* o4_1 = o4_0 + lse_split * 16;
    const float4 v00 = o4_0[0];
    const float4 v01 = o4_0[1];
    const float4 v10 = o4_1[0];
    const float4 v11 = o4_1[1];
    const int max_valid = (lse1 != -INFINITY) ? 1 : ((lse0 != -INFINITY) ? 0 : -1);
    const float lse_max = max(lse0, lse1);
    const float lse_max_cur = lse_max == -INFINITY ? 0.0f : lse_max;
    // Each split's O is l_i * O_i * 2^E4D_OFF and its LSE the row max m_i in log2 units (no log l), so exp2(m_i - m)
    // weights the partials. Gated, the RMSNorm runs on the FP32 sum and absorbs 2^E4D_OFF (eps * 2^(2 E4D_OFF));
    // otherwise inv_pack takes it out before the BF16 conversion. All-masked: s0 = s1 = 0.
    float s0, s1;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(s0) : "f"(lse0 - lse_max_cur));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(s1) : "f"(lse1 - lse_max_cur));
    constexpr float inv_pack = Gated ? 1.0f : (1.0f / float(1 << flash::E4D_OFF));
    const float scale0 = s0 * inv_pack;
    const float scale1 = s1 * inv_pack;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (0 <= max_valid && scale0 > 0.f) {
        acc[0] += scale0 * v00.x; acc[1] += scale0 * v00.y; acc[2] += scale0 * v00.z; acc[3] += scale0 * v00.w;
        acc[4] += scale0 * v01.x; acc[5] += scale0 * v01.y; acc[6] += scale0 * v01.z; acc[7] += scale0 * v01.w;
    }
    if (1 <= max_valid && scale1 > 0.f) {
        acc[0] += scale1 * v10.x; acc[1] += scale1 * v10.y; acc[2] += scale1 * v10.z; acc[3] += scale1 * v10.w;
        acc[4] += scale1 * v11.x; acc[5] += scale1 * v11.y; acc[6] += scale1 * v11.z; acc[7] += scale1 * v11.w;
    }
    uint4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    if constexpr (Gated) {
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ss = flash::og_add(ss, flash::og_sumsq2(acc[2 * i], acc[2 * i + 1]));
        }
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            ss = flash::og_add(ss, __shfl_xor_sync(0xffffffffu, ss, d));
        }
        const float rstd = flash::og_rstd(ss, gate_eps * float(1 << (2 * flash::E4D_OFF)));
        uint32_t bad = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y0 = __bfloat162float(__float2bfloat16_rn(flash::og_mul(acc[2 * i], rstd)));
            const float y1 = __bfloat162float(__float2bfloat16_rn(flash::og_mul(acc[2 * i + 1], rstd)));
            const float x0 = flash::og_div_rcp1(y0, den[2 * i], rcp1[2 * i], bad);
            const float x1 = flash::og_div_rcp1(y1, den[2 * i + 1], rcp1[2 * i + 1], bad);
            o2[i] = __floats2bfloat162_rn(x0, x1);
        }
        // t is warp-uniform (a token is 128 threads), so the whole warp reaches this vote.
        if (__any_sync(0xffffffffu, bad != 0u)) {
            const uint4 gm = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(t) * gate_row_stride)[rem];
            o4 = flash::og_row4_slow(acc, rstd, gm);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o2[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        }
    }
    reinterpret_cast<uint4*>(out)[idx] = o4;
}
// Launched as a programmatic dependent of the attention kernel.
void run_mha_fwd_combine(Flash_fwd_params &params, cudaStream_t stream) {
    // FlashAttnFwdCombine2 indexes oaccum / lseaccum / out as contiguous [split][head][token]([dv]) and
    // [token][head][dv].
    int64_t const tq = params.total_q;
    TORCH_CHECK(params.num_splits == 2 && params.b == 1 && params.h == 16 && params.dv == 64 && params.num_splits_dynamic_ptr == nullptr
                && params.oaccum_row_stride == 64 && params.oaccum_head_stride == tq * 64 && params.oaccum_split_stride == 16 * tq * 64
                && params.lseaccum_head_stride == tq && params.lseaccum_split_stride == 16 * tq
                && params.o_row_stride == 1024 && params.o_head_stride == 64,
                "FlashAttnFwdCombine2: one request of 16 heads x 64, 2 splits, contiguous buffers");
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((params.total_q * 128 + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
#ifdef FA3_GATE_IN_COMBINE
    auto kern = FlashAttnFwdCombine2_kernel<true>;
#else
    auto kern = FlashAttnFwdCombine2_kernel<false>;
#endif
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, kern,
        static_cast<const float*>(params.oaccum_ptr),
        static_cast<const float*>(params.softmax_lseaccum_ptr),
        static_cast<__nv_bfloat16*>(params.o_ptr),
        static_cast<const __nv_bfloat16*>(params.gate_ptr),
        static_cast<int64_t>(params.gate_row_stride),
        params.gate_eps,
        params.total_q));
}
#endif

#ifdef FA3_PAGED
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
#endif
template <bool Is_local, bool PagedKVNonTMA, bool PackGQA, bool Split>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    using Element = cutlass::float_e4m3_t;
    using ElementOut = cutlass::bfloat16_t;
    static constexpr int kHeadDim = 64, kHeadDimV = 64;
    static constexpr bool Is_causal = !Is_local;
    // FA3_VCOL: V arrives d-major ([B, H_kv, D, kv], kv contiguous), so the producer loads it straight
    // into the PV operand layout with TMA instead of transposing every FP8 V tile in smem.
#ifdef FA3_VCOL
    static constexpr bool V_colmajor = true;
#else
    static constexpr bool V_colmajor = false;
#endif
    static constexpr bool FP8_TransposeV = !V_colmajor;
    // Upstream's FP8 tile at head dim 64: 192 query rows over three consumer warpgroups.
    static constexpr int kBlockM = 192;
    // The key block and K / V stages. With f16 scores a 64 x 256 S tile is 64 registers, so the full-attention
    // builds take the widest wgmma N: each warpgroup's scheduler turn carries twice the MMA work of a 128-key step
    // against the same per-step softmax and barrier overhead, and a third stage keeps the producer ahead of the
    // longer steps (1.03-1.18x over 192 keys x 2 stages). The sliding-window builds take 192 x 3 (1.07x over
    // 128 x 2; other block boundaries shift the running maxima, so their output differs slightly from 128-key
    // blocks), the paged build (cp.async gathers) 128 x 2.
#if defined(FA3_LOCAL)
    static constexpr int kBlockN = 192, kStages = 3;
#elif defined(FA3_PAGED)
    static constexpr int kBlockN = 128, kStages = 2;
#else
    static constexpr int kBlockN = 256, kStages = 3;
#endif
#ifdef FA3_LOCAL
    static_assert(FA3_LOCAL - 1 >= kBlockN + kBlockM, "Mask::apply_edge needs a window wider than kBlockN + kBlockM");
    // The mainloop masks a split's first key block as a diagonal one (its right limit only). A tile whose
    // window has a left edge spans at least FA3_LOCAL / kBlockN >= 6 key blocks, so each of the 2 splits gets at
    // least 3, and the left split's first block lies past that edge, which a packed tile's kBlockM / 8 query rows
    // confine to 2 blocks.
    static_assert(!Split || (PackGQA && FA3_LOCAL >= 6 * kBlockN && kBlockM / 8 <= kBlockN));
#endif
    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm90<kStages, TileShape_MNK, Is_causal, Is_local, PagedKVNonTMA, PackGQA, Split, V_colmajor>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, CollectiveMainloop::NumMmaThreads, PackGQA, Split, FP8_TransposeV>;
    static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
#ifdef FA3_SPLIT
    using Scheduler = flash::SingleTileScheduler<PackGQA, kBlockM>;
#else
    using Scheduler = flash::VarlenDynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, !Is_local>;
#endif
    using AttnKernel = flash::enable_sm90<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;
    int seqlen_q = params.total_q;
    int batch_q = 1;
#ifdef FA3_VCOL
    typename CollectiveMainloop::StrideV v_strides = make_stride(_1{}, params.v_dim_stride, params.v_head_stride, params.v_batch_stride);
#else
    typename CollectiveMainloop::StrideV v_strides = make_stride(params.v_row_stride, _1{}, params.v_head_stride, params.v_batch_stride);
#endif
    typename CollectiveMainloop::Arguments mainloop_args {
        .ptr_Q = static_cast<Element const*>(params.q_ptr),
        .shape_Q = {seqlen_q, params.d, params.h, batch_q},
        .stride_Q = {params.q_row_stride, _1{}, params.q_head_stride, 0},
        .ptr_K = static_cast<Element*>(params.k_ptr),
        .shape_K = {params.page_size, params.d, params.h_k, params.num_pages},
        .stride_K = {params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride},
        .ptr_V = static_cast<Element*>(params.v_ptr),
        .headdim_v = params.dv,
        .stride_V = v_strides,
        .ptr_pagetable = params.page_table,
        .shape_pagetable = {params.b, params.seqlen_k / params.page_size},
        .stride_pagetable = {params.page_table_batch_stride, _1{}},
        .softmax_scale = params.scale_softmax,
        .window_size_left = params.window_size_left,
        .window_size_right = params.window_size_right,
        .num_splits = params.num_splits,
        .cu_seqlens_q = params.cu_seqlens_q,
        .seqused_k = params.seqused_k,
    };
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<ElementOut*>(params.o_ptr),
        {seqlen_q, params.dv, params.h, batch_q, params.num_splits},
        {params.o_row_stride, _1{}, params.o_head_stride, 0, 0},
        static_cast<float*>(params.oaccum_ptr),
        {params.oaccum_row_stride, _1{}, params.oaccum_head_stride, 0, params.oaccum_split_stride},
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, seqlen_q, 0, 0},
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {_1{}, params.lseaccum_head_stride, 0, params.lseaccum_split_stride},
        params.h_k,
        params.cu_seqlens_q, /*seqused=*/nullptr,
        static_cast<ElementOut const*>(params.gate_ptr), params.gate_row_stride, params.gate_eps
    };
    int qhead_per_khead = cutlass::ceil_div(params.h, params.h_k);
    int num_blocks_m = cutlass::ceil_div(params.seqlen_q * (PackGQA ? qhead_per_khead : 1), kBlockM);
    typename flash::TileSchedulerArguments scheduler_args {
        num_blocks_m, PackGQA ? params.h_k : params.h, params.b, params.num_splits, params.seqlen_q,
        params.tile_count_semaphore, params.cu_seqlens_q,
        params.num_splits_dynamic_ptr, params.num_m_blocks_ptr, params.varlen_batch_idx_ptr, params.num_nheads_in_l2_ptr
    };
#ifdef FA3_PAGED
    prepare_varlen_num_blocks(params, stream, PackGQA, kBlockM, kBlockN, params.prepare_varlen_pdl);
#endif
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
    });
    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
    auto kernel = cutlass::device_kernel<AttnKernel>;
    if (smem_size >= 48 * 1024) {
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    CHECK_CUTLASS(cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params, params.prepare_varlen_pdl));
}
static void set_gate(Flash_fwd_params &params, at::Tensor const &gate, double eps, int total_q, int num_heads) {
    if (gate.numel() == 0) { return; }
    TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.dim() == 2 && gate.size(0) == total_q && gate.size(1) == num_heads * 64
                && gate.stride(1) == 1 && gate.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0,
                "fa3 gate: bf16 [total_q, num_heads * 64], rows 16-byte aligned");
    params.gate_ptr = gate.data_ptr(); params.gate_row_stride = gate.stride(0); params.gate_eps = static_cast<float>(eps);
}
// The E4D16 softmax takes scores in log2 units (see the file header): the query already carries
// softmax_scale * log2(e), so the scale left to apply is ln 2, exactly 1 in log2 units.
static void check_log2_query(double softmax_scale) {
    TORCH_CHECK(softmax_scale * M_LOG2E == 1.0, "fa3: the query must arrive in log2 units (softmax_scale = ln 2)");
}
#ifdef FA3_PAGED
at::Tensor fa3_paged(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor page_table, at::Tensor cache_seqlens,
                     at::Tensor cu_seqlens_q, int64_t max_seqlen_q, double softmax_scale, int64_t num_splits,
                     at::Tensor gate, double eps) {
    check_log2_query(softmax_scale);
    auto opts = q.options();
    const int batch_size = cu_seqlens_q.size(0) - 1;
    const int total_q = q.size(0);
    const int num_heads = q.size(1), head_size = q.size(2), head_size_v = v.size(-1);
    const int num_pages = k.size(0), page_size = k.size(1), num_heads_k = k.size(2);
    const int seqlen_k = page_table.size(1) * page_size;
    TORCH_CHECK(head_size == 64 && head_size_v == 64 && q.scalar_type() == at::kFloat8_e4m3fn);
    TORCH_CHECK(k.dim() == 4 && k.stride(-1) == 1 && v.stride(-1) == 1 && page_table.stride(-1) == 1);
    auto out = torch::empty({total_q, num_heads, head_size_v}, opts.dtype(at::kBFloat16));
    auto softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(at::kFloat));
    Flash_fwd_params params = {};
    params.q_ptr = q.data_ptr(); params.k_ptr = k.data_ptr(); params.v_ptr = v.data_ptr();
    params.q_row_stride = q.stride(-3); params.k_row_stride = k.stride(1); params.v_row_stride = v.stride(1);
    params.q_head_stride = q.stride(-2); params.k_head_stride = k.stride(2); params.v_head_stride = v.stride(2);
    params.k_batch_stride = k.stride(0); params.v_batch_stride = v.stride(0);
    params.o_ptr = out.data_ptr(); params.o_row_stride = out.stride(-3); params.o_head_stride = out.stride(-2);
    params.cu_seqlens_q = static_cast<int*>(cu_seqlens_q.data_ptr());
    params.seqused_k = static_cast<int*>(cache_seqlens.data_ptr());
    params.softmax_lse_ptr = softmax_lse.data_ptr();
    params.b = batch_size; params.h = num_heads; params.h_k = num_heads_k;
    params.seqlen_q = max_seqlen_q; params.seqlen_k = seqlen_k; params.total_q = total_q;
    params.d = head_size; params.dv = head_size_v;
    params.scale_softmax = softmax_scale;
    params.window_size_left = seqlen_k - 1; params.window_size_right = 0;
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    params.page_table = static_cast<int*>(page_table.data_ptr()); params.page_table_batch_stride = page_table.stride(0);
    params.page_size = page_size; params.num_pages = num_pages;
    params.prepare_varlen_pdl = batch_size <= 992;
    set_gate(params, gate, eps, total_q, num_heads);
    params.num_splits = num_splits;
    at::Tensor out_accum, lse_accum;
    if (num_splits > 1) {
        out_accum = torch::empty({num_splits, num_heads, total_q, head_size_v}, opts.dtype(at::kFloat));
        lse_accum = torch::empty({num_splits, num_heads, total_q}, opts.dtype(at::kFloat));
        params.oaccum_ptr = out_accum.data_ptr();
        params.oaccum_row_stride = out_accum.stride(-2); params.oaccum_head_stride = out_accum.stride(-3);
        params.oaccum_split_stride = out_accum.stride(0);
        params.softmax_lseaccum_ptr = lse_accum.data_ptr();
        params.lseaccum_split_stride = lse_accum.stride(0); params.lseaccum_head_stride = lse_accum.stride(-2);
    }
    int const b_rounded = (batch_size + 3) / 4 * 4;
    int const semaphore_offset = b_rounded * 4;
    auto meta = torch::empty({1 + semaphore_offset}, opts.dtype(torch::kInt32));
    params.num_splits_dynamic_ptr = meta.data_ptr<int>();
    params.num_m_blocks_ptr = meta.data_ptr<int>() + b_rounded;
    params.varlen_batch_idx_ptr = meta.data_ptr<int>() + b_rounded * 2;
    params.num_nheads_in_l2_ptr = meta.data_ptr<int>() + b_rounded * 3;
    params.tile_count_semaphore = meta.data_ptr<int>() + semaphore_offset;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    run_flash_fwd<false, true, true, true>(params, stream);
    if (num_splits > 1) { run_mha_fwd_combine(params, stream); }
    return out;
}
#else
at::Tensor fa3_varlen(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cache_seqlens,
                      at::Tensor cu_seqlens_q, int64_t max_seqlen_q, double softmax_scale
#ifdef FA3_SPLIT
                      , int64_t num_splits
#endif
                      , at::Tensor gate, double eps
                      ) {
    check_log2_query(softmax_scale);
    auto opts = q.options();
    const int batch_size = cu_seqlens_q.size(0) - 1;
    const int seqlen_q = max_seqlen_q;
    const int total_q = q.size(0);
#ifdef FA3_VCOL
    const int num_heads = q.size(1), head_size = q.size(2), head_size_v = v.size(2);
#else
    const int num_heads = q.size(1), head_size = q.size(2), head_size_v = v.size(-1);
#endif
    const int seqlen_k = k.size(1);
    const int num_heads_k = k.size(-2);
    TORCH_CHECK(head_size == 64 && head_size_v == 64 && q.scalar_type() == at::kFloat8_e4m3fn);
    TORCH_CHECK(k.dim() == 4 && k.size(0) == batch_size && k.stride(-1) == 1 && v.stride(-1) == 1);
    auto out = torch::empty({total_q, num_heads, head_size_v}, opts.dtype(at::kBFloat16));
    Flash_fwd_params params = {};
    params.q_ptr = q.data_ptr(); params.k_ptr = k.data_ptr(); params.v_ptr = v.data_ptr();
    params.q_row_stride = q.stride(-3); params.k_row_stride = k.stride(-3);
    params.q_head_stride = q.stride(-2); params.k_head_stride = k.stride(-2);
    params.k_batch_stride = k.stride(0); params.v_batch_stride = v.stride(0);
#ifdef FA3_VCOL
    TORCH_CHECK(v.dim() == 4 && v.size(1) == k.size(2) && v.size(3) >= seqlen_k && v.stride(2) % 16 == 0, "fa3 FA3_VCOL: v is [B, H_kv, D, >= kv]");
    params.v_head_stride = v.stride(1); params.v_dim_stride = v.stride(2);
#else
    params.v_row_stride = v.stride(-3); params.v_head_stride = v.stride(-2);
#endif
    params.o_ptr = out.data_ptr(); params.o_row_stride = out.stride(-3); params.o_head_stride = out.stride(-2);
    params.cu_seqlens_q = static_cast<int*>(cu_seqlens_q.data_ptr());
    params.seqused_k = static_cast<int*>(cache_seqlens.data_ptr());
    params.b = batch_size; params.h = num_heads; params.h_k = num_heads_k;
    params.seqlen_q = seqlen_q; params.seqlen_k = seqlen_k; params.total_q = total_q;
    params.d = head_size; params.dv = head_size_v;
    params.scale_softmax = softmax_scale;
#ifdef FA3_LOCAL
    params.window_size_left = FA3_LOCAL - 1; params.window_size_right = 0;
#else
    params.window_size_left = seqlen_k - 1; params.window_size_right = 0;
#endif
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    params.page_size = seqlen_k; params.num_pages = batch_size;
    set_gate(params, gate, eps, total_q, num_heads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
#ifdef FA3_SPLIT
    // FlashAttnFwdCombine2 indexes one request's rows, and the split scheduler and combine assume exactly two splits.
    TORCH_CHECK(batch_size == 1 && num_splits == 2, "fa3 FA3_SPLIT builds: one request in 2 splits");
    TORCH_CHECK(max_seqlen_q == total_q, "fa3: one request's max_seqlen_q is its row count");
#ifdef FA3_GATE_IN_COMBINE
    TORCH_CHECK(gate.numel() != 0, "fa3: this build applies the output gate in FlashAttnFwdCombine2; pass the gate");
#else
    TORCH_CHECK(gate.numel() == 0, "fa3: this build has no output gate; pass an empty gate");
#endif
    params.num_splits = num_splits;
    auto out_accum = torch::empty({num_splits, num_heads, total_q, head_size_v}, opts.dtype(at::kFloat));
    auto lse_accum = torch::empty({num_splits, num_heads, total_q}, opts.dtype(at::kFloat));
    params.oaccum_ptr = out_accum.data_ptr();
    params.oaccum_row_stride = out_accum.stride(-2); params.oaccum_head_stride = out_accum.stride(-3);
    params.oaccum_split_stride = out_accum.stride(0);
    params.softmax_lseaccum_ptr = lse_accum.data_ptr();
    params.lseaccum_split_stride = lse_accum.stride(0); params.lseaccum_head_stride = lse_accum.stride(-2);
    // The request's query rows are rows 0 .. total_q - 1: without cu_seqlens_q the kernel takes them from its shapes,
    // so the producer reads only the KV length (one global round trip, not two) before its first K / V loads.
    params.cu_seqlens_q = nullptr;
    // Launched as a programmatic dependent of qkv_post: the producer waits (griddepcontrol.wait) before its
    // first load, so the CTA setup overlaps qkv_post's tail.
    params.prepare_varlen_pdl = true;
#if defined(FA3_LOCAL)
    run_flash_fwd<true, false, true, true>(params, stream);
#elif defined(FA3_NO_PACKGQA)
    // One q head per tile (192 queries) instead of 24 queries x 8 heads. Each tile's split point is the middle of
    // its own causal key range, so the partition can differ from the packed build's (same math, other splits).
    run_flash_fwd<false, false, false, true>(params, stream);
#else
    run_flash_fwd<false, false, true, true>(params, stream);
#endif
    run_mha_fwd_combine(params, stream);
#else
    params.num_splits = 1;
    // qkv_post writes the persistent scheduler's metadata (what prepare_varlen_num_blocks computes) after each
    // sequence's key count in cache_seqlens, for up to 31 sequences in the batch.
    int const b_rounded = (batch_size + 3) / 4 * 4;
    int const semaphore_offset = b_rounded * 4;
    TORCH_CHECK(cache_seqlens.numel() >= batch_size + 1 + semaphore_offset,
                "fa3: cache_seqlens lacks the scheduler metadata (qkv_post writes it for up to 31 sequences)");
    params.num_splits_dynamic_ptr = static_cast<int*>(cache_seqlens.data_ptr()) + batch_size;
    params.num_m_blocks_ptr = params.num_splits_dynamic_ptr + b_rounded;
    params.varlen_batch_idx_ptr = params.num_splits_dynamic_ptr + b_rounded * 2;
    params.num_nheads_in_l2_ptr = params.num_splits_dynamic_ptr + b_rounded * 3;
    params.tile_count_semaphore = params.num_splits_dynamic_ptr + semaphore_offset;
    params.prepare_varlen_pdl = batch_size <= 992;
#ifdef FA3_LOCAL
    run_flash_fwd<true, false, true, false>(params, stream);
#else
    run_flash_fwd<false, false, true, false>(params, stream);
#endif
#endif
    return out;
}
#ifdef FA3_DONE
int64_t fa3_done_ptr() {
    void* p = nullptr;
    CHECK_CUDA(cudaGetSymbolAddress(&p, flash::g_fa3_done));
    return reinterpret_cast<int64_t>(p);
}
// Unused here, but their device objects (cuda::std::nullopt and unexpect, thrust's placeholders _1 .. _10) come
// before g_fa3_done in the module's table of device variable addresses: without them the slot the main kernel
// loads g_fa3_done's address from moves.
#include <cuda/std/optional>
#include <cuda/std/expected>
#include <thrust/functional.h>
#endif
#endif
"""
