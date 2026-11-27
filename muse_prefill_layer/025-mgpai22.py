# okc: problem=muse_prefill_layer
# t1088-w2ss: f13-np fd02e69b with the W2 sum of squares moved from the W2 epilogue + drain atomics to combine_kernel (from BF16 y)
"""t191-stk1855 = submission.py 2d357b0e (job c007fdbe 2.0195) with rowc (routing calls SGLang's JIT
fused_muse_spark_routing with the call-time state["router_bias"]: the FusedMuseSparkRouting object's
own forward_jit path, so topk_weights and topk_ids are bit-identical), the c2o/c2pp cuBLASLt pins
(o and pooler at 1537-4096 tokens) and the pieces below, merged by tune/t191/mk_stack1855.py.

t1053-q4long-ones = submission.py 2d357b0e with one change: full layers with more than
ATTN_LONG_FULL_ABOVE (4096) query tokens (c4, c6, c7) run their own attention module,
_build_long_full(): t1011-q4's CTA (four consumer warpgroups and no producer warpgroup, 512 threads
at 128 registers, no setmaxnreg; the warp whose release completes a ring stage's round refills the
stage; each trip retires PV(n - 1) before it issues QK(n), whose first k32 step writes S without
reading it, so ptxas can overlap S with P's A fragments) with the ones columns kept: PV m64n72, the
row sums l and the o / l normalization, the per-head RMSNorm epsilon, the FP32 split partials and
their merge, and the BF16 output are the row's. Only fp8_attn_kernel is new (_ATTN_LONG_FULL_KERNEL);
the rest of that module is _ATTN_BODY_FULL's text, launched at 128 NW threads, and _attn_splits
counts its 32-token CTAs. Every other shape runs the row's modules (same source text and names).
Measured only on emurs dcabc62f (t1011-q4 534d5983, attention block vs emurs, q468817738): c4 1.0319,
c6 1.0212, c7 1.0107; not measured on this row.

fx1-short: up to FUSED_EXPERT_MAX_TOKENS tokens the experts run as t-1010 fx1's single
persistent launch (expert_fused: w13 units, then w2 units without a kernel boundary; a w2
unit's producer waits on its n-tile's w13 drain counter, zeroed by that module's route kernel).
Above it the row's two expert GEMM launches run unchanged. Outputs equal the row's except for
the order of w2's float atomics into ss on short blocks.

t976-emurs = t976-emur d8724612 plus its sliding twin: the sliding module with every exponential on
the FMA pipe (ATTN_EMU_MASK_SW_LONG 0xFFFF, q_len >= 16) also uses emur_p. Short-block modules are
unchanged; attention modules renamed.

t976-emur = t191-s8sw2 bcf4b419 with the full-layer all-FMA attention module (ATTN_EMU_MASK_LONG
0xFFFFFFFF) on emur_p: emu_p's clamp moved onto yc by fma.rn.relu.f16x2 and its subnormal line
dropped, so each f16x2 S register takes two HFMA2 instead of three HFMA2 and a VHMNMX. Codes equal
emu_p's for yc >= 0.62 (P within 2^-14.4 of the row max); same running max, offsets and lazy test.

t191-s8sw2 = t191-s8ed 1715c596 plus s8sw d185c46e's sliding analogue: sliding-window layers with
ATTN_EMU_LONG_MIN_TOKENS or more query tokens use ATTN_EMU_MASK_SW_LONG 0xFFFF (every exponential on
emu_p); shorter blocks keep 0xCCCC. Expert path identical to s8ed.

t191-s8ed = t191-s8ft e6184596 with the expert epilogues on fewer instructions: W13 SwiGLU on the
unscaled accumulators (3 FP32 ALU + 1 MUFU.TANH per element instead of 5 + 1; the per-expert c =
(gs13 * frag_unscale)^2 / 2 is folded into the w2 global scale in prepare()), and W2's sum of
squares on the FP32 values times the squared gain (no BF16 unpack). Expert module renamed.

t191-s8ft = t191-emu8s e1ff3e7b with the W13 epilogue SwiGLU on one MUFU.TANH (port of the MoE board's
ftanh-silu 36a4eb50 silu_mul; MoE pair 1.0022 vs fdiv). Expert module renamed; nothing else changes.

t191-emu8s = t930-emu6 d98ae3b2 plus a second full-layer attention module with EMU_MASK 0xFFFFFFFF
(every exponential on emu_p's FMA-pipe code) used when the block has ATTN_EMU_LONG_MIN_TOKENS or more
query tokens; shorter blocks keep emu6's 0xEEEEEEEE. The choice is by q_len (a shape). Measured
precision of the all-FMA mask (q380586504, tool d2097931): gate S 1.100 at q_len 1 and up to 1.090 at
q_len 8, against 1.012-1.057 at q_len 200-753; this file keeps the short shapes on emu6's mask.

t191-i7-bn8half = t191-stk2 1ca080d6 + BN8 half claims: up to 4096 tokens, the last 32 units of each
expert GEMM's BN8 (mma.sync) class run as two 64-row claims each. Half claim h of a unit is the share of
consumer warpgroup h alone (its 64 weight rows, all 64 k steps, the same mma.sync sequence, epilogue
and drain), staged as 8 k steps per ring stage (two 4D TMA copies of the half's codes and scales);
the other warpgroup passes those stages. Half-claim latency is unmeasured: the old nodecode/nomma
patches did not modify BN8's mma.sync path, so their unchanged BN8 times establish no load floor.
The smaller byte footprint may shorten terminal claims, but a same-GPU pair must test that.
Above 4096 tokens the schedule is unchanged.
t191-stk2 = t191-stk1 + zero-workspace cuBLASLt projections from 1025 to 4096 tokens (panel pf1029a
A-I3): o, pooler and unpooler there take cuBLASLt's heuristic pick with no workspace, so no memset node
sits in front of them (c2 timeline: each memset hop delayed its GEMM's start by 2-6 us).
t191-stk1 = stack4 6aa47aac + two stackable riders on disjoint kernels (DECISION stack-1605):
t-0023 pref1027c-B-I1 (1a1fd984: combine sums the routes' rows times their scale and applies the
common (1 + w) post-expert gain once per column after the FP32 sum) + t-0192 t192-tma3d below.
t191-s4tma3d = stack4 6aa47aac + t-0192's t192-tma3d (cac68e36 on merge8): the MT = 2 expert classes
(BN32-128) load a stage's two packed 128-row weight chunks with one 3D TMA copy (weight_map,
tma_load_3d) instead of two 1D bulk copies; same bytes, shared-memory layout, expected transaction
bytes and L2 cache policy, no repack. MT = 1 classes keep their bulk copy.
t191 stack4 on merge8 c57e0446 = cost-split plan (an expert with more than 256 routes takes its
ceil(routes / 256) expert-GEMM n-tiles from the existing classes by a modeled per-class cost table,
kSplit) + interval mask (an edge tile's causal/window mask is one unsigned range compare per key and
query distance, bit-identical to the two-sided test it replaces) + t-0150's bit-exact attention diet on
the full-layer (256-key) attention build only + the sliding-layer attention epilogue applying the
output norm/gate at one key-range split (port of t-0039 m7b3 PF_EPI_NORMGATE).
Prefill merge8 = merge7 42ffc1ee + t-0039 cd57-lin2-m58 8c4faee1's centred-linear FMA-pipe
exponential (PRECISION-PENDING: ruling "allowed-with-conditions", t-0039's precision gates C1-C4).
merge7 = merge6 bde5dd20 + t-0048 t48-rbnd ad954c28's ring FFN boundary (BoundaryRing).
merge6 = merge5 8edaa98c + t-0048 t48-rrouter 8eb51f09's router kernel up to 1024 tokens.
merge5 = merge4 68d802e4 with t-0048 t48-robust2 6cad8325's dense dispatch. On submission blob
57c46bc7: t-0039 cd57-rplzs b58ffbb8 (full layers take 256-key attention tiles with FP16
exponential emulation and wgmma descriptors from the compile-time dynamic shared-memory base;
FastRepack kv_repack, lazy running max (tau 0.5); sliding layers keep 128-key tiles) with a
wave-aware key-split rule for short blocks over long contexts, plus t48-robust2 (cuBLASLt pins only
where they hold across their token bucket: pooler above 8192, o from 1537, unpooler above 8192
tokens; no qkv pins; router GEMM alone ahead of the pooler up to 4096 tokens).
lin2-m58: 5/8 of the full layers' softmax exponentials on the FMA pipe (ATTN_EMU_MASK 0xECECECEC),
as a centred piecewise-linear E4M3 code, max(rne(8 yc), rne(1.5 yc + 4), 0) with the centring offset
folded into off15c = f16_rn(15 - m - EMU_C / 8), EMU_C 0.46 (2^f ~ 1 + f, plus one line for the
subnormal codes): five f16x2 ops per register (three FMAs, two maxes) instead of the quadratic
mantissa fit's eight. Rounding the offset to nearest keeps the FMA pipe's per-regime mean P bias
within -0.33%..+0.21% of the MUFU path for row maxima in [-64, 64] (per-element std 3.17% vs 2.66%
for correct rounding; about 18% of codes differ from correct rounding; tune/emu-c4.py). emu_p
states the measured error.
Base: stack v1 + HOT decoder (prefill-4 stack owner composition): head-interleaved attention
CTA order + splits=2 on full layers with >= 32k keys + evict-first L2 hint on single-tile expert
weights (cache-single e182652b hunks) + HOT 128-bit code permutation and rotated E4M3 scale words
(t-0035 prefill-hotdecode 33890316) + two m64 tiles per consumer warpgroup for BN32-128 expert
units (prefill-mt2-narrow d160cd15, ported onto 1dd81086) + t-0048 router kernel up to 1024 tokens
(below). Packed bank size and decoded operands are unchanged; every other kernel is unchanged from
submission blob 1dd81086 except the post-attention boundary's per-row launch, which also zeroes the
router logits.

Router, up to 1024 tokens (_router_logits): one split-K wgmma kernel on the main stream between
the post-attention boundary and the pooler computes the FP32 logits h @ hi.T + h @ lo.T from the
stacked BF16 hi | lo pair of the FP32 router: an expert's hi and lo products accumulate in FP32 in
one thread's registers and are summed there; each CTA adds its k chunk's partial sums into the
logits with 128-bit atomics (rows zeroed by the boundary launch). cuBLAS's split-K GEMM, its
reduce kernel and the hi + lo add are gone. 1025-4096 tokens run the cuBLAS router GEMM alone
ahead of the pooler; longer blocks run it on the side stream.

Expert block, six graph-safe CUDA kernels:
1. route count / 2. route scatter: map global expert ids to this rank's 32 local experts
   (local_start is read on device), count routes per expert, give each route a position in
   expert-sorted order and write the GEMMs' tile plan: each expert's routes split into full
   256-route n-tiles plus one remainder n-tile of 32, 64, 128, 192 or 256 routes, so a weight
   chunk is decoded once per n-tile and narrow remainders do not pad to 256. Up to 8192 routes
   (1024 tokens) one CTA does both in one launch, counting in shared memory. Both paths run after
   top-k on the routing stream; the main stream joins it before gathering pooled activations.
3. gather-norm: per token, the pre-expert RMSNorm (FP32 math, (1 + w), BF16 out) written to the
   sorted position of each of its local routes.
4. w13 + SwiGLU, 5. w2: one persistent warp-specialized kernel over (n-tile, weight-row tile)
   units, numbered class by class from the widest class down; CTA b takes one unit per round,
   rounds alternating direction (b, then grid - 1 - b). BN32-128 units cover 256 weight rows (two
   m64 tiles per consumer warpgroup); the other classes cover 128. A producer thread streams, per
   64-wide k step, the sorted BF16 activation tile shared by the unit's weight rows (one TMA copy
   from the class's tensor map, 128B swizzle) and the packed NVFP4 weight chunks (one bulk copy
   per chunk) into a multi-stage mbarrier ring; a stage of the 32-64-route classes holds 2 k steps
   and of the 8-16-route classes 4 (one wgmma
   group and one barrier round trip per stage). Two consumer warpgroups decode the E2M1 codes and
   E4M3 block scales in registers straight
   into the BF16 A operand of wgmma.m64nNk16, one or two m64 tiles each (weights are the M
   side, routed tokens the N side, N = the unit's class width), decoding step k + 1 while the
   wgmma group of
   step k runs, accumulate in FP32 and apply the FP32 global scale in the epilogue. When every
   block scale of a bank is a positive normal E4M3 (prepare() checks the weights once), a scale
   becomes its exact BF16 multiplier with a mask/bias operation on rotated raw scale bits;
   other banks keep the general sign/subnormal conversion. w13 fuses
   SiLU(gate) * up with a reciprocal-multiply division (a few FP32 ulps, far below the BF16
   rounding of the stored result; no IEEE-division fixup branch per feature) (gate and up rows
   are interleaved per 8 losslessly in prepare); w2 also
   accumulates each row's post-expert-norm sum of squares (summed over each warpgroup's rows
   in registers and the staged rows' pads). Results are staged through shared memory
   (stmatrix); per consumer warpgroup, an otherwise idle warp of the producer's warpgroup copies
   the staged rows out as 16-byte vectors (and adds each route's sum of squares into ss, one
   atomic per route and warpgroup) while the consumers run the next unit's mainloop.
6. combine: per token, (1 + w) RMSNorm of each local route's whole 4096-wide row (from those
   sums of squares), times its FP32 route weight, summed in FP32 and stored BF16.

Attention, full and sliding-window layers alike, replaces FA3 with an FP8 flash attention
(_attention): a gather kernel copies each sequence's cached E4M3 K and V (V transposed) through
the page table into per-call scratch tiles, unchanged (sliding layers: only the tiles the block's
windows reach); a warp-specialized kernel streams them through an mbarrier ring into three
consumer warpgroups (E4M3 wgmma for QK^T and PV, P rounded to E4M3 with FA3's max offset 8, row
sums from the same rounded P, every key of every row: the whole context on full layers, the whole
2,048-token window on sliding ones). When a block's key range is split, the merge kernel also
rounds the output to BF16, as FA3 stores it, and applies SGLang's output norm and gate (per-head
RMSNorm, times sigmoid(gate)) in place of FusedRMSNormGate's launch.

prepare() only permutes bits and bytes of the NVFP4 bank: every E2M1 code, E4M3 block scale and
FP32 global scale is stored unchanged."""

import itertools
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.muse_spark_v12.routing import fused_muse_spark_routing
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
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
# SGLang's routing constants for this model (MuseSparkMoE's router output multiplier and division eps).
ROUTER_MULT, ROUTER_EPS = 0.1767766952966369, 1e-15
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0

# Upper bound on expert-GEMM n-tiles beyond one full 256-route tile per 256 routes: each local
# expert adds at most one remainder tile.
PLAN_TILE_SLACK = 2 * LOCAL_EXPERTS
# The tile plan: plan[k] = n-tiles of tile class k, plan[PLAN_FIRST + k] = its first tile.
PLAN_FIRST = 16
# The row module's (above FUSED_EXPERT_MAX_TOKENS: EXPERT_TILE_WIDTHS_LONG); the plan buffer holds this many.
PLAN_FIRST_LONG = 25
# Routes route_plan_kernel takes in one CTA (ROUTE_THREADS x ROUTE_PER_THREAD): up to this many, a single
# launch counts and places every route; above, route_count / route_scatter need counts zeroed first.
ROUTE_PLAN_MAX = 8192
# Up to this many tokens the router GEMM runs alone ahead of the pooler; above it, on the side stream beside
# the pooler. Paired on GPU 6: router-first gains at 3012 tokens (turn-4 load 1.0036 vs 1.0018) and loses at
# 16384 (first-turn 1.0041 vs 1.0055).
ROUTER_FIRST_MAX_TOKENS = 4096
# Up to this many tokens the router is the t-0048 split-K wgmma kernel (_router_logits); above it, cuBLAS.
ROUTER_KERNEL_MAX_TOKENS = 1024

_CPP = r"""
void moe_route(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor plan,
               torch::Tensor tiles, torch::Tensor route_pos, torch::Tensor ss);
void moe_forward(torch::Tensor pooled, torch::Tensor pre_w, torch::Tensor tw,
                 torch::Tensor w13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor gs2,
                 torch::Tensor post_w, torch::Tensor plan, torch::Tensor tiles, torch::Tensor route_pos,
                 torch::Tensor ss, torch::Tensor xs, torch::Tensor inter, torch::Tensor out,
                 int64_t grid, bool pos13, bool pos2);
"""


# Expert GEMM n-tile widths (routes per tile, wgmma N), widest first: the kernels' tile classes.
EXPERT_TILE_WIDTHS = (256, 224, 192, 160, 128, 112, 96, 80, 64, 48, 32, 16, 8)
# The row module's classes (more than FUSED_EXPERT_MAX_TOKENS tokens): EXPERT_TILE_WIDTHS plus 240 / 208 / 176,
# 144 and the MT2 in-between widths; 23 classes, so its kSplit fields take 5 bits.
EXPERT_TILE_WIDTHS_LONG = (256, 240, 224, 208, 192, 176, 160, 144, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56,
                           48, 40, 32, 16, 8)
# Tile widths up to this run on mma.sync instead of wgmma (expert_gemm's SYNC_MAX_BN).
EXPERT_SYNC_MAX_N = 16
# SM kilocycles per expert-GEMM unit of each tile class, (w13, w2), averaged over the merge7 expert-block
# traces (t-0110 t110-corun-trace3 c0/c1 and t110-nodecode c2/c3/c5, judge routing); MT2 classes
# (BN32-128) cover 256 weight rows a unit, the others 128.
_TILE_KCYC = {256: (69.41, 71.34), 224: (60.29, 62.92), 192: (52.00, 53.45), 160: (45.76, 55.14),
              128: (75.70, 83.77), 112: (72.69, 80.27), 96: (65.21, 77.43), 80: (62.40, 71.18),
              64: (55.34, 57.37), 48: (52.05, 56.67), 32: (46.49, 49.40), 16: (18.34, 19.56), 8: (15.05, 15.94)}
# 240 / 208 / 176 (not traced): linear between the measured MT1 neighbours.
_TILE_KCYC.update({240: (64.85, 67.13), 208: (56.14, 58.19), 176: (48.88, 54.30)})
# EXPERT_TILE_WIDTHS_LONG's others (not traced): linear between the measured neighbours of the same MT (144
# extrapolated from 160 / 176).
_TILE_KCYC.update({144: (42.64, 55.98), 120: (74.20, 82.02), 104: (68.95, 78.85), 88: (63.81, 74.31),
                   72: (58.87, 64.28), 56: (53.70, 57.02), 40: (49.27, 53.04)})


def _split_table(widths=EXPERT_TILE_WIDTHS, bits=4):
    """kSplit[tail] for tails of 257..1023 routes: the ceil(tail / 256) tile classes of `widths`, `bits` bits
    each and widest first, whose widths hold the tail at the least modeled cost (64 128-row w13 chunks + 32 w2
    chunks)."""
    def cost(k):
        w = widths[k]
        mt = 2 if 32 <= w <= 128 else 1
        return (64 * _TILE_KCYC[w][0] + 32 * _TILE_KCYC[w][1]) / mt

    combos = {n: sorted((sum(cost(k) for k in c), c) for c in
                        itertools.combinations_with_replacement(range(len(widths)), n))
              for n in (2, 3, 4)}
    table = [0] * 1024
    for tail in range(257, 1024):
        best = next(c for _, c in combos[-(-tail // 256)] if sum(widths[k] for k in c) >= tail)
        table[tail] = sum(k << (bits * j) for j, k in enumerate(best))
    return table


def _wgmma_src(n):
    """wgmma.m64n{n}k16 with A from registers, B from shared memory (K-major), FP32 accumulate, and
    wgmma_bn<n> calling it."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (
        f"__device__ __forceinline__ void wgmma_m64n{n}(float (&d)[{nd}], uint32_t a0, uint32_t a1,\n"
        f"                                            uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
        f'{{%{nd}, %{nd + 1}, %{nd + 2}, %{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n'
        "}\n"
        f"template <>\n__device__ __forceinline__ void wgmma_bn<{n}>(float (&d)[{nd}], const uint32_t (&a)[4], "
        f"uint64_t desc) {{\n  wgmma_m64n{n}(d, a[0], a[1], a[2], a[3], desc);\n}}\n")


_CUDA_HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int HD = 4096;                   // K of both expert GEMMs and width of every routed row
constexpr int KT = HD / 64;                // 64-wide k steps
constexpr int CHUNK_CODES = 128 * 32;               // packed E2M1 bytes of a 128-row chunk per k step
constexpr int CHUNK_BYTES = CHUNK_CODES + 128 * 4;  // + E4M3 block scales
constexpr int MAXE = 32;                   // local experts
// GEMM tile classes, in execution order (heaviest units first): routes per n-tile (wgmma N,
// EXPERT_TILE_WIDTHS) and m64 wgmma tiles per consumer warpgroup (the unit covers 128 MT weight
// rows). An expert's routes take 256-route tiles plus one remainder tile of the narrowest class
// that holds the rest: a narrow wgmma N costs less tensor time per k16 step (about 14 + N / 2
// cycles a wgmma), and the remainders of the scored routings are mostly 1-8 or 33-160 routes.
// BN32-128 share one activation tile across two m64 tiles per consumer warpgroup.
// BN32 uses SPS2 so two packed weight chunks per k step fit the unchanged stage.
// BN8/16 keep the one-tile mma.sync path; wider classes keep one m64 tile.
constexpr int NCLS = @NCLS@;
__host__ __device__ constexpr int cls_bn(int k) {
  constexpr int widths[NCLS] = {@TILE_WIDTHS@};
  return widths[k];
}
__host__ __device__ constexpr int cls_mt(int k) { return cls_bn(k) >= 32 && cls_bn(k) <= 128 ? 2 : 1; }
// 64-wide k steps per ring stage: the narrow classes' stages carry 2 or 4 k steps (one wgmma group
// each), so their per-group costs (barrier waits, warpgroup fence, wait_group, stage release)
// fall on 2 or 4 times fewer groups.
__host__ __device__ constexpr int cls_sps(int k) { return cls_bn(k) <= 16 ? 4 : cls_bn(k) <= 64 ? 2 : 1; }
constexpr int CLS_FULL = 0;               // the 256-route class
constexpr int PLAN_FIRST = @PLAN_FIRST@;  // plan[k]: n-tiles of class k; plan[PLAN_FIRST + k]: its first tile
// plan[PLAN_WORK], plan[PLAN_WORK + 1]: the w13 and w2 GEMMs' unit counters (UnitQueue), zeroed
// with the plan by the route kernel.
constexpr int PLAN_WORK = PLAN_FIRST - 2;
static_assert(NCLS <= PLAN_WORK && cls_bn(CLS_FULL) == 256, "tile classes");
// >= SPS (BN * 128 + MT * CHUNK_BYTES) of every class, 1024-aligned
constexpr int STAGE_BYTES = 37 * 1024;
// Unit queue (expert_gemm's UnitQueue): slots, and the warps that read each claim.
constexpr int UQ = 4;
constexpr int UQ_READERS = 10;  // 8 consumer warps + 2 drain warps
// BN8 half claims (up to 4096 tokens): the BN8 class's last BN8_HALF_UNITS units each run as two
// claims, half h being consumer warpgroup h's 64 weight rows (m16 tiles 4 h .. 4 h + 3 of the 128-row
// chunk) over all k steps. A half claim's stage holds SPS_H k steps: their activation tiles, then
// the half's codes (16 of a k step's 36 128-byte bank rows, from row 16 h) and its scales (2 rows,
// from row 32 + 2 h), k step major.
constexpr int BN8_HALF_UNITS = 32;
constexpr int SPS_H = 8;
constexpr int H_CODE_ROWS = CHUNK_CODES / 2 / 128;                  // 16
constexpr int H_SCALE_ROWS = (CHUNK_BYTES - CHUNK_CODES) / 2 / 128;  // 2
constexpr int H_CODE_BYTES = H_CODE_ROWS * 128;
constexpr int H_SCALE_BYTES = H_SCALE_ROWS * 128;
constexpr int H_STAGE_TX = SPS_H * (8 * 128 + H_CODE_BYTES + H_SCALE_BYTES);
static_assert(H_STAGE_TX <= STAGE_BYTES && KT % SPS_H == 0 && (KT / SPS_H) % 2 == 0, "half-claim stage");
// One activation tensor map per class, its box BN rows x 64 columns: one TMA copy per k step.
// w[SPS - 1]: the weight bank's map for the two-m-tile (MT = 2) classes with SPS k steps per
// stage (SPS 1 or 2): one TMA copy per stage loads both 128-row chunks (weight_map).
// h[0], h[1]: the bank's maps for a half claim's codes and scales (half_weight_map).
struct ActMaps {
  CUtensorMap m[NCLS];
  CUtensorMap w[2];
  CUtensorMap h[2];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(smem_u32(bar)), "r"(c0), "r"(c1)
      : "memory");
}

// One box of a 3D map at (c0, c1, c2), with an L2 cache policy as bulk_load takes it.
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1,
                                            int c2, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(policy)
      : "memory");
}

// One box of a 4D map at (c0, c1, c2, c3), with an L2 cache policy.
__device__ __forceinline__ void tma_load_4d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1,
                                            int c2, int c3, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
         "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint64_t weight_cache_policy(bool single_tile) {
  uint64_t first, normal;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(normal));
  return single_tile ? first : normal;
}

__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar,
                                           uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}

// Four 8x8 BF16 matrices from mma fragments, stored transposed: lane l addresses row l % 8 of
// matrix l / 8, which receives column l % 8 of the fragment matrix.
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

// Two (lanes 0-15 address) or one (lanes 0-7) such matrices.
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(r0), "r"(r1)
               : "memory");
}

__device__ __forceinline__ void stsm_x1_t(uint32_t addr, uint32_t r0) {
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};\n" :: "r"(addr), "r"(r0) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Named barrier over one consumer warpgroup.
__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }

__device__ __forceinline__ float4 lds128f(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}

__device__ __forceinline__ void sts32f(uint32_t addr, float v) {
  asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(v) : "memory");
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void fence_f(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

// K-major operand tile of 128-byte rows with the 128B swizzle (TMA SWIZZLE_128B), 8-row groups
// 1024 bytes apart; the tile base is 1024-byte aligned.
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// Express a half broadcast as PTX halves so ptxas uses HMUL2.H0_H0/H1_H1, not PRMT.
template <bool HIGH>
__device__ __forceinline__ uint32_t bmul_scale(uint32_t a, uint32_t s) {
  uint32_t d;
  if constexpr (HIGH) {
    asm("{.reg .b16 lo, hi; .reg .b32 dup; mov.b32 {lo, hi}, %2; mov.b32 dup, {hi, hi};"
        "mul.rn.bf16x2 %0, %1, dup;}" : "=r"(d) : "r"(a), "r"(s));
  } else {
    asm("{.reg .b16 lo, hi; .reg .b32 dup; mov.b32 {lo, hi}, %2; mov.b32 dup, {lo, lo};"
        "mul.rn.bf16x2 %0, %1, dup;}" : "=r"(d) : "r"(a), "r"(s));
  }
  return d;
}

// One wgmma.m64n{BN}k16 (A from registers, B K-major from shared memory) per tile width: the
// specializations follow, one per EXPERT_TILE_WIDTHS entry.
template <int BN>
__device__ __forceinline__ void wgmma_bn(float (&d)[BN / 2], const uint32_t (&a)[4], uint64_t desc);

"""

_CUDA_BODY = r"""
// The decoded BF16 fragments hold code * scale / frag_unscale<POS>(); the epilogue multiplies it
// back with the FP32 global scale. POS: every E4M3 block scale of the bank is a positive normal
// (checked once in prepare), so the scale needs fewer integer ops.
template <bool POS>
__host__ __device__ constexpr float frag_unscale() { return POS ? 4194304.0f : 256.0f; }  // 2^22, 2^8

// Select words let all 16 code operands use a single masked view. No code bit is dropped.
__device__ __forceinline__ uint32_t hot_select(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x80C180C1, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// Same logical m16k64 fragment as the original prefill decoder. Packed words now span
// pairs of k16 steps; scale words contain [j0lo,j1lo,j0hi,j1hi], rotated left four bits.
template <bool POS>
__device__ __forceinline__ void decode_tile(uint4 cw, uint2 sc, uint32_t (&a)[4][4]) {
  const uint32_t C119 = 0x7B007B00u;  // BF16 2^119 in both halves
  const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sw = (j < 2) ? sc.x : sc.y;
    const uint32_t v = (j & 1) ? __funnelshift_r(sw, sw, 8) : sw;
    uint32_t S;
    if constexpr (POS) {
      uint32_t bias;
      asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
      asm("lop3.b32 %0, %1, 0x07F007F0, %2, 0xEA;" : "=r"(S) : "r"(v), "r"(bias));
    } else {
      const uint32_t bits = (v & 0x07F007F0u) | ((v << 4) & 0x80008000u);
      S = bmul2(bmul2(bits, C119), C119);  // scale * 2^118
    }
    const uint32_t lo = words[2 * (j >> 1)], hi = words[2 * (j >> 1) + 1];
    const uint32_t selected = hot_select(lo, hi);
    const uint32_t ra = ((j & 1) ? selected << 6 : selected) & 0x81C081C0u;
    const uint32_t rb = ((j & 1) ? hi << 2 : lo << 4) & 0x81C081C0u;
    const uint32_t rc = ((j & 1) ? __funnelshift_r(hi, hi, 8) : __funnelshift_r(lo, lo, 6)) & 0x81C081C0u;
    const uint32_t rd = ((j & 1) ? __funnelshift_r(hi, hi, 4) : __funnelshift_r(lo, lo, 2)) & 0x81C081C0u;
    a[j][0] = bmul_scale<false>(ra, S);
    a[j][1] = bmul_scale<true>(rb, S);
    a[j][2] = bmul_scale<false>(rc, S);
    a[j][3] = bmul_scale<true>(rd, S);
  }
}

__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}

// The stage's SPS k steps for the MT m64 tiles of a consumer warpgroup (a: the stage's
// shared-memory address; per-tile code and scale offsets of its first k step, the next k step's
// chunk CHUNK_BYTES further).
template <int SPS, int MT, bool POS>
__device__ __forceinline__ void load_decode(uint32_t a, const uint32_t (&code_off)[MT],
                                            const uint32_t (&scale_off)[MT], uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int j = 0; j < SPS; ++j)
#pragma unroll
    for (int i = 0; i < MT; ++i)
      decode_tile<POS>(lds128(a + code_off[i] + j * CHUNK_BYTES), lds64(a + scale_off[i] + j * CHUNK_BYTES), af[j][i]);
}

// One wgmma group over the stage's SPS k steps; k step j's activation tile is the stage's j-th
// BN x 64 tile.
template <int BN, int MT, int SPS>
__device__ __forceinline__ void issue_step(float (&acc)[MT][BN / 2], const uint32_t (&af)[SPS][MT][4][4],
                                           uint32_t stage) {
  wgmma_fence();
#pragma unroll
  for (int j = 0; j < SPS; ++j) {
    const uint64_t desc = smem_desc(stage + j * BN * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int i = 0; i < MT; ++i) wgmma_bn<BN>(acc[i], af[j][i][jj], desc + 2 * jj);
    }
  }
  wgmma_commit();
}

// Keeps a fragment buffer's registers live (and unmoved) until the wgmma group reading it is done.
template <int SPS, int MT>
__device__ __forceinline__ void hold(uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int t = 0; t < SPS; ++t)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(af[t][i][j][r]) :: "memory");
}

__device__ __forceinline__ void release(uint64_t* bar, int lane) {
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}

// One GEMM work unit of a class: the n-tile's first sorted route row0 and its valid routes,
// expert e and m-tile mt (of 128 MT weight rows). Units are numbered class by class in plan
// order, inside a class n-tile major, m-tile minor; CTA b takes units b, b + grid, ...
struct Unit {
  int row0, valid, e, mt;
};

__device__ __forceinline__ Unit class_unit(const int* plan, const int4* tiles, int k, int u, int mtiles) {
  const int i = u / mtiles;
  const int4 t = tiles[plan[PLAN_FIRST + k] + i];
  return {t.x, t.y, t.z, u - i * mtiles};
}

// Staged epilogue row of one consumer warpgroup (MT m64 tiles): 32 MT SwiGLU features (w13) or
// 64 MT output rows (w2) of BF16, padded by 16 bytes so stmatrix rows spread over all banks.
template <int MT, bool GLU>
constexpr int out_row_bytes() { return (GLU ? 64 : 128) * MT + 16; }

// One consumer warpgroup's staging buffer: the largest class's BN staged rows.
template <bool GLU>
constexpr int out_bytes() {
  int m = 0;
  for (int k = 0; k < NCLS; ++k) {
    const int b = cls_bn(k) * ((GLU ? 64 : 128) * cls_mt(k) + 16);
    m = b > m ? b : m;
  }
  return m;
}

// The stage ring, two staging buffers, the ring's full/empty barriers, each consumer
// warpgroup's staged/drained barrier pair and the unit queue (its full/empty barriers and slots).
template <int STAGES, bool GLU>
constexpr int gemm_smem_bytes() {
  return 1024 + STAGES * STAGE_BYTES + 2 * out_bytes<GLU>() + 2 * STAGES * 8 + 4 * 8 + 2 * UQ * 8 + UQ * 4;
}

// The narrowest classes (BN <= SYNC_MAX_BN, EXPERT_SYNC_MAX_N) multiply with mma.sync instead of
// wgmma: a unit's cost there is the weight decode plus a fixed cost per wgmma that does not shrink
// with N (BN8 units took 11.4 us against a 1.1 us tensor floor), while mma.sync.m16n8k16 issues
// from the same A fragments (wgmma's per-warp A layout is mma.m16n8k16's) between decode
// instructions.
constexpr int SYNC_MAX_BN = @SYNC_MAX_BN@;

// d (one m16 x n8 accumulator fragment) += a (m16 x k16) x b (k16 x n8), BF16 in, FP32 out.
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four 8x8 BF16 matrices (lane l addresses row l % 8 of matrix l / 8).
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// One consumer warpgroup's share of one unit of class (BN, MT): mainloop over the 64 k steps of
// the stage ring (s, ph advance), then the epilogue into the warpgroup's staging buffer so, which
// its drain warp copies out (staged/drained barriers, phase bit eph). Consumer cw owns weight rows
// 64 MT cw .. 64 MT (cw + 1) - 1 of the unit's 128 MT rows as MT m64 wgmma tiles (warp q: m16
// tile q of each). HALF: a BN8 half claim of consumer cw (the caller's h == cw), its stage laid out
// as the producer's half-claim loop writes it: the codes and scales of m16 tile 4 cw + q sit at the
// same offsets inside the half's 16 + 2 bank rows as m16 tile q, so a lane reads the bytes the full
// unit's stage gives it, k step by k step.
template <int BN, int MT, int SPS, int STAGES, bool GLU, bool POS, bool HALF = false>
__device__ __forceinline__ void consume_unit(const Unit& u, uint32_t sS, uint64_t* full, uint64_t* empty, int& s,
                                             uint32_t& ph, uint32_t so, uint64_t* staged, uint64_t* drained,
                                             uint32_t& eph, const float* __restrict__ gs,
                                             const __nv_bfloat16* __restrict__ nw, int cw, int warp, int lane) {
  constexpr int BM = 128 * MT;
  constexpr int A_OFF = SPS * BN * 128;  // weight chunks follow the stage's activation tiles
  constexpr int KTS = KT / SPS;          // stages per unit
  // bytes from a k step's codes (scales) to the next k step's
  constexpr int C_STEP = HALF ? H_CODE_BYTES : CHUNK_BYTES;
  constexpr int S_STEP = HALF ? H_SCALE_BYTES : CHUNK_BYTES;
  static_assert(KTS % 2 == 0 && SPS * (BN * 128 + MT * (HALF ? H_CODE_BYTES + H_SCALE_BYTES : CHUNK_BYTES)) <=
                                    STAGE_BYTES, "stage layout");
  static_assert(!HALF || (BN == 8 && MT == 1 && SPS == SPS_H && BN <= SYNC_MAX_BN), "half claims: BN8 mma.sync");
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  const int q = warp & 3, g = lane >> 2, c = lane & 3;
  const int mt = u.mt;
  // m64 tile gi = MT cw + i of the unit: chunk gi / 2, m16 tile 4 (gi % 2) + q inside it
  uint32_t code_off[MT], scale_off[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if constexpr (HALF) {
      code_off[i] = A_OFF + (q * 32 + lane) * 16;
      scale_off[i] = A_OFF + SPS * H_CODE_BYTES + q * 64 + g * 8;
    } else {
      const int gi = MT * cw + i;
      const int i16 = 4 * (gi & 1) + q;
      code_off[i] = A_OFF + (gi >> 1) * SPS * CHUNK_BYTES + (i16 * 32 + lane) * 16;
      scale_off[i] = A_OFF + (gi >> 1) * SPS * CHUNK_BYTES + CHUNK_CODES + i16 * 64 + g * 8;
    }
  }
  float acc[MT][BN / 2];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int r = 0; r < BN / 2; ++r) acc[i][r] = 0.0f;

  if constexpr (BN <= SYNC_MAX_BN) {
    // mma.sync: per stage, the codes, scales and B fragments (ldmatrix from the 128B-swizzled
    // activation tiles: row n's 16-byte chunk x sits at chunk x ^ (n % 8)) go to registers and the
    // stage is released at once; the decode and the mmas follow. Each k16 step of the stage
    // accumulates into its own set (accs[q]), so consecutive mmas do not wait on each other.
    static_assert(MT == 1, "mma.sync path: one m16 tile per warp");
    constexpr int NB = BN / 8;
    float accs[4][NB][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r) accs[q4][nb][r] = 0.0f;
    // ldmatrix row address of lane l: matrix l / 8 is the 16-byte chunk 4 h + l / 8 of row
    // 8 nb + l % 8 (h: k16 steps 2 h, 2 h + 1 of the k step)
    const int lr = lane & 7, lm = lane >> 3;
    for (int kt = 0; kt < KTS; ++kt) {
      mbar_wait(&full[s], ph);
      const uint32_t st = sS + s * STAGE_BYTES;
      uint4 cwd[SPS];
      uint2 scd[SPS];
      uint32_t bf[SPS][NB][2][4];
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        cwd[j] = lds128(st + code_off[0] + j * C_STEP);
        scd[j] = lds64(st + scale_off[0] + j * S_STEP);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int n = 8 * nb + lr;
#pragma unroll
          for (int h = 0; h < 2; ++h)
            ldsm_x4(st + j * BN * 128 + n * 128 + (((4 * h + lm) ^ (n & 7)) << 4), bf[j][nb][h]);
        }
      }
      release(&empty[s], lane);
      if (++s == STAGES) { s = 0; ph ^= 1; }
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        uint32_t a[4][4];
        decode_tile<POS>(cwd[j], scd[j], a);
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
          for (int nb = 0; nb < NB; ++nb)
            mma_16816(accs[q4][nb], a[q4], bf[j][nb][q4 >> 1][2 * (q4 & 1)], bf[j][nb][q4 >> 1][2 * (q4 & 1) + 1]);
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[0][4 * nb + r] = (accs[0][nb][r] + accs[1][nb][r]) + (accs[2][nb][r] + accs[3][nb][r]);
  } else {
    // Software pipeline: stage t + 1 is decoded while the wgmma group of stage t runs; a stage is
    // released once the group that read it has retired.
    uint32_t fa[SPS][MT][4][4], fb[SPS][MT][4][4];
    int sp = s;
    mbar_wait(&full[s], ph);
    load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fa);
    for (int kt = 0; kt < KTS; kt += 2) {
      issue_step<BN, MT, SPS>(acc, fa, sS + s * STAGE_BYTES);
      wgmma_wait1();
      if (kt > 0) {
        hold<SPS, MT>(fb);
        release(&empty[sp], lane);
      }
      sp = s;
      if (++s == STAGES) { s = 0; ph ^= 1; }
      mbar_wait(&full[s], ph);
      load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fb);

      issue_step<BN, MT, SPS>(acc, fb, sS + s * STAGE_BYTES);
      wgmma_wait1();
      hold<SPS, MT>(fa);
      release(&empty[sp], lane);
      sp = s;
      if (++s == STAGES) { s = 0; ph ^= 1; }
      if (kt + 2 < KTS) {
        mbar_wait(&full[s], ph);
        load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fa);
      }
    }
    wgmma_wait0();
#pragma unroll
    for (int i = 0; i < MT; ++i) fence_f(acc[i]);
    hold<SPS, MT>(fb);
    release(&empty[sp], lane);
  }

  // Epilogue: BF16 results staged per token row through shared memory (stmatrix, transposed);
  // the warpgroup's drain warp writes the valid routes' rows out while the next unit's mainloop
  // runs.
  const float gsc = gs[u.e] * frag_unscale<POS>();
  const int mm = lane >> 3, rr = lane & 7;
  constexpr int ROW_OUT = (GLU ? 64 : 128) * MT;  // staged bytes of a route row (its pad follows)
  mbar_wait(&drained[cw], eph ^ 1);  // the drain warp has copied the previous unit's rows out
  constexpr int NB = BN / 8;  // n8 blocks of the tile
  if constexpr (GLU) {
    const float ka = 0.5f * gsc;
    // thread holds gate (row g) and up (row g + 8) of feature 32 i + 8 q + g of this warpgroup;
    // n8 blocks go out four (x4), then two (x2), then one (x1) transposed matrices at a time
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto glu = [&](int j) {
        float h[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          // SwiGLU on the unscaled accumulators: with g = gsc * gq and u = gsc * uq,
          // g * sigmoid(g) * u = c * gq * uq * (1 + tanh(ka * gq)), c = gsc^2 / 2, ka = gsc / 2.
          // The stored value is that over c; prepare() folds c into the w2 global scale. One
          // MUFU.TANH (tanh.approx.f32, relative error 2^-11) and three FP32 ALU ops per element.
          const float gq = acc[i][4 * j + p];
          float t;
          asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(gq * ka));
          const float pq = gq * acc[i][4 * j + 2 + p];
          h[p] = fmaf(pq, t, pq);
        }
        return pack_bf16(h[0], h[1]);
      };
      const uint32_t col = (32 * i + 8 * q) * 2;
#pragma unroll
      for (int j0 = 0; j0 + 4 <= NB; j0 += 4)
        stsm_x4_t(so + (8 * (j0 + mm) + rr) * ROWB + col, glu(j0), glu(j0 + 1), glu(j0 + 2), glu(j0 + 3));
      if constexpr (NB % 4 >= 2) {
        constexpr int j0 = NB - NB % 4;
        stsm_x2_t(so + (8 * (j0 + (mm & 1)) + rr) * ROWB + col, glu(j0), glu(j0 + 1));
      }
      if constexpr (NB % 2) stsm_x1_t(so + (8 * (NB - 1) + rr) * ROWB + col, glu(NB - 1));
    }
  } else {
    // BF16 rows; combine_kernel takes each route's sum of squares from the stored rows.
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto rows = [&](int j, uint32_t& up, uint32_t& lo) {
        up = pack_bf16(acc[i][4 * j] * gsc, acc[i][4 * j + 1] * gsc);
        lo = pack_bf16(acc[i][4 * j + 2] * gsc, acc[i][4 * j + 3] * gsc);
      };
#pragma unroll
      for (int j0 = 0; j0 + 2 <= NB; j0 += 2) {
        uint32_t r[4];
        rows(j0, r[0], r[1]);
        rows(j0 + 1, r[2], r[3]);
        // matrix mm: n8 block j0 + mm / 2, rows (mm & 1) * 8 .. + 7 of the warp's m16 tile
        stsm_x4_t(so + (8 * (j0 + (mm >> 1)) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2,
                  r[0], r[1], r[2], r[3]);
      }
      if constexpr (NB % 2) {
        uint32_t up, lo;
        rows(NB - 1, up, lo);
        stsm_x2_t(so + (8 * (NB - 1) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2, up, lo);
      }
    }
  }
  bar_wg(1 + cw);  // every staged row (and pad) of the warpgroup is written
  if (threadIdx.x == 128 * (cw + 1)) mbar_arrive(&staged[cw]);
  eph ^= 1;
}

// Dynamic unit queue. The producer claims units from the kernel's global counter (zeroed by the
// route kernel), in order: heaviest class first, so the narrow units fill the end and every CTA
// finishes within about one narrow unit of the others (a static round-robin left the last CTA
// 10-15 us behind the mean). Each claim goes to the CTA's other roles through a ring of UQ
// shared-memory slots: ufull[d] (the producer wrote slot d) and uempty[d] (the 8 consumer and 2
// drain warps read it). The producer runs at most one unit ahead of the consumers and the drains
// at most one behind them, so UQ = 4 slots never stall it. A claim at or past the last unit ends
// every role.

struct UnitQueue {
  int* slot;
  uint64_t* ufull;
  uint64_t* uempty;
  int d;
  uint32_t ph;
};

// Producer: claim the next unit and publish it.
__device__ __forceinline__ int claim_unit(UnitQueue& q, int* __restrict__ work) {
  const int w = atomicAdd(work, 1);
  mbar_wait(&q.uempty[q.d], q.ph ^ 1);
  q.slot[q.d] = w;
  mbar_arrive(&q.ufull[q.d]);  // release: the slot write is visible to the readers' wait
  if (++q.d == UQ) { q.d = 0; q.ph ^= 1; }
  return w;
}

// Consumer and drain warps: the next published unit.
__device__ __forceinline__ int next_unit(UnitQueue& q, int lane) {
  mbar_wait(&q.ufull[q.d], q.ph);
  const int w = *reinterpret_cast<volatile int*>(&q.slot[q.d]);
  __syncwarp();
  if (lane == 0) mbar_arrive(&q.uempty[q.d]);
  if (++q.d == UQ) { q.d = 0; q.ph ^= 1; }
  return w;
}

// The BN8 class, the last one: with h_units half claims (expert_gemm), its first units - halves
// units are claimed whole and its last halves units as two half claims each, claims x = 0, 1 being
// halves 0, 1 of unit units - halves (bn8_halves).
constexpr int K_BN8 = NCLS - 1;
static_assert(cls_bn(K_BN8) == 8 && cls_mt(K_BN8) == 1 && cls_sps(K_BN8) == 4 && cls_bn(K_BN8) <= SYNC_MAX_BN,
              "the last class is the one-tile BN8 mma.sync class");

template <int K>
__device__ __forceinline__ int bn8_halves(int units, int h_units) {
  return K == K_BN8 ? min(units, h_units) : 0;
}

// One unit (or half claim: cw's own) of a drain warp: once the staging is full, copy the valid
// routes' staged rows to their output rows as 16-byte vectors, then free the staging.
template <int MT, bool GLU>
__device__ __forceinline__ void drain_unit(const Unit& u, uint32_t so, uint64_t* staged, uint64_t* drained,
                                           uint32_t& eph, __nv_bfloat16* __restrict__ out, float* __restrict__ ss,
                                           int cw, int lane) {
  constexpr int BM = 128 * MT;
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  constexpr int ROW_OUT = (GLU ? 64 : 128) * MT;
  constexpr int CH = ROW_OUT / 16;  // 16-byte chunks per staged row
  __nv_bfloat16* dst = out + (size_t)u.row0 * HD + (GLU ? u.mt * (BM / 2) + 32 * MT * cw : u.mt * BM + 64 * MT * cw);
  mbar_wait(&staged[cw], eph);
  for (int idx = lane; idx < u.valid * CH; idx += 32) {
    const int n = idx / CH, ch = idx % CH;
    *reinterpret_cast<uint4*>(dst + (size_t)n * HD + ch * 8) = lds128(so + n * ROWB + ch * 16);
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&drained[cw]);
  eph ^= 1;
}

// The drain warp of consumer warpgroup cw over its units of class K (w: its current unit, base:
// K's first unit), then those of the following classes; of the BN8 half claims only cw's own.
template <int K, bool GLU>
__device__ __forceinline__ void drain_class(const int* __restrict__ plan, const int4* __restrict__ tiles, int chunks,
                                            int h_units, int& w, int& base, UnitQueue& q, uint32_t so,
                                            uint64_t* staged, uint64_t* drained, uint32_t& eph,
                                            __nv_bfloat16* __restrict__ out, float* __restrict__ ss, int cw, int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q, lane))
    drain_unit<MT, GLU>(class_unit(plan, tiles, K, w - base, mtiles), so, staged, drained, eph, out, ss, cw, lane);
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = next_unit(q, lane))
      if (((w - end) & 1) == cw)
        drain_unit<MT, GLU>(class_unit(plan, tiles, K, units - halves + ((w - end) >> 1), mtiles), so, staged,
                            drained, eph, out, ss, cw, lane);
    base = end + 2 * halves;
  } else {
    drain_class<K + 1, GLU>(plan, tiles, chunks, h_units, w, base, q, so, staged, drained, eph, out, ss, cw, lane);
  }
}

// The producer's loads for this CTA's units of class K (w: its current unit, base: K's first
// unit), then those of the following classes: per stage, SPS k steps' activation tiles (one TMA
// copy each) and, per 128-row chunk, the SPS consecutive packed weight chunks (one bulk copy).
// A BN8 half claim's stage: SPS_H k steps' activation tiles, then one 4D TMA copy of the half's
// codes and one of its scales over those k steps (half_weight_map).
template <int K, int STAGES>
__device__ __forceinline__ void produce_class(const int* __restrict__ plan, const int4* __restrict__ tiles,
                                              int chunks, int h_units, int& w, int& base, UnitQueue& q,
                                              int* __restrict__ work, const ActMaps& maps,
                                              const uint8_t* __restrict__ wpk, uint32_t sS, uint64_t* full,
                                              uint64_t* empty, int& s, uint32_t& ph) {
  constexpr int BN = cls_bn(K), MT = cls_mt(K), SPS = cls_sps(K);
  static_assert(MT == 1 || SPS == 1 || SPS == 2, "the MT2 weight maps cover SPS 1 and 2");
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = claim_unit(q, work)) {
    const int4 tile = tiles[plan[PLAN_FIRST + K] + (w - base) / mtiles];
    const Unit u{tile.x, tile.y, tile.z, (w - base) % mtiles};
    const uint64_t policy = weight_cache_policy(tile.w != 0);
    const uint8_t* src = wpk + (size_t)(u.e * chunks + u.mt * MT) * KT * CHUNK_BYTES;
    for (int kt = 0; kt < KT; kt += SPS) {
      mbar_wait(&empty[s], ph ^ 1);
      mbar_expect_tx(&full[s], SPS * (BN * 128 + MT * CHUNK_BYTES));
      const uint32_t st = sS + s * STAGE_BYTES;
#pragma unroll
      for (int j = 0; j < SPS; ++j) tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, u.row0);
      if constexpr (MT == 2) {
        tma_load_3d(st + SPS * BN * 128, &maps.w[SPS - 1], &full[s], 0, kt * (CHUNK_BYTES / 128),
                    u.e * chunks + u.mt * MT, policy);
      } else {
#pragma unroll
        for (int h = 0; h < MT; ++h)
          bulk_load(st + SPS * BN * 128 + h * SPS * CHUNK_BYTES, src + ((size_t)h * KT + kt) * CHUNK_BYTES,
                    SPS * CHUNK_BYTES, &full[s], policy);
      }
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
  }
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = claim_unit(q, work)) {
      const int ui = units - halves + ((w - end) >> 1), hh = (w - end) & 1;
      const int4 tile = tiles[plan[PLAN_FIRST + K] + ui / mtiles];
      const uint64_t policy = weight_cache_policy(tile.w != 0);
      const int chunk = tile.z * chunks + ui % mtiles;
      for (int kt = 0; kt < KT; kt += SPS_H) {
        mbar_wait(&empty[s], ph ^ 1);
        mbar_expect_tx(&full[s], H_STAGE_TX);
        const uint32_t st = sS + s * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < SPS_H; ++j)
          tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, tile.x);
        tma_load_4d(st + SPS_H * BN * 128, &maps.h[0], &full[s], 0, H_CODE_ROWS * hh, kt, chunk, policy);
        tma_load_4d(st + SPS_H * (BN * 128 + H_CODE_BYTES), &maps.h[1], &full[s], 0,
                    CHUNK_CODES / 128 + H_SCALE_ROWS * hh, kt, chunk, policy);
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    }
    base = end + 2 * halves;
  } else {
    produce_class<K + 1, STAGES>(plan, tiles, chunks, h_units, w, base, q, work, maps, wpk, sS, full, empty, s, ph);
  }
}

// The other consumer warpgroup's BN8 half claim: this warp passes its stages, each once its copies
// have landed (so the warp's ring position and phase never run ahead of the producer's fills), and
// releases them unread: every stage still takes the 8 consumer warps' arrivals.
template <int STAGES>
__device__ __forceinline__ void pass_half(uint64_t* full, uint64_t* empty, int& s, uint32_t& ph, int lane) {
  for (int kt = 0; kt < KT / SPS_H; ++kt) {
    mbar_wait(&full[s], ph);
    release(&empty[s], lane);
    if (++s == STAGES) { s = 0; ph ^= 1; }
  }
}

// A consumer warpgroup's units of class K (w: its current unit, base: K's first unit), then those
// of the following classes; of the BN8 half claims it computes its own (half cw) and passes the rest.
template <int K, int STAGES, bool GLU, bool POS>
__device__ __forceinline__ void consume_class(const int* __restrict__ plan, const int4* __restrict__ tiles,
                                              int chunks, int h_units, int& w, int& base, UnitQueue& q,
                                              uint32_t sS, uint64_t* full, uint64_t* empty, int& s, uint32_t& ph,
                                              uint32_t so, uint64_t* staged, uint64_t* drained, uint32_t& eph,
                                              const float* __restrict__ gs, const __nv_bfloat16* __restrict__ nw,
                                              int cw, int warp, int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q, lane))
    consume_unit<cls_bn(K), MT, cls_sps(K), STAGES, GLU, POS>(class_unit(plan, tiles, K, w - base, mtiles), sS, full,
                                                              empty, s, ph, so, staged, drained, eph, gs, nw, cw,
                                                              warp, lane);
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = next_unit(q, lane)) {
      if (((w - end) & 1) == cw)
        consume_unit<cls_bn(K), MT, SPS_H, STAGES, GLU, POS, true>(
            class_unit(plan, tiles, K, units - halves + ((w - end) >> 1), mtiles), sS, full, empty, s, ph, so,
            staged, drained, eph, gs, nw, cw, warp, lane);
      else
        pass_half<STAGES>(full, empty, s, ph, lane);
    }
    base = end + 2 * halves;
  } else {
    consume_class<K + 1, STAGES, GLU, POS>(plan, tiles, chunks, h_units, w, base, q, sS, full, empty, s, ph, so,
                                           staged, drained, eph, gs, nw, cw, warp, lane);
  }
}

// Persistent grouped GEMM over the plan's units (tile class, n-tile of sorted routes, m-tile of
// weight rows), claimed one at a time from *work (UnitQueue). Warpgroup 0: producer (thread 0)
// and the two consumers' drain warps (warps 1, 2). Warpgroups 1-2: consumers. Every stage of the
// ring holds SPS k steps of a unit: their activation rows (BN x 64 BF16, 128B swizzle each) and
// then the MT packed weight chunks. POS: the bank's block scales are all positive normals
// (decode_tile). h_units: units of the BN8 class claimed as two half claims each (bn8_halves).
template <int STAGES, bool GLU, bool POS>
__global__ void __launch_bounds__(384, 1) expert_gemm(const __grid_constant__ ActMaps maps,
                                                      const uint8_t* __restrict__ wpk,
                                                      const float* __restrict__ gs,
                                                      const int* __restrict__ plan,
                                                      const int4* __restrict__ tiles,
                                                      __nv_bfloat16* __restrict__ out, int chunks,
                                                      const __nv_bfloat16* __restrict__ nw,
                                                      float* __restrict__ ss, int* __restrict__ work, int h_units) {
  constexpr int OUT_BYTES = out_bytes<GLU>();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sS = (raw + 1023u) & ~1023u;  // TMA 128B-swizzled tiles need 1024-byte alignment
  const uint32_t sO = sS + STAGES * STAGE_BYTES;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw + (sO + 2 * OUT_BYTES - raw));
  uint64_t* empty = full + STAGES;
  uint64_t* staged = empty + STAGES;  // per consumer warpgroup: its staging holds a finished unit
  uint64_t* drained = staged + 2;     // per consumer warpgroup: its drain warp has copied it out
  UnitQueue q{reinterpret_cast<int*>(drained + 2 + 2 * UQ), drained + 2, drained + 2 + UQ, 0, 0};
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 8);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(&staged[k], 1);
      mbar_init(&drained[k], 1);
    }
    for (int d = 0; d < UQ; ++d) {
      mbar_init(&q.ufull[d], 1);
      mbar_init(&q.uempty[d], UQ_READERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  int s = 0, base = 0;
  uint32_t ph = 0, eph = 0;

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (threadIdx.x == 0) {
#pragma unroll
      for (int k = 0; k < NCLS; ++k)
        asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.m[k])) : "memory");
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.w[k])) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.h[k])) : "memory");
      }
      int w = claim_unit(q, work);
      produce_class<0, STAGES>(plan, tiles, chunks, h_units, w, base, q, work, maps, wpk, sS, full, empty, s, ph);
    } else if (warp == 1 || warp == 2) {
      const int cw = warp - 1;
      const uint32_t so = sO + cw * OUT_BYTES;
      int w = next_unit(q, lane);
      drain_class<0, GLU>(plan, tiles, chunks, h_units, w, base, q, so, staged, drained, eph, out, ss, cw, lane);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = (warp >> 2) - 1;
  const uint32_t so = sO + cw * OUT_BYTES;
  int w = next_unit(q, lane);
  consume_class<0, STAGES, GLU, POS>(plan, tiles, chunks, h_units, w, base, q, sS, full, empty, s, ph, so, staged,
                                     drained, eph, gs, nw, cw, warp, lane);
}

constexpr int ROUTE_THREADS = 1024;
constexpr int ROUTE_PER_THREAD = 8;                              // route_plan_kernel (one CTA)
constexpr int ROUTE_PLAN_MAX = ROUTE_THREADS * ROUTE_PER_THREAD;  // routes route_plan_kernel takes alone
// route_count_kernel / route_scatter_kernel (more than ROUTE_PLAN_MAX routes): 2 routes a thread, so
// 4x the CTAs of 8 a thread and a 4x shorter shared-atomic chain on each CTA's 32 expert counters.
constexpr int ROUTE_MULTI_PER_THREAD = 2;
constexpr int ROUTE_CHUNK = ROUTE_THREADS * ROUTE_MULTI_PER_THREAD;  // routes per count / scatter CTA

// Routes per local expert ((id - local_start) mod 256 < 32) into counts[0..31] (zeroed before).
__global__ void __launch_bounds__(ROUTE_THREADS) route_count_kernel(const int* __restrict__ ids, int n_routes,
                                                                    const int* __restrict__ local_start,
                                                                    int* __restrict__ counts) {
  __shared__ int s_cnt[MAXE];
  const int tid = threadIdx.x;
  if (tid < MAXE) s_cnt[tid] = 0;
  __syncthreads();
  const int lo = local_start[0];
  const int base = blockIdx.x * ROUTE_CHUNK;
#pragma unroll
  for (int i = 0; i < ROUTE_MULTI_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < MAXE && s_cnt[tid] > 0) atomicAdd(&counts[tid], s_cnt[tid]);
}

// Tile class of an expert's remainder n-tile (rem = routes mod 256 > 0): the narrowest class
// that holds it.
__device__ __forceinline__ int remainder_class(int rem) {
  int k = CLS_FULL;
#pragma unroll
  for (int i = 1; i < NCLS; ++i)
    if (cls_bn(i) >= rem) k = i;  // widths descend: the last class that holds it is the narrowest
  return k;
}

// Warp 0, lane e: the exclusive prefix sum of the 32 experts' route counts.
__device__ __forceinline__ int exclusive_offset(int e, int cnt) {
  int incl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (e >= o) incl += v;
  }
  return incl - cnt;
}

// kSplit[tail], tail 257..1023 routes: the tail's ceil(tail / 256) tile classes, 5 bits each, widest
// first, picked by _split_table's per-class cost model (Python, fixed at build time). Global, not
// __constant__: the lanes' different tails would serialize cold constant-cache misses (route_plan
// 5.8 -> 9.7 us on slot 7), while one __ldg issues them together.
__device__ const unsigned int kSplit[1024] = {@SPLIT_TABLE@};

// Warp 0, lane e: expert e's route count and sorted offset -> the GEMMs' tile plan: per class its
// n-tile count and first tile, and per n-tile {first sorted row, valid routes, expert}. Up to 256
// routes take the narrowest class that holds them; longer experts take 256-route tiles down to a
// 257..1023-route tail, whose ceil(tail / 256) classes come from kSplit. Rows fill the expert's
// tiles widest first, so only its narrowest tile can be partial and none is empty. Lane 0 also
// zeroes the GEMMs' unit counters.
__device__ __forceinline__ void write_plan(int e, int cnt, int off, int* __restrict__ plan,
                                           int4* __restrict__ tiles) {
  int peel = 0, code = 0, ntab = 0;
  if (cnt > 256) {
    peel = cnt >= 1024 ? (cnt >> 8) - 3 : 0;
    const int tail = cnt - 256 * peel;
    code = __ldg(&kSplit[tail]);
    ntab = (tail + 255) >> 8;
  } else if (cnt > 0) {
    code = cnt == 256 ? CLS_FULL : remainder_class(cnt);
    ntab = 1;
  }
  int first = 0, row = 0;
#pragma unroll
  for (int k = 0; k < NCLS; ++k) {
    int n = k == CLS_FULL ? peel : 0;
    for (int j = 0; j < ntab; ++j) n += ((code >> (5 * j)) & 31) == k;
    int ti = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, ti, o);
      if (e >= o) ti += v;
    }
    const int at = first + ti - n;
    for (int i = 0; i < n; ++i) {
      const int v = min(cls_bn(k), cnt - row);
      tiles[at + i] = make_int4(off + row, v, e, cnt <= 256);
      row += v;
    }
    const int tot = __shfl_sync(0xffffffffu, ti, 31);
    if (e == 0) {
      plan[k] = tot;
      plan[PLAN_FIRST + k] = first;
    }
    first += tot;
  }
  if (e == 0) {
    plan[PLAN_WORK] = 0;
    plan[PLAN_WORK + 1] = 0;
  }
}

// Each route's position in expert-sorted order (-1 for other GPUs' experts): the expert's
// offset, plus this CTA's chunk of it (reserved through the cursors counts[32..63], zeroed
// before), plus the route's rank inside the CTA; zeroes that position's sum of squares. CTA 0
// also writes the GEMMs' tile plan.
__global__ void __launch_bounds__(ROUTE_THREADS) route_scatter_kernel(const int* __restrict__ ids, int n_routes,
                                                                      const int* __restrict__ local_start,
                                                                      int* __restrict__ counts,
                                                                      int* __restrict__ plan,
                                                                      int4* __restrict__ tiles,
                                                                      int* __restrict__ route_pos,
                                                                      float* __restrict__ ss) {
  __shared__ int s_base[MAXE], s_loc[MAXE], s_chunk[MAXE];
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int cnt = counts[tid];
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    s_loc[tid] = 0;
    if (blockIdx.x == 0) write_plan(tid, cnt, off, plan, tiles);
  }
  __syncthreads();
  const int lo = local_start[0];
  const int base = blockIdx.x * ROUTE_CHUNK;
  int ex[ROUTE_MULTI_PER_THREAD], rank[ROUTE_MULTI_PER_THREAD];
#pragma unroll
  for (int i = 0; i < ROUTE_MULTI_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    ex[i] = MAXE;
    rank[i] = 0;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) {
        ex[i] = e;
        rank[i] = atomicAdd(&s_loc[e], 1);
      }
    }
  }
  __syncthreads();
  if (tid < MAXE) s_chunk[tid] = s_loc[tid] > 0 ? atomicAdd(&counts[MAXE + tid], s_loc[tid]) : 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ROUTE_MULTI_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      int pos = -1;
      if (ex[i] < MAXE) {
        pos = s_base[ex[i]] + s_chunk[ex[i]] + rank[i];
        ss[pos] = 0.0f;
      }
      route_pos[r] = pos;
    }
  }
}

// All routes in one CTA (n_routes <= ROUTE_PLAN_MAX): route_count_kernel and route_scatter_kernel
// in one launch, counting in shared memory, so there are no global counters to zero first.
__global__ void __launch_bounds__(ROUTE_THREADS) route_plan_kernel(const int* __restrict__ ids, int n_routes,
                                                                   const int* __restrict__ local_start,
                                                                   int* __restrict__ plan, int4* __restrict__ tiles,
                                                                   int* __restrict__ route_pos,
                                                                   float* __restrict__ ss) {
  __shared__ int s_cnt[MAXE], s_base[MAXE];
  const int tid = threadIdx.x;
  if (tid < MAXE) s_cnt[tid] = 0;
  __syncthreads();
  const int lo = local_start[0];
  int ex[ROUTE_PER_THREAD], rank[ROUTE_PER_THREAD];
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = i * ROUTE_THREADS + tid;
    ex[i] = MAXE;
    rank[i] = 0;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) {
        ex[i] = e;
        rank[i] = atomicAdd(&s_cnt[e], 1);
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int cnt = s_cnt[tid];
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    write_plan(tid, cnt, off, plan, tiles);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      int pos = -1;
      if (ex[i] < MAXE) {
        pos = s_base[ex[i]] + rank[i];
        ss[pos] = 0.0f;
      }
      route_pos[r] = pos;
    }
  }
}

// One CTA (256 threads x 16 columns) per token: x * rsqrt(mean(x^2) + eps) * (1 + w) in FP32,
// rounded to BF16 once and written to the sorted position of each of the token's local routes.
// Bit-exact vs the 512-thread form: thread tid covers old threads tid and tid+256 (cols tid*8
// and tid*8+2048); warp w reduces both old-warp partials into s_red[w] and s_red[w+8].
__global__ void __launch_bounds__(256) gather_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const __nv_bfloat16* __restrict__ w,
                                                          const int* __restrict__ route_pos,
                                                          __nv_bfloat16* __restrict__ xs, float eps) {
  __shared__ float s_red[16];
  const int t = blockIdx.x, tid = threadIdx.x, col0 = tid * 8, warp = tid >> 5, lane = tid & 31;
  const int col1 = col0 + 2048;
  int p[8];
  bool any = false;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    p[k] = route_pos[t * 8 + k];
    any |= p[k] >= 0;
  }
  if (!any) return;
  const uint4 raw0 = *reinterpret_cast<const uint4*>(x + (size_t)t * HD + col0);
  const uint4 raw1 = *reinterpret_cast<const uint4*>(x + (size_t)t * HD + col1);
  const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
  const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
  float v0[8], v1[8], ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] = __bfloat162float(b0[i]);
    ss0 += v0[i] * v0[i];
    v1[i] = __bfloat162float(b1[i]);
    ss1 += v1[i] * v1[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
  if (lane == 0) {
    s_red[warp] = ss0;
    s_red[warp + 8] = ss1;
  }
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += s_red[i];
  const float r = rsqrtf(tot * (1.0f / HD) + eps);
  const uint4 wraw0 = *reinterpret_cast<const uint4*>(w + col0);
  const uint4 wraw1 = *reinterpret_cast<const uint4*>(w + col1);
  const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wraw0);
  const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wraw1);
  uint4 packed0, packed1;
  __nv_bfloat162* pb0 = reinterpret_cast<__nv_bfloat162*>(&packed0);
  __nv_bfloat162* pb1 = reinterpret_cast<__nv_bfloat162*>(&packed1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pb0[i] = __floats2bfloat162_rn(v0[2 * i] * r * (1.0f + __bfloat162float(wb0[2 * i])),
                                   v0[2 * i + 1] * r * (1.0f + __bfloat162float(wb0[2 * i + 1])));
    pb1[i] = __floats2bfloat162_rn(v1[2 * i] * r * (1.0f + __bfloat162float(wb1[2 * i])),
                                   v1[2 * i + 1] * r * (1.0f + __bfloat162float(wb1[2 * i + 1])));
  }
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (p[k] >= 0) {
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * HD + col0) = packed0;
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * HD + col1) = packed1;
    }
}

// Grid (tokens,) of 512 threads x 8 columns: (1 + w) RMSNorm of each local route's whole BF16
// row, times its FP32 route weight, summed in FP32 and stored BF16. No local route: zero row.
// Each route's sum of squares of y (1 + w) is taken here from the stored BF16 row (as SGLang's
// fused_post_expert_norm_weighted_sum does): per-thread FP32 partials over its 8 columns, a
// warp reduce, then one thread per route sums the 16 warps' partials in fixed order. The
// second pass reads the same 16 bytes again (an L1 hit: this thread loaded them in the first
// pass), so no row stays in registers across the barriers. The positions are CTA-uniform.
__device__ __forceinline__ uint4 ldg128_again(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__global__ void __launch_bounds__(512) combine_kernel(const __nv_bfloat16* __restrict__ y,
                                                      const int* __restrict__ route_pos,
                                                      const float* __restrict__ ss,
                                                      const float* __restrict__ tw,
                                                      const __nv_bfloat16* __restrict__ nw,
                                                      __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float s_sc[8];
  __shared__ int s_p[8];
  __shared__ float s_red[16][8];
  __shared__ float s_tw[8];
  const int t = blockIdx.x, tid = threadIdx.x, col = tid * 8, warp = tid >> 5, lane = tid & 31;
  if (tid < 8) {
    s_p[tid] = route_pos[t * 8 + tid];
    s_tw[tid] = tw[t * 8 + tid];
  }
  float w1[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + col);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) w1[i] = 1.0f + __bfloat162float(b[i]);
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = s_p[k];
    if (p >= 0) {
      const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)p * HD + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
      float part = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float z = __bfloat162float(b[i]) * w1[i];
        part = fmaf(z, z, part);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
      if (lane == 0) s_red[warp][k] = part;
    }
  }
  __syncthreads();
  if (tid < 8) {
    float sc = 0.0f;
    if (s_p[tid] >= 0) {  // s_red[.][tid] was written only for a present route
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += s_red[w][tid];
      sc = s_tw[tid] * rsqrtf(tot * (1.0f / HD) + eps);
    }
    s_sc[tid] = sc;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = s_p[k];
    if (p >= 0) {
      const float sc = s_sc[k];
      const uint4 raw = ldg128_again(y + (size_t)p * HD + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] += __bfloat162float(b[i]) * sc;
    }
  }
  uint4 packed;
  __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) pb[i] = __floats2bfloat162_rn(o[2 * i] * w1[2 * i], o[2 * i + 1] * w1[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + (size_t)t * HD + col) = packed;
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

// [rows, 4096] BF16 row-major, boxes of 64 columns x box_rows rows, 128B swizzle, OOB rows zero.
CUtensorMap act_map(void* ptr, uint64_t rows, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)HD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)HD * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

// The packed bank uint8 [E, chunks, KT, CHUNK_BYTES] as 3D bytes: 128-byte rows (dim 0), the KT
// k steps' CHUNK_BYTES / 128 rows each of a 128-row chunk (dim 1, stride 128) and the E * chunks
// chunks (dim 2, stride KT * CHUNK_BYTES). The box of SPS * CHUNK_BYTES / 128 rows x 2 chunks at
// (0, kt * CHUNK_BYTES / 128, e * chunks + 2 mt) holds the MT = 2 unit's k steps kt .. kt + SPS - 1
// of chunks 2 mt and 2 mt + 1; TMA writes it chunk-major without swizzle, chunk h at
// h * SPS * CHUNK_BYTES: the bytes and order of the two bulk copies it replaces. Depends on the
// weight tensor only.
CUtensorMap weight_map(const torch::Tensor& wp, uint32_t sps) {
  static_assert(CHUNK_BYTES % 128 == 0, "128-byte weight rows");
  constexpr uint32_t ROWS = CHUNK_BYTES / 128;
  TORCH_CHECK(wp.dim() == 4 && wp.size(1) % 2 == 0 && wp.size(2) == KT && wp.size(3) == CHUNK_BYTES &&
                  wp.is_contiguous() && reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0,
              "unexpected packed weight bank");
  CUtensorMap m;
  cuuint64_t dims[3] = {128, (cuuint64_t)KT * ROWS, (cuuint64_t)(wp.size(0) * wp.size(1))};
  cuuint64_t strides[2] = {128, (cuuint64_t)KT * CHUNK_BYTES};
  cuuint32_t box[3] = {128, ROWS * sps, 2};
  cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, wp.data_ptr(), dims, strides, box,
                                          es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

// The packed bank as 4D bytes: 128-byte rows (dim 0), the CHUNK_BYTES / 128 rows of one k step's
// chunk (dim 1, stride 128), the KT k steps (dim 2, stride CHUNK_BYTES) and the E * chunks chunks
// (dim 3, stride KT * CHUNK_BYTES). The box of rows x SPS_H k steps at (0, r, kt, e * chunks + mt)
// holds rows r .. r + rows - 1 of k steps kt .. kt + SPS_H - 1 of the chunk, k step major: with
// rows = H_CODE_ROWS at r = 16 h, half h's codes; with rows = H_SCALE_ROWS at r = 32 + 2 h, its
// scales. Depends on the weight tensor only.
CUtensorMap half_weight_map(const torch::Tensor& wp, uint32_t rows) {
  constexpr uint32_t ROWS = CHUNK_BYTES / 128;
  TORCH_CHECK(wp.dim() == 4 && wp.size(2) == KT && wp.size(3) == CHUNK_BYTES && wp.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0,
              "unexpected packed weight bank");
  CUtensorMap m;
  cuuint64_t dims[4] = {128, ROWS, (cuuint64_t)KT, (cuuint64_t)(wp.size(0) * wp.size(1))};
  cuuint64_t strides[3] = {128, (cuuint64_t)CHUNK_BYTES, (cuuint64_t)KT * CHUNK_BYTES};
  cuuint32_t box[4] = {128, rows, SPS_H, 1};
  cuuint32_t es[4] = {1, 1, 1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, wp.data_ptr(), dims, strides, box,
                                          es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

ActMaps act_maps(void* ptr, uint64_t rows, const torch::Tensor& wp) {
  ActMaps maps;
  for (int k = 0; k < NCLS; ++k) maps.m[k] = act_map(ptr, rows, cls_bn(k));
  for (uint32_t sps = 1; sps <= 2; ++sps) maps.w[sps - 1] = weight_map(wp, sps);
  maps.h[0] = half_weight_map(wp, H_CODE_ROWS);
  maps.h[1] = half_weight_map(wp, H_SCALE_ROWS);
  return maps;
}

constexpr int STAGES13 = 5;
constexpr int STAGES2 = 4;

template <int STAGES, bool GLU, bool POS>
void launch_gemm_as(const ActMaps& maps, const torch::Tensor& wp, const torch::Tensor& gsv, const torch::Tensor& plan,
                    const torch::Tensor& tiles, void* out, const torch::Tensor& post_w, const torch::Tensor& ss,
                    int grid, int h_units, cudaStream_t stream) {
  constexpr int smem = gemm_smem_bytes<STAGES, GLU>();
  static_assert(smem <= 227 * 1024, "expert GEMM shared memory exceeds the SM90 limit");
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(expert_gemm<STAGES, GLU, POS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     smem) == cudaSuccess, "expert GEMM shared-memory opt-in failed");
    configured = true;
  }
  // the w13 GEMM (GLU) claims units through plan[PLAN_WORK], the w2 GEMM through the next word
  expert_gemm<STAGES, GLU, POS><<<grid, 384, smem, stream>>>(
      maps, wp.data_ptr<uint8_t>(), gsv.data_ptr<float>(), plan.data_ptr<int>(),
      reinterpret_cast<const int4*>(tiles.data_ptr<int>()), reinterpret_cast<__nv_bfloat16*>(out), (int)wp.size(1),
      reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()), ss.data_ptr<float>(),
      plan.data_ptr<int>() + PLAN_WORK + (GLU ? 0 : 1), h_units);
}

template <int STAGES, bool GLU>
void launch_gemm(const ActMaps& maps, const torch::Tensor& wp, const torch::Tensor& gsv, const torch::Tensor& plan,
                 const torch::Tensor& tiles, void* out, const torch::Tensor& post_w, const torch::Tensor& ss, int grid,
                 int h_units, bool pos, cudaStream_t stream) {
  if (pos) launch_gemm_as<STAGES, GLU, true>(maps, wp, gsv, plan, tiles, out, post_w, ss, grid, h_units, stream);
  else launch_gemm_as<STAGES, GLU, false>(maps, wp, gsv, plan, tiles, out, post_w, ss, grid, h_units, stream);
}

}  // namespace

void moe_route(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor plan,
               torch::Tensor tiles, torch::Tensor route_pos, torch::Tensor ss) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n_routes = (int)ids.numel();
  TORCH_CHECK(tiles.size(0) >= n_routes / 256 + 2 * MAXE && tiles.size(1) == 4, "tile plan too small");
  if (n_routes <= ROUTE_PLAN_MAX) {
    route_plan_kernel<<<1, ROUTE_THREADS, 0, stream>>>(
        ids.data_ptr<int>(), n_routes, local_start.data_ptr<int>(), plan.data_ptr<int>(),
        reinterpret_cast<int4*>(tiles.data_ptr<int>()), route_pos.data_ptr<int>(), ss.data_ptr<float>());
  } else {
    // counts arrives zeroed (the caller zeroes it on the routing stream, off the critical path).
    const int route_blocks = (n_routes + ROUTE_CHUNK - 1) / ROUTE_CHUNK;
    route_count_kernel<<<route_blocks, ROUTE_THREADS, 0, stream>>>(ids.data_ptr<int>(), n_routes,
                                                                   local_start.data_ptr<int>(),
                                                                   counts.data_ptr<int>());
    route_scatter_kernel<<<route_blocks, ROUTE_THREADS, 0, stream>>>(
        ids.data_ptr<int>(), n_routes, local_start.data_ptr<int>(), counts.data_ptr<int>(), plan.data_ptr<int>(),
        reinterpret_cast<int4*>(tiles.data_ptr<int>()), route_pos.data_ptr<int>(), ss.data_ptr<float>());
  }
}

void moe_forward(torch::Tensor pooled, torch::Tensor pre_w, torch::Tensor tw,
                 torch::Tensor w13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor gs2,
                 torch::Tensor post_w, torch::Tensor plan, torch::Tensor tiles, torch::Tensor route_pos,
                 torch::Tensor ss, torch::Tensor xs, torch::Tensor inter, torch::Tensor out,
                 int64_t grid, bool pos13, bool pos2) {
  TORCH_CHECK(pooled.size(1) == HD && w13p.size(0) == MAXE && w2p.size(0) == MAXE, "unexpected expert shapes");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int tokens = (int)pooled.size(0);
  gather_norm_kernel<<<tokens, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()), route_pos.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), 1e-5f);
  const uint64_t rows = (uint64_t)xs.size(0);
  // BN8 half claims up to 4096 tokens (a shape rule); above, every BN8 unit is claimed whole.
  const int h_units = tokens <= 4096 ? BN8_HALF_UNITS : 0;
  launch_gemm<STAGES13, true>(act_maps(xs.data_ptr(), rows, w13p), w13p, gs13, plan, tiles, inter.data_ptr(), post_w,
                              ss, (int)grid, h_units, pos13, stream);
  launch_gemm<STAGES2, false>(act_maps(inter.data_ptr(), rows, w2p), w2p, gs2, plan, tiles, xs.data_ptr(), post_w, ss,
                              (int)grid, h_units, pos2, stream);
  combine_kernel<<<tokens, 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), route_pos.data_ptr<int>(), ss.data_ptr<float>(),
      tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f);
}
"""


def _build():
    widths = EXPERT_TILE_WIDTHS_LONG
    source = _CUDA_HEAD + "".join(_wgmma_src(n) for n in widths) + _CUDA_BODY
    for key, value in (("@NCLS@", len(widths)), ("@TILE_WIDTHS@", ", ".join(map(str, widths))),
                       ("@PLAN_FIRST@", PLAN_FIRST_LONG), ("@SYNC_MAX_BN@", EXPERT_SYNC_MAX_N),
                       ("@SPLIT_TABLE@", ", ".join(map(str, _split_table(widths, 5))))):
        source = source.replace(key, str(value))
    return load_inline(
        name="okc_t1088_w2ss_stk5p_rt",
        cpp_sources=_CPP,
        cuda_sources=source,
        functions=["moe_route", "moe_forward"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )

# Up to this many tokens (the router kernel's and the single-CTA route plan's short-block bound) the
# experts run in the fused module: judge-router K40 of fx1 857751c9 vs emurs, T753 B1 -1.2 us and
# T3012 +2.8 us, so longer blocks keep the row's two launches.
FUSED_EXPERT_MAX_TOKENS = 1024

_CPP_FUSED = r"""
void moe_route(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor plan,
               torch::Tensor tiles, torch::Tensor tile_cnt, torch::Tensor route_pos, torch::Tensor ss);
void moe_forward(torch::Tensor pooled, torch::Tensor pre_w, torch::Tensor tw,
                 torch::Tensor w13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor gs2,
                 torch::Tensor post_w, torch::Tensor plan, torch::Tensor tiles, torch::Tensor tile_cnt,
                 torch::Tensor route_pos, torch::Tensor ss, torch::Tensor xs, torch::Tensor inter, torch::Tensor out,
                 int64_t grid, bool pos13, bool pos2);
"""


_CUDA_BODY_FUSED = r"""
// The decoded BF16 fragments hold code * scale / frag_unscale<POS>(); the epilogue multiplies it
// back with the FP32 global scale. POS: every E4M3 block scale of the bank is a positive normal
// (checked once in prepare), so the scale needs fewer integer ops.
template <bool POS>
__host__ __device__ constexpr float frag_unscale() { return POS ? 4194304.0f : 256.0f; }  // 2^22, 2^8

// Select words let all 16 code operands use a single masked view. No code bit is dropped.
__device__ __forceinline__ uint32_t hot_select(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x80C180C1, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// Same logical m16k64 fragment as the original prefill decoder. Packed words now span
// pairs of k16 steps; scale words contain [j0lo,j1lo,j0hi,j1hi], rotated left four bits.
template <bool POS>
__device__ __forceinline__ void decode_tile(uint4 cw, uint2 sc, uint32_t (&a)[4][4]) {
  const uint32_t C119 = 0x7B007B00u;  // BF16 2^119 in both halves
  const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sw = (j < 2) ? sc.x : sc.y;
    const uint32_t v = (j & 1) ? __funnelshift_r(sw, sw, 8) : sw;
    uint32_t S;
    if constexpr (POS) {
      uint32_t bias;
      asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
      asm("lop3.b32 %0, %1, 0x07F007F0, %2, 0xEA;" : "=r"(S) : "r"(v), "r"(bias));
    } else {
      const uint32_t bits = (v & 0x07F007F0u) | ((v << 4) & 0x80008000u);
      S = bmul2(bmul2(bits, C119), C119);  // scale * 2^118
    }
    const uint32_t lo = words[2 * (j >> 1)], hi = words[2 * (j >> 1) + 1];
    const uint32_t selected = hot_select(lo, hi);
    const uint32_t ra = ((j & 1) ? selected << 6 : selected) & 0x81C081C0u;
    const uint32_t rb = ((j & 1) ? hi << 2 : lo << 4) & 0x81C081C0u;
    const uint32_t rc = ((j & 1) ? __funnelshift_r(hi, hi, 8) : __funnelshift_r(lo, lo, 6)) & 0x81C081C0u;
    const uint32_t rd = ((j & 1) ? __funnelshift_r(hi, hi, 4) : __funnelshift_r(lo, lo, 2)) & 0x81C081C0u;
    a[j][0] = bmul_scale<false>(ra, S);
    a[j][1] = bmul_scale<true>(rb, S);
    a[j][2] = bmul_scale<false>(rc, S);
    a[j][3] = bmul_scale<true>(rd, S);
  }
}

__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}

// The stage's SPS k steps for the MT m64 tiles of a consumer warpgroup (a: the stage's
// shared-memory address; per-tile code and scale offsets of its first k step, the next k step's
// chunk CHUNK_BYTES further).
template <int SPS, int MT, bool POS>
__device__ __forceinline__ void load_decode(uint32_t a, const uint32_t (&code_off)[MT],
                                            const uint32_t (&scale_off)[MT], uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int j = 0; j < SPS; ++j)
#pragma unroll
    for (int i = 0; i < MT; ++i)
      decode_tile<POS>(lds128(a + code_off[i] + j * CHUNK_BYTES), lds64(a + scale_off[i] + j * CHUNK_BYTES), af[j][i]);
}

// One wgmma group over the stage's SPS k steps; k step j's activation tile is the stage's j-th
// BN x 64 tile.
template <int BN, int MT, int SPS>
__device__ __forceinline__ void issue_step(float (&acc)[MT][BN / 2], const uint32_t (&af)[SPS][MT][4][4],
                                           uint32_t stage) {
  wgmma_fence();
#pragma unroll
  for (int j = 0; j < SPS; ++j) {
    const uint64_t desc = smem_desc(stage + j * BN * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int i = 0; i < MT; ++i) wgmma_bn<BN>(acc[i], af[j][i][jj], desc + 2 * jj);
    }
  }
  wgmma_commit();
}

// Keeps a fragment buffer's registers live (and unmoved) until the wgmma group reading it is done.
template <int SPS, int MT>
__device__ __forceinline__ void hold(uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int t = 0; t < SPS; ++t)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(af[t][i][j][r]) :: "memory");
}

__device__ __forceinline__ void release(uint64_t* bar, int lane) {
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}

// One GEMM work unit of a class: the n-tile's first sorted route row0 and its valid routes,
// expert e and m-tile mt (of 128 MT weight rows). Units are numbered class by class in plan
// order, inside a class n-tile major, m-tile minor; CTA b takes units b, b + grid, ...
struct Unit {
  int row0, valid, e, mt;
};

__device__ __forceinline__ Unit class_unit(const int* plan, const int4* tiles, int k, int u, int mtiles) {
  const int i = u / mtiles;
  const int4 t = tiles[plan[PLAN_FIRST + k] + i];
  return {t.x, t.y, t.z, u - i * mtiles};
}

// Staged epilogue row of one consumer warpgroup (MT m64 tiles): 32 MT SwiGLU features (w13) or
// 64 MT output rows (w2) of BF16, padded by 16 bytes so stmatrix rows spread over all banks.
template <int MT, bool GLU>
constexpr int out_row_bytes() { return (GLU ? 64 : 128) * MT + 16; }

// One consumer warpgroup's staging buffer: the largest class's BN staged rows.
template <bool GLU>
constexpr int out_bytes() {
  int m = 0;
  for (int k = 0; k < NCLS; ++k) {
    const int b = cls_bn(k) * ((GLU ? 64 : 128) * cls_mt(k) + 16);
    m = b > m ? b : m;
  }
  return m;
}

// expert_fused's shared memory, offsets from the 1024-aligned ring base sS. w13 phase: STAGES13
// ring stages, then the two consumer warpgroups' w13 staging buffers (SO13). w2 phase: the first
// STAGES2 of those stages, then the two w2 staging buffers (SO2), over w13's last stage and its
// staging. Both phases: the barrier block (BAR_OFF), w13's layout: the ring's full/empty barriers
// (STAGES13 each), each consumer warpgroup's staged/drained pair, the unit queue's full/empty
// barriers and slots, and xfer (both drain warps are done with w13's staging).
constexpr int STAGES13 = 5;
constexpr int STAGES2 = 4;
constexpr int SO13 = STAGES13 * STAGE_BYTES;
constexpr int SO2 = STAGES2 * STAGE_BYTES;
constexpr int BAR_OFF = SO13 + 2 * out_bytes<true>();
constexpr int XFER_OFF = 2 * STAGES13 * 8 + 4 * 8 + 2 * UQ * 8 + UQ * 4;  // from BAR_OFF
constexpr int FUSED_SMEM = 1024 + BAR_OFF + XFER_OFF + 8;
static_assert(STAGES2 + 1 == STAGES13, "the ring sheds its last stage at the switch");
static_assert(SO2 + 2 * out_bytes<false>() <= BAR_OFF, "w2 staging ends below the barrier block");
static_assert(SO2 % 1024 == 0 && SO13 % 1024 == 0 && BAR_OFF % 8 == 0 && XFER_OFF % 8 == 0, "alignment");
static_assert(FUSED_SMEM <= 227 * 1024, "expert_fused shared memory exceeds the SM90 limit");

// The narrowest classes (BN <= SYNC_MAX_BN, EXPERT_SYNC_MAX_N) multiply with mma.sync instead of
// wgmma: a unit's cost there is the weight decode plus a fixed cost per wgmma that does not shrink
// with N (BN8 units took 11.4 us against a 1.1 us tensor floor), while mma.sync.m16n8k16 issues
// from the same A fragments (wgmma's per-warp A layout is mma.m16n8k16's) between decode
// instructions.
constexpr int SYNC_MAX_BN = @SYNC_MAX_BN@;

// d (one m16 x n8 accumulator fragment) += a (m16 x k16) x b (k16 x n8), BF16 in, FP32 out.
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four 8x8 BF16 matrices (lane l addresses row l % 8 of matrix l / 8).
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// One consumer warpgroup's share of one unit of class (BN, MT): mainloop over the 64 k steps of
// the stage ring (s, ph advance), then the epilogue into the warpgroup's staging buffer so, which
// its drain warp copies out (staged/drained barriers, phase bit eph). Consumer cw owns weight rows
// 64 MT cw .. 64 MT (cw + 1) - 1 of the unit's 128 MT rows as MT m64 wgmma tiles (warp q: m16
// tile q of each). HALF: a BN8 half claim of consumer cw (the caller's h == cw), its stage laid out
// as the producer's half-claim loop writes it: the codes and scales of m16 tile 4 cw + q sit at the
// same offsets inside the half's 16 + 2 bank rows as m16 tile q, so a lane reads the bytes the full
// unit's stage gives it, k step by k step. w2 (expert_fused's second phase): the staging buffer
// overlays w13's, so the first write also waits for xfer's first phase (both drain warps are done
// with w13's staging; a completed phase, the wait passes at once for every later unit).
template <int BN, int MT, int SPS, int STAGES, bool GLU, bool POS, bool HALF = false>
__device__ __forceinline__ void consume_unit(const Unit& u, uint32_t sS, uint64_t* full, uint64_t* empty, int& s,
                                             uint32_t& ph, uint32_t so, uint64_t* staged, uint64_t* drained,
                                             uint64_t* xfer, uint32_t& eph, const float* __restrict__ gs,
                                             const __nv_bfloat16* __restrict__ nw, int cw, int warp, int lane) {
  constexpr int BM = 128 * MT;
  constexpr int A_OFF = SPS * BN * 128;  // weight chunks follow the stage's activation tiles
  constexpr int KTS = KT / SPS;          // stages per unit
  // bytes from a k step's codes (scales) to the next k step's
  constexpr int C_STEP = HALF ? H_CODE_BYTES : CHUNK_BYTES;
  constexpr int S_STEP = HALF ? H_SCALE_BYTES : CHUNK_BYTES;
  static_assert(KTS % 2 == 0 && SPS * (BN * 128 + MT * (HALF ? H_CODE_BYTES + H_SCALE_BYTES : CHUNK_BYTES)) <=
                                    STAGE_BYTES, "stage layout");
  static_assert(!HALF || (BN == 8 && MT == 1 && SPS == SPS_H && BN <= SYNC_MAX_BN), "half claims: BN8 mma.sync");
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  const int q = warp & 3, g = lane >> 2, c = lane & 3;
  const int mt = u.mt;
  // m64 tile gi = MT cw + i of the unit: chunk gi / 2, m16 tile 4 (gi % 2) + q inside it
  uint32_t code_off[MT], scale_off[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if constexpr (HALF) {
      code_off[i] = A_OFF + (q * 32 + lane) * 16;
      scale_off[i] = A_OFF + SPS * H_CODE_BYTES + q * 64 + g * 8;
    } else {
      const int gi = MT * cw + i;
      const int i16 = 4 * (gi & 1) + q;
      code_off[i] = A_OFF + (gi >> 1) * SPS * CHUNK_BYTES + (i16 * 32 + lane) * 16;
      scale_off[i] = A_OFF + (gi >> 1) * SPS * CHUNK_BYTES + CHUNK_CODES + i16 * 64 + g * 8;
    }
  }
  float acc[MT][BN / 2];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int r = 0; r < BN / 2; ++r) acc[i][r] = 0.0f;

  if constexpr (BN <= SYNC_MAX_BN) {
    // mma.sync: per stage, the codes, scales and B fragments (ldmatrix from the 128B-swizzled
    // activation tiles: row n's 16-byte chunk x sits at chunk x ^ (n % 8)) go to registers and the
    // stage is released at once; the decode and the mmas follow. Each k16 step of the stage
    // accumulates into its own set (accs[q]), so consecutive mmas do not wait on each other.
    static_assert(MT == 1, "mma.sync path: one m16 tile per warp");
    constexpr int NB = BN / 8;
    float accs[4][NB][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r) accs[q4][nb][r] = 0.0f;
    // ldmatrix row address of lane l: matrix l / 8 is the 16-byte chunk 4 h + l / 8 of row
    // 8 nb + l % 8 (h: k16 steps 2 h, 2 h + 1 of the k step)
    const int lr = lane & 7, lm = lane >> 3;
    for (int kt = 0; kt < KTS; ++kt) {
      mbar_wait(&full[s], ph);
      const uint32_t st = sS + s * STAGE_BYTES;
      uint4 cwd[SPS];
      uint2 scd[SPS];
      uint32_t bf[SPS][NB][2][4];
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        cwd[j] = lds128(st + code_off[0] + j * C_STEP);
        scd[j] = lds64(st + scale_off[0] + j * S_STEP);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int n = 8 * nb + lr;
#pragma unroll
          for (int h = 0; h < 2; ++h)
            ldsm_x4(st + j * BN * 128 + n * 128 + (((4 * h + lm) ^ (n & 7)) << 4), bf[j][nb][h]);
        }
      }
      release(&empty[s], lane);
      if (++s == STAGES) { s = 0; ph ^= 1; }
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        uint32_t a[4][4];
        decode_tile<POS>(cwd[j], scd[j], a);
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
          for (int nb = 0; nb < NB; ++nb)
            mma_16816(accs[q4][nb], a[q4], bf[j][nb][q4 >> 1][2 * (q4 & 1)], bf[j][nb][q4 >> 1][2 * (q4 & 1) + 1]);
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[0][4 * nb + r] = (accs[0][nb][r] + accs[1][nb][r]) + (accs[2][nb][r] + accs[3][nb][r]);
  } else {
    // Software pipeline: stage t + 1 is decoded while the wgmma group of stage t runs; a stage is
    // released once the group that read it has retired.
    uint32_t fa[SPS][MT][4][4], fb[SPS][MT][4][4];
    int sp = s;
    mbar_wait(&full[s], ph);
    load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fa);
    for (int kt = 0; kt < KTS; kt += 2) {
      issue_step<BN, MT, SPS>(acc, fa, sS + s * STAGE_BYTES);
      wgmma_wait1();
      if (kt > 0) {
        hold<SPS, MT>(fb);
        release(&empty[sp], lane);
      }
      sp = s;
      if (++s == STAGES) { s = 0; ph ^= 1; }
      mbar_wait(&full[s], ph);
      load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fb);

      issue_step<BN, MT, SPS>(acc, fb, sS + s * STAGE_BYTES);
      wgmma_wait1();
      hold<SPS, MT>(fa);
      release(&empty[sp], lane);
      sp = s;
      if (++s == STAGES) { s = 0; ph ^= 1; }
      if (kt + 2 < KTS) {
        mbar_wait(&full[s], ph);
        load_decode<SPS, MT, POS>(sS + s * STAGE_BYTES, code_off, scale_off, fa);
      }
    }
    wgmma_wait0();
#pragma unroll
    for (int i = 0; i < MT; ++i) fence_f(acc[i]);
    hold<SPS, MT>(fb);
    release(&empty[sp], lane);
  }

  // Epilogue: BF16 results staged per token row through shared memory (stmatrix, transposed);
  // the warpgroup's drain warp writes the valid routes' rows out while the next unit's mainloop
  // runs.
  const float gsc = gs[u.e] * frag_unscale<POS>();
  const int mm = lane >> 3, rr = lane & 7;
  constexpr int ROW_OUT = (GLU ? 64 : 128) * MT;  // staged bytes of a route row (its pad follows)
  if constexpr (!GLU) mbar_wait(xfer, 0);  // w13's drain warps have copied their last rows out
  mbar_wait(&drained[cw], eph ^ 1);  // the drain warp has copied the previous unit's rows out
  constexpr int NB = BN / 8;  // n8 blocks of the tile
  if constexpr (GLU) {
    const float ka = 0.5f * gsc;
    // thread holds gate (row g) and up (row g + 8) of feature 32 i + 8 q + g of this warpgroup;
    // n8 blocks go out four (x4), then two (x2), then one (x1) transposed matrices at a time
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto glu = [&](int j) {
        float h[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          // SwiGLU on the unscaled accumulators: with g = gsc * gq and u = gsc * uq,
          // g * sigmoid(g) * u = c * gq * uq * (1 + tanh(ka * gq)), c = gsc^2 / 2, ka = gsc / 2.
          // The stored value is that over c; prepare() folds c into the w2 global scale. One
          // MUFU.TANH (tanh.approx.f32, relative error 2^-11) and three FP32 ALU ops per element.
          const float gq = acc[i][4 * j + p];
          float t;
          asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(gq * ka));
          const float pq = gq * acc[i][4 * j + 2 + p];
          h[p] = fmaf(pq, t, pq);
        }
        return pack_bf16(h[0], h[1]);
      };
      const uint32_t col = (32 * i + 8 * q) * 2;
#pragma unroll
      for (int j0 = 0; j0 + 4 <= NB; j0 += 4)
        stsm_x4_t(so + (8 * (j0 + mm) + rr) * ROWB + col, glu(j0), glu(j0 + 1), glu(j0 + 2), glu(j0 + 3));
      if constexpr (NB % 4 >= 2) {
        constexpr int j0 = NB - NB % 4;
        stsm_x2_t(so + (8 * (j0 + (mm & 1)) + rr) * ROWB + col, glu(j0), glu(j0 + 1));
      }
      if constexpr (NB % 2) stsm_x1_t(so + (8 * (NB - 1) + rr) * ROWB + col, glu(NB - 1));
    }
  } else {
    // BF16 rows; combine_kernel takes each route's sum of squares from the stored rows.
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto rows = [&](int j, uint32_t& up, uint32_t& lo) {
        up = pack_bf16(acc[i][4 * j] * gsc, acc[i][4 * j + 1] * gsc);
        lo = pack_bf16(acc[i][4 * j + 2] * gsc, acc[i][4 * j + 3] * gsc);
      };
#pragma unroll
      for (int j0 = 0; j0 + 2 <= NB; j0 += 2) {
        uint32_t r[4];
        rows(j0, r[0], r[1]);
        rows(j0 + 1, r[2], r[3]);
        // matrix mm: n8 block j0 + mm / 2, rows (mm & 1) * 8 .. + 7 of the warp's m16 tile
        stsm_x4_t(so + (8 * (j0 + (mm >> 1)) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2,
                  r[0], r[1], r[2], r[3]);
      }
      if constexpr (NB % 2) {
        uint32_t up, lo;
        rows(NB - 1, up, lo);
        stsm_x2_t(so + (8 * (NB - 1) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2, up, lo);
      }
    }
  }
  bar_wg(1 + cw);  // every staged row (and pad) of the warpgroup is written
  if (threadIdx.x == 128 * (cw + 1)) mbar_arrive(&staged[cw]);
  eph ^= 1;
}

// Dynamic unit queue. The producer claims units from the GEMM's global counter (zeroed by the
// route kernel), in order: heaviest class first, so the narrow units fill the end and every CTA
// finishes within about one narrow unit of the others (a static round-robin left the last CTA
// 10-15 us behind the mean). Each claim goes to the CTA's other roles through a ring of UQ
// shared-memory slots: ufull[d] (the producer wrote slot d) and uempty[d] (the 8 consumer and 2
// drain warps read it). The producer runs at most one unit ahead of the consumers and the drains
// at most one behind them, so UQ = 4 slots never stall it. A claim at or past the GEMM's last unit
// ends every role's walk over that GEMM (expert_fused: w13's, then w2's, through the same slots).

struct UnitQueue {
  int* slot;
  uint64_t* ufull;
  uint64_t* uempty;
  int d;
  uint32_t ph;
};

// Producer: claim the next unit and publish it.
__device__ __forceinline__ int claim_unit(UnitQueue& q, int* __restrict__ work) {
  const int w = atomicAdd(work, 1);
  mbar_wait(&q.uempty[q.d], q.ph ^ 1);
  q.slot[q.d] = w;
  mbar_arrive(&q.ufull[q.d]);  // release: the slot write is visible to the readers' wait
  if (++q.d == UQ) { q.d = 0; q.ph ^= 1; }
  return w;
}

// Consumer and drain warps: the next published unit.
__device__ __forceinline__ int next_unit(UnitQueue& q, int lane) {
  mbar_wait(&q.ufull[q.d], q.ph);
  const int w = *reinterpret_cast<volatile int*>(&q.slot[q.d]);
  __syncwarp();
  if (lane == 0) mbar_arrive(&q.uempty[q.d]);
  if (++q.d == UQ) { q.d = 0; q.ph ^= 1; }
  return w;
}

// The BN8 class, the last one: with h_units half claims (expert_fused), its first units - halves
// units are claimed whole and its last halves units as two half claims each, claims x = 0, 1 being
// halves 0, 1 of unit units - halves (bn8_halves).
constexpr int K_BN8 = NCLS - 1;
static_assert(cls_bn(K_BN8) == 8 && cls_mt(K_BN8) == 1 && cls_sps(K_BN8) == 4 && cls_bn(K_BN8) <= SYNC_MAX_BN,
              "the last class is the one-tile BN8 mma.sync class");

template <int K>
__device__ __forceinline__ int bn8_halves(int units, int h_units) {
  return K == K_BN8 ? min(units, h_units) : 0;
}

// One unit (or half claim: cw's own) of a drain warp: once the staging is full, copy the valid
// routes' staged rows to their output rows as 16-byte vectors, then free the staging. w13: then
// count the unit into its n-tile's counter cnt (expert_fused's w2 producer waits for the tile's
// full count), after freeing the staging so that the consumer never waits on the fence.
template <int MT, bool GLU>
__device__ __forceinline__ void drain_unit(const Unit& u, uint32_t so, uint64_t* staged, uint64_t* drained,
                                           uint32_t& eph, __nv_bfloat16* __restrict__ out, float* __restrict__ ss,
                                           int* cnt, int cw, int lane) {
  constexpr int BM = 128 * MT;
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  constexpr int ROW_OUT = (GLU ? 64 : 128) * MT;
  constexpr int CH = ROW_OUT / 16;  // 16-byte chunks per staged row
  __nv_bfloat16* dst = out + (size_t)u.row0 * HD + (GLU ? u.mt * (BM / 2) + 32 * MT * cw : u.mt * BM + 64 * MT * cw);
  mbar_wait(&staged[cw], eph);
  for (int idx = lane; idx < u.valid * CH; idx += 32) {
    const int n = idx / CH, ch = idx % CH;
    *reinterpret_cast<uint4*>(dst + (size_t)n * HD + ch * 8) = lds128(so + n * ROWB + ch * 16);
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&drained[cw]);
  if constexpr (GLU) {
    if (lane == 0) {
      __threadfence();  // the warp's rows (ordered before lane 0 by __syncwarp) reach gpu scope first
      atomicAdd(cnt, 1);
    }
  }
  eph ^= 1;
}

// The drain warp of consumer warpgroup cw over its units of class K (w: its current unit, base:
// K's first unit), then those of the following classes; of the BN8 half claims only cw's own.
// tile_cnt: the n-tiles' w13 drain counters (drain_unit; w2 does not count).
template <int K, bool GLU>
__device__ __forceinline__ void drain_class(const int* __restrict__ plan, const int4* __restrict__ tiles, int chunks,
                                            int h_units, int& w, int& base, UnitQueue& q, uint32_t so,
                                            uint64_t* staged, uint64_t* drained, uint32_t& eph,
                                            __nv_bfloat16* __restrict__ out, float* __restrict__ ss,
                                            int* __restrict__ tile_cnt, int cw, int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q, lane))
    drain_unit<MT, GLU>(class_unit(plan, tiles, K, w - base, mtiles), so, staged, drained, eph, out, ss,
                        tile_cnt + plan[PLAN_FIRST + K] + (w - base) / mtiles, cw, lane);
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = next_unit(q, lane)) {
      const int ui = units - halves + ((w - end) >> 1);
      if (((w - end) & 1) == cw)
        drain_unit<MT, GLU>(class_unit(plan, tiles, K, ui, mtiles), so, staged, drained, eph, out, ss,
                            tile_cnt + plan[PLAN_FIRST + K] + ui / mtiles, cw, lane);
    }
    base = end + 2 * halves;
  } else {
    drain_class<K + 1, GLU>(plan, tiles, chunks, h_units, w, base, q, so, staged, drained, eph, out, ss, tile_cnt,
                            cw, lane);
  }
}

// expert_fused's w2 producer, before its first copy of n-tile ti's activations (w13's output rows):
// wait until every w13 unit of the tile has been drained, by any CTA (need counts, drain_unit). The
// rows were stored through the generic proxy and TMA reads them through the async proxy, hence the
// proxy fence after the acquire. ready: the last tile waited for (units of a tile are consecutive).
__device__ __forceinline__ void wait_tile(const int* __restrict__ tile_cnt, int ti, int need, int& ready) {
  if (ti == ready) return;
  for (;;) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(tile_cnt + ti) : "memory");
    if (v >= need) break;
    __nanosleep(64);
  }
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
  ready = ti;
}

// The producer's loads for this CTA's units of class K (w: its current unit, base: K's first
// unit), then those of the following classes: per stage, SPS k steps' activation tiles (one TMA
// copy each) and, per 128-row chunk, the SPS consecutive packed weight chunks (one bulk copy).
// A BN8 half claim's stage: SPS_H k steps' activation tiles, then one 4D TMA copy of the half's
// codes and one of its scales over those k steps (half_weight_map). WAIT (w2): a unit's loads
// start once its n-tile's w13 units have all been drained (wait_tile; need: the w13 drain arrivals
// of an n-tile of a one-m-tile class, 2 per unit).
template <int K, int STAGES, bool WAIT = false>
__device__ __forceinline__ void produce_class(const int* __restrict__ plan, const int4* __restrict__ tiles,
                                              int chunks, int h_units, int& w, int& base, UnitQueue& q,
                                              int* __restrict__ work, const ActMaps& maps,
                                              const uint8_t* __restrict__ wpk, uint32_t sS, uint64_t* full,
                                              uint64_t* empty, int& s, uint32_t& ph, const int* __restrict__ tile_cnt,
                                              int need, int& ready) {
  constexpr int BN = cls_bn(K), MT = cls_mt(K), SPS = cls_sps(K);
  static_assert(MT == 1 || SPS == 1 || SPS == 2, "the MT2 weight maps cover SPS 1 and 2");
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = claim_unit(q, work)) {
    const int ti = plan[PLAN_FIRST + K] + (w - base) / mtiles;
    const int4 tile = tiles[ti];
    const Unit u{tile.x, tile.y, tile.z, (w - base) % mtiles};
    if constexpr (WAIT) wait_tile(tile_cnt, ti, need / MT, ready);
    const uint64_t policy = weight_cache_policy(tile.w != 0);
    const uint8_t* src = wpk + (size_t)(u.e * chunks + u.mt * MT) * KT * CHUNK_BYTES;
    for (int kt = 0; kt < KT; kt += SPS) {
      mbar_wait(&empty[s], ph ^ 1);
      mbar_expect_tx(&full[s], SPS * (BN * 128 + MT * CHUNK_BYTES));
      const uint32_t st = sS + s * STAGE_BYTES;
#pragma unroll
      for (int j = 0; j < SPS; ++j) tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, u.row0);
      if constexpr (MT == 2) {
        tma_load_3d(st + SPS * BN * 128, &maps.w[SPS - 1], &full[s], 0, kt * (CHUNK_BYTES / 128),
                    u.e * chunks + u.mt * MT, policy);
      } else {
#pragma unroll
        for (int h = 0; h < MT; ++h)
          bulk_load(st + SPS * BN * 128 + h * SPS * CHUNK_BYTES, src + ((size_t)h * KT + kt) * CHUNK_BYTES,
                    SPS * CHUNK_BYTES, &full[s], policy);
      }
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
  }
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = claim_unit(q, work)) {
      const int ui = units - halves + ((w - end) >> 1), hh = (w - end) & 1;
      const int ti = plan[PLAN_FIRST + K] + ui / mtiles;
      const int4 tile = tiles[ti];
      if constexpr (WAIT) wait_tile(tile_cnt, ti, need / MT, ready);
      const uint64_t policy = weight_cache_policy(tile.w != 0);
      const int chunk = tile.z * chunks + ui % mtiles;
      for (int kt = 0; kt < KT; kt += SPS_H) {
        mbar_wait(&empty[s], ph ^ 1);
        mbar_expect_tx(&full[s], H_STAGE_TX);
        const uint32_t st = sS + s * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < SPS_H; ++j)
          tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, tile.x);
        tma_load_4d(st + SPS_H * BN * 128, &maps.h[0], &full[s], 0, H_CODE_ROWS * hh, kt, chunk, policy);
        tma_load_4d(st + SPS_H * (BN * 128 + H_CODE_BYTES), &maps.h[1], &full[s], 0,
                    CHUNK_CODES / 128 + H_SCALE_ROWS * hh, kt, chunk, policy);
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    }
    base = end + 2 * halves;
  } else {
    produce_class<K + 1, STAGES, WAIT>(plan, tiles, chunks, h_units, w, base, q, work, maps, wpk, sS, full, empty, s,
                                       ph, tile_cnt, need, ready);
  }
}

// The other consumer warpgroup's BN8 half claim: this warp passes its stages, each once its copies
// have landed (so the warp's ring position and phase never run ahead of the producer's fills), and
// releases them unread: every stage still takes the 8 consumer warps' arrivals.
template <int STAGES>
__device__ __forceinline__ void pass_half(uint64_t* full, uint64_t* empty, int& s, uint32_t& ph, int lane) {
  for (int kt = 0; kt < KT / SPS_H; ++kt) {
    mbar_wait(&full[s], ph);
    release(&empty[s], lane);
    if (++s == STAGES) { s = 0; ph ^= 1; }
  }
}

// A consumer warpgroup's units of class K (w: its current unit, base: K's first unit), then those
// of the following classes; of the BN8 half claims it computes its own (half cw) and passes the rest.
template <int K, int STAGES, bool GLU, bool POS>
__device__ __forceinline__ void consume_class(const int* __restrict__ plan, const int4* __restrict__ tiles,
                                              int chunks, int h_units, int& w, int& base, UnitQueue& q,
                                              uint32_t sS, uint64_t* full, uint64_t* empty, int& s, uint32_t& ph,
                                              uint32_t so, uint64_t* staged, uint64_t* drained, uint64_t* xfer,
                                              uint32_t& eph, const float* __restrict__ gs,
                                              const __nv_bfloat16* __restrict__ nw, int cw, int warp, int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_halves<K>(units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q, lane))
    consume_unit<cls_bn(K), MT, cls_sps(K), STAGES, GLU, POS>(class_unit(plan, tiles, K, w - base, mtiles), sS, full,
                                                              empty, s, ph, so, staged, drained, xfer, eph, gs, nw,
                                                              cw, warp, lane);
  base = end;
  if constexpr (K == K_BN8) {
    for (; w < end + 2 * halves; w = next_unit(q, lane)) {
      if (((w - end) & 1) == cw)
        consume_unit<cls_bn(K), MT, SPS_H, STAGES, GLU, POS, true>(
            class_unit(plan, tiles, K, units - halves + ((w - end) >> 1), mtiles), sS, full, empty, s, ph, so,
            staged, drained, xfer, eph, gs, nw, cw, warp, lane);
      else
        pass_half<STAGES>(full, empty, s, ph, lane);
    }
    base = end + 2 * halves;
  } else {
    consume_class<K + 1, STAGES, GLU, POS>(plan, tiles, chunks, h_units, w, base, q, sS, full, empty, s, ph, so,
                                           staged, drained, xfer, eph, gs, nw, cw, warp, lane);
  }
}

__device__ __forceinline__ void prefetch_maps(const ActMaps& maps) {
#pragma unroll
  for (int k = 0; k < NCLS; ++k)
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.m[k])) : "memory");
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.w[k])) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&maps.h[k])) : "memory");
  }
}

// The switch from w13's ring (STAGES13 stages) to w2's (its first STAGES2): a position at the shed
// stage wraps to stage 0 of the next lap. Each remaining stage keeps its count of completed fills,
// so its full and empty phase parities stay those the position (s, ph) waits on.
__device__ __forceinline__ void shrink_ring(int& s, uint32_t& ph) {
  if (s >= STAGES2) {
    s = 0;
    ph ^= 1;
  }
}

// Both expert GEMMs in one persistent launch: each CTA runs w13 (+ SwiGLU) units claimed from
// *work13, then w2 units claimed from *work2, over the plan's units (tile class, n-tile of sorted
// routes, m-tile of weight rows; UnitQueue). Warpgroup 0: producer (thread 0) and the two
// consumers' drain warps (warps 1, 2). Warpgroups 1-2: consumers. Every stage of the ring holds SPS
// k steps of a unit: their activation rows (BN x 64 BF16, 128B swizzle each) and then the MT packed
// weight chunks. POS13, POS2: the bank's block scales are all positive normals (decode_tile).
// h_units: units of the BN8 class claimed as two half claims each (bn8_halves).
// The switch has no CTA-wide barrier: every role keeps its ring position and phase (s, ph), staging
// phase eph and unit-queue position. A role leaves w13 on the past-end w13 claim; by then the
// producer has issued every w13 copy and the consumers have waited for every w13 stage, so both
// stand at the same ring position and both shrink the ring (shrink_ring). w2's staging (SO2) covers
// w13's last stage, which no w2 copy fills, and w13's staging (SO13). A consumer's first w2 staging
// write follows at least 8 w2 stages, the fifth of which the producer filled only after both
// consumers had released w2's first stage, so after every w13 stage read. The drain warps arrive on
// xfer after their last w13 unit, and the consumers wait for it before any w2 staging write
// (consume_unit). w2's activations are w13's output rows: the producer starts a w2 n-tile once all
// of the tile's w13 units have been drained by any CTA (wait_tile, tile_cnt zeroed by the route kernel).
// plan13, tiles13 and plan2, tiles2: the same tile plan, passed once per GEMM. Separate pointers keep
// the plan words loaded in w13 from being held in registers through w13 for w2; without
// __restrict__, w2 reloads them where it needs them instead of holding them through its unit loops.
// Both lower spills (offline build, every POS pair: w13 drains 48 -> 0 B, w2 drains 60 -> 8 B).
template <bool POS13, bool POS2>
__global__ void __launch_bounds__(384, 1) expert_fused(const __grid_constant__ ActMaps maps13,
                                                       const __grid_constant__ ActMaps maps2,
                                                       const uint8_t* __restrict__ wpk13,
                                                       const uint8_t* __restrict__ wpk2,
                                                       const float* __restrict__ gs13,
                                                       const float* __restrict__ gs2,
                                                       const int* __restrict__ plan13,
                                                       const int4* __restrict__ tiles13,
                                                       const int* plan2,
                                                       const int4* tiles2,
                                                       __nv_bfloat16* __restrict__ inter,
                                                       __nv_bfloat16* __restrict__ out, int chunks13, int chunks2,
                                                       const __nv_bfloat16* __restrict__ nw,
                                                       float* __restrict__ ss, int* __restrict__ work13,
                                                       int* __restrict__ work2, int* __restrict__ tile_cnt,
                                                       int h_units) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sS = (raw + 1023u) & ~1023u;  // TMA 128B-swizzled tiles need 1024-byte alignment
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw + (sS + BAR_OFF - raw));
  uint64_t* empty = full + STAGES13;
  uint64_t* staged = empty + STAGES13;  // per consumer warpgroup: its staging holds a finished unit
  uint64_t* drained = staged + 2;       // per consumer warpgroup: its drain warp has copied it out
  UnitQueue q{reinterpret_cast<int*>(drained + 2 + 2 * UQ), drained + 2, drained + 2 + UQ, 0, 0};
  uint64_t* xfer = full + XFER_OFF / 8;  // after the queue's slots: both drain warps are done with w13
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES13; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 8);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(&staged[k], 1);
      mbar_init(&drained[k], 1);
    }
    for (int d = 0; d < UQ; ++d) {
      mbar_init(&q.ufull[d], 1);
      mbar_init(&q.uempty[d], UQ_READERS);
    }
    mbar_init(xfer, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  int s = 0, base = 0;
  uint32_t ph = 0, eph = 0;

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (threadIdx.x == 0) {
      prefetch_maps(maps13);
      prefetch_maps(maps2);
      int ready = -1;
      int w = claim_unit(q, work13);
      produce_class<0, STAGES13>(plan13, tiles13, chunks13, h_units, w, base, q, work13, maps13, wpk13, sS, full,
                                 empty, s, ph, tile_cnt, 0, ready);
      shrink_ring(s, ph);
      base = 0;
      w = claim_unit(q, work2);
      produce_class<0, STAGES2, true>(plan2, tiles2, chunks2, h_units, w, base, q, work2, maps2, wpk2, sS, full,
                                      empty, s, ph, tile_cnt, 2 * chunks13, ready);
    } else if (warp == 1 || warp == 2) {
      const int cw = warp - 1;
      int w = next_unit(q, lane);
      drain_class<0, true>(plan13, tiles13, chunks13, h_units, w, base, q, sS + SO13 + cw * out_bytes<true>(),
                           staged, drained, eph, inter, ss, tile_cnt, cw, lane);
      // every lane's reads of the w13 staging came before drain_unit's __syncwarp
      if (lane == 0) mbar_arrive(xfer);
      base = 0;
      w = next_unit(q, lane);
      drain_class<0, false>(plan2, tiles2, chunks2, h_units, w, base, q, sS + SO2 + cw * out_bytes<false>(), staged,
                            drained, eph, out, ss, tile_cnt, cw, lane);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = (warp >> 2) - 1;
  int w = next_unit(q, lane);
  consume_class<0, STAGES13, true, POS13>(plan13, tiles13, chunks13, h_units, w, base, q, sS, full, empty, s, ph,
                                          sS + SO13 + cw * out_bytes<true>(), staged, drained, xfer, eph, gs13, nw,
                                          cw, warp, lane);
  shrink_ring(s, ph);
  base = 0;
  w = next_unit(q, lane);
  consume_class<0, STAGES2, false, POS2>(plan2, tiles2, chunks2, h_units, w, base, q, sS, full, empty, s, ph,
                                         sS + SO2 + cw * out_bytes<false>(), staged, drained, xfer, eph, gs2, nw,
                                         cw, warp, lane);
}

constexpr int ROUTE_THREADS = 1024;
constexpr int ROUTE_PER_THREAD = 8;
constexpr int ROUTE_CHUNK = ROUTE_THREADS * ROUTE_PER_THREAD;  // routes per CTA

// Routes per local expert ((id - local_start) mod 256 < 32) into counts[0..31] (zeroed before).
__global__ void __launch_bounds__(ROUTE_THREADS) route_count_kernel(const int* __restrict__ ids, int n_routes,
                                                                    const int* __restrict__ local_start,
                                                                    int* __restrict__ counts) {
  __shared__ int s_cnt[MAXE];
  const int tid = threadIdx.x;
  if (tid < MAXE) s_cnt[tid] = 0;
  __syncthreads();
  const int lo = local_start[0];
  const int base = blockIdx.x * ROUTE_CHUNK;
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < MAXE && s_cnt[tid] > 0) atomicAdd(&counts[tid], s_cnt[tid]);
}

// Tile class of an expert's remainder n-tile (rem = routes mod 256 > 0): the narrowest class
// that holds it.
__device__ __forceinline__ int remainder_class(int rem) {
  int k = CLS_FULL;
#pragma unroll
  for (int i = 1; i < NCLS; ++i)
    if (cls_bn(i) >= rem) k = i;  // widths descend: the last class that holds it is the narrowest
  return k;
}

// Warp 0, lane e: the exclusive prefix sum of the 32 experts' route counts.
__device__ __forceinline__ int exclusive_offset(int e, int cnt) {
  int incl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (e >= o) incl += v;
  }
  return incl - cnt;
}

// kSplit[tail], tail 257..1023 routes: the tail's ceil(tail / 256) tile classes, 4 bits each, widest
// first, picked by _split_table's per-class cost model (Python, fixed at build time). Global, not
// __constant__: the lanes' different tails would serialize cold constant-cache misses (route_plan
// 5.8 -> 9.7 us on slot 7), while one __ldg issues them together.
__device__ const unsigned short kSplit[1024] = {@SPLIT_TABLE@};

// Warp 0, lane e: expert e's route count and sorted offset -> the GEMMs' tile plan: per class its
// n-tile count and first tile, and per n-tile {first sorted row, valid routes, expert}. Up to 256
// routes take the narrowest class that holds them; longer experts take 256-route tiles down to a
// 257..1023-route tail, whose ceil(tail / 256) classes come from kSplit. Rows fill the expert's
// tiles widest first, so only its narrowest tile can be partial and none is empty. Lane 0 also
// zeroes the GEMMs' unit counters.
__device__ __forceinline__ void write_plan(int e, int cnt, int off, int* __restrict__ plan,
                                           int4* __restrict__ tiles) {
  int peel = 0, code = 0, ntab = 0;
  if (cnt > 256) {
    peel = cnt >= 1024 ? (cnt >> 8) - 3 : 0;
    const int tail = cnt - 256 * peel;
    code = __ldg(&kSplit[tail]);
    ntab = (tail + 255) >> 8;
  } else if (cnt > 0) {
    code = cnt == 256 ? CLS_FULL : remainder_class(cnt);
    ntab = 1;
  }
  int first = 0, row = 0;
#pragma unroll
  for (int k = 0; k < NCLS; ++k) {
    int n = k == CLS_FULL ? peel : 0;
    for (int j = 0; j < ntab; ++j) n += ((code >> (4 * j)) & 15) == k;
    int ti = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, ti, o);
      if (e >= o) ti += v;
    }
    const int at = first + ti - n;
    for (int i = 0; i < n; ++i) {
      const int v = min(cls_bn(k), cnt - row);
      tiles[at + i] = make_int4(off + row, v, e, cnt <= 256);
      row += v;
    }
    const int tot = __shfl_sync(0xffffffffu, ti, 31);
    if (e == 0) {
      plan[k] = tot;
      plan[PLAN_FIRST + k] = first;
    }
    first += tot;
  }
  if (e == 0) {
    plan[PLAN_WORK] = 0;
    plan[PLAN_WORK + 1] = 0;
  }
}

// expert_fused's per-n-tile w13 drain counters, one per tile row the plan can use (moe_route's
// bound), zeroed by the CTA's threads.
__device__ __forceinline__ void zero_tile_counts(int* __restrict__ tile_cnt, int n_routes) {
  for (int i = threadIdx.x; i < n_routes / 256 + 2 * MAXE; i += ROUTE_THREADS) tile_cnt[i] = 0;
}

// Each route's position in expert-sorted order (-1 for other GPUs' experts): the expert's
// offset, plus this CTA's chunk of it (reserved through the cursors counts[32..63], zeroed
// before), plus the route's rank inside the CTA; zeroes that position's sum of squares. CTA 0
// also writes the GEMMs' tile plan and zeroes the tile counters.
__global__ void __launch_bounds__(ROUTE_THREADS) route_scatter_kernel(const int* __restrict__ ids, int n_routes,
                                                                      const int* __restrict__ local_start,
                                                                      int* __restrict__ counts,
                                                                      int* __restrict__ plan,
                                                                      int4* __restrict__ tiles,
                                                                      int* __restrict__ tile_cnt,
                                                                      int* __restrict__ route_pos,
                                                                      float* __restrict__ ss) {
  __shared__ int s_base[MAXE], s_loc[MAXE], s_chunk[MAXE];
  const int tid = threadIdx.x;
  if (blockIdx.x == 0) zero_tile_counts(tile_cnt, n_routes);
  if (tid < 32) {
    const int cnt = counts[tid];
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    s_loc[tid] = 0;
    if (blockIdx.x == 0) write_plan(tid, cnt, off, plan, tiles);
  }
  __syncthreads();
  const int lo = local_start[0];
  const int base = blockIdx.x * ROUTE_CHUNK;
  int ex[ROUTE_PER_THREAD], rank[ROUTE_PER_THREAD];
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    ex[i] = MAXE;
    rank[i] = 0;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) {
        ex[i] = e;
        rank[i] = atomicAdd(&s_loc[e], 1);
      }
    }
  }
  __syncthreads();
  if (tid < MAXE) s_chunk[tid] = s_loc[tid] > 0 ? atomicAdd(&counts[MAXE + tid], s_loc[tid]) : 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = base + i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      int pos = -1;
      if (ex[i] < MAXE) {
        pos = s_base[ex[i]] + s_chunk[ex[i]] + rank[i];
        ss[pos] = 0.0f;
      }
      route_pos[r] = pos;
    }
  }
}

// All routes in one CTA (n_routes <= ROUTE_CHUNK): route_count_kernel and route_scatter_kernel
// in one launch, counting in shared memory, so there are no global counters to zero first.
__global__ void __launch_bounds__(ROUTE_THREADS) route_plan_kernel(const int* __restrict__ ids, int n_routes,
                                                                   const int* __restrict__ local_start,
                                                                   int* __restrict__ plan, int4* __restrict__ tiles,
                                                                   int* __restrict__ tile_cnt,
                                                                   int* __restrict__ route_pos,
                                                                   float* __restrict__ ss) {
  __shared__ int s_cnt[MAXE], s_base[MAXE];
  const int tid = threadIdx.x;
  zero_tile_counts(tile_cnt, n_routes);
  if (tid < MAXE) s_cnt[tid] = 0;
  __syncthreads();
  const int lo = local_start[0];
  int ex[ROUTE_PER_THREAD], rank[ROUTE_PER_THREAD];
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = i * ROUTE_THREADS + tid;
    ex[i] = MAXE;
    rank[i] = 0;
    if (r < n_routes) {
      const int e = (ids[r] - lo) & 255;
      if (e < MAXE) {
        ex[i] = e;
        rank[i] = atomicAdd(&s_cnt[e], 1);
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int cnt = s_cnt[tid];
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    write_plan(tid, cnt, off, plan, tiles);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ROUTE_PER_THREAD; ++i) {
    const int r = i * ROUTE_THREADS + tid;
    if (r < n_routes) {
      int pos = -1;
      if (ex[i] < MAXE) {
        pos = s_base[ex[i]] + rank[i];
        ss[pos] = 0.0f;
      }
      route_pos[r] = pos;
    }
  }
}

// One CTA (256 threads x 16 columns) per token: x * rsqrt(mean(x^2) + eps) * (1 + w) in FP32,
// rounded to BF16 once and written to the sorted position of each of the token's local routes.
// Bit-exact vs the 512-thread form: thread tid covers old threads tid and tid+256 (cols tid*8
// and tid*8+2048); warp w reduces both old-warp partials into s_red[w] and s_red[w+8].
__global__ void __launch_bounds__(256) gather_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const __nv_bfloat16* __restrict__ w,
                                                          const int* __restrict__ route_pos,
                                                          __nv_bfloat16* __restrict__ xs, float eps) {
  __shared__ float s_red[16];
  const int t = blockIdx.x, tid = threadIdx.x, col0 = tid * 8, warp = tid >> 5, lane = tid & 31;
  const int col1 = col0 + 2048;
  int p[8];
  bool any = false;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    p[k] = route_pos[t * 8 + k];
    any |= p[k] >= 0;
  }
  if (!any) return;
  const uint4 raw0 = *reinterpret_cast<const uint4*>(x + (size_t)t * HD + col0);
  const uint4 raw1 = *reinterpret_cast<const uint4*>(x + (size_t)t * HD + col1);
  const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
  const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
  float v0[8], v1[8], ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] = __bfloat162float(b0[i]);
    ss0 += v0[i] * v0[i];
    v1[i] = __bfloat162float(b1[i]);
    ss1 += v1[i] * v1[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
  if (lane == 0) {
    s_red[warp] = ss0;
    s_red[warp + 8] = ss1;
  }
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += s_red[i];
  const float r = rsqrtf(tot * (1.0f / HD) + eps);
  const uint4 wraw0 = *reinterpret_cast<const uint4*>(w + col0);
  const uint4 wraw1 = *reinterpret_cast<const uint4*>(w + col1);
  const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wraw0);
  const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wraw1);
  uint4 packed0, packed1;
  __nv_bfloat162* pb0 = reinterpret_cast<__nv_bfloat162*>(&packed0);
  __nv_bfloat162* pb1 = reinterpret_cast<__nv_bfloat162*>(&packed1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pb0[i] = __floats2bfloat162_rn(v0[2 * i] * r * (1.0f + __bfloat162float(wb0[2 * i])),
                                   v0[2 * i + 1] * r * (1.0f + __bfloat162float(wb0[2 * i + 1])));
    pb1[i] = __floats2bfloat162_rn(v1[2 * i] * r * (1.0f + __bfloat162float(wb1[2 * i])),
                                   v1[2 * i + 1] * r * (1.0f + __bfloat162float(wb1[2 * i + 1])));
  }
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (p[k] >= 0) {
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * HD + col0) = packed0;
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * HD + col1) = packed1;
    }
}

// Grid (tokens,) of 512 threads x 8 columns: (1 + w) RMSNorm of each local route's whole BF16
// row, times its FP32 route weight, summed in FP32 and stored BF16. No local route: zero row.
// Each route's sum of squares of y (1 + w) is taken here from the stored BF16 row (as SGLang's
// fused_post_expert_norm_weighted_sum does): per-thread FP32 partials over its 8 columns, a
// warp reduce, then one thread per route sums the 16 warps' partials in fixed order. The
// second pass reads the same 16 bytes again (an L1 hit: this thread loaded them in the first
// pass), so no row stays in registers across the barriers. The positions are CTA-uniform.
__device__ __forceinline__ uint4 ldg128_again(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__global__ void __launch_bounds__(512) combine_kernel(const __nv_bfloat16* __restrict__ y,
                                                      const int* __restrict__ route_pos,
                                                      const float* __restrict__ ss,
                                                      const float* __restrict__ tw,
                                                      const __nv_bfloat16* __restrict__ nw,
                                                      __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float s_sc[8];
  __shared__ int s_p[8];
  __shared__ float s_red[16][8];
  __shared__ float s_tw[8];
  const int t = blockIdx.x, tid = threadIdx.x, col = tid * 8, warp = tid >> 5, lane = tid & 31;
  if (tid < 8) {
    s_p[tid] = route_pos[t * 8 + tid];
    s_tw[tid] = tw[t * 8 + tid];
  }
  float w1[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + col);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) w1[i] = 1.0f + __bfloat162float(b[i]);
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = s_p[k];
    if (p >= 0) {
      const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)p * HD + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
      float part = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float z = __bfloat162float(b[i]) * w1[i];
        part = fmaf(z, z, part);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
      if (lane == 0) s_red[warp][k] = part;
    }
  }
  __syncthreads();
  if (tid < 8) {
    float sc = 0.0f;
    if (s_p[tid] >= 0) {  // s_red[.][tid] was written only for a present route
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += s_red[w][tid];
      sc = s_tw[tid] * rsqrtf(tot * (1.0f / HD) + eps);
    }
    s_sc[tid] = sc;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = s_p[k];
    if (p >= 0) {
      const float sc = s_sc[k];
      const uint4 raw = ldg128_again(y + (size_t)p * HD + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] += __bfloat162float(b[i]) * sc;
    }
  }
  uint4 packed;
  __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) pb[i] = __floats2bfloat162_rn(o[2 * i] * w1[2 * i], o[2 * i + 1] * w1[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + (size_t)t * HD + col) = packed;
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

// [rows, 4096] BF16 row-major, boxes of 64 columns x box_rows rows, 128B swizzle, OOB rows zero.
CUtensorMap act_map(void* ptr, uint64_t rows, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)HD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)HD * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

// The packed bank uint8 [E, chunks, KT, CHUNK_BYTES] as 3D bytes: 128-byte rows (dim 0), the KT
// k steps' CHUNK_BYTES / 128 rows each of a 128-row chunk (dim 1, stride 128) and the E * chunks
// chunks (dim 2, stride KT * CHUNK_BYTES). The box of SPS * CHUNK_BYTES / 128 rows x 2 chunks at
// (0, kt * CHUNK_BYTES / 128, e * chunks + 2 mt) holds the MT = 2 unit's k steps kt .. kt + SPS - 1
// of chunks 2 mt and 2 mt + 1; TMA writes it chunk-major without swizzle, chunk h at
// h * SPS * CHUNK_BYTES: the bytes and order of the two bulk copies it replaces. Depends on the
// weight tensor only.
CUtensorMap weight_map(const torch::Tensor& wp, uint32_t sps) {
  static_assert(CHUNK_BYTES % 128 == 0, "128-byte weight rows");
  constexpr uint32_t ROWS = CHUNK_BYTES / 128;
  TORCH_CHECK(wp.dim() == 4 && wp.size(1) % 2 == 0 && wp.size(2) == KT && wp.size(3) == CHUNK_BYTES &&
                  wp.is_contiguous() && reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0,
              "unexpected packed weight bank");
  CUtensorMap m;
  cuuint64_t dims[3] = {128, (cuuint64_t)KT * ROWS, (cuuint64_t)(wp.size(0) * wp.size(1))};
  cuuint64_t strides[2] = {128, (cuuint64_t)KT * CHUNK_BYTES};
  cuuint32_t box[3] = {128, ROWS * sps, 2};
  cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, wp.data_ptr(), dims, strides, box,
                                          es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

// The packed bank as 4D bytes: 128-byte rows (dim 0), the CHUNK_BYTES / 128 rows of one k step's
// chunk (dim 1, stride 128), the KT k steps (dim 2, stride CHUNK_BYTES) and the E * chunks chunks
// (dim 3, stride KT * CHUNK_BYTES). The box of rows x SPS_H k steps at (0, r, kt, e * chunks + mt)
// holds rows r .. r + rows - 1 of k steps kt .. kt + SPS_H - 1 of the chunk, k step major: with
// rows = H_CODE_ROWS at r = 16 h, half h's codes; with rows = H_SCALE_ROWS at r = 32 + 2 h, its
// scales. Depends on the weight tensor only.
CUtensorMap half_weight_map(const torch::Tensor& wp, uint32_t rows) {
  constexpr uint32_t ROWS = CHUNK_BYTES / 128;
  TORCH_CHECK(wp.dim() == 4 && wp.size(2) == KT && wp.size(3) == CHUNK_BYTES && wp.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0,
              "unexpected packed weight bank");
  CUtensorMap m;
  cuuint64_t dims[4] = {128, ROWS, (cuuint64_t)KT, (cuuint64_t)(wp.size(0) * wp.size(1))};
  cuuint64_t strides[3] = {128, (cuuint64_t)CHUNK_BYTES, (cuuint64_t)KT * CHUNK_BYTES};
  cuuint32_t box[4] = {128, rows, SPS_H, 1};
  cuuint32_t es[4] = {1, 1, 1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, wp.data_ptr(), dims, strides, box,
                                          es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

ActMaps act_maps(void* ptr, uint64_t rows, const torch::Tensor& wp) {
  ActMaps maps;
  for (int k = 0; k < NCLS; ++k) maps.m[k] = act_map(ptr, rows, cls_bn(k));
  for (uint32_t sps = 1; sps <= 2; ++sps) maps.w[sps - 1] = weight_map(wp, sps);
  maps.h[0] = half_weight_map(wp, H_CODE_ROWS);
  maps.h[1] = half_weight_map(wp, H_SCALE_ROWS);
  return maps;
}

// maps13: w13's activations (xs) and bank; maps2: w2's activations (inter, w13's output) and bank.
// w2's output overwrites xs, each n-tile's rows after w13 is done with them (wait_tile).
template <bool POS13, bool POS2>
void launch_fused_as(const ActMaps& maps13, const ActMaps& maps2, const torch::Tensor& w13p, const torch::Tensor& gs13,
                     const torch::Tensor& w2p, const torch::Tensor& gs2, const torch::Tensor& plan,
                     const torch::Tensor& tiles, const torch::Tensor& tile_cnt, const torch::Tensor& xs,
                     const torch::Tensor& inter, const torch::Tensor& post_w, const torch::Tensor& ss, int grid,
                     int h_units, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(expert_fused<POS13, POS2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     FUSED_SMEM) == cudaSuccess, "expert GEMM shared-memory opt-in failed");
    configured = true;
  }
  // w13 claims its units through plan[PLAN_WORK], w2 through the next word
  int* work = plan.data_ptr<int>() + PLAN_WORK;
  const int4* tile_rows = reinterpret_cast<const int4*>(tiles.data_ptr<int>());
  expert_fused<POS13, POS2><<<grid, 384, FUSED_SMEM, stream>>>(
      maps13, maps2, w13p.data_ptr<uint8_t>(), w2p.data_ptr<uint8_t>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(),
      plan.data_ptr<int>(), tile_rows, plan.data_ptr<int>(), tile_rows,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()),
      (int)w13p.size(1), (int)w2p.size(1), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()),
      ss.data_ptr<float>(), work, work + 1, tile_cnt.data_ptr<int>(), h_units);
}

constexpr decltype(&launch_fused_as<true, true>) LAUNCH_FUSED[2][2] = {
    {launch_fused_as<false, false>, launch_fused_as<false, true>},
    {launch_fused_as<true, false>, launch_fused_as<true, true>}};

}  // namespace

void moe_route(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor plan,
               torch::Tensor tiles, torch::Tensor tile_cnt, torch::Tensor route_pos, torch::Tensor ss) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n_routes = (int)ids.numel();
  TORCH_CHECK(tiles.size(0) >= n_routes / 256 + 2 * MAXE && tiles.size(1) == 4, "tile plan too small");
  TORCH_CHECK(tile_cnt.size(0) >= n_routes / 256 + 2 * MAXE, "tile counters too few");
  const int route_blocks = (n_routes + ROUTE_CHUNK - 1) / ROUTE_CHUNK;
  if (route_blocks == 1) {
    route_plan_kernel<<<1, ROUTE_THREADS, 0, stream>>>(
        ids.data_ptr<int>(), n_routes, local_start.data_ptr<int>(), plan.data_ptr<int>(),
        reinterpret_cast<int4*>(tiles.data_ptr<int>()), tile_cnt.data_ptr<int>(), route_pos.data_ptr<int>(),
        ss.data_ptr<float>());
  } else {
    // counts arrives zeroed (the caller zeroes it on the routing stream, off the critical path).
    route_count_kernel<<<route_blocks, ROUTE_THREADS, 0, stream>>>(ids.data_ptr<int>(), n_routes,
                                                                   local_start.data_ptr<int>(),
                                                                   counts.data_ptr<int>());
    route_scatter_kernel<<<route_blocks, ROUTE_THREADS, 0, stream>>>(
        ids.data_ptr<int>(), n_routes, local_start.data_ptr<int>(), counts.data_ptr<int>(), plan.data_ptr<int>(),
        reinterpret_cast<int4*>(tiles.data_ptr<int>()), tile_cnt.data_ptr<int>(), route_pos.data_ptr<int>(),
        ss.data_ptr<float>());
  }
}

void moe_forward(torch::Tensor pooled, torch::Tensor pre_w, torch::Tensor tw,
                 torch::Tensor w13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor gs2,
                 torch::Tensor post_w, torch::Tensor plan, torch::Tensor tiles, torch::Tensor tile_cnt,
                 torch::Tensor route_pos, torch::Tensor ss, torch::Tensor xs, torch::Tensor inter, torch::Tensor out,
                 int64_t grid, bool pos13, bool pos2) {
  TORCH_CHECK(pooled.size(1) == HD && w13p.size(0) == MAXE && w2p.size(0) == MAXE, "unexpected expert shapes");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int tokens = (int)pooled.size(0);
  gather_norm_kernel<<<tokens, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()), route_pos.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), 1e-5f);
  const uint64_t rows = (uint64_t)xs.size(0);
  // BN8 half claims up to 4096 tokens (a shape rule); above, every BN8 unit is claimed whole.
  const int h_units = tokens <= 4096 ? BN8_HALF_UNITS : 0;
  LAUNCH_FUSED[pos13][pos2](act_maps(xs.data_ptr(), rows, w13p), act_maps(inter.data_ptr(), rows, w2p), w13p, gs13,
                            w2p, gs2, plan, tiles, tile_cnt, xs, inter, post_w, ss, (int)grid, h_units, stream);
  combine_kernel<<<tokens, 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), route_pos.data_ptr<int>(), ss.data_ptr<float>(),
      tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f);
}
"""


def _build_fused():
    source = _CUDA_HEAD + "".join(_wgmma_src(n) for n in EXPERT_TILE_WIDTHS) + _CUDA_BODY_FUSED
    for key, value in (("@NCLS@", len(EXPERT_TILE_WIDTHS)), ("@TILE_WIDTHS@", ", ".join(map(str, EXPERT_TILE_WIDTHS))),
                       ("@PLAN_FIRST@", PLAN_FIRST), ("@SYNC_MAX_BN@", EXPERT_SYNC_MAX_N),
                       ("@SPLIT_TABLE@", ", ".join(map(str, _split_table())))):
        source = source.replace(key, str(value))
    return load_inline(
        name="okc_t1088_w2ss_fx1s_f13",
        cpp_sources=_CPP_FUSED,
        cuda_sources=source,
        functions=["moe_route", "moe_forward"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


# Attention, full and sliding-window layers: flash attention over the paged FP8 cache (replaces
# FA3's call).
ATTN_KEYS = 256       # keys per tile, full layers
ATTN_KEYS_SW = 128    # keys per tile, sliding-window layers: a window spans few tiles, so 256 wastes more
ATTN_WARPGROUPS = 3   # consumer warpgroups per CTA, 64 query rows (8 tokens x 8 heads of a KV head) each
# Bit 4 t + i set: A register i of PV k32 step t gets P from emu_p's approximate (piecewise-linear)
# E4M3 code on the FMA pipe (rest: MUFU ex2, then cvt.rn to E4M3).
# 0xEEEEEEEE (full layers, fewer than ATTN_EMU_LONG_MIN_TOKENS query tokens) emulates registers 1-3
# of every step: odd-position tokens 8/8, even-position tokens 4/8. ATTN_EMU_MASK_LONG (full layers,
# ATTN_EMU_LONG_MIN_TOKENS or more query tokens) emulates every exponential. 0xCCCC (sliding):
# registers 2 and 3.
ATTN_EMU_MASK = 0xEEEEEEEE
ATTN_EMU_MASK_LONG = 0xFFFFFFFF
ATTN_EMU_LONG_MIN_TOKENS = 16
ATTN_EMU_MASK_SW = 0xCCCC
ATTN_EMU_MASK_SW_LONG = 0xFFFF  # sliding, ATTN_EMU_LONG_MIN_TOKENS or more query tokens: every exponential on emu_p
LOG2E = 1.4426950408889634

_ATTN_CPP = r"""
void fp8_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                   torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor gate,
                   torch::Tensor kp, torch::Tensor vp, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                   int64_t q_len, int64_t page_size, int64_t window, double scale_log2, double o_eps,
                   int64_t splits);
"""


def _wgmma_rs_src(name, n, kind):
    """wgmma.m64n{n} with A from registers, B from shared memory (K-major), FP32 accumulate:
    kind "e4m3" (k32, E4M3 x E4M3) or "bf16" (k16)."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    shape, tail = (f"m64n{n}k32.f32.e4m3.e4m3", "1, 1") if kind == "e4m3" else (f"m64n{n}k16.f32.bf16.bf16", "1, 1, 0")
    return (
        f"__device__ __forceinline__ void {name}(float (&d)[{nd}], uint32_t a0, uint32_t a1, uint32_t a2,\n"
        f"                                     uint32_t a3, uint64_t desc, int scale_d) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, '
        f'{{%{nd}, %{nd + 1}, %{nd + 2}, %{nd + 3}}}, %{nd + 4}, p, {tail};\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));\n'
        "}\n")


def _wgmma_qk16_src(name, n):
    """wgmma.m64n{n}k32 E4M3 x E4M3 with A from registers, B from shared memory (K-major) and FP16
    accumulators: n / 4 registers of f16x2 per thread."""
    nd = n // 4
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nd))
    return (
        f"__device__ __forceinline__ void {name}(uint32_t (&d)[{nd}], uint32_t a0, uint32_t a1, uint32_t a2,\n"
        f"                                     uint32_t a3, uint64_t desc, int scale_d) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.m64n{n}k32.f16.e4m3.e4m3 {{{regs}}}, '
        f'{{%{nd}, %{nd + 1}, %{nd + 2}, %{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));\n'
        "}\n")


def _wgmma_ss16_src(name, n):
    """wgmma.m64n{n}k32 E4M3 x E4M3 with A and B from shared memory (K-major descriptors) and FP16
    accumulators: n / 4 registers of f16x2 per thread."""
    nd = n // 4
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nd))
    return (
        f"__device__ __forceinline__ void {name}(uint32_t (&d)[{nd}], uint64_t da, uint64_t db, int scale_d) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.m64n{n}k32.f16.e4m3.e4m3 {{{regs}}}, '
        f'%{nd}, %{nd + 1}, p, 1, 1;\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "l"(da), "l"(db), "r"(scale_d));\n'
        "}\n")


_ATTN_HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int BN = ATTN_BN;         // keys per tile
constexpr int HD = 64;               // head dim
constexpr int GQA = 8;               // query heads per KV head
constexpr int NW = ATTN_NW;         // consumer warpgroups
constexpr int SN = BN / 4;          // S accumulator registers (f16x2) per thread
constexpr int NJ = BN / 8;          // 8-key column blocks of S
constexpr int PK = BN / 32;         // E4M3 k32 steps of PV
constexpr int K_TILE = BN * HD;     // bytes of one repacked E4M3 K tile
constexpr int V_TILE = BN * HD;     // bytes of one repacked E4M3 V^T tile
constexpr int ONES = 8 * BN;        // 8 rows of E4M3 ones after each V^T tile: the PV MMA also sums P
constexpr int STAGE = K_TILE + V_TILE + ONES;
constexpr int STAGES = BN == 256 ? 6 : 7;  // 6 x 34 KiB stages at 256 keys
constexpr uint32_t EMU_MASK = ATTN_EMU_MASK;  // bit 4 t + i: A register i of k32 step t gets P from the FMA pipe
constexpr int Q_TILE = 64 * HD;      // bytes of one consumer warpgroup's staged E4M3 query rows
constexpr int QOFF = (STAGES * STAGE + 2 * STAGES * 8 + 127) / 128 * 128;  // Q tiles: after the ring and its barriers
static_assert((BN == 128 || BN == 256) && (BN == 256 || EMU_MASK < (1u << 16)),
              "the f16x2 softmax takes 128- or 256-key tiles (PK = 4 or 8 k32 steps of the mask)");
__host__ __device__ constexpr bool emu_reg(int t, int i) { return (EMU_MASK >> (4 * t + i)) & 1u; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void fence_f(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

// Keeps the P fragments live (and unmoved) until the wgmma group reading them has retired.
__device__ __forceinline__ void hold(uint32_t (&a)[PK][4]) {
#pragma unroll
  for (int t = 0; t < PK; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[t][i]) :: "memory");
}

"""

_ATTN_BODY = r"""
// No-swizzle K-major wgmma operand: 8-row x 16-byte core matrices stored as contiguous 128-byte
// blocks, consecutive along K (LBO 128 B), 8-row groups sbo bytes apart.
__device__ __forceinline__ uint64_t kmajor_desc(uint32_t addr, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// The key in P slot k (0..31) of each 32-key block. Slots 4c..4c+3 of lane c's A fragment are the
// accumulator columns that lane already holds for S (2c, 2c + 1, 8 + 2c, 9 + 2c; +16 for the upper
// half), so P is packed in place; the repacked V^T tile stores its keys in the same order.
__device__ __forceinline__ int slot_key(int k) {
  return (k & 16) + 2 * ((k >> 2) & 3) + (k & 1) + 8 * ((k >> 1) & 1);
}

// Gathers cached keys through the page table into the byte images of the attention kernel's
// shared-memory operands (one bulk copy each per tile and KV head): K
// [BN / 8 key groups][4 d chunks][8 keys][16 d bytes]; V transposed,
// [8 d groups][BN / 16 slot chunks][8 d rows][16 slots] in slot_key order. All E4M3, unchanged;
// keys at or past the sequence's length are zero, and tiles wholly past it are skipped (the
// attention reads tiles up to (length - 1) / BN only). One CTA of 2 CK threads takes CK keys of
// one tile (blockIdx.x = tile * (BN / CK) + part) for both KV heads, so every V load instruction
// reads whole 128-byte cache rows. Sliding windows (WINDOW, window > 0) gather only the tiles
// from the one holding the block's first query's first window key: the tile index counts from
// there. Full layers read the page table before the length arrives.
// Every thread issues all of its loads before it stores anything: 4 16-byte K chunks, and for V
// the 4 bytes d = 4 w .. 4 w + 3 of one head of the 16 keys of one slot chunk, which 4 byte
// transposes (PRMT) turn into 4 V^T rows of 16 slots. Lane l of warp kk takes head l / 16 and
// w = l % 16 and stores row d = 4 w + (T ^ r) at step T, r = (w >> 1) & 3: each 8-lane phase of
// the 16-byte shared-memory stores then covers the 8 rows of one 128-byte line (no bank
// conflicts), and the V^T image leaves shared memory in coalesced 16-byte stores.
constexpr int KV_HEADS = 2;

// A 32-bit global load the compiler keeps in place and in program order (volatile): see
// kv_repack_kernel.
__device__ __forceinline__ int ld_ordered(const int* p) {
  int v;
  asm volatile("ld.volatile.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int CK, bool WINDOW>
__global__ void __launch_bounds__(2 * CK) kv_repack_kernel(const uint8_t* __restrict__ kc,
                                                           const uint8_t* __restrict__ vc,
                                                           const int* __restrict__ page_table,
                                                           const int* __restrict__ cache_seqlens, int page_size,
                                                           int max_pages, int tiles, int L, int window,
                                                           uint8_t* __restrict__ kp, uint8_t* __restrict__ vp) {
  static_assert(CK >= 16 && BN % CK == 0, "a repack CTA takes whole 16-key slot chunks of one tile");
  constexpr int NT = 2 * CK;           // threads: one V word task each (KV_HEADS x CK / 16 chunks x 16 words)
  constexpr int ROW = KV_HEADS * HD;   // bytes of one cache row
  __shared__ __align__(16) int srow[CK];  // cache row of each key, -1 past the sequence
  __shared__ __align__(16) uint4 sv[KV_HEADS * CK * HD / 16];  // [head][8 d groups][CK / 16 chunks][8 d rows]
  const int t = threadIdx.x, b = blockIdx.y;
  const int jx = blockIdx.x / (BN / CK), c0 = blockIdx.x % (BN / CK) * CK;
  // Full layers: every thread reads a page-table entry (position clamped in bounds) before the
  // length, both in program order, so the two loads are in flight together and nothing waits on
  // the length first (the compiler would otherwise sink the page read below the length test).
  int page = 0;
  if (!WINDOW)
    page = ld_ordered(page_table + (size_t)b * max_pages +
                      min(jx * BN + c0 + t, max_pages * page_size - 1) / page_size);
  const int len = WINDOW ? cache_seqlens[b] : ld_ordered(cache_seqlens + b);
  const int j = WINDOW ? max(0, len - L - window + 1) / BN + jx : jx;
  if (j >= tiles || j * BN >= len) return;
  if (t < CK) {
    const int pos = j * BN + c0 + t;
    int row = -1;
    if (pos < len) {
      if (WINDOW) page = page_table[(size_t)b * max_pages + pos / page_size];
      row = page * page_size + pos % page_size;
    }
    srow[t] = row;
  }
  __syncthreads();
  // K: 16-byte chunk v of head m / 2's CK-key slice of the tile image (key (v / 32) 8 + v % 8,
  // d chunk (v / 8) % 4).
  uint4 kx[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int v = t + NT * (m & 1);
    const int row = srow[(v >> 5) * 8 + (v & 7)];
    kx[m] = make_uint4(0u, 0u, 0u, 0u);
    if (row >= 0)
      kx[m] = __ldcs(reinterpret_cast<const uint4*>(kc + (size_t)row * ROW + (m >> 1) * HD + ((v >> 3) & 3) * 16));
  }
  // V: word w of head h of the 16 keys of slot chunk kk, in slot order.
  const int kk = t >> 5, h = (t >> 4) & 1, w = t & 15;
  int rows[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int4 x = reinterpret_cast<const int4*>(srow + kk * 16)[q];
    rows[4 * q] = x.x;
    rows[4 * q + 1] = x.y;
    rows[4 * q + 2] = x.z;
    rows[4 * q + 3] = x.w;
  }
  uint32_t a[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int row = rows[slot_key(s)];
    a[s] = 0u;
    if (row >= 0) a[s] = __ldcs(reinterpret_cast<const unsigned int*>(vc + (size_t)row * ROW + h * HD + w * 4));
  }
  const size_t tile0 = ((size_t)b * KV_HEADS * tiles + j) * K_TILE;  // head 0's tile; head h is h tiles * K_TILE on
#pragma unroll
  for (int m = 0; m < 4; ++m)
    *reinterpret_cast<uint4*>(kp + tile0 + (size_t)(m >> 1) * tiles * K_TILE + c0 * HD + (t + NT * (m & 1)) * 16) =
        kx[m];
  // 4 x 4 byte transposes of slots 4 e .. 4 e + 3: o[T][e] = row d = 4 w + (T ^ r), slots 4 e .. 4 e + 3.
  const int r = (w >> 1) & 3;
  const uint32_t sa = r & 2 ? 0x7362u : 0x5140u, sb = sa ^ 0x2222u;  // byte pair (T ^ r) / 2 of 2 words, interleaved
  const uint32_t sc = r & 1 ? 0x7632u : 0x5410u, sd = sc ^ 0x2222u;  // byte (T ^ r) % 2 of those pairs
  uint32_t o[4][4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const uint32_t p0 = __byte_perm(a[4 * e], a[4 * e + 1], sa), p1 = __byte_perm(a[4 * e], a[4 * e + 1], sb);
    const uint32_t p2 = __byte_perm(a[4 * e + 2], a[4 * e + 3], sa), p3 = __byte_perm(a[4 * e + 2], a[4 * e + 3], sb);
    o[0][e] = __byte_perm(p0, p2, sc);
    o[1][e] = __byte_perm(p0, p2, sd);
    o[2][e] = __byte_perm(p1, p3, sc);
    o[3][e] = __byte_perm(p1, p3, sd);
  }
#pragma unroll
  for (int T = 0; T < 4; ++T) {
    const int d = 4 * w + (T ^ r);
    sv[h * (CK * 4) + (d >> 3) * (CK / 2) + kk * 8 + (d & 7)] = make_uint4(o[T][0], o[T][1], o[T][2], o[T][3]);
  }
  __syncthreads();
  // Head m / 2, d group u / (CK / 2): CK / 2 consecutive 16-byte rows from slot chunk c0 / 16 on.
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int u = t + NT * (m & 1);
    *reinterpret_cast<uint4*>(vp + tile0 + (size_t)(m >> 1) * tiles * V_TILE +
                              ((u / (CK / 2)) * (BN / 2) + c0 / 2 + u % (CK / 2)) * 16) = sv[(m >> 1) * (CK * 4) + u];
  }
}

// A descriptor's start-address field holds the byte address / 16, so a descriptor moves with its
// operand by adding offset / 16 (operands stay below 256 KiB of shared memory).
constexpr uint64_t DESC_STAGE = STAGE >> 4;  // descriptor step from one ring stage to the next
constexpr uint32_t SMEM_BASE = 0x400;  // dynamic shared memory offset in the CTA window (sm_90 reserves 1 KiB)

// S = Q K^T of one stage's K tile (descriptor dk; two E4M3 k32 steps) into FP16 accumulators,
// one wgmma group: SN registers of f16x2, register 2j = row g, columns 8j + 2c and 8j + 2c + 1;
// register 2j + 1 = row g + 8.
#if ATTN_BN == 256
__device__ __forceinline__ void issue_qk(uint32_t (&S)[SN], uint64_t dq, uint64_t dk) {
  wgmma_qk(S, dq, dk, 0);
  wgmma_qk(S, dq + (256 >> 4), dk + (256 >> 4), 1);
  wgmma_commit();
}
#else
__device__ __forceinline__ void issue_qk(uint32_t (&S)[SN], const uint32_t (&qa)[2][4], uint64_t dk) {
  wgmma_qk(S, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);
  wgmma_qk(S, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + (256 >> 4), 1);
  wgmma_commit();
}
#endif

// O += P [V | 1] over one stage's V^T tile (descriptor dv; PK E4M3 k32 steps), one wgmma group.
__device__ __forceinline__ void issue_pv(float (&o)[36], const uint32_t (&pa)[PK][4], uint64_t dv) {
#pragma unroll
  for (int t = 0; t < PK; ++t) wgmma_pv(o, pa[t][0], pa[t][1], pa[t][2], pa[t][3], dv + t * (256 >> 4), 1);
  wgmma_commit();
}

// f16x2 arithmetic, round to nearest.
__device__ __forceinline__ uint32_t h2_fma(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// IEEE maxNum per half: a NaN input yields the other input.
__device__ __forceinline__ uint32_t h2_max(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t h2_ex2(uint32_t x) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(d) : "r"(x));
  return d;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// (x, x) in f16x2, rounded to nearest.
__device__ __forceinline__ uint32_t h2_dup(float x) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(x));
  return d;
}

__device__ __forceinline__ float f16_round(float x) {
  float y;
  asm("{\n.reg .f16 h;\ncvt.rn.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float f16_round_up(float x) {
  float y;
  asm("{\n.reg .f16 h;\ncvt.rp.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float h2_lo(uint32_t x) {
  float y;
  asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(y) : "r"(x));
  return y;
}

__device__ __forceinline__ float h2_hi(uint32_t x) {
  float y;
  asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "r"(x));
  return y;
}

// Two f16x2 -> four E4M3 bytes (round to nearest even, saturating): lo's halves in bytes 0-1.
__device__ __forceinline__ uint32_t e4m3x4_h2(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n.reg .b16 a, b;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
      "mov.b32 %0, {a, b};\n}\n"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}

template <int N>
__device__ __forceinline__ void fence_u(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

constexpr uint32_t H2_1024 = 0x64006400u;   // 1024
constexpr uint32_t H2_8 = 0x48004800u;      // 8
constexpr uint32_t H2_1P5 = 0x3E003E00u;    // 1.5
constexpr uint32_t H2_1028 = 0x64046404u;   // 1028
constexpr uint32_t H2_NINF = 0xFC00FC00u;   // -inf
constexpr float LAZY_TAU = 0.5f;            // softmax_tile: max growth (base 2) absorbed without a rescale
constexpr float EMU_C = 0.46f;              // emu_p's centring offset target, in codes (folded into off15c)

// P = 2^(S cs - m + 8) as an approximate E4M3 code in the low byte of each half (high byte 0x64),
// on the FMA pipe: a piecewise-linear (Schraudolph) code, not correct rounding. With y = S cs - m +
// 15 = n + f, the exact code of P is 8 n + 8 (2^f - 1) for y >= 1 and 2^(y + 2) below (E4M3
// subnormals, P < 2^-6). emu_p computes yc = f16(S cs + off15c), off15c = 15 - m - EMU_C / 8
// rounded to the nearest f16, and returns max(rne(8 yc), rne(1.5 yc + 4), 0): 2^f ~ 1 + f with the
// line moved down by c = 8 (15 - m - off15c) codes to centre its error, and for the subnormal codes
// the line through codes 1 and 4 (y = -2 and 0). Rounding to nearest keeps c near EMU_C as off15c's
// ulp grows: c is 0.43-0.50 while |15 - m| < 32, and averages 0.49 for |15 - m| in [32, 64) (0.375
// where 15 - m sits in a coarser binade than 8 - m); rounding up (cd57-lin-m58) left c at 0.25 there
// and near 0 from 64. fma(yc, 8, 1024) and fma(yc, 1.5, 1028) land in [1024, 2048), where f16 rounds
// to integers, so each is 1024 + a code; max(., 1024) maps the -inf of a masked score, NaN, +inf
// and codes below 0 to code 0. A row max that just moved the running max sits at y = 15 + r,
// 0 <= r < 1/16 (softmax_tile rounds m down), where 8 y - c rounds to code 120 (P = 256) as on the
// MUFU path; a tile max that grew by up to LAZY_TAU without a rescale sits at y <= 15.5, where the
// line reads code 124 (384) for 2^8.5 = 362 (MUFU path 352). Measured on the CPU (tune/emu-c4.py,
// y uniform in [-4, 15.5], S rounded to f16, row maxima x = S cs drawn per range): mean relative
// error over y >= 1 minus the MUFU path's -0.02% for x in [-10, 8), +0.09% in [8, 31), -0.31% in
// [31, 47), -0.32% in [47, 64) (+0.21% at most, in [23, 31); P-weighted within 0.03 points of
// these); std 3.17% (correct rounding 2.66%); 17-18% of codes differ from correct rounding. Every
// reachable yc (<= 15 + LAZY_TAU) gives a code <= 124; code 125 first at yc 15.57, byte 0x7F (NaN)
// at 15.82.
__device__ __forceinline__ uint32_t emu_p(uint32_t s, uint32_t cs2, uint32_t off15c) {
  const uint32_t yc = h2_fma(s, cs2, off15c);
  return h2_max(h2_max(h2_fma(yc, H2_8, H2_1024), h2_fma(yc, H2_1P5, H2_1028)), H2_1024);
}

// emur_p for the sliding module that puts every exponential on the FMA pipe (EMU_ALL: mask 0xFFFF):
// the full-layer body's emur_p (see there): emu_p's clamp on yc through fma.rn.relu.f16x2, no
// subnormal line, two HFMA2 per register.
constexpr bool EMU_ALL = EMU_MASK == 0xFFFFu;
__device__ __forceinline__ uint32_t h2_fma_relu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t emur_p(uint32_t s, uint32_t cs2, uint32_t off15c) {
  return h2_fma(h2_fma_relu(s, cs2, off15c), H2_8, H2_1024);
}

// Online softmax of one FP16 S tile in place: S -> P (f16x2 values on the MUFU registers, 1024 +
// approximate E4M3 codes (emu_p) on the A registers EMU_MASK selects). Rows g and g + 8 of the
// thread are the queries at positions pq and pq + 1; kb is the key position of S column 2c of the
// tile. When a row's max x moves, m0 / m1 take the largest m <= x for which 8 - m is exact in f16
// (the offsets use m exactly), so the row's largest score lands at 2^(8 + r), 0 <= r < 1/16, and
// rounds to E4M3 256 on both paths. Returns whether a row's max moved; o must then be scaled by
// a0 / a1 before the next PV.
__device__ __forceinline__ bool softmax_tile(uint32_t (&S)[SN], float& m0, float& m1, float& a0, float& a1,
                                             bool masked, int kb, int pq, int window, float cs, uint32_t cs2) {
  if (masked) {
    // Key k is visible to query q iff 0 <= q - k < window (full layers: window 0 means 2^31), so a
    // score is masked iff (unsigned)(q - k) >= wl. With d = pq - k0: g0 (pq, k0) is d, g1 (pq, k1)
    // is d - 1, h0 (pq + 1, k0) is d + 1 and h1 (pq + 1, k1) is d again.
    const unsigned wl = window ? static_cast<unsigned>(window) : 0x80000000u;
    const int base = pq - kb;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int d = base - 8 * jj;
      const bool g0 = static_cast<unsigned>(d) >= wl, g1 = static_cast<unsigned>(d - 1) >= wl;
      const bool h0 = static_cast<unsigned>(d + 1) >= wl, h1 = g0;
      S[2 * jj] = prmt(S[2 * jj], H2_NINF, (g0 ? 0x0054u : 0x0010u) | (g1 ? 0x7600u : 0x3200u));
      S[2 * jj + 1] = prmt(S[2 * jj + 1], H2_NINF, (h0 ? 0x0054u : 0x0010u) | (h1 ? 0x7600u : 0x3200u));
    }
  }
  uint32_t xg = h2_max(S[0], S[4]), yg = h2_max(S[2], S[6]);
  uint32_t xh = h2_max(S[1], S[5]), yh = h2_max(S[3], S[7]);
#pragma unroll
  for (int jj = 4; jj < NJ; jj += 2) {
    xg = h2_max(xg, S[2 * jj]);
    yg = h2_max(yg, S[2 * jj + 2]);
    xh = h2_max(xh, S[2 * jj + 1]);
    yh = h2_max(yh, S[2 * jj + 3]);
  }
  xg = h2_max(xg, yg);
  xh = h2_max(xh, yh);
  // (row g, row g + 8) maxima of this thread's columns, then of the quad's.
  uint32_t x = h2_max(prmt(xg, xh, 0x5410u), prmt(xg, xh, 0x7632u));
  x = h2_max(x, __shfl_xor_sync(0xffffffffu, x, 1));
  x = h2_max(x, __shfl_xor_sync(0xffffffffu, x, 2));
  const float x0 = h2_lo(x) * cs, x1 = h2_hi(x) * cs;
  a0 = 1.f;
  a1 = 1.f;
  // Lazy max (FlashAttention-4): keep the running max until a row's tile max exceeds it by more
  // than LAZY_TAU (base 2). P then stays below 2^(8 + LAZY_TAU + 1/16) = 378, inside E4M3 (448)
  // and the FMA-pipe code range (emu_p: code <= 124 < 0x7F); o and the ones-column row sums share
  // the stale max, so the final normalization is unchanged. Fewer tiles pay the o rescale.
  const bool u0 = x0 > m0 + LAZY_TAU, u1 = x1 > m1 + LAZY_TAU;
  if (u0) {
    const float mn = 8.f - f16_round_up(8.f - x0);
    a0 = ex2(m0 - mn);
    m0 = mn;
  }
  if (u1) {
    const float mn = 8.f - f16_round_up(8.f - x1);
    a1 = ex2(m1 - mn);
    m1 = mn;
  }
  const float b0 = m0 == -INFINITY ? 0.f : 8.f - m0, b1 = m1 == -INFINITY ? 0.f : 8.f - m1;
  // o8 = f16(8 - m) is exact; emu_p's off15c = 15 - m - EMU_C / 8 rounded to the nearest f16.
  const uint32_t o8g = h2_dup(b0), o8h = h2_dup(b1);
  const uint32_t o15g = h2_dup(b0 + (7.f - EMU_C / 8.f));
  const uint32_t o15h = h2_dup(b1 + (7.f - EMU_C / 8.f));
#pragma unroll
  for (int t = 0; t < PK; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // A register i of k32 step t takes S registers r and r + 2 (row g for even i, g + 8 for odd).
      const int r = 8 * t + (i & 1) + 4 * (i >> 1);
      if (emu_reg(t, i)) {
        const uint32_t off = (i & 1) ? o15h : o15g;
        S[r] = EMU_ALL ? emur_p(S[r], cs2, off) : emu_p(S[r], cs2, off);
        S[r + 2] = EMU_ALL ? emur_p(S[r + 2], cs2, off) : emu_p(S[r + 2], cs2, off);
      } else {
        const uint32_t off = (i & 1) ? o8h : o8g;
        S[r] = h2_ex2(h2_fma(S[r], cs2, off));
        S[r + 2] = h2_ex2(h2_fma(S[r + 2], cs2, off));
      }
    }
  return u0 || u1;
}

__device__ __forceinline__ void rescale(float (&o)[36], float a0, float a1) {
#pragma unroll
  for (int jj = 0; jj < 9; ++jj) {
    o[4 * jj] *= a0;
    o[4 * jj + 1] *= a0;
    o[4 * jj + 2] *= a1;
    o[4 * jj + 3] *= a1;
  }
}

// P (in the S registers) -> the E4M3 A fragments of the PK k32 steps of PV. A register i of step
// t holds the accumulator columns the FP32 layout packed there (slot_key order): S registers r
// and r + 2 with r = 8 t + (i & 1) + 4 (i >> 1).
__device__ __forceinline__ void pack_p(const uint32_t (&S)[SN], uint32_t (&pa)[PK][4]) {
#pragma unroll
  for (int t = 0; t < PK; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 8 * t + (i & 1) + 4 * (i >> 1);
      pa[t][i] = emu_reg(t, i) ? prmt(S[r], S[r + 2], 0x6420u) : e4m3x4_h2(S[r], S[r + 2]);
    }
}

// SGLang's FusedRMSNormGate over one head's 64 attention outputs, which LANES consecutive lanes
// hold N each: rounds them to BF16 in place (the attention output as FA3 stores it) and returns
// rsqrt(mean(x^2) + eps) of the rounded values (no norm weight).
template <int LANES, int N>
__device__ __forceinline__ float norm_rstd(float (&x)[N], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
    ss = fmaf(x[i], x[i], ss);
  }
#pragma unroll
  for (int o = 1; o < LANES; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  return rsqrtf(ss * (1.f / HD) + eps);
}

// The output gate's sigmoid as SGLang's norm_gate kernel computes it.
__device__ __forceinline__ float sigmoid_gate(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// Sliding (128-key) build: with one key-range split the kernel applies the output RMSNorm and
// sigmoid gate itself (norm_gate on the BF16-rounded output, as attn_combine_kernel does), the
// gate copied into shared memory before the key loop so its latency hides behind it.
// Sixteen bytes global -> shared through the async-copy path (no registers held while in flight).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// Each consumer thread's 16 staged gate words, after the Q tiles: warp w's 16 x 32 words at
// GOFF + 2048 w, word k of a lane at 32 k + lane (lanes consecutive, so the epilogue reads are
// conflict-free).
constexpr int GOFF = QOFF + NW * Q_TILE;
constexpr int G_TILE = 4 * 16 * 32 * 4;  // bytes of one consumer warpgroup's staged gate
static_assert(GOFF + NW * G_TILE <= 227 * 1024, "the staged gate must fit beside the key ring");

// One CTA: NW consumer warpgroups of 64 query rows (8 tokens x the 8 query heads of KV head h,
// row 16 w + g = token 2 w, head g; row + 8 = token 2 w + 1) and one producer warpgroup whose
// first thread streams the repacked K and V^T tiles, latest first, into a STAGES-deep mbarrier
// ring. Per tile: S = Q K^T into FP16 accumulators (E4M3 wgmma m64nBNk32, Q from registers),
// online softmax in base 2 on f16x2 (max with packed halves; P = 2^(S cs - m + 8) through
// MUFU.EX2.F16 and then rounded to E4M3 in registers (as FA3 does) on the A registers outside
// EMU_MASK, and as approximate E4M3 codes (emu_p's piecewise-linear code) on the FMA pipe on those
// inside it), O += P [V | 1] (E4M3 wgmma m64n72k32 into FP32: columns 64..71 accumulate the row
// sums of the same rounded P). Two S buffers: trip n issues PV(n - 1) and QK(n + 1), then runs the
// softmax of tile n while both execute.
// splits > 1: blockIdx.x % splits takes one contiguous range of the key tiles and stores the
// unnormalized O, running max and row sum for attn_combine_kernel.
__global__ void __launch_bounds__(128 * (NW + 1), 1) fp8_attn_kernel(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ kp, const uint8_t* __restrict__ vp,
    const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml, int batch, int L,
    int hkv, int tiles, int window, float scale_log2, int splits, int mblocks,
    const __nv_bfloat16* __restrict__ gate, int gate_stride, float o_eps) {
  constexpr int TOK = 8 * NW;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  const int split = blockIdx.x % splits;
  const int hb = blockIdx.x / splits;
  const int h = hb % hkv;
  const int mb = mblocks - 1 - hb / hkv;  // longest query blocks first, KV heads interleaved
  const int b = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int seq = cache_seqlens[b] - L;
  const int t0 = mb * TOK;
  const int t_last = min(t0 + TOK, L) - 1;
  const int jhi = (seq + t_last) / BN;
  const int jlo = window ? max(0, seq + t0 - window + 1) / BN : 0;
  const int per = (jhi - jlo + splits) / splits;
  const int top = jhi - split * per;  // this split's tiles: top, top - 1, ..., top - ntiles + 1
  const int ntiles = max(0, min(per, top - jlo + 1));

  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 4 * NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = threadIdx.x; i < STAGES * (ONES / 16); i += blockDim.x) {
    const int s = i / (ONES / 16), o = i % (ONES / 16);
    *reinterpret_cast<uint4*>(smem + s * STAGE + K_TILE + V_TILE + 16 * o) =
        make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // Descriptors below assume dynamic shared memory starts at SMEM_BASE in the CTA's window.
  if ((smem_u32(smem) & 0x3FFFF) != SMEM_BASE) __trap();
  __syncthreads();

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NW == 2 ? 40 : 24));
    if (warp == 0 && lane == 0) {
      const size_t base = (size_t)(b * hkv + h) * tiles;
      for (int n = 0; n < ntiles; ++n) {
        const int s = n % STAGES;
        if (n >= STAGES) mbar_wait(&empty[s], ((n / STAGES) - 1) & 1);
        const size_t tile = base + top - n;
        mbar_expect_tx(&full[s], K_TILE + V_TILE);
        bulk_load(smem_u32(smem + s * STAGE), kp + tile * K_TILE, K_TILE, &full[s]);
        bulk_load(smem_u32(smem + s * STAGE + K_TILE), vp + tile * V_TILE, V_TILE, &full[s]);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NW == 2 ? 232 : NW == 3 ? 160 : 120));
  const int cw = (warp >> 2) - 1, wq = warp & 3, g = lane >> 2, c = lane & 3;
  const int tw = t0 + 8 * cw;  // first token of this warpgroup
  const int ta = tw + 2 * wq;  // token of this thread's row g; row g + 8 is token ta + 1
  const int nq = hkv * GQA;
  const int qh = h * GQA + g;
#if ATTN_BN == 256
  // This warpgroup's 64 query rows (row 16 wq + 8 hh + g = token tw + 2 wq + hh, head g) staged
  // in shared memory in the K tiles' K-major core-matrix layout, [8-row group][4 16-byte k
  // chunks][8 rows][16 B]: QK^T reads Q through a descriptor instead of 8 A registers.
  uint8_t* qs = smem + QOFF + cw * Q_TILE;
  for (int i = threadIdx.x & 127; i < 64 * 4; i += 128) {
    const int row = i >> 2, ch = i & 3;
    const int token = min(tw + 2 * (row >> 4) + ((row >> 3) & 1), L - 1);
    const uint4 v = *reinterpret_cast<const uint4*>(q + ((size_t)(b * L + token) * nq + h * GQA + (row & 7)) * HD + ch * 16);
    *reinterpret_cast<uint4*>(qs + (row >> 3) * 512 + ch * 128 + (row & 7) * 16) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");  // this warpgroup only
  const uint64_t dq = kmajor_desc(SMEM_BASE + QOFF + cw * Q_TILE, 512);
#else
  uint32_t qa[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint8_t* qr = q + ((size_t)(b * L + min(ta + r, L - 1)) * nq + qh) * HD + 4 * c;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      qa[s][r] = *reinterpret_cast<const uint32_t*>(qr + 32 * s);
      qa[s][r + 2] = *reinterpret_cast<const uint32_t*>(qr + 32 * s + 16);
    }
  }
#endif
  if (splits == 1) {
    // Head-leader 16B staging: the c == 0 lane of each head's 4-lane group copies the whole
    // 8-dim (16B) slice its group needs (same global bytes to the same smem words as the old
    // per-thread 4B copies: 4x fewer global transactions). Both addresses are 16B-aligned for
    // c == 0 (gate rows 16B-aligned and head/JJ strides multiples of 16B; smem word k of a lane
    // at 32 k + lane, lane = 4 g for c == 0). The other lanes read the leader's words after the
    // key loop (wait + __syncwarp there); the loop's mbarriers sit between commit and use.
    const uint32_t gs = smem_u32(smem + GOFF) + 4 * ((cw * 4 + wq) * 512 + lane);
    if (c == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const __nv_bfloat16* gr = gate + (size_t)(b * L + min(ta + r, L - 1)) * gate_stride + qh * HD;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) cp_async16(gs + 128 * (8 * r + jj), gr + 8 * jj);
      }
      cp_async_commit();
    }
  }
  const float cs = f16_round(scale_log2 * *k_scale);  // the scores' scale to base 2, as f16 holds it
  const uint32_t cs2 = h2_dup(cs);
  const int pq = seq + ta;  // query position of row g (row g + 8: pq + 1)
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY;
  // Tiles that hold a key some row of this warpgroup must not see (causal edge, window start).
  auto masked = [&](int j) { return j * BN + BN - 1 > seq + tw || (window && j * BN <= seq + tw + 7 - window); };
  if (ntiles > 0) {
    uint32_t pa[PK][4];
    float a0, a1;
#if ATTN_BN == 256
    // The ring's shared-memory address is the compile-time SMEM_BASE (checked in the prologue), so
    // the K/V descriptors are constants plus the uniform stage offset.
    const uint64_t dk0 = kmajor_desc(SMEM_BASE, 512), dv0 = kmajor_desc(SMEM_BASE + K_TILE, 8 * BN);
#else
    const uint32_t sbase = smem_u32(smem);
    const uint64_t dk0 = kmajor_desc(sbase, 512), dv0 = kmajor_desc(sbase + K_TILE, 8 * BN);
#endif
#if ATTN_BN == 256
    uint32_t S[SN];
    // One S buffer (256 FP16 key columns take 64 registers; two would not fit): trip n issues
    // QK(n) and PV(n - 1) together behind one fence, waits for QK(n), runs the softmax of tile n
    // while PV(n - 1) executes, then retires PV(n - 1) before o is rescaled and P(n) is packed.
    // Tile n sits in ring stage s with full-barrier phase ph.
    mbar_wait(&full[0], 0);
    wgmma_fence();
    issue_qk(S, dq, dk0);
    wgmma_wait0();
    fence_u(S);
    softmax_tile(S, m0, m1, a0, a1, masked(top), top * BN + 2 * c, pq, window, cs, cs2);
    pack_p(S, pa);
    int s = 0;
    uint32_t ph = 0;
    for (int n = 1; n < ntiles; ++n) {
      const int sp = s;  // stage of tile n - 1, whose V feeds PV(n - 1)
      s = s + 1 == STAGES ? 0 : s + 1;
      ph ^= s == 0;
      mbar_wait(&full[s], ph);
      const uint64_t dk = dk0 + s * DESC_STAGE, dv = dv0 + sp * DESC_STAGE;
      wgmma_fence();
      issue_qk(S, dq, dk);
      issue_pv(o, pa, dv);
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fence_u(S);
      const bool up = softmax_tile(S, m0, m1, a0, a1, masked(top - n), (top - n) * BN + 2 * c, pq, window, cs, cs2);
      // ptxas hoists a wait_group to the top of its basic block; waiting inside a branch on the
      // warp's rescale decision keeps it after the softmax (distinct asm text keeps the waits
      // apart). Rows whose max did not move have a0 = a1 = 1, so rescaling the whole warp is exact.
      if (__any_sync(0xffffffffu, up)) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence_f(o);
        rescale(o, a0, a1);
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0; // no rescale\n" ::: "memory");
        fence_f(o);
      }
      hold(pa);
      if (lane == 0) mbar_arrive(&empty[sp]);
      pack_p(S, pa);
    }
    wgmma_fence();
    issue_pv(o, pa, dv0 + s * DESC_STAGE);
#else
    uint32_t S0[SN], S1[SN];
    // Tile n sits in ring stage n % STAGES; its full barrier completes phase (n / STAGES) & 1.
    // Trip n issues QK(n + 1) into the free S buffer and then PV(n - 1), one fence ahead of both
    // (barrier wait and descriptor arithmetic before it), runs the softmax of tile n while they
    // execute, and retires both with wait_group 0 before o is rescaled: ptxas serializes wgmma
    // (C7513 / C7515) when other instructions define their inputs or accumulators inside an open
    // pipeline stage. QK(n + 1) is first in the queue, so waiting for PV(n - 1) costs it nothing.
    mbar_wait(&full[0], 0);
    wgmma_fence();
    issue_qk(S0, qa, dk0);
    wgmma_wait0();
    fence_u(S0);
    // Ring bookkeeping carried from trip to trip (no division by STAGES in the loop): the stages of
    // tiles n - 1 and n + 1 and the full-barrier phase of tile n + 1.
    int st_p = STAGES - 1, st_n = 1 % STAGES;
    uint32_t ph_n = 0;
    // Sc holds the scores of tile n; Sn is free. MORE: tile n + 1 exists. PV: tile n - 1 exists.
    auto trip = [&](uint32_t (&Sc)[SN], uint32_t (&Sn)[SN], int n, auto pv_tag, auto more_tag) {
      constexpr bool PV = decltype(pv_tag)::value, MORE = decltype(more_tag)::value;
      const int sp = st_p;  // stage of tile n - 1, whose V feeds PV(n - 1)
      if constexpr (MORE) mbar_wait(&full[st_n], ph_n);
      const uint64_t dk = dk0 + st_n * DESC_STAGE;
      if constexpr (MORE || PV) {
        wgmma_fence();
        if constexpr (MORE) issue_qk(Sn, qa, dk);
        if constexpr (PV) issue_pv(o, pa, dv0 + sp * DESC_STAGE);
      }
      const bool up = softmax_tile(Sc, m0, m1, a0, a1, masked(top - n), (top - n) * BN + 2 * c, pq, window, cs, cs2);
      // ptxas hoists a wait_group to the top of its basic block; waiting inside a branch on the
      // warp's rescale decision keeps it after the softmax (distinct asm text keeps the waits
      // apart). Rows whose max did not move have a0 = a1 = 1, so rescaling the whole warp is exact.
      if (__any_sync(0xffffffffu, up)) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence_f(o);
        rescale(o, a0, a1);
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0; // no rescale\n" ::: "memory");
        fence_f(o);
      }
      if constexpr (MORE) fence_u(Sn);
      if constexpr (PV) hold(pa);
      if constexpr (PV) {
        if (lane == 0) mbar_arrive(&empty[sp]);
      }
      pack_p(Sc, pa);
      st_p = st_p + 1 == STAGES ? 0 : st_p + 1;
      if (++st_n == STAGES) {
        st_n = 0;
        ph_n ^= 1u;
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (ntiles > 1) trip(S0, S1, 0, F{}, T{});
    else trip(S0, S1, 0, F{}, F{});
    // Trips alternate the S buffers; the last trip (no tile n + 1) is its own instance.
    for (int n = 1; n < ntiles; n += 2) {
      if (n + 1 == ntiles) {
        trip(S1, S0, n, T{}, F{});
        break;
      }
      trip(S1, S0, n, T{}, T{});
      if (n + 2 == ntiles) {
        trip(S0, S1, n + 1, T{}, F{});
        break;
      }
      trip(S0, S1, n + 1, T{}, T{});
    }
    wgmma_fence();
    issue_pv(o, pa, dv0 + st_p * DESC_STAGE);  // st_p: the stage of tile ntiles - 1 by now
#endif
    wgmma_wait0();
    fence_f(o);
    hold(pa);
  }
  const float vs = *v_scale;
  if (splits == 1) {
    if (c == 0) cp_async_wait_all();  // the head leader's 16B copies
    __syncwarp();  // the c != 0 lanes join their leader's staged words here
  }
  const int rows = batch * L * nq;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int t = ta + r;
    if (t >= L) continue;
    const size_t row = (size_t)(b * L + t) * nq + qh;
    const float l = o[32 + 2 * r];
    if (splits == 1) {
      const float inv = vs / l;
      __nv_bfloat16* dst = out + row * HD + 2 * c;
      // norm_gate as attn_combine_kernel applies it (t is warp-uniform, so every lane joins
      // norm_rstd's shuffles; the four lanes c of a row hold its 64 outputs).
      float x[16];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        x[2 * jj] = o[4 * jj + 2 * r] * inv;
        x[2 * jj + 1] = o[4 * jj + 2 * r + 1] * inv;
      }
      const float rstd = norm_rstd<4, 16>(x, o_eps);
      const uint32_t* gw = reinterpret_cast<const uint32_t*>(smem + GOFF) + (cw * 4 + wq) * 512 + lane;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const uint32_t word = gw[32 * (8 * r + jj)];
        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word));
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * jj) =
            __floats2bfloat162_rn(x[2 * jj] * rstd * sigmoid_gate(gv.x), x[2 * jj + 1] * rstd * sigmoid_gate(gv.y));
      }
    } else {
      const size_t pr = (size_t)split * rows + row;
      float* dst = part_o + pr * HD + 2 * c;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(dst + 8 * jj) = make_float2(o[4 * jj + 2 * r], o[4 * jj + 2 * r + 1]);
      if (c == 0) {
        part_ml[2 * pr] = r ? m1 : m0;
        part_ml[2 * pr + 1] = l;
      }
    }
  }
}

// Merges the key-range splits of each query row (log-sum-exp in base 2), applies the output norm
// and gate (norm_gate) and stores BF16. Eight lanes a row, eight dims a lane.
__global__ void __launch_bounds__(256) attn_combine_kernel(const float* __restrict__ part_o,
                                                           const float* __restrict__ part_ml,
                                                           const float* __restrict__ v_scale,
                                                           const __nv_bfloat16* __restrict__ gate, int gate_stride,
                                                           float o_eps, __nv_bfloat16* __restrict__ out, int rows,
                                                           int nq, int splits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i >> 3, ch = i & 7;
  if (row >= rows) return;  // rows is a multiple of 16: whole warps leave
  // One lane per row (ch==0) computes the LSE weights; a row's 8 lanes are contiguous in one
  // warp and width-8 shuffles broadcast w/inv (bit-exact: same inputs, order and ops).
  float mx = -INFINITY;
  if (ch == 0) {
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[2 * ((size_t)s * rows + row)]);
  }
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float l = 0.f;
  for (int s = 0; s < splits; ++s) {
    const size_t pr = (size_t)s * rows + row;
    float w;
    if (ch == 0) {
      const float m = part_ml[2 * pr];
      w = (m == -INFINITY) ? 0.f : exp2f(m - mx);
      l += w * part_ml[2 * pr + 1];
    }
    w = __shfl_sync(0xffffffffu, w, 0, 8);
    if (w == 0.f) continue;
    const float4 x = *reinterpret_cast<const float4*>(part_o + pr * HD + 8 * ch);
    const float4 y = *reinterpret_cast<const float4*>(part_o + pr * HD + 8 * ch + 4);
    acc[0] += w * x.x; acc[1] += w * x.y; acc[2] += w * x.z; acc[3] += w * x.w;
    acc[4] += w * y.x; acc[5] += w * y.y; acc[6] += w * y.z; acc[7] += w * y.w;
  }
  l = __shfl_sync(0xffffffffu, l, 0, 8);
  const float inv = *v_scale / l;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] *= inv;
  const float rstd = norm_rstd<8, 8>(acc, o_eps);
  const uint4 graw = *reinterpret_cast<const uint4*>(gate + (size_t)(row / nq) * gate_stride + (row % nq) * HD + 8 * ch);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint32_t pk[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gv = __bfloat1622float2(g2[e]);
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * e] * rstd * sigmoid_gate(gv.x),
                                                   acc[2 * e + 1] * rstd * sigmoid_gate(gv.y));
    pk[e] = *reinterpret_cast<const uint32_t*>(&v);
  }
  *reinterpret_cast<uint4*>(out + (size_t)row * HD + 8 * ch) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

}  // namespace

void fp8_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                   torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor gate,
                   torch::Tensor kp, torch::Tensor vp, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                   int64_t q_len, int64_t page_size, int64_t window, double scale_log2, double o_eps,
                   int64_t splits) {
  const int batch = (int)cache_seqlens.size(0), hkv = (int)k_cache.size(2), L = (int)q_len;
  const int tiles = (int)kp.size(2);
  TORCH_CHECK(k_cache.size(3) == HD && hkv == KV_HEADS && q.size(1) == hkv * GQA && kp.size(3) == K_TILE &&
                  vp.size(3) == V_TILE,
              "unexpected attention shapes");
  TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.size(0) == q.size(0) && gate.size(1) == q.size(1) * HD &&
                  gate.stride(1) == 1 && gate.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0,
              "the output gate must be [T, Hq * 64] BF16 with 16-byte aligned rows");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // A window's keys for the whole block span at most L + window - 1 positions.
  const int repack_tiles = window ? std::min(tiles, (L + (int)window + BN - 2) / BN + 1) : tiles;
  // Keys per repack CTA (shape-only): the largest of 128, 64, 32, 16 that gives 2 CTAs per SM.
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int ck = 128;
  while (ck > 16 && repack_tiles * (BN / ck) * batch < 2 * sms) ck /= 2;
  const auto repack = [&](auto sliding) {
    constexpr bool W = decltype(sliding)::value;
    const auto kernel = ck == 128 ? kv_repack_kernel<128, W>
                        : ck == 64 ? kv_repack_kernel<64, W>
                        : ck == 32 ? kv_repack_kernel<32, W>
                                   : kv_repack_kernel<16, W>;
    kernel<<<dim3(repack_tiles * (BN / ck), batch), 2 * ck, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()), reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
        page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), (int)page_size, (int)page_table.size(1), tiles,
        L, (int)window, kp.data_ptr<uint8_t>(), vp.data_ptr<uint8_t>());
  };
  if (window) repack(std::true_type{});
  else repack(std::false_type{});
  constexpr int smem = GOFF + NW * G_TILE;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(fp8_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) ==
                cudaSuccess, "attention shared-memory opt-in failed");
    configured = true;
  }
  const int mblocks = (L + 8 * NW - 1) / (8 * NW);
  fp8_attn_kernel<<<dim3(mblocks * (int)splits * hkv, 1, batch), 128 * (NW + 1), smem, stream>>>(
      reinterpret_cast<const uint8_t*>(q.data_ptr()), kp.data_ptr<uint8_t>(),
      vp.data_ptr<uint8_t>(), cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part_o.data_ptr<float>(),
      part_ml.data_ptr<float>(), batch, L, hkv, tiles, (int)window, (float)scale_log2, (int)splits, mblocks,
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)o_eps);
  // splits > 1: the merge applies the output norm and gate; splits == 1: the attention epilogue.
  if (splits > 1) {
    const int rows = batch * L * hkv * GQA;
    attn_combine_kernel<<<(rows * 8 + 255) / 256, 256, 0, stream>>>(
        part_o.data_ptr<float>(), part_ml.data_ptr<float>(), v_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)o_eps,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, hkv * GQA, (int)splits);
  }
}
"""

# Full layers (256-key tiles) only: t-0150 attn-bitexact-diet b94a1f6f's body (lazy-max warp fast path,
# r1b test diet: trip tests n < nmask and kb rides loop-carried, 3 fewer ops/trip; bit-exact),
# laundered stage descriptors, elected arrivals, with the same interval mask. Sliding layers keep
# _ATTN_BODY: the diet slowed them (c2 0.985, c5 0.982 on slot 8).
_ATTN_BODY_FULL = r"""
// No-swizzle K-major wgmma operand: 8-row x 16-byte core matrices stored as contiguous 128-byte
// blocks, consecutive along K (LBO 128 B), 8-row groups sbo bytes apart.
__device__ __forceinline__ uint64_t kmajor_desc(uint32_t addr, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// The key in P slot k (0..31) of each 32-key block. Slots 4c..4c+3 of lane c's A fragment are the
// accumulator columns that lane already holds for S (2c, 2c + 1, 8 + 2c, 9 + 2c; +16 for the upper
// half), so P is packed in place; the repacked V^T tile stores its keys in the same order.
__device__ __forceinline__ int slot_key(int k) {
  return (k & 16) + 2 * ((k >> 2) & 3) + (k & 1) + 8 * ((k >> 1) & 1);
}

// Gathers cached keys through the page table into the byte images of the attention kernel's
// shared-memory operands (one bulk copy each per tile and KV head): K
// [BN / 8 key groups][4 d chunks][8 keys][16 d bytes]; V transposed,
// [8 d groups][BN / 16 slot chunks][8 d rows][16 slots] in slot_key order. All E4M3, unchanged;
// keys at or past the sequence's length are zero, and tiles wholly past it are skipped (the
// attention reads tiles up to (length - 1) / BN only). One CTA of 2 CK threads takes CK keys of
// one tile (blockIdx.x = tile * (BN / CK) + part) for both KV heads, so every V load instruction
// reads whole 128-byte cache rows. Sliding windows (WINDOW, window > 0) gather only the tiles
// from the one holding the block's first query's first window key: the tile index counts from
// there. Full layers read the page table before the length arrives.
// Every thread issues all of its loads before it stores anything: 4 16-byte K chunks, and for V
// the 4 bytes d = 4 w .. 4 w + 3 of one head of the 16 keys of one slot chunk, which 4 byte
// transposes (PRMT) turn into 4 V^T rows of 16 slots. Lane l of warp kk takes head l / 16 and
// w = l % 16 and stores row d = 4 w + (T ^ r) at step T, r = (w >> 1) & 3: each 8-lane phase of
// the 16-byte shared-memory stores then covers the 8 rows of one 128-byte line (no bank
// conflicts), and the V^T image leaves shared memory in coalesced 16-byte stores.
constexpr int KV_HEADS = 2;

// A 32-bit global load the compiler keeps in place and in program order (volatile): see
// kv_repack_kernel.
__device__ __forceinline__ int ld_ordered(const int* p) {
  int v;
  asm volatile("ld.volatile.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int CK, bool WINDOW>
__global__ void __launch_bounds__(2 * CK) kv_repack_kernel(const uint8_t* __restrict__ kc,
                                                           const uint8_t* __restrict__ vc,
                                                           const int* __restrict__ page_table,
                                                           const int* __restrict__ cache_seqlens, int page_size,
                                                           int max_pages, int tiles, int L, int window,
                                                           uint8_t* __restrict__ kp, uint8_t* __restrict__ vp) {
  static_assert(CK >= 16 && BN % CK == 0, "a repack CTA takes whole 16-key slot chunks of one tile");
  constexpr int NT = 2 * CK;           // threads: one V word task each (KV_HEADS x CK / 16 chunks x 16 words)
  constexpr int ROW = KV_HEADS * HD;   // bytes of one cache row
  __shared__ __align__(16) int srow[CK];  // cache row of each key, -1 past the sequence
  __shared__ __align__(16) uint4 sv[KV_HEADS * CK * HD / 16];  // [head][8 d groups][CK / 16 chunks][8 d rows]
  const int t = threadIdx.x, b = blockIdx.y;
  const int jx = blockIdx.x / (BN / CK), c0 = blockIdx.x % (BN / CK) * CK;
  // Full layers: each srow thread reads its page-table entry (position clamped in bounds) before
  // the length, both in program order, so the two loads are in flight together and nothing waits
  // on the length first (the compiler would otherwise sink the page read below the length test).
  // Threads past CK never consume page (the srow block below is t < CK); their volatile loads
  // were dead but unremovable, so the warp-uniform t < CK guard deletes CK of them per CTA.
  int page = 0;
  if (!WINDOW && t < CK)
    page = ld_ordered(page_table + (size_t)b * max_pages +
                      min(jx * BN + c0 + t, max_pages * page_size - 1) / page_size);
  const int len = WINDOW ? cache_seqlens[b] : ld_ordered(cache_seqlens + b);
  const int j = WINDOW ? max(0, len - L - window + 1) / BN + jx : jx;
  if (j >= tiles || j * BN >= len) return;
  if (t < CK) {
    const int pos = j * BN + c0 + t;
    int row = -1;
    if (pos < len) {
      if (WINDOW) page = page_table[(size_t)b * max_pages + pos / page_size];
      row = page * page_size + pos % page_size;
    }
    srow[t] = row;
  }
  __syncthreads();
  // K: 16-byte chunk v of head m / 2's CK-key slice of the tile image (key (v / 32) 8 + v % 8,
  // d chunk (v / 8) % 4).
  uint4 kx[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int v = t + NT * (m & 1);
    const int row = srow[(v >> 5) * 8 + (v & 7)];
    kx[m] = make_uint4(0u, 0u, 0u, 0u);
    if (row >= 0)
      kx[m] = __ldcs(reinterpret_cast<const uint4*>(kc + (size_t)row * ROW + (m >> 1) * HD + ((v >> 3) & 3) * 16));
  }
  // V: word w of head h of the 16 keys of slot chunk kk, in slot order.
  const int kk = t >> 5, h = (t >> 4) & 1, w = t & 15;
  int rows[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int4 x = reinterpret_cast<const int4*>(srow + kk * 16)[q];
    rows[4 * q] = x.x;
    rows[4 * q + 1] = x.y;
    rows[4 * q + 2] = x.z;
    rows[4 * q + 3] = x.w;
  }
  uint32_t a[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int row = rows[slot_key(s)];
    a[s] = 0u;
    if (row >= 0) a[s] = __ldcs(reinterpret_cast<const unsigned int*>(vc + (size_t)row * ROW + h * HD + w * 4));
  }
  const size_t tile0 = ((size_t)b * KV_HEADS * tiles + j) * K_TILE;  // head 0's tile; head h is h tiles * K_TILE on
#pragma unroll
  for (int m = 0; m < 4; ++m)
    *reinterpret_cast<uint4*>(kp + tile0 + (size_t)(m >> 1) * tiles * K_TILE + c0 * HD + (t + NT * (m & 1)) * 16) =
        kx[m];
  // 4 x 4 byte transposes of slots 4 e .. 4 e + 3: o[T][e] = row d = 4 w + (T ^ r), slots 4 e .. 4 e + 3.
  const int r = (w >> 1) & 3;
  const uint32_t sa = r & 2 ? 0x7362u : 0x5140u, sb = sa ^ 0x2222u;  // byte pair (T ^ r) / 2 of 2 words, interleaved
  const uint32_t sc = r & 1 ? 0x7632u : 0x5410u, sd = sc ^ 0x2222u;  // byte (T ^ r) % 2 of those pairs
  uint32_t o[4][4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const uint32_t p0 = __byte_perm(a[4 * e], a[4 * e + 1], sa), p1 = __byte_perm(a[4 * e], a[4 * e + 1], sb);
    const uint32_t p2 = __byte_perm(a[4 * e + 2], a[4 * e + 3], sa), p3 = __byte_perm(a[4 * e + 2], a[4 * e + 3], sb);
    o[0][e] = __byte_perm(p0, p2, sc);
    o[1][e] = __byte_perm(p0, p2, sd);
    o[2][e] = __byte_perm(p1, p3, sc);
    o[3][e] = __byte_perm(p1, p3, sd);
  }
#pragma unroll
  for (int T = 0; T < 4; ++T) {
    const int d = 4 * w + (T ^ r);
    sv[h * (CK * 4) + (d >> 3) * (CK / 2) + kk * 8 + (d & 7)] = make_uint4(o[T][0], o[T][1], o[T][2], o[T][3]);
  }
  __syncthreads();
  // Head m / 2, d group u / (CK / 2): CK / 2 consecutive 16-byte rows from slot chunk c0 / 16 on.
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int u = t + NT * (m & 1);
    *reinterpret_cast<uint4*>(vp + tile0 + (size_t)(m >> 1) * tiles * V_TILE +
                              ((u / (CK / 2)) * (BN / 2) + c0 / 2 + u % (CK / 2)) * 16) = sv[(m >> 1) * (CK * 4) + u];
  }
}

// A descriptor's start-address field holds the byte address / 16, so a descriptor moves with its
// operand by adding offset / 16 (operands stay below 256 KiB of shared memory).
constexpr uint64_t DESC_STAGE = STAGE >> 4;  // descriptor step from one ring stage to the next
constexpr uint32_t SMEM_BASE = 0x400;  // dynamic shared memory offset in the CTA window (sm_90 reserves 1 KiB)

// An opaque copy of a descriptor: ptxas then steps it with one 64-bit add per k-step instead of
// rebuilding it from constants (UMOV + UMOV + UIMAD.WIDE).
__device__ __forceinline__ uint64_t launder64(uint64_t x) {
  asm volatile("" : "+l"(x));
  return x;
}

__device__ __forceinline__ int floor_div(int a, int b) { return a >= 0 ? a / b : -((b - 1 - a) / b); }

// Descriptor of ring stage s (0 <= s < STAGES): one unsigned widening multiply-add (ptxas emits a
// sign-extended 64-bit multiply for d0 + s * DESC_STAGE written inline).
__device__ __forceinline__ uint64_t stage_desc(uint64_t d0, int s) { return d0 + (uint64_t)(uint32_t)s * DESC_STAGE; }

// Whether this is the warp's elected lane (the fully active warp elects one lane): one ELECT in
// place of re-reading SR_TID for lane == 0 every trip.
__device__ __forceinline__ bool elect_one() {
  uint32_t p;
  asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\nselp.u32 %0, 1, 0, e;\n}\n" : "=r"(p));
  return p;
}

// S = Q K^T of one stage's K tile (descriptor dk; two E4M3 k32 steps) into FP16 accumulators,
// one wgmma group: SN registers of f16x2, register 2j = row g, columns 8j + 2c and 8j + 2c + 1;
// register 2j + 1 = row g + 8.
#if ATTN_BN == 256
__device__ __forceinline__ void issue_qk(uint32_t (&S)[SN], uint64_t dq, uint64_t dk) {
  dk = launder64(dk);
  wgmma_qk(S, dq, dk, 0);
  wgmma_qk(S, dq + (256 >> 4), dk + (256 >> 4), 1);
  wgmma_commit();
}
#else
__device__ __forceinline__ void issue_qk(uint32_t (&S)[SN], const uint32_t (&qa)[2][4], uint64_t dk) {
  dk = launder64(dk);
  wgmma_qk(S, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);
  wgmma_qk(S, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + (256 >> 4), 1);
  wgmma_commit();
}
#endif

// O += P [V | 1] over one stage's V^T tile (descriptor dv; PK E4M3 k32 steps), one wgmma group.
__device__ __forceinline__ void issue_pv(float (&o)[36], const uint32_t (&pa)[PK][4], uint64_t dv) {
  dv = launder64(dv);
#pragma unroll
  for (int t = 0; t < PK; ++t) wgmma_pv(o, pa[t][0], pa[t][1], pa[t][2], pa[t][3], dv + t * (256 >> 4), 1);
  wgmma_commit();
}

// f16x2 arithmetic, round to nearest.
__device__ __forceinline__ uint32_t h2_fma(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// IEEE maxNum per half: a NaN input yields the other input.
__device__ __forceinline__ uint32_t h2_max(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t h2_ex2(uint32_t x) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(d) : "r"(x));
  return d;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// (x, x) in f16x2, rounded to nearest.
__device__ __forceinline__ uint32_t h2_dup(float x) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(x));
  return d;
}

__device__ __forceinline__ float f16_round(float x) {
  float y;
  asm("{\n.reg .f16 h;\ncvt.rn.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float f16_round_up(float x) {
  float y;
  asm("{\n.reg .f16 h;\ncvt.rp.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float h2_lo(uint32_t x) {
  float y;
  asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(y) : "r"(x));
  return y;
}

__device__ __forceinline__ float h2_hi(uint32_t x) {
  float y;
  asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "r"(x));
  return y;
}

// Two f16x2 -> four E4M3 bytes (round to nearest even, saturating): lo's halves in bytes 0-1.
__device__ __forceinline__ uint32_t e4m3x4_h2(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n.reg .b16 a, b;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
      "mov.b32 %0, {a, b};\n}\n"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}

template <int N>
__device__ __forceinline__ void fence_u(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

constexpr uint32_t H2_1024 = 0x64006400u;   // 1024
constexpr uint32_t H2_8 = 0x48004800u;      // 8
constexpr uint32_t H2_1P5 = 0x3E003E00u;    // 1.5
constexpr uint32_t H2_1028 = 0x64046404u;   // 1028
constexpr uint32_t H2_NINF = 0xFC00FC00u;   // -inf
constexpr float LAZY_TAU = 0.5f;            // softmax_tile: max growth (base 2) absorbed without a rescale
constexpr float EMU_C = 0.46f;              // emu_p's centring offset target, in codes (folded into off15c)

// P = 2^(S cs - m + 8) as an approximate E4M3 code in the low byte of each half (high byte 0x64),
// on the FMA pipe: a piecewise-linear (Schraudolph) code, not correct rounding. With y = S cs - m +
// 15 = n + f, the exact code of P is 8 n + 8 (2^f - 1) for y >= 1 and 2^(y + 2) below (E4M3
// subnormals, P < 2^-6). emu_p computes yc = f16(S cs + off15c), off15c = 15 - m - EMU_C / 8
// rounded to the nearest f16, and returns max(rne(8 yc), rne(1.5 yc + 4), 0): 2^f ~ 1 + f with the
// line moved down by c = 8 (15 - m - off15c) codes to centre its error, and for the subnormal codes
// the line through codes 1 and 4 (y = -2 and 0). Rounding to nearest keeps c near EMU_C as off15c's
// ulp grows: c is 0.43-0.50 while |15 - m| < 32, and averages 0.49 for |15 - m| in [32, 64) (0.375
// where 15 - m sits in a coarser binade than 8 - m); rounding up (cd57-lin-m58) left c at 0.25 there
// and near 0 from 64. fma(yc, 8, 1024) and fma(yc, 1.5, 1028) land in [1024, 2048), where f16 rounds
// to integers, so each is 1024 + a code; max(., 1024) maps the -inf of a masked score, NaN, +inf
// and codes below 0 to code 0. A row max that just moved the running max sits at y = 15 + r,
// 0 <= r < 1/16 (softmax_tile rounds m down), where 8 y - c rounds to code 120 (P = 256) as on the
// MUFU path; a tile max that grew by up to LAZY_TAU without a rescale sits at y <= 15.5, where the
// line reads code 124 (384) for 2^8.5 = 362 (MUFU path 352). Measured on the CPU (tune/emu-c4.py,
// y uniform in [-4, 15.5], S rounded to f16, row maxima x = S cs drawn per range): mean relative
// error over y >= 1 minus the MUFU path's -0.02% for x in [-10, 8), +0.09% in [8, 31), -0.31% in
// [31, 47), -0.32% in [47, 64) (+0.21% at most, in [23, 31); P-weighted within 0.03 points of
// these); std 3.17% (correct rounding 2.66%); 17-18% of codes differ from correct rounding. Every
// reachable yc (<= 15 + LAZY_TAU) gives a code <= 124; code 125 first at yc 15.57, byte 0x7F (NaN)
// at 15.82.
__device__ __forceinline__ uint32_t emu_p(uint32_t s, uint32_t cs2, uint32_t off15c) {
  const uint32_t yc = h2_fma(s, cs2, off15c);
  return h2_max(h2_max(h2_fma(yc, H2_8, H2_1024), h2_fma(yc, H2_1P5, H2_1028)), H2_1024);
}

// emur_p, for the modules that put every exponential on the FMA pipe (EMU_ALL): emu_p with its clamp
// moved onto yc by the FMA's own relu (fma.rn.relu.f16x2: negative results become 0, so a masked
// -inf score gives code 0) and without the subnormal line: code = rne(8 max(yc, 0)). Codes equal
// emu_p's wherever 8 yc >= 1.5 yc + 4 (yc >= 0.62: P >= 2^-6.4, at most 2^-14.4 below the row
// max); below that emu_p's line gives codes 1-5 and emur_p 0-4. Same running max and offsets as
// emu_p. tune/t976-emu2-rowsim.py (CPU, f16-exact FMAs, this kernel's lazy online softmax over
// 40K-key rows of reference.py's soft cache, outputs RMS-normalized as o_norm_gate does): relL2
// against the exact softmax 1.0011x emu_p's (normal-key rows 1.0001x, 2K-key rows 1.0004x). Two
// FMA-pipe ops per register instead of three plus a 3-input max on the ALU. A NaN score becomes the
// canonical NaN (emu_p: code 0); scores are finite for finite FP8 operands unless the f16 QK
// accumulator overflows, where emu_p's codes are already wrong.
constexpr bool EMU_ALL = EMU_MASK == 0xFFFFFFFFu;
__device__ __forceinline__ uint32_t h2_fma_relu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t emur_p(uint32_t s, uint32_t cs2, uint32_t off15c) {
  return h2_fma(h2_fma_relu(s, cs2, off15c), H2_8, H2_1024);
}

// f16 helpers of the lazy fast path.
__device__ __forceinline__ uint32_t f16_rd_bits(float x) {  // round toward -inf
  uint16_t r;
  asm("cvt.rm.f16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float f16_bits_f32(uint32_t h) {  // the low half as f32
  float y;
  asm("{\n.reg .b16 l, u;\nmov.b32 {l, u}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(y) : "r"(h));
  return y;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// Lazy-max fast path. A row's update test x cs > m + LAZY_TAU (f32, x the f16 row max) is monotone
// in x for cs > 0, so it fails for every x <= t once it fails for one f16 t. lazy_thr gets such a
// t from an approximate quotient (rc ~ 1 / cs, biased down by 2^-20, rounded down to f16), then
// runs the exact test on t itself and stores NaN if it does not fail; rc is NaN unless cs > 0, which
// gives NaN too. The warp skips when max.f16x2(x, thr) == thr for every lane: per half x is then
// NaN (NaN cs > T is false too) or x <= t; a NaN bound never matches (max returns the other input
// unless both are NaN). At m = -inf the bound is -inf: only x = -inf skips, and -inf cs never
// exceeds -inf.
__device__ __forceinline__ uint32_t lazy_thr(float m, float cs, float rc) {
  const float T = m + LAZY_TAU;
  const float q = T * rc;
  const uint32_t t = f16_rd_bits(fmaf(fabsf(q), -0x1p-20f, q));
  return f16_bits_f32(t) * cs > T ? 0x7E00u : t;
}

// Per-thread softmax state: the running maxima m0 / m1 of rows g / g + 8, the offsets the
// exponent emitters add (each in both halves, as merge8 recomputes them from m0 / m1 every tile)
// and the lazy_thr bounds (row g in the low half), all set by the slow path.
struct Soft {
  float m0, m1;
  uint32_t o8g, o8h, o15g, o15h, thr;
};

// Online softmax of one FP16 S tile in place: S -> P (f16x2 values on the MUFU registers, 1024 +
// approximate E4M3 codes (emu_p) on the A registers EMU_MASK selects). Rows g and g + 8 of the
// thread are the queries at positions pq and pq + 1; kb is the key position of S column 2c of the
// tile. When a row's max x moves, m0 / m1 take the largest m <= x for which 8 - m is exact in f16
// (the offsets use m exactly), so the row's largest score lands at 2^(8 + r), 0 <= r < 1/16, and
// rounds to E4M3 256 on both paths. LAZY: the warp skips the max bookkeeping (the slow path) when
// every row max is <= its lazy_thr bound, which implies that no row max moves (merge8 then
// recomputes the same offsets from the same m0 / m1). Returns a warp-uniform mask, nonzero when a
// row's max moved in the warp; o must then be scaled by a0 / a1 before the next PV.
template <bool LAZY>
__device__ __forceinline__ uint32_t softmax_tile(uint32_t (&S)[SN], Soft& st, float& a0, float& a1, bool masked,
                                                 int kb, int pq, int window, float cs, uint32_t cs2, float rc) {
  if (masked) {
    // Key k is visible to query q iff 0 <= q - k < window (full layers: window 0 means 2^31), so a
    // score is masked iff (unsigned)(q - k) >= wl. With d = pq - k0: g0 (pq, k0) is d, g1 (pq, k1)
    // is d - 1, h0 (pq + 1, k0) is d + 1 and h1 (pq + 1, k1) is d again.
    const unsigned wl = window ? static_cast<unsigned>(window) : 0x80000000u;
    const int base = pq - kb;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int d = base - 8 * jj;
      const bool g0 = static_cast<unsigned>(d) >= wl, g1 = static_cast<unsigned>(d - 1) >= wl;
      const bool h0 = static_cast<unsigned>(d + 1) >= wl, h1 = g0;
      S[2 * jj] = prmt(S[2 * jj], H2_NINF, (g0 ? 0x0054u : 0x0010u) | (g1 ? 0x7600u : 0x3200u));
      S[2 * jj + 1] = prmt(S[2 * jj + 1], H2_NINF, (h0 ? 0x0054u : 0x0010u) | (h1 ? 0x7600u : 0x3200u));
    }
  }
  uint32_t xg = h2_max(S[0], S[4]), yg = h2_max(S[2], S[6]);
  uint32_t xh = h2_max(S[1], S[5]), yh = h2_max(S[3], S[7]);
#pragma unroll
  for (int jj = 4; jj < NJ; jj += 2) {
    xg = h2_max(xg, S[2 * jj]);
    yg = h2_max(yg, S[2 * jj + 2]);
    xh = h2_max(xh, S[2 * jj + 1]);
    yh = h2_max(yh, S[2 * jj + 3]);
  }
  xg = h2_max(xg, yg);
  xh = h2_max(xh, yh);
  // (row g, row g + 8) maxima of this thread's columns, then of the quad's.
  uint32_t x = h2_max(prmt(xg, xh, 0x5410u), prmt(xg, xh, 0x7632u));
  x = h2_max(x, __shfl_xor_sync(0xffffffffu, x, 1));
  const uint32_t xs = __shfl_xor_sync(0xffffffffu, x, 2);
  uint32_t up = 0u;
  // The fast-path test folds the quad's last max into one 3-input max (x itself is rebuilt below).
  if (!LAZY || __any_sync(0xffffffffu, h2_max(h2_max(x, xs), st.thr) != st.thr)) {
    x = h2_max(x, xs);
    float m0 = st.m0, m1 = st.m1;
    const float x0 = h2_lo(x) * cs, x1 = h2_hi(x) * cs;
    a0 = 1.f;
    a1 = 1.f;
    // Lazy max (FlashAttention-4): keep the running max until a row's tile max exceeds it by more
    // than LAZY_TAU (base 2). P then stays below 2^(8 + LAZY_TAU + 1/16) = 378, inside E4M3 (448)
    // and the FMA-pipe code range (emu_p: code <= 124 < 0x7F); o and the ones-column row sums share
    // the stale max, so the final normalization is unchanged. Fewer tiles pay the o rescale.
    const bool u0 = x0 > m0 + LAZY_TAU, u1 = x1 > m1 + LAZY_TAU;
    if (u0) {
      const float mn = 8.f - f16_round_up(8.f - x0);
      a0 = ex2(m0 - mn);
      m0 = mn;
    }
    if (u1) {
      const float mn = 8.f - f16_round_up(8.f - x1);
      a1 = ex2(m1 - mn);
      m1 = mn;
    }
    const float b0 = m0 == -INFINITY ? 0.f : 8.f - m0, b1 = m1 == -INFINITY ? 0.f : 8.f - m1;
    // o8 = f16(8 - m) is exact; emu_p's off15c = 15 - m - EMU_C / 8 rounded to the nearest f16.
    st.o8g = h2_dup(b0);
    st.o8h = h2_dup(b1);
    st.o15g = h2_dup(b0 + (7.f - EMU_C / 8.f));
    st.o15h = h2_dup(b1 + (7.f - EMU_C / 8.f));
    st.m0 = m0;
    st.m1 = m1;
    st.thr = prmt(lazy_thr(m0, cs, rc), lazy_thr(m1, cs, rc), 0x5410u);
    up = __ballot_sync(0xffffffffu, u0 || u1);
  }
#pragma unroll
  for (int t = 0; t < PK; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // A register i of k32 step t takes S registers r and r + 2 (row g for even i, g + 8 for odd).
      const int r = 8 * t + (i & 1) + 4 * (i >> 1);
      if (emu_reg(t, i)) {
        const uint32_t off = (i & 1) ? st.o15h : st.o15g;
        S[r] = EMU_ALL ? emur_p(S[r], cs2, off) : emu_p(S[r], cs2, off);
        S[r + 2] = EMU_ALL ? emur_p(S[r + 2], cs2, off) : emu_p(S[r + 2], cs2, off);
      } else {
        const uint32_t off = (i & 1) ? st.o8h : st.o8g;
        S[r] = h2_ex2(h2_fma(S[r], cs2, off));
        S[r + 2] = h2_ex2(h2_fma(S[r + 2], cs2, off));
      }
    }
  return up;
}

__device__ __forceinline__ void rescale(float (&o)[36], float a0, float a1) {
#pragma unroll
  for (int jj = 0; jj < 9; ++jj) {
    o[4 * jj] *= a0;
    o[4 * jj + 1] *= a0;
    o[4 * jj + 2] *= a1;
    o[4 * jj + 3] *= a1;
  }
}

// P (in the S registers) -> the E4M3 A fragments of the PK k32 steps of PV. A register i of step
// t holds the accumulator columns the FP32 layout packed there (slot_key order): S registers r
// and r + 2 with r = 8 t + (i & 1) + 4 (i >> 1).
__device__ __forceinline__ void pack_p(const uint32_t (&S)[SN], uint32_t (&pa)[PK][4]) {
#pragma unroll
  for (int t = 0; t < PK; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 8 * t + (i & 1) + 4 * (i >> 1);
      pa[t][i] = emu_reg(t, i) ? prmt(S[r], S[r + 2], 0x6420u) : e4m3x4_h2(S[r], S[r + 2]);
    }
}

// SGLang's FusedRMSNormGate over one head's 64 attention outputs, which LANES consecutive lanes
// hold N each: rounds them to BF16 in place (the attention output as FA3 stores it) and returns
// rsqrt(mean(x^2) + eps) of the rounded values (no norm weight).
template <int LANES, int N>
__device__ __forceinline__ float norm_rstd(float (&x)[N], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
    ss = fmaf(x[i], x[i], ss);
  }
#pragma unroll
  for (int o = 1; o < LANES; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  return rsqrtf(ss * (1.f / HD) + eps);
}

// The output gate's sigmoid as SGLang's norm_gate kernel computes it.
__device__ __forceinline__ float sigmoid_gate(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// One CTA: NW consumer warpgroups of 64 query rows (8 tokens x the 8 query heads of KV head h,
// row 16 w + g = token 2 w, head g; row + 8 = token 2 w + 1) and one producer warpgroup whose
// first thread streams the repacked K and V^T tiles, latest first, into a STAGES-deep mbarrier
// ring. Per tile: S = Q K^T into FP16 accumulators (E4M3 wgmma m64nBNk32, Q from registers),
// online softmax in base 2 on f16x2 (max with packed halves; P = 2^(S cs - m + 8) through
// MUFU.EX2.F16 and then rounded to E4M3 in registers (as FA3 does) on the A registers outside
// EMU_MASK, and as approximate E4M3 codes (emu_p's piecewise-linear code) on the FMA pipe on those
// inside it), O += P [V | 1] (E4M3 wgmma m64n72k32 into FP32: columns 64..71 accumulate the row
// sums of the same rounded P). Two S buffers: trip n issues PV(n - 1) and QK(n + 1), then runs the
// softmax of tile n while both execute.
// splits > 1: blockIdx.x % splits takes one contiguous range of the key tiles and stores the
// unnormalized O, running max and row sum for attn_combine_kernel.
__global__ void __launch_bounds__(128 * (NW + 1), 1) fp8_attn_kernel(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ kp, const uint8_t* __restrict__ vp,
    const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml, int batch, int L,
    int hkv, int tiles, int window, float scale_log2, int splits, int mblocks) {
  constexpr int TOK = 8 * NW;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  const int split = blockIdx.x % splits;
  const int hb = blockIdx.x / splits;
  const int h = hb % hkv;
  const int mb = mblocks - 1 - hb / hkv;  // longest query blocks first, KV heads interleaved
  const int b = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int seq = cache_seqlens[b] - L;
  const int t0 = mb * TOK;
  const int t_last = min(t0 + TOK, L) - 1;
  const int jhi = (seq + t_last) / BN;
  const int jlo = window ? max(0, seq + t0 - window + 1) / BN : 0;
  const int per = (jhi - jlo + splits) / splits;
  const int top = jhi - split * per;  // this split's tiles: top, top - 1, ..., top - ntiles + 1
  const int ntiles = max(0, min(per, top - jlo + 1));

  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 4 * NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = threadIdx.x; i < STAGES * (ONES / 16); i += blockDim.x) {
    const int s = i / (ONES / 16), o = i % (ONES / 16);
    *reinterpret_cast<uint4*>(smem + s * STAGE + K_TILE + V_TILE + 16 * o) =
        make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // Descriptors below assume dynamic shared memory starts at SMEM_BASE in the CTA's window.
  if ((smem_u32(smem) & 0x3FFFF) != SMEM_BASE) __trap();
  __syncthreads();

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NW == 2 ? 40 : 24));
    if (warp == 0 && lane == 0) {
      const size_t base = (size_t)(b * hkv + h) * tiles;
      for (int n = 0; n < ntiles; ++n) {
        const int s = n % STAGES;
        if (n >= STAGES) mbar_wait(&empty[s], ((n / STAGES) - 1) & 1);
        const size_t tile = base + top - n;
        mbar_expect_tx(&full[s], K_TILE + V_TILE);
        bulk_load(smem_u32(smem + s * STAGE), kp + tile * K_TILE, K_TILE, &full[s]);
        bulk_load(smem_u32(smem + s * STAGE + K_TILE), vp + tile * V_TILE, V_TILE, &full[s]);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NW == 2 ? 232 : NW == 3 ? 160 : 120));
  const int cw = (warp >> 2) - 1, wq = warp & 3, g = lane >> 2, c = lane & 3;
  const int tw = t0 + 8 * cw;  // first token of this warpgroup
  const int ta = tw + 2 * wq;  // token of this thread's row g; row g + 8 is token ta + 1
  const int nq = hkv * GQA;
  const int qh = h * GQA + g;
#if ATTN_BN == 256
  // This warpgroup's 64 query rows (row 16 wq + 8 hh + g = token tw + 2 wq + hh, head g) staged
  // in shared memory in the K tiles' K-major core-matrix layout, [8-row group][4 16-byte k
  // chunks][8 rows][16 B]: QK^T reads Q through a descriptor instead of 8 A registers.
  uint8_t* qs = smem + QOFF + cw * Q_TILE;
  for (int i = threadIdx.x & 127; i < 64 * 4; i += 128) {
    const int row = i >> 2, ch = i & 3;
    const int token = min(tw + 2 * (row >> 4) + ((row >> 3) & 1), L - 1);
    const uint4 v = *reinterpret_cast<const uint4*>(q + ((size_t)(b * L + token) * nq + h * GQA + (row & 7)) * HD + ch * 16);
    *reinterpret_cast<uint4*>(qs + (row >> 3) * 512 + ch * 128 + (row & 7) * 16) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");  // this warpgroup only
  // cw is warp-uniform; through REDUX ptxas sees that and keeps dq in uniform registers instead of
  // rebuilding it from SR_TID every trip.
  const uint64_t dq = kmajor_desc(SMEM_BASE + QOFF + __reduce_max_sync(0xffffffffu, cw) * Q_TILE, 512);
#else
  uint32_t qa[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint8_t* qr = q + ((size_t)(b * L + min(ta + r, L - 1)) * nq + qh) * HD + 4 * c;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      qa[s][r] = *reinterpret_cast<const uint32_t*>(qr + 32 * s);
      qa[s][r + 2] = *reinterpret_cast<const uint32_t*>(qr + 32 * s + 16);
    }
  }
#endif
  const float cs = f16_round(scale_log2 * *k_scale);  // the scores' scale to base 2, as f16 holds it
  const uint32_t cs2 = h2_dup(cs);
  const float rc = cs > 0.f ? rcp_approx(cs) : __int_as_float(0x7FC00000);  // lazy_thr's ~1 / cs (NaN: never skip)
  const int pq = seq + ta;  // query position of row g (row g + 8: pq + 1)
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  Soft st;  // the first tile's slow path sets the rest
  st.m0 = -INFINITY;
  st.m1 = -INFINITY;
  // Tiles that hold a key some row of this warpgroup must not see (causal edge, window start):
  // tile j with j BN + BN - 1 > seq + tw, or (window) j BN <= seq + tw + 7 - window.
  // The unmasked tiles are jw < j <= jc; trip n holds tile top - n, so trip n is masked iff
  // n < top - jc (full layers, window 0: the window edge never applies). The trip tests
  // n < nmask (one uniform compare, no SUB) and kb rides loop-carried (kb -= BN per trip
  // instead of (top - n) * BN + 2 * c): 3 fewer ops per trip. Identical flags, bit-exact.
#if ATTN_BN == 256
  const int jc = floor_div(seq + tw + 1, BN) - 1;
  const int nmask = top - jc;
#else
  const int jc = floor_div(seq + tw + 1, BN) - 1;
  const int jw = window ? max(floor_div(seq + tw + 7 - window, BN), -1) : -1;
  const int n_lo = __reduce_max_sync(0xffffffffu, top - jc);
  const unsigned n_span = __reduce_max_sync(0xffffffffu, jc > jw ? (unsigned)(jc - jw) : 0u);
  auto masked = [&](int n) { return (unsigned)(n - n_lo) >= n_span; };
#endif
  if (ntiles > 0) {
    uint32_t pa[PK][4];
    float a0, a1;
#if ATTN_BN == 256
    // The ring's shared-memory address is the compile-time SMEM_BASE (checked in the prologue), so
    // the K/V descriptors are constants plus the uniform stage offset.
    const uint64_t dk0 = kmajor_desc(SMEM_BASE, 512), dv0 = kmajor_desc(SMEM_BASE + K_TILE, 8 * BN);
#else
    const uint32_t sbase = smem_u32(smem);
    const uint64_t dk0 = kmajor_desc(sbase, 512), dv0 = kmajor_desc(sbase + K_TILE, 8 * BN);
#endif
#if ATTN_BN == 256
    uint32_t S[SN];
    // One S buffer (256 FP16 key columns take 64 registers; two would not fit): trip n issues
    // QK(n) and PV(n - 1) together behind one fence, waits for QK(n), runs the softmax of tile n
    // while PV(n - 1) executes, then retires PV(n - 1) before o is rescaled and P(n) is packed.
    // Tile n sits in ring stage s with full-barrier phase ph.
    mbar_wait(&full[0], 0);
    wgmma_fence();
    issue_qk(S, dq, dk0);
    wgmma_wait0();
    fence_u(S);
    softmax_tile<false>(S, st, a0, a1, nmask > 0, top * BN + 2 * c, pq, window, cs, cs2, rc);
    pack_p(S, pa);
    int s = 0;
    uint32_t ph = 0;
    int kb = top * BN + 2 * c;  // key position of trip n's S column 2c; rides loop-carried
    for (int n = 1; n < ntiles; ++n) {
      const int sp = s;  // stage of tile n - 1, whose V feeds PV(n - 1)
      s = s + 1 == STAGES ? 0 : s + 1;
      ph ^= s == 0;
      kb -= BN;  // trip n's key base, loop-carried (exact: kb_0 - n * BN)
      mbar_wait(&full[s], ph);
      const uint64_t dk = stage_desc(dk0, s), dv = stage_desc(dv0, sp);
      wgmma_fence();
      issue_qk(S, dq, dk);
      issue_pv(o, pa, dv);
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fence_u(S);
      const uint32_t up = softmax_tile<true>(S, st, a0, a1, n < nmask, kb, pq, window, cs, cs2, rc);
      // ptxas hoists a wait_group to the top of its basic block; waiting inside a branch on the
      // warp's rescale decision keeps it after the softmax (distinct asm text keeps the waits
      // apart). Rows whose max did not move have a0 = a1 = 1, so rescaling the whole warp is exact.
      if (up) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence_f(o);
        rescale(o, a0, a1);
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0; // no rescale\n" ::: "memory");
        fence_f(o);
      }
      hold(pa);
      if (elect_one()) mbar_arrive(&empty[sp]);
      pack_p(S, pa);
    }
    wgmma_fence();
    issue_pv(o, pa, stage_desc(dv0, s));
#else
    uint32_t S0[SN], S1[SN];
    // Tile n sits in ring stage n % STAGES; its full barrier completes phase (n / STAGES) & 1.
    // Trip n issues QK(n + 1) into the free S buffer and then PV(n - 1), one fence ahead of both
    // (barrier wait and descriptor arithmetic before it), runs the softmax of tile n while they
    // execute, and retires both with wait_group 0 before o is rescaled: ptxas serializes wgmma
    // (C7513 / C7515) when other instructions define their inputs or accumulators inside an open
    // pipeline stage. QK(n + 1) is first in the queue, so waiting for PV(n - 1) costs it nothing.
    mbar_wait(&full[0], 0);
    wgmma_fence();
    issue_qk(S0, qa, dk0);
    wgmma_wait0();
    fence_u(S0);
    // Ring bookkeeping carried from trip to trip (no division by STAGES in the loop): the stages of
    // tiles n - 1 and n + 1 and the full-barrier phase of tile n + 1.
    int st_p = STAGES - 1, st_n = 1 % STAGES;
    uint32_t ph_n = 0;
    // Sc holds the scores of tile n; Sn is free. MORE: tile n + 1 exists. PV: tile n - 1 exists.
    auto trip = [&](uint32_t (&Sc)[SN], uint32_t (&Sn)[SN], int n, auto pv_tag, auto more_tag) {
      constexpr bool PV = decltype(pv_tag)::value, MORE = decltype(more_tag)::value;
      const int sp = st_p;  // stage of tile n - 1, whose V feeds PV(n - 1)
      if constexpr (MORE) mbar_wait(&full[st_n], ph_n);
      const uint64_t dk = stage_desc(dk0, st_n);
      if constexpr (MORE || PV) {
        wgmma_fence();
        if constexpr (MORE) issue_qk(Sn, qa, dk);
        if constexpr (PV) issue_pv(o, pa, stage_desc(dv0, sp));
      }
      const uint32_t up = softmax_tile<PV>(Sc, st, a0, a1, masked(n), (top - n) * BN + 2 * c, pq, window, cs, cs2, rc);
      // ptxas hoists a wait_group to the top of its basic block; waiting inside a branch on the
      // warp's rescale decision keeps it after the softmax (distinct asm text keeps the waits
      // apart). Rows whose max did not move have a0 = a1 = 1, so rescaling the whole warp is exact.
      if (up) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence_f(o);
        rescale(o, a0, a1);
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0; // no rescale\n" ::: "memory");
        fence_f(o);
      }
      if constexpr (MORE) fence_u(Sn);
      if constexpr (PV) hold(pa);
      if constexpr (PV) {
        if (elect_one()) mbar_arrive(&empty[sp]);
      }
      pack_p(Sc, pa);
      st_p = st_p + 1 == STAGES ? 0 : st_p + 1;
      if (++st_n == STAGES) {
        st_n = 0;
        ph_n ^= 1u;
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (ntiles > 1) trip(S0, S1, 0, F{}, T{});
    else trip(S0, S1, 0, F{}, F{});
    // Trips alternate the S buffers; the last trip (no tile n + 1) is its own instance.
    for (int n = 1; n < ntiles; n += 2) {
      if (n + 1 == ntiles) {
        trip(S1, S0, n, T{}, F{});
        break;
      }
      trip(S1, S0, n, T{}, T{});
      if (n + 2 == ntiles) {
        trip(S0, S1, n + 1, T{}, F{});
        break;
      }
      trip(S0, S1, n + 1, T{}, T{});
    }
    wgmma_fence();
    issue_pv(o, pa, stage_desc(dv0, st_p));  // st_p: the stage of tile ntiles - 1 by now
#endif
    wgmma_wait0();
    fence_f(o);
    hold(pa);
  }
  const float vs = *v_scale;
  const int rows = batch * L * nq;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int t = ta + r;
    if (t >= L) continue;
    const size_t row = (size_t)(b * L + t) * nq + qh;
    const float l = o[32 + 2 * r];
    if (splits == 1) {
      const float inv = vs / l;
      __nv_bfloat16* dst = out + row * HD + 2 * c;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * jj) =
            __floats2bfloat162_rn(o[4 * jj + 2 * r] * inv, o[4 * jj + 2 * r + 1] * inv);
    } else {
      const size_t pr = (size_t)split * rows + row;
      float* dst = part_o + pr * HD + 2 * c;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(dst + 8 * jj) = make_float2(o[4 * jj + 2 * r], o[4 * jj + 2 * r + 1]);
      if (c == 0) {
        part_ml[2 * pr] = r ? st.m1 : st.m0;
        part_ml[2 * pr + 1] = l;
      }
    }
  }
}

// Merges the key-range splits of each query row (log-sum-exp in base 2), applies the output norm
// and gate (norm_gate) and stores BF16. Eight lanes a row, eight dims a lane.
__global__ void __launch_bounds__(256) attn_combine_kernel(const float* __restrict__ part_o,
                                                           const float* __restrict__ part_ml,
                                                           const float* __restrict__ v_scale,
                                                           const __nv_bfloat16* __restrict__ gate, int gate_stride,
                                                           float o_eps, __nv_bfloat16* __restrict__ out, int rows,
                                                           int nq, int splits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i >> 3, ch = i & 7;
  if (row >= rows) return;  // rows is a multiple of 16: whole warps leave
  // One lane per row (ch==0) computes the LSE weights; a row's 8 lanes are contiguous in one
  // warp and width-8 shuffles broadcast w/inv (bit-exact: same inputs, order and ops).
  float mx = -INFINITY;
  if (ch == 0) {
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[2 * ((size_t)s * rows + row)]);
  }
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float l = 0.f;
  for (int s = 0; s < splits; ++s) {
    const size_t pr = (size_t)s * rows + row;
    float w;
    if (ch == 0) {
      const float m = part_ml[2 * pr];
      w = (m == -INFINITY) ? 0.f : exp2f(m - mx);
      l += w * part_ml[2 * pr + 1];
    }
    w = __shfl_sync(0xffffffffu, w, 0, 8);
    if (w == 0.f) continue;
    const float4 x = *reinterpret_cast<const float4*>(part_o + pr * HD + 8 * ch);
    const float4 y = *reinterpret_cast<const float4*>(part_o + pr * HD + 8 * ch + 4);
    acc[0] += w * x.x; acc[1] += w * x.y; acc[2] += w * x.z; acc[3] += w * x.w;
    acc[4] += w * y.x; acc[5] += w * y.y; acc[6] += w * y.z; acc[7] += w * y.w;
  }
  l = __shfl_sync(0xffffffffu, l, 0, 8);
  const float inv = *v_scale / l;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] *= inv;
  const float rstd = norm_rstd<8, 8>(acc, o_eps);
  const uint4 graw = *reinterpret_cast<const uint4*>(gate + (size_t)(row / nq) * gate_stride + (row % nq) * HD + 8 * ch);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint32_t pk[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gv = __bfloat1622float2(g2[e]);
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * e] * rstd * sigmoid_gate(gv.x),
                                                   acc[2 * e + 1] * rstd * sigmoid_gate(gv.y));
    pk[e] = *reinterpret_cast<const uint32_t*>(&v);
  }
  *reinterpret_cast<uint4*>(out + (size_t)row * HD + 8 * ch) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

}  // namespace

void fp8_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                   torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor gate,
                   torch::Tensor kp, torch::Tensor vp, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                   int64_t q_len, int64_t page_size, int64_t window, double scale_log2, double o_eps,
                   int64_t splits) {
  const int batch = (int)cache_seqlens.size(0), hkv = (int)k_cache.size(2), L = (int)q_len;
  const int tiles = (int)kp.size(2);
  TORCH_CHECK(k_cache.size(3) == HD && hkv == KV_HEADS && q.size(1) == hkv * GQA && kp.size(3) == K_TILE &&
                  vp.size(3) == V_TILE,
              "unexpected attention shapes");
  TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.size(0) == q.size(0) && gate.size(1) == q.size(1) * HD &&
                  gate.stride(1) == 1 && gate.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0,
              "the output gate must be [T, Hq * 64] BF16 with 16-byte aligned rows");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // A window's keys for the whole block span at most L + window - 1 positions.
  const int repack_tiles = window ? std::min(tiles, (L + (int)window + BN - 2) / BN + 1) : tiles;
  // Keys per repack CTA (shape-only): the largest of 128, 64, 32, 16 that gives 2 CTAs per SM.
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int ck = 128;
  while (ck > 16 && repack_tiles * (BN / ck) * batch < 2 * sms) ck /= 2;
  const auto repack = [&](auto sliding) {
    constexpr bool W = decltype(sliding)::value;
    const auto kernel = ck == 128 ? kv_repack_kernel<128, W>
                        : ck == 64 ? kv_repack_kernel<64, W>
                        : ck == 32 ? kv_repack_kernel<32, W>
                                   : kv_repack_kernel<16, W>;
    kernel<<<dim3(repack_tiles * (BN / ck), batch), 2 * ck, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()), reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
        page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), (int)page_size, (int)page_table.size(1), tiles,
        L, (int)window, kp.data_ptr<uint8_t>(), vp.data_ptr<uint8_t>());
  };
  if (window) repack(std::true_type{});
  else repack(std::false_type{});
  constexpr int smem = QOFF + NW * Q_TILE;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(fp8_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) ==
                cudaSuccess, "attention shared-memory opt-in failed");
    configured = true;
  }
  const int mblocks = (L + 8 * NW - 1) / (8 * NW);
  fp8_attn_kernel<<<dim3(mblocks * (int)splits * hkv, 1, batch), 128 * (NW + 1), smem, stream>>>(
      reinterpret_cast<const uint8_t*>(q.data_ptr()), kp.data_ptr<uint8_t>(),
      vp.data_ptr<uint8_t>(), cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part_o.data_ptr<float>(),
      part_ml.data_ptr<float>(), batch, L, hkv, tiles, (int)window, (float)scale_log2, (int)splits, mblocks);
  // splits > 1: the merge also applies the output norm and gate (splits == 1 leaves them to the caller).
  if (splits > 1) {
    const int rows = batch * L * hkv * GQA;
    attn_combine_kernel<<<(rows * 8 + 255) / 256, 256, 0, stream>>>(
        part_o.data_ptr<float>(), part_ml.data_ptr<float>(), v_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)o_eps,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, hkv * GQA, (int)splits);
  }
}
"""


def _attn_source(keys, mask):
    qk = _wgmma_ss16_src("wgmma_qk", keys) if keys == 256 else _wgmma_qk16_src("wgmma_qk", keys)
    return (f"#define ATTN_BN {keys}\n#define ATTN_NW {ATTN_WARPGROUPS}\n#define ATTN_EMU_MASK {mask:#x}u\n"
            + _ATTN_HEAD + qk + _wgmma_rs_src("wgmma_pv", 72, "e4m3")
            + (_ATTN_BODY_FULL if keys == 256 else _ATTN_BODY))


def _build_attn(keys, mask):
    return load_inline(
        name=f"okc_t976ers_attn_t880r2{keys}_emu{mask:08x}",
        cpp_sources=_ATTN_CPP,
        cuda_sources=_attn_source(keys, mask),
        functions=["fp8_attention"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


# t1053-q4long: full layers with more than ATTN_LONG_FULL_ABOVE query tokens (the T16384 layers c4,
# c6, c7) run their own module (_build_long_full): t1011-q4's four-consumer-warpgroup producer-free
# CTA with the ones columns kept (see the docstring). Every other shape runs _build_attn's modules.
ATTN_LONG_FULL_ABOVE = 4096     # query tokens; above ATTN_EMU_LONG_MIN_TOKENS, so the module's mask is ATTN_EMU_MASK_LONG
ATTN_WARPGROUPS_LONG_FULL = 4   # consumer warpgroups per CTA of that module (no producer warpgroup)


def _long_full(length, window):
    """Whether an attention shape runs _build_long_full's module (shape-only)."""
    return not window and length > ATTN_LONG_FULL_ABOVE


def _wgmma_ss16_init_src(name, n):
    """_wgmma_ss16_src's instruction with scale_d 0 and write-only accumulators: the first k32 step,
    whose output does not depend on the registers' previous values."""
    nd = n // 4
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"=r"(d[{i}])' for i in range(nd))
    return (
        f"__device__ __forceinline__ void {name}(uint32_t (&d)[{nd}], uint64_t da, uint64_t db) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 0, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.m64n{n}k32.f16.e4m3.e4m3 {{{regs}}}, '
        f'%{nd}, %{nd + 1}, p, 1, 1;\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "l"(da), "l"(db));\n'
        "}\n")


# Replaces _ATTN_BODY_FULL's fp8_attn_kernel in the long full-layer module (_long_full_source). The
# helpers above it in that body (repack, softmax_tile, rescale, pack_p, issue_pv, norm_rstd) and
# attn_combine_kernel and fp8_attention below it stay that body's text.
_ATTN_LONG_FULL_KERNEL = r"""// QK^T of one stage's K tile as issue_qk (the same two k32 steps and products), with the first
// step's accumulators write-only (wgmma_qk0: scale_d 0, "=r" outputs): S's previous values are dead
// there, so ptxas may place S over registers that held other dead values (P's A fragments, whose PV
// retired before this issue).
__device__ __forceinline__ void issue_qk_overwrite(uint32_t (&S)[SN], uint64_t dq, uint64_t dk) {
  dk = launder64(dk);
  wgmma_qk0(S, dq, dk);
  wgmma_qk(S, dq + (256 >> 4), dk + (256 >> 4), 1);
  wgmma_commit();
}

// One shared-memory counter per ring stage counts the warps that released the stage (one elected
// lane per warp, after its PV over the stage retired); the arrival that completes a round (4 NW of
// them) refills the stage. acq_rel: every release's completed reads happen before the completing
// warp's refill.
__device__ __forceinline__ uint32_t atom_add_acqrel(uint32_t* p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(smem_u32(p)), "r"(v)
               : "memory");
  return old;
}

// One CTA (t1011-q4): NW = 4 consumer warpgroups of 64 query rows (8 tokens x the 8 query heads of
// KV head h, row 16 w + g = token 2 w, head g; row + 8 = token 2 w + 1) and no producer warpgroup:
// 512 threads at 128 registers, no setmaxnreg. Thread 0 loads the first STAGES repacked K and V^T
// tiles, latest first, into the STAGES-deep mbarrier ring; afterwards the warp whose release
// completes a stage's round (atom_add_acqrel) loads the stage's next tile. Per tile the arithmetic is
// _ATTN_BODY_FULL's kernel's: S = Q K^T into FP16 accumulators (E4M3 wgmma m64n256k32, Q from shared
// memory), softmax_tile's online softmax, O += P [V | 1] (E4M3 wgmma m64n72k32 into FP32: columns
// 64..71 accumulate the row sums of the same rounded P), the same rescale order and epilogue. One S
// buffer: trip n issues PV(n - 1) and retires it, releases its stage, issues QK(n) and retires it,
// runs the softmax of tile n (o is idle, so the rescale needs no wait) and packs P(n). P's A
// fragments (pa) and S are never live at the same time, so ptxas can overlap their registers (S 64 +
// o 36 + state; t1011-q4 534d5983's offline build of this loop on emurs: 126 registers, 0 spill).
// Packing P into S in source instead makes ptxas serialize every wgmma (C7511, t1011 offline build).
// splits > 1: blockIdx.x % splits takes one contiguous range of the key tiles and stores the
// unnormalized O, running max and row sum for attn_combine_kernel.
__global__ void __launch_bounds__(128 * NW, 1) fp8_attn_kernel(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ kp, const uint8_t* __restrict__ vp,
    const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml, int batch, int L,
    int hkv, int tiles, int window, float scale_log2, int splits, int mblocks) {
  static_assert(BN == 256 && NW == 4, "the long full-layer CTA takes 256-key tiles and four consumer warpgroups");
  constexpr int TOK = 8 * NW;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  // Per-stage release counters, in the space _ATTN_BODY_FULL's kernel gives its empty barriers.
  uint32_t* released = reinterpret_cast<uint32_t*>(full + STAGES);
  const int split = blockIdx.x % splits;
  const int hb = blockIdx.x / splits;
  const int h = hb % hkv;
  const int mb = mblocks - 1 - hb / hkv;  // longest query blocks first, KV heads interleaved
  const int b = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int seq = cache_seqlens[b] - L;
  const int t0 = mb * TOK;
  const int t_last = min(t0 + TOK, L) - 1;
  const int jhi = (seq + t_last) / BN;
  const int jlo = window ? max(0, seq + t0 - window + 1) / BN : 0;
  const int per = (jhi - jlo + splits) / splits;
  const int top = jhi - split * per;  // this split's tiles: top, top - 1, ..., top - ntiles + 1
  const int ntiles = max(0, min(per, top - jlo + 1));

  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      released[s] = 0u;
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const size_t base = (size_t)(b * hkv + h) * tiles;
    for (int n = 0; n < min(ntiles, STAGES); ++n) {
      mbar_expect_tx(&full[n], K_TILE + V_TILE);
      bulk_load(smem_u32(smem + n * STAGE), kp + (base + top - n) * K_TILE, K_TILE, &full[n]);
      bulk_load(smem_u32(smem + n * STAGE + K_TILE), vp + (base + top - n) * V_TILE, V_TILE, &full[n]);
    }
  }
  for (int i = threadIdx.x; i < STAGES * (ONES / 16); i += blockDim.x) {
    const int s = i / (ONES / 16), o = i % (ONES / 16);
    *reinterpret_cast<uint4*>(smem + s * STAGE + K_TILE + V_TILE + 16 * o) =
        make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // Descriptors below assume dynamic shared memory starts at SMEM_BASE in the CTA's window.
  if ((smem_u32(smem) & 0x3FFFF) != SMEM_BASE) __trap();
  __syncthreads();

  const int cw = warp >> 2, wq = warp & 3, g = lane >> 2, c = lane & 3;
  const int tw = t0 + 8 * cw;  // first token of this warpgroup
  const int ta = tw + 2 * wq;  // token of this thread's row g; row g + 8 is token ta + 1
  const int nq = hkv * GQA;
  const int qh = h * GQA + g;
  // This warpgroup's 64 query rows (row 16 wq + 8 hh + g = token tw + 2 wq + hh, head g) staged
  // in shared memory in the K tiles' K-major core-matrix layout, [8-row group][4 16-byte k
  // chunks][8 rows][16 B]: QK^T reads Q through a descriptor instead of 8 A registers.
  uint8_t* qs = smem + QOFF + cw * Q_TILE;
  for (int i = threadIdx.x & 127; i < 64 * 4; i += 128) {
    const int row = i >> 2, ch = i & 3;
    const int token = min(tw + 2 * (row >> 4) + ((row >> 3) & 1), L - 1);
    const uint4 v = *reinterpret_cast<const uint4*>(q + ((size_t)(b * L + token) * nq + h * GQA + (row & 7)) * HD + ch * 16);
    *reinterpret_cast<uint4*>(qs + (row >> 3) * 512 + ch * 128 + (row & 7) * 16) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");  // this warpgroup only
  // cw is warp-uniform; through REDUX ptxas sees that and keeps dq in uniform registers instead of
  // rebuilding it from SR_TID every trip.
  const uint64_t dq = kmajor_desc(SMEM_BASE + QOFF + __reduce_max_sync(0xffffffffu, cw) * Q_TILE, 512);
  const float cs = f16_round(scale_log2 * *k_scale);  // the scores' scale to base 2, as f16 holds it
  const uint32_t cs2 = h2_dup(cs);
  const float rc = cs > 0.f ? rcp_approx(cs) : __int_as_float(0x7FC00000);  // lazy_thr's ~1 / cs (NaN: never skip)
  const int pq = seq + ta;  // query position of row g (row g + 8: pq + 1)
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  Soft st;  // the first tile's slow path sets the rest
  st.m0 = -INFINITY;
  st.m1 = -INFINITY;
  // Tiles that hold a key some row of this warpgroup must not see (causal edge): tile j with
  // j BN + BN - 1 > seq + tw. The unmasked tiles are j <= jc; trip n holds tile top - n, so trip n
  // is masked iff n < nmask = top - jc (full layers, window 0: the window edge never applies). kb
  // rides loop-carried (kb -= BN per trip), as in _ATTN_BODY_FULL's kernel.
  const int jc = floor_div(seq + tw + 1, BN) - 1;
  const int nmask = top - jc;
  if (ntiles > 0) {
    uint32_t pa[PK][4];
    float a0, a1;
    // The ring's shared-memory address is the compile-time SMEM_BASE (checked in the prologue), so
    // the K/V descriptors are constants plus the uniform stage offset.
    const uint64_t dk0 = kmajor_desc(SMEM_BASE, 512), dv0 = kmajor_desc(SMEM_BASE + K_TILE, 8 * BN);
    const size_t base = (size_t)(b * hkv + h) * tiles;
    uint32_t S[SN];
    // Tile n sits in ring stage s with full-barrier phase ph.
    mbar_wait(&full[0], 0);
    wgmma_fence();
    issue_qk_overwrite(S, dq, dk0);
    wgmma_wait0();
    fence_u(S);
    softmax_tile<false>(S, st, a0, a1, nmask > 0, top * BN + 2 * c, pq, window, cs, cs2, rc);
    int kb = top * BN + 2 * c;  // key position of trip n's S column 2c; rides loop-carried
    pack_p(S, pa);
    int s = 0;
    uint32_t ph = 0;
    for (int n = 1; n < ntiles; ++n) {
      kb -= BN;  // trip n's key base, loop-carried (exact: kb_0 - n * BN)
      const int sp = s;  // stage of tile n - 1, whose V feeds PV(n - 1)
      s = s + 1 == STAGES ? 0 : s + 1;
      ph ^= s == 0;
      wgmma_fence();
      issue_pv(o, pa, stage_desc(dv0, sp));
      wgmma_wait0();
      fence_f(o);
      hold(pa);
      if (elect_one()) {
        const uint32_t old = atom_add_acqrel(&released[sp], 1u);
        const int nt = n - 1 + STAGES;  // the tile that goes into stage sp next
        if (old % (4 * NW) == 4 * NW - 1 && nt < ntiles) {
          mbar_expect_tx(&full[sp], K_TILE + V_TILE);
          bulk_load(smem_u32(smem + sp * STAGE), kp + (base + top - nt) * K_TILE, K_TILE, &full[sp]);
          bulk_load(smem_u32(smem + sp * STAGE + K_TILE), vp + (base + top - nt) * V_TILE, V_TILE, &full[sp]);
        }
      }
      mbar_wait(&full[s], ph);
      wgmma_fence();
      issue_qk_overwrite(S, dq, stage_desc(dk0, s));
      wgmma_wait0();
      fence_u(S);
      const uint32_t up = softmax_tile<true>(S, st, a0, a1, n < nmask, kb, pq, window, cs, cs2, rc);
      // Rows whose max did not move have a0 = a1 = 1, so rescaling the whole warp is exact.
      if (up) rescale(o, a0, a1);
      pack_p(S, pa);
    }
    wgmma_fence();
    issue_pv(o, pa, stage_desc(dv0, s));
    wgmma_wait0();
    fence_f(o);
    hold(pa);
  }
  const float vs = *v_scale;
  const int rows = batch * L * nq;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int t = ta + r;
    if (t >= L) continue;
    const size_t row = (size_t)(b * L + t) * nq + qh;
    const float l = o[32 + 2 * r];
    if (splits == 1) {
      const float inv = vs / l;
      __nv_bfloat16* dst = out + row * HD + 2 * c;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * jj) =
            __floats2bfloat162_rn(o[4 * jj + 2 * r] * inv, o[4 * jj + 2 * r + 1] * inv);
    } else {
      const size_t pr = (size_t)split * rows + row;
      float* dst = part_o + pr * HD + 2 * c;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(dst + 8 * jj) = make_float2(o[4 * jj + 2 * r], o[4 * jj + 2 * r + 1]);
      if (c == 0) {
        part_ml[2 * pr] = r ? st.m1 : st.m0;
        part_ml[2 * pr + 1] = l;
      }
    }
  }
}

"""

# Splice points in _ATTN_BODY_FULL: its fp8_attn_kernel runs from _ATTN_KERNEL_BEGIN up to
# _ATTN_KERNEL_END; _ATTN_LAUNCH is the host's launch of it with the CTA's thread count.
_ATTN_KERNEL_BEGIN = "// One CTA: NW consumer warpgroups of 64 query rows"
_ATTN_KERNEL_END = "// Merges the key-range splits of each query row"
_ATTN_LAUNCH = "fp8_attn_kernel<<<dim3(mblocks * (int)splits * hkv, 1, batch), {threads}, smem, stream>>>("


def _long_full_source():
    """_attn_source(ATTN_KEYS, ATTN_EMU_MASK_LONG)'s text with ATTN_NW = ATTN_WARPGROUPS_LONG_FULL,
    wgmma_qk0 beside wgmma_qk, _ATTN_BODY_FULL's fp8_attn_kernel replaced by _ATTN_LONG_FULL_KERNEL,
    and the host launching it at 128 NW threads (no producer warpgroup). Raises if a splice point is
    not exactly once in _ATTN_BODY_FULL."""
    body = _ATTN_BODY_FULL
    legacy_launch = _ATTN_LAUNCH.format(threads="128 * (NW + 1)")
    for marker in (_ATTN_KERNEL_BEGIN, _ATTN_KERNEL_END, legacy_launch):
        if body.count(marker) != 1:
            raise RuntimeError(f"_long_full_source: {marker!r} is not exactly once in _ATTN_BODY_FULL")
    body = body[:body.index(_ATTN_KERNEL_BEGIN)] + _ATTN_LONG_FULL_KERNEL + body[body.index(_ATTN_KERNEL_END):]
    body = body.replace(legacy_launch, _ATTN_LAUNCH.format(threads="128 * NW"))
    return (f"#define ATTN_BN {ATTN_KEYS}\n#define ATTN_NW {ATTN_WARPGROUPS_LONG_FULL}\n"
            f"#define ATTN_EMU_MASK {ATTN_EMU_MASK_LONG:#x}u\n"
            + _ATTN_HEAD + _wgmma_ss16_src("wgmma_qk", ATTN_KEYS) + _wgmma_ss16_init_src("wgmma_qk0", ATTN_KEYS)
            + _wgmma_rs_src("wgmma_pv", 72, "e4m3") + body)


def _build_long_full():
    """The attention module of full layers with more than ATTN_LONG_FULL_ABOVE query tokens; prepare()
    builds it beside _build_attn's modules and _attention picks it by shape (_long_full)."""
    return load_inline(
        name=f"okc_t1053q4long_attn{ATTN_KEYS}_nw{ATTN_WARPGROUPS_LONG_FULL}pfree_ones_emu{ATTN_EMU_MASK_LONG:08x}",
        cpp_sources=_ATTN_CPP,
        cuda_sources=_long_full_source(),
        functions=["fp8_attention"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


def _attn_splits(batch, length, hkv, num_sms, seq_len=0, window=0):
    """Key-range splits (shape-only): when the CTAs do not fill one wave, the count minimizing
    the waves per unit of work, plus 1% per split for the partial outputs and their merge.
    On very long full layers (causal triangle >= 32k keys) also split by 2: query blocks
    differ by up to the whole context in key span, so halving every span cuts the makespan
    tail; the FP32 partial write+read (~56 us at T=16384) is far below the tail saved.
    CTAs hold 8 query tokens per consumer warpgroup of the module the shape runs (_long_full: four)."""
    nw = ATTN_WARPGROUPS_LONG_FULL if _long_full(length, window) else ATTN_WARPGROUPS
    ctas = -(-length // (8 * nw)) * hkv * batch
    if ctas >= num_sms:
        if window or seq_len < 32768:
            return 1
        # A causal block that is a large share of the key span (q_len >= 1/8 of it) makes spans uneven
        # enough to split. On short blocks over a long context every CTA has the same work, so split only
        # where it evens out a ragged last wave (B4 x 753: 256 CTAs fill 1.94 waves, keep 1; B3 x 753: 192
        # CTAs fill 1.45 waves, split by 2).
        if 8 * length >= seq_len:
            return 2
        return min((1, 2), key=lambda s: -(-ctas * s // num_sms) / s + 0.01 * s)
    return min(range(1, 9), key=lambda s: -(-ctas * s // num_sms) / s + 0.01 * s)


def _attention(q8, gate, data, state, splits=None):
    """The attention block up to the o projection: softmax(q k^T * scale) v over every cached key
    of each sequence (the last `window` positions on sliding layers), causal inside the block,
    then the output RMSNorm and sigmoid gate (MuseSpark1xAttention's o_norm_gate): inside the
    split merge when the key range is split, else SGLang's FusedRMSNormGate (in the attention
    kernel's epilogue the gate's exponentials would compete with the softmax for MUFU). q8: FP8
    [T, Hq, 64], gate BF16 [T, Hq * 64] -> BF16 [T, Hq * 64]."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page_table = data["page_table"]
    keys = ATTN_KEYS_SW if cfg["window"] else ATTN_KEYS
    tiles = -(-page_table.shape[1] * cfg["page_size"] // keys)
    kp = torch.empty((batch, hkv, tiles, keys * d), dtype=torch.uint8, device=q8.device)
    vp = torch.empty_like(kp)
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=q8.device)
    if splits is None:
        splits = _attn_splits(batch, length, hkv, state["num_sms"],
                              page_table.shape[1] * cfg["page_size"], cfg["window"])
    rows = batch * length * hq if splits > 1 else 1
    part_o = torch.empty((splits * rows * d,), dtype=torch.float32, device=q8.device)
    part_ml = torch.empty((splits * rows * 2,), dtype=torch.float32, device=q8.device)
    long = length >= ATTN_EMU_LONG_MIN_TOKENS
    module = ("attn_sw_long" if long else "attn_sw") if cfg["window"] else ("attn_long" if long else "attn")
    if _long_full(length, cfg["window"]):
        module = "attn_long_full"  # _build_long_full's four-warpgroup producer-free CTA
    state[module].fp8_attention(
                                q8, data["k_cache"], data["v_cache"], page_table, data["cache_seqlens"],
                                data["k_scale"], data["v_scale"], gate, kp, vp, out, part_o, part_ml, length,
                                cfg["page_size"], cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
                                RMS_EPS, splits)
    return out if splits > 1 or cfg["window"] else state["o_norm_gate"](out, gate)


def _codes(packed):
    """uint8 [R, K/2] -> int64 [R, K] E2M1 codes, element 2i from the low nibble."""
    p = packed.to(torch.int64)
    return torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)


# Per pair of k16 steps: (canonical code index, source bit, bit count, destination bit).
# Canonical order is [j, row-half, k-offset {0,1,8,9}], preserving prefill's lane layout.
_HOT_PACK_PAIR = (
    ((8, 0, 1, 0), (7, 3, 1, 1), (4, 0, 3, 2), (3, 3, 1, 5),
     (0, 0, 2, 6), (6, 0, 3, 8), (4, 3, 1, 11), (2, 0, 3, 12),
     (0, 3, 1, 15), (9, 0, 1, 16), (6, 3, 1, 17), (5, 0, 3, 18),
     (2, 3, 1, 21), (1, 0, 2, 22), (7, 0, 3, 24), (5, 3, 1, 27),
     (3, 0, 3, 28), (1, 3, 1, 31)),
    ((11, 2, 1, 0), (8, 1, 2, 1), (15, 3, 1, 3), (12, 0, 3, 4),
     (11, 3, 1, 7), (0, 2, 1, 8), (8, 3, 1, 9), (14, 0, 3, 10),
     (12, 3, 1, 13), (10, 0, 3, 14), (9, 1, 2, 17), (14, 3, 1, 19),
     (13, 0, 3, 20), (10, 3, 1, 23), (1, 2, 1, 24), (9, 3, 1, 25),
     (15, 0, 3, 26), (13, 3, 1, 29), (11, 0, 2, 30)),
)


def _pack_codes(codes):
    """Lossless HOT bit layout, uint8 [R/128,K/64,4096]; original prefill operand coordinates."""
    r, k = codes.shape
    c = codes.view(r // 128, 8, 2, 8, k // 64, 4, 2, 4, 2)    # [rc, i16, h, g, kt, j, kh, c, kl]
    c = c.permute(0, 4, 1, 3, 7, 5, 2, 6, 8)                   # [rc, kt, i16, g, c, j, h, kh, kl]
    c = c.reshape(r // 128, k // 64, 8, 8, 4, 2, 16)
    words = []
    for terms in _HOT_PACK_PAIR:
        word = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for code, source_bit, count, destination_bit in terms:
            word |= ((c[..., code] >> source_bit) & ((1 << count) - 1)) << destination_bit
        words.append(word)
    word = torch.stack(words, dim=-1)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.reshape(r // 128, k // 64, 1024).view(torch.uint8)


def _pack_scales(sf):
    """E4M3 [R,K/16] -> uint8 [R/128,K/64,512], paired step/row bytes rotated left four bits."""
    r, kb = sf.shape
    b = sf.view(torch.uint8).view(r // 128, 8, 2, 8, kb // 4, 2, 2)
    b = b.permute(0, 4, 1, 3, 5, 2, 6).reshape(r // 128, kb // 4, 512).contiguous()
    v = b.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    v = ((v << 4) | (v >> 28)) & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).view(torch.uint8)


def _pack_bank(packed, sf, perm=None):
    """uint8 [E, R, K/2] and E4M3 [E, R, K/16] -> uint8 [E, R/128, K/64, 4608]: each k step's codes
    then scales, one contiguous chunk per (expert, 128-row chunk, k step)."""
    tiles = []
    for e in range(packed.shape[0]):
        q, s = (packed[e], sf[e]) if perm is None else (packed[e][perm], sf[e][perm])
        tiles.append(torch.cat((_pack_codes(_codes(q)), _pack_scales(s)), dim=2))
    return torch.stack(tiles).contiguous()


def _positive_normal(sf):
    """Whether every E4M3 block scale is a positive normal number (sign 0, exponent field 1-15, not
    NaN): the decode's fast scale path is exact for these. A property of the weights alone."""
    b = sf.view(torch.uint8)
    exp = b & 0x78
    return bool(((b & 0x80) == 0).all() and (exp != 0).all() and ((b & 0x7F) != 0x7F).all())


# out[M, N] = x[M, K] @ W[N, K].T through cuBLASLt with a given algorithm (host code only). Plans
# (descriptors and algorithm, no pointers) are cached by shape and algorithm; pointers come from
# the call's tensors. An algorithm cuBLASLt rejects for a shape falls back to its heuristic pick, and
# all-zero words (LT_HEURISTIC) ask for that pick directly.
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
};
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>>, LtPlan> lt_plans;

// Column-major view: out.T [N, M] = W [N, K] (stored K x N, op T) @ x.T (stored K x M).
LtPlan& lt_plan(const at::Tensor& x, const at::Tensor& w, const std::vector<int64_t>& words, int64_t ws_bytes) {
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  const auto key = std::make_tuple(M, N, K, x.stride(0), w.stride(0), ws_bytes, words);
  auto it = lt_plans.find(key);
  if (it != lt_plans.end()) return it->second;
  LtPlan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, w.stride(0)));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, x.stride(0)));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  TORCH_CHECK(words.size() * sizeof(int64_t) == sizeof(cublasLtMatmulAlgo_t), "algo needs 8 words");
  std::memcpy(&p.algo, words.data(), sizeof(p.algo));
  cublasLtMatmulHeuristicResult_t chk = {};
  bool pinned = false;
  for (const int64_t v : words) pinned |= v != 0;
  const bool given = pinned &&
                     cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) ==
                         CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t)ws_bytes;
  if (!given) {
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

void lt_matmul(at::Tensor x, at::Tensor w, at::Tensor out, std::vector<int64_t> words, at::Tensor ws) {
  LtPlan& p = lt_plan(x, w, words, ws.numel());
  const float alpha = 1.f, beta = 0.f;
  LT_CHECK(cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(),
                          p.c, out.data_ptr(), p.c, &p.algo, ws.data_ptr(), ws.numel(),
                          at::cuda::getCurrentCUDAStream()));
}
"""
LT_WORKSPACE_BYTES = 1 << 20
# cuBLASLt algorithms for the main-stream projections, chosen offline on the H200 by cold-L2
# graph replay of every heuristic candidate (tune/pfd-lt-sweep.py): (layer, up to tokens) -> the
# 8 words of cublasLtMatmulAlgo_t. Shapes without an entry take SGLang's GEMM dispatch.
LT_HEURISTIC = (0,) * 8  # cuBLASLt's heuristic pick for the shape, with no workspace (see _gemm)
LT_ALGOS = {
    # 1025-4096 tokens: no workspace. Algorithms that use one run behind a memset node whose hand-off
    # delays the GEMM's start by 2-6 us (c2 timeline); the no-workspace picks cost less in total.
    ("o", 4096): LT_HEURISTIC,
    ("pooler", 4096): LT_HEURISTIC,
    ("unpooler", 4096): LT_HEURISTIC,
    ("o", 8192): (124554051650, 4294967331, 0, 844424930131969, 558779540176897, 60129542158, 292058693646, 0),
    ("o", None): (124554051650, 4294967331, 0, 844424930131969, 558779540176897, 60129542158, 292058693646, 0),
    ("unpooler", None): (863288426562, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158,
                         292058693646, 0),
    # Pooler above 8192 tokens: 0.991-1.018x of F.linear from 8193 to 16384 tokens (1366.7 vs 1391.9 us at
    # 16384). Pins kept only where they hold across their bucket (tune/t48-ltcheck.py,
    # profiles/t48-ltcheck-11914468.txt): o from 1537 tokens (1.00-1.12x; 0.72x at 1025), unpooler above 8192
    # (0.99-1.05x; 0.96x at 4097). qkv pins and the 1025-8192 pooler pin lost up to 0.55x off the token counts
    # they were tuned at, and no cuBLASLt algo holds across 1025-4096 (tune/t48-ltrobust.py), so those buckets
    # keep SGLang's dispatch.
    ("pooler", None): (103079215170, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646,
                       0),
}
LT_TOKEN_BUCKETS = (1024, 1536, 4096, 8192, None)


# Residual boundaries: one CTA per token row, the row held in registers across both RMS
# reductions, rounding through BF16 where SGLang's fused boundary kernel does.
#   attn_boundary  ra = rsqrt(mean(a^2) + 1e-8); s1 = alpha1 * s0 + beta1 * bf16(a * ra);
#                  h = bf16(s1 * rsqrt(mean(s1^2) + 1e-5) * w_pre_ffn). Stores h and ra, not s1. The per-row
#                  kernel also zeroes the row of the router kernel's FP32 logits (zero_rows, when given).
#   ffn_boundary   rebuilds s1 with the same instructions from s0, a and ra (6 bytes a column read
#                  instead of FP32 s1 written and read back, 8); p = bf16(f * w_post_ffn);
#                  s2 = alpha2 * s1 + beta2 * bf16(p * rsqrt(mean(p^2) + 1e-8)), stored FP32;
#                  x = bf16(s2 * rsqrt(mean(s2^2) + 1e-5) * w_next).
# Row data streams in with L1-bypassing loads; the per-column gains stay L1-cached across rows.
_DENSE_DECL = r"""
void attn_boundary(at::Tensor a, at::Tensor s0, at::Tensor h, at::Tensor ra, at::Tensor s1h, at::Tensor s1q,
                   at::Tensor alpha1, at::Tensor beta1, at::Tensor w_pre, double post_eps, double pre_eps,
                   int64_t threads, at::Tensor zero_rows);
void ffn_boundary_h(at::Tensor f, at::Tensor s1h, at::Tensor s1q, at::Tensor x, at::Tensor s2, at::Tensor alpha2,
                    at::Tensor beta2, at::Tensor w_post, at::Tensor w_next, double post_eps, double pre_eps);
void ffn_boundary(at::Tensor f, at::Tensor a, at::Tensor s0, at::Tensor ra, at::Tensor x, at::Tensor s2,
                  at::Tensor alpha1, at::Tensor beta1, at::Tensor alpha2, at::Tensor beta2, at::Tensor w_post,
                  at::Tensor w_next, double post_eps, double pre_eps, int64_t threads);
void qk_prep(at::Tensor qkv, at::Tensor pos, at::Tensor cos_sin, at::Tensor cache_loc, at::Tensor q8,
             at::Tensor k_cache, at::Tensor v_cache, at::Tensor k_scale, at::Tensor v_scale, double eps, bool rope,
             bool scaled);
"""
_DENSE_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;
constexpr int kH = 8192;
constexpr int kVec = 8;
constexpr int kZeroCols = 256;  // FP32 router logits per row (attn_boundary's zero_rows)

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_gain(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
// FP32 row halves: a thread's 8 columns span 32 bytes, so a warp's first 16-byte load touches
// every sector half way; L1 allocation lets the second half hit.
__device__ __forceinline__ uint4 ld_f32(const float* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void unpack_bf16(const uint4& u, float* f) {
  f[0] = bf_lo(u.x); f[1] = bf_hi(u.x); f[2] = bf_lo(u.y); f[3] = bf_hi(u.y);
  f[4] = bf_lo(u.z); f[5] = bf_hi(u.z); f[6] = bf_lo(u.w); f[7] = bf_hi(u.w);
}
__device__ __forceinline__ void unpack_f32(const uint4& u, float* f) {
  f[0] = __uint_as_float(u.x); f[1] = __uint_as_float(u.y); f[2] = __uint_as_float(u.z); f[3] = __uint_as_float(u.w);
}
__device__ __forceinline__ uint4 pack_f32(const float* f) {
  return make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), __float_as_uint(f[3]));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Sum over the CTA; every thread gets the total, summed in one fixed order.
template <int kThreads>
__device__ __forceinline__ float block_sum(float v, float* buf) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) t += buf[w];
  return t;
}

// s1 = alpha1 * s0 + beta1 * bf16(a * ra): explicit roundings, so both boundaries agree bit for bit.
__device__ __forceinline__ float stream1(float s0, float a, float ra, float alpha, float beta) {
  return __fmaf_rn(alpha, s0, __fmul_rn(beta, round_bf16(__fmul_rn(a, ra))));
}

// FP16 s1 checkpoint (rows <= 1024 only). For a row whose FP32 mean square is finite and nonzero, k puts the scaled row's
// mean square in [0.5, 2), so every scaled element is at most sqrt(2 * 8192) = 128 in magnitude, and
// FP16's relative rounding error applies to every scaled element >= 2^-14; smaller ones (below ~2^-14
// of the row's RMS) carry FP16's subnormal absolute error, at most 2^-25 scaled. 2^k and 2^-k are exact,
// so the FFN side recovers float(fp16) * 2^-k. k = 74 when the mean square is zero (every square
// underflowed FP32: all |s1| below ~2^-74.5, or all zero). k = -64 when the FP32 sum of squares
// overflowed (row RMS above ~2^57.5): that only keeps k inside exp2i's range and does not bound the
// scaled elements (one above ~2^80 still rounds to FP16 inf). k = 0 for NaN. -64 <= k <= 74.
__device__ __forceinline__ int s1_exp(float ms) {
  if (ms == 0.f) return 74;
  if (!(ms > 0.f)) return 0;
  if (ms > 3.0e38f) return -64;
  int e;
  frexpf(ms, &e);
  return -(e >> 1);
}
__device__ __forceinline__ float exp2i(int k) { return __int_as_float((127 + k) << 23); }
__device__ __forceinline__ uint32_t pack_half(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}


template <int kThreads>
__global__ void __launch_bounds__(kThreads) attn_boundary_kernel(
    const bf16* __restrict__ a, const float* __restrict__ s0, bf16* __restrict__ h, __half* __restrict__ s1h,
    float* __restrict__ s1q, const float* __restrict__ alpha1, const float* __restrict__ beta1,
    const bf16* __restrict__ w_pre, float post_eps, float pre_eps, float* __restrict__ zero_rows) {
  constexpr int kPacks = kH / (kThreads * kVec);
  __shared__ float buf[2][kThreads / 32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kH;
  if (zero_rows != nullptr) {
    for (int i = threadIdx.x; i < kZeroCols; i += kThreads) zero_rows[blockIdx.x * kZeroCols + i] = 0.f;
  }
  uint4 araw[kPacks];
  float sv[kPacks][kVec];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    araw[p] = ld_stream(a + base + c);
    unpack_f32(ld_f32(s0 + base + c), sv[p]);
    unpack_f32(ld_f32(s0 + base + c + 4), sv[p] + 4);
  }
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    float av[kVec];
    unpack_bf16(araw[p], av);
#pragma unroll
    for (int i = 0; i < kVec; ++i) ss = fmaf(av[i], av[i], ss);
  }
  const float ra = rsqrtf(block_sum<kThreads>(ss, buf[0]) / kH + post_eps);
  float ss1 = 0.f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    float av[kVec], al[kVec], be[kVec];
    unpack_bf16(araw[p], av);
    unpack_f32(ld_gain(alpha1 + c), al);
    unpack_f32(ld_gain(alpha1 + c + 4), al + 4);
    unpack_f32(ld_gain(beta1 + c), be);
    unpack_f32(ld_gain(beta1 + c + 4), be + 4);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      sv[p][i] = stream1(sv[p][i], av[i], ra, al[i], be[i]);
      ss1 = fmaf(sv[p][i], sv[p][i], ss1);
    }
  }
  const float ms1 = block_sum<kThreads>(ss1, buf[1]) / kH;
  const float rs = rsqrtf(ms1 + pre_eps);
  const int k = s1_exp(ms1);
  const float up = exp2i(k);
  if (threadIdx.x == 0) s1q[blockIdx.x] = exp2i(-k);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    float w[kVec];
    unpack_bf16(ld_gain(w_pre + c), w);
    uint4 o, q;
    o.x = pack_bf16(sv[p][0] * rs * w[0], sv[p][1] * rs * w[1]);
    o.y = pack_bf16(sv[p][2] * rs * w[2], sv[p][3] * rs * w[3]);
    o.z = pack_bf16(sv[p][4] * rs * w[4], sv[p][5] * rs * w[5]);
    o.w = pack_bf16(sv[p][6] * rs * w[6], sv[p][7] * rs * w[7]);
    *reinterpret_cast<uint4*>(h + base + c) = o;
    q.x = pack_half(sv[p][0] * up, sv[p][1] * up);
    q.y = pack_half(sv[p][2] * up, sv[p][3] * up);
    q.z = pack_half(sv[p][4] * up, sv[p][5] * up);
    q.w = pack_half(sv[p][6] * up, sv[p][7] * up);
    *reinterpret_cast<uint4*>(s1h + base + c) = q;
  }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads) ffn_boundary_kernel(
    const bf16* __restrict__ f, const bf16* __restrict__ a, const float* __restrict__ s0,
    const float* __restrict__ ra_in, bf16* __restrict__ x, float* __restrict__ s2,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const float* __restrict__ alpha2,
    const float* __restrict__ beta2, const bf16* __restrict__ w_post, const bf16* __restrict__ w_next,
    float post_eps, float pre_eps) {
  constexpr int kPacks = kH / (kThreads * kVec);
  __shared__ float buf[2][kThreads / 32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kH;
  uint4 fraw[kPacks], araw[kPacks];
  float sv[kPacks][kVec];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    fraw[p] = ld_stream(f + base + c);
    araw[p] = ld_stream(a + base + c);
    unpack_f32(ld_f32(s0 + base + c), sv[p]);
    unpack_f32(ld_f32(s0 + base + c + 4), sv[p] + 4);
  }
  const float ra = __ldg(ra_in + blockIdx.x);
  float pv[kPacks][kVec];
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    float fv[kVec], wp[kVec];
    unpack_bf16(fraw[p], fv);
    unpack_bf16(ld_gain(w_post + c), wp);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      pv[p][i] = round_bf16(fv[i] * wp[i]);
      ss = fmaf(pv[p][i], pv[p][i], ss);
    }
  }
  const float rf = rsqrtf(block_sum<kThreads>(ss, buf[0]) / kH + post_eps);
  float ss2 = 0.f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    float av[kVec], a1[kVec], b1[kVec], a2[kVec], b2[kVec];
    unpack_bf16(araw[p], av);
    unpack_f32(ld_gain(alpha1 + c), a1);
    unpack_f32(ld_gain(alpha1 + c + 4), a1 + 4);
    unpack_f32(ld_gain(beta1 + c), b1);
    unpack_f32(ld_gain(beta1 + c + 4), b1 + 4);
    unpack_f32(ld_gain(alpha2 + c), a2);
    unpack_f32(ld_gain(alpha2 + c + 4), a2 + 4);
    unpack_f32(ld_gain(beta2 + c), b2);
    unpack_f32(ld_gain(beta2 + c + 4), b2 + 4);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float s1 = stream1(sv[p][i], av[i], ra, a1[i], b1[i]);
      sv[p][i] = __fmaf_rn(a2[i], s1, __fmul_rn(b2[i], round_bf16(__fmul_rn(pv[p][i], rf))));
      ss2 = fmaf(sv[p][i], sv[p][i], ss2);
    }
    *reinterpret_cast<uint4*>(s2 + base + c) = pack_f32(sv[p]);
    *reinterpret_cast<uint4*>(s2 + base + c + 4) = pack_f32(sv[p] + 4);
  }
  const float rs = rsqrtf(block_sum<kThreads>(ss2, buf[1]) / kH + pre_eps);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int c = (threadIdx.x + p * kThreads) * kVec;
    float w[kVec];
    unpack_bf16(ld_gain(w_next + c), w);
    uint4 o;
    o.x = pack_bf16(sv[p][0] * rs * w[0], sv[p][1] * rs * w[1]);
    o.y = pack_bf16(sv[p][2] * rs * w[2], sv[p][3] * rs * w[3]);
    o.z = pack_bf16(sv[p][4] * rs * w[4], sv[p][5] * rs * w[5]);
    o.w = pack_bf16(sv[p][6] * rs * w[6], sv[p][7] * rs * w[7]);
    *reinterpret_cast<uint4*>(x + base + c) = o;
  }
}

// Persistent forms: gridDim.x CTAs of kPT threads walk rows blockIdx.x, + gridDim.x, ...; the
// per-column gains are staged once per CTA into shared memory as two planes (columns 8t..8t+3
// and 8t+4..8t+7 of thread t), so a warp's 16-byte reads are conflict free; each thread loads
// its next row while it computes the current one.
constexpr int kPT = 512;
constexpr int kPP = kH / (kPT * kVec);

// FP32 [8192] gain -> its two shared planes.
__device__ __forceinline__ void stage_f32(const float* __restrict__ g, float4* plane) {
  for (int i = threadIdx.x; i < kH / 4; i += kPT) plane[(i & 1) * (kH / 8) + (i >> 1)] = __ldg(reinterpret_cast<const float4*>(g) + i);
}
__device__ __forceinline__ void stage_bf16(const bf16* __restrict__ g, uint4* plane) {
  for (int i = threadIdx.x; i < kH / 8; i += kPT) plane[i] = ld_gain(g + 8 * i);
}
__device__ __forceinline__ void read_f32(const float4* plane, int col8, float* f) {
  const float4 lo = plane[col8], hi = plane[kH / 8 + col8];
  f[0] = lo.x; f[1] = lo.y; f[2] = lo.z; f[3] = lo.w; f[4] = hi.x; f[5] = hi.y; f[6] = hi.z; f[7] = hi.w;
}

__global__ void __launch_bounds__(kPT) attn_boundary_persistent(
    const bf16* __restrict__ a, const float* __restrict__ s0, bf16* __restrict__ h, float* __restrict__ ra_out,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const bf16* __restrict__ w_pre,
    float post_eps, float pre_eps, int rows) {
  extern __shared__ uint4 dyn[];
  float4* s_al = reinterpret_cast<float4*>(dyn);
  float4* s_be = s_al + kH / 4;
  uint4* s_w = reinterpret_cast<uint4*>(s_be + kH / 4);
  __shared__ float buf[2][kPT / 32];
  uint4 an[kPP], sn[kPP][2];
  int r = blockIdx.x;
  auto load_row = [&](int row) {
    const int64_t base = static_cast<int64_t>(row) * kH;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int c = (threadIdx.x + p * kPT) * kVec;
      an[p] = ld_stream(a + base + c);
      sn[p][0] = ld_f32(s0 + base + c);
      sn[p][1] = ld_f32(s0 + base + c + 4);
    }
  };
  if (r < rows) load_row(r);
  stage_f32(alpha1, s_al);
  stage_f32(beta1, s_be);
  stage_bf16(w_pre, s_w);
  __syncthreads();
  for (; r < rows; r += gridDim.x) {
    uint4 araw[kPP];
    float sv[kPP][kVec];
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      araw[p] = an[p];
      unpack_f32(sn[p][0], sv[p]);
      unpack_f32(sn[p][1], sv[p] + 4);
    }
    if (r + gridDim.x < rows) load_row(r + gridDim.x);
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      float av[kVec];
      unpack_bf16(araw[p], av);
#pragma unroll
      for (int i = 0; i < kVec; ++i) ss = fmaf(av[i], av[i], ss);
    }
    const float ra = rsqrtf(block_sum<kPT>(ss, buf[0]) / kH + post_eps);
    if (threadIdx.x == 0) ra_out[r] = ra;
    float ss1 = 0.f;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int col8 = threadIdx.x + p * kPT;
      float av[kVec], al[kVec], be[kVec];
      unpack_bf16(araw[p], av);
      read_f32(s_al, col8, al);
      read_f32(s_be, col8, be);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        sv[p][i] = stream1(sv[p][i], av[i], ra, al[i], be[i]);
        ss1 = fmaf(sv[p][i], sv[p][i], ss1);
      }
    }
    const float rs = rsqrtf(block_sum<kPT>(ss1, buf[1]) / kH + pre_eps);
    const int64_t base = static_cast<int64_t>(r) * kH;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int col8 = threadIdx.x + p * kPT;
      float w[kVec];
      unpack_bf16(s_w[col8], w);
      uint4 o;
      o.x = pack_bf16(sv[p][0] * rs * w[0], sv[p][1] * rs * w[1]);
      o.y = pack_bf16(sv[p][2] * rs * w[2], sv[p][3] * rs * w[3]);
      o.z = pack_bf16(sv[p][4] * rs * w[4], sv[p][5] * rs * w[5]);
      o.w = pack_bf16(sv[p][6] * rs * w[6], sv[p][7] * rs * w[7]);
      *reinterpret_cast<uint4*>(h + base + col8 * kVec) = o;
    }
  }
}

__global__ void __launch_bounds__(kPT) ffn_boundary_persistent(
    const bf16* __restrict__ f, const bf16* __restrict__ a, const float* __restrict__ s0,
    const float* __restrict__ ra_in, bf16* __restrict__ x, float* __restrict__ s2,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const float* __restrict__ alpha2,
    const float* __restrict__ beta2, const bf16* __restrict__ w_post, const bf16* __restrict__ w_next,
    float post_eps, float pre_eps, int rows) {
  extern __shared__ uint4 dyn[];
  float4* s_a1 = reinterpret_cast<float4*>(dyn);
  float4* s_b1 = s_a1 + kH / 4;
  float4* s_a2 = s_b1 + kH / 4;
  float4* s_b2 = s_a2 + kH / 4;
  uint4* s_wp = reinterpret_cast<uint4*>(s_b2 + kH / 4);
  uint4* s_wn = s_wp + kH / 8;
  __shared__ float buf[2][kPT / 32];
  uint4 fn[kPP], an[kPP], sn[kPP][2];
  float ran = 0.f;
  int r = blockIdx.x;
  auto load_row = [&](int row) {
    const int64_t base = static_cast<int64_t>(row) * kH;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int c = (threadIdx.x + p * kPT) * kVec;
      fn[p] = ld_stream(f + base + c);
      an[p] = ld_stream(a + base + c);
      sn[p][0] = ld_f32(s0 + base + c);
      sn[p][1] = ld_f32(s0 + base + c + 4);
    }
    ran = __ldg(ra_in + row);
  };
  if (r < rows) load_row(r);
  stage_f32(alpha1, s_a1);
  stage_f32(beta1, s_b1);
  stage_f32(alpha2, s_a2);
  stage_f32(beta2, s_b2);
  stage_bf16(w_post, s_wp);
  stage_bf16(w_next, s_wn);
  __syncthreads();
  for (; r < rows; r += gridDim.x) {
    uint4 fraw[kPP], araw[kPP];
    float sv[kPP][kVec];
    const float ra = ran;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      fraw[p] = fn[p];
      araw[p] = an[p];
      unpack_f32(sn[p][0], sv[p]);
      unpack_f32(sn[p][1], sv[p] + 4);
    }
    if (r + gridDim.x < rows) load_row(r + gridDim.x);
    float pv[kPP][kVec];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      float fv[kVec], wp[kVec];
      unpack_bf16(fraw[p], fv);
      unpack_bf16(s_wp[threadIdx.x + p * kPT], wp);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        pv[p][i] = round_bf16(fv[i] * wp[i]);
        ss = fmaf(pv[p][i], pv[p][i], ss);
      }
    }
    const float rf = rsqrtf(block_sum<kPT>(ss, buf[0]) / kH + post_eps);
    const int64_t base = static_cast<int64_t>(r) * kH;
    float ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int col8 = threadIdx.x + p * kPT;
      float av[kVec], a1[kVec], b1[kVec], a2[kVec], b2[kVec];
      unpack_bf16(araw[p], av);
      read_f32(s_a1, col8, a1);
      read_f32(s_b1, col8, b1);
      read_f32(s_a2, col8, a2);
      read_f32(s_b2, col8, b2);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float s1 = stream1(sv[p][i], av[i], ra, a1[i], b1[i]);
        sv[p][i] = __fmaf_rn(a2[i], s1, __fmul_rn(b2[i], round_bf16(__fmul_rn(pv[p][i], rf))));
        ss2 = fmaf(sv[p][i], sv[p][i], ss2);
      }
      *reinterpret_cast<uint4*>(s2 + base + col8 * kVec) = pack_f32(sv[p]);
      *reinterpret_cast<uint4*>(s2 + base + col8 * kVec + 4) = pack_f32(sv[p] + 4);
    }
    const float rs = rsqrtf(block_sum<kPT>(ss2, buf[1]) / kH + pre_eps);
#pragma unroll
    for (int p = 0; p < kPP; ++p) {
      const int col8 = threadIdx.x + p * kPT;
      float w[kVec];
      unpack_bf16(s_wn[col8], w);
      uint4 o;
      o.x = pack_bf16(sv[p][0] * rs * w[0], sv[p][1] * rs * w[1]);
      o.y = pack_bf16(sv[p][2] * rs * w[2], sv[p][3] * rs * w[3]);
      o.z = pack_bf16(sv[p][4] * rs * w[4], sv[p][5] * rs * w[5]);
      o.w = pack_bf16(sv[p][6] * rs * w[6], sv[p][7] * rs * w[7]);
      *reinterpret_cast<uint4*>(x + base + col8 * kVec) = o;
    }
  }
}
constexpr int kAttnSmem = kH * (4 + 4 + 2);
constexpr int kFfnSmem = kH * (4 * 4 + 2 * 2);

// FFN boundary, ring form: a persistent cluster of CL CTAs walks rows cid, cid + clusters, ...; CTA
// rank r owns the column slice [r C, (r + 1) C), C = 8192 / CL, with C / (4 V) threads of 4 V columns
// each (groups 4t..4t+3 + g C/V of the slice, so shared and global accesses stay contiguous a warp)
// and those columns' gains in registers. Thread 0 streams row slices (f, a, s0) into an S-stage
// shared ring with cp.async.bulk and mbarrier completion, so rows are in flight with no register
// cost. One exchange a row: it reduces the second sum of row k - 1 together with the first sum of
// row k. Warp partials go to the CTA's own slots (then a CTA barrier) and, with st.async, to the same
// slots of every peer CTA, completing on the peer's exchange mbarrier; every rank then sums the
// partials in one fixed order, so all get the same totals. No cluster-scope release fence is on the
// path, so the row's global stores never stall the exchange. Iteration k: exchange k completes; row
// k's s2 is formed, its sum goes out in exchange k + 1 and its s2 is stored; then, off that chain,
// row k - 1's x is stored and row k + 2 is read from the ring. A slot refills right after the CTA
// barrier that follows its read. Same roundings as ffn_boundary_kernel; the sums' order differs.
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred P1;\n"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra DONE;\n\t"
      "bra LAB_WAIT;\n"
      "DONE:\n\t}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_arrive() {
  __syncwarp();
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  __syncwarp();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Warp sums of (x, y) to slot rank * warps + warp of `part` here and, through st.async completing on
// `xbar`, in every peer CTA; thread 0 arms this CTA's `xbar` for the peers' partials. NP: the
// cluster's warp count (8192 / 128 / V, at most 32). At CL=2 the peer addresses are mapped once
// by the caller (map_slot0/map_bar0: this warp's part[0] slot and xbar[0] on rank^1) and `sel`
// picks the exchange buffer (part[1] is 256 B past part[0], xbar[1] 8 B past xbar[0]).
template <int CL, int NP>
__device__ __forceinline__ void ring_publish(float2* part, uint64_t* xbar, uint32_t rank, float x, float y,
                                             uint32_t map_slot0 = 0, uint32_t map_bar0 = 0, int sel = 0) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, o);
    y += __shfl_xor_sync(0xffffffffu, y, o);
  }
  if ((threadIdx.x & 31) == 0) {
    float2* slot = part + rank * (NP / CL) + (threadIdx.x >> 5);
    *slot = make_float2(x, y);
    if constexpr (CL == 2) {
      const uint32_t rslot = map_slot0 + (sel ? 256u : 0u);
      const uint32_t rbar = map_bar0 + (sel ? 8u : 0u);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                   ::"r"(rslot), "f"(x), "f"(y), "r"(rbar)
                   : "memory");
    } else if constexpr (CL > 1) {
#pragma unroll
      for (int r = 1; r < CL; ++r) {
        const uint32_t peer = (rank + r) % CL;
        uint32_t rslot, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rslot) : "r"(smem_u32(slot)), "r"(peer));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(xbar)), "r"(peer));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     ::"r"(rslot), "f"(x), "f"(y), "r"(rbar)
                     : "memory");
      }
    }
  }
  if constexpr (CL > 1) {
    if (threadIdx.x == 0) mbar_expect(xbar, (CL - 1) * (NP / CL) * sizeof(float2));
  }
}
// This CTA's partials (CTA barrier) and the peers' (exchange mbarrier phase `parity`) have landed.
template <int CL>
__device__ __forceinline__ void ring_sync(uint64_t* xbar, uint32_t parity) {
  __syncthreads();
  if constexpr (CL > 1) mbar_wait(xbar, parity);
}
// The cluster's totals: lane i takes partial i, then one xor tree, the same in every warp and rank.
template <int NP>
__device__ __forceinline__ float2 ring_total(const float2* part) {
  const int lane = threadIdx.x & 31;
  float2 v = lane < NP ? part[lane] : make_float2(0.f, 0.f);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
    v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
  }
  return v;
}
__device__ __forceinline__ void unpack_bf16x4(const uint2& u, float* f) {
  f[0] = bf_lo(u.x); f[1] = bf_hi(u.x); f[2] = bf_lo(u.y); f[3] = bf_hi(u.y);
}
__device__ __forceinline__ uint2 pack_bf16x4(const float* f, float rs, const float* w) {
  return make_uint2(pack_bf16(f[0] * rs * w[0], f[1] * rs * w[1]), pack_bf16(f[2] * rs * w[2], f[3] * rs * w[3]));
}
// Barriers of the ring (count 1 each), visible cluster-wide before any peer writes or copies land.
template <int S>
__device__ __forceinline__ void ring_init(uint64_t* full, uint64_t* xbar) {
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) mbar_init(&full[s]);
    mbar_init(&xbar[0]);
    mbar_init(&xbar[1]);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive();
  cluster_wait();
}

template <int CL, int V>
constexpr int ring_threads() { return kH / (CL * 4 * V); }

template <int CL, int V, int S>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(ring_threads<CL, V>(), 1) ffn_boundary_ring(
    const bf16* __restrict__ f, const bf16* __restrict__ a, const float* __restrict__ s0,
    const float* __restrict__ ra_in, bf16* __restrict__ x, float* __restrict__ s2,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const float* __restrict__ alpha2,
    const float* __restrict__ beta2, const bf16* __restrict__ w_post, const bf16* __restrict__ w_next,
    float post_eps, float pre_eps, int rows) {
  constexpr int C = kH / CL, G = C / V, NP = kH / (128 * V), kStage = 8 * C;  // f | a (BF16) | s0 (FP32)
  extern __shared__ __align__(128) uint8_t ring[];
  __shared__ __align__(8) uint64_t full[S], xbar[2];
  __shared__ __align__(16) float2 part[2][32];
  const int t = threadIdx.x;
  const uint32_t rank = CL == 1 ? 0u : cta_rank();
  const int cid = blockIdx.x / CL, clusters = gridDim.x / CL;
  const int n = (rows - cid + clusters - 1) / clusters;
  const int lc = 4 * t, gc = rank * C + lc;
  ring_init<S>(full, xbar);
  auto issue = [&](int j) {
    uint64_t* bar = &full[j % S];
    uint8_t* dst = ring + (j % S) * kStage;
    const int64_t g = static_cast<int64_t>(cid + j * clusters) * kH + rank * C;
    mbar_expect(bar, kStage);
    bulk_load(dst, f + g, 2 * C, bar);
    bulk_load(dst + 2 * C, a + g, 2 * C, bar);
    bulk_load(dst + 4 * C, s0 + g, 4 * C, bar);
  };
  if (t == 0)
    for (int j = 0; j < S && j < n; ++j) issue(j);
  float a1[4 * V], b1[4 * V], a2[4 * V], b2[4 * V];
  uint2 wp[V], wn[V];
#pragma unroll
  for (int g = 0; g < V; ++g) {
    unpack_f32(ld_gain(alpha1 + gc + g * G), a1 + 4 * g);
    unpack_f32(ld_gain(beta1 + gc + g * G), b1 + 4 * g);
    unpack_f32(ld_gain(alpha2 + gc + g * G), a2 + 4 * g);
    unpack_f32(ld_gain(beta2 + gc + g * G), b2 + 4 * g);
    wp[g] = __ldg(reinterpret_cast<const uint2*>(w_post + gc + g * G));
    wn[g] = __ldg(reinterpret_cast<const uint2*>(w_next + gc + g * G));
  }
  // Row j's slice from the ring: a (packed BF16), s0, and its ra; f is folded into p here, once:
  // pr[g] carries p = bf16(f * w_post) packed as BF16 (p is already BF16-rounded, so the pack /
  // unpack round-trips finite values bit for bit), and the s2 loop below unpacks pr instead of
  // re-unpacking f and w_post and recomputing p. Returns the thread's sum of p^2.
  auto take = [&](int j, uint2 (&pr)[V], uint2 (&ar)[V], float (&sv)[4 * V], float& ra) {
    ra = __ldg(ra_in + cid + j * clusters);
    mbar_wait(&full[j % S], (j / S) & 1);
    const uint8_t* src = ring + (j % S) * kStage;
    float ss = 0.f;
#pragma unroll
    for (int g = 0; g < V; ++g) {
      const uint2 fq = *reinterpret_cast<const uint2*>(src + 2 * (lc + g * G));
      ar[g] = *reinterpret_cast<const uint2*>(src + 2 * C + 2 * (lc + g * G));
      unpack_f32(*reinterpret_cast<const uint4*>(src + 4 * C + 4 * (lc + g * G)), sv + 4 * g);
      float fv[4], wv[4], pv[4];
      unpack_bf16x4(fq, fv);
      unpack_bf16x4(wp[g], wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pv[i] = round_bf16(fv[i] * wv[i]);
        ss = fmaf(pv[i], pv[i], ss);
      }
      pr[g] = make_uint2(pack_bf16(pv[0], pv[1]), pack_bf16(pv[2], pv[3]));
    }
    return ss;
  };
  // This warp's part[0] slot and xbar[0], mapped once to the CL=2 peer (rank^1); ring_publish
  // derives the selected buffer's addresses with one add each instead of two mapa per exchange.
  uint32_t map_slot0 = 0, map_bar0 = 0;
  if constexpr (CL == 2) {
    if ((t & 31) == 0) {
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(map_slot0)
                   : "r"(smem_u32(part[0] + rank * (NP / CL) + (t >> 5))), "r"(rank ^ 1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(map_bar0) : "r"(smem_u32(&xbar[0])), "r"(rank ^ 1u));
    }
  }
  uint2 pc[V], ac[V], pnx[V] = {}, anx[V] = {};
  float sc[4 * V], sn[4 * V] = {}, s2p[4 * V] = {}, s2n[4 * V], rac, ran = 0.f;
  ring_publish<CL, NP>(part[0], &xbar[0], rank, 0.f, take(0, pc, ac, sc, rac), map_slot0, map_bar0, 0);
  float ssn = n > 1 ? take(1, pnx, anx, sn, ran) : 0.f;
  for (int k = 0; k <= n; ++k) {
    ring_sync<CL>(&xbar[k & 1], (k >> 1) & 1);
    if (t == 0) {
      if (k == 0 && S < n) issue(S);
      if (k + 1 + S < n) issue(k + 1 + S);
    }
    const float2 tot = ring_total<NP>(part[k & 1]);
    if (k < n) {
      const float rf = rsqrtf(tot.y / kH + post_eps);
      float ss2 = 0.f;
#pragma unroll
      for (int g = 0; g < V; ++g) {
        float pv[4], av[4];
        unpack_bf16x4(pc[g], pv);
        unpack_bf16x4(ac[g], av);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = 4 * g + i;
          const float s1 = stream1(sc[c], av[i], rac, a1[c], b1[c]);
          s2n[c] = __fmaf_rn(a2[c], s1, __fmul_rn(b2[c], round_bf16(__fmul_rn(pv[i], rf))));
          ss2 = fmaf(s2n[c], s2n[c], ss2);
        }
      }
      ring_publish<CL, NP>(part[(k + 1) & 1], &xbar[(k + 1) & 1], rank, ss2, ssn, map_slot0, map_bar0,
                           (k + 1) & 1);
      float* out = s2 + static_cast<int64_t>(cid + k * clusters) * kH + gc;
#pragma unroll
      for (int g = 0; g < V; ++g) *reinterpret_cast<uint4*>(out + g * G) = pack_f32(s2n + 4 * g);
    }
    if (k > 0) {
      const float rs = rsqrtf(tot.x / kH + pre_eps);
      bf16* out = x + static_cast<int64_t>(cid + (k - 1) * clusters) * kH + gc;
#pragma unroll
      for (int g = 0; g < V; ++g) {
        float wv[4];
        unpack_bf16x4(wn[g], wv);
        *reinterpret_cast<uint2*>(out + g * G) = pack_bf16x4(s2p + 4 * g, rs, wv);
      }
    }
    if (k < n) {
#pragma unroll
      for (int c = 0; c < 4 * V; ++c) {
        s2p[c] = s2n[c];
        sc[c] = sn[c];
      }
#pragma unroll
      for (int g = 0; g < V; ++g) {
        pc[g] = pnx[g];
        ac[g] = anx[g];
      }
      rac = ran;
      ssn = k + 2 < n ? take(k + 2, pnx, anx, sn, ran) : 0.f;
    }
  }
}

// pf16s1's ring: the same exchange on the FP16 s1 checkpoint (f + s1h a stage), for the rows
// whose attention boundary stored it (rows <= 1024).
template <int CL, int V, int S>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(ring_threads<CL, V>(), 1) ffn_boundary_ring_h(
    const bf16* __restrict__ f, const __half* __restrict__ s1h, const float* __restrict__ s1q,
    bf16* __restrict__ x, float* __restrict__ s2, const float* __restrict__ alpha2,
    const float* __restrict__ beta2, const bf16* __restrict__ w_post, const bf16* __restrict__ w_next,
    float post_eps, float pre_eps, int rows) {
  constexpr int C = kH / CL, G = C / V, NP = kH / (128 * V), kStage = 4 * C;  // f (BF16) | s1 (FP16)
  extern __shared__ __align__(128) uint8_t ring[];
  __shared__ __align__(8) uint64_t full[S], xbar[2];
  __shared__ __align__(16) float2 part[2][32];
  const int t = threadIdx.x;
  const uint32_t rank = CL == 1 ? 0u : cta_rank();
  const int cid = blockIdx.x / CL, clusters = gridDim.x / CL;
  const int n = (rows - cid + clusters - 1) / clusters;
  const int lc = 4 * t, gc = rank * C + lc;
  ring_init<S>(full, xbar);
  auto issue = [&](int j) {
    uint64_t* bar = &full[j % S];
    uint8_t* dst = ring + (j % S) * kStage;
    const int64_t g = static_cast<int64_t>(cid + j * clusters) * kH + rank * C;
    mbar_expect(bar, kStage);
    bulk_load(dst, f + g, 2 * C, bar);
    bulk_load(dst + 2 * C, s1h + g, 2 * C, bar);
  };
  if (t == 0)
    for (int j = 0; j < S && j < n; ++j) issue(j);
  float a2[4 * V], b2[4 * V];
  uint2 wp[V], wn[V];
#pragma unroll
  for (int g = 0; g < V; ++g) {
    unpack_f32(ld_gain(alpha2 + gc + g * G), a2 + 4 * g);
    unpack_f32(ld_gain(beta2 + gc + g * G), b2 + 4 * g);
    wp[g] = __ldg(reinterpret_cast<const uint2*>(w_post + gc + g * G));
    wn[g] = __ldg(reinterpret_cast<const uint2*>(w_next + gc + g * G));
  }
  // Row j's slice from the ring: s1 (FP16, times the row's exact 2^-k); f is folded into p here, once:
  // pr[g] carries p = bf16(f * w_post) packed as BF16 (p is already BF16-rounded, so the pack /
  // unpack round-trips finite values bit for bit), and the s2 loop below unpacks pr instead of
  // re-unpacking f and w_post and recomputing p. Returns the thread's sum of p^2.
  auto take = [&](int j, uint2 (&pr)[V], float (&sv)[4 * V]) {
    const float q = __ldg(s1q + cid + j * clusters);
    mbar_wait(&full[j % S], (j / S) & 1);
    const uint8_t* src = ring + (j % S) * kStage;
    float ss = 0.f;
#pragma unroll
    for (int g = 0; g < V; ++g) {
      const uint2 fq = *reinterpret_cast<const uint2*>(src + 2 * (lc + g * G));
      const uint2 hq = *reinterpret_cast<const uint2*>(src + 2 * C + 2 * (lc + g * G));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&hq.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&hq.y));
      sv[4 * g] = lo.x * q;
      sv[4 * g + 1] = lo.y * q;
      sv[4 * g + 2] = hi.x * q;
      sv[4 * g + 3] = hi.y * q;
      float fv[4], wv[4], pv[4];
      unpack_bf16x4(fq, fv);
      unpack_bf16x4(wp[g], wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pv[i] = round_bf16(fv[i] * wv[i]);
        ss = fmaf(pv[i], pv[i], ss);
      }
      pr[g] = make_uint2(pack_bf16(pv[0], pv[1]), pack_bf16(pv[2], pv[3]));
    }
    return ss;
  };
  // This warp's part[0] slot and xbar[0], mapped once to the CL=2 peer (rank^1); ring_publish
  // derives the selected buffer's addresses with one add each instead of two mapa per exchange.
  uint32_t map_slot0 = 0, map_bar0 = 0;
  if constexpr (CL == 2) {
    if ((t & 31) == 0) {
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(map_slot0)
                   : "r"(smem_u32(part[0] + rank * (NP / CL) + (t >> 5))), "r"(rank ^ 1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(map_bar0) : "r"(smem_u32(&xbar[0])), "r"(rank ^ 1u));
    }
  }
  uint2 pc[V], pnx[V] = {};
  float sc[4 * V], sn[4 * V] = {}, s2p[4 * V] = {}, s2n[4 * V];
  ring_publish<CL, NP>(part[0], &xbar[0], rank, 0.f, take(0, pc, sc), map_slot0, map_bar0, 0);
  float ssn = n > 1 ? take(1, pnx, sn) : 0.f;
  for (int k = 0; k <= n; ++k) {
    ring_sync<CL>(&xbar[k & 1], (k >> 1) & 1);
    if (t == 0) {
      if (k == 0 && S < n) issue(S);
      if (k + 1 + S < n) issue(k + 1 + S);
    }
    const float2 tot = ring_total<NP>(part[k & 1]);
    if (k < n) {
      const float rf = rsqrtf(tot.y / kH + post_eps);
      float ss2 = 0.f;
#pragma unroll
      for (int g = 0; g < V; ++g) {
        float pv[4];
        unpack_bf16x4(pc[g], pv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = 4 * g + i;
          s2n[c] = __fmaf_rn(a2[c], sc[c], __fmul_rn(b2[c], round_bf16(__fmul_rn(pv[i], rf))));
          ss2 = fmaf(s2n[c], s2n[c], ss2);
        }
      }
      ring_publish<CL, NP>(part[(k + 1) & 1], &xbar[(k + 1) & 1], rank, ss2, ssn, map_slot0, map_bar0,
                           (k + 1) & 1);
      float* out = s2 + static_cast<int64_t>(cid + k * clusters) * kH + gc;
#pragma unroll
      for (int g = 0; g < V; ++g) *reinterpret_cast<uint4*>(out + g * G) = pack_f32(s2n + 4 * g);
    }
    if (k > 0) {
      const float rs = rsqrtf(tot.x / kH + pre_eps);
      bf16* out = x + static_cast<int64_t>(cid + (k - 1) * clusters) * kH + gc;
#pragma unroll
      for (int g = 0; g < V; ++g) {
        float wv[4];
        unpack_bf16x4(wn[g], wv);
        *reinterpret_cast<uint2*>(out + g * G) = pack_bf16x4(s2p + 4 * g, rs, wv);
      }
    }
    if (k < n) {
#pragma unroll
      for (int c = 0; c < 4 * V; ++c) {
        s2p[c] = s2n[c];
        sc[c] = sn[c];
      }
#pragma unroll
      for (int g = 0; g < V; ++g) pc[g] = pnx[g];
      ssn = k + 2 < n ? take(k + 2, pnx, sn) : 0.f;
    }
  }
}

// Attention glue, one launch: per (token, head) row of 64 from the QKV projection, q (16 heads)
// and k (2) get the per-head RMSNorm, on sliding layers the interleaved RoPE, and the BF16
// roundings of SGLang's FusedQKNorm (RoPE reads the BF16-rounded row; the result rounds to
// BF16 again); v (2) passes through. With cache scales, k and v are divided by them (BF16
// result, as the BF16 tensor division). q goes to FP8 [T, 16, 64]; k and v to FP8 rows
// cache_loc[t] of the caches, every slot live. FP8 conversion rounds to nearest and saturates.
// Eight lanes a row, eight columns a lane, so each RoPE pair stays inside a lane.
constexpr int kQkvWidth = 2304;
constexpr int kHeadRows = 20;  // 16 q, 2 k, 2 v

__device__ __forceinline__ uint32_t pack_fp8x4(const float* v) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0], v[1]), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2], v[3]), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__global__ void __launch_bounds__(256) qk_prep_kernel(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ q8, uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache, const float* __restrict__ k_scale, const float* __restrict__ v_scale, int rows,
    float eps, bool rope, bool scaled) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = gid >> 3, l = gid & 7;
  if (r >= rows) return;  // a row's 8 lanes leave together
  const unsigned group = 0xffu << (threadIdx.x & 24);
  const int token = r / kHeadRows, head = r % kHeadRows;
  float x[kVec];
  unpack_bf16(*reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(token) * kQkvWidth + head * 64 + l * kVec),
              x);
  if (head < 18) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(group, ss, 1, 8);
    ss += __shfl_xor_sync(group, ss, 2, 8);
    ss += __shfl_xor_sync(group, ss, 4, 8);
    const float rstd = rsqrtf(ss / 64 + eps);
#pragma unroll
    for (int i = 0; i < kVec; ++i) x[i] = round_bf16(x[i] * rstd);
    if (rope) {
      const float* cs = cos_sin + pos[token] * 64 + l * 4;
      const float4 c = __ldg(reinterpret_cast<const float4*>(cs));
      const float4 s = __ldg(reinterpret_cast<const float4*>(cs + 32));
      const float cv[4] = {c.x, c.y, c.z, c.w}, sv[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = x[2 * j], x1 = x[2 * j + 1];
        x[2 * j] = round_bf16(x0 * cv[j] - x1 * sv[j]);
        x[2 * j + 1] = round_bf16(x0 * sv[j] + x1 * cv[j]);
      }
    }
  }
  if (scaled && head >= 16) {
    const float sc = head < 18 ? *k_scale : *v_scale;
#pragma unroll
    for (int i = 0; i < kVec; ++i) x[i] = round_bf16(x[i] / sc);
  }
  uint8_t* dst = head < 16 ? q8 + static_cast<int64_t>(token) * 1024 + head * 64
                           : (head < 18 ? k_cache : v_cache) + cache_loc[token] * 128 + ((head - 16) & 1) * 64;
  *reinterpret_cast<uint2*>(dst + l * kVec) = make_uint2(pack_fp8x4(x), pack_fp8x4(x + 4));
}

template <typename T>
const T* cptr(const at::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <typename T>
T* mptr(const at::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

void check_rows(const at::Tensor& t, at::ScalarType dtype) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 2 && t.size(1) == kH && t.scalar_type() == dtype,
              "boundary rows must be contiguous [T, 8192]");
}

// The FFN ring as launched: clusters of 2 CTAs, 16 columns a thread (256 threads), 2 ring stages
// (cold-L2 in-chain sweep, tune/t48-bnd-bench.py: deeper rings and clusters of 4 were slower).
constexpr int kRingCL = 2, kRingV = 4, kRingS = 2;

void ffn_ring(const at::Tensor& f, const at::Tensor& a, const at::Tensor& s0, const at::Tensor& ra,
              const at::Tensor& x, const at::Tensor& s2, const at::Tensor& alpha1, const at::Tensor& beta1,
              const at::Tensor& alpha2, const at::Tensor& beta2, const at::Tensor& w_post, const at::Tensor& w_next,
              float post_eps, float pre_eps, int rows, cudaStream_t stream) {
  constexpr int NT = ring_threads<kRingCL, kRingV>(), smem = kRingS * 8 * (kH / kRingCL);
  const auto kernel = ffn_boundary_ring<kRingCL, kRingV, kRingS>;
  // As many clusters as fit at once: the persistent grid's cap, queried once.
  static const int clusters = [&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(kRingCL);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = smem;
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, kernel, &cfg));
    TORCH_CHECK(n > 0, "ffn ring boundary: no cluster fits");
    return n;
  }();
  ffn_boundary_ring<kRingCL, kRingV, kRingS><<<std::min(rows, clusters) * kRingCL, NT, smem, stream>>>(
      cptr<bf16>(f), cptr<bf16>(a), cptr<float>(s0), cptr<float>(ra), mptr<bf16>(x), mptr<float>(s2),
      cptr<float>(alpha1), cptr<float>(beta1), cptr<float>(alpha2), cptr<float>(beta2), cptr<bf16>(w_post),
      cptr<bf16>(w_next), post_eps, pre_eps, rows);
}

void ffn_ring_h(const at::Tensor& f, const at::Tensor& s1h, const at::Tensor& s1q, const at::Tensor& x,
              const at::Tensor& s2, const at::Tensor& alpha2, const at::Tensor& beta2, const at::Tensor& w_post,
              const at::Tensor& w_next, float post_eps, float pre_eps, int rows, cudaStream_t stream) {
  constexpr int NT = ring_threads<kRingCL, kRingV>(), smem = kRingS * 4 * (kH / kRingCL);
  const auto kernel = ffn_boundary_ring_h<kRingCL, kRingV, kRingS>;
  // As many clusters as fit at once: the persistent grid's cap, queried once.
  static const int clusters = [&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(kRingCL);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = smem;
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, kernel, &cfg));
    TORCH_CHECK(n > 0, "ffn ring boundary: no cluster fits");
    return n;
  }();
  ffn_boundary_ring_h<kRingCL, kRingV, kRingS><<<std::min(rows, clusters) * kRingCL, NT, smem, stream>>>(
      cptr<bf16>(f), cptr<__half>(s1h), cptr<float>(s1q), mptr<bf16>(x), mptr<float>(s2), cptr<float>(alpha2),
      cptr<float>(beta2), cptr<bf16>(w_post), cptr<bf16>(w_next), post_eps, pre_eps, rows);
}

// The s1 checkpoint of `rows` rows: FP16 [rows, 8192] (check_rows covers dtype, width and layout) and
// its per-row 2^-k, FP32 [rows].
void check_checkpoint(const at::Tensor& s1h, const at::Tensor& s1q, int rows) {
  TORCH_CHECK(s1h.size(0) == rows, "s1 checkpoint must have one row a token");
  TORCH_CHECK(s1q.is_cuda() && s1q.is_contiguous() && s1q.dim() == 1 && s1q.size(0) == rows &&
                  s1q.scalar_type() == at::kFloat,
              "s1 scales must be contiguous FP32 [T]");
}
}  // namespace

// threads 256 / 512 / 1024: one CTA a row, storing the FP16 s1 checkpoint (s1h FP16 [rows, 8192], s1q
// FP32 [rows]; ra empty); 1 or 2: the persistent kernel with that many CTAs on every SM, storing ra FP32
// [rows] (s1h, s1q empty). zero_rows: empty, or FP32 [rows, 256] zeroed by the per-row kernel.
void attn_boundary(at::Tensor a, at::Tensor s0, at::Tensor h, at::Tensor ra, at::Tensor s1h, at::Tensor s1q,
                   at::Tensor alpha1, at::Tensor beta1, at::Tensor w_pre, double post_eps, double pre_eps,
                   int64_t threads, at::Tensor zero_rows) {
  check_rows(a, at::kBFloat16);
  check_rows(s0, at::kFloat);
  check_rows(h, at::kBFloat16);
  const int rows = a.size(0);
  float* zero = nullptr;
  if (zero_rows.numel() > 0) {
    TORCH_CHECK(threads > 2 && zero_rows.scalar_type() == at::kFloat && zero_rows.is_contiguous() &&
                    zero_rows.dim() == 2 && zero_rows.size(0) == rows && zero_rows.size(1) == kZeroCols,
                "attn_boundary zero_rows");
    zero = zero_rows.data_ptr<float>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (threads <= 2) {
    TORCH_CHECK(ra.is_cuda() && ra.is_contiguous() && ra.dim() == 1 && ra.size(0) == rows &&
                    ra.scalar_type() == at::kFloat && s1h.numel() == 0 && s1q.numel() == 0,
                "persistent attn_boundary stores ra FP32 [T] (no FP16 checkpoint)");
    static const bool attr = [] {
      C10_CUDA_CHECK(cudaFuncSetAttribute(attn_boundary_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kAttnSmem));
      return true;
    }();
    (void)attr;
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int grid = std::min<int>(rows, sms * std::max<int64_t>(threads, 1));
    attn_boundary_persistent<<<grid, kPT, kAttnSmem, stream>>>(
        cptr<bf16>(a), cptr<float>(s0), mptr<bf16>(h), mptr<float>(ra), cptr<float>(alpha1), cptr<float>(beta1),
        cptr<bf16>(w_pre), (float)post_eps, (float)pre_eps, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  check_rows(s1h, at::kHalf);
  check_checkpoint(s1h, s1q, rows);
  TORCH_CHECK(ra.numel() == 0, "per-row attn_boundary stores the FP16 checkpoint, not ra");
#define OKC_ATTN_BOUNDARY(T)                                                                                \
  attn_boundary_kernel<T><<<rows, T, 0, stream>>>(cptr<bf16>(a), cptr<float>(s0), mptr<bf16>(h),           \
                                                  mptr<__half>(s1h), mptr<float>(s1q), cptr<float>(alpha1), \
                                                  cptr<float>(beta1), cptr<bf16>(w_pre), (float)post_eps,   \
                                                  (float)pre_eps, zero)
  if (threads == 256) OKC_ATTN_BOUNDARY(256);
  else if (threads == 1024) OKC_ATTN_BOUNDARY(1024);
  else OKC_ATTN_BOUNDARY(512);
#undef OKC_ATTN_BOUNDARY
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ffn_boundary(at::Tensor f, at::Tensor a, at::Tensor s0, at::Tensor ra, at::Tensor x, at::Tensor s2,
                  at::Tensor alpha1, at::Tensor beta1, at::Tensor alpha2, at::Tensor beta2, at::Tensor w_post,
                  at::Tensor w_next, double post_eps, double pre_eps, int64_t threads) {
  check_rows(f, at::kBFloat16);
  check_rows(a, at::kBFloat16);
  check_rows(s0, at::kFloat);
  check_rows(x, at::kBFloat16);
  check_rows(s2, at::kFloat);
  const int rows = f.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (threads < 0) {
    if (rows == 0) return;
    ffn_ring(f, a, s0, ra, x, s2, alpha1, beta1, alpha2, beta2, w_post, w_next, post_eps, pre_eps, rows, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (threads <= 2) {
    static const bool attr = [] {
      C10_CUDA_CHECK(cudaFuncSetAttribute(ffn_boundary_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kFfnSmem));
      return true;
    }();
    (void)attr;
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int grid = std::min<int>(rows, sms);
    ffn_boundary_persistent<<<grid, kPT, kFfnSmem, stream>>>(
        cptr<bf16>(f), cptr<bf16>(a), cptr<float>(s0), cptr<float>(ra), mptr<bf16>(x), mptr<float>(s2),
        cptr<float>(alpha1), cptr<float>(beta1), cptr<float>(alpha2), cptr<float>(beta2), cptr<bf16>(w_post),
        cptr<bf16>(w_next), (float)post_eps, (float)pre_eps, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#define OKC_FFN_BOUNDARY(T)                                                                                   \
  ffn_boundary_kernel<T><<<rows, T, 0, stream>>>(cptr<bf16>(f), cptr<bf16>(a), cptr<float>(s0), cptr<float>(ra),  \
                                                 mptr<bf16>(x), mptr<float>(s2), cptr<float>(alpha1),            \
                                                 cptr<float>(beta1), cptr<float>(alpha2), cptr<float>(beta2),    \
                                                 cptr<bf16>(w_post), cptr<bf16>(w_next), (float)post_eps,        \
                                                 (float)pre_eps)
  if (threads == 256) OKC_FFN_BOUNDARY(256);
  else if (threads == 1024) OKC_FFN_BOUNDARY(1024);
  else OKC_FFN_BOUNDARY(512);
#undef OKC_FFN_BOUNDARY
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// FFN boundary on the FP16 s1 checkpoint (the per-row attention kernel's rows): pf16s1's ring.
void ffn_boundary_h(at::Tensor f, at::Tensor s1h, at::Tensor s1q, at::Tensor x, at::Tensor s2, at::Tensor alpha2,
                  at::Tensor beta2, at::Tensor w_post, at::Tensor w_next, double post_eps, double pre_eps) {
  check_rows(f, at::kBFloat16);
  check_rows(s1h, at::kHalf);
  check_rows(x, at::kBFloat16);
  check_rows(s2, at::kFloat);
  const int rows = f.size(0);
  check_checkpoint(s1h, s1q, rows);
  if (rows == 0) return;
  ffn_ring_h(f, s1h, s1q, x, s2, alpha2, beta2, w_post, w_next, (float)post_eps, (float)pre_eps, rows,
           at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qk_prep(at::Tensor qkv, at::Tensor pos, at::Tensor cos_sin, at::Tensor cache_loc, at::Tensor q8,
             at::Tensor k_cache, at::Tensor v_cache, at::Tensor k_scale, at::Tensor v_scale, double eps, bool rope,
             bool scaled) {
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == kQkvWidth && qkv.is_contiguous(),
              "qkv must be contiguous BF16 [T, 2304]");
  TORCH_CHECK(pos.scalar_type() == at::kLong && cache_loc.scalar_type() == at::kLong, "int64 positions and slots");
  TORCH_CHECK(q8.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() && cos_sin.is_contiguous(),
              "contiguous q, caches and rope table");
  const int rows = qkv.size(0) * kHeadRows;
  if (rows == 0) return;
  const int threads = 256;
  qk_prep_kernel<<<(rows * 8 + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      cptr<bf16>(qkv), cptr<int64_t>(pos), cptr<float>(cos_sin), cptr<int64_t>(cache_loc), mptr<uint8_t>(q8),
      mptr<uint8_t>(k_cache), mptr<uint8_t>(v_cache), cptr<float>(k_scale), cptr<float>(v_scale), rows, (float)eps,
      rope, scaled);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
# Boundary launch by token count, from cold-L2 graph replays on the H200 (tune/pfd-kernels.py):
# attention, one 256-thread CTA a row up to 1024 tokens, above that the persistent kernel, one CTA
# a SM; FFN, the ring kernel at every count (tune/t48-bnd-bench.py: 7 to 16384 tokens, 5-37% faster
# than either incumbent launch).
ATTN_BOUNDARY_THREADS = ((1024, 256), (None, 1))
# Rows the per-row attention kernel serves keep s1 as the FP16 checkpoint (pf16s1); above, the row's ra.
PF16S1_MAX_TOKENS = ATTN_BOUNDARY_THREADS[0][0]
FFN_BOUNDARY_THREADS = ((None, -1),)


def _build_dense():
    return load_inline(name="okc_prefill_dense_t191lt0_t880r2_pf16s1t", cpp_sources=[_LT_CPP, _DENSE_DECL],
                       cuda_sources=_DENSE_CU,
                       functions=["lt_matmul", "attn_boundary", "ffn_boundary", "ffn_boundary_h", "qk_prep"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                       extra_ldflags=["-lcublasLt"], verbose=False)


# Router logits up to ROUTER_KERNEL_MAX_TOKENS tokens: one split-K wgmma kernel ahead of the pooler.
# Tiles are (128-token m-tile, ROUTER_BN-expert n-tile); each tile's 128 k steps (64 wide) split into
# as many contiguous chunks as fill the SMs, one CTA per (tile, chunk), the CTAs of one chunk numbered
# together so they read the same weight k steps at once. A producer thread streams per k step the
# activation tile (128 x 64) and the n-tile's hi rows then lo rows (2 ROUTER_BN x 64, both from the
# stacked [hi; lo] BF16 pair) through a TMA/mbarrier ring (128B swizzle); two consumer warpgroups
# (64 tokens each) run wgmma.m64n(2 ROUTER_BN)k16 from shared memory into FP32, so the hi and lo
# products of an expert sit in one thread's registers. At the end a thread adds hi + lo and adds the
# sums into the zeroed FP32 logits with 128-bit atomics (the split-K reduction; no partial buffer,
# no reduce kernel).
ROUTER_BN = 64


def _wgmma_ss_src(n):
    """wgmma.m64n{n}k16 BF16 x BF16 -> FP32, A and B K-major from shared memory (descriptors)."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (
        f"__device__ __forceinline__ void wgmma_ss(float (&d)[{nd}], uint64_t da, uint64_t db, int scale_d) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n"\n'
        f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
        f'%{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
        f"               : {outs}\n"
        f'               : "l"(da), "l"(db), "r"(scale_d));\n'
        "}\n")


_ROUTER_CPP = r"""
void router_logits(torch::Tensor h, torch::Tensor w, torch::Tensor logits, int64_t grid);
"""

_ROUTER_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <algorithm>

namespace {

constexpr int RK = 8192;                    // hidden: the GEMM's K
constexpr int RKB = RK / 64;                // 64-wide k steps per tile
constexpr int RE = 256;                     // experts
constexpr int RBN = @BN@;                   // experts per n-tile
constexpr int RNT = RE / RBN;               // n-tiles
constexpr int RBM = 128;                    // tokens per m-tile: one m64 wgmma tile per consumer warpgroup
constexpr int RA_BYTES = RBM * 128;         // activation tile, 64 BF16 per row
constexpr int RB_BYTES = 2 * RBN * 128;     // hi rows then lo rows
constexpr int RSTAGE = RA_BYTES + RB_BYTES;
constexpr int RSTAGES = (192 * 1024) / RSTAGE;
constexpr int RSMEM = RSTAGES * RSTAGE + 2 * RSTAGES * 8 + 1024;
static_assert(RSMEM <= 227 * 1024, "router shared memory");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(smem_u32(bar)), "r"(c0), "r"(c1)
      : "memory");
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void fence_f(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

// K-major operand tile of 128-byte rows with the 128B swizzle (TMA SWIZZLE_128B), 8-row groups
// 1024 bytes apart; the tile base is 1024-byte aligned.
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}

@WGMMA@

// logits [tokens, 256] FP32, zeroed by the caller: every unit range adds its partial sums.
__global__ void __launch_bounds__(384, 1) router_kernel(const __grid_constant__ CUtensorMap hmap,
                                                        const __grid_constant__ CUtensorMap wmap,
                                                        float* __restrict__ logits, int tokens, int tiles,
                                                        int splits) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw + (sbase - raw) + RSTAGES * RSTAGE);
  uint64_t* empty = full + RSTAGES;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // CTA b: tile b % tiles (m-tile major, n-tile minor), k steps [kb0, kb1) of k chunk b / tiles; CTAs of
  // one chunk run together and read the same weight k steps.
  const int tile = blockIdx.x % tiles, chunk = blockIdx.x / tiles;
  const int mt = tile / RNT, nt = tile - mt * RNT;
  const int kb0 = chunk * RKB / splits, kb1 = (chunk + 1) * RKB / splits;
  if (threadIdx.x == 0) {
    for (int s = 0; s < RSTAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 8);  // one arrival per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (threadIdx.x == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int kb = kb0; kb < kb1; ++kb) {
        mbar_wait(&empty[s], ph ^ 1);
        mbar_expect_tx(&full[s], RSTAGE);
        const uint32_t st = sbase + s * RSTAGE;
        tma_load_2d(st, &hmap, &full[s], kb * 64, mt * RBM);
        tma_load_2d(st + RA_BYTES, &wmap, &full[s], kb * 64, nt * RBN);
        tma_load_2d(st + RA_BYTES + RBN * 128, &wmap, &full[s], kb * 64, RE + nt * RBN);
        if (++s == RSTAGES) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = (warp >> 2) - 1, wq = warp & 3, g = lane >> 2, c = lane & 3;
  float acc[RBN];
  int s = 0;
  uint32_t ph = 0;
  int prev = -1;
  for (int kb = kb0; kb < kb1; ++kb) {
    mbar_wait(&full[s], ph);
    const uint32_t st = sbase + s * RSTAGE;
    const uint64_t da = smem_desc(st + wg * 64 * 128), db = smem_desc(st + RA_BYTES);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_ss(acc, da + 2 * kk, db + 2 * kk, (kb != kb0 || kk != 0) ? 1 : 0);
    wgmma_commit();
    wgmma_wait1();
    if (prev >= 0 && lane == 0) mbar_arrive(&empty[prev]);
    prev = s;
    if (++s == RSTAGES) {
      s = 0;
      ph ^= 1;
    }
  }
  wgmma_wait0();
  fence_f(acc);
  // Both consumer warpgroups past their last wgmma: the ring is free. Each warpgroup stages its
  // 64 x RBN sums hi + lo in shared memory (register 4 j + r of the m64n(2 RBN) accumulator: row
  // g + 8 (r / 2), column 8 j + 2 c + r % 2; columns RBN.. hold the lo products of columns 0..; rows
  // padded to RP floats: conflict-free float2 stores), then each warp adds its 16 rows into logits
  // with 128-bit atomics, a warp instruction covering whole rows (RBN * 4 contiguous bytes each).
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int RP = RBN + 8;
  constexpr int QR = RBN / 4;  // float4 per row
  float* stage = reinterpret_cast<float*>(smem_raw + (sbase - raw)) + wg * 64 * RP;
  const int sr = wq * 16 + g;
#pragma unroll
  for (int j = 0; j < RBN / 8; ++j) {
    const int col = 8 * j + 2 * c;
    *reinterpret_cast<float2*>(stage + sr * RP + col) =
        make_float2(acc[4 * j] + acc[4 * j + RBN / 2], acc[4 * j + 1] + acc[4 * j + 1 + RBN / 2]);
    *reinterpret_cast<float2*>(stage + (sr + 8) * RP + col) =
        make_float2(acc[4 * j + 2] + acc[4 * j + 2 + RBN / 2], acc[4 * j + 3] + acc[4 * j + 3 + RBN / 2]);
  }
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const int row0 = mt * RBM + wg * 64 + wq * 16;
#pragma unroll 4
  for (int i = lane; i < 16 * QR; i += 32) {
    const int r = i / QR, q = i - r * QR;
    const int row = row0 + r;
    const float4 v = *reinterpret_cast<const float4*>(stage + (wq * 16 + r) * RP + 4 * q);
    if (row < tokens) atomicAdd(reinterpret_cast<float4*>(logits + (size_t)row * RE + nt * RBN + 4 * q), v);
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

// [rows, 8192] BF16 row-major, boxes of 64 columns x box_rows rows, 128B swizzle, OOB rows zero.
CUtensorMap kmajor_map(void* ptr, uint64_t rows, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)RK, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)RK * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

}  // namespace

void router_logits(torch::Tensor h, torch::Tensor w, torch::Tensor logits, int64_t grid) {
  TORCH_CHECK(h.dim() == 2 && h.size(1) == RK && h.scalar_type() == at::kBFloat16 && h.is_contiguous(),
              "router input");
  TORCH_CHECK(w.size(0) == 2 * RE && w.size(1) == RK && w.scalar_type() == at::kBFloat16 && w.is_contiguous(),
              "router weights");
  TORCH_CHECK(logits.size(0) == h.size(0) && logits.size(1) == RE && logits.scalar_type() == at::kFloat &&
                  logits.is_contiguous(), "router logits");
  const int tokens = (int)h.size(0);
  const int tiles = (tokens + RBM - 1) / RBM * RNT;
  // As many k chunks per tile as fill the grid (one CTA per SM), at least one k step each.
  const int splits = (int)std::max<int64_t>(1, std::min<int64_t>(RKB, grid / tiles));
  static const bool attr = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(router_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, RSMEM));
    return true;
  }();
  (void)attr;
  router_kernel<<<tiles * splits, 384, RSMEM, at::cuda::getCurrentCUDAStream()>>>(
      kmajor_map(h.data_ptr(), (uint64_t)tokens, RBM), kmajor_map(w.data_ptr(), 2 * RE, RBN),
      logits.data_ptr<float>(), tokens, tiles, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _router_source():
    return _ROUTER_CU.replace("@BN@", str(ROUTER_BN)).replace("@WGMMA@", _wgmma_ss_src(2 * ROUTER_BN))


def _build_router():
    return load_inline(name=f"okc_prefill_router_v3_bn_t880r2{ROUTER_BN}", cpp_sources=_ROUTER_CPP,
                       cuda_sources=_router_source(), functions=["router_logits"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _by_tokens(table, tokens):
    return next(v for cap, v in table if cap is None or tokens <= cap)


def _gemm(x, w, layer, state, ws):
    """x @ w.T: the offline-chosen cuBLASLt algorithm for (layer, tokens), else SGLang's dispatch."""
    tokens = x.shape[0]
    words = LT_ALGOS.get((layer, next(cap for cap in LT_TOKEN_BUCKETS if cap is None or tokens <= cap)))
    if words is None:
        return _bf16_gemm_dispatch_impl(x, w, None)
    out = torch.empty((tokens, w.shape[0]), dtype=torch.bfloat16, device=x.device)
    state["dense_ext"].lt_matmul(x, w, out, list(words), ws[:0] if words == LT_HEURISTIC else ws)
    return out


def _router_products(h, state):
    """FP32 [T, 512]: h @ hi.T | h @ lo.T, both router products from one GEMM over the stacked pair."""
    return torch.mm(h, state["router_hilo_t"], out_dtype=torch.float32)


def _router_logits(h, logits, state):
    """Adds h @ hi.T + h @ lo.T into logits (FP32 [T, 256], zeroed): the router kernel."""
    state["router_ext"].router_logits(h, state["router_w"], logits, state["num_sms"])


def _attn_boundary(stream, a, state, zero_rows):
    """(ffn input BF16, s1 checkpoint) for the post-attention boundary. Up to PF16S1_MAX_TOKENS rows the
    checkpoint is (s1h, s1q): s1 in FP16 times its row's exact 2^k, FP16 [T, 8192], and 2^-k, FP32 [T].
    Above, it is (ra,), FP32 [T], from which the FFN ring rebuilds s1 out of the stream and a. zero_rows
    (FP32 [T, 256]) is zeroed by the same launch, or empty."""
    b = state["boundary"]
    rows = a.shape[0]
    h = torch.empty_like(a)
    if rows <= PF16S1_MAX_TOKENS:
        s1h = torch.empty(a.shape, dtype=torch.float16, device=a.device)
        s1q = torch.empty((rows,), dtype=torch.float32, device=a.device)
        ra = s1q.new_empty((0,))
        ckpt = (s1h, s1q)
    else:
        ra = torch.empty((rows,), dtype=torch.float32, device=a.device)
        s1h = torch.empty((0, a.shape[1]), dtype=torch.float16, device=a.device)
        s1q = ra.new_empty((0,))
        ckpt = (ra,)
    state["dense_ext"].attn_boundary(a, stream, h, ra, s1h, s1q, b["alpha1"], b["beta1"], b["pre_ffn_w"],
                                     POST_NORM_EPS, RMS_EPS, _by_tokens(ATTN_BOUNDARY_THREADS, rows), zero_rows)
    return h, ckpt


def _ffn_boundary(stream, a, ckpt, f, state):
    """(next attention input BF16, output stream FP32) for the post-FFN boundary, on _attn_boundary's s1
    checkpoint: the FP16 ring for (s1h, s1q), else the row's ring rebuilding s1 from the stream, a and ra."""
    b = state["boundary"]
    x = torch.empty_like(a)
    s2 = torch.empty_like(stream)
    if len(ckpt) == 2:
        state["dense_ext"].ffn_boundary_h(f, ckpt[0], ckpt[1], x, s2, b["alpha2"], b["beta2"], b["post_ffn_w"],
                                          b["next_w"], POST_NORM_EPS, RMS_EPS)
    else:
        state["dense_ext"].ffn_boundary(f, a, stream, ckpt[0], x, s2, b["alpha1"], b["beta1"], b["alpha2"],
                                        b["beta2"], b["post_ffn_w"], b["next_w"], POST_NORM_EPS, RMS_EPS,
                                        _by_tokens(FFN_BOUNDARY_THREADS, a.shape[0]))
    return x, s2


def _qk_prep(qkv, data, state):
    """FP8 queries [T, 16, 64]; this block's FP8 keys and values written to their cache rows."""
    cfg = data["config"]
    q8 = torch.empty((qkv.shape[0], cfg["num_q_heads"], cfg["head_dim"]), dtype=FP8, device=qkv.device)
    state["dense_ext"].qk_prep(qkv, data["positions"], state["cos_sin"], data["cache_loc"], q8.view(torch.uint8),
                               data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8),
                               data["k_scale"], data["v_scale"], RMS_EPS, bool(cfg["rope_theta"]),
                               cfg["kv_scale"] != 1.0)
    return q8


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual_coefficients(w):
    """The norm-preserving residual gate's (alpha, beta), FP32 [8192] each, as SGLang derives them."""
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate._alpha.reshape(-1).float().contiguous(), gate._beta.reshape(-1).float().contiguous()


def _gain(norm):
    """A norm's (1 + w) gain as SGLang's fused boundaries read it: BF16 [8192]."""
    return norm._get_effective_weight().to(torch.bfloat16).contiguous()


def _expert_bank(weights):
    n_i = weights["w13"].shape[1] // 2
    r = torch.arange(2 * n_i, device=weights["w13"].device)
    # Row 16b + 8h + g holds gate (h = 0) or up (h = 1) row of feature 8b + g: SwiGLU in registers.
    perm13 = ((r // 8) % 2) * n_i + (r // 16) * 8 + r % 8
    pos13 = _positive_normal(weights["w13_sf"])
    return {
        "w13p": _pack_bank(weights["w13"], weights["w13_sf"], perm13),
        "gs13": weights["w13_gs"].float().contiguous(),
        "w2p": _pack_bank(weights["w2"], weights["w2_sf"]),
        # The w13 epilogue stores SwiGLU / c with c = (gs13 * frag_unscale(pos13))^2 / 2 per expert;
        # w2's global scale takes the c back (FP64 product, one FP32 rounding).
        "gs2": (weights["w2_gs"].double() * (0.5 * (weights["w13_gs"].double() * (4194304.0 if pos13 else 256.0)) ** 2))
        .float()
        .contiguous(),
        "pos13": pos13,
        "pos2": _positive_normal(weights["w2_sf"]),
    }


def _build_all():
    """prepare()'s JIT modules, built concurrently. Every load_inline call has its own module name and
    build directory and the builds share no state, so prepare() waits for the slowest compile rather
    than for the sum of all nine."""
    jobs = {
        "ext": _build,
        "ext_fused": _build_fused,
        "attn": lambda: _build_attn(ATTN_KEYS, ATTN_EMU_MASK),
        "attn_long": lambda: _build_attn(ATTN_KEYS, ATTN_EMU_MASK_LONG),
        "attn_long_full": _build_long_full,
        "attn_sw": lambda: _build_attn(ATTN_KEYS_SW, ATTN_EMU_MASK_SW),
        "attn_sw_long": lambda: _build_attn(ATTN_KEYS_SW, ATTN_EMU_MASK_SW_LONG),
        "dense_ext": _build_dense,
        "router_ext": _build_router,
    }
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job) for key, job in jobs.items()}
        return {key: futures[key].result() for key in jobs}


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
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    alpha1, beta1 = _residual_coefficients(weights["attn_residual_gate"])
    alpha2, beta2 = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        **_build_all(),
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router_hilo_t": torch.cat((hi, lo)).t().contiguous(),
        "router_w": torch.cat((hi, lo)).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "boundary": {"alpha1": alpha1, "beta1": beta1, "alpha2": alpha2, "beta2": beta2, "pre_ffn_w": _gain(pre_ffn),
                     "post_ffn_w": _gain(post_ffn), "next_w": _gain(next_pre_attn)},
        "pre_expert_w": weights["pre_expert_norm"].contiguous(),
        "post_expert_w": weights["post_expert_norm"].contiguous(),
        "bank": _expert_bank(weights),
        "num_sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "side_stream": torch.cuda.Stream(device),
    }
    del freqs
    torch.cuda.synchronize()
    return state


def _experts_from_plan(pooled, topk_weights, plan, tiles, tile_cnt, route_pos, ss, state):
    """Consume route metadata after the routing-stream join; activations remain on main. tile_cnt is
    None for the row's two-launch module, else the fused module's w13 drain counters."""
    bank = state["bank"]
    tokens = pooled.shape[0]
    dev = pooled.device
    n_routes = tokens * TOP_K
    xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    ext, meta = (state["ext"], (plan, tiles)) if tile_cnt is None else (state["ext_fused"], (plan, tiles, tile_cnt))
    ext.moe_forward(
        pooled.contiguous(), state["pre_expert_w"], topk_weights.to(torch.float32).contiguous(),
        bank["w13p"], bank["gs13"], bank["w2p"], bank["gs2"], state["post_expert_w"],
        *meta, route_pos, ss, xs, inter, out, state["num_sms"], bank["pos13"], bank["pos2"])
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    tokens = cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    lt_ws = torch.empty((LT_WORKSPACE_BYTES,), dtype=torch.uint8, device=data["attn_input"].device)
    # Attention: MuseSpark1xAttention.forward.
    qkv = _gemm(data["attn_input"], dense["qkv_gate"], "qkv", state, lt_ws)
    # QK norm, RoPE, FP8 queries and the FP8 cache store in one launch; slot 0 is a live row here
    # (SGLang reserves it for padding).
    q8 = _qk_prep(qkv, data, state)
    o = _attention(q8, qkv[:, hq * d + 2 * hkv * d:], data, state)
    attn_output = _gemm(o, dense["o"], "o", state, lt_ws)  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    # Router, top-8 and ID-only route planning overlap the pooler on the main stream. Short blocks
    # run the router kernel first, alone (issued beside the pooler it gets few SMs and ends after
    # it): the boundary launch zeroes its FP32 logits and the kernel adds its split-K partial sums
    # into them. Up to ROUTER_FIRST_MAX_TOKENS the cuBLAS router GEMM runs first, alone; longer blocks
    # run it on the side stream too.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    small = tokens <= ROUTER_KERNEL_MAX_TOKENS
    logits = torch.empty((tokens, N_EXPERTS) if small else (0,), dtype=torch.float32, device=attn_output.device)
    ffn_input, s1_ckpt = _attn_boundary(data["stream"], attn_output, state, logits)
    counts = torch.empty((2 * LOCAL_EXPERTS,), dtype=torch.int32, device=ffn_input.device)
    # Allocate on main before the fork; join side back to main before reuse or consumption.
    n_routes = tokens * TOP_K
    plan = torch.empty((2 * PLAN_FIRST_LONG,), dtype=torch.int32, device=ffn_input.device)
    tiles = torch.empty((n_routes // 256 + PLAN_TILE_SLACK, 4), dtype=torch.int32, device=ffn_input.device)
    # The fused module's per-n-tile w13 drain counters, zeroed by its route kernel.
    tile_cnt = (torch.empty((n_routes // 256 + PLAN_TILE_SLACK,), dtype=torch.int32, device=ffn_input.device)
                if tokens <= FUSED_EXPERT_MAX_TOKENS else None)
    route_pos = torch.empty((n_routes,), dtype=torch.int32, device=ffn_input.device)
    ss = torch.empty((n_routes,), dtype=torch.float32, device=ffn_input.device)
    local_start = data["local_start"].to(torch.int32).contiguous()
    both = None
    if small:
        _router_logits(ffn_input, logits, state)
    elif tokens <= ROUTER_FIRST_MAX_TOKENS:
        both = _router_products(ffn_input, state)
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, dense["pooler"], "pooler", state, lt_ws)
    with torch.cuda.stream(side_stream):
        if small:
            # The routing kernel launches with PDL: right after the router kernel it would start ahead
            # of the pooler and hold SMs the pooler's single wave needs (+3 us on the pooler in the
            # cold-L2 graph timeline). A plain launch first on this stream (counts, zeroed whether or
            # not the route kernel reads it) starts beside the pooler instead.
            counts.zero_()
        else:
            if both is None:
                both = _router_products(ffn_input, state)
            logits = both[:, :N_EXPERTS] + both[:, N_EXPERTS:]
        topk_weights, topk_ids, _ = fused_muse_spark_routing(
            logits.float().contiguous(), state["router_bias"], TOP_K, 1.0, router_output_multiplier=ROUTER_MULT,
            router_score_division_eps=ROUTER_EPS)
        if not small and tokens * TOP_K > ROUTE_PLAN_MAX:
            counts.zero_()
        ids = topk_ids.to(torch.int32).contiguous()
        if tile_cnt is None:
            state["ext"].moe_route(ids, local_start, counts, plan, tiles, route_pos, ss)
        else:
            state["ext_fused"].moe_route(ids, local_start, counts, plan, tiles, tile_cnt, route_pos, ss)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # all-reduce: identity
    expert_output = _experts_from_plan(expert_input, topk_weights, plan, tiles, tile_cnt, route_pos, ss, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE], "unpooler_slice", state, lt_ws)
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"], "unpooler", state, lt_ws)

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream = _ffn_boundary(data["stream"], attn_output, s1_ckpt, ffn_output, state)
    return next_attn_input, stream, topk_ids
